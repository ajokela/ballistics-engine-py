// Keystone for migrating the ballistics Flask app off its bespoke `ballistics_rust`
// wrapper onto this binding. Provides:
//   * `ballistic_inputs_from_dict` — full-fidelity dict -> engine BallisticInputs,
//     mirroring ballistics_rust::extract_ballistic_inputs + geometry_mass_to_si.
//   * `fast_integrate` pyfunction — same signature/return contract as
//     ballistics_rust.fast_integrate_rust: returns the scipy-like
//     {t, y(6xN), t_events[3], success} object the app's integrator consumes,
//     over ballistics-engine's fast_trajectory::fast_integrate_with_segments.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use ::ballistics_engine::wind::WindSegment;

// MBA-1295: the rich dict -> BallisticInputs parser (+ its unit-conversion helper) now
// lives in `inputs.rs`, shared with `PyBallisticInputs::from_dict` and the new
// solver-class pyfunctions. Re-exported here (rather than updating every call site in this
// file plus montecarlo.rs/effects.rs, which reference these via `crate::fast::...`) so the
// move is a pure relocation with no behavior change for this file's own entry points.
pub(crate) use crate::inputs::{ballistic_inputs_from_dict, geometry_mass_to_si};

const GRAINS_TO_KG: f64 = 0.00006479891;
const INCHES_TO_METERS: f64 = 0.0254;

/// Convert the Python-facing (speed_kmh, angle_deg, until_distance_m) tuples into the
/// engine's `wind::WindSegment` struct (engine 0.24.0 boundary change: `WindSock`,
/// `TrajectorySolver::set_wind_segments`, `fast_integrate_with_segments` and, since 0.53.0,
/// `wind_shear::try_get_wind_at_position` take `WindSegment`s).
fn to_wind_segments(segments: Vec<(f64, f64, f64)>) -> Vec<WindSegment> {
    segments
        .into_iter()
        .map(|(speed_kmh, angle_deg, until_m)| WindSegment::new(speed_kmh, angle_deg, until_m))
        .collect()
}

/// Fast fixed-step trajectory integration over ballistics-engine's RK45 kernel.
/// Mirrors `ballistics_rust.fast_integrate_rust` exactly: same positional args and
/// the same `{t, y, t_events, success}` return contract the app's integrator reads, plus a
/// `message`: `None` when the flight succeeded, else why it failed in the engine's words (the
/// kernel is SI, so a flight above the atmosphere names its speeds in m/s).
///
/// Keys of `inputs` that this function never reads, because the state, wind and air come as
/// arguments: `muzzle_velocity`/`muzzle_angle` (the state carries them), `wind_speed`/`wind_angle`
/// (`wind_segments`), `temperature`/`pressure`/`altitude` (`atmo_params`), the integrator flags
/// (it is a fixed-step kernel), the ground and the heights. `use_powder_sensitivity=True` is refused
/// because the kernel never applies the powder model (put the adjusted velocity in the state).
///
/// `wind_segments` is a list of (speed_kmh, angle_deg, until_distance_m) tuples
/// (engine `wind::WindSegment`); empty = no wind. `atmo_params` = 4-vector
/// (base_altitude_m, base_temp_c, base_pressure_hpa, base_density_ratio).
#[pyfunction]
#[pyo3(signature = (inputs, wind_segments, horiz, vert, initial_state, t_span, atmo_params, atmo_segments=Vec::new()))]
pub fn fast_integrate<'py>(
    py: Python<'py>,
    inputs: &Bound<'py, PyDict>,
    wind_segments: Vec<(f64, f64, f64)>,
    horiz: f64,
    vert: f64,
    initial_state: PyReadonlyArray1<'py, f64>,
    t_span: (f64, f64),
    atmo_params: PyReadonlyArray1<'py, f64>,
    // MBA-1137: per-zone downrange atmosphere (temp_c, pressure_hpa, humidity_%, until_distance_m),
    // station-referenced. Empty = single-station (unchanged). Builds an engine AtmoSock so drag
    // density varies by downrange distance, composing with the altitude lapse.
    atmo_segments: Vec<(f64, f64, f64, f64)>,
) -> PyResult<Bound<'py, PyDict>> {
    use ::ballistics_engine::atmosphere::AtmoSock;
    use ::ballistics_engine::fast_trajectory::{fast_integrate_with_segments, FastIntegrationParams};

    let mut bi = ballistic_inputs_from_dict(inputs)?;
    crate::inputs::warn_unread_keys(py, inputs, "fast_integrate inputs", crate::inputs::KERNEL_UNREAD_KEYS)?;
    // ballistics-engine >= 0.16.0: fast_integrate reads bullet_mass as kg (SI).
    geometry_mass_to_si(&mut bi);
    refuse_powder_model("fast_integrate", &bi)?;
    // The unchecked kernel returns only the launch point for shear it cannot fly, so the
    // binding validates first and raises the engine's own message.
    ::ballistics_engine::wind_shear::validate_wind_shear_inputs(&bi)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    if !bi.wind_layers.is_empty() && wind_segments.iter().any(|w| w.0 != 0.0) {
        return Err(PyValueError::new_err(
            ::ballistics_engine::wind_shear::WindShearError::LayersWithEnteredWind.to_string(),
        ));
    }

    let is = initial_state.as_array();
    let ap = atmo_params.as_array();
    if is.len() != 6 {
        return Err(PyValueError::new_err("Initial state must have 6 elements"));
    }
    if ap.len() != 4 {
        return Err(PyValueError::new_err("Atmospheric parameters must have 4 elements"));
    }
    let mut initial_state_arr = [0.0f64; 6];
    for i in 0..6 {
        initial_state_arr[i] = is[i];
    }

    // Both the Python solver layer and ballistics-engine use the McCoy frame, so
    // the initial state passes straight through with no axis swap.
    let atmo_sock = if atmo_segments.is_empty() {
        None
    } else {
        Some(AtmoSock::new(atmo_segments))
    };
    // Engine 0.50.0: the kernels take the station WITH its humidity. The tuple converts at the
    // inputs' humidity (a percent); a refused tuple/humidity surfaces as ValueError with the
    // engine's message.
    let atmosphere = legacy_atmosphere((ap[0], ap[1], ap[2], ap[3]), bi.humidity_percent)?;
    // Kept for the failed solution's message: the kernel reports a failure as `success=False`
    // only.
    let diagnosis = DiagnosisInput {
        atmosphere,
        atmo_sock: atmo_sock.clone(),
        wind_segments: to_wind_segments(wind_segments.clone()),
        horiz,
        initial_state: initial_state_arr,
        t_span,
    };
    let params = FastIntegrationParams {
        horiz,
        vert,
        initial_state: initial_state_arr,
        t_span,
        atmosphere,
        atmo_sock,
    };

    let solution = fast_integrate_with_segments(&bi, to_wind_segments(wind_segments), params);
    let message = if solution.success {
        None
    } else {
        Some(failed_flight_message(&bi, diagnosis))
    };

    let dict = PyDict::new(py);
    dict.set_item("t", PyArray1::from_vec(py, solution.t))?;
    let y = PyArray2::from_vec2(py, &solution.y)
        .map_err(|e| PyValueError::new_err(format!("y matrix shape error: {e}")))?;
    dict.set_item("y", y)?;
    let t_events = PyList::empty(py);
    for events in &solution.t_events {
        t_events.append(PyArray1::from_vec(py, events.clone()))?;
    }
    dict.set_item("t_events", t_events)?;
    dict.set_item("success", solution.success)?;
    // Why it failed, in the engine's words (the kernel's SI: m/s); `None` on success.
    dict.set_item("message", message)?;
    Ok(dict)
}

/// What `fast_integrate` flew, kept to say why the flight failed.
struct DiagnosisInput {
    atmosphere: ::ballistics_engine::KernelAtmosphere,
    atmo_sock: Option<::ballistics_engine::atmosphere::AtmoSock>,
    wind_segments: Vec<WindSegment>,
    horiz: f64,
    initial_state: [f64; 6],
    t_span: (f64, f64),
}

/// The engine's message for a `fast_integrate` flight that failed. The fast kernel returns a
/// failed solution (`success=False`) with no reason, so the same flight is run through the
/// kernel that reports one (`try_integrate_trajectory`), which refuses malformed wind or
/// downrange air, and names a flight carried above the atmosphere or into air that cannot exist
/// aloft. A failure it cannot name (a state that went non-finite for another reason) says so.
fn failed_flight_message(bi: &::ballistics_engine::BallisticInputs, d: DiagnosisInput) -> String {
    use ::ballistics_engine::trajectory_integration::{try_integrate_trajectory, TrajectoryParams};
    use nalgebra::Vector3;

    // The same Coriolis axes `fast_integrate_with_segments` builds.
    let omega_vector = if bi.enable_coriolis && bi.latitude.is_some() {
        let omega_earth = 7.2921159e-5;
        let lat_rad = bi.latitude.unwrap_or(0.0).to_radians();
        let azimuth = bi.shot_azimuth;
        Some(Vector3::new(
            omega_earth * lat_rad.cos() * azimuth.cos(),
            omega_earth * lat_rad.sin(),
            -omega_earth * lat_rad.cos() * azimuth.sin(),
        ))
    } else {
        None
    };
    let params = TrajectoryParams {
        mass_kg: bi.bullet_mass,
        bc: bi.bc_value,
        drag_model: bi.bc_type,
        wind_segments: d.wind_segments,
        atmosphere: d.atmosphere,
        omega_vector,
        enable_spin_drift: bi.use_enhanced_spin_drift,
        enable_magnus: bi.enable_magnus,
        enable_coriolis: bi.enable_coriolis,
        target_distance_m: d.horiz,
        enable_wind_shear: bi.enable_wind_shear,
        wind_shear_model: bi.wind_shear_model.clone(),
        shooter_altitude_m: bi.altitude,
        latitude_deg: bi.latitude,
        wind_layers: bi.wind_layers.clone(),
        is_twist_right: bi.is_twist_right,
        shooting_angle: bi.shooting_angle,
        bullet_diameter: bi.bullet_diameter,
        bullet_length: bi.bullet_length,
        // The dict's tip (metres after `geometry_mass_to_si`), as `fast_integrate_with_segments` reads it.
        plastic_tip_length: bi.plastic_tip_length,
        twist_rate: bi.twist_rate,
        cd_scale: bi.cd_scale,
        custom_drag_reference: bi.custom_drag_reference,
        custom_drag_table: bi.custom_drag_table.clone(),
        bc_segments: bi.bc_segments.clone(),
        use_bc_segments: bi.use_bc_segments,
        bc_segments_data: bi.bc_segments_data.clone(),
        ground_threshold: -1000.0,
        atmo_sock: d.atmo_sock,
    };
    match try_integrate_trajectory(d.initial_state, d.t_span, params, "RK45", 1e-6, 0.01) {
        Err(::ballistics_engine::trajectory_integration::KernelInputError::FlightAboveAtmosphere(
            flight,
        )) => flight.message_in(false),
        Err(error) => error.to_string(), // includes KernelInputError::PlasticTip
        Ok(_) => "the integration failed: a step reached a non-finite state (check the inputs and \
                  their units)"
            .to_string(),
    }
}

/// The powder model adjusts the NOMINAL muzzle velocity, and these kernels integrate from the
/// state the caller passes: they never apply it. A dict that switches it on is refused rather
/// than flown without it; put the adjusted velocity in the state.
fn refuse_powder_model(
    function: &str,
    bi: &::ballistics_engine::BallisticInputs,
) -> PyResult<()> {
    if bi.use_powder_sensitivity {
        return Err(PyValueError::new_err(format!(
            "use_powder_sensitivity has no effect in {function}: it integrates from the state you pass and never applies the powder model; put the temperature-adjusted velocity in the state and leave use_powder_sensitivity out"
        )));
    }
    Ok(())
}

/// Convert a Python-side `(alt, T, P, ratio)` / `(density, sound, 0, 0)` atmosphere tuple plus a
/// humidity PERCENT into the engine's `KernelAtmosphere`. Refusals (out-of-band humidity,
/// impossible air, the legacy tuple classes 0.50.0 rejects) become `ValueError`s carrying the
/// engine's message.
fn legacy_atmosphere(
    tuple: (f64, f64, f64, f64),
    humidity_percent: f64,
) -> PyResult<::ballistics_engine::KernelAtmosphere> {
    let rh = ::ballistics_engine::RelativeHumidity::try_percent(humidity_percent)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    ::ballistics_engine::KernelAtmosphere::from_legacy_params(tuple, rh)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Single RK-stage derivatives, mirroring `ballistics_rust.derivatives_rust`:
/// returns the 6-vector d(state)/dt = [vx, vy, vz, ax, ay, az] for the McCoy-frame
/// state, over ballistics-engine's `derivatives::compute_derivatives`.
#[pyfunction]
#[pyo3(signature = (_t, state, inputs, wind_segments, atmos_params, bc_used, _target_horizontal_dist_m, _target_vertical_height_m, omega_vector=None))]
#[allow(clippy::too_many_arguments)]
pub fn derivatives<'py>(
    py: Python<'py>,
    _t: f64,
    state: PyReadonlyArray1<'py, f64>,
    inputs: &Bound<'py, PyDict>,
    wind_segments: Vec<(f64, f64, f64)>,
    atmos_params: PyReadonlyArray1<'py, f64>,
    bc_used: f64,
    _target_horizontal_dist_m: f64,
    _target_vertical_height_m: f64,
    omega_vector: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    use ::ballistics_engine::derivatives::compute_derivatives;
    use ::ballistics_engine::wind::WindSock;
    use ::ballistics_engine::wind_shear::try_get_wind_at_position;
    use nalgebra::Vector3;

    refuse_powder_model("derivatives", &crate::inputs::ballistic_inputs_from_dict(inputs)?)?;
    // `bc_used` is a BC: the drag model it was published for must come with it (the dict's
    // `drag_model` / `bc_type`), never a silent default.
    if !crate::inputs::dict_names_drag_model(inputs)? {
        return Err(crate::inputs::bc_without_model_error("bc_used", &bc_used.to_string(), "drag_model"));
    }
    let state_array = state.as_array();
    let atmos_array = atmos_params.as_array();
    if state_array.len() != 6 {
        return Err(PyValueError::new_err("State array must have 6 elements"));
    }
    if atmos_array.len() != 4 {
        return Err(PyValueError::new_err("Atmospheric parameters must have 4 elements"));
    }

    // Python solver layer and ballistics-engine both use the McCoy frame.
    let pos = Vector3::new(state_array[0], state_array[1], state_array[2]);
    let vel = Vector3::new(state_array[3], state_array[4], state_array[5]);
    let atmos_tuple = (atmos_array[0], atmos_array[1], atmos_array[2], atmos_array[3]);

    let mut bi = ballistic_inputs_from_dict(inputs)?;
    crate::inputs::warn_unread_keys(py, inputs, "derivatives inputs", crate::inputs::KERNEL_UNREAD_KEYS)?;
    geometry_mass_to_si(&mut bi);

    ::ballistics_engine::wind_shear::validate_wind_shear_inputs(&bi)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    if !bi.wind_layers.is_empty() && wind_segments.iter().any(|w| w.0 != 0.0) {
        return Err(PyValueError::new_err(
            ::ballistics_engine::wind_shear::WindShearError::LayersWithEnteredWind.to_string(),
        ));
    }
    let wind_vector = if bi.enable_wind_shear && bi.wind_shear_model != "none" {
        // The wind the trajectory kernels fly at this point (engine 0.53.0): the range segment's
        // wind, calm past the last segment, sheared at the point's height above the ground (its
        // height relative to the muzzle plus the assumed 1.5 m muzzle height) as the kernels
        // shear it. This used a shear sock seeded with the first segment's wind, which it flew
        // in a calm segment and past the last one, where the kernels fly no wind.
        try_get_wind_at_position(
            &pos,
            &to_wind_segments(wind_segments),
            true,
            &bi.wind_shear_model,
            bi.latitude,
            &bi.wind_layers,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?
    } else {
        // MBA-1338: checked construction — malformed segments (non-finite / negative
        // fields) now surface as a structured ValueError naming the segment index and
        // field, instead of silently feeding a poisoned wind vector into the step.
        let sock = WindSock::try_new(to_wind_segments(wind_segments))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        sock.vector_for_range_stateless(pos[0])
    };

    let omega_vec = match omega_vector {
        Some(o) => {
            let s = o.as_array();
            if s.len() != 3 {
                return Err(PyValueError::new_err("Omega vector must have 3 elements"));
            }
            Some(Vector3::new(s[0], s[1], s[2]))
        }
        None => None,
    };

    // MBA-1137: this per-step derivatives entry backs the deprecated scipy/legacy solver path,
    // not the live fast_integrate path. Per-zone atmosphere is not threaded here (no downrange
    // context per RK stage); pass None so it behaves as single-station, same as today.
    let atmosphere = legacy_atmosphere(atmos_tuple, bi.humidity_percent)?;
    // Engine 0.50.0 measures `pos.y` from the tuple's station, not from `inputs.altitude`.
    // Python callers keep 0.49.0's meaning (height above the INPUTS' altitude) by shifting
    // pos.y by the difference when the two altitudes differ (standard-air tuples only; a
    // direct-mode `(density, sound, 0, 0)` tuple has no station). Equal altitudes: no shift.
    let pos = if atmos_tuple.2 != 0.0 || atmos_tuple.3 != 0.0 {
        Vector3::new(pos.x, pos.y + (bi.altitude - atmos_tuple.0), pos.z)
    } else {
        pos
    };
    let r = compute_derivatives(
        pos, vel, &bi, wind_vector, &atmosphere, bc_used, omega_vec, _t, None,
    );
    Ok(PyArray1::from_vec(py, vec![r[0], r[1], r[2], r[3], r[4], r[5]]))
}

/// Solve the barrel elevation (radians) that zeroes at `target_distance_yards`,
/// mirroring `ballistics_rust.calculate_zero_angle_rust`. NOTE the inputs dict here
/// is FULLY imperial (fps/grains/inches/yards) — distinct from fast_integrate's SI
/// dict — and is converted to SI in place. Raises on non-convergence (engine >=0.17.0
/// returns Err where it previously returned a best-effort angle).
///
/// Keys left out of `inputs` take the CLI's defaults, as `BallisticInputs.from_dict`: G1 drag,
/// 2 in sight height, adaptive RK45 (see the README's "Defaults" table). `wind_speed_mph` 0,
/// `wind_direction_deg` 0 (a headwind), `humidity_pct` 50 and `altitude_ft` 0 are the CLI's too.
///
/// `target_height_inches` is an OFFSET from the line of sight, positive up. 0 (the default)
/// zeroes on the line of sight, as the CLI's `ballistics zero` does; the bore line is one
/// sight height below it.
///
/// `temperature_f` and `pressure_inhg` (absolute station pressure) are readings: a value
/// passed flies exactly as given, whatever it is and whatever the altitude. Leave one out (or
/// pass `None`) when there is no reading; it then falls back to the dict's own `temperature` (°C)
/// or `pressure` (hPa) key, else to the ICAO sea-level 59 °F / 29.921256 inHg (15 °C /
/// 1013.25 hPa; the pressure was 29.92 inHg, 1013.2079 hPa, before 0.53.0), and keeps the engine's
/// legacy rule, which flies ICAO standard air above 1 m of altitude.
#[pyfunction]
#[pyo3(signature = (inputs, target_distance_yards, target_height_inches=0.0, wind_speed_mph=None, wind_direction_deg=None, temperature_f=None, pressure_inhg=None, humidity_pct=None, altitude_ft=None))]
#[allow(clippy::too_many_arguments)]
pub fn calculate_zero_angle(
    inputs: &Bound<'_, PyDict>,
    target_distance_yards: f64,
    target_height_inches: f64,
    wind_speed_mph: Option<f64>,
    wind_direction_deg: Option<f64>,
    temperature_f: Option<f64>,
    pressure_inhg: Option<f64>,
    humidity_pct: Option<f64>,
    altitude_ft: Option<f64>,
) -> PyResult<f64> {
    use ::ballistics_engine::{
        calculate_zero_angle_with_station_presence, AtmosphericConditions,
        StationAtmospherePresence, WindConditions,
    };

    let (mut bi, dict_presence) = crate::inputs::ballistic_inputs_and_presence_from_dict(inputs)?;
    // A keyword wins; one left out falls back to the dict's own key (wind_speed km/h,
    // wind_angle degrees, temperature degC, pressure hPa, humidity percent, altitude ft), the
    // same keys `auto_zero_inputs` reads, and only then to the default. They used to be dropped.
    let named = |k: &str| matches!(inputs.get_item(k), Ok(Some(v)) if !v.is_none());
    let presence = StationAtmospherePresence::new(
        temperature_f.is_some() || dict_presence.temperature_supplied,
        pressure_inhg.is_some() || dict_presence.pressure_supplied,
    );
    // The air in the engine's units, with no round trip through the imperial ones: a keyword
    // converted with the exact factors, else the dict's own degC / hPa, else the ICAO sea level.
    let temperature_c = match temperature_f {
        Some(f) => (f - 32.0) * 5.0 / 9.0,
        None if named("temperature") => bi.temperature,
        None => 15.0,
    };
    let pressure_hpa = match pressure_inhg {
        Some(p) => p * ::ballistics_engine::constants::HPA_PER_INHG,
        None if named("pressure") => bi.pressure,
        None => ::ballistics_engine::constants::STANDARD_PRESSURE_HPA,
    };
    let wind_speed_mps = wind_speed_mph.map(|v| v * 0.44704).unwrap_or(bi.wind_speed / 3.6);
    let wind_direction_deg = wind_direction_deg.unwrap_or(bi.wind_angle);
    let humidity_pct = humidity_pct.unwrap_or(bi.humidity_percent);
    let altitude_ft = altitude_ft.unwrap_or(bi.altitude);

    // Fully-imperial dict -> SI in place (matches ballistics_rust; NOT geometry_mass_to_si).
    bi.muzzle_velocity *= 0.3048; // fps -> m/s
    bi.bullet_mass *= GRAINS_TO_KG; // grains -> kg
    bi.bullet_diameter *= INCHES_TO_METERS; // inches -> m
    bi.bullet_length *= INCHES_TO_METERS; // inches -> m
    bi.twist_rate *= INCHES_TO_METERS; // inches -> m
    bi.sight_height *= INCHES_TO_METERS; // inches -> m
    bi.muzzle_height *= INCHES_TO_METERS; // inches -> m

    // The engine takes an ABSOLUTE height in the sight-line frame (bore at muzzle_height, line
    // of sight at muzzle_height + sight_height); the caller's value is an offset from the line
    // of sight.
    let target_height_m =
        bi.muzzle_height + bi.sight_height + target_height_inches * INCHES_TO_METERS;

    let wind = WindConditions {
        speed: wind_speed_mps,
        direction: wind_direction_deg.to_radians(),
        // ballistics-engine 0.24.0 added vertical_speed (MBA-728); this entry point has no
        // vertical-wind input, so leave it at the engine default (0.0).
        ..Default::default()
    };
    let atmosphere = AtmosphericConditions {
        temperature: temperature_c,
        pressure: pressure_hpa,
        humidity: humidity_pct,
        altitude: altitude_ft * 0.3048, // ft -> m
    };
    // The powder model reads the temperature of the air the shot is flown in (the CLI's one
    // `--temperature`), not the dict's own `temperature` key.
    bi.temperature = atmosphere.temperature;

    calculate_zero_angle_with_station_presence(
        bi,
        target_distance_yards * 0.9144, // yards -> m
        target_height_m,
        wind,
        atmosphere,
        presence,
    )
    .map_err(|e| {
        PyRuntimeError::new_err(format!(
            "Unable to find zero angle for target distance {target_distance_yards} yards: {}",
            crate::refusal::in_caller_units(&e, true)
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::ballistics_engine::constants::MPS_PER_KMH;
    use ::ballistics_engine::wind::WindSock;
    use ::ballistics_engine::wind_shear::try_get_wind_at_position;
    use nalgebra::Vector3;

    #[test]
    fn shear_and_uniform_wind_segments_share_the_kmh_contract() {
        let segments = to_wind_segments(vec![(36.0, 90.0, 1_000.0)]);

        let uniform = WindSock::new(segments.clone()).vector_for_range_stateless(100.0);
        // Below the 10 m reference height the power law's ratio is floored at 1.
        let shear = try_get_wind_at_position(
            &Vector3::new(100.0, 0.0, 0.0),
            &segments,
            true,
            "power_law",
            None,
            &[],
        )
        .unwrap();

        assert!((uniform.z - shear.z).abs() < 1e-12);
        assert!((shear.norm() - 36.0 * MPS_PER_KMH).abs() < 1e-12);
    }
}
