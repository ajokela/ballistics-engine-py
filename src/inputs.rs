// Copyright 2025 Alex Jokela
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// or the MIT license:
//
//     http://opensource.org/licenses/MIT
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// MBA-1295 Phase 1: the ONE dict -> engine BallisticInputs pipeline, shared by
// `PyBallisticInputs::from_dict`, the fast path (fast_integrate / derivatives /
// calculate_zero_angle / monte_carlo_parallel, via fast.rs's re-export), and the new
// solver-class pyfunctions `auto_zero_inputs` / `run_monte_carlo`.
//
// Two dict key vocabularies resolve onto the same BallisticInputs fields:
//   * the richer ballistics_rust-derived keys (bc_value, bullet_mass, altitude,
//     enable_coriolis, bc_segments, custom_drag_function, wind shear, cluster BC, ...) —
//     historically only fast.rs's `ballistic_inputs_from_dict` understood these;
//   * the legacy PyBallisticInputs imperial keys (bc, bullet_weight_grains,
//     muzzle_velocity_fps, bullet_diameter_inches, ...) — historically only
//     `PyBallisticInputs::from_dict`'s 11-key allowlist understood these, silently
//     dropping everything else.
// Where a field has both a rich key and a legacy alias, the rich key wins when both are
// present; the legacy alias is honored when the rich key is absent; the engine/binding
// default applies when neither is present. This relaxes the old fast-path contract of
// hard-requiring bc_value/bc_type/bullet_mass/altitude (PyKeyError on absence) to
// alias-then-default, so a legacy-keyed dict (which never had those names) parses cleanly.
//
// The returned BallisticInputs is in the same "mixed imperial, pre-SI" representation the
// existing fast-path callers already expect at this boundary: mass/diameter/length in
// grains/inches, muzzle_velocity in fps, target_distance in yards, altitude in feet, wind
// speed in km/h, muzzle_angle/wind_angle/cant_angle in degrees, temperature/pressure/
// humidity in their app-native units (Celsius / hPa / percent) — EXCEPT `shooting_angle`,
// which (matching the pre-existing convention baked into fast_integrate/derivatives/
// monte_carlo_parallel) is already RADIANS when supplied via its rich key name; the legacy
// `shooting_angle_degrees` alias has no rich-key equivalent to defer to, so it is converted
// to radians immediately at parse time. Call `full_to_si` to convert everything else to the
// engine's native SI/radians in one step (generalizes `geometry_mass_to_si` +
// monte_carlo_parallel's retired `mc_inputs_to_si` + calculate_zero_angle's manual block).

use ::ballistics_engine::drag::DragTable;
use ::ballistics_engine::{
    BCSegmentData, BallisticInputs as RustBallisticInputs, DragModel, StationAtmospherePresence,
};
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

const GRAINS_TO_KG: f64 = 0.00006479891;
const INCHES_TO_METERS: f64 = 0.0254;
const FPS_TO_MPS: f64 = 0.3048;
const YARDS_TO_METERS: f64 = 0.9144;
const KMH_TO_MPS: f64 = 1000.0 / 3600.0;

/// Parse a drag-model name with the engine's `DragModel::from_str` (case-insensitive; G1, G2, G5,
/// G6, G7, G8, GI, GS, RA4). Anything else, including substring forms such as "G12" or "xG7",
/// is a `ValueError` worded like the CLI's refusal of a bad `--drag-model`.
pub(crate) fn parse_drag_model(s: &str) -> PyResult<DragModel> {
    DragModel::from_str(s).ok_or_else(|| {
        PyValueError::new_err(format!(
            "invalid drag model '{s}' [possible values: g1, g2, g5, g6, g7, g8, gi, gs, ra4]"
        ))
    })
}

/// The refusal of a BC passed without the drag model it was published for: one message shape on
/// every binding, in this binding's own key names.
pub(crate) fn bc_without_model_error(bc_key: &str, value: &str, model_key: &str) -> PyErr {
    PyValueError::new_err(format!(
        "{bc_key} {value} was given without {model_key}; a BC means nothing without the drag model \
         it was published for, so pass {model_key} (g1, g2, g5, g6, g7, g8, gi, gs or ra4)."
    ))
}

/// Whether the dict names a drag model (`bc_type` or `drag_model`, not `None`).
pub(crate) fn dict_names_drag_model(d: &Bound<'_, PyDict>) -> PyResult<bool> {
    for k in ["bc_type", "drag_model"] {
        if matches!(d.get_item(k)?, Some(v) if !v.is_none()) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Refuse a dict that gives a BC (`bc`, `bc_value`, `bc_segments`, `bc_segments_data`) and no
/// drag model. A dict that gives neither keeps the documented default pair (BC 0.5, G1).
fn require_drag_model_with_bc(d: &Bound<'_, PyDict>) -> PyResult<()> {
    if dict_names_drag_model(d)? {
        return Ok(());
    }
    for k in ["bc_value", "bc", "bc_segments", "bc_segments_data"] {
        if let Some(v) = d.get_item(k)? {
            if v.is_none() {
                continue;
            }
            // An empty segment list is no BC.
            if k.starts_with("bc_segments") && v.len().map(|n| n == 0).unwrap_or(false) {
                continue;
            }
            return Err(bc_without_model_error(k, &v.str()?.to_string(), "drag_model"));
        }
    }
    Ok(())
}

/// Every key the inputs dict parser reads (canonical names and aliases), plus the two presence
/// markers `station_presence_from_dict` reads. A key outside this list is read by nothing.
pub(crate) const KNOWN_INPUT_KEYS: &[&str] = &[
    "bc_value", "bc", "bc_type", "drag_model", "bullet_mass", "bullet_weight_grains", "altitude",
    "muzzle_velocity", "muzzle_velocity_fps", "bullet_diameter", "bullet_diameter_inches",
    "twist_rate", "twist_rate_inches", "bullet_length", "bullet_length_inches", "plastic_tip_length", "plastic_tip_length_inches", "latitude",
    "bullet_cluster", "enable_advanced_effects", "bc_segments", "bc_segments_data",
    "custom_drag_table", "custom_drag_function", "is_twist_right", "is_right_twist",
    "shooting_angle", "shooting_angle_degrees", "use_rk4", "use_adaptive_rk45",
    "enable_wind_shear", "wind_shear_model", "target_distance", "zero_distance_yards",
    "muzzle_angle", "wind_speed", "wind_angle", "temperature", "pressure", "humidity",
    "enable_coriolis", "shot_direction", "use_powder_sensitivity", "powder_temp_sensitivity",
    "powder_temp", "tipoff_yaw", "tipoff_decay_distance", "ground_threshold", "caliber_inches",
    "weight_grains", "use_bc_segments", "bullet_id", "use_enhanced_spin_drift",
    "use_form_factor", "manufacturer", "bullet_model", "use_cluster_bc",
    "enable_aerodynamic_jump", "enable_trajectory_sampling", "sample_interval",
    "sample_interval_m", "sight_height", "sight_height_inches", "muzzle_height",
    "muzzle_height_inches", "target_height", "target_height_inches", "cant_angle_degrees",
    "temperature_supplied", "pressure_supplied", "wind_layers",
];

/// Levenshtein distance, early-exiting past `limit`.
fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Names a caller is likely to type that are another key's switch: `(typed, the key it means)`.
const RENAMED_KEYS: &[(&str, &str)] = &[
    ("enable_spin_drift", "use_enhanced_spin_drift"),
    ("spin_drift", "use_enhanced_spin_drift"),
];

/// Emit a `UserWarning` for every key of `d` that is not in `known`: it names the key and, when
/// a known key is within edit distance 2, the nearest one. Never raises for an unknown key
/// (callers may pass extra keys on purpose); `what` names the dict in the message.
pub(crate) fn warn_unknown_keys(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    what: &str,
    known: &[&str],
) -> PyResult<()> {
    for key in d.keys().iter() {
        let Ok(k) = key.extract::<String>() else { continue };
        if known.contains(&k.as_str()) {
            continue;
        }
        // A name another entry point of the API spells differently reads as that switch here
        // (`fast_integrate`'s `enable_spin_drift` is the dict's `use_enhanced_spin_drift`).
        let renamed = RENAMED_KEYS
            .iter()
            .find(|(wrong, right)| *wrong == k && known.contains(right))
            .map(|(_, right)| (0, *right));
        let nearest = renamed.or_else(|| {
            known
                .iter()
                .map(|c| (edit_distance(&k, c), *c))
                .filter(|(dist, _)| *dist <= 2)
                .min_by_key(|(dist, c)| (*dist, *c))
        });
        let msg = match nearest {
            Some((_, c)) => format!("{what}: unknown key '{k}' is not read; did you mean '{c}'?"),
            None => format!("{what}: unknown key '{k}' is not read"),
        };
        let msg = std::ffi::CString::new(msg).unwrap_or_default();
        PyErr::warn(py, &py.get_type::<pyo3::exceptions::PyUserWarning>(), &msg, 2)?;
    }
    Ok(())
}

/// Emit a `UserWarning` for every key of `d` in `unread` that the dict gives (a value that is not
/// `None`): a key the inputs parser knows, but that this entry point never reads because the
/// flight's state, wind or air come in as arguments instead. `channel` names where the value
/// goes (for example "the initial state"). Never raises.
pub(crate) fn warn_unread_keys(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    what: &str,
    unread: &[(&str, &str)],
) -> PyResult<()> {
    for (key, channel) in unread {
        if matches!(d.get_item(key)?, Some(v) if !v.is_none()) {
            let msg = format!("{what}: key '{key}' is not read here; give it through {channel}");
            let msg = std::ffi::CString::new(msg).unwrap_or_default();
            PyErr::warn(py, &py.get_type::<pyo3::exceptions::PyUserWarning>(), &msg, 2)?;
        }
    }
    Ok(())
}

/// The inputs-dict keys `fast_integrate` and `derivatives` never read, with the argument that
/// carries the same thing: the muzzle angle is in the state, the wind is `wind_segments`, the
/// station air is `atmo_params`.
pub(crate) const KERNEL_UNREAD_KEYS: &[(&str, &str)] = &[
    ("muzzle_angle", "the initial state"),
    ("wind_speed", "wind_segments"),
    ("wind_angle", "wind_segments"),
    ("temperature", "atmo_params"),
    ("pressure", "atmo_params"),
];

/// The refusal of a plastic tip, in inches, with the engine's own reason
/// (`stability::plastic_tip_length_refusal`, the rule every front end shares), naming this
/// binding's field. `bullet_length_inches` is the length the caller STATED, or 0.0 when it left
/// the length out: a tip needs the bullet's whole length, so the mass-based estimate is no
/// stand-in for it.
pub(crate) fn plastic_tip_refusal(tip_inches: f64, stated_length_inches: f64) -> PyResult<()> {
    match ::ballistics_engine::stability::plastic_tip_length_refusal(tip_inches, stated_length_inches) {
        None => Ok(()),
        Some(reason) => {
            let length = if stated_length_inches == 0.0 {
                "no bullet_length_inches".to_string()
            } else {
                format!("bullet_length_inches = {stated_length_inches} in")
            };
            Err(PyValueError::new_err(format!(
                "plastic_tip_length_inches = {tip_inches} in with {length}: {reason}"
            )))
        }
    }
}

/// The dict's plastic tip, inches (`plastic_tip_length_inches`, or `plastic_tip_length`, which is
/// inches too, like `bullet_length`); 0.0 without one. Refused as the engine refuses it.
fn plastic_tip_from_dict(d: &Bound<'_, PyDict>) -> PyResult<f64> {
    let tip = f64_field(d, "plastic_tip_length", Some("plastic_tip_length_inches"), 0.0)?;
    let stated_length = f64_field(d, "bullet_length", Some("bullet_length_inches"), 0.0)?;
    plastic_tip_refusal(tip, stated_length)?;
    Ok(tip)
}

/// The inputs an auto-zero solve flies: the rifle's zero on a level range, as the CLI's
/// `trajectory --auto-zero` (it builds `zero_inputs` from scratch) and the browser (it strips
/// these fields from a clone) do. The shot's `shooting_angle` and `cant_angle` and its Coriolis
/// (`enable_coriolis`, `latitude`, `shot_azimuth`) belong to the flight, not the zero: baking an
/// incline into the zero is the wrong physics and an inclined zero cannot be bracketed (MBA-1384).
/// The flight then flies the full inputs at the solved angle.
pub(crate) fn zero_solve_inputs(bi: &RustBallisticInputs) -> RustBallisticInputs {
    let mut z = bi.clone();
    z.shooting_angle = 0.0;
    z.cant_angle = 0.0;
    // The engine's own rule: Coriolis, shot bearing and (unless the Ekman shear model reads it)
    // the latitude are the shot's, not the zero's.
    z.clear_shot_coriolis();
    z
}

/// The bullet length (inches) the CLI flies when `--bullet-length` is left out: the engine's
/// mass-based estimate, `stability::estimate_bullet_length_m`. Inputs in the dict's own units
/// (diameter in inches, mass in grains).
pub(crate) fn estimated_bullet_length_in(diameter_in: f64, mass_gr: f64) -> f64 {
    let est_m = ::ballistics_engine::stability::estimate_bullet_length_m(
        diameter_in * INCHES_TO_METERS,
        mass_gr * GRAINS_TO_KG,
    );
    if est_m > 0.0 {
        est_m / INCHES_TO_METERS
    } else {
        diameter_in * 3.5
    }
}

/// The twist (inches per turn) the CLI flies when `--twist-rate` is left out: the engine's
/// Miller-inverse `stability::default_twist_inches` for this diameter, mass and muzzle
/// velocity (inches, grains, fps in; inches per turn out).
pub(crate) fn estimated_twist_in(diameter_in: f64, mass_gr: f64, velocity_fps: f64) -> f64 {
    ::ballistics_engine::stability::default_twist_inches(
        diameter_in * INCHES_TO_METERS,
        mass_gr * GRAINS_TO_KG,
        velocity_fps * FPS_TO_MPS,
    )
}

/// Mirror of ballistics_rust::geometry_mass_to_si: convert the imperial
/// geometry/mass the Python layer supplies (grains/inches) to the SI the engine
/// reads (kg/meters) and populate the imperial mirror fields. Call exactly once
/// on a freshly-extracted inputs object (NOT idempotent).
pub(crate) fn geometry_mass_to_si(inputs: &mut RustBallisticInputs) {
    if inputs.caliber_inches == 0.0 {
        inputs.caliber_inches = inputs.bullet_diameter;
    }
    if inputs.weight_grains == 0.0 {
        inputs.weight_grains = inputs.bullet_mass;
    }
    inputs.bullet_mass *= GRAINS_TO_KG;
    inputs.bullet_diameter *= INCHES_TO_METERS;
    inputs.bullet_length *= INCHES_TO_METERS;
    inputs.plastic_tip_length *= INCHES_TO_METERS;
}

/// Convert every remaining pre-SI field `ballistic_inputs_from_dict` leaves in its
/// mixed-imperial representation into the engine's native SI/radians (MBA-1295).
/// Generalizes `geometry_mass_to_si` (called internally) plus the ad hoc conversion
/// blocks previously duplicated across `calculate_zero_angle` and
/// `monte_carlo_parallel::mc_inputs_to_si`. `shooting_angle` is intentionally left
/// untouched — `ballistic_inputs_from_dict` already resolves it to radians (see the
/// module doc comment).
pub(crate) fn full_to_si(inputs: &mut RustBallisticInputs) {
    geometry_mass_to_si(inputs);
    inputs.muzzle_velocity *= FPS_TO_MPS;
    inputs.target_distance *= YARDS_TO_METERS;
    inputs.altitude *= 0.3048; // feet -> m
    inputs.sight_height *= INCHES_TO_METERS;
    inputs.muzzle_height *= INCHES_TO_METERS;
    inputs.target_height *= INCHES_TO_METERS;
    inputs.wind_speed *= KMH_TO_MPS;
    inputs.wind_angle = inputs.wind_angle.to_radians();
    inputs.muzzle_angle = inputs.muzzle_angle.to_radians();
    inputs.cant_angle = inputs.cant_angle.to_radians();
    // humidity stays a PERCENT: engine >=0.50.0 BallisticInputs.humidity_percent is a percent.
}

/// Velocity-segmented BC pairs (mach, bc) — mirrors ballistics_rust::extract_bc_segments.
/// Accepts both `[mach, bc]` lists and `(mach, bc)` tuples per row (MBA-1295: pyo3's
/// blanket tuple `FromPyObject` only accepts actual Python tuples, which would reject the
/// list-of-lists shape a JSON-decoded Flask request body actually sends).
fn extract_bc_segments(segments: &Bound<'_, PyAny>) -> PyResult<Vec<(f64, f64)>> {
    if segments.is_none() {
        return Ok(Vec::new());
    }
    let err = || {
        PyValueError::new_err("Could not extract BC segments - expected list of [mach, bc] pairs")
    };
    let rows: Vec<Vec<f64>> = segments.extract().map_err(|_| err())?;
    rows.into_iter()
        .map(|row| match row.as_slice() {
            [mach, bc] => Ok((*mach, *bc)),
            _ => Err(err()),
        })
        .collect()
}

/// Velocity-based BC segment data — mirrors ballistics_rust::extract_bc_segments_data.
fn extract_bc_segments_data(data: &Bound<'_, PyAny>) -> PyResult<Vec<BCSegmentData>> {
    let mut result = Vec::new();
    if let Ok(list) = data.downcast::<PyList>() {
        for item in list.iter() {
            if let Ok(dict) = item.downcast::<PyDict>() {
                let g = |k: &str| -> PyResult<f64> {
                    dict.get_item(k)?
                        .ok_or_else(|| PyKeyError::new_err(format!("BC segment missing {k}")))?
                        .extract::<f64>()
                };
                result.push(BCSegmentData {
                    velocity_min: g("velocity_min")?,
                    velocity_max: g("velocity_max")?,
                    bc_value: g("bc_value")?,
                });
            }
        }
    }
    Ok(result)
}

/// `wind_layers`: a list of dicts `{"height_m", "speed_mps", "direction_deg"}` (metres above the
/// ground, metres per second, the direction the wind comes FROM in degrees on the same shot-relative
/// scale as `wind_angle`: 0 = headwind, 90 = from the right). The `custom_layers` wind shear model
/// flies them; they are the wind, so they are refused beside a `wind_speed`.
fn extract_wind_layers(d: &Bound<'_, PyDict>) -> PyResult<Vec<::ballistics_engine::wind_shear::WindLayer>> {
    let Some(v) = d.get_item("wind_layers")? else { return Ok(Vec::new()) };
    if v.is_none() {
        return Ok(Vec::new());
    }
    let list = v.downcast::<PyList>().map_err(|_| {
        PyTypeError::new_err("wind_layers must be a list of {height_m, speed_mps, direction_deg} dicts")
    })?;
    let mut out = Vec::with_capacity(list.len());
    for (i, item) in list.iter().enumerate() {
        let ld = item.downcast::<PyDict>().map_err(|_| {
            PyTypeError::new_err(format!(
                "wind_layers[{i}] must be a dict with height_m, speed_mps and direction_deg"
            ))
        })?;
        for (k, _) in ld.iter() {
            let k: String = k.extract()?;
            if !matches!(k.as_str(), "height_m" | "speed_mps" | "direction_deg") {
                return Err(PyValueError::new_err(format!(
                    "wind_layers[{i}]: unknown key '{k}': a layer is {{height_m, speed_mps, direction_deg}} (metres, m/s, degrees)"
                )));
            }
        }
        let get = |key: &str| -> PyResult<f64> {
            match ld.get_item(key)? {
                Some(x) if !x.is_none() => x.extract(),
                _ => Err(PyValueError::new_err(format!("wind_layers[{i}] needs {key}"))),
            }
        };
        out.push(::ballistics_engine::wind_shear::WindLayer {
            altitude_m: get("height_m")?,
            speed_mps: get("speed_mps")?,
            direction_deg: get("direction_deg")?,
        });
    }
    Ok(out)
}

/// Optional String field (None when absent or Python None).
fn opt_string(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<String>> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract::<String>()?)),
        _ => Ok(None),
    }
}

/// f64 field with a canonical (rich) key and an optional legacy alias key; canonical wins
/// when both are present.
fn f64_field(
    d: &Bound<'_, PyDict>,
    primary: &str,
    legacy: Option<&str>,
    default: f64,
) -> PyResult<f64> {
    if let Some(v) = d.get_item(primary)? {
        if !v.is_none() {
            return v.extract();
        }
    }
    if let Some(legacy_key) = legacy {
        if let Some(v) = d.get_item(legacy_key)? {
            if !v.is_none() {
                return v.extract();
            }
        }
    }
    Ok(default)
}

/// bool field with a canonical (rich) key and an optional legacy alias key.
fn bool_field(
    d: &Bound<'_, PyDict>,
    primary: &str,
    legacy: Option<&str>,
    default: bool,
) -> PyResult<bool> {
    if let Some(v) = d.get_item(primary)? {
        if !v.is_none() {
            return v.extract();
        }
    }
    if let Some(legacy_key) = legacy {
        if let Some(v) = d.get_item(legacy_key)? {
            if !v.is_none() {
                return v.extract();
            }
        }
    }
    Ok(default)
}

/// Resolve BC drag model: canonical `bc_type` (string, strictly validated) wins; falls
/// back to the legacy `drag_model` key (a `DragModel` object OR a name string, parsed as `bc_type` is);
/// defaults to G1 (the CLI's) when neither is present.
fn resolve_bc_type(d: &Bound<'_, PyDict>) -> PyResult<(DragModel, String)> {
    if let Some(v) = d.get_item("bc_type")? {
        if !v.is_none() {
            let s: String = v.extract()?;
            let dm = parse_drag_model(&s)?;
            return Ok((dm, format!("{dm:?}")));
        }
    }
    if let Some(v) = d.get_item("drag_model")? {
        if !v.is_none() {
            if let Ok(pdm) = v.extract::<crate::PyDragModel>() {
                let dm = pdm.inner;
                return Ok((dm, format!("{dm:?}")));
            }
            let s: String = v.extract()?;
            let dm = parse_drag_model(&s)?;
            return Ok((dm, format!("{dm:?}")));
        }
    }
    // The CLI's `--drag-model` default.
    Ok((DragModel::G1, "G1".to_string()))
}

/// Resolve a custom drag table. Two dict shapes are accepted, checked in order:
///   1. `custom_drag_table`: a list of `[mach, cd]` pairs, VALIDATED via
///      `DragTable::try_new` (equal-length axes, >=2 points, ascending finite Mach,
///      finite positive Cd) — parse errors surface as `ValueError`. (MBA-1295)
///   2. `custom_drag_function`: `{"mach_numbers": [...], "drag_coefficients": [...]}`,
///      the pre-existing UNVALIDATED path (silently ignored on malformed input, matching
///      historical behavior).
fn resolve_custom_drag_table(d: &Bound<'_, PyDict>) -> PyResult<Option<DragTable>> {
    if let Some(v) = d.get_item("custom_drag_table")? {
        if !v.is_none() {
            // Extract each row as `Vec<f64>` (accepts BOTH `[mach, cd]` lists and
            // `(mach, cd)` tuples — pyo3's blanket tuple `FromPyObject` only accepts
            // actual Python tuples, which would reject the more natural JSON-shaped
            // list-of-lists a Flask/JSON caller sends).
            let err = || {
                PyValueError::new_err(
                    "custom_drag_table must be a list of [mach, cd] pairs (>=2 points)",
                )
            };
            let rows: Vec<Vec<f64>> = v.extract().map_err(|_| err())?;
            let mut mach = Vec::with_capacity(rows.len());
            let mut cd = Vec::with_capacity(rows.len());
            for row in rows {
                match row.as_slice() {
                    [m, c] => {
                        mach.push(*m);
                        cd.push(*c);
                    }
                    _ => return Err(err()),
                }
            }
            let table = DragTable::try_new(mach, cd).map_err(PyValueError::new_err)?;
            return Ok(Some(table));
        }
    }
    if let Some(cdm) = d.get_item("custom_drag_function")? {
        if !cdm.is_none() {
            if let Ok(dict) = cdm.downcast::<PyDict>() {
                let mach = dict
                    .get_item("mach_numbers")?
                    .and_then(|v| v.extract::<Vec<f64>>().ok());
                let cd = dict
                    .get_item("drag_coefficients")?
                    .and_then(|v| v.extract::<Vec<f64>>().ok());
                if let (Some(m), Some(c)) = (mach, cd) {
                    if m.len() == c.len() && !m.is_empty() {
                        return Ok(Some(DragTable::new(m, c)));
                    }
                }
            }
        }
    }
    Ok(None)
}

/// Resolve `shooting_angle` (radians): the canonical rich key is already radians
/// (pre-existing convention); the legacy `shooting_angle_degrees` alias is degrees and is
/// converted immediately since there is no later pass that would do it.
///
/// The dict's other angles (`wind_angle`, `muzzle_angle`, `shot_direction`) are degrees, so
/// `shooting_angle=20` written as degrees flew 20 radians (a 1145.9 degree slope) with no
/// message. A `shooting_angle` steeper than straight up or down (a quarter turn) can only be
/// that mistake, so it warns, naming `shooting_angle_degrees`. The value still flies as given;
/// under `-W error` the warning raises.
fn resolve_shooting_angle(d: &Bound<'_, PyDict>) -> PyResult<f64> {
    if let Some(v) = d.get_item("shooting_angle")? {
        if !v.is_none() {
            let rad: f64 = v.extract()?;
            if rad.is_finite() && rad.abs() > std::f64::consts::FRAC_PI_2 {
                let msg = format!(
                    "BallisticInputs.from_dict: shooting_angle = {rad} is read in radians \
                     ({:.1} degrees, more than a quarter turn), while the dict's other angles \
                     are degrees. If you meant {rad} degrees, give shooting_angle_degrees={rad}.",
                    rad.to_degrees()
                );
                let msg = std::ffi::CString::new(msg).unwrap_or_default();
                let py = d.py();
                PyErr::warn(py, &py.get_type::<pyo3::exceptions::PyUserWarning>(), &msg, 2)?;
            }
            return Ok(rad);
        }
    }
    if let Some(v) = d.get_item("shooting_angle_degrees")? {
        if !v.is_none() {
            let deg: f64 = v.extract()?;
            return Ok(deg.to_radians());
        }
    }
    Ok(0.0)
}

/// The model `enable_wind_shear` turns on when the dict names none: the CLI's default
/// `--wind-shear-model` and the profile the C ABI names, since neither lets a caller ask for
/// shear without getting one.
const DEFAULT_WIND_SHEAR_MODEL: &str = "power_law";

/// Resolve `wind_shear_model`. A model the dict names, `"none"` included, is kept exactly as
/// given. When the key is absent (or None) the default follows the flag: `"power_law"` when
/// `enable_wind_shear` is set, `"none"` when it is not.
///
/// The omitted model used to default to `"none"` whatever the flag said, and the engine's
/// solvers disagreed about what that meant: `TrajectorySolver` fell back to the power law,
/// while `fast_integrate`, `derivatives` and the fast Monte Carlo kernel applied no shear.
/// From engine 0.49.0 `TrajectorySolver` reads `"none"` as no shear as well, so without this
/// default a dict that only set the flag would get no shear on any path.
fn resolve_wind_shear_model(d: &Bound<'_, PyDict>, enable_wind_shear: bool) -> PyResult<String> {
    Ok(match opt_string(d, "wind_shear_model")? {
        Some(model) => {
            // The CLI's `--wind-shear-model` names and aliases (clap `WindShearModelArg`),
            // matched case-insensitively, stored as the canonical name.
            let canonical = match model.to_lowercase().as_str() {
                "none" => "none",
                "logarithmic" => "logarithmic",
                "power_law" | "power-law" | "powerlaw" | "exponential" => "power_law",
                "ekman_spiral" | "ekman-spiral" | "ekman" => "ekman_spiral",
                "custom_layers" | "custom-layers" | "custom" => "custom_layers",
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "invalid value '{model}' for 'wind_shear_model' [possible values: {}]",
                        WIND_SHEAR_MODELS.join(", ")
                    )))
                }
            };
            canonical.to_string()
        }
        None if enable_wind_shear => DEFAULT_WIND_SHEAR_MODEL.to_string(),
        None => "none".to_string(),
    })
}

/// The CLI's `--wind-shear-model` canonical names (aliases `power-law`, `powerlaw`, `exponential`,
/// `ekman-spiral`, `ekman`, `custom-layers`, `custom` are accepted too).
const WIND_SHEAR_MODELS: [&str; 5] = ["none", "logarithmic", "power_law", "ekman_spiral", "custom_layers"];

/// Whether the dict's `value_key` (`temperature` or `pressure`) is a reading the caller
/// supplied. The optional bool `marker_key` decides when it is present and not `None`, so a
/// caller that always sends every value key can say which ones the user actually entered.
/// Otherwise the value is a reading when its key is present and not `None`, or when the caller
/// supplies it per run as a sampled parameter (`sampled`).
fn reading_supplied(
    d: &Bound<'_, PyDict>,
    value_key: &str,
    marker_key: &str,
    sampled: bool,
) -> PyResult<bool> {
    if let Some(marker) = d.get_item(marker_key)? {
        if !marker.is_none() {
            return marker.extract::<bool>().map_err(|_| {
                PyTypeError::new_err(format!(
                    "{marker_key} must be a bool, got {}",
                    marker.get_type().name().map(|n| n.to_string()).unwrap_or_default()
                ))
            });
        }
    }
    Ok(sampled || matches!(d.get_item(value_key)?, Some(v) if !v.is_none()))
}

/// Which of the dict's station `temperature` / `pressure` are readings (engine 0.49.0): see
/// `reading_supplied`. `sampled_keys` are the parameter names a Monte Carlo caller sets per
/// run; a sampled `temperature` or `pressure` is a value the caller supplied, like the key.
///
/// A value that is not a reading keeps the engine's legacy rule, so a dict with neither key
/// (or with both markers false) flies exactly what it always has: at a real altitude a value
/// within 0.1 °C of 15 °C or 0.5 hPa of 1013.25 hPa becomes the ICAO standard value. A reading
/// flies exactly as given.
pub(crate) fn station_presence_from_dict(
    d: &Bound<'_, PyDict>,
    sampled_keys: &[String],
) -> PyResult<StationAtmospherePresence> {
    let sampled = |key: &str| sampled_keys.iter().any(|k| k == key);
    Ok(StationAtmospherePresence::new(
        reading_supplied(d, "temperature", "temperature_supplied", sampled("temperature"))?,
        reading_supplied(d, "pressure", "pressure_supplied", sampled("pressure"))?,
    ))
}

/// `ballistic_inputs_from_dict` plus which of the dict's station temperature and pressure are
/// readings (`station_presence_from_dict`). Every entry point that flies the dict's own
/// atmosphere uses this, so a typed reading is never swapped for standard air.
pub(crate) fn ballistic_inputs_and_presence_from_dict(
    d: &Bound<'_, PyDict>,
) -> PyResult<(RustBallisticInputs, StationAtmospherePresence)> {
    let inputs = ballistic_inputs_from_dict(d)?;
    let presence = station_presence_from_dict(d, &[])?;
    Ok((inputs, presence))
}

/// The refusal of `enable_coriolis` without a `latitude`, in this binding's key names: the engine
/// applies Coriolis only with a latitude, so the flag alone flew no Coriolis and said nothing.
/// Engine 0.53.0 refuses the CLI's `--enable-coriolis` without `--latitude` the same way
/// (`terminal_commands::CORIOLIS_NEEDS_LATITUDE`).
pub(crate) const CORIOLIS_NEEDS_LATITUDE: &str =
    "enable_coriolis needs latitude: the Coriolis deflection follows from the latitude, which has \
     no default; add latitude in degrees (and shot_direction in degrees, else the shot is taken \
     as due north)";

/// Build a full engine `BallisticInputs` from an inputs dict, accepting BOTH the rich
/// ballistics_rust-derived keys and the legacy `PyBallisticInputs` imperial keys (see the
/// module doc comment for the full alias table and unit conventions). No fields are
/// hard-required; every field falls back to a sensible default (relaxed from the historical
/// fast-path contract, which raised `PyKeyError` on a handful of missing keys).
///
/// `temperature` (°C) and `pressure` (hPa) default to 15.0 / 1013.25 when absent. The
/// returned struct cannot say whether they were given; an entry point that flies them uses
/// `ballistic_inputs_and_presence_from_dict` instead.
pub(crate) fn ballistic_inputs_from_dict(d: &Bound<'_, PyDict>) -> PyResult<RustBallisticInputs> {
    ballistic_inputs_from_dict_sampling(d, &[])
}

/// `ballistic_inputs_from_dict` for a Monte Carlo base dict: `sampled_keys` are the parameter
/// names the caller sets per run, so a sampled `latitude` is a latitude the dict gives.
pub(crate) fn ballistic_inputs_from_dict_sampling(
    d: &Bound<'_, PyDict>,
    sampled_keys: &[String],
) -> PyResult<RustBallisticInputs> {
    warn_unknown_keys(d.py(), d, "inputs dict", KNOWN_INPUT_KEYS)?;
    require_drag_model_with_bc(d)?;
    macro_rules! opt {
        ($key:literal, $default:expr) => {
            match d.get_item($key)? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => $default,
            }
        };
    }

    // Inputs no solver here reads are refused when they ask for something, never dropped.
    if opt!("use_form_factor", false) {
        return Err(PyValueError::new_err(
            "use_form_factor has no effect: no solver reads the form factor (MBA-1184); leave it out or pass False",
        ));
    }
    if opt!("use_cluster_bc", false) || matches!(d.get_item("bullet_cluster")?, Some(v) if !v.is_none()) {
        return Err(PyValueError::new_err(
            "use_cluster_bc / bullet_cluster have no effect in this binding: only the CLI applies the cluster BC correction; leave them out",
        ));
    }

    let bc_value = f64_field(d, "bc_value", Some("bc"), 0.5)?;
    let (bc_type_enum, bc_type_str) = resolve_bc_type(d)?;
    let bullet_mass = f64_field(d, "bullet_mass", Some("bullet_weight_grains"), 168.0)?;
    let altitude = f64_field(d, "altitude", None, 0.0)?;
    let muzzle_velocity = f64_field(d, "muzzle_velocity", Some("muzzle_velocity_fps"), 2650.0)?;
    let bullet_diameter = f64_field(d, "bullet_diameter", Some("bullet_diameter_inches"), 0.308)?;

    for (mirror, own, own_name) in [
        ("caliber_inches", bullet_diameter, "bullet_diameter"),
        ("weight_grains", bullet_mass, "bullet_mass"),
    ] {
        if let Some(m) = d.get_item(mirror)? {
            if !m.is_none() {
                let m: f64 = m.extract()?;
                if m != 0.0 && (m - own).abs() > 1e-9 * own.abs().max(1.0) {
                    return Err(PyValueError::new_err(format!(
                        "{mirror} {m} conflicts with {own_name} {own}: the engine reads {own_name} and recomputes {mirror} from it; pass only {own_name}"
                    )));
                }
            }
        }
    }
    let latitude: Option<f64> = match d.get_item("latitude")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let enable_advanced_effects: bool = opt!("enable_advanced_effects", false);
    // Coriolis is independent of advanced effects (engine 0.21.2+): default to the
    // historical derivation, but let callers request Coriolis-only via the dict key. A request
    // with no latitude, given or sampled, is refused: it flew no Coriolis.
    let enable_coriolis: bool = opt!("enable_coriolis", enable_advanced_effects && latitude.is_some());
    if enable_coriolis && latitude.is_none() && !sampled_keys.iter().any(|k| k == "latitude") {
        return Err(PyValueError::new_err(CORIOLIS_NEEDS_LATITUDE));
    }

    let bc_segments = match d.get_item("bc_segments")? {
        Some(s) if !s.is_none() => {
            let v = extract_bc_segments(&s)?;
            if v.is_empty() {
                None
            } else {
                Some(v)
            }
        }
        _ => None,
    };
    let bc_segments_data = match d.get_item("bc_segments_data")? {
        Some(s) if !s.is_none() => {
            let v = extract_bc_segments_data(&s)?;
            if v.is_empty() {
                None
            } else {
                Some(v)
            }
        }
        _ => None,
    };
    let custom_drag_table = resolve_custom_drag_table(d)?;
    let is_twist_right = bool_field(d, "is_twist_right", Some("is_right_twist"), true)?;
    let shooting_angle = resolve_shooting_angle(d)?;
    let use_rk4: bool = opt!("use_rk4", true);
    let enable_wind_shear: bool = opt!("enable_wind_shear", false);
    let wind_shear_model = resolve_wind_shear_model(d, enable_wind_shear)?;

    Ok(RustBallisticInputs {
        bc_value,
        bc_type: bc_type_enum,
        bullet_mass,
        muzzle_velocity,
        altitude,
        // Left out, the twist and length are the CLI's: the engine's Miller-inverse twist and
        // mass-based length estimate for this bullet and velocity.
        twist_rate: f64_field(
            d,
            "twist_rate",
            Some("twist_rate_inches"),
            estimated_twist_in(bullet_diameter, bullet_mass, muzzle_velocity),
        )?,
        bullet_length: f64_field(
            d,
            "bullet_length",
            Some("bullet_length_inches"),
            estimated_bullet_length_in(bullet_diameter, bullet_mass),
        )?,
        bullet_diameter,
        plastic_tip_length: plastic_tip_from_dict(d)?,
        target_distance: f64_field(d, "target_distance", Some("zero_distance_yards"), 100.0)?,
        muzzle_angle: opt!("muzzle_angle", 0.0),
        wind_speed: opt!("wind_speed", 0.0),
        wind_angle: opt!("wind_angle", 0.0),
        temperature: opt!("temperature", 15.0),
        pressure: opt!("pressure", 1013.25),
        // Omitted humidity is the engine's 50 % default (was 0 % before the 0.50.0 migration).
        humidity_percent: opt!("humidity", ::ballistics_engine::DEFAULT_HUMIDITY_PERCENT),
        latitude,
        enable_advanced_effects,
        enable_magnus: enable_advanced_effects,
        enable_coriolis,
        is_twist_right,
        shooting_angle,
        azimuth_angle: 0.0,
        // Coriolis firing bearing (engine 0.21.0+): degrees, 0=N, 90=E. Drives the
        // Eotvos vertical term + lateral azimuth on the fast/MC path.
        shot_azimuth: opt!("shot_direction", 0.0_f64).to_radians(),
        use_powder_sensitivity: opt!("use_powder_sensitivity", false),
        // With `use_powder_sensitivity` on and these left out, the CLI's: 1 fps per degF
        // (0.54864 m/s per degC), stated velocity measured at 70 degF (21.1111 degC).
        // `powder_temp_sensitivity` is m/s per degC and `powder_temp` degC, as the engine reads them.
        powder_temp_sensitivity: opt!("powder_temp_sensitivity", 0.54864),
        powder_temp: opt!("powder_temp", (70.0 - 32.0) * 5.0 / 9.0),
        tipoff_yaw: opt!("tipoff_yaw", 0.0),
        tipoff_decay_distance: opt!("tipoff_decay_distance", 50.0),
        ground_threshold: opt!("ground_threshold", -100.0),
        bc_segments,
        caliber_inches: opt!("caliber_inches", 0.0),
        weight_grains: opt!("weight_grains", 0.0),
        use_bc_segments: opt!("use_bc_segments", false),
        bullet_id: opt_string(d, "bullet_id")?,
        bc_segments_data,
        // MBA-1134: enable the engine's canonical Litz spin drift on the fast path when the
        // caller requests advanced effects (mirrors enable_magnus above and the CLI). Honor
        // an explicit request if the caller sets it, otherwise derive from
        // enable_advanced_effects.
        use_enhanced_spin_drift: opt!("use_enhanced_spin_drift", enable_advanced_effects),
        use_form_factor: false,
        manufacturer: opt_string(d, "manufacturer")?,
        bullet_model: opt_string(d, "bullet_model")?,
        enable_wind_shear,
        wind_shear_model,
        wind_layers: extract_wind_layers(d)?,
        use_cluster_bc: false,
        bullet_cluster: None,
        custom_drag_table,
        bc_type_str: Some(bc_type_str),
        enable_pitch_damping: false,
        enable_precession_nutation: false,
        enable_aerodynamic_jump: opt!("enable_aerodynamic_jump", false),
        // MBA-1295: previously hardcoded true/false regardless of dict content; now
        // dict-overridable (same defaults, so absent-key callers are unaffected).
        // The CLI integrates with adaptive RK45. Adaptive needs RK4 on, so with RK4 switched
        // off and nothing said about adaptive, the flight is the Euler one `use_rk4=False` asks for.
        use_rk4,
        use_adaptive_rk45: opt!("use_adaptive_rk45", use_rk4),
        // MBA-1295: previously hardcoded false/10.0 regardless of dict content.
        enable_trajectory_sampling: opt!("enable_trajectory_sampling", false),
        sample_interval: f64_field(d, "sample_interval", Some("sample_interval_m"), 10.0)?,
        // MBA-1295: previously hardcoded 0.0 regardless of dict content, so sight/muzzle/
        // target heights were silently unsettable on the fast path. sight_height keeps the
        // CLI's 2 INCHES (`ballistics zero` / `trajectory --auto-zero` with `--sight-height` left out;
        // it was 1.5); monte_carlo_parallel re-zeroes all three
        // datum fields at its own boundary to stay bore-relative (see mc_inputs_to_si).
        sight_height: f64_field(d, "sight_height", Some("sight_height_inches"), 2.0)?,
        muzzle_height: f64_field(d, "muzzle_height", Some("muzzle_height_inches"), 0.0)?,
        target_height: f64_field(d, "target_height", Some("target_height_inches"), 0.0)?,
        // MBA-1295: rifle cant, degrees pre-SI (converted to radians by `full_to_si`); no
        // prior rich-key equivalent existed.
        cant_angle: f64_field(d, "cant_angle_degrees", None, 0.0)?,
        ..Default::default()
    })
}
