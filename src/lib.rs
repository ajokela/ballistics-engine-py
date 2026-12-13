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

// Common, intentional patterns in PyO3 wrappers: many-arg pyfunctions mirroring
// the Python API, and `default() + override-if-present` dict extraction.
#![allow(clippy::too_many_arguments)]
#![allow(clippy::field_reassign_with_default)]

use pyo3::prelude::*;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::types::PyDict;
use ::ballistics_engine::{
    DragModel, BallisticInputs as RustBallisticInputs,
    WindConditions as RustWindConditions,
    AtmosphericConditions as RustAtmosphericConditions,
    StationAtmospherePresence,
    TrajectorySolver as RustTrajectorySolver,
    TrajectoryResult as RustTrajectoryResult,
    TrajectoryPoint as RustTrajectoryPoint,
};
// The engine's exact unit factors (0.53.0): every conversion here uses one of them, never a
// rounded copy.
use ::ballistics_engine::constants::{HPA_PER_INHG, JOULES_PER_FOOT_POUND, STANDARD_PRESSURE_INHG};

mod bridge;
mod effects;
mod fast;
mod helpers;
mod inputs;
mod montecarlo;
mod refusal;

// Unit conversion constants
const GRAINS_TO_KG: f64 = 0.00006479891;
const FPS_TO_MPS: f64 = 0.3048;
const YARDS_TO_METERS: f64 = 0.9144;
const INCHES_TO_METERS: f64 = 0.0254;
const MPH_TO_MPS: f64 = 0.44704;
const DEGREES_TO_RADIANS: f64 = std::f64::consts::PI / 180.0;

/// Python wrapper for DragModel enum
#[pyclass(name = "DragModel")]
#[derive(Clone)]
pub struct PyDragModel {
    pub(crate) inner: DragModel,
}

#[pymethods]
impl PyDragModel {
    #[staticmethod]
    fn g1() -> Self {
        PyDragModel { inner: DragModel::G1 }
    }

    #[staticmethod]
    fn g7() -> Self {
        PyDragModel { inner: DragModel::G7 }
    }

    #[staticmethod]
    fn g8() -> Self {
        PyDragModel { inner: DragModel::G8 }
    }

    #[staticmethod]
    fn g2() -> Self {
        PyDragModel { inner: DragModel::G2 }
    }

    #[staticmethod]
    fn g5() -> Self {
        PyDragModel { inner: DragModel::G5 }
    }

    #[staticmethod]
    fn g6() -> Self {
        PyDragModel { inner: DragModel::G6 }
    }

    #[staticmethod]
    fn gi() -> Self {
        PyDragModel { inner: DragModel::GI }
    }

    #[staticmethod]
    fn gs() -> Self {
        PyDragModel { inner: DragModel::GS }
    }

    #[staticmethod]
    fn ra4() -> Self {
        PyDragModel { inner: DragModel::RA4 }
    }

    /// Parse a name (case-insensitive: G1, G2, G5, G6, G7, G8, GI, GS, RA4); anything else is a
    /// `ValueError`.
    #[staticmethod]
    fn from_name(name: &str) -> PyResult<Self> {
        Ok(PyDragModel { inner: crate::inputs::parse_drag_model(name)? })
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

/// Wind conditions
#[pyclass(name = "WindConditions")]
#[derive(Clone)]
pub struct PyWindConditions {
    #[pyo3(get, set)]
    pub speed_mph: f64,
    #[pyo3(get, set)]
    pub direction_degrees: f64,
    /// Vertical wind component, m/s (engine-native unit — no imperial conversion, matching
    /// its documented convention). Positive = updraft (raises POI downrange). Default 0.0.
    /// (MBA-1295, wrapping the ballistics-engine 0.24.0 / MBA-728 field.)
    #[pyo3(get, set)]
    pub vertical_speed_mps: f64,
}

#[pymethods]
impl PyWindConditions {
    #[new]
    #[pyo3(signature = (speed_mph=0.0, direction_degrees=0.0, vertical_speed_mps=0.0))]
    fn new(speed_mph: f64, direction_degrees: f64, vertical_speed_mps: f64) -> Self {
        PyWindConditions {
            speed_mph,
            direction_degrees,
            vertical_speed_mps,
        }
    }
}

impl PyWindConditions {
    fn to_rust(&self) -> RustWindConditions {
        RustWindConditions {
            speed: self.speed_mph * MPH_TO_MPS,
            direction: self.direction_degrees * DEGREES_TO_RADIANS,
            vertical_speed: self.vertical_speed_mps,
        }
    }
}

/// The temperature `AtmosphericConditions` stores when none is given, °F.
const DEFAULT_TEMPERATURE_F: f64 = 59.0;
/// The station pressure `AtmosphericConditions` stores when none is given, inHg: the ICAO
/// standard 1013.25 hPa (29.921256 inHg), the engine's omitted imperial pressure since 0.53.0.
/// It was 29.92 inHg (1013.2079 hPa), so the same shot flew different air through this class and
/// through a dict, which has always left its pressure at 1013.25 hPa.
const DEFAULT_PRESSURE_INHG: f64 = STANDARD_PRESSURE_INHG;

/// Atmospheric conditions at the shooter.
///
/// `temperature_f` and `pressure_inhg` (absolute station pressure) are readings: pass them when
/// you have them and leave them out (or pass `None`) when you do not. A reading flies exactly as
/// given, whatever its value and whatever the altitude, so a real 59 °F or 29.92 inHg at
/// 5000 ft is flown as 59 °F or 29.92 inHg. A value left out reads back as the ICAO sea-level
/// default, 59 °F / 29.921256 inHg (15 °C / 1013.25 hPa), but is not a reading: above 1 m of
/// altitude it flies the ICAO standard air at `altitude_feet`, as every omitted value always has.
///
/// `temperature_supplied` and `pressure_supplied` record which values are readings. The
/// constructor sets each one when its value is given, and assigning `temperature_f` or
/// `pressure_inhg` sets it too. Both can be set directly, for a caller that always passes a
/// value and keeps its own record of which ones the user entered.
#[pyclass(name = "AtmosphericConditions")]
#[derive(Clone)]
pub struct PyAtmosphericConditions {
    temperature_f: f64,
    pressure_inhg: f64,
    #[pyo3(get, set)]
    pub humidity_percent: f64,
    #[pyo3(get, set)]
    pub altitude_feet: f64,
    /// Whether `temperature_f` is a reading the caller supplied.
    #[pyo3(get, set)]
    pub temperature_supplied: bool,
    /// Whether `pressure_inhg` is a reading the caller supplied.
    #[pyo3(get, set)]
    pub pressure_supplied: bool,
}

#[pymethods]
impl PyAtmosphericConditions {
    #[new]
    #[pyo3(signature = (temperature_f=None, pressure_inhg=None, humidity_percent=50.0, altitude_feet=0.0))]
    fn new(
        temperature_f: Option<f64>,
        pressure_inhg: Option<f64>,
        humidity_percent: f64,
        altitude_feet: f64,
    ) -> Self {
        PyAtmosphericConditions {
            temperature_f: temperature_f.unwrap_or(DEFAULT_TEMPERATURE_F),
            pressure_inhg: pressure_inhg.unwrap_or(DEFAULT_PRESSURE_INHG),
            humidity_percent,
            altitude_feet,
            temperature_supplied: temperature_f.is_some(),
            pressure_supplied: pressure_inhg.is_some(),
        }
    }

    /// Station temperature, °F (59 when none was given).
    #[getter]
    fn temperature_f(&self) -> f64 {
        self.temperature_f
    }
    /// Assigning a temperature makes it a reading (`temperature_supplied` becomes true).
    #[setter]
    fn set_temperature_f(&mut self, v: f64) {
        self.temperature_f = v;
        self.temperature_supplied = true;
    }

    /// Absolute station pressure, inHg (29.921256, the ICAO 1013.25 hPa, when none was given).
    #[getter]
    fn pressure_inhg(&self) -> f64 {
        self.pressure_inhg
    }
    /// Assigning a pressure makes it a reading (`pressure_supplied` becomes true).
    #[setter]
    fn set_pressure_inhg(&mut self, v: f64) {
        self.pressure_inhg = v;
        self.pressure_supplied = true;
    }
}

impl PyAtmosphericConditions {
    fn to_rust(&self) -> RustAtmosphericConditions {
        RustAtmosphericConditions {
            temperature: (self.temperature_f - 32.0) * 5.0 / 9.0,  // F to C
            pressure: self.pressure_inhg * HPA_PER_INHG,  // inHg to hPa
            humidity: self.humidity_percent,
            altitude: self.altitude_feet * 0.3048,  // feet to meters
        }
    }

    /// Which of the temperature and pressure the engine must fly as readings.
    pub(crate) fn presence(&self) -> StationAtmospherePresence {
        StationAtmospherePresence::new(self.temperature_supplied, self.pressure_supplied)
    }
}

/// Trajectory point
#[pyclass(name = "TrajectoryPoint")]
pub struct PyTrajectoryPoint {
    #[pyo3(get)]
    pub time: f64,
    #[pyo3(get)]
    pub x: f64,  // yards
    #[pyo3(get)]
    pub y: f64,  // yards
    #[pyo3(get)]
    pub z: f64,  // yards
    #[pyo3(get)]
    pub velocity_fps: f64,
    #[pyo3(get)]
    pub energy_ftlbs: f64,
    /// Inches the bullet is BELOW the line of sight at this point (negative = above it), the
    /// same sign as the engine's sampled `drop_m`. The line of sight is horizontal at
    /// `muzzle_height + sight_height`, so a bullet zeroed on it reads 0.00 at the zero
    /// distance. `y`, unlike it, is the height on a scale where the muzzle sits at
    /// `muzzle_height` (0 by default).
    #[pyo3(get)]
    pub drop_inches: f64,
}

impl PyTrajectoryPoint {
    fn from_rust(point: &RustTrajectoryPoint, bullet_mass_kg: f64, line_of_sight_m: f64) -> Self {
        let vel_fps = point.velocity_magnitude / FPS_TO_MPS;
        let energy_ftlbs = 0.5 * bullet_mass_kg * point.velocity_magnitude * point.velocity_magnitude / JOULES_PER_FOOT_POUND;

        PyTrajectoryPoint {
            time: point.time,
            x: point.position.x / YARDS_TO_METERS,
            y: point.position.y / YARDS_TO_METERS,
            z: point.position.z / YARDS_TO_METERS,
            velocity_fps: vel_fps,
            energy_ftlbs,
            drop_inches: (line_of_sight_m - point.position.y) / INCHES_TO_METERS,
        }
    }
}

/// Trajectory result
#[pyclass(name = "TrajectoryResult")]
pub struct PyTrajectoryResult {
    #[pyo3(get)]
    pub max_range_yards: f64,
    #[pyo3(get)]
    pub max_height_yards: f64,
    #[pyo3(get)]
    pub time_of_flight: f64,
    #[pyo3(get)]
    pub impact_velocity_fps: f64,
    #[pyo3(get)]
    pub impact_energy_ftlbs: f64,
    #[pyo3(get)]
    pub points: Vec<Py<PyTrajectoryPoint>>,
    /// Regular-interval trajectory samples (MBA-1295), populated only when
    /// `enable_trajectory_sampling` is set on the inputs; `None` otherwise. Each row is a
    /// dict: `{distance_m, drop_m, wind_drift_m, velocity_mps, energy_j, time_s, flags}`
    /// (SI units, matching the engine's `TrajectorySample`; `flags` is a list of strings
    /// such as `"apex"` / `"mach_transition"` / `"zero_crossing"`).
    #[pyo3(get)]
    pub sampled_points: Option<Vec<Py<PyDict>>>,
    /// With `enable_trajectory_sampling`: the exact downrange distances (meters, ascending) where
    /// the path crosses the line of sight, found on the solver's dense trajectory. The sampled
    /// rows flag the sample nearest each `"zero_crossing"`; a coarse `sample_interval_m` can put
    /// two crossings between the same two samples, so these are the distances to quote. Empty
    /// without sampling and when the path never crosses the line.
    #[pyo3(get)]
    pub line_of_sight_crossings_m: Vec<f64>,
    /// Mach number when the projectile enters the transonic regime, if it does (MBA-1295
    /// passthrough of `TrajectoryResult::transonic_mach`).
    #[pyo3(get)]
    pub transonic_mach: Option<f64>,
}

impl PyTrajectoryResult {
    fn from_rust(
        result: RustTrajectoryResult,
        bullet_mass_kg: f64,
        line_of_sight_m: f64,
        py: Python,
    ) -> PyResult<Self> {
        let points: PyResult<Vec<Py<PyTrajectoryPoint>>> = result.points.iter()
            .map(|pt| {
                let py_point = PyTrajectoryPoint::from_rust(pt, bullet_mass_kg, line_of_sight_m);
                Py::new(py, py_point)
            })
            .collect();

        let sampled_points = match &result.sampled_points {
            Some(samples) => {
                let mut rows = Vec::with_capacity(samples.len());
                for s in samples {
                    let row = PyDict::new(py);
                    row.set_item("distance_m", s.distance_m)?;
                    row.set_item("drop_m", s.drop_m)?;
                    row.set_item("wind_drift_m", s.wind_drift_m)?;
                    row.set_item("velocity_mps", s.velocity_mps)?;
                    row.set_item("energy_j", s.energy_j)?;
                    row.set_item("time_s", s.time_s)?;
                    let flags: Vec<String> = s.flags.iter().map(|f| f.to_string()).collect();
                    row.set_item("flags", flags)?;
                    rows.push(row.unbind());
                }
                Some(rows)
            }
            None => None,
        };

        Ok(PyTrajectoryResult {
            max_range_yards: result.max_range / YARDS_TO_METERS,
            max_height_yards: result.max_height / YARDS_TO_METERS,
            time_of_flight: result.time_of_flight,
            impact_velocity_fps: result.impact_velocity / FPS_TO_MPS,
            impact_energy_ftlbs: result.impact_energy / JOULES_PER_FOOT_POUND,
            points: points?,
            sampled_points,
            line_of_sight_crossings_m: result.line_of_sight_crossings_m.clone(),
            transonic_mach: result.transonic_mach,
        })
    }
}

/// Ballistic calculation inputs.
///
/// MBA-1295: internally wraps the full engine `BallisticInputs` (in SI/radians) as the
/// single source of truth, so every field the shared rich-dict parser (`inputs.rs`) can
/// populate — cant angle, trajectory sampling, wind shear, BC segments, custom drag
/// tables, Coriolis, ... — survives round-trips through `TrajectorySolver`, not just the
/// original 10-field imperial subset. The legacy imperial getters/setters below
/// (`bc`, `bullet_weight_grains`, `muzzle_velocity_fps`, ...) are computed properties over
/// `inner`, so `inputs.bc = 0.6` and `BallisticInputs.from_dict({"bc": 0.6, ...})` write
/// the same field and can never desync.
///
/// A BC is never flown without the drag model it was published for: `bc` given without
/// `drag_model` (a `DragModel` or a name) raises `ValueError`; neither given is the default
/// pair, BC 0.5 on G1 (the CLI's `-b` without `--drag-model` is G1 too, but the CLI is not
/// changed by this rule). Defaults of the constructor, each the CLI's (`ballistics
/// trajectory`) where the CLI has one: `sight_height_inches` 2.0, adaptive RK45, no form factor, a
/// level bore, and a `twist_rate_inches` / `bullet_length_inches` left out are the engine's
/// Miller-inverse twist and mass-based length for this bullet and velocity (as the CLI's when
/// `--twist-rate` / `--bullet-length` are omitted); they are worked out when the object is
/// built and do not follow later changes to the weight, diameter or velocity. The CLI requires
/// the bullet and velocity, so the default pair `bc` 0.5 / G1, `bullet_weight_grains` 168, `muzzle_velocity_fps`
/// 2650, `bullet_diameter_inches` 0.308 and `zero_distance_yards` 100 are this binding's own.
#[pyclass(name = "BallisticInputs")]
#[derive(Clone)]
pub struct PyBallisticInputs {
    pub(crate) inner: RustBallisticInputs,
    /// The wind a `from_dict` dict named (`wind_speed` km/h, `wind_angle` degrees), flown by a
    /// `TrajectorySolver` built without a `wind` argument. `None` for a dict that named none
    /// and for the constructor.
    pub(crate) dict_wind: Option<RustWindConditions>,
    /// The air a `from_dict` dict named (`temperature`, `pressure`, `humidity`, `altitude`) and
    /// which of its temperature and pressure are readings, flown by a `TrajectorySolver` built
    /// without an `atmosphere` argument. `None` for a dict that named none and for the constructor.
    pub(crate) dict_atmo: Option<(RustAtmosphericConditions, StationAtmospherePresence)>,
}

#[pymethods]
impl PyBallisticInputs {
    #[new]
    #[pyo3(signature = (
        bc=None,
        bullet_weight_grains=168.0,
        muzzle_velocity_fps=2650.0,
        bullet_diameter_inches=0.308,
        bullet_length_inches=None,
        sight_height_inches=2.0,
        zero_distance_yards=100.0,
        shooting_angle_degrees=0.0,
        twist_rate_inches=None,
        is_right_twist=true,
        muzzle_angle_degrees=0.0,
        drag_model=None,
        plastic_tip_length_inches=0.0
    ))]
    fn new(
        bc: Option<f64>,
        bullet_weight_grains: f64,
        muzzle_velocity_fps: f64,
        bullet_diameter_inches: f64,
        bullet_length_inches: Option<f64>,
        sight_height_inches: f64,
        zero_distance_yards: f64,
        shooting_angle_degrees: f64,
        twist_rate_inches: Option<f64>,
        is_right_twist: bool,
        muzzle_angle_degrees: f64,
        drag_model: Option<&Bound<'_, PyAny>>,
        plastic_tip_length_inches: f64,
    ) -> PyResult<Self> {
        let mut inner = RustBallisticInputs::default();
        // A BC is never flown without the drag model it was published for. A model given as a
        // `DragModel` or a name; a BC with no model is refused; neither is the documented
        // default pair (BC 0.5, G1).
        let model = match drag_model {
            Some(m) if !m.is_none() => Some(match m.extract::<PyDragModel>() {
                Ok(pdm) => pdm.inner,
                Err(_) => crate::inputs::parse_drag_model(&m.extract::<String>().map_err(|_| {
                    PyTypeError::new_err("drag_model must be a DragModel or a name (g1, g2, g5, g6, g7, g8, gi, gs or ra4)")
                })?)?,
            }),
            _ => None,
        };
        if let (Some(b), None) = (bc, model) {
            return Err(crate::inputs::bc_without_model_error("bc", &b.to_string(), "drag_model"));
        }
        let model = model.unwrap_or(DragModel::G1);
        inner.bc_value = bc.unwrap_or(0.5);
        inner.bc_type = model;
        inner.bc_type_str = Some(format!("{model:?}"));
        inner.bullet_mass = bullet_weight_grains * GRAINS_TO_KG;
        inner.muzzle_velocity = muzzle_velocity_fps * FPS_TO_MPS;
        inner.bullet_diameter = bullet_diameter_inches * INCHES_TO_METERS;
        // A plastic tip is part of the bullet's whole length, which has to be stated.
        crate::inputs::plastic_tip_refusal(plastic_tip_length_inches, bullet_length_inches.unwrap_or(0.0))?;
        inner.plastic_tip_length = plastic_tip_length_inches * INCHES_TO_METERS;
        // Left out, the length and twist are the CLI's: the engine's mass-based length estimate
        // and Miller-inverse twist for this bullet and velocity.
        let bullet_length_inches = bullet_length_inches.unwrap_or_else(|| {
            crate::inputs::estimated_bullet_length_in(bullet_diameter_inches, bullet_weight_grains)
        });
        let twist_rate_inches = twist_rate_inches.unwrap_or_else(|| {
            crate::inputs::estimated_twist_in(
                bullet_diameter_inches,
                bullet_weight_grains,
                muzzle_velocity_fps,
            )
        });
        inner.bullet_length = bullet_length_inches * INCHES_TO_METERS;
        inner.sight_height = sight_height_inches * INCHES_TO_METERS;
        inner.target_distance = zero_distance_yards * YARDS_TO_METERS;
        inner.shooting_angle = shooting_angle_degrees * DEGREES_TO_RADIANS;
        inner.twist_rate = twist_rate_inches;
        inner.is_twist_right = is_right_twist;
        inner.muzzle_angle = muzzle_angle_degrees * DEGREES_TO_RADIANS;
        inner.caliber_inches = bullet_diameter_inches;
        inner.weight_grains = bullet_weight_grains;
        Ok(PyBallisticInputs { inner, dict_wind: None, dict_atmo: None })
    }

    /// Build a BallisticInputs from a dict. Accepts EVERYTHING the shared rich parser
    /// understands (see `inputs.rs`): the original 11 legacy imperial keys (`bc`,
    /// `bullet_weight_grains`, `muzzle_velocity_fps`, `bullet_diameter_inches`,
    /// `bullet_length_inches`, `sight_height_inches`, `zero_distance_yards`,
    /// `shooting_angle_degrees`, `twist_rate_inches`, `is_right_twist`, `drag_model`)
    /// PLUS the richer ballistics_rust-derived keys (`bc_value`, `bullet_mass`, `altitude`,
    /// `enable_coriolis`, `bc_segments`, `custom_drag_function`, wind shear, cluster BC,
    /// ...) PLUS new (MBA-1295) keys: `cant_angle_degrees`, `enable_trajectory_sampling`,
    /// `sample_interval_m`, `use_rk4`, `use_adaptive_rk45`, `muzzle_height_inches`,
    /// `target_height_inches`, `custom_drag_table` (list of `[mach, cd]` pairs, validated —
    /// raises `ValueError` on a malformed table). A BC (`bc`, `bc_value`, `bc_segments`,
    /// `bc_segments_data`) must come with its drag model (`drag_model` or `bc_type`, a
    /// `DragModel` or a name): a BC without one raises `ValueError`; a dict with neither is the
    /// default pair, BC 0.5 on G1. Missing keys fall back to the CLI's defaults
    /// where the CLI has one: `sight_height_inches` 2.0, `use_adaptive_rk45`
    /// true, `use_form_factor` false, and a `twist_rate_inches` and `bullet_length_inches` left
    /// out are the engine's Miller-inverse twist and mass-based length for that bullet. Where
    /// the CLI requires the value (`bc`, `bullet_weight_grains`, `muzzle_velocity_fps`,
    /// `bullet_diameter_inches`) the dict keeps its own defaults, 0.5, 168.0, 2650.0 and 0.308.
    ///
    /// Wind shear: `enable_wind_shear` (default false) turns on boundary-layer shear and
    /// `wind_shear_model` names the profile (`"power_law"`, `"logarithmic"` or `"none"`).
    /// Leaving `wind_shear_model` out picks `"power_law"` when `enable_wind_shear` is true
    /// and `"none"` when it is false; a model you do pass, `"none"` included, is kept
    /// exactly. The resolved pair reads back through the `enable_wind_shear` and
    /// `wind_shear_model` properties.
    #[staticmethod]
    fn from_dict(d: &Bound<'_, PyDict>) -> PyResult<Self> {
        let (mut inner, presence) = crate::inputs::ballistic_inputs_and_presence_from_dict(d)?;
        crate::inputs::full_to_si(&mut inner);
        let named = |k: &str| matches!(d.get_item(k), Ok(Some(v)) if !v.is_none());
        let dict_wind = (named("wind_speed") || named("wind_angle")).then(|| RustWindConditions {
            speed: inner.wind_speed,
            direction: inner.wind_angle,
            vertical_speed: 0.0,
        });
        let dict_atmo = (named("temperature") || named("pressure") || named("humidity") || named("altitude"))
            .then(|| {
                (
                    RustAtmosphericConditions {
                        temperature: inner.temperature,
                        pressure: inner.pressure,
                        humidity: inner.humidity_percent,
                        altitude: inner.altitude,
                    },
                    presence,
                )
            });
        Ok(PyBallisticInputs { inner, dict_wind, dict_atmo })
    }

    #[getter]
    fn bc(&self) -> f64 {
        self.inner.bc_value
    }
    /// Setting the BC keeps the object's drag model: the new number is read against the model
    /// the object already has (set `drag_model` too when the BC was published for another).
    #[setter]
    fn set_bc(&mut self, v: f64) {
        self.inner.bc_value = v;
    }

    #[getter]
    fn drag_model(&self) -> PyDragModel {
        PyDragModel { inner: self.inner.bc_type }
    }
    #[setter]
    fn set_drag_model(&mut self, v: PyDragModel) {
        self.inner.bc_type = v.inner;
        self.inner.bc_type_str = Some(format!("{:?}", v.inner));
    }

    #[getter]
    fn bullet_weight_grains(&self) -> f64 {
        self.inner.bullet_mass / GRAINS_TO_KG
    }
    #[setter]
    fn set_bullet_weight_grains(&mut self, v: f64) {
        self.inner.bullet_mass = v * GRAINS_TO_KG;
        self.inner.weight_grains = v;
    }

    #[getter]
    fn muzzle_velocity_fps(&self) -> f64 {
        self.inner.muzzle_velocity / FPS_TO_MPS
    }
    #[setter]
    fn set_muzzle_velocity_fps(&mut self, v: f64) {
        self.inner.muzzle_velocity = v * FPS_TO_MPS;
    }

    #[getter]
    fn bullet_diameter_inches(&self) -> f64 {
        self.inner.bullet_diameter / INCHES_TO_METERS
    }
    #[setter]
    fn set_bullet_diameter_inches(&mut self, v: f64) {
        self.inner.bullet_diameter = v * INCHES_TO_METERS;
        self.inner.caliber_inches = v;
    }

    #[getter]
    fn bullet_length_inches(&self) -> f64 {
        self.inner.bullet_length / INCHES_TO_METERS
    }
    #[setter]
    fn set_bullet_length_inches(&mut self, v: f64) {
        self.inner.bullet_length = v * INCHES_TO_METERS;
    }

    /// The length of the plastic tip, inches, part of `bullet_length_inches` (0 = no tip). A tip
    /// raises the gyroscopic stability the Courtney & Miller way. A tip that is negative, not
    /// finite or not shorter than the bullet is refused when the solver is built.
    #[getter]
    fn plastic_tip_length_inches(&self) -> f64 {
        self.inner.plastic_tip_length / INCHES_TO_METERS
    }
    #[setter]
    fn set_plastic_tip_length_inches(&mut self, v: f64) {
        self.inner.plastic_tip_length = v * INCHES_TO_METERS;
    }

    #[getter]
    fn sight_height_inches(&self) -> f64 {
        self.inner.sight_height / INCHES_TO_METERS
    }
    #[setter]
    fn set_sight_height_inches(&mut self, v: f64) {
        self.inner.sight_height = v * INCHES_TO_METERS;
    }

    #[getter]
    fn zero_distance_yards(&self) -> f64 {
        self.inner.target_distance / YARDS_TO_METERS
    }
    #[setter]
    fn set_zero_distance_yards(&mut self, v: f64) {
        self.inner.target_distance = v * YARDS_TO_METERS;
    }

    #[getter]
    fn shooting_angle_degrees(&self) -> f64 {
        self.inner.shooting_angle / DEGREES_TO_RADIANS
    }
    #[setter]
    fn set_shooting_angle_degrees(&mut self, v: f64) {
        self.inner.shooting_angle = v * DEGREES_TO_RADIANS;
    }

    /// Barrel elevation above the bore-horizontal, degrees (positive = up); 0 (the default) is
    /// a level bore. `TrajectorySolver` flies this angle as given. `TrajectorySolver(...,
    /// auto_zero=True)` solves a zero angle only when this is 0.
    #[getter]
    fn muzzle_angle_degrees(&self) -> f64 {
        self.inner.muzzle_angle / DEGREES_TO_RADIANS
    }
    #[setter]
    fn set_muzzle_angle_degrees(&mut self, v: f64) {
        self.inner.muzzle_angle = v * DEGREES_TO_RADIANS;
    }

    #[getter]
    fn twist_rate_inches(&self) -> f64 {
        self.inner.twist_rate
    }
    #[setter]
    fn set_twist_rate_inches(&mut self, v: f64) {
        self.inner.twist_rate = v;
    }

    #[getter]
    fn is_right_twist(&self) -> bool {
        self.inner.is_twist_right
    }
    #[setter]
    fn set_is_right_twist(&mut self, v: bool) {
        self.inner.is_twist_right = v;
    }

    /// Rifle cant angle about the line of sight, degrees; positive = clockwise from the
    /// shooter's view (MBA-1295, wraps `BallisticInputs::cant_angle`; see its doc for the
    /// physical convention). 0.0 = level rifle (default).
    #[getter]
    fn cant_angle_degrees(&self) -> f64 {
        self.inner.cant_angle / DEGREES_TO_RADIANS
    }
    #[setter]
    fn set_cant_angle_degrees(&mut self, v: f64) {
        self.inner.cant_angle = v * DEGREES_TO_RADIANS;
    }

    /// Whether `TrajectoryResult.sampled_points` is populated (MBA-1295).
    #[getter]
    fn enable_trajectory_sampling(&self) -> bool {
        self.inner.enable_trajectory_sampling
    }
    #[setter]
    fn set_enable_trajectory_sampling(&mut self, v: bool) {
        self.inner.enable_trajectory_sampling = v;
    }

    /// Downrange spacing (meters) between `TrajectoryResult.sampled_points` rows (MBA-1295).
    #[getter]
    fn sample_interval_m(&self) -> f64 {
        self.inner.sample_interval
    }
    #[setter]
    fn set_sample_interval_m(&mut self, v: f64) {
        self.inner.sample_interval = v;
    }

    /// Use RK4 (vs Euler) integration; default true (MBA-1295).
    #[getter]
    fn use_rk4(&self) -> bool {
        self.inner.use_rk4
    }
    #[setter]
    fn set_use_rk4(&mut self, v: bool) {
        self.inner.use_rk4 = v;
    }

    /// Use adaptive RK45 (requires `use_rk4=true`); default true, as the CLI's `trajectory`
    /// (`BallisticInputs(...)` and `from_dict` alike; `from_dict` with `use_rk4=False` and no
    /// `use_adaptive_rk45` leaves it off, the Euler flight that asks for).
    #[getter]
    fn use_adaptive_rk45(&self) -> bool {
        self.inner.use_adaptive_rk45
    }
    #[setter]
    fn set_use_adaptive_rk45(&mut self, v: bool) {
        self.inner.use_adaptive_rk45 = v;
    }

    /// Muzzle height above ground, inches (MBA-1295, wraps `BallisticInputs::muzzle_height`).
    #[getter]
    fn muzzle_height_inches(&self) -> f64 {
        self.inner.muzzle_height / INCHES_TO_METERS
    }
    #[setter]
    fn set_muzzle_height_inches(&mut self, v: f64) {
        self.inner.muzzle_height = v * INCHES_TO_METERS;
    }

    /// Target height above ground for zeroing, inches (MBA-1295, wraps
    /// `BallisticInputs::target_height`).
    #[getter]
    fn target_height_inches(&self) -> f64 {
        self.inner.target_height / INCHES_TO_METERS
    }
    #[setter]
    fn set_target_height_inches(&mut self, v: f64) {
        self.inner.target_height = v * INCHES_TO_METERS;
    }

    /// Whether boundary-layer wind shear is enabled. Read-only: set it through
    /// `BallisticInputs.from_dict` (`enable_wind_shear`), which also resolves the model.
    #[getter]
    fn enable_wind_shear(&self) -> bool {
        self.inner.enable_wind_shear
    }

    /// The wind shear model as `from_dict` resolved it: the dict's `wind_shear_model` when it
    /// names one, otherwise `"power_law"` with shear enabled and `"none"` without. Read-only,
    /// like `enable_wind_shear`.
    #[getter]
    fn wind_shear_model(&self) -> String {
        self.inner.wind_shear_model.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "BallisticInputs(bc={}, weight={}gr, mv={}fps, diameter={}\", zero={}yd)",
            self.bc(),
            self.bullet_weight_grains(),
            self.muzzle_velocity_fps(),
            self.bullet_diameter_inches(),
            self.zero_distance_yards()
        )
    }
}

impl PyBallisticInputs {
    fn to_rust(&self) -> RustBallisticInputs {
        self.inner.clone()
    }
}

/// Trajectory solver
#[pyclass(name = "TrajectorySolver")]
pub struct PyTrajectorySolver {
    solver: RustTrajectorySolver,
    bullet_mass_kg: f64,
    /// Height of the (horizontal) line of sight, meters: `muzzle_height + sight_height`.
    line_of_sight_m: f64,
}

#[pymethods]
impl PyTrajectorySolver {
    /// `auto_zero=False` (the default) flies `inputs.muzzle_angle_degrees` exactly as given
    /// (0 = level bore); `zero_distance_yards` is not used. With `auto_zero=True` and a
    /// muzzle angle of 0, the constructor first solves the angle that zeroes on the LINE OF
    /// SIGHT at `zero_distance_yards` (same wind and atmosphere as the flight), as the CLI's
    /// `trajectory --auto-zero` does, and flies that. A non-zero `muzzle_angle_degrees` wins:
    /// it is flown as given and nothing is solved. Raises `RuntimeError` if no zero is found.
    #[new]
    #[pyo3(signature = (inputs, wind=None, atmosphere=None, auto_zero=false))]
    fn new(
        inputs: PyBallisticInputs,
        wind: Option<PyWindConditions>,
        atmosphere: Option<PyAtmosphericConditions>,
        auto_zero: bool,
    ) -> PyResult<Self> {
        let mut rust_inputs = inputs.to_rust();
        let bullet_mass_kg = rust_inputs.bullet_mass;
        let line_of_sight_m = rust_inputs.muzzle_height + rust_inputs.sight_height;

        // An explicit `wind` / `atmosphere` argument wins; otherwise the wind and air a
        // `from_dict` dict named are flown (they used to be dropped); otherwise no wind and
        // sea-level air with nothing typed.
        let rust_wind = match (wind, &inputs.dict_wind) {
            (Some(w), _) => w.to_rust(),
            (None, Some(w)) => w.clone(),
            (None, None) => PyWindConditions::new(0.0, 0.0, 0.0).to_rust(),
        };
        let (flown_atmo, flown_presence) = match (atmosphere, &inputs.dict_atmo) {
            (Some(a), _) => (a.to_rust(), a.presence()),
            (None, Some((a, p))) => (a.clone(), *p),
            (None, None) => {
                let a = PyAtmosphericConditions::new(None, None, 50.0, 0.0);
                (a.to_rust(), a.presence())
            }
        };
        // The powder model reads the temperature of the air the shot is flown in (the CLI's one
        // `--temperature`), not the inputs' own `temperature`.
        rust_inputs.temperature = flown_atmo.temperature;

        if auto_zero && rust_inputs.muzzle_angle == 0.0 {
            let zero_distance_m = rust_inputs.target_distance;
            // Zero on the line of sight, as `calculate_zero_angle` and the CLI do.
            let angle = ::ballistics_engine::calculate_zero_angle_with_station_presence(
                crate::inputs::zero_solve_inputs(&rust_inputs),
                zero_distance_m,
                line_of_sight_m,
                rust_wind.clone(),
                flown_atmo.clone(),
                flown_presence,
            )
            .map_err(|e| {
                PyRuntimeError::new_err(format!(
                    "Unable to find zero angle for zero distance {} yards: {}",
                    zero_distance_m / YARDS_TO_METERS,
                    crate::refusal::in_caller_units(&e, true)
                ))
            })?;
            // A zero copied onto separate flight inputs carries the horizontal zero offsets in
            // azimuth (the elevation angle cannot); both are 0 unless set, so this is a no-op
            // for default inputs.
            let bias = rust_inputs.windage_zero_bias_rad(zero_distance_m);
            rust_inputs.muzzle_angle = angle;
            rust_inputs.azimuth_angle += bias;
        }

        let mut solver = RustTrajectorySolver::new_with_station_presence(
            rust_inputs,
            rust_wind,
            flown_atmo,
            flown_presence,
        );
        // The CLI's `--max-range` default: 1000 yards (the engine's own default is 1000 m).
        solver.set_max_range(1000.0 * YARDS_TO_METERS);

        Ok(PyTrajectorySolver {
            solver,
            bullet_mass_kg,
            line_of_sight_m,
        })
    }

    fn solve(&self, py: Python) -> PyResult<PyTrajectoryResult> {
        let result = self.solver.solve()
            .map_err(|e| PyValueError::new_err(format!(
                "Trajectory calculation failed: {}",
                crate::refusal::in_caller_units(&e, true)
            )))?;

        PyTrajectoryResult::from_rust(result, self.bullet_mass_kg, self.line_of_sight_m, py)
    }

    /// Maximum solve distance, meters (MBA-1295). A `TrajectorySolver` starts at 1000 yards
    /// (914.4 m), as the CLI's `--max-range`; the engine's own default is 1000 m.
    fn set_max_range(&mut self, range_m: f64) {
        self.solver.set_max_range(range_m);
    }

    /// Fixed integration time step, seconds (MBA-1295; engine default 0.001; only used by
    /// Euler/fixed-step RK4, not adaptive RK45).
    fn set_time_step(&mut self, step_s: f64) {
        self.solver.set_time_step(step_s);
    }

    /// Downrange-segmented wind (MBA-1295). Each element is a 3-tuple
    /// `(speed_kmh, angle_deg, until_m)` or a 4-tuple adding `vertical_mps`
    /// (m/s, positive = updraft); a bare 3-tuple defaults `vertical_mps` to 0.0. The wind
    /// for a given downrange distance is the first segment whose `until_m` exceeds it (a
    /// step function); wind is zero beyond the last segment. An empty list clears segmented
    /// wind (reverts to the solver's scalar `WindConditions`). Angle convention matches
    /// `WindConditions` (0 = headwind, 90 = from the right).
    fn set_wind_segments(&mut self, segments: &Bound<'_, pyo3::types::PyList>) -> PyResult<()> {
        use ::ballistics_engine::wind::WindSegment;
        let mut out = Vec::with_capacity(segments.len());
        for item in segments.iter() {
            let tup: Vec<f64> = item.extract()?;
            let seg = match tup.as_slice() {
                [speed_kmh, angle_deg, until_m] => WindSegment {
                    speed_kmh: *speed_kmh,
                    angle_deg: *angle_deg,
                    until_m: *until_m,
                    vertical_mps: 0.0,
                },
                [speed_kmh, angle_deg, until_m, vertical_mps] => WindSegment {
                    speed_kmh: *speed_kmh,
                    angle_deg: *angle_deg,
                    until_m: *until_m,
                    vertical_mps: *vertical_mps,
                },
                _ => {
                    return Err(PyValueError::new_err(
                        "wind segment tuples must have 3 or 4 elements: \
                         (speed_kmh, angle_deg, until_m[, vertical_mps])",
                    ))
                }
            };
            out.push(seg);
        }
        self.solver.set_wind_segments(out);
        Ok(())
    }

    /// Downrange-segmented atmosphere (MBA-1295). Each element is a 4-tuple
    /// `(temp_c, pressure_hpa, humidity_percent, until_distance_m)`, station-referenced at
    /// the shooter's base altitude; the zone for a given downrange distance is the first
    /// whose `until_distance_m` exceeds it (the last zone holds beyond its threshold). An
    /// empty list clears segmented atmosphere (reverts to the solver's single-station
    /// `AtmosphericConditions`). Cheap to expose: the engine's `AtmoSegment` is already a
    /// plain `(f64, f64, f64, f64)` tuple, so no conversion is needed.
    fn set_atmo_segments(&mut self, segments: Vec<(f64, f64, f64, f64)>) {
        self.solver.set_atmo_segments(segments);
    }
}

/// Solve the barrel elevation (radians) that zeroes at `zero_distance_yards`, wrapping
/// `calculate_zero_angle_with_station_presence` via the SAME shared rich dict parser as
/// `PyBallisticInputs::from_dict` (MBA-1295). Lets a caller zero and then solve from ONE
/// consistent inputs dict — e.g. `BallisticInputs.from_dict(d)` for the solver plus
/// `auto_zero_inputs(d, ...)` for the muzzle angle to set on it — rather than juggling the
/// older `calculate_zero_angle` pyfunction's separate flat imperial parameters.
///
/// `wind`/`atmo` mirror `PyTrajectorySolver`'s constructor: when supplied they are used
/// as-is; when omitted, wind/atmosphere are derived from the inputs dict's own
/// `wind_speed`/`wind_angle` and `temperature`/`pressure`/`humidity`/`altitude` keys (all
/// defaulting to none/standard atmosphere if absent, matching the dict parser's own
/// defaults). Raises `RuntimeError` on non-convergence.
///
/// Keys left out of `inputs` take the CLI's defaults, as `BallisticInputs.from_dict` (G1 drag,
/// 2 in sight height, adaptive RK45; see the README's "Defaults" table).
///
/// `target_height_inches` is an OFFSET from the line of sight, positive up; 0 (the default)
/// zeroes on the line of sight, as the CLI's `ballistics zero` does. The dict's own
/// `target_height` key is not used here.
///
/// A temperature or pressure that is a reading flies as given: from `atmo`, the ones its
/// `temperature_supplied` / `pressure_supplied` flags mark; from the dict, a `temperature` or
/// `pressure` key that is present and not `None`, unless the dict's own `temperature_supplied`
/// / `pressure_supplied` key says otherwise. A value that is not a reading keeps the engine's
/// legacy rule (ICAO standard air at a real altitude).
#[pyfunction]
#[pyo3(signature = (inputs, zero_distance_yards, target_height_inches=0.0, wind=None, atmo=None))]
pub fn auto_zero_inputs(
    inputs: &Bound<'_, PyDict>,
    zero_distance_yards: f64,
    target_height_inches: f64,
    wind: Option<PyWindConditions>,
    atmo: Option<PyAtmosphericConditions>,
) -> PyResult<f64> {
    let (mut bi, dict_presence) = crate::inputs::ballistic_inputs_and_presence_from_dict(inputs)?;
    crate::inputs::full_to_si(&mut bi);

    let rust_wind = wind.map(|w| w.to_rust()).unwrap_or(RustWindConditions {
        speed: bi.wind_speed,
        direction: bi.wind_angle,
        vertical_speed: 0.0,
    });
    let (rust_atmo, presence) = match atmo {
        Some(a) => (a.to_rust(), a.presence()),
        None => (
            RustAtmosphericConditions {
                temperature: bi.temperature,
                pressure: bi.pressure,
                humidity: bi.humidity_percent,
                altitude: bi.altitude,
            },
            dict_presence,
        ),
    };

    // The engine takes an ABSOLUTE height in the sight-line frame; the caller's value is an
    // offset from the line of sight (muzzle_height + sight_height).
    let target_height_m =
        bi.muzzle_height + bi.sight_height + target_height_inches * INCHES_TO_METERS;

    // The powder model reads the temperature of the air the shot is flown in (the CLI's one
    // `--temperature`), whatever the dict's own `temperature` says.
    bi.temperature = rust_atmo.temperature;

    ::ballistics_engine::calculate_zero_angle_with_station_presence(
        crate::inputs::zero_solve_inputs(&bi),
        zero_distance_yards * YARDS_TO_METERS,
        target_height_m,
        rust_wind,
        rust_atmo,
        presence,
    )
    .map_err(|e| {
        PyRuntimeError::new_err(format!(
            "Unable to find zero angle for target distance {zero_distance_yards} yards: {}",
            crate::refusal::in_caller_units(&e, true)
        ))
    })
}

/// Unit conversion utilities
#[pymodule]
fn ballistics_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDragModel>()?;
    m.add_class::<PyBallisticInputs>()?;
    m.add_class::<PyWindConditions>()?;
    m.add_class::<PyAtmosphericConditions>()?;
    m.add_class::<PyTrajectoryPoint>()?;
    m.add_class::<PyTrajectoryResult>()?;
    m.add_class::<PyTrajectorySolver>()?;

    // Raw fixed-step integration kernel (scipy-like {t,y,t_events,success} contract)
    m.add_function(pyo3::wrap_pyfunction!(fast::fast_integrate, m)?)?;
    // Single RK-stage derivatives ([vx,vy,vz,ax,ay,az])
    m.add_function(pyo3::wrap_pyfunction!(fast::derivatives, m)?)?;
    // Zero-angle solve (radians) from a fully-imperial inputs dict
    m.add_function(pyo3::wrap_pyfunction!(fast::calculate_zero_angle, m)?)?;
    // Zero-angle solve (radians) via the shared rich dict parser + TrajectorySolver path
    m.add_function(pyo3::wrap_pyfunction!(auto_zero_inputs, m)?)?;

    // Scalar query helpers (drag / atmosphere)
    m.add_function(pyo3::wrap_pyfunction!(helpers::get_drag_coefficient, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(helpers::get_drag_coefficient_transonic, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(helpers::interpolated_bc, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(helpers::calculate_atmosphere, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(helpers::calculate_air_density_cipm, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(helpers::get_local_atmosphere, m)?)?;

    // Parallel Monte Carlo (nested statistics/dispersion/metadata dict)
    m.add_function(pyo3::wrap_pyfunction!(montecarlo::monte_carlo_parallel, m)?)?;
    // Engine's own Monte Carlo driver (wind + wind-direction std dev)
    m.add_function(pyo3::wrap_pyfunction!(montecarlo::run_monte_carlo, m)?)?;

    // Stability / spin-drift / transonic scalar helpers
    m.add_function(pyo3::wrap_pyfunction!(effects::transonic_correction, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(effects::get_projectile_shape, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(effects::compute_stability_advanced, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(effects::compute_spin_drift_advanced, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(effects::compute_spin_drift, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(effects::compute_stability_coefficient, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(effects::miller_stability, m)?)?;

    // Versioned JSON command bridge: one string-in/string-out entry point onto every
    // command the engine's service layer exposes (solve, cards, truing, profiles, ...).
    m.add_function(pyo3::wrap_pyfunction!(bridge::bridge_call, m)?)?;

    // Version info
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    Ok(())
}
