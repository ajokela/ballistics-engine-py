#!/usr/bin/env python3
"""MBA-1295 Phase 1 coverage: the extended BallisticInputs dict parser, the new
TrajectorySolver setters, WindConditions.vertical_speed_mps, TrajectoryResult sampling
passthrough, auto_zero_inputs, and run_monte_carlo.

Plain-python smoke test (no pytest dependency), matching this repo's existing
test_bindings.py convention. Run via:

    maturin develop --release   # or install the built wheel
    python test_mba1295.py
"""
import math

import numpy as np
import sys
import traceback

from ballistics_engine import (
    AtmosphericConditions,
    BallisticInputs,
    DragModel,
    TrajectorySolver,
    WindConditions,
    auto_zero_inputs,
    calculate_atmosphere,
    compute_spin_drift,
    compute_spin_drift_advanced,
    compute_stability_advanced,
    compute_stability_coefficient,
    derivatives,
    fast_integrate,
    get_projectile_shape,
    monte_carlo_parallel,
    transonic_correction,
    get_drag_coefficient,
    calculate_zero_angle,
    get_local_atmosphere,
    run_monte_carlo,
)

FAILURES = []


def check(name, condition, detail=""):
    if condition:
        print(f"  ok: {name}")
    else:
        msg = f"FAIL: {name} {detail}".rstrip()
        print(f"  {msg}")
        FAILURES.append(msg)


def yz_at(points, x_target):
    """Interpolate (y, z) yards at downrange distance x_target yards."""
    for i in range(1, len(points)):
        if points[i].x >= x_target:
            p1, p2 = points[i - 1], points[i]
            dx = p2.x - p1.x
            t = 0.0 if abs(dx) < 1e-12 else (x_target - p1.x) / dx
            y = p1.y + t * (p2.y - p1.y)
            z = p1.z + t * (p2.z - p1.z)
            return y, z
    raise AssertionError(f"trajectory never reached x={x_target}yd")


BASE_DICT = {
    "bc": 0.5,
    "drag_model": "G7",
    "bullet_weight_grains": 168.0,
    "muzzle_velocity_fps": 2625.0,  # ~800 m/s
    "bullet_diameter_inches": 0.308,
    "bullet_length_inches": 1.2,
    "sight_height_inches": 1.97,  # ~0.05 m
    "twist_rate_inches": 10.0,
    "zero_distance_yards": 100.0,
}


def solver_from_dict(d, wind=None, atmo=None, max_range_m=500.0):
    inputs = BallisticInputs.from_dict(d)
    s = TrajectorySolver(inputs, wind=wind, atmosphere=atmo)
    s.set_max_range(max_range_m)
    return s


# ---------------------------------------------------------------------------


def test_backward_compat_legacy_from_dict():
    print("test_backward_compat_legacy_from_dict")
    # Every key that worked before (test_bindings.py's 11-key style) must still parse.
    d = dict(BASE_DICT)
    inputs = BallisticInputs.from_dict(d)
    check("bc round-trips", inputs.bc == 0.5, f"got {inputs.bc}")
    check(
        "bullet_weight_grains round-trips",
        abs(inputs.bullet_weight_grains - 168.0) < 1e-9,
    )
    check(
        "muzzle_velocity_fps round-trips",
        abs(inputs.muzzle_velocity_fps - 2625.0) < 1e-6,
    )
    check("is_right_twist defaults true", inputs.is_right_twist is True)
    repr(inputs)  # must not raise

    # Missing keys fall back to the documented constructor defaults.
    empty = BallisticInputs.from_dict({})
    ctor_default = BallisticInputs()
    check(
        "empty-dict bc matches constructor default",
        empty.bc == ctor_default.bc,
        f"{empty.bc} vs {ctor_default.bc}",
    )
    check(
        "empty-dict muzzle_velocity_fps matches constructor default",
        abs(empty.muzzle_velocity_fps - ctor_default.muzzle_velocity_fps) < 1e-6,
    )

    s = TrajectorySolver(inputs)
    s.set_max_range(500.0)
    result = s.solve()
    check("legacy-keyed dict solves", result.time_of_flight > 0)


def test_new_properties_roundtrip():
    print("test_new_properties_roundtrip")
    i = BallisticInputs()
    i.cant_angle_degrees = 10.0
    check("cant_angle_degrees round-trips", abs(i.cant_angle_degrees - 10.0) < 1e-9)

    i.enable_trajectory_sampling = True
    check("enable_trajectory_sampling round-trips", i.enable_trajectory_sampling is True)

    i.sample_interval_m = 25.0
    check("sample_interval_m round-trips", abs(i.sample_interval_m - 25.0) < 1e-9)

    i.use_rk4 = False
    check("use_rk4 round-trips", i.use_rk4 is False)
    i.use_adaptive_rk45 = True
    check("use_adaptive_rk45 round-trips", i.use_adaptive_rk45 is True)

    i.muzzle_height_inches = 2.0
    check("muzzle_height_inches round-trips", abs(i.muzzle_height_inches - 2.0) < 1e-9)
    i.target_height_inches = 3.0
    check("target_height_inches round-trips", abs(i.target_height_inches - 3.0) < 1e-9)


def test_rich_keys_parse_on_solver_path():
    print("test_rich_keys_parse_on_solver_path")
    d = dict(BASE_DICT)
    d.update({
        "cant_angle_degrees": 0.0,
        "enable_trajectory_sampling": False,
        "use_rk4": True,
        "use_adaptive_rk45": False,
        "enable_coriolis": False,
    })
    inputs = BallisticInputs.from_dict(d)
    check("use_rk4 parsed from dict", inputs.use_rk4 is True)
    check("use_adaptive_rk45 parsed from dict", inputs.use_adaptive_rk45 is False)
    s = TrajectorySolver(inputs)
    s.set_max_range(500.0)
    result = s.solve()
    check("rich-keyed dict solves", result.time_of_flight > 0)


def test_cant_tilts_poi_right_and_low():
    print("test_cant_tilts_poi_right_and_low")
    # ~0.003 rad (~10 MOA) up, matching the engine's own
    # cant_sign_clockwise_up_offset_goes_right_and_low unit test.
    muzzle_angle_deg = math.degrees(0.003)

    level_dict = dict(BASE_DICT)
    level_dict["muzzle_angle"] = muzzle_angle_deg
    level = solver_from_dict(level_dict, max_range_m=500.0).solve()

    canted_dict = dict(level_dict)
    canted_dict["cant_angle_degrees"] = 10.0
    canted = solver_from_dict(canted_dict, max_range_m=500.0).solve()

    y0, z0 = yz_at(level.points, 300.0)
    y1, z1 = yz_at(canted.points, 300.0)
    check("clockwise cant moves POI right (+z)", z1 > z0 + 0.01, f"z0={z0} z1={z1}")
    check("clockwise cant moves POI low (-y)", y1 < y0 - 0.001, f"y0={y0} y1={y1}")


def test_vertical_wind_raises_poi():
    print("test_vertical_wind_raises_poi")
    d = dict(BASE_DICT)
    calm = solver_from_dict(d, wind=WindConditions(0.0, 0.0, 0.0), max_range_m=500.0).solve()
    updraft = solver_from_dict(
        d, wind=WindConditions(0.0, 0.0, 5.0), max_range_m=500.0
    ).solve()

    y_calm, _ = yz_at(calm.points, 400.0)
    y_updraft, _ = yz_at(updraft.points, 400.0)
    check(
        "5 m/s updraft raises POI at 400yd",
        y_updraft > y_calm,
        f"calm={y_calm} updraft={y_updraft}",
    )


def test_custom_drag_table_changes_drop():
    print("test_custom_drag_table_changes_drop")
    d = dict(BASE_DICT)
    baseline = solver_from_dict(d, max_range_m=500.0).solve()

    dragged_dict = dict(d)
    # Flat, much higher Cd than G7 across the whole Mach range -> far more drag.
    # JSON-shaped list-of-lists, matching what a Flask/JSON caller actually sends.
    dragged_dict["custom_drag_table"] = [[0.3, 1.0], [1.0, 1.0], [2.0, 1.0], [3.5, 1.0]]
    dragged = solver_from_dict(dragged_dict, max_range_m=500.0).solve()

    y_base, _ = yz_at(baseline.points, 150.0)
    y_drag, _ = yz_at(dragged.points, 150.0)
    check(
        "custom_drag_table with much higher Cd increases drop at 150yd",
        y_drag < y_base - 0.02,
        f"baseline={y_base} dragged={y_drag}",
    )

    bad_dict = dict(d)
    bad_dict["custom_drag_table"] = [[1.0, 0.3]]  # only 1 point -> invalid
    raised = False
    try:
        BallisticInputs.from_dict(bad_dict)
    except ValueError:
        raised = True
    check("malformed custom_drag_table raises ValueError", raised)


def test_trajectory_sampling_returns_rows():
    print("test_trajectory_sampling_returns_rows")
    d = dict(BASE_DICT)
    d["enable_trajectory_sampling"] = True
    d["sample_interval_m"] = 50.0
    result = solver_from_dict(d, max_range_m=500.0).solve()

    check("sampled_points is populated", result.sampled_points is not None)
    if result.sampled_points is not None:
        check("sampled_points has rows", len(result.sampled_points) >= 2)
        row = result.sampled_points[0]
        for key in ("distance_m", "drop_m", "wind_drift_m", "velocity_mps", "energy_j", "time_s", "flags"):
            check(f"sample row has {key}", key in row, f"keys={list(row.keys())}")
        check("flags is a list", isinstance(row["flags"], list))

    # Sampling off (default) -> None.
    d_off = dict(BASE_DICT)
    result_off = solver_from_dict(d_off, max_range_m=500.0).solve()
    check("sampled_points is None when sampling disabled", result_off.sampled_points is None)


def test_four_tuple_wind_segment_parses():
    print("test_four_tuple_wind_segment_parses")
    d = dict(BASE_DICT)
    inputs = BallisticInputs.from_dict(d)
    s = TrajectorySolver(inputs)
    s.set_max_range(500.0)
    # 3-tuple and 4-tuple (with vertical_mps) in the same call.
    s.set_wind_segments([(20.0, 90.0, 200.0), (15.0, 90.0, 1000.0, 3.0)])
    result = s.solve()
    check("solve succeeds with mixed 3/4-tuple wind segments", result.time_of_flight > 0)
    _, z_far = yz_at(result.points, 400.0)
    check("segmented crosswind produces nonzero windage", abs(z_far) > 0.01, f"z={z_far}")


def test_atmo_segments_accepted():
    print("test_atmo_segments_accepted")
    d = dict(BASE_DICT)
    inputs = BallisticInputs.from_dict(d)
    s = TrajectorySolver(inputs)
    s.set_max_range(500.0)
    s.set_atmo_segments([(20.0, 1000.0, 50.0, 200.0), (0.0, 1013.25, 50.0, 1000.0)])
    result = s.solve()
    check("solve succeeds with atmo segments", result.time_of_flight > 0)
    s.set_atmo_segments([])  # clears back to single-station; must not raise
    result2 = s.solve()
    check("clearing atmo segments still solves", result2.time_of_flight > 0)


def test_auto_zero_then_solve_lands_near_sight_line():
    print("test_auto_zero_then_solve_lands_near_sight_line")
    d = dict(BASE_DICT)
    d["zero_distance_yards"] = 200.0

    unzeroed = solver_from_dict(d, max_range_m=500.0).solve()
    y_unzeroed, _ = yz_at(unzeroed.points, 200.0)

    muzzle_angle_rad = auto_zero_inputs(d, 200.0)
    check("auto_zero_inputs returns a finite angle", math.isfinite(muzzle_angle_rad))
    check("auto_zero_inputs returns a positive (up) angle", muzzle_angle_rad > 0.0)

    zeroed_dict = dict(d)
    zeroed_dict["muzzle_angle"] = math.degrees(muzzle_angle_rad)
    zeroed = solver_from_dict(zeroed_dict, max_range_m=500.0).solve()
    y_zeroed, _ = yz_at(zeroed.points, 200.0)

    # Trajectory y starts at the muzzle height (0 here); the line of sight sits one sight
    # height above it, and auto_zero_inputs zeroes on the line of sight by default.
    sight_yd = d["sight_height_inches"] / 36.0
    check(
        "zeroed POI is much closer to the sight line at zero distance than unzeroed",
        abs(y_zeroed - sight_yd) < abs(y_unzeroed - sight_yd) * 0.1,
        f"y_unzeroed={y_unzeroed} y_zeroed={y_zeroed} sight_yd={sight_yd}",
    )


def test_from_dict_missing_sight_height_defaults_to_2_inches():
    """A sight height left out is the CLI's 2 in (`ballistics zero` / `trajectory --auto-zero`
    without --sight-height), 0.0508 m internally; it was 1.5 in."""
    print("test_from_dict_missing_sight_height_defaults_to_2_inches")
    d = dict(BASE_DICT)
    d.pop("sight_height_inches", None)
    inputs = BallisticInputs.from_dict(d)
    check(
        "from_dict without sight_height_inches defaults to 2 in (0.0508 m)",
        abs(inputs.sight_height_inches - 2.0) < 1e-12,
        f"got {inputs.sight_height_inches}",
    )
    empty = BallisticInputs.from_dict({})
    check(
        "empty-dict sight_height_inches also defaults to 2",
        abs(empty.sight_height_inches - 2.0) < 1e-12,
        f"got {empty.sight_height_inches}",
    )


def test_monte_carlo_parallel_drop_is_bore_relative():
    """MBA-1295 review lock: pre-MBA-1295 the fast-path parser hardcoded sight_height 0.0,
    so monte_carlo_parallel drop has always been BORE-relative (engine kernel computes
    drop = (muzzle_height + sight_height) - final_y). The shared parser now reads
    sight_height from the dict, so monte_carlo_parallel must re-zero it at its own
    boundary. This test FAILS if sight_height leaks in: a Flask-shaped dict with
    sight_height 1.5 must produce mean drop identical to one with sight_height 0.0
    (a leak would shift it by exactly 1.5 in = 0.0381 m)."""
    print("test_monte_carlo_parallel_drop_is_bore_relative")
    import numpy as np

    from ballistics_engine import monte_carlo_parallel

    # Flask-shaped MC dict (the imperial MC convention: fps/grains/yards/feet/km/h/deg/%).
    flask_dict = {
        "bc_value": 0.5,
        "bc_type": "G7",
        "bullet_mass": 168.0,
        "altitude": 0.0,
        "muzzle_velocity": 2650.0,
        "target_distance": 300.0,
        "twist_rate": 10.0,
        "bullet_length": 1.2,
        "bullet_diameter": 0.308,
        "temperature": 15.0,
        "pressure": 1013.25,
        "humidity": 50.0,
        "sight_height": 1.5,
    }
    samples = np.array([[0.5], [0.5]])  # 2 identical deterministic runs
    names = ["bc_value"]

    def mean_drop(d):
        out = monte_carlo_parallel(d, samples, names)
        assert out["metadata"]["valid_runs"] == 2, out["metadata"]
        return out["statistics"]["drop_m"]["mean"]

    drop_with_sight = mean_drop(flask_dict)

    zeroed_dict = dict(flask_dict)
    zeroed_dict["sight_height"] = 0.0
    drop_zeroed = mean_drop(zeroed_dict)

    absent_dict = dict(flask_dict)
    del absent_dict["sight_height"]  # parser default (2) must ALSO be zeroed at MC boundary
    drop_absent = mean_drop(absent_dict)

    check(
        "MC mean drop with sight_height 1.5 equals old (bore-relative) behavior",
        abs(drop_with_sight - drop_zeroed) < 1e-12,
        f"with={drop_with_sight} zeroed={drop_zeroed} (leak would differ by 0.0381)",
    )
    check(
        "MC mean drop with sight_height absent equals old (bore-relative) behavior",
        abs(drop_absent - drop_zeroed) < 1e-12,
        f"absent={drop_absent} zeroed={drop_zeroed}",
    )
    check("MC mean drop is finite and positive at 300yd", drop_zeroed > 0.0, f"drop={drop_zeroed}")


def test_run_monte_carlo_hit_probability():
    print("test_run_monte_carlo_hit_probability")
    d = dict(BASE_DICT)
    d["zero_distance_yards"] = 100.0
    params = {
        "num_simulations": 40,
        "velocity_std_dev": 5.0,
        "angle_std_dev": 0.0005,
        "bc_std_dev": 0.005,
        "wind_speed_std_dev": 0.5,
        "wind_direction_std_dev": 0.05,
        "target_distance": 100.0 * 0.9144,
    }
    out = run_monte_carlo(d, params)
    check("hit_probability present", "hit_probability" in out)
    hp = out["hit_probability"]
    check("hit_probability in [0, 1]", 0.0 <= hp <= 1.0, f"hp={hp}")
    check("num_samples > 0", out["num_samples"] > 0, f"num_samples={out['num_samples']}")
    check(
        "ranges_m length matches num_samples",
        len(out["ranges_m"]) == out["num_samples"],
    )
    cep = out["target_plane_cep_m"]
    check("target_plane_cep_m is None or non-negative float", cep is None or cep >= 0.0)


def test_monte_carlo_parallel_full_vs_fast_agreement():
    """MBA-1295 Phase 3: `use_full_solver=True` (TrajectorySolver) must agree closely with
    the historical `use_full_solver=False` fast path (solve_trajectory_for_monte_carlo) --
    this is the whole point of the phase (kill the cross-solver divergence between
    monte_carlo_parallel and /v1/calculate). monte_carlo_parallel only returns AGGREGATE
    statistics, not raw per-sample rows, so this drives it with a single-sample (n=1)
    param_samples array per row: with valid_runs==1 the reported "mean" is exactly that one
    trajectory's output (see the valid_runs == 1 branch in montecarlo.rs), giving an exact
    per-sample comparison for a handful of distinct rows."""
    print("test_monte_carlo_parallel_full_vs_fast_agreement")
    import numpy as np

    from ballistics_engine import monte_carlo_parallel

    base = {
        "bc_value": 0.5,
        "bc_type": "G1",
        "muzzle_velocity": 2800.0,
        "bullet_mass": 175.0,
        "target_distance": 500.0,
        "bullet_diameter": 0.308,
        "bullet_length": 1.2,
        "twist_rate": 10.0,
        "temperature": 15.0,
        "pressure": 1013.25,
        "humidity": 50.0,
        "altitude": 0.0,
        "sight_height": 1.5,
    }
    # Crosswind base (wind_angle=90, matches the engine's headwind=0/from-the-right=90
    # convention) so the wind_speed row below produces a NONZERO wind_drift_m -- the plain
    # headwind base above would give a trivial 0 vs 0 "agreement" for that field.
    crosswind_base = dict(base, wind_angle=90.0)

    # A handful of distinct single-parameter rows spanning the kind of jitter a real MC
    # param_stddevs call would sample (muzzle_velocity fps, bc_value, wind_speed km/h).
    rows = [
        (base, "muzzle_velocity", 2790.0),
        (base, "muzzle_velocity", 2820.0),
        (base, "bc_value", 0.495),
        (base, "bc_value", 0.51),
        (crosswind_base, "wind_speed", 8.0),
    ]
    fields = ["drop_m", "wind_drift_m", "time_of_flight_s", "final_vel_fps", "energy_ft_lbs", "mach"]

    for base_dict, name, value in rows:
        samples = np.array([[value]])
        fast = monte_carlo_parallel(base_dict, samples, [name], None, False, 500, False)
        full = monte_carlo_parallel(base_dict, samples, [name], None, False, 500, True)
        check(
            f"{name}={value}: fast path solved (valid_runs==1)",
            fast["metadata"]["valid_runs"] == 1,
            fast["metadata"],
        )
        check(
            f"{name}={value}: full solver solved (valid_runs==1)",
            full["metadata"]["valid_runs"] == 1,
            full["metadata"],
        )
        for f in fields:
            fv = fast["statistics"][f]["mean"]
            gv = full["statistics"][f]["mean"]
            denom = max(abs(fv), 1e-9)
            rel = abs(fv - gv) / denom
            check(
                f"{name}={value}: {f} agrees within 1% (fast={fv:.6g} full={gv:.6g})",
                rel < 0.01,
                f"rel_diff={rel*100:.4f}%",
            )


def test_monte_carlo_parallel_hit_probability_sane():
    """MBA-1295 Phase 3: the additive dispersion.hit_probability / hit_radius_m /
    target_plane_cep_m fields must be present and sane for both use_full_solver values."""
    print("test_monte_carlo_parallel_hit_probability_sane")
    import numpy as np

    from ballistics_engine import monte_carlo_parallel

    base = {
        "bc_value": 0.5,
        "bc_type": "G1",
        "muzzle_velocity": 2800.0,
        "bullet_mass": 175.0,
        "target_distance": 200.0,  # short range so a tight mechanical jitter can land hits
        "bullet_diameter": 0.308,
        "bullet_length": 1.2,
        "twist_rate": 10.0,
        "temperature": 15.0,
        "pressure": 1013.25,
        "humidity": 50.0,
        "altitude": 0.0,
        "sight_height": 1.5,
        "muzzle_angle": 0.5,  # a bit of elevation so the group centers near the point of aim
    }
    rng = np.random.default_rng(1295)
    n = 200
    samples = np.column_stack([
        rng.normal(2800.0, 5.0, n),
        rng.normal(0.5, 0.003, n),
    ])
    names = ["muzzle_velocity", "bc_value"]

    for use_full_solver in (False, True):
        out = monte_carlo_parallel(base, samples, names, None, True, 500, use_full_solver, 5.0)
        disp = out.get("dispersion")
        check(f"dispersion present (use_full_solver={use_full_solver})", disp is not None)
        if disp is None:
            continue
        hp = disp.get("hit_probability")
        check(
            f"hit_probability in [0, 1] (use_full_solver={use_full_solver})",
            hp is not None and 0.0 <= hp <= 1.0,
            f"hp={hp}",
        )
        check(
            f"hit_radius_m round-trips the passed radius (use_full_solver={use_full_solver})",
            abs(disp.get("hit_radius_m", -1.0) - 5.0) < 1e-9,
        )
        cep = disp.get("target_plane_cep_m")
        check(
            f"target_plane_cep_m is a non-negative float (use_full_solver={use_full_solver})",
            cep is not None and cep >= 0.0,
            f"cep={cep}",
        )


def test_wind_shear_model_default_follows_the_flag():
    """An omitted wind_shear_model resolves from enable_wind_shear: "power_law" when shear is
    on (the CLI's default model and the profile the C ABI names), "none" when it is off. A
    model the dict names, "none" included, is kept exactly. Without this, engine 0.49.0's
    TrajectorySolver, which now reads "none" as no shear the way fast_integrate always did,
    would leave a dict that only sets the flag with no shear on any path."""
    print("test_wind_shear_model_default_follows_the_flag")
    import numpy as np

    from ballistics_engine import derivatives

    def resolved(extra):
        d = dict(BASE_DICT)
        d.update(extra)
        i = BallisticInputs.from_dict(d)
        return i.enable_wind_shear, i.wind_shear_model

    check(
        "enabled + omitted -> power_law",
        resolved({"enable_wind_shear": True}) == (True, "power_law"),
        str(resolved({"enable_wind_shear": True})),
    )
    check(
        "enabled + None -> power_law (None reads as omitted)",
        resolved({"enable_wind_shear": True, "wind_shear_model": None}) == (True, "power_law"),
    )
    check("flag and model both omitted -> none", resolved({}) == (False, "none"), str(resolved({})))
    check(
        "disabled + omitted -> none",
        resolved({"enable_wind_shear": False}) == (False, "none"),
    )
    check(
        "enabled + explicit none is kept",
        resolved({"enable_wind_shear": True, "wind_shear_model": "none"}) == (True, "none"),
        str(resolved({"enable_wind_shear": True, "wind_shear_model": "none"})),
    )
    check(
        "enabled + explicit logarithmic is kept",
        resolved({"enable_wind_shear": True, "wind_shear_model": "logarithmic"})
        == (True, "logarithmic"),
    )
    check(
        "disabled + explicit model is kept (the flag still gates it)",
        resolved({"enable_wind_shear": False, "wind_shear_model": "power_law"})
        == (False, "power_law"),
    )

    # The resolved model reaches the physics. derivatives builds its shear wind in this
    # binding, so this holds on any engine version: 150 m above the muzzle the power law
    # scales a 36 km/h full-value crosswind well past its surface value.
    state = np.array([500.0, 150.0, 0.0, 700.0, 0.0, 0.0])
    atmos = np.array([0.0, 15.0, 1013.25, 1.0])
    wind = [(36.0, 90.0, 5000.0)]

    def lateral_accel(extra):
        d = dict(BASE_DICT)
        d.update(extra)
        return derivatives(0.0, state, d, wind, atmos, 0.5, 1000.0, 0.0)[5]

    off = lateral_accel({})
    omitted = lateral_accel({"enable_wind_shear": True})
    power_law = lateral_accel({"enable_wind_shear": True, "wind_shear_model": "power_law"})
    explicit_none = lateral_accel({"enable_wind_shear": True, "wind_shear_model": "none"})
    check(
        "derivatives: enabled + omitted applies the power law",
        omitted == power_law,
        f"omitted={omitted!r} power_law={power_law!r}",
    )
    check(
        "derivatives: the power law changes the answer aloft",
        omitted != off,
        f"omitted={omitted!r} off={off!r}",
    )
    check(
        "derivatives: enabled + explicit none applies no shear",
        explicit_none == off,
        f"explicit_none={explicit_none!r} off={off!r}",
    )


def test_engine_0_50_humidity_units_and_derivatives_height_reference():
    """Engine 0.50.0 migration. (1) A dict `humidity` is a PERCENT at the Python boundary (the
    engine field is a percent too, so nothing divides by 100); an omitted one is the engine's
    50 % default; an out-of-band one raises ValueError with the engine's message. (2) derivatives
    keeps 0.49.0's height reference: pos.y is measured from the INPUTS' altitude, even though
    the engine now measures it from the atmosphere tuple's station."""
    print("test_engine_0_50_humidity_units_and_derivatives_height_reference")
    import numpy as np

    from ballistics_engine import derivatives, fast_integrate, get_local_atmosphere

    state = np.array([300.0, 0.0, 0.0, 600.0, 0.0, 0.0])
    atmos = np.array([0.0, 30.0, 1013.25, 1.0])

    def ax(extra):
        d = dict(BASE_DICT)
        d.update(extra)
        return derivatives(0.0, state, d, [], atmos, 0.5, 1000.0, 0.0)[3]

    dry, half, wet, omitted = ax({"humidity": 0.0}), ax({"humidity": 50.0}), ax({"humidity": 100.0}), ax({})
    check("humidity 0 / 50 / 100 percent fly different air", len({dry, half, wet}) == 3,
          f"{dry!r} {half!r} {wet!r}")
    check("omitted humidity is the engine's 50 % default", omitted == half, f"{omitted!r} vs {half!r}")
    # A fraction misread as a percent would sit at ~1 % (near dry); a percent passed through
    # untouched sits at its own value: 100 must be the extreme, not 0.01.
    check("100 percent is the humid extreme, 0 the dry one",
          (wet - dry) * (half - dry) > 0 and abs(wet - dry) > abs(half - dry),
          f"{dry!r} {half!r} {wet!r}")
    for bad in (150.0, -20.0, float("nan")):
        try:
            ax({"humidity": bad})
            check(f"derivatives refuses humidity {bad}", False, "no exception")
        except ValueError as e:
            check(f"derivatives refuses humidity {bad} with the engine's message",
                  "humidity" in str(e).lower(), str(e))

    # fast_integrate: same boundary.
    init = np.array([0.0, 0.0, 0.0, 800.0, 0.0, 0.0])

    def fast(extra):
        d = dict(BASE_DICT)
        d.update(extra)
        r = fast_integrate(d, [], 300.0, 0.0, init, (0.0, 1.5), atmos)
        return r["y"][3][-1], r["success"]

    (vd, ok_d), (vw, ok_w) = fast({"humidity": 0.0}), fast({"humidity": 100.0})
    check("fast_integrate succeeds at 0 and 100 percent", ok_d and ok_w, f"{ok_d} {ok_w}")
    check("fast_integrate flies humid air differently from dry", vd != vw, f"{vd!r} {vw!r}")
    try:
        fast({"humidity": 150.0})
        check("fast_integrate refuses humidity 150", False, "no exception")
    except ValueError as e:
        check("fast_integrate refuses humidity 150 with the engine's message",
              "humidity" in str(e).lower(), str(e))

    # get_local_atmosphere: humidity optional (50 by default, as the CLI's --humidity).
    p4 = np.array([0.0, 30.0, 1013.25, 1.0])
    rho_dry, c_dry = get_local_atmosphere(0.0, p4)
    rho_wet, c_wet = get_local_atmosphere(0.0, p4, 100.0)
    check("get_local_atmosphere humid sound speed is higher", c_wet > c_dry, f"{c_dry} {c_wet}")

    # Height reference: absolute altitude 1500 m reached two ways must fly the same air.
    station = np.array([1500.0, 15.0, 845.0, 0.86])

    def ay(alt_in_dict, y):
        d = dict(BASE_DICT)
        d["altitude"] = alt_in_dict
        st = np.array([300.0, y, 0.0, 600.0, 0.0, 0.0])
        return derivatives(0.0, st, d, [], station, 0.5, 1000.0, 0.0)[3]

    same_a = ay(1500.0, 0.0)
    same_b = ay(1000.0, 500.0)   # inputs' altitude 1000 + 500 m up = 1500 m absolute
    different = ay(1500.0, 500.0)  # 2000 m absolute
    check("pos.y is measured from the inputs' altitude (0.49.0 reference kept)",
          same_a == same_b, f"{same_a!r} vs {same_b!r}")
    check("a different absolute altitude flies different air", different != same_a,
          f"{different!r} vs {same_a!r}")


def _drop_at(points, x_yd):
    """`drop_inches` at downrange x_yd, 3-point Lagrange through the nearest points (the points
    are ~6 yd apart; linear interpolation alone costs ~0.005 in)."""
    k = next(i for i, p in enumerate(points) if p.x >= x_yd)
    k = min(max(k - 1, 0), len(points) - 3)
    xs = [points[k + i].x for i in range(3)]
    ys = [points[k + i].drop_inches for i in range(3)]
    total = 0.0
    for i in range(3):
        term = ys[i]
        for j in range(3):
            if j != i:
                term *= (x_yd - xs[j]) / (xs[i] - xs[j])
        total += term
    return total


def _y_in_at(points, x_yd):
    y, _ = yz_at(points, x_yd)
    return y * 36.0


def test_trajectory_solver_auto_zero_and_drop_inches():
    """auto_zero zeroes on the LINE OF SIGHT at zero_distance_yards. The CLI numbers are
    `ballistics trajectory -v 2650 -b BC -m 175 -d 0.308 --sight-height 1.5 --drag-model G
    --auto-zero 100 --max-range 700 --full --ignore-ground-impact -o json` (0.53.0, run with an
    empty HOME), drop = (muzzle height + sight height) - y at 300 / 600 yd. Re-baselined from the
    0.51.0 CLI's 14.8259 / 96.8052 (G7) and 14.9266 / 98.0452 (G1): the 0.52.0 CLI gave 14.8307 /
    96.8092 and 14.9312 / 98.0464, and 0.53.0's omitted imperial pressure (1013.25 hPa, was
    1013.2079) and exact unit factors move them to these. The default-flight numbers are the 0.53.0
    CLI's level-bore flight without `--auto-zero` and with `--bore-height 0` (the binding's 0 in
    bore), y at 100 / 300 / 600 yd, which this binding reproduces bit for bit; they were
    -2.592168721885326 / -25.60855352656278 / -119.87047863605216 (G7) in the v0.51.0 binding and the
    0.52.0 CLI, which flew 1013.2079 hPa."""
    print("test_trajectory_solver_auto_zero_and_drop_inches")
    load = {
        "bullet_weight_grains": 175.0,
        "muzzle_velocity_fps": 2650.0,
        "bullet_diameter_inches": 0.308,
        "sight_height_inches": 1.5,
        "zero_distance_yards": 100.0,
        "use_adaptive_rk45": True,  # the CLI's integrator
    }
    cases = [
        # model, bc, CLI drop at 300 / 600 yd, CLI default-flight y at 100 / 300 / 600 yd (0.53.0)
        ("G7", 0.262, (14.8309, 96.8109), (-2.592173624053044, -25.60871125461281, -119.87215899904405)),
        ("G1", 0.505, (14.9314, 98.0482), (-2.595879676131623, -25.725714003561045, -121.14259888967298)),
    ]
    for model, bc, cli_drop, cli_level_y in cases:
        d = dict(load, drag_model=model, bc=bc)
        inputs = BallisticInputs.from_dict(d)

        off = TrajectorySolver(inputs)
        off.set_max_range(700.0)
        r_off = off.solve()
        # Default flight: a level bore, y untouched, the CLI's `--bore-height 0` flight.
        for x, want in zip((100.0, 300.0, 600.0), cli_level_y):
            check(f"{model} default flight y at {x:.0f} yd is the CLI's",
                  abs(_y_in_at(r_off.points, x) - want) < 1e-6, f"{_y_in_at(r_off.points, x)} vs {want}")
        # drop_inches is measured from the line of sight: sight height minus y.
        p = r_off.points[40]
        check(f"{model} drop_inches = sight height - y",
              abs(p.drop_inches - (1.5 - p.y * 36.0)) < 1e-9, f"{p.drop_inches} vs {1.5 - p.y * 36.0}")

        on = TrajectorySolver(inputs, auto_zero=True)
        on.set_max_range(700.0)
        r_on = on.solve()
        check(f"{model} auto_zero: drop at the 100 yd zero is 0 (|x| < 0.01 in)",
              abs(_drop_at(r_on.points, 100.0)) < 0.01, f"{_drop_at(r_on.points, 100.0)}")
        for x, want in zip((300.0, 600.0), cli_drop):
            got = _drop_at(r_on.points, x)
            check(f"{model} auto_zero: drop at {x:.0f} yd matches the CLI's --auto-zero 100 ({want})",
                  abs(got - want) < 0.01, f"{got} vs CLI {want}")
        # y is still the bore frame: at the zero distance the bullet is a sight height up.
        check(f"{model} auto_zero: y at 100 yd is the sight height above the bore",
              abs(_y_in_at(r_on.points, 100.0) - 1.5) < 0.01, f"{_y_in_at(r_on.points, 100.0)}")

        # The zero functions return the angle auto_zero flies.
        ang = math.degrees(calculate_zero_angle(d, 100.0))
        explicit = TrajectorySolver(BallisticInputs.from_dict(dict(d, muzzle_angle=ang)))
        explicit.set_max_range(700.0)
        r_exp = explicit.solve()
        check(f"{model} auto_zero flies the calculate_zero_angle angle",
              abs(_y_in_at(r_exp.points, 600.0) - _y_in_at(r_on.points, 600.0)) < 1e-9)

        # A muzzle angle that was given wins over auto_zero.
        given = BallisticInputs.from_dict(dict(d, muzzle_angle=0.2))
        a = TrajectorySolver(given, auto_zero=True)
        b = TrajectorySolver(given)
        a.set_max_range(700.0)
        b.set_max_range(700.0)
        ya, yb = a.solve().points[-1].y, b.solve().points[-1].y
        check(f"{model} auto_zero with a muzzle angle given flies the given angle", ya == yb, f"{ya} vs {yb}")

    # muzzle_angle_degrees: constructor kwarg, getter/setter, from_dict, same flight as the dict.
    bi = BallisticInputs(muzzle_angle_degrees=0.25)
    check("muzzle_angle_degrees constructor kwarg round-trips", abs(bi.muzzle_angle_degrees - 0.25) < 1e-12)
    check("muzzle_angle_degrees defaults to 0", BallisticInputs().muzzle_angle_degrees == 0.0)
    bi.muzzle_angle_degrees = -0.5
    check("muzzle_angle_degrees setter round-trips", abs(bi.muzzle_angle_degrees + 0.5) < 1e-12)
    fd = BallisticInputs.from_dict(dict(BASE_DICT, muzzle_angle=0.3))
    check("from_dict muzzle_angle reads back in degrees", abs(fd.muzzle_angle_degrees - 0.3) < 1e-12)
    s1 = TrajectorySolver(BallisticInputs(muzzle_angle_degrees=0.3))
    check("a set muzzle angle lifts the bullet", s1.solve().points[10].y > TrajectorySolver(BallisticInputs()).solve().points[10].y)

    # A raised muzzle moves the line of sight with it: the zero still lands on it.
    d = dict(load, drag_model="G7", bc=0.262, muzzle_height_inches=60.0)
    r = TrajectorySolver(BallisticInputs.from_dict(d), auto_zero=True)
    r.set_max_range(700.0)
    pts = r.solve().points
    check("auto_zero with a 60 in muzzle height: drop at 100 yd is 0",
          abs(_drop_at(pts, 100.0)) < 0.01, f"{_drop_at(pts, 100.0)}")

    # The zero is solved in the flight's own wind and atmosphere.
    d = dict(load, drag_model="G7", bc=0.262)
    atmo = AtmosphericConditions(temperature_f=20.0, pressure_inhg=24.0, humidity_percent=30.0,
                                 altitude_feet=5000.0)
    r = TrajectorySolver(BallisticInputs.from_dict(d), wind=WindConditions(speed_mph=10, direction_degrees=90),
                         atmosphere=atmo, auto_zero=True)
    r.set_max_range(700.0)
    pts = r.solve().points
    check("auto_zero in 20 F / 24 inHg air with a crosswind: drop at 100 yd is 0",
          abs(_drop_at(pts, 100.0)) < 0.02, f"{_drop_at(pts, 100.0)}")


def _y_at(points, x_yd, key="y"):
    """`key` (yards) at downrange x_yd, in inches, linearly interpolated."""
    for i in range(1, len(points)):
        if points[i].x >= x_yd:
            p, q = points[i - 1], points[i]
            f = (x_yd - p.x) / (q.x - p.x)
            return (getattr(p, key) + f * (getattr(q, key) - getattr(p, key))) * 36.0
    raise AssertionError(f"never reached {x_yd} yd")


def test_defaults_are_the_clis():
    """An input left out gives the CLI's answer. The numbers are the CLI's own, `ballistics
    trajectory -v 2650 -b 0.262 -m 175 -d 0.308 --max-range 1000 --full --ignore-ground-impact
    -o json` (the 0.53.0 CLI, run with an empty HOME; re-baselined from the 0.52.0 CLI's -2.7102 /
    -29.905 / -173.3483 / -568.9083, which flew an omitted imperial pressure as 1013.2079 hPa where
    0.53.0 flies 1013.25, as this binding now does), bullet height relative to the bore in inches,
    and `ballistics zero ...
    --target-distance 100`. The CLI's bore is 60 in up and the engine flies denser air lower,
    so the Python load sets muzzle_height_inches=60 to compare like with like: that is the one
    default this binding keeps (0), and it moves the 900 yd drop by 0.084 in. Agreement is
    1e-3 in (the CLI prints 4 places) and 1e-9 mrad for the zero."""
    print("test_defaults_are_the_clis")
    load = {
        "bc": 0.262,
        "drag_model": "G1",
        "bullet_weight_grains": 175.0,
        "muzzle_velocity_fps": 2650.0,
        "bullet_diameter_inches": 0.308,
    }
    cli_y = [-2.7102, -29.9054, -173.354, -568.9325]  # at 100 / 300 / 600 / 900 yd, G1, level bore

    # Class API, nothing but the load: G1, adaptive RK45, 1000 yd.
    bi = BallisticInputs(**load)
    bi.muzzle_height_inches = 60.0
    r = TrajectorySolver(bi).solve()
    got = [_y_at(r.points, x) - 60.0 for x in (100.0, 300.0, 600.0, 900.0)]
    check("class default flight is the CLI's (G1, RK45)",
          all(abs(g - w) < 1e-3 for g, w in zip(got, cli_y)), f"{got} vs CLI {cli_y}")
    check("a TrajectorySolver stops at the CLI's 1000 yd max range",
          abs(r.points[-1].x - 1000.0) < 1e-6, f"last point {r.points[-1].x} yd")
    check("max_range_yards is 1000", abs(r.max_range_yards - 1000.0) < 1e-6, f"{r.max_range_yards}")
    check("the default drag model is G1", str(bi.drag_model) == "G1", f"{bi.drag_model}")
    check("the default sight height is the CLI's 2 in", abs(bi.sight_height_inches - 2.0) < 1e-12,
          f"{bi.sight_height_inches}")
    check("the default integrator is adaptive RK45", bi.use_rk4 and bi.use_adaptive_rk45)

    # Dict path, same load: the same flight.
    dd = dict(load, muzzle_height_inches=60.0)
    bd = BallisticInputs.from_dict(dd)
    rd = TrajectorySolver(bd).solve()
    got = [_y_at(rd.points, x) - 60.0 for x in (100.0, 300.0, 600.0, 900.0)]
    check("dict default flight is the CLI's (G1, RK45)",
          all(abs(g - w) < 1e-3 for g, w in zip(got, cli_y)), f"{got} vs CLI {cli_y}")
    check("the dict's default drag model is G1", str(bd.drag_model) == "G1", f"{bd.drag_model}")
    check("the dict's default sight height is 2 in", abs(bd.sight_height_inches - 2.0) < 1e-12)
    check("the dict's default integrator is adaptive RK45", bd.use_adaptive_rk45 and bd.use_rk4)
    off = BallisticInputs.from_dict(dict(load, use_rk4=False))
    check("use_rk4=False without use_adaptive_rk45 stays the Euler flight",
          (not off.use_rk4) and (not off.use_adaptive_rk45))

    # The zero, class dict and function: CLI `zero` (G1, 2 in sight height) is 1.3092041015625002 mrad.
    want = 1.3092041015625002e-3
    check("calculate_zero_angle with nothing but the load is the CLI's zero",
          abs(calculate_zero_angle(dict(load), 100.0) - want) < 1e-9)
    check("auto_zero_inputs with nothing but the load is the CLI's zero",
          abs(auto_zero_inputs(dict(load), 100.0) - want) < 1e-9)
    z = TrajectorySolver(BallisticInputs(**load), auto_zero=True)
    check("a class-API auto_zero with nothing but the load zeroes on the line of sight at 2 in",
          abs(_drop_at(z.solve().points, 100.0)) < 0.01)

    # Twist and length left out: the engine's Miller-inverse twist and mass-based length, so
    # the spin drift is the CLI's `--enable-spin-drift` one (0.8241 in at 300 yd, 14.341 at 900;
    # the 0.52.0 CLI gave 14.3408).
    sp = TrajectorySolver(BallisticInputs.from_dict(dict(dd, use_enhanced_spin_drift=True))).solve()
    got = [_y_at(sp.points, x, "z") for x in (300.0, 900.0)]
    check("spin drift with the twist and length left out is the CLI's",
          abs(got[0] - 0.8241) < 1e-3 and abs(got[1] - 14.341) < 1e-3, f"{got} vs CLI [0.8241, 14.341]")
    check("the class API estimates the same twist and length as the dict",
          abs(bi.twist_rate_inches - bd.twist_rate_inches) < 1e-12
          and abs(bi.bullet_length_inches - bd.bullet_length_inches) < 1e-12,
          f"{bi.twist_rate_inches} {bd.twist_rate_inches} {bi.bullet_length_inches} {bd.bullet_length_inches}")
    check("the estimated twist is not the old 11.25 and the length not the old 1.2",
          abs(bd.twist_rate_inches - 11.25) > 0.01 and abs(bd.bullet_length_inches - 1.2) > 0.01,
          f"{bd.twist_rate_inches} {bd.bullet_length_inches}")
    given = BallisticInputs(twist_rate_inches=9.0, bullet_length_inches=1.3, **load)
    check("a twist and length that are given are kept",
          abs(given.twist_rate_inches - 9.0) < 1e-12 and abs(given.bullet_length_inches - 1.3) < 1e-12)

    # Powder model switched on alone: 1 fps per degF from 70 degF, as `--use-powder-sensitivity`.
    # CLI at 95 degF: bullet height relative to the bore 300 / 600 yd (0.53.0; 0.52.0 gave -28.7651 /
    # -161.7597 at 1013.2079 hPa).
    cli_pw = [-28.7654, -161.7646]
    pd = dict(dd, use_powder_sensitivity=True, temperature=35.0)  # the dict reads degC
    rp = TrajectorySolver(BallisticInputs.from_dict(pd),
                          atmosphere=AtmosphericConditions(temperature_f=95.0)).solve()
    got = [_y_at(rp.points, x) - 60.0 for x in (300.0, 600.0)]
    check("the powder model switched on alone is the CLI's 1 fps/degF from 70 degF",
          all(abs(g - w) < 1e-3 for g, w in zip(got, cli_pw)), f"{got} vs CLI {cli_pw}")

    # The atmosphere helpers fly the engine's 50 percent humidity unless told otherwise.
    check("calculate_atmosphere defaults to 50 percent humidity",
          calculate_atmosphere(0.0) == calculate_atmosphere(0.0, None, None, 50.0)
          and calculate_atmosphere(0.0) != calculate_atmosphere(0.0, None, None, 0.0))
    import numpy as np

    p4 = np.array([0.0, 15.0, 1013.25, 1.0])
    check("get_local_atmosphere defaults to 50 percent humidity",
          get_local_atmosphere(0.0, p4) == get_local_atmosphere(0.0, p4, 50.0)
          and get_local_atmosphere(0.0, p4) != get_local_atmosphere(0.0, p4, 0.0))


def test_drag_model_names():
    """Every drag model the engine has flies its own drag, equal to `ballistics trajectory
    -v 2650 -b 0.4 -m 175 -d 0.308 --max-range 1000 --full --ignore-ground-impact --drag-model <m>`
    (the 0.53.0 CLI, empty HOME; re-baselined from the 0.52.0 CLI, which flew 1013.2079 hPa where
    0.53.0 flies 1013.25: G1 at 900 yd was -384.6537), bullet height relative to the bore
    at 100 / 300 / 600 / 900 yd, to 1e-3 in (the CLI prints 4 places; the 60 in bore makes the
    two frames identical). Names parse as the engine's `DragModel::from_str` does:
    case-insensitive, nothing matched as a substring."""
    print("test_drag_model_names")
    cli = {
        "G1": [-2.6279, -26.7965, -133.1486, -384.6663],
        "G2": [-2.5486, -24.2669, -106.5974, -265.873],
        "G5": [-2.5712, -24.961, -113.521, -295.4447],
        "G6": [-2.5596, -24.6245, -110.3364, -282.489],
        "G7": [-2.5518, -24.3564, -107.3132, -268.1187],
        "G8": [-2.5561, -24.5057, -108.9816, -276.084],
        "GI": [-2.6334, -26.95, -134.2458, -386.8645],
        "GS": [-2.7507, -31.161, -183.9041, -613.2307],
        "RA4": [-2.619, -26.4222, -127.576, -353.5481],
    }
    load = {"bc": 0.4, "drag_model": "G1", "bullet_weight_grains": 175.0, "muzzle_velocity_fps": 2650.0,
            "bullet_diameter_inches": 0.308, "muzzle_height_inches": 60.0}

    def flown(bi):
        r = TrajectorySolver(bi).solve()
        return [_y_at(r.points, x) - 60.0 for x in (100.0, 300.0, 600.0, 900.0)]

    for name, want in cli.items():
        for spelled in (name, name.lower()):
            got = flown(BallisticInputs.from_dict(dict(load, drag_model=spelled)))
            check(f"dict drag_model={spelled!r} flies the CLI's {name}",
                  all(abs(g - w) < 1e-3 for g, w in zip(got, want)), f"{got} vs CLI {want}")
        got = flown(BallisticInputs.from_dict(dict(load, bc_type=name.lower())))
        check(f"dict bc_type={name.lower()!r} flies the CLI's {name}",
              all(abs(g - w) < 1e-3 for g, w in zip(got, want)), f"{got} vs CLI {want}")
        bi = BallisticInputs(bc=0.4, bullet_weight_grains=175.0, muzzle_velocity_fps=2650.0,
                             bullet_diameter_inches=0.308, drag_model=getattr(DragModel, name.lower())())
        bi.muzzle_height_inches = 60.0
        check(f"BallisticInputs(drag_model={name.lower()!r}) takes a name as well",
              repr(BallisticInputs(bc=0.4, drag_model=name.lower()).drag_model) == name)
        got = flown(bi)
        check(f"DragModel.{name.lower()}() flies the CLI's {name}",
              all(abs(g - w) < 1e-3 for g, w in zip(got, want)), f"{got} vs CLI {want}")
        check(f"DragModel.from_name({name.lower()!r}) is {name}",
              repr(DragModel.from_name(name.lower())) == name, repr(DragModel.from_name(name.lower())))
    check("the nine models fly nine different paths",
          len({tuple(round(v, 3) for v in w) for w in cli.values()}) == 9)

    for bad in ("G3", "typo", "", "G12", "xG7", "G7 ", "G1G7", "ra", "G"):
        for how, call in (
            ("drag_model", lambda b=bad: BallisticInputs.from_dict(dict(load, drag_model=b))),
            ("bc_type", lambda b=bad: BallisticInputs.from_dict(dict(load, bc_type=b))),
            ("DragModel.from_name", lambda b=bad: DragModel.from_name(b)),
            ("get_drag_coefficient", lambda b=bad: get_drag_coefficient(1.5, b)),
        ):
            try:
                call()
                check(f"{how}={bad!r} is refused", False, "no exception")
            except ValueError as e:
                check(f"{how}={bad!r} is refused with the CLI's wording",
                      "invalid drag model" in str(e) and "possible values: g1, g2, g5, g6, g7, g8, gi, gs, ra4" in str(e),
                      str(e))
    check("get_drag_coefficient takes any of the nine names",
          get_drag_coefficient(1.5, "ra4") == get_drag_coefficient(1.5, "RA4")
          and get_drag_coefficient(1.5, "gs") != get_drag_coefficient(1.5, "g1"))


def test_powder_model_reads_the_flown_air_temperature():
    """One temperature drives both the air and the powder, as the CLI's `--temperature`. CLI
    `trajectory -v 2650 -b 0.262 -m 175 -d 0.308 --max-range 1000 --full --ignore-ground-impact
    --temperature 95 --use-powder-sensitivity` (0.53.0) has muzzle velocity 2675.0 fps (2650 + 1 fps
    per degF from 70) and bore y -28.7654 / -161.7646 in at 300 / 600 yd; with `--auto-zero 100` it
    is 2.0004 / -14.8237 / -133.879 in at 100 / 300 / 600 yd. Re-baselined from the 0.52.0 CLI's
    -28.7651 / -161.7597 and 2.0004 / -14.8234 / -133.8741, flown at 1013.2079 hPa where 0.53.0
    flies 1013.25. The dict's own `temperature` (-20 C, 15 C, 35 C, absent) must make no
    difference. 1e-3 in, 1e-6 fps."""
    print("test_powder_model_reads_the_flown_air_temperature")
    load = {"bc": 0.262, "drag_model": "G1", "bullet_weight_grains": 175.0, "muzzle_velocity_fps": 2650.0,
            "bullet_diameter_inches": 0.308, "muzzle_height_inches": 60.0,
            "use_powder_sensitivity": True}
    hot = AtmosphericConditions(temperature_f=95.0)

    def flown(d, **kw):
        r = TrajectorySolver(BallisticInputs.from_dict(d), atmosphere=hot, **kw).solve()
        return r, [_y_at(r.points, x) - 60.0 for x in (100.0, 300.0, 600.0)]

    for tk in (None, -20.0, 15.0, 35.0):
        d = dict(load) if tk is None else dict(load, temperature=tk)
        r, got = flown(d)
        check(f"muzzle velocity at 95 F is the CLI's 2675 fps (dict temperature {tk})",
              abs(r.points[0].velocity_fps - 2675.0) < 1e-6, f"{r.points[0].velocity_fps}")
        check(f"95 F flight with the powder model is the CLI's (dict temperature {tk})",
              abs(got[1] + 28.7654) < 1e-3 and abs(got[2] + 161.7646) < 1e-3, f"{got}")
        _, got = flown(d, auto_zero=True)
        want = [2.0004, -14.8237, -133.879]
        check(f"95 F auto_zero flight with the powder model is the CLI's (dict temperature {tk})",
              all(abs(g - w) < 1e-3 for g, w in zip(got, want)), f"{got} vs CLI {want}")

    # The zero functions: the angle does not depend on the dict's temperature either.
    zs = [auto_zero_inputs(dict(load, temperature=t), 100.0, atmo=hot) for t in (-20.0, 15.0, 35.0)]
    check("auto_zero_inputs with an atmosphere ignores the dict temperature for the powder model",
          max(zs) - min(zs) < 1e-12, f"{zs}")
    zs = [calculate_zero_angle(dict(load, temperature=t), 100.0, temperature_f=95.0) for t in (-20.0, 15.0, 35.0)]
    check("calculate_zero_angle with temperature_f ignores the dict temperature for the powder model",
          max(zs) - min(zs) < 1e-12, f"{zs}")
    cold = auto_zero_inputs(dict(load), 100.0, atmo=AtmosphericConditions(temperature_f=20.0))
    check("a colder flown atmosphere zeroes at a different angle", abs(cold - zs[0]) > 1e-6, f"{cold} {zs[0]}")


def test_auto_zero_is_the_rifles_zero_on_a_level_range():
    """The auto-zero solve drops the shot's slope, cant and Coriolis, as the CLI's
    `trajectory --auto-zero 100` (it builds zero_inputs from scratch) and the browser do; the
    flight then flies the full inputs at that angle. CLI numbers (`trajectory -v 2650 -b 0.262
    -m 175 -d 0.308 --max-range 1000 --full --ignore-ground-impact --auto-zero 100 -o json`,
    the 0.53.0 CLI, empty HOME; bore 60 in): bullet height above the bore line in inches and lateral
    offset at 100 / 300 / 600 yd. 1e-3 in. Re-baselined from the 0.52.0 CLI (level: 2.0029 /
    -15.7655 / -145.0664), which flew 1013.2079 hPa where 0.53.0 flies 1013.25. Only the Coriolis case moves from the old code; the
    slope and cant cases are regression pins (the engine's solver already ignores both)."""
    print("test_auto_zero_is_the_rifles_zero_on_a_level_range")
    cases = {
        "level": ({}, [2.0029, -15.7659, -145.0721], [0.0, 0.0, 0.0]),
        "shooting angle 20": ({"shooting_angle_degrees": 20.0}, [2.1664, -13.9844, -134.9467], [0.0, 0.0, 0.0]),
        "cant 10": ({"cant_angle_degrees": 10.0}, [1.9617, -15.9504, -145.4714], [0.4711, 2.108, 4.5633]),
        "Coriolis lat 45 east": ({"enable_coriolis": True, "latitude": 45.0, "shot_direction": 90.0},
                                 [2.0249, -15.5479, -144.0422], [0.022, 0.218, 1.0298]),
    }
    base = {"bc": 0.262, "drag_model": "G1", "bullet_weight_grains": 175.0, "muzzle_velocity_fps": 2650.0,
            "bullet_diameter_inches": 0.308, "muzzle_height_inches": 60.0}
    level_angle = None
    for name, (extra, want_y, want_z) in cases.items():
        d = dict(base, **extra)
        r = TrajectorySolver(BallisticInputs.from_dict(d), auto_zero=True).solve()
        got_y = [_y_at(r.points, x) - 60.0 for x in (100.0, 300.0, 600.0)]
        got_z = [_y_at(r.points, x, "z") for x in (100.0, 300.0, 600.0)]
        check(f"auto-zero {name}: height is the CLI's",
              all(abs(g - w) < 1e-3 for g, w in zip(got_y, want_y)), f"{got_y} vs CLI {want_y}")
        check(f"auto-zero {name}: lateral offset is the CLI's",
              all(abs(g - w) < 1e-3 for g, w in zip(got_z, want_z)), f"{got_z} vs CLI {want_z}")
        angle = auto_zero_inputs(d, 100.0)
        if level_angle is None:
            level_angle = angle
        check(f"auto_zero_inputs {name} is the level-range zero", abs(angle - level_angle) < 1e-12,
              f"{angle} vs {level_angle}")


def test_strict_string_inputs():
    """A string input the CLI refuses is refused here, with the CLI's wording."""
    print("test_strict_string_inputs")
    load = {"bc": 0.3, "drag_model": "G1", "bullet_weight_grains": 175.0, "muzzle_velocity_fps": 2650.0,
            "bullet_diameter_inches": 0.308}
    init = np.array([0.0, 0.0, 0.0, 800.0, 10.0, 0.0])
    atm = np.array([0.0, 15.0, 1013.25, 1.0])
    good = ("none", "logarithmic", "power_law", "ekman_spiral", "custom_layers")
    for m in good:
        BallisticInputs.from_dict(dict(load, enable_wind_shear=True, wind_shear_model=m))
    check("the CLI's five wind shear models are accepted", True)
    paths = {
        "from_dict": lambda d: BallisticInputs.from_dict(d),
        "calculate_zero_angle": lambda d: calculate_zero_angle(d, 100.0),
        "auto_zero_inputs": lambda d: auto_zero_inputs(d, 100.0),
        "fast_integrate": lambda d: fast_integrate(d, [], 300.0, 0.0, init, (0.0, 1.0), atm),
        "run_monte_carlo": lambda d: run_monte_carlo(d, {"num_simulations": 2}),
    }
    aliases = {
        "none": "none", "logarithmic": "logarithmic", "power_law": "power_law", "power-law": "power_law",
        "powerlaw": "power_law", "exponential": "power_law", "ekman_spiral": "ekman_spiral",
        "ekman-spiral": "ekman_spiral", "ekman": "ekman_spiral", "custom_layers": "custom_layers",
        "custom-layers": "custom_layers", "custom": "custom_layers",
    }
    for alias, canon in aliases.items():
        for spelled in (alias, alias.upper(), alias.title()):
            a = BallisticInputs.from_dict(dict(load, enable_wind_shear=True, wind_shear_model=spelled))
            c = BallisticInputs.from_dict(dict(load, enable_wind_shear=True, wind_shear_model=canon))
            check(f"wind_shear_model={spelled!r} is the CLI's {canon}", a.wind_shear_model == c.wind_shear_model == canon,
                  f"{a.wind_shear_model} {c.wind_shear_model}")
    for bad in ("bogus", "", "power law", "power__law", "logarithm", "ekmans", "layers"):
        for how, call in paths.items():
            try:
                call(dict(load, enable_wind_shear=True, wind_shear_model=bad))
                check(f"{how}: wind_shear_model={bad!r} is refused", False, "no exception")
            except ValueError as e:
                check(f"{how}: wind_shear_model={bad!r} is refused as the CLI's --wind-shear-model",
                      "possible values: none, logarithmic, power_law, ekman_spiral, custom_layers" in str(e), str(e))

    for good_shape in ("spitzer", "Round_Nose", "flat_base", "BOAT_TAIL"):
        transonic_correction(0.95, 0.3, good_shape)
    for fn, args in (
        ("transonic_correction shape_str", lambda: transonic_correction(0.95, 0.3, "spitser")),
        ("get_projectile_shape g_model", lambda: get_projectile_shape(0.308, 175.0, "G9")),
        ("compute_stability_advanced bullet_type",
         lambda: compute_stability_advanced(175.0, 2650.0, 10.0, 0.308, 1.2, 1.225, 288.15, "mach")),
        ("monte_carlo_parallel param_names",
         lambda: monte_carlo_parallel(dict(load), np.array([[2650.0], [2660.0]]), ["muzzle_velocty"])),
        ("monte_carlo_parallel param_names/columns",
         lambda: monte_carlo_parallel(dict(load), np.array([[2650.0], [2660.0]]), ["muzzle_velocity", "bc_value"])),
    ):
        try:
            args()
            check(f"{fn}: a typo is refused", False, "no exception")
        except ValueError as e:
            check(f"{fn}: a typo is refused", "possible values" in str(e) or "columns" in str(e), str(e))
    check("get_projectile_shape reads g7 as G7 (the engine compares exactly)",
          get_projectile_shape(0.308, 100.0, "g7") == get_projectile_shape(0.308, 100.0, "G7") == "boat_tail")
    for t in ("match", "VLD", "hybrid", "hunting", "bthp"):
        compute_stability_advanced(175.0, 2650.0, 10.0, 0.308, 1.2, 1.225, 288.15, t)
    check("the stability bullet types are accepted", True)
    try:
        compute_spin_drift_advanced(2.0, 1.0, 600.0, 800.0, 3000.0, 0.00782, 0.0113, 1.225, True, "vld")
        check("compute_spin_drift_advanced bullet_type is refused (it is never read)", False, "no exception")
    except ValueError as e:
        check("compute_spin_drift_advanced bullet_type is refused (it is never read)", "no effect" in str(e), str(e))
    base_sd = compute_spin_drift_advanced(2.0, 1.0, 600.0, 800.0, 3000.0, 0.00782, 0.0113, 1.225, True)
    check("compute_spin_drift_advanced: velocity, spin rate, caliber and mass are accepted and not used",
          compute_spin_drift_advanced(2.0, 1.0, 1.0, 800.0, 1.0, 1.0, 1.0, 1.225, True) == base_sd)
    check("compute_spin_drift: twist_rate is not used beyond its zero check",
          compute_spin_drift(1.0, 2.0, 7.0, True) == compute_spin_drift(1.0, 2.0, 14.0, True)
          and compute_spin_drift(1.0, 2.0, 0.0, True) == 0.0)
    check("compute_spin_drift_advanced without bullet_type still runs",
          compute_spin_drift_advanced(2.0, 1.0, 600.0, 800.0, 3000.0, 0.00782, 0.0113, 1.225, True) > 0.0)


def test_inputs_are_not_silently_ignored():
    """A dict key the solver used to drop is flown. The 0.53.0 CLI's `trajectory ... --wind-speed 10
    --wind-direction 90` has bore y -29.9055 / -173.3555 and lateral -14.461 / -71.41 in at
    300 / 600 yd (bore 60 in, 1e-3 in); `--temperature 95` has -29.3523 / -165.1898. Re-baselined
    from the 0.52.0 CLI's -29.9051 / -173.3497, -14.4602 / -71.406 and -29.352 / -165.1847, which
    flew an omitted imperial pressure as 1013.2079 hPa: the temperature pin, whose dict flies
    1013.25 hPa, was 0.01 in for that, and is 1e-3 in now that both fly 1013.25."""
    print("test_inputs_are_not_silently_ignored")
    load = {"bc": 0.262, "drag_model": "G1", "bullet_weight_grains": 175.0, "muzzle_velocity_fps": 2650.0,
            "bullet_diameter_inches": 0.308, "muzzle_height_inches": 60.0}
    ten_mph_kmh = 10.0 * 1.609344
    r = TrajectorySolver(BallisticInputs.from_dict(dict(load, wind_speed=ten_mph_kmh, wind_angle=90.0))).solve()
    gy = [_y_at(r.points, x) - 60.0 for x in (300.0, 600.0)]
    gz = [_y_at(r.points, x, "z") for x in (300.0, 600.0)]
    check("a dict wind_speed / wind_angle is flown by TrajectorySolver (the CLI's crosswind)",
          all(abs(a - b) < 1e-3 for a, b in zip(gy, [-29.9055, -173.3555]))
          and all(abs(a - b) < 1e-3 for a, b in zip(gz, [-14.461, -71.41])), f"{gy} {gz}")
    r2 = TrajectorySolver(BallisticInputs.from_dict(load), wind=WindConditions(10.0, 90.0)).solve()
    check("the dict wind equals the same WindConditions argument",
          abs(_y_at(r.points, 600.0, "z") - _y_at(r2.points, 600.0, "z")) < 1e-9)
    r3 = TrajectorySolver(BallisticInputs.from_dict(dict(load, wind_speed=99.0)), wind=WindConditions(10.0, 90.0)).solve()
    check("an explicit wind argument wins over the dict's",
          abs(_y_at(r3.points, 600.0, "z") - _y_at(r2.points, 600.0, "z")) < 1e-9)

    r = TrajectorySolver(BallisticInputs.from_dict(dict(load, temperature=35.0))).solve()
    gy = [_y_at(r.points, x) - 60.0 for x in (300.0, 600.0)]
    check("a dict temperature is the air TrajectorySolver flies (CLI --temperature 95)",
          all(abs(a - b) < 1e-3 for a, b in zip(gy, [-29.3523, -165.1898])), f"{gy}")
    # The class's omitted pressure is the dict's 1013.25 hPa (engine 0.53.0).
    typed = AtmosphericConditions(temperature_f=95.0)
    r2 = TrajectorySolver(BallisticInputs.from_dict(load), atmosphere=typed).solve()
    check("the dict temperature equals the same AtmosphericConditions argument",
          abs(_y_at(r.points, 600.0) - _y_at(r2.points, 600.0)) < 1e-6)

    # calculate_zero_angle: dict wind / air are read when the keyword is left out.
    base = {"bc": 0.262, "drag_model": "G1", "bullet_weight_grains": 175.0, "muzzle_velocity_fps": 2650.0,
            "bullet_diameter_inches": 0.308}
    cold = calculate_zero_angle(dict(base, temperature=-20.0), 300.0)
    check("calculate_zero_angle reads the dict temperature",
          abs(cold - calculate_zero_angle(base, 300.0, temperature_f=-4.0)) < 1e-12
          and abs(cold - calculate_zero_angle(base, 300.0)) > 1e-7)
    head = calculate_zero_angle(dict(base, wind_speed=40.0, wind_angle=0.0), 300.0)
    check("calculate_zero_angle reads the dict wind",
          abs(head - calculate_zero_angle(base, 300.0, wind_speed_mph=40.0 / 1.609344, wind_direction_deg=0.0)) < 1e-12
          and abs(head - calculate_zero_angle(base, 300.0)) > 1e-7)
    check("a calculate_zero_angle keyword wins over the dict",
          abs(calculate_zero_angle(dict(base, temperature=-20.0), 300.0, temperature_f=59.0)
              - calculate_zero_angle(base, 300.0, temperature_f=59.0)) < 1e-12)

    # fast_integrate and derivatives integrate from the state they are given and never apply the
    # powder model: a dict that switches it on is refused, not flown without it.
    init = np.array([0.0, 0.0, 0.0, 800.0, 0.0, 0.0])
    hot = np.array([0.0, 35.0, 1013.25, 1.0])
    pw = dict(base, drag_model="G1", use_powder_sensitivity=True)
    for name, call in (
        ("fast_integrate", lambda: fast_integrate(pw, [], 300.0, 0.0, np.array(init), (0.0, 1.0), hot)),
        ("derivatives", lambda: derivatives(0.0, np.array([100.0, 2.0, 1.0, 700.0, 5.0, 1.0]), pw, [], hot, 0.3, 300.0, 0.0)),
    ):
        try:
            call()
            check(f"{name} refuses use_powder_sensitivity (it never applies the model)", False, "no exception")
        except ValueError as e:
            check(f"{name} refuses use_powder_sensitivity (it never applies the model)",
                  "never applies the powder model" in str(e), str(e))
    fast_integrate(dict(base, drag_model="G1", use_powder_sensitivity=False), [], 300.0, 0.0,
                   np.array(init), (0.0, 1.0), hot)
    check("fast_integrate runs with the powder model off", True)


def test_unknown_dict_keys_warn():
    """A key nothing reads is a UserWarning that names it, and the nearest valid key when one is
    within edit distance 2; it never raises (callers may send extra keys on purpose)."""
    print("test_unknown_dict_keys_warn")
    import warnings
    load = {"bc": 0.3, "drag_model": "G1", "bullet_weight_grains": 175.0, "muzzle_velocity_fps": 2650.0,
            "bullet_diameter_inches": 0.308}

    def caught(fn):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fn()
        return [str(x.message) for x in w if issubclass(x.category, UserWarning)]

    msgs = caught(lambda: BallisticInputs.from_dict(dict(load, muzzle_velocty=2700.0)))
    check("a misspelled key warns, naming it and the nearest valid key",
          len(msgs) == 1 and "'muzzle_velocty'" in msgs[0] and "did you mean 'muzzle_velocity'?" in msgs[0], f"{msgs}")
    msgs = caught(lambda: BallisticInputs.from_dict(dict(load, my_own_note="x")))
    check("a key with no near neighbour warns without a suggestion",
          len(msgs) == 1 and "'my_own_note'" in msgs[0] and "did you mean" not in msgs[0], f"{msgs}")
    msgs = caught(lambda: BallisticInputs.from_dict(dict(load, sight_height_inchs=3.0, wind_spede=5.0)))
    check("each unknown key gets its own warning", len(msgs) == 2, f"{msgs}")
    check("valid keys, aliases and the presence markers do not warn",
          caught(lambda: BallisticInputs.from_dict(dict(load, bc_value=0.3, temperature=10.0,
                                                        temperature_supplied=True, sight_height_inches=2.0))) == [])
    init = np.array([0.0, 0.0, 0.0, 800.0, 0.0, 0.0])
    atm = np.array([0.0, 15.0, 1013.25, 1.0])
    typo = dict(load, muzzle_velocty=2700.0)
    for name, fn in (
        ("calculate_zero_angle", lambda: calculate_zero_angle(typo, 100.0)),
        ("auto_zero_inputs", lambda: auto_zero_inputs(typo, 100.0)),
        ("fast_integrate", lambda: fast_integrate(typo, [], 300.0, 0.0, init, (0.0, 1.0), atm)),
        ("derivatives", lambda: derivatives(0.0, np.array([100.0, 2.0, 1.0, 700.0, 5.0, 1.0]), typo, [], atm, 0.5, 300.0, 0.0)),
        ("compute_stability_coefficient", lambda: compute_stability_coefficient(typo, atm)),
        ("run_monte_carlo", lambda: run_monte_carlo(typo, {"num_simulations": 2})),
        ("monte_carlo_parallel", lambda: monte_carlo_parallel(typo, np.array([[2650.0], [2660.0]]), ["muzzle_velocity"])),
    ):
        msgs = caught(fn)
        check(f"{name} warns about a misspelled inputs key",
              any("'muzzle_velocty'" in m and "'muzzle_velocity'" in m for m in msgs), f"{msgs}")
    msgs = caught(lambda: run_monte_carlo(dict(load), {"num_simulations": 2, "velocity_std_dv": 1.0}))
    check("run_monte_carlo warns about a misspelled params key",
          any("'velocity_std_dv'" in m and "'velocity_std_dev'" in m for m in msgs), f"{msgs}")



def test_dict_shooting_angle_in_degrees_warns():
    """A dict's `shooting_angle` is radians while its `wind_angle`, `muzzle_angle` and
    `shot_direction` are degrees, so `shooting_angle=20` flew a 1145.9 degree slope with no
    message. Steeper than a quarter turn it now warns and names `shooting_angle_degrees`; the
    value still flies as given, and under an "error" filter the warning raises."""
    print("test_dict_shooting_angle_in_degrees_warns")
    import math
    import warnings
    load = {"bc": 0.3, "drag_model": "G1", "bullet_weight_grains": 175.0, "muzzle_velocity_fps": 2650.0,
            "bullet_diameter_inches": 0.308}

    def caught(fn):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            out = fn()
        return out, [str(x.message) for x in w if issubclass(x.category, UserWarning)]

    bi, msgs = caught(lambda: BallisticInputs.from_dict(dict(load, shooting_angle=20.0)))
    check("shooting_angle=20 warns that it is read in radians",
          len(msgs) == 1 and "shooting_angle = 20 is read in radians (1145.9 degrees, more than a quarter turn)" in msgs[0]
          and "give shooting_angle_degrees=20." in msgs[0], f"{msgs}")
    check("and still flies 20 radians", abs(bi.shooting_angle_degrees - math.degrees(20.0)) < 1e-9,
          f"{bi.shooting_angle_degrees}")
    for name, extra in (("a radian slope", {"shooting_angle": 0.3}),
                        ("straight up", {"shooting_angle": math.pi / 2}),
                        ("shooting_angle_degrees", {"shooting_angle_degrees": 20.0})):
        _, msgs = caught(lambda: BallisticInputs.from_dict(dict(load, **extra)))
        check(f"{name} does not warn", msgs == [], f"{msgs}")
    _, msgs = caught(lambda: calculate_zero_angle(dict(load, shooting_angle=-30.0), 100.0))
    check("a dict function warns too",
          any("shooting_angle = -30 is read in radians" in m for m in msgs), f"{msgs}")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            BallisticInputs.from_dict(dict(load, shooting_angle=20.0))
            raised = False
        except UserWarning:
            raised = True
    check("under an error filter the warning raises", raised)

def test_a_bc_needs_its_drag_model():
    """A BC is never flown without the drag model it was published for (owner's rule, 0.52.0).
    A BC without a model is refused on every entry point that takes one; with a model it flies
    the numbers it did before (G7 zero 1.2756347656250004 mrad at 100 yd for this load, G1
    1.3092041015625002 = the CLI's `zero`); with neither it is the default pair, BC 0.5 on G1."""
    print("test_a_bc_needs_its_drag_model")
    import json
    from ballistics_engine import bridge_call

    shape = {"bullet_weight_grains": 175.0, "muzzle_velocity_fps": 2650.0,
             "bullet_diameter_inches": 0.308}

    def refused(label, call):
        try:
            call()
            check(f"{label}: a BC without a drag model is refused", False, "no exception")
        except ValueError as e:
            m = str(e)
            check(f"{label}: a BC without a drag model is refused with the message",
                  "was given without drag_model" in m and "a BC means nothing without the drag model it was published for" in m
                  and "g1, g2, g5, g6, g7, g8, gi, gs or ra4" in m, m)

    # Constructor
    refused("BallisticInputs(bc=...)", lambda: BallisticInputs(bc=0.262, **shape))
    refused("BallisticInputs(bc=0.0...)", lambda: BallisticInputs(bc=0.0, **shape))
    g7 = BallisticInputs(bc=0.262, drag_model="g7", **shape)
    check("BallisticInputs(bc, drag_model='g7') is G7", repr(g7.drag_model) == "G7" and g7.bc == 0.262)
    check("BallisticInputs(bc, drag_model=DragModel.g7()) is G7",
          repr(BallisticInputs(bc=0.262, drag_model=DragModel.g7(), **shape).drag_model) == "G7")
    dflt = BallisticInputs(**shape)
    check("BallisticInputs() with no BC and no model is the default pair 0.5 / G1",
          dflt.bc == 0.5 and repr(dflt.drag_model) == "G1")
    only = BallisticInputs(drag_model="G7", **shape)
    check("a drag model without a BC is the default BC on that model", only.bc == 0.5 and repr(only.drag_model) == "G7")
    g7.bc = 0.3
    check("setting `bc` keeps the object's drag model", g7.bc == 0.3 and repr(g7.drag_model) == "G7")
    try:
        BallisticInputs(bc=0.3, drag_model="G12", **shape)
        check("a bad drag_model name in the constructor is refused", False, "no exception")
    except ValueError:
        check("a bad drag_model name in the constructor is refused", True)
    try:
        BallisticInputs(bc=0.3, drag_model=7, **shape)
        check("a non-name drag_model is a TypeError", False, "no exception")
    except TypeError:
        check("a non-name drag_model is a TypeError", True)

    # Dict path and every dict function
    init = np.array([0.0, 0.0, 0.0, 800.0, 0.0, 0.0])
    atm = np.array([0.0, 15.0, 1013.25, 1.0])
    state = np.array([100.0, 2.0, 1.0, 700.0, 5.0, 1.0])
    fns = {
        "from_dict": lambda d: BallisticInputs.from_dict(d),
        "calculate_zero_angle": lambda d: calculate_zero_angle(d, 100.0),
        "auto_zero_inputs": lambda d: auto_zero_inputs(d, 100.0),
        "fast_integrate": lambda d: fast_integrate(d, [], 300.0, 0.0, init, (0.0, 1.0), atm),
        "compute_stability_coefficient": lambda d: compute_stability_coefficient(d, atm),
        "run_monte_carlo": lambda d: run_monte_carlo(d, {"num_simulations": 2}),
        "monte_carlo_parallel": lambda d: monte_carlo_parallel(d, np.array([[2650.0], [2660.0]]), ["muzzle_velocity"]),
        "derivatives": lambda d: derivatives(0.0, state, d, [], atm, 0.3, 300.0, 0.0),
    }
    for name, fn in fns.items():
        for key in ("bc", "bc_value"):
            bare = dict(shape)
            bare[key] = 0.262
            if name == "derivatives":
                continue
            refused(f"{name} dict {key!r}", lambda f=fn, b=bare: f(b))
        for model_key in ("drag_model", "bc_type"):
            fn(dict(shape, bc=0.262, **{model_key: "G7"}))
        check(f"{name}: a BC with its drag model runs (drag_model or bc_type)", True)
        if name != "derivatives":
            fn(dict(shape))
            check(f"{name}: neither a BC nor a model is the default pair", True)
    refused("derivatives bc_used without a model in the dict", lambda: derivatives(0.0, state, dict(shape), [], atm, 0.3, 300.0, 0.0))
    refused("from_dict bc_segments", lambda: BallisticInputs.from_dict(dict(shape, bc_segments=[[2.0, 0.4], [1.0, 0.3]])))
    refused("from_dict bc_segments_data", lambda: BallisticInputs.from_dict(
        dict(shape, bc_segments_data=[{"velocity_min": 0.0, "velocity_max": 4000.0, "bc_value": 0.3}])))
    BallisticInputs.from_dict(dict(shape, bc_segments=[[2.0, 0.4], [1.0, 0.3]], drag_model="G7"))
    check("bc_segments with a drag model run", True)
    refused("monte_carlo_parallel sampled bc_value",
            lambda: monte_carlo_parallel(dict(shape), np.array([[0.26], [0.27]]), ["bc_value"]))
    monte_carlo_parallel(dict(shape, drag_model="G7"), np.array([[0.26], [0.27]]), ["bc_value"])
    check("monte_carlo_parallel sampled bc_value with a drag model runs", True)

    # Numbers with a model are the numbers they were.
    z7 = calculate_zero_angle(dict(shape, bc=0.262, drag_model="G7"), 100.0)
    z1 = calculate_zero_angle(dict(shape, bc=0.262, drag_model="G1"), 100.0)
    check("a G7 BC zeroes at 1.2756347656250004 mrad", abs(z7 - 1.2756347656250004e-3) < 1e-9, f"{z7 * 1e3}")
    check("a G1 BC zeroes at the CLI's 1.3092041015625002 mrad", abs(z1 - 1.3092041015625002e-3) < 1e-9, f"{z1 * 1e3}")

    # bridge_call: refused before the engine's G7 default, as a failure envelope.
    req = {"schema_version": 1,
           "projectile": {"mass_kg": 0.01134, "diameter_m": 0.00782, "ballistic_coefficient": 0.243},
           "rifle": {"muzzle_velocity_mps": 823.0, "sight_height_m": 0.05},
           "shot": {"max_range_m": 600.0}, "atmosphere": {}, "wind": {}, "solver": {}, "effects": {},
           "sampling": {"interval_m": 100.0}}
    out = json.loads(bridge_call(json.dumps({"api_version": 1, "command": "solve", "request": req})))
    check("bridge_call solve with a BC and no drag model is a failure envelope",
          out["ok"] is False and "was given without drag_model" in out["error"]["message"]
          and out["error"]["path"] == "$.request.projectile.drag_model", f"{out}")
    req["projectile"]["drag_model"] = "G7"
    out = json.loads(bridge_call(json.dumps({"api_version": 1, "command": "solve", "request": req})))
    check("bridge_call solve with a BC and a drag model runs", out["ok"] is True, f"{out}")
    card = {"units": "imperial", "muzzle_velocity": 2650.0, "ballistic_coefficient": 0.262, "mass": 175.0,
            "diameter": 0.308, "zero_distance": 100.0}
    out = json.loads(bridge_call(json.dumps({"api_version": 1, "command": "card.range_table", "request": card})))
    check("bridge_call card.range_table with a BC and no drag model is refused before the engine's G7 default",
          out["ok"] is False and "was given without drag_model" in out["error"]["message"], f"{out}")
    out = json.loads(bridge_call(json.dumps({"api_version": 1, "command": "card.range_table",
                                             "request": dict(card, drag_model="g7")})))
    check("bridge_call card.range_table with a BC and a drag model gets past the BC check",
          "was given without drag_model" not in json.dumps(out.get("error", {})), f"{out}")


def test_inputs_nothing_reads_are_refused():
    """A key that asks for something no solver here does is refused, not dropped: the form
    factor (MBA-1184), the cluster BC (only the CLI applies it), and a caliber / weight that
    contradicts the diameter / mass the engine actually reads."""
    print("test_inputs_nothing_reads_are_refused")
    load = {"bc": 0.3, "drag_model": "G1", "bullet_weight_grains": 175.0, "muzzle_velocity_fps": 2650.0,
            "bullet_diameter_inches": 0.308}
    for extra, needle in (
        ({"use_form_factor": True}, "use_form_factor has no effect"),
        ({"use_cluster_bc": True}, "no effect in this binding"),
        ({"bullet_cluster": 3}, "no effect in this binding"),
        ({"caliber_inches": 0.5}, "conflicts with bullet_diameter"),
        ({"weight_grains": 120.0}, "conflicts with bullet_mass"),
    ):
        for how, call in (("from_dict", lambda d: BallisticInputs.from_dict(d)),
                          ("calculate_zero_angle", lambda d: calculate_zero_angle(d, 100.0)),
                          ("run_monte_carlo", lambda d: run_monte_carlo(d, {"num_simulations": 2}))):
            try:
                call(dict(load, **extra))
                check(f"{how}: {extra} is refused", False, "no exception")
            except ValueError as e:
                check(f"{how}: {extra} is refused", needle in str(e), str(e))
    BallisticInputs.from_dict(dict(load, use_form_factor=False, use_cluster_bc=False,
                                   caliber_inches=0.308, weight_grains=175.0))
    check("the same keys left false, or equal to the diameter and mass, are accepted", True)


def test_wind_shear_models_the_solver_applies():
    """Engine 0.52.0 flies ekman_spiral and custom_layers. Oracle: the CLI at engine 0.53.0,
    `trajectory -v 2700 -b 0.475 -m 168 -d 0.308 --max-range N --wind-speed 10 --wind-direction D
    --ignore-ground-impact --enable-wind-shear --wind-shear-model M` (lateral in yards).
    Re-baselined from the 0.52.0 CHANGELOG's -4.6824, -29.9140, -4.4077 and -6.4038, flown at
    1013.2079 hPa where 0.53.0 flies 1013.25; the lofted headwind's 1.2951 did not move."""
    print("test_wind_shear_models_the_solver_applies")
    load = {"bc": 0.475, "drag_model": "G1", "bullet_weight_grains": 168.0, "muzzle_velocity_fps": 2700.0,
            "bullet_diameter_inches": 0.308, "sight_height_inches": 2.0, "muzzle_height_inches": 60.0,
            "use_adaptive_rk45": True}

    def lateral(extra, angle_deg, yards, wind=(10.0, 90.0), solver_wind=True):
        bi = BallisticInputs.from_dict(dict(load, muzzle_angle=angle_deg, **extra))
        w = WindConditions(*wind) if solver_wind and wind else None
        sv = TrajectorySolver(bi, wind=w) if w else TrajectorySolver(bi)
        sv.set_max_range(yards * 0.9144 * 1.02)
        pts = sv.solve().points
        i = [k for k, q in enumerate(pts) if q.x >= yards][0]
        a, b = pts[i - 1], pts[i]
        f = (yards - a.x) / (b.x - a.x)
        return a.z + f * (b.z - a.z)

    shear = lambda m, **kw: dict(enable_wind_shear=True, wind_shear_model=m, **kw)
    # Aliases still parse to the canonical name.
    for alias, canon in (("ekman", "ekman_spiral"), ("Ekman-Spiral", "ekman_spiral"),
                         ("custom", "custom_layers"), ("CUSTOM-LAYERS", "custom_layers")):
        bi = BallisticInputs.from_dict(dict(load, enable_wind_shear=True, wind_shear_model=alias))
        check(f"{alias!r} parses to {canon}", bi.wind_shear_model == canon, bi.wind_shear_model)

    # Flat shot: inside the surface layer ekman_spiral IS logarithmic, exactly.
    log2 = lateral(shear("logarithmic"), 2.0, 1200)
    check("2 deg shot, logarithmic is the CLI's -4.6827 yd", abs(log2 - -4.6827) < 1e-3, str(log2))
    for lat in (45.0, -45.0):
        e = lateral(shear("ekman_spiral", latitude=lat), 2.0, 1200)
        check(f"flat shot: ekman_spiral at {lat} equals logarithmic exactly", e == log2, f"{e!r} {log2!r}")

    # Lofted shot (10 deg, 2500 yd, 10 mph headwind): veers in the north, backs in the south.
    n = lateral(shear("ekman_spiral", latitude=45.0), 10.0, 2500, wind=(10.0, 0.0))
    so = lateral(shear("ekman_spiral", latitude=-45.0), 10.0, 2500, wind=(10.0, 0.0))
    lg = lateral(shear("logarithmic"), 10.0, 2500, wind=(10.0, 0.0))
    check("lofted headwind: logarithmic lateral is 0", abs(lg) < 1e-6, str(lg))
    check("lofted headwind, lat 45: the CLI's -1.2951 yd", abs(n - -1.2951) < 2e-3, str(n))
    check("lofted headwind, lat -45: the CLI's +1.2951 yd", abs(so - 1.2951) < 2e-3, str(so))
    cn = lateral(shear("ekman_spiral", latitude=45.0), 10.0, 2500)
    check("lofted crosswind, lat 45: the CLI's -29.9151 yd", abs(cn - -29.9151) < 5e-3, str(cn))

    # Ekman needs a latitude at least 5 degrees from the equator.
    for kw, frag in (({}, "needs the latitude"), ({"latitude": 3.0}, "at least 5 degrees"),
                     ({"latitude": -3.0}, "at least 5 degrees")):
        try:
            lateral(shear("ekman_spiral", **kw), 2.0, 1200)
            check(f"ekman_spiral {kw or 'without latitude'} is refused", False, "no exception")
        except ValueError as e:
            check(f"ekman_spiral {kw or 'without latitude'} is refused with the engine's message",
                  frag in str(e), str(e))

    # custom_layers: the layers are the wind.
    one = lateral(shear("custom_layers", wind_layers=[{"height_m": 33.0, "speed_mps": 4.4704, "direction_deg": 90.0}]),
                  2.0, 1200, wind=None)
    const = lateral({}, 2.0, 1200)
    check("one layer equals a constant 10 mph wind", abs(one - const) < 1e-6, f"{one!r} {const!r}")
    check("one layer is the CLI's -4.408 yd", abs(one - -4.408) < 1e-3, str(one))
    two = lateral(shear("custom_layers", wind_layers=[
        {"height_m": 0.0, "speed_mps": 4.4704, "direction_deg": 90.0},
        {"height_m": 30.48, "speed_mps": 8.9408, "direction_deg": 90.0}]), 2.0, 1200, wind=None)
    check("two layers (10 mph at 0 ft, 20 mph at 100 ft) are the CLI's -6.4041 yd", abs(two - -6.4041) < 2e-3, str(two))
    for desc, kw, wind, frag in (
            ("layers plus a wind", shear("custom_layers", wind_layers=[{"height_m": 0.0, "speed_mps": 4.0, "direction_deg": 90.0}]),
             (10.0, 90.0), "entered wind"),
            ("custom_layers without layers", shear("custom_layers"), None, "needs at least one wind layer"),
            ("layers without the model", dict(enable_wind_shear=True, wind_shear_model="power_law",
             wind_layers=[{"height_m": 0.0, "speed_mps": 4.0, "direction_deg": 90.0}]), None, "not custom_layers"),
            ("an unknown model", None, None, "bogus")):
        try:
            if kw is None:
                BallisticInputs.from_dict(dict(load, enable_wind_shear=True, wind_shear_model="bogus"))
            else:
                lateral(kw, 2.0, 1200, wind=wind)
            check(f"{desc} is refused", False, "no exception")
        except ValueError as e:
            check(f"{desc} is refused", frag in str(e), str(e))
    # Shear off: the name is harmless.
    lateral(dict(enable_wind_shear=False, wind_shear_model="ekman_spiral"), 2.0, 1200)

    # fast_integrate and derivatives are unchecked kernels: the binding validates first.
    init = np.array([0.0, 0.0, 0.0, 800.0, 0.0, 0.0])
    atm = np.array([0.0, 15.0, 1013.25, 1.0])
    fl = dict(load, enable_wind_shear=True)
    segs = [(16.09344, 90.0, 2000.0)]
    for desc, d, sg, frag in (
            ("fast_integrate ekman without latitude", dict(fl, wind_shear_model="ekman_spiral"), segs, "needs the latitude"),
            ("fast_integrate ekman at 3 degrees", dict(fl, wind_shear_model="ekman_spiral", latitude=3.0), segs, "at least 5 degrees"),
            ("fast_integrate custom_layers without layers", dict(fl, wind_shear_model="custom_layers"), [], "needs at least one wind layer"),
            ("fast_integrate layers plus segments", dict(fl, wind_shear_model="custom_layers",
             wind_layers=[{"height_m": 0.0, "speed_mps": 4.0, "direction_deg": 90.0}]), segs, "entered wind")):
        try:
            fast_integrate(d, sg, 300.0, 0.0, init, (0.0, 1.5), atm)
            check(f"{desc} is refused", False, "no exception")
        except ValueError as e:
            check(f"{desc} is refused", frag in str(e), str(e))
    def end_z(d, sg, state=init):
        r = fast_integrate(d, sg, 300.0, 0.0, state, (0.0, 1.5), atm)
        return r["y"][2][-1]
    # Below the 10 m reference height the power law's ratio is floored at 1, and from engine 0.53.0
    # shear no longer raises the RK45 max_step, so a flat flight flies power_law bit for bit as
    # none (0.52.0: lateral -0.226115 m in 24 rows under power_law, -0.226081 m in 44 under none,
    # from the step size alone). A lofted flight climbs into the sheared wind.
    pl_flat = end_z(dict(fl, wind_shear_model="power_law"), segs)
    none_flat = end_z(dict(fl, wind_shear_model="none"), segs)
    check("fast_integrate: a flat flight flies power_law as none, bit for bit", pl_flat == none_flat,
          f"{pl_flat!r} {none_flat!r}")
    lofted = np.array([0.0, 0.0, 0.0, 800.0 * math.cos(0.15), 800.0 * math.sin(0.15), 0.0])
    pl_up = end_z(dict(fl, wind_shear_model="power_law"), segs, lofted)
    none_up = end_z(dict(fl, wind_shear_model="none"), segs, lofted)
    check("fast_integrate: a lofted flight flies power_law, not none", abs(pl_up) > abs(none_up) * 1.01,
          f"{pl_up!r} {none_up!r}")
    ek = end_z(dict(fl, wind_shear_model="ekman_spiral", latitude=45.0), segs)
    lg2 = end_z(dict(fl, wind_shear_model="logarithmic"), segs)
    check("fast_integrate: a short flat flight flies ekman_spiral as logarithmic", ek == lg2, f"{ek!r} {lg2!r}")
    one_f = end_z(dict(fl, wind_shear_model="custom_layers",
                       wind_layers=[{"height_m": 10.0, "speed_mps": 16.09344 / 3.6, "direction_deg": 90.0}]), [])
    const_f = end_z(dict(load), segs)
    check("fast_integrate: one layer equals a constant wind", abs(one_f - const_f) < 1e-4, f"{one_f!r} {const_f!r}")
    check("fast_integrate: layers move the flight (they are not dropped)",
          abs(end_z(dict(fl, wind_shear_model="custom_layers",
                         wind_layers=[{"height_m": 0.0, "speed_mps": 8.0, "direction_deg": 90.0}]), [])) > 0.0)


def _interp_at(points, x_yd, key):
    for i in range(1, len(points)):
        if points[i].x >= x_yd:
            p1, p2 = points[i - 1], points[i]
            f = (x_yd - p1.x) / (p2.x - p1.x)
            return getattr(p1, key) + f * (getattr(p2, key) - getattr(p1, key))
    raise AssertionError(f"trajectory never reached x={x_yd}yd")


def test_engine_0_53_changes():
    """What engine 0.53.0 changes that reaches this binding. Oracles are the 0.53.0 CLI (empty HOME)
    and the CHANGELOG's own numbers; the 0.52.0 values are what the 0.52.0 release of this binding
    returned for the same calls."""
    print("test_engine_0_53_changes")

    # 1. An omitted imperial pressure is the ICAO 1013.25 hPa. The CHANGELOG's case: 175 gr G7
    #    0.262 at 2650 fps with a 60 in bore reaches 1000 yd at 1202.2025350209005 fps in both unit
    #    systems (0.52.0: 1202.2505967611962 when the pressure was omitted, flown as 29.92 inHg);
    #    a typed 29.92 inHg flies 1202.251135670344 (exact inHg factor).
    load = {"bc": 0.262, "drag_model": "G7", "bullet_weight_grains": 175.0, "muzzle_velocity_fps": 2650.0,
            "bullet_diameter_inches": 0.308, "muzzle_height_inches": 60.0}
    hpa_per_inhg = 33.86388640341
    check("AtmosphericConditions() reads back 1013.25 hPa in inHg",
          AtmosphericConditions().pressure_inhg == 1013.25 / hpa_per_inhg, repr(AtmosphericConditions().pressure_inhg))
    for desc, atmo, want in (
            ("omitted pressure", None, 1202.2025350209005),
            ("AtmosphericConditions()", AtmosphericConditions(), 1202.2025350209005),
            ("typed 29.92 inHg", AtmosphericConditions(pressure_inhg=29.92), 1202.251135670344)):
        got = TrajectorySolver(BallisticInputs.from_dict(load), atmosphere=atmo).solve().impact_velocity_fps
        check(f"{desc}: 1000 yd velocity is the CHANGELOG's {want}", abs(got - want) < 1e-6, repr(got))
    metric = TrajectorySolver(BallisticInputs.from_dict(dict(load, pressure=1013.25))).solve().impact_velocity_fps
    check("the dict's metric 1013.25 hPa flies the same", abs(metric - 1202.2025350209005) < 1e-6, repr(metric))

    # 2. The energy uses the exact ft-lbf (1.3558179483314004 J; it was 1.35582).
    r = TrajectorySolver(BallisticInputs.from_dict(load)).solve()
    v = r.impact_velocity_fps * 0.3048
    want = 0.5 * 175.0 * 0.00006479891 * v * v / 1.3558179483314004
    check("impact energy is 1/2 m v^2 in exact ft-lbf", abs(r.impact_energy_ftlbs / want - 1.0) < 1e-12,
          f"{r.impact_energy_ftlbs!r} vs {want!r}")

    # 3. The sampled zero-crossing flag marks the sample nearest each crossing. Oracle: the 0.53.0
    #    CLI's `trajectory -v 2650 -b BC -m 175 -d 0.308 --drag-model M --auto-zero Z --max-range 600
    #    --bore-height 0 --ignore-ground-impact --sample-trajectory --sample-interval 91.44 -o json`,
    #    whose sampled rows flag these yards. 0.52.0 flagged the first sample past each crossing:
    #    [100, 300] and [100, 400]. Engine 0.54.0 flags the sample nearest each EXACT crossing (the G1
    #    200 yd zero crosses at 36.2 and 200.0 yd, so 0 and 200; 0.53.0 flagged 100 and 200 from a sign
    #    change between samples).
    for model, bc, zero, want in (("G1", 0.505, 200.0, [0.0, 200.0]), ("G7", 0.262, 300.0, [0.0, 300.0])):
        d = {"bc": bc, "drag_model": model, "bullet_weight_grains": 175.0, "muzzle_velocity_fps": 2650.0,
             "bullet_diameter_inches": 0.308, "zero_distance_yards": zero, "enable_trajectory_sampling": True,
             "sample_interval_m": 91.44}
        sv = TrajectorySolver(BallisticInputs.from_dict(d), auto_zero=True)
        sv.set_max_range(600 * 0.9144)
        samples = sv.solve().sampled_points
        flagged = [round(x["distance_m"] / 0.9144, 6) for x in samples if "zero_crossing" in x["flags"]]
        check(f"{model} {zero:.0f} yd zero: zero_crossing flags the CLI's samples {want}", flagged == want, str(flagged))

    # 4. use_bc_segments without a ladder flies the estimated ladder in every solver. The CHANGELOG's
    #    case, 140 gr .264 G7 0.326 at 2710 fps, at 500 yd: the 0.53.0 CLI's `trajectory ...
    #    --bore-height 0 --ignore-ground-impact` gives 2044.7197317681184 fps with --use-bc-segments
    #    and 2051.109351283446 without. Through 0.52.0 TrajectorySolver, monte_carlo_parallel,
    #    run_monte_carlo, calculate_zero_angle and auto_zero_inputs flew the scalar BC (2051.13).
    seg = {"bc": 0.326, "drag_model": "G7", "bullet_weight_grains": 140.0, "muzzle_velocity_fps": 2710.0,
           "bullet_diameter_inches": 0.264}
    for flag, want in ((True, 2044.7197317681184), (False, 2051.109351283446)):
        pts = TrajectorySolver(BallisticInputs.from_dict(dict(seg, use_bc_segments=flag))).solve().points
        got = _interp_at(pts, 500.0, "velocity_fps")
        check(f"TrajectorySolver use_bc_segments={flag}: 500 yd is the CLI's {want}", abs(got - want) < 1e-6, repr(got))
    mcd = {"bc_value": 0.326, "bc_type": "G7", "bullet_mass": 140.0, "muzzle_velocity": 2710.0,
           "bullet_diameter": 0.264, "target_distance": 500.0}
    for full, tol in ((True, 1e-6), (False, 1e-2)):
        got = {flag: monte_carlo_parallel(dict(mcd, use_bc_segments=flag), np.array([[0.326]]), ["bc_value"],
                                          None, False, 500, full)["statistics"]["final_vel_fps"]["mean"]
               for flag in (True, False)}
        check(f"monte_carlo_parallel full={full}: the ladder reaches 500 yd at the CLI's 2044.7197",
              abs(got[True] - 2044.7197317681184) < tol and abs(got[False] - 2051.109351283446) < tol, str(got))
    mcp = {"num_simulations": 2, "velocity_std_dev": 0.0, "angle_std_dev": 0.0, "bc_std_dev": 0.0,
           "wind_speed_std_dev": 0.0, "azimuth_std_dev": 0.0, "wind_direction_std_dev": 0.0}
    rv = {flag: run_monte_carlo(dict(seg, use_bc_segments=flag), mcp)["impact_velocities_mps"][0] for flag in (True, False)}
    check("run_monte_carlo flies the ladder (slower than the scalar BC)", rv[False] - rv[True] > 1.0, str(rv))
    za = {flag: calculate_zero_angle(dict(seg, use_bc_segments=flag), 500.0) for flag in (True, False)}
    check("calculate_zero_angle zeroes the ladder (a higher angle)", za[True] > za[False], str(za))
    az = {flag: auto_zero_inputs(dict(seg, use_bc_segments=flag), 500.0) for flag in (True, False)}
    check("auto_zero_inputs zeroes the ladder", az[True] == za[True] and az[False] == za[False], f"{az} {za}")

    # 5. enable_coriolis without a latitude is refused, as the CLI refuses it; it flew no Coriolis.
    cor = dict(load, enable_coriolis=True, shot_direction=90.0)
    msg = ("enable_coriolis needs latitude: the Coriolis deflection follows from the latitude, which has no "
           "default; add latitude in degrees (and shot_direction in degrees, else the shot is taken as due north)")
    v0 = 2650.0 * 0.3048
    calls = {
        "BallisticInputs.from_dict": lambda: BallisticInputs.from_dict(cor),
        "fast_integrate": lambda: fast_integrate(cor, [], 500.0, 0.0, np.array([0.0, 0.0, 0.0, v0, 0.0, 0.0]),
                                                 (0.0, 1.0), np.array([0.0, 15.0, 1013.25, 1.0])),
        "derivatives": lambda: derivatives(0.0, np.array([0.0, 0.0, 0.0, v0, 0.0, 0.0]), cor, [],
                                           np.array([0.0, 15.0, 1013.25, 1.0]), 0.262, 500.0, 0.0),
        "calculate_zero_angle": lambda: calculate_zero_angle(cor, 300.0),
        "auto_zero_inputs": lambda: auto_zero_inputs(cor, 300.0),
        "run_monte_carlo": lambda: run_monte_carlo(cor, mcp),
        "monte_carlo_parallel": lambda: monte_carlo_parallel(
            {"bc_value": 0.262, "bc_type": "G7", "bullet_mass": 175.0, "muzzle_velocity": 2650.0,
             "bullet_diameter": 0.308, "target_distance": 500.0, "enable_coriolis": True},
            np.array([[0.262]]), ["bc_value"], None, False, 500, True),
    }
    for name, f in calls.items():
        try:
            f()
            check(f"{name}: enable_coriolis without latitude is refused", False, "no exception")
        except ValueError as e:
            check(f"{name}: enable_coriolis without latitude is refused", str(e) == msg, str(e))
    m = monte_carlo_parallel({"bc_value": 0.262, "bc_type": "G7", "bullet_mass": 175.0, "muzzle_velocity": 2650.0,
                              "bullet_diameter": 0.308, "target_distance": 500.0, "enable_coriolis": True,
                              "shot_direction": 90.0}, np.array([[45.0], [45.0]]), ["latitude"], None, False, 500, True)
    check("monte_carlo_parallel: a sampled latitude is a latitude", m["metadata"]["valid_runs"] == 2, str(m["metadata"]))
    lat = TrajectorySolver(BallisticInputs.from_dict(dict(cor, latitude=45.0))).solve()
    check("enable_coriolis with a latitude flies", abs(_interp_at(lat.points, 600.0, "z")) > 0.0)

    # 6. A flight that leaves the modelled atmosphere names its speeds, not the station temperature.
    #    The engine's wording in the caller's units, fps and mph for this imperial API (0.52.0 said
    #    `temperature_c = 15: the air aloft would fall below absolute zero ...`; 0.53.0 worded it in
    #    m/s whatever the units).
    absurd = BallisticInputs(bc=0.462, drag_model="G1", bullet_weight_grains=168.0, muzzle_velocity_fps=2700.0,
                             bullet_diameter_inches=0.308, muzzle_angle_degrees=30.0)
    want = ("Trajectory calculation failed: trajectory failed: at a muzzle velocity of 2700.0 fps and a wind of "
            "1.000e300 mph the flight leaves the modelled atmosphere, which ends 275591 ft above mean sea level "
            "(check the muzzle velocity, the wind and their units)")
    try:
        TrajectorySolver(absurd, wind=WindConditions(speed_mph=1e300, direction_degrees=90.0)).solve()
        check("a 1e300 mph wind is refused", False, "no exception")
    except ValueError as e:
        check("a 1e300 mph wind is refused naming the speeds", str(e) == want, str(e))
    try:
        calculate_zero_angle(dict(seg, wind_speed=1e300, wind_angle=90.0), 300.0)
        check("calculate_zero_angle refuses the flight", False, "no exception")
    except RuntimeError as e:
        check("calculate_zero_angle refuses the flight naming the speeds",
              "leaves the modelled atmosphere" in str(e) and "temperature" not in str(e), str(e))

    # 7. RK45 rows end with the state at the end of the time span (0.52.0 ended at its last saved
    #    row, 0.995 s here), so fast_integrate's last row is the flight at t_span's end.
    v1 = 2710.0 * 0.3048
    fi = fast_integrate(seg, [], 1000.0, 0.0, np.array([0.0, 0.0, 0.0, v1, 0.0, 0.0]), (0.0, 1.0),
                        np.array([0.0, 15.0, 1013.25, 1.0]))
    check("fast_integrate's last row is at the end of t_span", fi["t"][-1] == 1.0, repr(fi["t"][-1]))

    # 8. derivatives flies the solvers' sheared wind (the binding's fix at 0.53.0): it seeded its
    #    wind with the first segment's, so it flew wind past the last segment and the first
    #    segment's speed in a later one. Now: calm past the last segment, and a calm-then-wind
    #    profile flies the wind segment as a uniform wind does.
    dd = {"bc": 0.475, "drag_model": "G1", "bullet_weight_grains": 168.0, "muzzle_velocity_fps": 2700.0,
          "bullet_diameter_inches": 0.308, "enable_wind_shear": True, "wind_shear_model": "power_law"}
    atm4 = np.array([0.0, 15.0, 1013.25, 1.0])
    aloft = np.array([500.0, 100.0, 0.0, 800.0, 0.0, 0.0])

    def acc(d, segs):
        return [float(x) for x in derivatives(0.0, aloft, d, segs, atm4, 0.475, 1000.0, 0.0)[3:]]
    calm = acc(dict(dd, enable_wind_shear=False), [])
    uniform = acc(dd, [(16.09344, 90.0, 2000.0)])
    check("derivatives: calm past the last segment", acc(dd, [(16.09344, 90.0, 300.0)]) == calm)
    check("derivatives: a later segment flies its own wind",
          acc(dd, [(0.0, 90.0, 300.0), (16.09344, 90.0, 2000.0)]) == uniform and uniform != calm)


def main():
    tests = [
        test_backward_compat_legacy_from_dict,
        test_new_properties_roundtrip,
        test_rich_keys_parse_on_solver_path,
        test_cant_tilts_poi_right_and_low,
        test_vertical_wind_raises_poi,
        test_custom_drag_table_changes_drop,
        test_trajectory_sampling_returns_rows,
        test_four_tuple_wind_segment_parses,
        test_atmo_segments_accepted,
        test_auto_zero_then_solve_lands_near_sight_line,
        test_from_dict_missing_sight_height_defaults_to_2_inches,
        test_monte_carlo_parallel_drop_is_bore_relative,
        test_run_monte_carlo_hit_probability,
        test_monte_carlo_parallel_full_vs_fast_agreement,
        test_monte_carlo_parallel_hit_probability_sane,
        test_wind_shear_model_default_follows_the_flag,
        test_engine_0_50_humidity_units_and_derivatives_height_reference,
        test_trajectory_solver_auto_zero_and_drop_inches,
        test_defaults_are_the_clis,
        test_drag_model_names,
        test_powder_model_reads_the_flown_air_temperature,
        test_auto_zero_is_the_rifles_zero_on_a_level_range,
        test_strict_string_inputs,
        test_inputs_are_not_silently_ignored,
        test_unknown_dict_keys_warn,
        test_dict_shooting_angle_in_degrees_warns,
        test_a_bc_needs_its_drag_model,
        test_inputs_nothing_reads_are_refused,
        test_wind_shear_models_the_solver_applies,
        test_engine_0_53_changes,
    ]
    for t in tests:
        try:
            t()
        except Exception:
            print(f"  EXCEPTION in {t.__name__}:")
            traceback.print_exc()
            FAILURES.append(f"{t.__name__} raised an exception")

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s) failed")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("All MBA-1295 checks passed.")


if __name__ == "__main__":
    main()
