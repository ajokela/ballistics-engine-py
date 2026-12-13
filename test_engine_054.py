#!/usr/bin/env python3
"""Engine 0.54.0 in the binding: the plastic tip, the subsonic Miller floor, the sigma interval,
the exact line-of-sight crossings and the caller's own values in a refusal.

Plain-python smoke test (no pytest dependency). Run via:

    maturin develop --release   # or install the built wheel
    python test_engine_054.py
"""
import sys
import traceback

import json

import numpy as np

from ballistics_engine import (
    BallisticInputs,
    TrajectorySolver,
    bridge_call,
    fast_integrate,
    compute_stability_advanced,
    miller_stability,
    monte_carlo_parallel,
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


def raised(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return str(exc)
    return None


# The tipped 178 gr .308 of the CLI's `stability` command (1.40 in long, 0.12 in tip, 1:10,
# 2650 fps): Sg 1.73 without the tip and 2.05 with it.
TIPPED = {
    "bc": 0.5, "drag_model": "G7", "bullet_weight_grains": 178.0, "muzzle_velocity_fps": 2650.0,
    "bullet_diameter_inches": 0.308, "bullet_length_inches": 1.40, "twist_rate_inches": 10.0,
}


def test_plastic_tip():
    print("test_plastic_tip")
    plain = miller_stability(TIPPED)
    tipped = miller_stability(dict(TIPPED, plastic_tip_length_inches=0.12))
    check("Sg without the tip is the CLI's 1.73", round(plain, 2) == 1.73, plain)
    check("Sg with the tip is the CLI's 2.05", round(tipped, 2) == 2.05, tipped)
    check("`plastic_tip_length` is inches too", miller_stability(dict(TIPPED, plastic_tip_length=0.12)) == tipped)
    i = BallisticInputs(bullet_weight_grains=178.0, bullet_length_inches=1.40, twist_rate_inches=10.0,
                        plastic_tip_length_inches=0.12)
    check("the class carries the tip", abs(i.plastic_tip_length_inches - 0.12) < 1e-12)
    check("from_dict carries the tip",
          abs(BallisticInputs.from_dict(dict(TIPPED, plastic_tip_length_inches=0.12)).plastic_tip_length_inches - 0.12) < 1e-12)
    advanced = compute_stability_advanced(178, 2650, 10, 0.308, 1.4, 1.225, 288.15)
    advanced_tip = compute_stability_advanced(178, 2650, 10, 0.308, 1.4, 1.225, 288.15, plastic_tip_length_inches=0.12)
    check("compute_stability_advanced applies the tip", advanced_tip > advanced * 1.15, (advanced, advanced_tip))

    check("a negative tip is refused", "must not be negative" in (raised(
        lambda: miller_stability(dict(TIPPED, plastic_tip_length_inches=-0.1))) or ""))
    check("a tip as long as the bullet is refused", "shorter than the bullet" in (raised(
        lambda: miller_stability(dict(TIPPED, plastic_tip_length_inches=1.4))) or ""))
    no_length = {k: v for k, v in TIPPED.items() if k != "bullet_length_inches"}
    check("a tip with no stated length is refused", "needs the bullet's whole length" in (raised(
        lambda: miller_stability(dict(no_length, plastic_tip_length_inches=0.1))) or ""))
    check("the constructor refuses a length-less tip", "needs the bullet's whole length" in (raised(
        lambda: BallisticInputs(plastic_tip_length_inches=0.12)) or ""))
    i.plastic_tip_length_inches = 2.0
    check("the solver refuses a tip set longer than the bullet later", "shorter than the bullet" in (raised(
        lambda: TrajectorySolver(i, None, None).solve()) or ""))


def test_bridge_takes_the_tip():
    print("test_bridge_takes_the_tip")
    req = {"schema_version": 1,
           "projectile": {"mass_kg": 0.01153, "diameter_m": 0.00782, "length_m": 0.03556,
                          "plastic_tip_length_m": 0.003048, "drag_model": "G7", "ballistic_coefficient": 0.25},
           "rifle": {"muzzle_velocity_mps": 807.7, "sight_height_m": 0.0381},
           "shot": {"max_range_m": 300.0},
           "atmosphere": {"altitude_m": 0.0, "temperature_k": 288.15, "pressure_pa": 101325.0,
                          "relative_humidity": 0.5},
           "wind": {"speed_mps": 0, "direction_from_rad": 0}, "solver": {}, "effects": {},
           "sampling": {"interval_m": 100.0}}

    def call():
        return json.loads(bridge_call(json.dumps({"api_version": 1, "command": "solve", "request": req})))

    check("a bridge solve accepts projectile.plastic_tip_length_m", call()["ok"])
    req["projectile"]["plastic_tip_length_m"] = 0.05
    out = call()
    check("a tip longer than the bullet is refused at its path",
          not out["ok"] and out["error"]["details"]["error"]["path"] == "$.projectile.plastic_tip_length_m", out)


def test_fast_integrate_spin_drift_and_tip():
    print("test_fast_integrate_spin_drift_and_tip")
    d = dict(TIPPED, bullet_weight_grains=168.0, bullet_length_inches=1.2, bc=0.475)
    state = np.array([0, 0, 0, 823.0, 0, 0.0])
    air = np.array([0.0, 15.0, 1013.25, 1.0])

    def lateral(**extra):
        r = fast_integrate(dict(d, **extra), [], 914.4, 0.0, state, (0.0, 30.0), air)
        return r["success"], r["y"][-1][2] if r["y"].shape[0] != 6 else r["y"][2][-1]

    ok0, z0 = lateral()
    ok1, z1 = lateral(use_enhanced_spin_drift=True)
    check("without the switch there is no spin drift", ok0 and z0 == 0.0, z0)
    check("use_enhanced_spin_drift adds the Litz drift (about 0.28 m at 1000 yd)", ok1 and 0.27 < z1 < 0.28, z1)
    ok2, z2 = lateral(use_enhanced_spin_drift=True, plastic_tip_length_inches=0.1)
    check("a tip in the dict flies", ok2 and z2 != z1, (z1, z2))


def test_subsonic_floor():
    print("test_subsonic_floor")
    # Below 1120 ft/s Miller's velocity factor keeps its 1120 ft/s value: a load at 1000 fps has
    # the Sg of one at 1120 fps (up to the factor's own air terms, which do not depend on speed).
    slow = miller_stability(dict(TIPPED, muzzle_velocity_fps=1000.0))
    floor = miller_stability(dict(TIPPED, muzzle_velocity_fps=1120.0))
    check("1000 fps reads the 1120 fps Sg", abs(slow - floor) < 1e-12, (slow, floor))
    check("above the floor Sg still rises with speed", miller_stability(dict(TIPPED, muzzle_velocity_fps=1500.0)) > floor)


def test_sigma_interval():
    print("test_sigma_interval")
    out = run_monte_carlo(TIPPED, {"num_simulations": 60, "velocity_std_dev": 3.0, "target_distance": 300.0})
    d = out["miss_radii"]
    check("sigma_confidence is 0.9", d["sigma_confidence"] == 0.9, d["sigma_confidence"])
    check("the interval brackets sigma",
          0 < d["rayleigh_sigma_lower"] < d["rayleigh_sigma"] < d["rayleigh_sigma_upper"], d)
    res = monte_carlo_parallel(dict(TIPPED, target_distance=300.0),
                               np.array([[2650 * 0.3048 + x] for x in np.linspace(-6, 6, 40)]), ["muzzle_velocity"])
    d = res["dispersion"]["miss_radii"]
    check("monte_carlo_parallel carries the interval too",
          d is not None and d["rayleigh_sigma_lower"] < d["rayleigh_sigma_upper"])


def test_exact_crossings():
    print("test_exact_crossings")
    i = BallisticInputs.from_dict(dict(TIPPED, bullet_weight_grains=168.0, muzzle_velocity_fps=2700.0, bullet_diameter_inches=0.308,
                                      bullet_length_inches=1.2, sight_height_inches=2.0, bc=0.475,
                                      enable_trajectory_sampling=True, sample_interval_m=91.44))
    s = TrajectorySolver(i, None, None, auto_zero=True)
    s.set_max_range(300 * 0.9144)
    r = s.solve()
    xs = r.line_of_sight_crossings_m
    check("the exact crossings are returned, ascending", len(xs) >= 1 and xs == sorted(xs), xs)
    check("a 100 yd zero crosses at 100 yd", any(abs(x - 91.44) < 0.5 for x in xs), xs)
    flagged = [row["distance_m"] for row in r.sampled_points if "zero_crossing" in row["flags"]]
    check("every exact crossing has a flagged sample nearest it",
          all(any(abs(f - x) <= 91.44 / 2 + 1e-6 for f in flagged) for x in xs), (xs, flagged))
    off = TrajectorySolver(BallisticInputs(), None, None).solve()
    check("without sampling there are none", off.line_of_sight_crossings_m == [])


def test_refusal_values_are_the_callers():
    print("test_refusal_values_are_the_callers")
    base = dict(TIPPED, bullet_weight_grains=168.0, muzzle_velocity_fps=2700.0, target_distance=500.0)
    meta = monte_carlo_parallel(base, np.array([[1e9, 45.0]] * 3), ["muzzle_velocity", "muzzle_angle"],
                                use_full_solver=False)["metadata"]
    text = " ".join(meta["failure_messages"])
    # `muzzle_velocity` is fps in this API: the sampled 1e9 comes back as 1e9 fps, not a
    # converted-back 1.000e9 +/- rounding of its m/s text.
    check("the sampled 1e9 fps reads as its own value", "velocity of 1.000e9 fps" in text, text)
    # A 2700 fps load whose wind sends it above the atmosphere through the lean kernel.
    meta = monte_carlo_parallel(base, np.array([[2700 * 0.3048, 45.0]] * 3), ["muzzle_velocity", "muzzle_angle"],
                                use_full_solver=False)["metadata"]
    check("an ordinary 45 degree shot is no failure", meta["failed_runs"] == 0, meta)


if __name__ == "__main__":
    for test in (test_plastic_tip, test_bridge_takes_the_tip, test_fast_integrate_spin_drift_and_tip, test_subsonic_floor, test_sigma_interval, test_exact_crossings,
                 test_refusal_values_are_the_callers):
        try:
            test()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            FAILURES.append(f"{test.__name__} raised")
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURE(S)")
        sys.exit(1)
    print("all passed")
