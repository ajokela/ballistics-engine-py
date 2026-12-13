#!/usr/bin/env python3
"""Refusal wording in the caller's units, the failure reasons of `fast_integrate` and
`monte_carlo_parallel`, the miss radii of the Monte Carlo results, and warnings for names an
entry point never reads.

Plain-python smoke test (no pytest dependency), like this repo's other test_*.py. Run via:

    maturin develop --release   # or install the built wheel
    python test_refusals_and_miss_radii.py
"""
import math
import sys
import traceback
import warnings

import numpy as np

from ballistics_engine import (
    BallisticInputs,
    TrajectorySolver,
    WindConditions,
    auto_zero_inputs,
    fast_integrate,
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


BASE = {
    "bc": 0.5,
    "drag_model": "G7",
    "bullet_weight_grains": 168.0,
    "muzzle_velocity_fps": 2700.0,
    "bullet_diameter_inches": 0.308,
    "bullet_length_inches": 1.2,
    "twist_rate_inches": 10.0,
    "zero_distance_yards": 100.0,
}
ATMO = np.array([0.0, 15.0, 1013.25, 1.0])
LEAVES = "leaves the modelled atmosphere"


def says_imperial(text):
    return LEAVES in text and " fps and a wind of " in text and " mph " in text and " m/s" not in text


def says_metric(text):
    return LEAVES in text and " m/s and a wind of " in text and " fps" not in text and " mph" not in text


def raised(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - the message is what is checked
        return str(exc)
    return None


def test_refusal_is_worded_in_fps_and_mph():
    print("test_refusal_is_worded_in_fps_and_mph")
    wind = WindConditions(1e300, 90.0)  # absurd wind: the flight leaves the modelled atmosphere
    solver = TrajectorySolver(BallisticInputs(), wind, None)
    text = raised(solver.solve)
    check("TrajectorySolver.solve is imperial", text is not None and says_imperial(text), text)
    text = raised(lambda: TrajectorySolver(BallisticInputs(), wind, None, auto_zero=True))
    check("TrajectorySolver(auto_zero=True) is imperial", text is not None and says_imperial(text), text)
    text = raised(lambda: auto_zero_inputs(BASE, 100.0, wind=wind))
    check("auto_zero_inputs is imperial", text is not None and says_imperial(text), text)
    text = raised(lambda: run_monte_carlo(dict(BASE, wind_speed=1e300, wind_angle=90.0), {"num_simulations": 3}))
    check("run_monte_carlo is imperial", text is not None and says_imperial(text), text)


def test_fast_integrate_carries_the_message():
    print("test_fast_integrate_carries_the_message")
    ok = fast_integrate(dict(BASE), [], 500.0, 0.0, np.array([0, 0, 0, 823.0, 0, 0.0]), (0.0, 30.0), ATMO)
    check("a good flight succeeds with no message", ok["success"] and ok["message"] is None, ok["message"])
    # A launch speed that carries the flight above the modelled atmosphere (the kernel is SI).
    high = fast_integrate(dict(BASE), [], 1000.0, 0.0, np.array([0, 0, 0, 823.0, 5e8, 0.0]), (0.0, 30.0), ATMO)
    check("the failed flight is success=False", high["success"] is False)
    check("its message names the speeds in m/s", says_metric(high["message"] or ""), high["message"])
    bad_wind = fast_integrate(dict(BASE), [(-5.0, 90.0, 1000.0)], 500.0, 0.0,
                              np.array([0, 0, 0, 823.0, 0, 0.0]), (0.0, 30.0), ATMO)
    check("a malformed wind segment says which",
          bad_wind["success"] is False and "speed_kmh" in (bad_wind["message"] or ""), bad_wind["message"])


def test_monte_carlo_parallel_carries_the_failures():
    print("test_monte_carlo_parallel_carries_the_failures")
    base = dict(BASE, target_distance=500.0)
    samples = np.array([[1e9, 45.0]] * 3)  # muzzle velocity m/s and muzzle angle degrees
    names = ["muzzle_velocity", "muzzle_angle"]
    fast = monte_carlo_parallel(base, samples, names, use_full_solver=False)["metadata"]
    check("fast kernel: every run failed", fast["failed_runs"] == 3 and fast["valid_runs"] == 0, fast)
    messages = list(fast["failure_messages"])
    check("fast kernel: one reason, counted", fast["failure_messages"] == {messages[0]: 3} if messages else False, fast)
    check("fast kernel: worded in fps and mph", bool(messages) and says_imperial(messages[0]), messages)
    wind = np.array([[1e300]] * 4)
    full = monte_carlo_parallel(base, wind, ["wind_speed"], use_full_solver=True)["metadata"]
    messages = list(full["failure_messages"])
    check("full solver: worded in fps and mph", bool(messages) and says_imperial(messages[0]), messages)
    good = monte_carlo_parallel(base, np.array([[2700.0 * 0.3048 + d] for d in range(5)]), ["muzzle_velocity"])
    check("a clean run has no failure messages", good["metadata"]["failure_messages"] == {})


def rayleigh_sigma(x, y):
    n = len(x)
    r2 = (x - x.mean()) ** 2 + (y - y.mean()) ** 2
    c_g = math.sqrt(n - 1) * math.exp(math.lgamma(n - 1) - math.lgamma(n - 0.5))
    return c_g * math.sqrt(r2.sum() / (2 * (n - 1)))


def check_radii(name, d, x, y):
    n = len(x)
    radii = np.hypot(x - x.mean(), y - y.mean())
    check(f"{name}: n", d["n"] == n, d["n"])
    check(f"{name}: centre", abs(d["center_x"] - x.mean()) < 1e-12 and abs(d["center_y"] - y.mean()) < 1e-12)
    check(f"{name}: measured mean radius", abs(d["mean_radius"] - radii.mean()) < 1e-12)
    check(f"{name}: r50 is the median radius", abs(d["r50"] - np.median(radii)) < 1e-9, (d["r50"], np.median(radii)))
    check(f"{name}: r50 <= r90 <= r95 <= r99", d["r50"] <= d["r90"] <= d["r95"] <= d["r99"])
    sigma = rayleigh_sigma(x, y)
    check(f"{name}: Rayleigh sigma", abs(d["rayleigh_sigma"] - sigma) < 1e-12 * max(1.0, sigma), (d["rayleigh_sigma"], sigma))
    for key, k in [("rayleigh_mean_radius", math.sqrt(math.pi / 2)), ("rayleigh_r50", math.sqrt(2 * math.log(2))),
                   ("rayleigh_r90", math.sqrt(2 * math.log(10))), ("rayleigh_r95", math.sqrt(2 * math.log(20))),
                   ("rayleigh_r99", math.sqrt(2 * math.log(100)))]:
        check(f"{name}: {key}", abs(d[key] - sigma * k) < 1e-12 * max(1.0, sigma), (d[key], sigma * k))
    check(f"{name}: min_shots_beyond", d["min_shots_beyond"] == 10)
    check(f"{name}: supported flags follow n*(1-p) >= 10",
          d["measured_supported"] == {"r50": n * 0.5 >= 10, "r90": n * 0.1 >= 10 - 1e-9,
                                      "r95": n * 0.05 >= 10 - 1e-9, "r99": n * 0.01 >= 10 - 1e-9},
          d["measured_supported"])


def test_miss_radii():
    print("test_miss_radii")
    rng = np.random.default_rng(7)
    out = run_monte_carlo(BASE, {"num_simulations": 200, "velocity_std_dev": 3.0, "angle_std_dev": 0.0005,
                                 "wind_speed_std_dev": 2.0, "azimuth_std_dev": 0.0005,
                                 "target_distance": 500.0})
    d = out["miss_radii"]
    check("run_monte_carlo carries miss_radii", isinstance(d, dict))
    pos = np.array(out["impact_positions_yz_m"])
    arrived = out["target_arrival_count"]
    check("every sample arrived in this case", arrived == len(pos), (arrived, len(pos)))
    check_radii("run_monte_carlo", d, pos[:, 1], pos[:, 0])  # x = lateral (z), y = vertical (y)

    # monte_carlo_parallel: lateral = wind drift, vertical = drop, from sampled velocities and winds.
    mv = 2700.0 * 0.3048 + rng.normal(0, 3.0, 300)
    wind_kmh = 16.0 + rng.normal(0, 4.0, 300)
    res = monte_carlo_parallel(dict(BASE, target_distance=500.0, wind_angle=90.0),
                               np.column_stack([mv, wind_kmh]), ["muzzle_velocity", "wind_speed"])
    d = res["dispersion"]["miss_radii"]
    check("monte_carlo_parallel carries miss_radii in dispersion", isinstance(d, dict))
    check("the centre is the mean of the group", math.isfinite(d["center_x"]) and d["n"] == 300, d["n"])
    check("Rayleigh R50 exceeds nothing silly", 0 < d["rayleigh_r50"] < d["rayleigh_r99"])
    tiny = run_monte_carlo(BASE, {"num_simulations": 1, "target_distance": 500.0})
    check("one sample has no miss radii", tiny["miss_radii"] is None)


def caught(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fn()
    return [str(x.message) for x in w]


def test_unread_names_warn():
    print("test_unread_names_warn")
    state = np.array([0, 0, 0, 823.0, 0, 0.0])
    call = lambda d: fast_integrate(d, [], 100.0, 0.0, state, (0.0, 5.0), ATMO)  # noqa: E731
    quiet = caught(lambda: call(dict(BASE)))
    check("a dict with no ignored key is quiet", quiet == [], quiet)
    texts = caught(lambda: call(dict(BASE, wind_speed=10.0, temperature=30.0)))
    check("fast_integrate warns for wind_speed", any("'wind_speed' is not read" in t and "wind_segments" in t for t in texts), texts)
    check("fast_integrate warns for temperature", any("'temperature' is not read" in t and "atmo_params" in t for t in texts), texts)
    texts = caught(lambda: BallisticInputs.from_dict(dict(BASE, enable_spin_drift=True)))
    check("from_dict names the switch enable_spin_drift means",
          any("'enable_spin_drift'" in t and "use_enhanced_spin_drift" in t for t in texts), texts)
    # The constructors and setters of the typed classes refuse unknown names outright.
    check("BallisticInputs(unknown=...) is a TypeError", "unexpected keyword" in (raised(lambda: BallisticInputs(enable_spin_drift=True)) or ""))
    check("WindConditions(unknown=...) is a TypeError", "unexpected keyword" in (raised(lambda: WindConditions(speed=3)) or ""))

    def set_unknown():
        BallisticInputs().enable_spin_drift = True

    check("setting an unknown attribute raises", raised(set_unknown) is not None)


if __name__ == "__main__":
    for test in (
        test_refusal_is_worded_in_fps_and_mph,
        test_fast_integrate_carries_the_message,
        test_monte_carlo_parallel_carries_the_failures,
        test_miss_radii,
        test_unread_names_warn,
    ):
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
