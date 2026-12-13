# ballistics-engine

High-performance ballistics trajectory engine with professional physics modeling.

## Updating to 0.54.0

Changes since 0.53.0, on engine 0.54.0. Numbers are from running this binding with the 0.53.0 wheel
against this one.

**A refusal that names speeds uses your units.** A flight carried above the modelled atmosphere (an
absurd muzzle velocity or wind) always named its speeds in m/s, though this API takes fps and mph. The
imperial entry points now say fps, mph and feet, as the CLI's `--units imperial` does: `TrajectorySolver`
(`solve` and `auto_zero=True`), `auto_zero_inputs`, `calculate_zero_angle`, `run_monte_carlo` and
`monte_carlo_parallel`. A 2700 fps load in a `1e300` mph wind was `... at a muzzle velocity of 823.0 m/s
and a wind of 4.470e299 m/s the flight leaves the modelled atmosphere, which ends 84000 m above mean
sea level ...` and is now `... at a muzzle velocity of 2700.0 fps and a wind of 1.000e300 mph the flight
leaves the modelled atmosphere, which ends 275591 ft above mean sea level ...`. `fast_integrate` takes an
SI state, and `bridge_call` speaks SI, so both keep m/s. The engine words a Monte Carlo kernel failure as
text in m/s; `monte_carlo_parallel(..., use_full_solver=False)` rewords it with the sample's own muzzle
velocity and wind, so your 2700 fps reads `2700.0 fps` (converting the engine's printed 823.0 m/s back
gives 2700.1). A sample whose values the message does not print is converted from the message's numbers.

**`fast_integrate` and `monte_carlo_parallel` say why a flight failed.** `fast_integrate` returns a
`message` beside `success`: `None` when it succeeded, else the engine's reason (a flight above the
atmosphere in m/s, a malformed wind segment or atmosphere zone by name, or a step that reached a
non-finite state). A launch with a vertical speed of `5e8` m/s read `success=False` with nothing else;
it now reads `trajectory failed: at a muzzle velocity of 5.000e8 m/s and a wind of 0.0 m/s the flight
leaves the modelled atmosphere ...`. `monte_carlo_parallel`'s `metadata` gains `failure_messages`, each
distinct reason mapped to the number of runs it ended (`{}` when none failed; a sample that stopped short
of the target is `trajectory did not reach target distance`). Before, a refused run was only a count in
`failed_runs`.

**Monte Carlo results carry the miss radii.** `run_monte_carlo` returns `miss_radii`, and
`monte_carlo_parallel` returns `dispersion["miss_radii"]`: the measured mean radius and R50 (the CEP),
R90, R95 and R99 about the group's own centre, and the Rayleigh (circular normal) sigma, mean radius and
R50 to R99, in meters, with the field names of the CLI's `monte-carlo -o json` `dispersion` and
`ballistics-r`: `n`, `center_x`, `center_y`, `mean_radius`, `r50`, `r90`, `r95`, `r99`, `rayleigh_sigma`,
`rayleigh_mean_radius`, `rayleigh_r50`, `rayleigh_r90`, `rayleigh_r95`, `rayleigh_r99`,
`measured_supported` (a dict by `r50`, `r90`, `r95`, `r99`) and `min_shots_beyond` (10). A measured
percentile with fewer than 10 shots beyond it (R50 needs 20 shots, R90 100, R95 200, R99 1000) is low and
noisy: read the Rayleigh figure for a small group. `run_monte_carlo`'s group is the samples that reached
the target plane (lateral = `impact_positions_yz_m`'s second value, vertical = its first); it is `None`
with fewer than two. `monte_carlo_parallel`'s group is wind drift and drop. Radii are measured about the
group's mean, so they differ from `target_plane_cep_m`, which measures each miss from the point of aim.

**Names an entry point never reads.** An inputs dict already warned for a key no entry point reads, and
the typed classes (`BallisticInputs`, `WindConditions`, `AtmosphericConditions`, `TrajectorySolver`)
already refuse an unknown keyword or attribute. Two gaps are closed. `fast_integrate` and `derivatives`
take the muzzle angle in the state, the wind in `wind_segments` and the station air in `atmo_params`, so a
dict's `muzzle_angle`, `wind_speed`, `wind_angle`, `temperature` and `pressure` flew nothing there; each
now raises a `UserWarning` naming the argument to use. And `enable_spin_drift` (the name `fast_integrate`'s
callers know) in a dict now warns `did you mean 'use_enhanced_spin_drift'`; the dict's switch is
`use_enhanced_spin_drift`. The bridge already refuses an unknown field (`unknown_field`).

**`cargo test` runs.** The crate's Rust unit tests aborted on a missing Python symbol, because the
`extension-module` feature leaves libpython unresolved. The feature is now optional and maturin turns it
on (`features = ["extension-module"]` in `pyproject.toml`), so wheels are unchanged and `cargo test` links
libpython. It needs a Python the test binary can load at run time: point `PYO3_PYTHON` at one, and on
Linux put its `LIBDIR` on `LD_LIBRARY_PATH` (the new `rust-tests` CI job does). The Python checks stay
`python test_*.py` after `maturin develop`.

**Engine 0.54.0.** (Built against the engine's integration branch; the numbers are from running it.)

- **A plastic tip.** `BallisticInputs(plastic_tip_length_inches=...)` (also a read/write property), a dict's
  `plastic_tip_length_inches` (or `plastic_tip_length`, inches too, like `bullet_length`) and `from_dict`
  carry the tip's length, part of `bullet_length_inches`. It applies the Courtney & Miller (2012, arXiv
  1410.5340) correction, which takes the metal length for the bullet's moment of inertia: the 178 gr .308,
  1.40 in long with a 0.12 in tip, 1:10, 2650 fps, reads Sg 1.73 without the tip and 2.05 with it, the CLI's
  `stability` numbers, and the solvers fly the tip in spin drift and aerodynamic jump. Refused as the engine
  refuses it, a `ValueError` naming the reason: a negative or non-finite tip, a tip as long as the bullet or
  longer, and a tip with no stated `bullet_length_inches` (the mass-based estimate is no stand-in for a
  length that includes the tip). A tip set on an existing `BallisticInputs` longer than its bullet is refused
  when the solver runs.
- **`miller_stability(inputs, atmos_params=None)`** is the CLI's `stability` Sg for an inputs dict (Miller's
  rule in the air of `atmos_params`, or the dict's `temperature` and `pressure`; the tip included).
  `compute_stability_advanced` takes `plastic_tip_length_inches`, and `compute_stability_coefficient`
  reads the dict's tip; both apply the same correction (178 gr .308, 1.4 in, 0.12 in tip: 1.5130 to 1.7937).
- **The subsonic Miller floor.** Below 1120 ft/s the velocity factor keeps its 1120 ft/s value, so a subsonic
  load's Sg is no longer too low: a 300 BLK 220 gr .308, 1.5 in, 1:8, 1000 fps reads Sg 2.05 (it was 1.97, the
  factor `(1000/1120)^(1/3)` = 0.963 lower). Spin drift, aerodynamic jump and the default twist for subsonic
  loads move with it.
- **Aerodynamic jump.** The engine's standalone jump helpers now give the jump the solvers fly (a 175 gr
  .308, 1:10, 10 mph from the right: 0.070 to 0.477 MOA). This binding exposes no standalone jump helper, so
  the only jump it flies is the solver's `enable_aerodynamic_jump`, which was already Litz's estimator and
  moves only with the Sg above (the subsonic floor and a tip).
- **`fast_integrate` and the tip.** `fast_integrate` flies the dict's plastic tip (it reads the bullet geometry),
  and its failure `message` now names a tip the engine refuses. The engine's raw integrator now adds the
  Litz spin drift for `enable_spin_drift`; `fast_integrate` already did through `use_enhanced_spin_drift`
  and does not move (168 gr, 0.475 G7, 2700 fps, 1000 yd: 0.2770 m of lateral drift with the switch on,
  0.0 off, the same on the 0.53.0-era and the current engine).
- **`miss_radii` carries a confidence interval for sigma:** `rayleigh_sigma_lower`, `rayleigh_sigma_upper`
  and `sigma_confidence` (0.9), in meters like the rest: the chi-square interval with 2(n - 1) degrees of
  freedom.
- **Exact zero crossings.** `TrajectoryResult.line_of_sight_crossings_m` lists the exact distances, in
  meters and ascending, where the path crosses the line of sight (empty without
  `enable_trajectory_sampling`). The sampled `"zero_crossing"` flag marks the sample nearest each of them, so
  two crossings inside one `sample_interval_m` are both found. With a 2700 fps, 168 gr, 0.475 BC load, a
  100 yd auto-zero, 2 in sight height and a 100 yd interval, the 100 yd row (drop 0.00) was flagged only
  `apex` and is flagged `zero_crossing` and `apex` now; the crossings are 77.46 and 99.66 yd. This corrects
  the 0.53.0 text below, and moves its G1 0.505, 175 gr, 2650 fps, 200 yd zero case from flags at 100 and 200
  yd to 0 and 200 yd (the exact crossings are 36.2 and 200.0 yd): 0.53.0 found a crossing only as a change of sign between two neighbouring samples
  (or a sample within 1e-6 m of the line) and placed it by a straight line between them, so it did not "mark
  the sample nearest each crossing" when two fell between the same two samples.

**A dict's `shooting_angle` over a quarter turn warns.** `shooting_angle` is radians and `wind_angle` is
degrees, so `shooting_angle=20` flew a 1145.9 degree slope; it now warns, naming `shooting_angle_degrees`,
and the value still flies as given.

## Updating to 0.53.0

This covers the move from 0.52.0 (engine 0.52.0) to 0.53.0 (engine 0.53.0). Numbers are from running the
0.52.0 release of this binding against this one on the Quick Start load below (168 gr, G7 0.505, 2650 fps,
1.5 in sight, 100 yd zero, 10 mph from 90 degrees, `auto_zero=True`) unless another load is named. The
Quick Start's 0.53.0 time of flight, impact velocity and impact energy, with and without its
`atmosphere`, are the 0.53.0 CLI's to every digit (`trajectory ... --auto-zero 100 --bore-height 0
--ignore-ground-impact`). The engine's full list is its
[CHANGELOG](https://github.com/ajokela/ballistics-engine/blob/main/CHANGELOG.md).

**What moves.**
- **An omitted pressure is the ICAO 1013.25 hPa.** Where you leave the pressure out on the imperial side
  (`AtmosphericConditions()` without `pressure_inhg`, a `TrajectorySolver` with no `atmosphere` and no air
  in its dict, `calculate_zero_angle` without `pressure_inhg` or a dict `pressure`), the binding flew 29.92
  inHg, which is 1013.2079 hPa, while a dict's omitted pressure flew 1013.25 hPa, so one shot flew two
  airs. Both now fly 1013.25 hPa, as the CLI does from 0.53.0, and `AtmosphericConditions().pressure_inhg`
  reads 29.921255579748475 (was 29.92). The Quick Start with its `atmosphere` left out: impact velocity
  1829.6337 to 1829.6029 fps, impact energy 1248.5421 to 1248.5019 ft-lb, time of flight 1.363489 to
  1.363501 s, drop at 1000 yd 279.5789 to 279.5826 in, drift -40.7287 to -40.7307 in. The CHANGELOG's case
  (175 gr G7 0.262, 2650 fps, 60 in bore, 1000 yd) goes from 1202.2505967611962 to 1202.2025350209005
  fps, which the dict's `pressure=1013.25` now flies bit for bit. Pass `pressure_inhg=29.92` for the old
  air (it flies 1202.251135670344 fps now, by the exact factor below). The bridge's card requests follow:
  `card.range_table` for the Quick Start load reads 279.5781 to 279.5819 in at 1000 yd. A typed pressure
  moves only by the exact factor below.
- **Every unit conversion uses its exact constant.** inHg is 33.86388640341 hPa (it was 33.8639), the
  energy's foot-pound 1.3558179483314004 J (it was 1.35582) and the engine's m/s to fps 1/0.3048 (it was
  3.28084). The Quick Start with its 72 degF / 29.31 inHg air: impact velocity 1859.78634 to 1859.78667
  fps, impact energy 1290.0335 to 1290.0359 ft-lb (the foot-pound alone is 1.5e-6 of it), time of flight
  1.35231685 to 1.35231673 s, drop at 1000 yd 276.03938 to 276.03934 in. `monte_carlo_parallel`'s
  `energy_ft_lbs` moves with it (G1 0.475, 168 gr, 2700 fps, 600 yd: 1050.77273 to 1050.77302).
- **The sampled zero-crossing flag marks the sample nearest each crossing** of the line of sight (0.53.0
  found a crossing only as a sign change between two samples: see "Exact zero crossings" above); it marked
  the first sample past it. `sampled_points[i]["flags"]` with `sample_interval_m` 91.44 (100 yd), 175 gr,
  2650 fps, `auto_zero=True`: a 200 yd zero (G1 0.505) flagged 100 and 300 yd and flags 100 and 200; a
  300 yd zero (G7 0.262) flagged 100 and 400 yd and flags 0 and 300, the CLI's `--sample-trajectory` rows.
  The samples' distances, drops and times move only by the pressure above.
- **`use_bc_segments` without a ladder flies the ladder the engine estimates** in `TrajectorySolver`,
  `monte_carlo_parallel` (fast and full), `run_monte_carlo`, `calculate_zero_angle` and `auto_zero_inputs`.
  They flew the scalar BC; `fast_integrate` already flew the ladder. The CHANGELOG's 140 gr .264 G7 0.326
  at 2710 fps reaches 500 yd at 2044.7197 fps where it reached 2051.1346 (`TrajectorySolver`; the CLI's
  `--use-bc-segments` gives 2044.7197317681184), and its 500 yd zero moves from 4.080200 to 4.085922 mrad.
  `run_monte_carlo` with `use_bc_segments` ends its 2000 m flight at 265.4730 m/s where it ended at 269.1890.
- **`derivatives` flies the sheared wind `fast_integrate` flies.** With `enable_wind_shear` and wind
  segments it built its own wind seeded with the first segment's, so it kept that wind past the last
  segment, where `fast_integrate` flies calm, and a calm first segment switched the shear off for the rest.
  It now reads the engine's new `try_get_wind_at_position`. 168 gr G1 0.475 at 800 m/s, 100 m up and 500 m
  downrange, `power_law`, 10 mph from 90 degrees: with one segment ending at 300 m the lateral acceleration
  was -3.9267 m/s2 and is 0.0 (calm); with calm to 300 m and the wind beyond, it was -2.8200 and is -3.9267,
  the same as the wind all the way.
- **`fast_integrate` ends at the end of `t_span`.** The adaptive RK45 kernel's last row was its last
  range-spaced save, so `t_span` (0, 1) ended at 0.995 s; the last row is now the state at 1.0 s (or at
  the target or the ground). The rows the two share agree to 2.4e-8 relative.
- **Wind shear no longer changes the RK45 step.** `fast_integrate` with shear raised the step, so a flat
  flight under 10 m (where the shear's ratio is 1) differed from `none`: 168 gr G1 0.475 at 800 m/s, 300 m
  in a 10 mph crosswind, drifted -0.226115 m under `power_law` and -0.226081 m under `none`. Both now fly
  -0.226081 m, bit for bit.

**Newly erroring calls, and a refusal that now names its cause.**
- **`enable_coriolis` without a `latitude`** in any inputs dict (`BallisticInputs.from_dict`,
  `fast_integrate`, `derivatives`, `calculate_zero_angle`, `auto_zero_inputs`, `run_monte_carlo`,
  `monte_carlo_parallel`) flew no Coriolis at all; it is now a `ValueError`, as the CLI's `trajectory
  --enable-coriolis` without `--latitude` is: `enable_coriolis needs latitude: the Coriolis deflection follows
  from the latitude, which has no default; add latitude in degrees (and shot_direction in degrees, else the
  shot is taken as due north)`. A `latitude` sampled through `monte_carlo_parallel`'s `param_names` counts.
- **A flight carried above the modelled atmosphere** (an absurd muzzle velocity or wind) was refused as the
  station temperature (`temperature_c = 15: the air aloft would fall below absolute zero ...`) and now names
  the speeds: `Trajectory calculation failed: trajectory failed: at a muzzle velocity of 823.0 m/s and a wind
  of 4.470e299 m/s the flight leaves the modelled atmosphere, which ends 84000 m above mean sea level (check
  the muzzle velocity, the wind and their units)`. The bridge's `solve` reports it as `solve_failed` with no
  path where it was `invalid_value` at `$.atmosphere.temperature_k`.

**Engine 0.53.0 through the bridge.** `solve` and the card requests read a drag model in any case: 0.52.0
refused `"g7"` in a `solve` and `"G7"` in a `card.*` request. `card.range_table` reads drop, velocity,
energy and time from the flight through the wind, not from a windless one: the Quick Start load in a 20 mph
headwind (`wind_direction_deg` 0) read 279.5781 in and 1829.6343 fps at 1000 yd, the calm numbers, and
reads 281.7133 in and 1814.2747 fps. `profile.normalize` and `profile.validate` read a metric profile with
no `temperature` or `pressure` as 15 and 1013.25 (degC, hPa); they read 59 and 29.92, the imperial numbers,
and `profile.validate` called it invalid (`no such air exists`). The CLI-only and browser-only items do not
reach this binding.

## Updating to 0.52.0

This covers the move from 0.51.1 (engine 0.51.0) to 0.52.0 (engine 0.52.0): the binding's own changes first, then the engine's, under "Engine 0.52.0" below.

A value you leave out now gives the CLI's answer for the same load wherever the two differed,
and an input the binding used to accept and drop is now flown or refused. The examples fly a
175 gr, 0.308 in bullet (BC 0.262) at 2650 fps; where a drag model is named it is named, and
everything else is left out. "Bore y" is the height in inches relative to the muzzle. Calls that
pass the input explicitly do not change.

**A BC always comes with its drag model.** In 0.51 a BC passed without a drag model flew as G7.
This release's CLI-matching default would have flown it as G1 without a word (the 0.262 load
drops 173 in at 600 yd on G1 and 120 in on G7), so a BC with no drag model is refused instead:
`BallisticInputs(bc=0.262)`, a dict with `bc` / `bc_value` / `bc_segments` / `bc_segments_data` and no
`drag_model` or `bc_type`, a sampled `bc_value` in `monte_carlo_parallel`, the `bc_used` of
`derivatives`, and a `bridge_call` request with a `ballistic_coefficient` and no `drag_model`
(a failure envelope, as every bridge failure is) all say `bc 0.262 was given without drag_model;
a BC means nothing without the drag model it was published for, so pass drag_model (g1, g2, g5, g6,
g7, g8, gi, gs or ra4).` Pass `BallisticInputs(bc=0.262, drag_model="G7")`. Giving neither a BC nor a
model is the default pair, BC 0.5 on G1, and the CLI is unchanged (`-b` without `--drag-model`
is still G1). Setting `inputs.bc = x` on an existing object keeps its model.

**What moves.**
- **Auto-zero is the rifle's zero on a level range.** `TrajectorySolver(auto_zero=True)` and
  `auto_zero_inputs` zeroed with the shot's full inputs; the CLI's `trajectory --auto-zero` and the
  browser solve the zero with the slope, cant and Coriolis stripped, then fly the full inputs at that
  angle. They now do the same (`shooting_angle`, `cant_angle`, `enable_coriolis`, `latitude`
  and `shot_direction` are left out of the zero solve only). A Coriolis shot (latitude 45, shot direction
  90, G1 load, 100 yd zero) zeroes at 1.303100 mrad before and 1.309204 now, and its bullet height
  above the bore at 300 / 600 yd goes from -15.6134 / -144.1683 in to -15.5475 / -144.0365, the CLI's.
  A shooting angle of 20 degrees and a 10 degree cant flew the CLI's numbers already and are unchanged.
- **Dict wind and air reach the solver.** `BallisticInputs.from_dict` took `wind_speed`, `wind_angle`,
  `temperature`, `pressure`, `humidity` and `altitude` and a `TrajectorySolver` dropped them
  (it flew the `wind` and `atmosphere` arguments, or none). It now flies the dict's when the argument
  is left out; an argument still wins. A 10 mph (16.09344 km/h) wind from 90 degrees was 0.0 / 0.0 in
  of drift at 300 / 600 yd and is -14.4602 / -71.406 in, the CLI's; 35 degC air moved bore y at 300 / 600 yd
  from -29.905 / -173.3483 to -29.3523 / -165.1898 (CLI -29.352 / -165.1847; its pressure is 1013.25
  hPa). `calculate_zero_angle` likewise reads the dict when its keyword is left out: for the G1 load at 300
  yd the zero was 2.954102 mrad whatever the dict said, and is 3.060150 for `temperature=-20` and 2.973938 for a
  40 km/h headwind (`wind_speed=40, wind_angle=0`).
- **Strings are parsed as the CLI parses them.** `wind_shear_model` takes the CLI's names and aliases
  (`none`, `logarithmic`, `power_law`/`power-law`/`powerlaw`/`exponential`, `ekman_spiral`/`ekman-spiral`/`ekman`,
  `custom_layers`/`custom-layers`/`custom`, in any case, kept as the canonical name); anything else used to fly
  the power law. `transonic_correction`'s `shape_str`, `get_projectile_shape`'s `g_model`
  (it compared to "G7" exactly, so "g7" read as another model), `compute_stability_advanced`'s `bullet_type`
  (the engine read any other string as the generic bullet) and `monte_carlo_parallel`'s `param_names`
  (an unknown name was dropped) are validated the same way.
- **Unknown dict keys warn.** A key none of the dict functions read is a `UserWarning` that names it and, when a valid
  key is within edit distance 2, the nearest one: `inputs dict: unknown key 'muzzle_velocty' is not read;
  did you mean 'muzzle_velocity'?`. `run_monte_carlo`'s `params` do the same. It never raises, so extra keys
  sent on purpose still work (filter the warning if you do).
- **Sight height: 2 in.** `sight_height_inches` left out is 2.0, as the CLI's `zero` and
  `trajectory --auto-zero`; it was 1.5. The 100 yd zero (G1, `calculate_zero_angle` and
  `auto_zero_inputs`) was 1.168823 mrad and is 1.309204 mrad, the CLI's `ballistics zero`.
- **Integrator: adaptive RK45 in the dict path.** `from_dict` and the dict functions that fly the
  full solver (`calculate_zero_angle`, `auto_zero_inputs`, `run_monte_carlo`, and
  `monte_carlo_parallel` with `use_full_solver=True`) integrated with fixed-step RK4 unless the
  dict said `use_adaptive_rk45`; they now use RK45 as the CLI and `BallisticInputs(...)`
  already did. G1
  bore y at 100 / 300 / 600 / 900 yd moves from -2.7089 / -29.9064 / -173.3650 / -568.9890 to
  -2.7102 / -29.9065 / -173.3692 / -568.9927, and the 100 yd zero (2 in sight height) from
  1.307678 to 1.309204 mrad. `use_rk4=False` without `use_adaptive_rk45` still flies Euler.
- **Twist and bullet length: the CLI's estimates.** Left out, `twist_rate_inches` and
  `bullet_length_inches` are the engine's Miller-inverse twist and mass-based length for the
  bullet (1:11.223 in and 1.2221 in for this one) instead of 11.25 and 1.2. They matter only
  where the twist is used: with `use_enhanced_spin_drift` G7 windage at 300 / 900 yd moves from
  0.6907 / 8.0605 in to 0.6704 / 7.8218 in. The estimate is made when the object is built and
  does not follow later changes to the weight, diameter or velocity.
- **Max range: 1000 yd.** A `TrajectorySolver` stopped at the engine's 1000 m (1093.61 yd) when
  you did not call `set_max_range`; it now stops at 1000 yd, as the CLI's `--max-range`. For
  the G1 load the last point goes from 1093.61 yd (time of flight 2.7068 s, impact velocity
  793.15 fps) to 1000.00 yd (2.3602 s, 833.06 fps). `set_max_range` still overrides it.
- **Powder model: 1 fps per degF from 70 degF.** With `use_powder_sensitivity` set in a dict
  and `powder_temp_sensitivity` / `powder_temp` left out, the slope is 0.54864 m/s per degC
  (1 fps per degF) and the reference 21.1111 degC (70 degF), as the CLI's
  `--use-powder-sensitivity`. They were 0 and 70 degC, so switching the model on did nothing.
  Those two dict keys are degC and m/s per degC.
- **Powder model: the temperature of the air the shot is flown in.** The adjustment read the
  dict's (or inputs') own `temperature` while a `TrajectorySolver` flew the air of its
  `AtmosphericConditions`, so the two could disagree. The CLI has one `--temperature` for both;
  now so does the binding: `TrajectorySolver` (with or without `auto_zero`), `auto_zero_inputs`
  with `atmo`, and `calculate_zero_angle` with `temperature_f` use the flown air's temperature,
  and `run_monte_carlo` already did. In 95 degF air with the G1 load and the powder model on
  (slope 0.54864 m/s per degC from 70 degF), muzzle velocity was 2639.0 fps with the dict
  temperature left out or 15 degC, 2576.0 fps at -20 degC and 2675.0 fps at 35 degC. It is now
  2675.0 fps whatever the dict says, the CLI's `--temperature 95 --use-powder-sensitivity`, and
  bore y at 300 / 600 yd goes from -29.6136 / -166.7248 (dict temperature left out) to
  -28.7651 / -161.7597, the CLI's. The 100 yd zero (2 in sight height, dict temperature left
  out) goes from 1.171875 to 1.290894 mrad.
- **Drag model names: any of the engine's nine, any case.** `drag_model` / `bc_type` strings are
  parsed as the engine's `DragModel::from_str` does: G1, G2, G5, G6, G7, G8, GI, GS and RA4, in
  any case. The dict's `drag_model` string used to fly G7 for anything but "G1", "G6" and
  "G8" written in capitals, so `"g1"`, "G2", "G5", "GI", "GS" and "RA4" all flew G7. With the
  load above (flown from the bore, bore y at 300 / 600 / 900 yd): `"g1"` was -25.61 / -119.87 /
  -323.18 (G7) and is -29.91 / -173.37 / -568.99; "G2" was the same G7 numbers and is
  -25.47 / -118.86 / -321.10; "GI" is now -30.14 / -174.32 / -565.99; "RA4" -29.11 / -159.00 /
  -502.97. Each of the nine matches the CLI's `--drag-model` to 0.001 in. `DragModel` has
  `g2()`, `g5()`, `g6()`, `gi()`, `gs()`, `ra4()` and `DragModel.from_name("ra4")` as well, and
  `get_drag_coefficient` takes the nine names.
- **Atmosphere helpers: 50 percent humidity.** `calculate_atmosphere(altitude_m, ...)` and
  `get_local_atmosphere(altitude_m, ...)` took dry air (0 percent) when `humidity_percent` was
  left out; they now take 50, as the engine's flights and the CLI's `--humidity`. At sea level
  the air density goes from 1.225521 to 1.221631 kg/m3 and the speed of sound from 340.294 to
  340.748 m/s. Pass `humidity_percent=0.0` for the old answer.
- **Dict `use_form_factor` is false** (it was true), and **`tipoff_decay_distance` is 50**
  (it was 20). Neither moved a result in a run: with a bullet name set, flights with the form factor on and
  off were identical, and a tip-off yaw of 0.02 flew the same path at decay distances of 20 and
  50. Both are now the engine's and the CLI's values.

**What is new.** `DragModel.g2()`, `g5()`, `g6()`, `gi()`, `gs()`, `ra4()` and
`DragModel.from_name(name)`, so the class API can fly every model the engine has. The defaults of
every input are listed under "Defaults, and how they compare with the CLI" below.

**Kept as this binding's own, and now documented.** The bore height (`muzzle_height_inches` 0,
the CLI's 60 in) and the ground (the CLI stops a flight at the ground, this does not): they move
the 900 yd drop by 0.084 in (a 60 in bore reproduces the CLI to 4 decimals), and a level bore
shot from 60 in ends at 400.88 yd in the CLI. The Monte Carlo spreads
(`run_monte_carlo`'s `params`), the bullet and velocity the CLI requires (`bc` 0.5,
168 gr, 2650 fps, 0.308 in, `zero_distance_yards` 100) and the unit conventions stay.

**Newly erroring calls.** All `ValueError` unless noted, each with a message that names the value and
what is accepted.
- **A BC without its drag model** (above): `BallisticInputs(bc=...)`, a dict with a BC key and no
  `drag_model` / `bc_type` (`from_dict` and every dict function), `monte_carlo_parallel` with a sampled
  `bc_value`, `derivatives` (its `bc_used` needs `drag_model` in the dict), and `bridge_call` (as an
  `{"ok": false}` envelope with `error.code` `invalid_value` and the path of the missing field).
- **Drag-model strings:** unknown names that flew G7 ("G3", a typo, ""), and substring forms ("G12" was G1,
  "xG7", "G7 ", "G1G7"). Message `invalid drag model 'x' [possible values: g1, g2, g5, g6, g7, g8, gi, gs, ra4]`.
- **Wind shear model:** anything that is not one of the CLI's names or aliases, which used to fly the power law
  (`bogus`, "power law", "logarithm"). `ekman_spiral` and `custom_layers` (and `ekman`, `custom`) parse as the CLI's names and are now flown (see "Engine 0.52.0"). `invalid value 'x' for 'wind_shear_model' [possible values: none,
  logarithmic, power_law, ekman_spiral, custom_layers]`.
- **Other strings:** an unknown `shape_str` or `g_model` (was Spitzer or not-G7), an unknown stability `bullet_type`
  (was the generic bullet), an unknown or mismatched `param_names` entry in `monte_carlo_parallel` (was
  dropped; also a different number of names and columns), and any `bullet_type` passed to
  `compute_spin_drift_advanced` (the engine never reads it; leave it out).
- **Inputs nothing reads:** `use_form_factor=True`, `use_cluster_bc=True` or a `bullet_cluster` (only the CLI
  applies the cluster BC), a `caliber_inches` or `weight_grains` that contradicts the diameter or mass, and
  `use_powder_sensitivity=True` in `fast_integrate` or `derivatives` (they integrate from the state you give
  and never apply the powder model; put the adjusted velocity in the state).

Nothing else raises where 0.51.1 did not: a sweep of 500 loads (velocity 0 to 4500 fps, mass 0 to 750 gr,
diameter 0 to 1 in, BC 0 to 1.2, each with `drag_model="G7"`) through `TrajectorySolver` from the class and the
dict, `calculate_zero_angle`, `auto_zero_inputs`, spin drift and the powder model, six calls each, succeeded
and failed on exactly the cases 0.51.1 did. `BallisticInputs(...)` also accepts `None` for
`bullet_length_inches` and `twist_rate_inches`.

**Engine 0.52.0.** The engine changes a user of this binding can reach, from the engine's CHANGELOG. Numbers are
from running the released 0.51.1 build against this one, except where the CHANGELOG's own are quoted.
- **`ekman_spiral` and `custom_layers` are flown; they were silent no-ops.** With `enable_wind_shear` on, both names
  were accepted and flew the wind exactly as entered, bit-identical to `none`. Now (CLI numbers, reproduced here to
  4 places; 168 gr, G1 0.475, 2700 fps, 10 mph crosswind from 90 degrees, launched at 2 degrees, lateral at 1200 yd in
  yards): none -4.4077, power_law -4.6462, logarithmic -4.6824, ekman_spiral (latitude 45 or -45) -4.6824 (was -4.4077),
  and two layers of 10 mph at 0 ft and 20 mph at 100 ft -6.4038 (was not expressible).
  - `ekman_spiral` is a two-layer neutral boundary layer: bit-identical to `logarithmic` below about 100 m, an Ekman
    spiral above it that veers in the north and backs in the south. A flat shot never leaves the surface layer, so
    it reads as `logarithmic`. Launched at 10 degrees to 2500 yd into a 10 mph headwind (`wind_angle` 0) the lateral
    is 0.0 under `logarithmic` and -1.2951 at `latitude` 45 and +1.2951 at -45; in the 10 mph crosswind the same
    shot reads -20.5197 (none), -28.6143 (logarithmic), -29.914 (latitude 45) and -30.0967 (latitude -45).
  - **New input `wind_layers`**: a list of `{"height_m": ..., "speed_mps": ..., "direction_deg": ...}` (metres above the
    ground, m/s, the direction the wind comes FROM on `wind_angle`'s scale), flown with
    `wind_shear_model="custom_layers"`. The layers are the wind, interpolated linearly in components between their
    heights and held beyond them; one layer is a constant wind. `fast_integrate` and `derivatives` read it too.
  - **Newly erroring** (`ValueError`, the engine's messages): `ekman_spiral` without a `latitude`, or within 5 degrees of
    the equator; `custom_layers` without `wind_layers`; `wind_layers` beside a `wind_speed`, a `WindConditions` or
    wind segments, or without the `custom_layers` model; two layers at one height; an unknown model name (this
    binding already refused those). `bridge_call("solve")` does the same through its failure envelope, with
    `atmosphere.latitude_rad` for Ekman, and the `wind_shear_model_not_modeled` warning is gone.
  - `fast_integrate` and `derivatives` call engine kernels that return only the launch point for shear they cannot
    fly, so this binding validates first and raises the same messages.
- **Wind segments with shear now get the shear.** A `TrajectorySolver` given `set_wind_segments` dropped the shear
  model: with `enable_wind_shear` on, `power_law`, `logarithmic` and `ekman_spiral` all flew the segments' wind as
  entered, the same as `none`. The solver now applies the shear to each segment's wind, read as the wind at 10 m, as
  `fast_integrate` with segments already did. The CLI refuses `--wind-segment` with shear, so there is no CLI number
  to match. From a run of 0.51.1 against this release (168 gr, G1 0.475, 2700 fps, launched at 2 degrees, lateral at
  1200 yd in yards):
  - one segment, 10 mph (16.09344 km/h) from 90 degrees for the whole flight: -4.4086 under every model before;
    now -4.6464 under `power_law` and -4.6825 under `logarithmic` (and `ekman_spiral` at latitude 45, which a shot this
    flat reads as `logarithmic`). Shear off or `none` is unchanged at -4.4086.
  - 10 mph to 600 yd (548.64 m), then 20 mph: -5.9506 under every model before; now -6.3563 under `power_law` and
    -6.4164 under `logarithmic`. Shear off or `none` reads -5.9523; that 0.0017 yd is the adaptive RK45 default
    above (0.51.1 with `use_adaptive_rk45=True` gives -5.9523 too), not the shear.

  Code that turned shear on beside segments and relied on it doing nothing should turn it off.
- **Every zero leaves out the shot's Coriolis.** `calculate_zero_angle`, `auto_zero_inputs` and the bridge's `solve`
  with `effects.coriolis` and a zero distance used to search the zero with Coriolis on; the engine now flies its
  zero trials without Coriolis, latitude (kept when `ekman_spiral` reads it) and shot bearing and the trajectory after the zero still carries them,
  as the CLI's `trajectory --auto-zero` does. `calculate_zero_angle` for the 168 gr G1 0.475, 2700 fps load with
  `enable_coriolis`, `latitude=45`, `shot_direction=90` (east), 2 in sight height, 100 yd zero: 1.245117 mrad before,
  1.251221 after (the zero without Coriolis). Bridge `solve`, 0.0508 m sight height, 91.44 m zero, latitude 45
  degrees, shot east: drop at 274.32 m and 548.64 m goes from 0.3388 / 2.3669 m to 0.3371 / 2.3636 m. The
  CHANGELOG's .308 168 gr G1 0.475 case at 2700 ft/s zeroed at 100 yd: the zero moves from 0.0713400 to
  0.0716897 degrees and the drops from 13.339 to 13.273 in at 300 yd and from 93.193 to 93.061 in at 600 yd, the CLI's.
  Shot west it moves from 0.0720394 to 0.0716897 degrees; shot north or south it does not move. Requests without
  Coriolis are unchanged. The truing forward model (`true.wind` with an Earth frame) moves by about 1e-7 mph at 1000 yd.
- **An inclined bridge `solve` zeroes the way the CLI does.** A `solve` request with a nonzero `shot.shooting_angle_rad`, a
  `zero_distance_m` and no `target_height_m` now zeroes the rifle level against its line of sight and flies the
  shot inclined; it used to search the inclined shot against a level line of sight's world height, cancelling the
  incline with no warning. From a run (G1 0.475, 168 gr, 2700 fps, 0.0508 m sight, 91.44 m zero, 600 m): `shooting_angle_rad`
  0.3 flew drops of 85.263 m at 274.32 m and the ground at 321 m (termination `ground_threshold`), and now flies
  0.3143 / 2.2554 m at 274.32 / 548.64 m; -0.3 went from -84.4522 / -166.9055 m to 0.3134 / 2.2461 m. The CHANGELOG's
  G7 0.243 case moves from a muzzle angle of -0.2987 rad to the level zero, 0.0012939 rad. The new
  `shot.zero_frame` (`"level"` or `"world"`) names the frame; `"world"` keeps the old search. A stated
  `target_height_m`, a level shot and a supplied `muzzle_angle_rad` are unchanged.
- **Card clicks follow the axis's unit.** `card.come_ups`, `card.range_table`, `card.wind` and `card.pdf` quantized an axis
  to whole clicks whenever a click graduation came with the request, whatever the unit. A graduation sent with a
  MIL, MOA, SMOA or IPHY unit is now ignored, as the CLI ignores it; a malformed one is still refused, and so is
  `clicks` without a graduation. `card.range_table`, 2650 fps, G7 0.262, 175 gr, 0.308 in, 1.5 in sight, 100 yd zero,
  `adjustment_unit: "mil"` with `elevation_click_value: "0.1mil"`: `drop_adj` at 200 / 300 / 400 yd was 6 / 14 / 23
  clicks and is 0.578 / 1.373 / 2.291 MIL. A stored card request that carried a graduation beside an angular unit
  reprints in that unit.
- **A wind card in clicks takes the windage graduation alone.** The same request with `card.wind`,
  `adjustment_unit: "clicks"`, `windage_click_value: "0.25moa"` and `wind_speeds: [5, 10]` was refused
  (`adjustment_unit 'clicks' requires elevation_click_value`) and now prints -3/-5, -4/-8, -6/-11 and -7/-15 clicks at
  200 to 500 yd. A request with only `elevation_click_value` prints what it did, and with both the windage graduation is used.
- **The windage correction of a zero set is dialed the way it says.** The card service's `range_table` and `wind`
  cards subtract it (it was added); for a 100 yd zero at 300 yd with 10 mph from the right, a set storing -0.1 read
  -0.75 MIL and the same load as a zero offset reads -0.55 (the CHANGELOG's numbers). Elevation does not change.
- **`true.dsf` no longer ends its flight at the ground.** A 2800 fps .308, G7 0.25, 175 gr, 1.5 in sight, 100 yd zero
  refused `dsf` at 600, 900 and 1100 yd as `trajectory does not reach 600 yd (solved to 527 yd)`; 600 and 900 yd are
  now refused only as supersonic (Mach 1.60 and 1.23) and 1100 yd derives a point (Mach 1.01) (the CHANGELOG's
  numbers). A point that derived before derives the same values. The 90%-of-range reliability warning now fires only
  for a flight that ended short of its solve envelope.
- **Rust API:** nothing in this binding's Python surface changes with `solve_json::ShotV1` and `ResolvedShotV1` gaining
  `zero_frame`, or with `wez::WezTargetSizeJson` gaining `diameter_m`. The CLI-only and browser-only items in the
  engine's CHANGELOG (option case, table layout, `--target-size`, PDF dope card text, the `lead` and `estimate-bc`
  changes) do not reach this binding.

**Newly erroring calls in 0.52.0 itself** (on top of the list above): `ekman_spiral` without a latitude at least 5 degrees
from the equator; `custom_layers` without layers; layers beside an entered wind; a card request with `clicks` and no
graduation for the elevation axis of `card.come_ups` / `card.range_table`.

## Updating from 0.51.0

**What moves.** `calculate_zero_angle(...)` and `auto_zero_inputs(...)` took `target_height_inches`
as the height of the aim point above the bore, so the default of 0 zeroed on the bore line, one
sight height below the line of sight. They now treat it as an offset from the line of sight
(positive up), and the default 0 zeroes on the line of sight, as the CLI's `ballistics zero`
does. Any code that used the default gets a larger angle and a bullet that flies higher.

For a 175 gr, 2650 fps, 0.308 in bullet with a 1.5 in sight height zeroed at 100 yd:

| Load | 0.51.0 zero angle | 0.51.1 zero angle |
|---|---|---|
| G7, BC 0.262 | 0.720215 mrad | 1.136780 mrad |
| G1, BC 0.505 | 0.720215 mrad | 1.138306 mrad |

Flown at those angles (G7), the bullet lands 1.50 in higher at 100 yd, 4.50 in higher at 300 yd
and 9.00 in higher at 600 yd. To get the old angle back, pass
`target_height_inches=-sight_height_inches`. `calculate_zero_angle` also now reads
`muzzle_height_inches` in inches like its other height inputs; it was left unconverted before,
which only mattered when you set it.

Nothing else moves: a `TrajectorySolver` without `auto_zero` flies exactly the numbers 0.51.0 did.

**What is new.**
- `TrajectorySolver(inputs, wind=None, atmosphere=None, auto_zero=False)`: with `auto_zero=True`
  it zeroes on the line of sight at `zero_distance_yards` and flies that angle, as the CLI's
  `trajectory --auto-zero` does. A non-zero `muzzle_angle_degrees` wins over it.
- `BallisticInputs.muzzle_angle_degrees` (constructor argument and property, default 0).
- `TrajectoryPoint.drop_inches`: inches below the line of sight. `y` is unchanged, and it is not
  measured from the line of sight as this README used to say: it is the height in yards on a
  scale where the muzzle sits at `muzzle_height_inches` (0 by default).

**Newly erroring calls.** None: every existing call has the same signature, and a
`TrajectorySolver` without `auto_zero` cannot fail where it did not before. Zeroing on the line
of sight raised no new non-convergence in a 1,152-case sweep of velocity, BC, zero distance
(10 to 2,500 yd), sight height and drag model.

## Features

- Professional-grade trajectory calculations with multiple drag models (G1, G7, G8)
- Advanced physics including wind effects and atmospheric modeling
- Fast Rust implementation with Python bindings via PyO3
- Imperial units API (grains, fps, yards, inches) with automatic metric conversion

## Installation

```bash
pip install ballistics-engine
```

## Quick Start

```python
from ballistics_engine import BallisticInputs, TrajectorySolver, WindConditions, AtmosphericConditions, DragModel

# Create ballistic inputs (all imperial units)
inputs = BallisticInputs(
    bc=0.505,                        # G7 BC: a BC always comes with its drag model
    drag_model=DragModel.g7(),       # or "G7"
    bullet_weight_grains=168,        # grains
    muzzle_velocity_fps=2650,        # feet per second
    bullet_diameter_inches=0.308,    # inches
    bullet_length_inches=1.24,       # inches
    sight_height_inches=1.5,         # inches above bore
    zero_distance_yards=100,         # yards
    twist_rate_inches=11.25,         # inches per turn
)

# Create wind conditions (optional)
wind = WindConditions(
    speed_mph=10,                    # mph
    direction_degrees=90,            # degrees (0=headwind, 90=from right)
)

# Create atmospheric conditions (optional). Pass the readings you have and leave
# the rest out: a value you pass flies exactly as given.
atmosphere = AtmosphericConditions(
    temperature_f=72,                # Fahrenheit, a reading
    pressure_inhg=29.31,             # inHg, absolute station pressure (a reading)
    humidity_percent=50,             # percent
    altitude_feet=600,               # feet
)

# Solve trajectory. auto_zero=True first solves the angle that zeroes on the line of sight
# at zero_distance_yards (as the CLI's `trajectory --auto-zero` does), then flies it.
# Without auto_zero the solver flies inputs.muzzle_angle_degrees (0 = a level bore).
solver = TrajectorySolver(inputs, wind=wind, atmosphere=atmosphere, auto_zero=True)
result = solver.solve()

# Print results
print(f"Max range: {result.max_range_yards:.1f} yards")
print(f"Time of flight: {result.time_of_flight:.2f} seconds")
print(f"Impact velocity: {result.impact_velocity_fps:.1f} fps")
print(f"Impact energy: {result.impact_energy_ftlbs:.1f} ft-lbs")

# Iterate through trajectory points. drop_inches is measured from the line of sight
# (positive = below it); y starts at the muzzle height, 0 here.
for point in result.points[::20]:
    print(f"Time: {point.time:.2f}s, X: {point.x:.1f}yd, drop: {point.drop_inches:.2f}in, V: {point.velocity_fps:.1f}fps")
```

`TrajectoryPoint.y` is the height in yards on a scale where the muzzle sits at
`muzzle_height_inches` (0 by default). It is not measured from the line of sight, which is
horizontal at `muzzle_height_inches + sight_height_inches`. `drop_inches` is the distance below the line of sight, so
a bullet zeroed at 100 yards reads 0.00 there.

## Defaults, and how they compare with the CLI

An input you leave out takes the CLI's value (`ballistics trajectory` / `zero`) wherever the CLI
has one. The inputs the CLI requires, and the few this binding keeps its own value for, are
marked.

| Input | Default here | CLI |
|---|---|---|
| Drag model (`BallisticInputs`, dict `drag_model`) | none: a BC needs one; with no BC at all, G1 | G1 (`-b` alone) |
| Sight height (`BallisticInputs`, dict) | 2.0 in | 2 in |
| Twist, bullet length (`BallisticInputs` `None`, dict key left out) | the engine's estimates for the bullet | the same estimates |
| Integrator (`use_rk4`, `use_adaptive_rk45`; dict and class) | RK4 on, adaptive RK45 on | the same |
| Form factor (dict `use_form_factor`) | off (no solver reads it) | off |
| `TrajectorySolver` max range | 1000 yd | `--max-range` 1000 yd |
| Time step | 0.001 s (RK4/Euler only) | 0.001 s |
| Muzzle angle (`muzzle_angle_degrees`), `auto_zero` | 0, off: the stated angle is flown | `--angle` 0, no `--auto-zero` |
| Wind | 0 mph, direction 0 (a headwind) | 0 mph, direction 0 |
| Atmosphere (`AtmosphericConditions`; dict keys left out) | ICAO standard at the altitude (at sea level 15 °C / 1013.25 hPa, 59 °F / 29.921256 inHg); humidity 50 %; altitude 0 | the same |
| Humidity of `calculate_atmosphere`, `get_local_atmosphere` | 50 % | `--humidity` 50 |
| Wind shear (dict `enable_wind_shear` alone) | `power_law` | `power_law` |
| Powder model (dict `use_powder_sensitivity` alone) | 0.54864 m/s per degC from 21.1111 degC (1 fps per degF from 70 degF), at the temperature of the air flown | 1 fps per degF from 70 degF at `--temperature` |
| Zero functions' `target_height_inches` | 0, an offset from the line of sight | `--target-height` 0 on the line of sight |
| Bullet and velocity: `bc` 0.5, 168 gr, 2650 fps, 0.308 in, `zero_distance_yards` 100 | binding's own | required |
| Bore height (`muzzle_height_inches`) and ground (`ground_threshold`) | 0 in, 100 m below the muzzle | 60 in bore, flight ends at the ground |
| `run_monte_carlo` `params` | 1000 runs; velocity 1.0 m/s, angle 0.001 rad, BC 0.01, wind 1.0 m/s, azimuth 0.001 rad, wind direction 0.001 rad | `monte-carlo`: 1000; 1 fps, 0.1 deg, 0.01, 1 mph, no azimuth flag, 0 deg |

`BallisticInputs.from_dict` and every dict-taking function read the same keys with the same
defaults. In a dict, `temperature` (degC), `pressure` (hPa) and `humidity` (percent) left out
fly the ICAO standard atmosphere, and `TrajectorySolver` takes its air, and the powder model its
temperature, from its own `AtmosphericConditions` argument, not from those keys.

A dict's angles are degrees (`wind_angle`, `muzzle_angle`, `shot_direction`, `cant_angle_degrees`,
`shooting_angle_degrees`) except `shooting_angle`, which is radians. A `shooting_angle` steeper than
straight up or down (more than pi/2) can only be degrees given by mistake: it raises a `UserWarning`
that names `shooting_angle_degrees`, and the value still flies as given. `shooting_angle=20` flies a
20 radian (1145.9 degree) slope; `shooting_angle_degrees=20` flies 20 degrees.

## Units

The Python API uses **imperial units** for convenience:

- **Mass**: grains (gr)
- **Velocity**: feet per second (fps)
- **Distance**: yards (yd) and inches (in)
- **Pressure**: inches of mercury (inHg)
- **Temperature**: Fahrenheit (°F)
- **Wind speed**: miles per hour (mph)

All conversions to metric (used internally by the Rust engine) are handled automatically.

## API Reference

### `BallisticInputs`

Main input parameters for trajectory calculation.

**Parameters:**
- `bc` (float): Ballistic coefficient. It needs `drag_model` with it: a `bc` without one raises `ValueError`. Leave both out for the default pair, 0.5 on G1. Setting `inputs.bc` later keeps the object's model.
- `drag_model` (`DragModel` or name, any case): the model `bc` was published for (g1, g2, g5, g6, g7, g8, gi, gs or ra4)
- `bullet_weight_grains` (float): Bullet mass in grains (default 168)
- `muzzle_velocity_fps` (float): Muzzle velocity in fps (default 2650)
- `bullet_diameter_inches` (float): Bullet diameter in inches (default 0.308)
- `bullet_length_inches` (float or None): Bullet length in inches (default None: the engine's mass-based estimate, as the CLI)
- `sight_height_inches` (float): Sight height above bore in inches (default 2.0, as the CLI)
- `zero_distance_yards` (float): Zero distance in yards (default 100)
- `shooting_angle_degrees` (float): Uphill/downhill angle in degrees (default 0)
- `twist_rate_inches` (float or None): Barrel twist rate (inches per turn; default None: the engine's Miller-inverse twist for this bullet and velocity, as the CLI)
- `is_right_twist` (bool): True for right-hand twist (default: True)
- `muzzle_angle_degrees` (float): Barrel elevation above the bore-horizontal in degrees (default: 0, a level bore). Also a read/write property. `TrajectorySolver` flies it as given.

`zero_distance_yards` is used by `calculate_zero_angle`, `auto_zero_inputs` and
`TrajectorySolver(..., auto_zero=True)`. A `TrajectorySolver` without `auto_zero` ignores it.

### `WindConditions`

Wind parameters.

**Parameters:**
- `speed_mph` (float): Wind speed in mph (default: 0)
- `direction_degrees` (float): Wind direction in degrees (0=headwind, 90=from right, default: 0)

### `AtmosphericConditions`

Atmospheric parameters at the shooter.

**Parameters:**
- `temperature_f` (float or None): Temperature in Fahrenheit. Omit it, or pass `None`, when you have no reading.
- `pressure_inhg` (float or None): Absolute station pressure in inHg, not a sea-level-corrected altimeter setting. Omit it, or pass `None`, when you have no reading.
- `humidity_percent` (float): Relative humidity percentage (default: 50)
- `altitude_feet` (float): Altitude in feet (default: 0)

**Readings and omitted values.** A temperature or pressure you pass is a reading and
flies exactly as given, whatever its value and whatever the altitude. A real 59 °F or
29.92 inHg at 5000 ft flies as 59 °F or 29.92 inHg. A value you leave out reads back as
59 °F / 29.921256 inHg (15 °C / 1013.25 hPa, the ICAO sea-level air; the pressure read 29.92
before 0.53.0) but is not a reading: at sea level it flies that air, and above 1 m of altitude
it flies the ICAO standard air at `altitude_feet` (about 41 °F and 24.9 inHg at 5000 ft).

Before engine 0.49.0 the binding could not tell the two apart. At any altitude above
1 m, a temperature within 0.1 °C of 15 °C (58.82 to 59.18 °F) or a pressure within
0.5 hPa of 1013.25 hPa (about 29.906 to 29.936 inHg) was treated as omitted and replaced
with standard air, even when it was a real reading.

`temperature_supplied` and `pressure_supplied` (bool) record which values are readings.
The constructor sets each one when you pass its value, and assigning `temperature_f` or
`pressure_inhg` sets it too. You can also set them directly. For example, a caller that
always fills in a default can pass it and then clear the flag:

```python
atmo = AtmosphericConditions(temperature_f=59.0, pressure_inhg=form_pressure, altitude_feet=5000)
atmo.temperature_supplied = False   # 59 was our placeholder, not a reading
```

### Inputs dicts (`auto_zero_inputs`, `run_monte_carlo`, `monte_carlo_parallel`)

When these functions take the atmosphere from the inputs dict, `temperature` (°C) and
`pressure` (hPa, absolute) follow the same rule. A key that is present and not `None` is a
reading. For `monte_carlo_parallel`, a value sampled per run through `param_names` is also a
reading. A missing key keeps the legacy rule. The optional bool keys `temperature_supplied`
and `pressure_supplied` override this, for a caller that always sends every key:
`{"pressure": 1013.25, "pressure_supplied": False}` flies the omitted rule, not 1013.25 hPa.
A Monte Carlo sample keeps the base dict's presence.

`calculate_zero_angle(inputs, yards, ..., temperature_f=None, pressure_inhg=None, ...)`
follows the same rule for its keyword arguments.

### Zero target height

In `calculate_zero_angle(inputs, yards, target_height_inches=0.0, ...)` and
`auto_zero_inputs(inputs, yards, target_height_inches=0.0, ...)`, `target_height_inches` is an
offset from the line of sight, positive up. 0 (the default) zeroes on the line of sight, as the
CLI's `ballistics zero` does. (Before this fix the default aimed at the bore line, one sight
height lower.)

### `TrajectorySolver`

Trajectory calculation engine.

**Methods:**
- `__init__(inputs, wind=None, atmosphere=None, auto_zero=False)`: Create solver with inputs
- `solve()`: Calculate trajectory, returns `TrajectoryResult`

**`auto_zero`.** With the default `auto_zero=False` the solver flies
`inputs.muzzle_angle_degrees` exactly as given, so a default `BallisticInputs` flies a level bore
and `zero_distance_yards` is not used. With `auto_zero=True` and `muzzle_angle_degrees == 0`, the
constructor solves the angle that zeroes on the line of sight at `zero_distance_yards`, in the
same wind and atmosphere as the flight, and flies that. If you set a non-zero
`muzzle_angle_degrees`, your angle wins and nothing is solved. A zero that cannot be found raises
`RuntimeError`.

### `TrajectoryResult`

Trajectory calculation results.

**Properties:**
- `max_range_yards` (float): Maximum range in yards
- `max_height_yards` (float): Maximum height in yards
- `time_of_flight` (float): Total flight time in seconds
- `impact_velocity_fps` (float): Impact velocity in fps
- `impact_energy_ftlbs` (float): Impact energy in ft-lbs
- `points` (list[TrajectoryPoint]): List of trajectory points

### `TrajectoryPoint`

Individual point along trajectory.

**Properties:**
- `time` (float): Time in seconds
- `x` (float): Downrange distance in yards
- `y` (float): Vertical position in yards; the muzzle starts at `muzzle_height_inches` (0 by default) and the line of sight is at `muzzle_height_inches + sight_height_inches`
- `z` (float): Lateral position in yards
- `velocity_fps` (float): Velocity in fps
- `energy_ftlbs` (float): Kinetic energy in ft-lbs
- `drop_inches` (float): Inches below the line of sight (positive = below, negative = above; the sign of the engine's sampled `drop_m`). The line of sight is horizontal at `muzzle_height + sight_height`. `y` is unchanged.

### `DragModel`

Drag model selection.

**Static methods:**
- `DragModel.g1()`: G1 drag model (flat base)
- `DragModel.g7()`: G7 drag model (boat tail)
- `DragModel.g8()`: G8 drag model (boat tail with meplat)
- `DragModel.g2()`, `g5()`, `g6()`, `gi()`, `gs()`, `ra4()`: the engine's other reference models
- `DragModel.from_name(name)`: any of the nine by name, in any case; anything else is a `ValueError`

A BC is never flown without its drag model: `BallisticInputs(bc=..., drag_model=...)` takes both, and `bc` alone raises. With no BC at all the object is the default pair, 0.5 on G1.
The dict's `drag_model` / `bc_type` take the same nine names, in any case.

### Spin-drift helpers

- `compute_spin_drift_advanced(stability_factor, time_of_flight_s, velocity_mps, muzzle_velocity_mps,
  spin_rate_rad_s, caliber_m, mass_kg, air_density_kg_m3, is_right_twist)`: the Litz drift of the stability
  factor, time of flight and twist direction. `velocity_mps`, `spin_rate_rad_s`, `caliber_m` and `mass_kg` are
  accepted for compatibility; not used by the calculation. A `bullet_type` is refused for the same reason.
- `compute_spin_drift(time_s, stability, twist_rate, is_twist_right)`: `twist_rate` is accepted for
  compatibility; not used by the calculation beyond its zero check (0 returns 0.0).

### `bridge_call(request_json: str) -> str`

The engine's versioned JSON command bridge: one request envelope in, one response
envelope out, both as strings. It is a transport onto the engine's own service layer,
so it reaches `corrections.bc5d_table_path` and `atmosphere.pressure_reference`,
which the typed classes above cannot carry at all. It is also the safer route to
`effects.wind_shear_model`: the inputs dict has accepted `wind_shear_model` for some
time, but it takes any string and silently resolves an unrecognised one (to the power
law in `TrajectorySolver`, to no shear in `fast_integrate`), where the bridge validates
it and names the offending field.

In the inputs dict, `enable_wind_shear` without a `wind_shear_model` means the power
law (`"power_law"`, the CLI's default model); with shear off the model defaults to
`"none"`. A model you name, `"none"` included, is used exactly as given.
`BallisticInputs.wind_shear_model` reads back the resolved value.

```python
import json
from ballistics_engine import bridge_call

response = json.loads(bridge_call(json.dumps({
    "api_version": 1,
    "command": "solve",
    "request": {
        "schema_version": 1,
        "projectile": {"mass_kg": 0.01134, "diameter_m": 0.00782, "length_m": 0.0338,
                       "drag_model": "G7", "ballistic_coefficient": 0.243},
        "rifle": {"muzzle_velocity_mps": 823.0, "sight_height_m": 0.0381},
        "shot": {"max_range_m": 1000.0, "zero_distance_m": 100.0},
        "atmosphere": {}, "wind": {"speed_mps": 4.47, "direction_from_rad": 1.5708},
        "solver": {}, "effects": {"wind_shear_model": "logarithmic"},
        "sampling": {"interval_m": 100.0},
    },
})))

if response["ok"]:
    print(response["result"]["samples"][-1])
else:
    print(response["error"]["code"], response["error"]["message"])
```

Unlike the rest of this API, **failures come back inside the returned JSON rather than
as a Python exception** — a bad envelope, an unknown command or an invalid field all
return a well-formed `{"ok": false, "api_version": 1, "engine_version": "...",
"error": {"code": ..., "message": ...}}` document. The wrapper returns the string
verbatim; parsing and error handling are the caller's.

Unlike the classes above, the bridge speaks **SI units** throughout (kg, m, m/s, K, Pa,
radians), because it is the engine's own wire contract.

Ask `meta.capabilities` for the command list this wheel can actually run — it is
build-dependent, and this wheel links the engine with default features off, so the
PDF- and profile-import-gated commands are not compiled in.

## License

Dual licensed under MIT or Apache-2.0.

## Links

- **Homepage**: https://ballistics.rs/
- **Repository**: https://github.com/ajokela/ballistics-engine
- **Documentation**: https://docs.rs/ballistics-engine
