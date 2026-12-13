// How a refusal that names speeds is worded for the caller.
//
// A flight carried above the modelled atmosphere (an absurd muzzle velocity or wind) is refused
// with the speeds that caused it. The engine words it in m/s by default; the CLI words it in the
// run's units (`--units imperial`: fps and mph, `--units metric`: m/s). The Python API is
// imperial (fps, mph), so the entry points that take its imperial inputs say fps and mph; the
// raw kernels (`fast_integrate`) and the bridge take SI and say m/s.

use ::ballistics_engine::BallisticsError;

/// `error` as the caller's units word it: a flight above the atmosphere names its speeds in fps
/// and mph when `imperial`, in m/s otherwise; any other error is its own message.
pub(crate) fn in_caller_units(error: &BallisticsError, imperial: bool) -> String {
    let text = error.to_string();
    match error.flight_above_atmosphere() {
        // An error already reworded (it no longer equals the flight's own words) stays as it is.
        Some(flight) if text == flight.to_string() => flight.message_in(imperial),
        _ => text,
    }
}

/// A flight-above-the-atmosphere message that reached the binding as text, as the engine words
/// it in m/s (the lean Monte Carlo kernel reports its refusals as a `String`), reworded in fps
/// and mph. `muzzle_velocity_mps` and `wind_speed_mps` are the sample's own values: when they
/// print as the message's own numbers, the new text converts THEM, so the caller's 2700 fps
/// reads 2700.0 fps (not 2700.1, which converting the message's rounded 823.0 m/s gives). A
/// message those values do not explain is converted from its own numbers. `None` for any other
/// message.
pub(crate) fn flight_message_in_imperial(
    message: &str,
    muzzle_velocity_mps: f64,
    wind_speed_mps: f64,
) -> Option<String> {
    const FPS: f64 = 0.3048;
    const MPH: f64 = 0.44704;
    let rest = message.strip_prefix("trajectory failed: at a muzzle velocity of ")?;
    let (velocity, rest) = rest.split_once(" m/s and a wind of ")?;
    let (wind, rest) = rest.split_once(" m/s the flight leaves the modelled atmosphere, which ends ")?;
    let (top, tail) = rest.split_once(" m above mean sea level")?;
    let (mut velocity_value, mut wind_value, top): (f64, f64, f64) =
        (velocity.parse().ok()?, wind.parse().ok()?, top.parse().ok()?);
    if speed_text(muzzle_velocity_mps) == velocity {
        velocity_value = muzzle_velocity_mps;
    }
    if speed_text(wind_speed_mps) == wind {
        wind_value = wind_speed_mps;
    }
    Some(format!(
        "trajectory failed: at a muzzle velocity of {} fps and a wind of {} mph the flight leaves \
         the modelled atmosphere, which ends {:.0} ft above mean sea level{tail}",
        speed_text(velocity_value / FPS),
        speed_text(wind_value / MPH),
        top / FPS
    ))
}

/// The engine's number format for a speed: one decimal, or four significant figures in
/// scientific notation once it is too long to read (1e9 is `1.000e9`).
fn speed_text(speed: f64) -> String {
    if speed.abs() < 1e6 {
        format!("{speed:.1}")
    } else {
        format!("{speed:.3e}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const METRIC: &str = "trajectory failed: at a muzzle velocity of 823.0 m/s and a wind of 44.7 \
                          m/s the flight leaves the modelled atmosphere, which ends 84000 m above \
                          mean sea level (check the muzzle velocity, the wind and their units)";

    #[test]
    fn the_callers_own_values_are_converted_not_the_rounded_text() {
        // 2700 fps is 822.96 m/s, which the engine prints as 823.0; 100 mph is 44.704 m/s.
        let words = flight_message_in_imperial(METRIC, 2700.0 * 0.3048, 100.0 * 0.44704).unwrap();
        assert_eq!(
            words,
            "trajectory failed: at a muzzle velocity of 2700.0 fps and a wind of 100.0 mph \
             the flight leaves the modelled atmosphere, which ends 275591 ft above mean sea level \
             (check the muzzle velocity, the wind and their units)"
        );
    }

    #[test]
    fn values_the_message_does_not_print_are_not_used() {
        // The message's own numbers convert: 823.0 m/s is 2700.1 fps.
        let words = flight_message_in_imperial(METRIC, 1.0, 2.0).unwrap();
        assert!(words.contains("2700.1 fps and a wind of 100.0 mph"), "{words}");
    }

    #[test]
    fn any_other_message_is_left_alone() {
        assert_eq!(flight_message_in_imperial("trajectory did not reach target distance", 1.0, 1.0), None);
        assert_eq!(flight_message_in_imperial("trajectory failed: at a muzzle velocity of x", 1.0, 1.0), None);
    }
}
