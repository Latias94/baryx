//! Shared dimension-independent sleep timer and window policy helpers.
//!
//! Sleep timer state transitions shared across 2D and 3D worlds:
//! - Awake and eligible -> saturating finite accumulation via [`advance_sleep_time`].
//! - Awake and vetoed -> reset timer to `0.0` and clear drift samples.
//! - Eligible -> automatic sleep -> preserve accumulated timer value and clear drift samples.
//! - Manual sleep -> set timer to threshold and clear drift samples.
//! - Sleeping -> awake or quarantined -> reset timer to `0.0` and clear drift samples.

use baryx_foundation::math::{max_f32, min_f32};

/// Minimum spatial sleep-window radius used when `linear_slop` is smaller.
pub const MIN_SLEEP_WINDOW_RADIUS: f32 = 1.0e-5;

/// Returns the deterministic sleep-window radius derived from `linear_slop`.
#[inline]
pub fn sleep_window_radius(linear_slop: f32) -> f32 {
    max_f32(linear_slop, MIN_SLEEP_WINDOW_RADIUS)
}

/// Advances a body's quiet-time accumulator by `dt` with finite saturation when eligible,
/// or resets it to `+0.0` when ineligible.
#[inline]
pub fn advance_sleep_time(current: f32, dt: f32, eligible: bool) -> f32 {
    if eligible {
        min_f32(current + dt, f32::MAX)
    } else {
        0.0
    }
}

/// Returns `true` when an accumulated quiet-time `time` meets `threshold`.
///
/// Requiring `time > 0.0` prevents freshly woken or vetoed bodies (`time == 0.0`) from
/// sleeping when `threshold == 0.0` (e.g. after an island split).
#[inline]
pub const fn sleep_ready(time: f32, threshold: f32) -> bool {
    time > 0.0 && time >= threshold
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_window_and_timer_transitions_are_finite_and_veto_safe() {
        assert_eq!(sleep_window_radius(0.0), MIN_SLEEP_WINDOW_RADIUS);
        assert_eq!(sleep_window_radius(0.005), 0.005);

        assert_eq!(advance_sleep_time(0.25, 0.5, true), 0.75);
        assert_eq!(advance_sleep_time(0.75, 0.5, false).to_bits(), 0);
        assert_eq!(advance_sleep_time(f32::MAX, f32::MAX, true), f32::MAX);

        // Zero threshold still requires at least one quiet step (`time > 0.0`).
        assert!(!sleep_ready(0.0, 0.0));
        assert!(sleep_ready(1.0 / 60.0, 0.0));
        assert!(!sleep_ready(0.49, 0.5));
        assert!(sleep_ready(0.5, 0.5));
    }
}
