//! Three-tier `SolverSets`, `BodySlot` metadata, `Softness`, and `SolverConfig` (ADR-0004, ADR-0007).

use baryx_foundation::math::{flush_subnormal_f32, max_zero_f32};
use baryx_foundation::simd::SimdMode;

/// Sentinel index indicating an absent intrusive link or unassigned solver slot.
pub const NULL_INDEX: u32 = u32::MAX;

/// Static solver set index (always `0`).
pub const SET_STATIC: u32 = 0;

/// Awake solver set index containing all active dynamic and kinematic bodies (always `1`).
pub const SET_AWAKE: u32 = 1;

/// Disabled body set index (always `2`, used by rollback-safe ragdolls and pooled entities).
pub const SET_DISABLED: u32 = 2;

/// First solver set index available for per-island sleeping body sets (`>= 3`).
pub const FIRST_SLEEPING_SET: u32 = 3;

/// Rigid-body mobility classification.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum BodyType {
    /// Infinite-mass immovable body (zero velocity, never sleeps/wakes).
    #[default]
    Static = 0,
    /// Infinite-mass user-driven body with velocity (colored like static, read-only in solver).
    Kinematic = 1,
    /// Finite-mass simulated body integrated and solved by TGS Soft.
    Dynamic = 2,
}

/// Compact `u32` body flag bitmask.
pub mod body_flags {
    /// Body is allowed to enter a sleeping island when velocity stays below threshold.
    pub const ENABLE_SLEEP: u32 = 1 << 0;
    /// Body uses continuous swept CCD (`LinearCast`) in addition to speculative contacts.
    pub const IS_BULLET: u32 = 1 << 1;
    /// Body rotation is locked (`inv_inertia == 0.0`).
    pub const FIXED_ROTATION: u32 = 1 << 2;
    /// Body was quarantined by the NaN/Inf firewall.
    pub const QUARANTINED: u32 = 1 << 3;
    /// Body transform was teleported directly by the user since the previous step.
    pub const TELEPORTED: u32 = 1 << 4;
    /// Body is currently disabled (resides in `SET_DISABLED`).
    pub const DISABLED: u32 = 1 << 5;
}

/// Flat POD body directory entry stored in `PagedCowVec<BodySlot, 256>` (Tier-0 CoW, ADR-0004).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct BodySlot {
    /// Mobility class (`Static`, `Kinematic`, `Dynamic`).
    pub body_type: BodyType,
    /// Active solver set (`SET_STATIC`, `SET_AWAKE`, `SET_DISABLED`, or sleeping set `>= 3`).
    pub set_index: u32,
    /// Dense local index inside `solver_sets[set_index]`.
    pub local_index: u32,
    /// Current island identifier (`NULL_INDEX` for static/kinematic or disabled bodies).
    pub island_id: u32,
    /// Previous body index in intrusive island doubly-linked list.
    pub island_prev: u32,
    /// Next body index in intrusive island doubly-linked list.
    pub island_next: u32,
    /// Number of shapes attached to this body (`1:N` topology).
    pub shape_count: u32,
    /// Behavior/state bitflags (`body_flags::*`).
    pub flags: u32,
    /// Caller-owned opaque 64-bit entity identifier (e.g. ECS entity bits).
    pub user_data: u64,
    /// Whether this body slot currently owns a live body.
    pub alive: bool,
}

impl Default for BodySlot {
    #[inline]
    fn default() -> Self {
        Self {
            body_type: BodyType::Static,
            set_index: SET_STATIC,
            local_index: NULL_INDEX,
            island_id: NULL_INDEX,
            island_prev: NULL_INDEX,
            island_next: NULL_INDEX,
            shape_count: 0,
            flags: body_flags::ENABLE_SLEEP,
            user_data: 0,
            alive: false,
        }
    }
}

/// Box2D v3 / Box3D Soft Step constraint compliance coefficients for substep duration `h` (ADR-0007).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Softness {
    /// Velocity bias rate (`omega / a1`).
    pub bias_rate: f32,
    /// Compliant effective mass scale (`a2 / (1 + a2)`).
    pub mass_scale: f32,
    /// Impulse decay scale (`1 / (1 + a2)`).
    pub impulse_scale: f32,
}

impl Softness {
    /// Rigid (zero-compliance) softness used when `hertz == 0.0`.
    pub const RIGID: Self = Self {
        bias_rate: 0.0,
        mass_scale: 1.0,
        impulse_scale: 0.0,
    };

    /// Derives Soft Step parameters from frequency `hertz` (capped at `1 / (8 * h)`),
    /// damping ratio `zeta >= 0`, and substep duration `h > 0`.
    #[inline]
    pub fn from_hertz_zeta(hertz: f32, zeta: f32, h: f32) -> Self {
        Self::from_hertz_zeta_with_cap(hertz, zeta, h, 0.125)
    }

    /// Derives Soft Step parameters with an explicit Nyquist cap fraction `max_hertz_ratio / h`
    /// (e.g. `0.125` for dynamic–dynamic contacts and `0.25` for 2× stiffer static contacts).
    #[inline]
    pub fn from_hertz_zeta_with_cap(hertz: f32, zeta: f32, h: f32, max_hertz_ratio: f32) -> Self {
        if !hertz.is_finite()
            || !zeta.is_finite()
            || !h.is_finite()
            || !max_hertz_ratio.is_finite()
            || hertz <= 0.0
            || h <= 0.0
            || max_hertz_ratio <= 0.0
        {
            return Self::RIGID;
        }
        let zeta = max_zero_f32(zeta);
        let max_hertz = max_hertz_ratio / h;
        let clamped_hertz = if hertz < max_hertz { hertz } else { max_hertz };
        let omega = core::f32::consts::TAU * clamped_hertz;
        let a1 = (2.0 * zeta) + (h * omega);
        if a1 <= 1.0e-20 || !a1.is_finite() {
            return Self::RIGID;
        }
        let a2 = (h * omega) * a1;
        let a3 = 1.0 / (1.0 + a2);
        Self {
            bias_rate: flush_subnormal_f32(omega / a1),
            mass_scale: flush_subnormal_f32(a2 * a3),
            impulse_scale: flush_subnormal_f32(a3),
        }
    }
}

/// Unified TGS Soft solver & sleeping tuning parameters shared across 2D and 3D worlds.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SolverConfig {
    /// Number of TGS Soft substeps per fixed `step(dt)` call (default: `4`).
    pub substeps: u32,
    /// Dynamic–dynamic contact stiffness frequency in Hz (default: `30.0`).
    pub contact_hertz: f32,
    /// Contact damping ratio `zeta` (default: `10.0`, overdamped for rock-solid stacks).
    pub contact_damping_ratio: f32,
    /// Multiplier applied to `contact_hertz` for dynamic–static contacts (default: `2.0`).
    pub static_hertz_multiplier: f32,
    /// Maximum position-correction push speed in m/s (default: `3.0`).
    pub max_contact_push_speed: f32,
    /// Minimum normal approach speed (m/s) before restitution activates (default: `1.0`).
    pub restitution_threshold: f32,
    /// Speculative contact margin in meters (default: `0.02`).
    pub speculative_distance: f32,
    /// Linear slop tolerance in meters (default: `0.005`).
    pub linear_slop: f32,
    /// Maximum linear speed (m/s) for a body to qualify as resting (default: `0.05`).
    pub sleep_linear_threshold: f32,
    /// Maximum angular speed (rad/s) for a body to qualify as resting (default: `0.05`).
    pub sleep_angular_threshold: f32,
    /// Continuous rest duration (seconds) required to put an island to sleep (default: `0.5`).
    pub sleep_time_threshold: f32,
    /// Width- and worker-count-invariant inline serial cutoff for sparse graph colors (ADR-0007).
    pub min_parallel_color_constraints: usize,
    /// Runtime SIMD backend selection mode.
    pub simd_mode: SimdMode,
    /// Enables persistent FeatureId warm starting (default: `true`).
    pub enable_warm_starting: bool,
    /// Enables island sleeping (default: `true`).
    pub enable_sleeping: bool,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            substeps: 4,
            contact_hertz: 30.0,
            contact_damping_ratio: 10.0,
            static_hertz_multiplier: 2.0,
            max_contact_push_speed: 3.0,
            restitution_threshold: 1.0,
            speculative_distance: 0.02,
            linear_slop: 0.005,
            sleep_linear_threshold: 0.05,
            sleep_angular_threshold: 0.05,
            sleep_time_threshold: 0.5,
            min_parallel_color_constraints: 32,
            simd_mode: SimdMode::Auto,
            enable_warm_starting: true,
            enable_sleeping: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softness_preserves_partition_of_unity_and_caps_frequency() {
        let s = Softness::from_hertz_zeta(30.0, 10.0, 1.0 / 240.0);
        assert!(((s.mass_scale + s.impulse_scale) - 1.0).abs() < 1.0e-6);
        assert!(s.bias_rate > 0.0);

        // Excessive frequency is capped at `1 / (8 * h)` (`30 Hz` when `h = 1/240`).
        let capped = Softness::from_hertz_zeta(10_000.0, 10.0, 1.0 / 240.0);
        assert_eq!(s, capped);
    }
}
