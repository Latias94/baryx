//! Persistent 2D contact records and canonical pair keys (zero `HashMap`, ADR-0008).

use baryx_foundation::id::{BodyId, ShapeId};
use baryx_foundation::math::{max_f32, sqrt_f32};
use baryx_geom2d::Manifold2d;

/// Canonical ordered shape-index pair (`shape_a < shape_b`) used for $O(N)$ sorted merge-join
/// persistence without any hash map.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ContactKey2d {
    /// Smaller shape slot index.
    pub shape_a: u32,
    /// Larger shape slot index.
    pub shape_b: u32,
}

impl ContactKey2d {
    /// Creates a canonical pair key ordering `a` and `b`.
    #[inline(always)]
    pub const fn new(a: u32, b: u32) -> Self {
        if a <= b {
            Self {
                shape_a: a,
                shape_b: b,
            }
        } else {
            Self {
                shape_a: b,
                shape_b: a,
            }
        }
    }
}

/// Persistent Tier-1 POD 2D contact entry storing warm-start manifolds and rollback-safe latch.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ContactRecord2d {
    /// Canonical pair key (`shape_a.index < shape_b.index`).
    pub key: ContactKey2d,
    /// First shape handle.
    pub shape_a: ShapeId,
    /// Second shape handle.
    pub shape_b: ShapeId,
    /// Owner body of `shape_a`.
    pub body_a: BodyId,
    /// Owner body of `shape_b`.
    pub body_b: BodyId,
    /// Narrowphase contact manifold with warm-start impulses.
    pub manifold: Manifold2d,
    /// Combined geometric-mean friction.
    pub friction: f32,
    /// Combined maximum restitution.
    pub restitution: f32,
    /// Combined geometric-mean rolling resistance.
    pub rolling_resistance: f32,
    /// Combined surface conveyor tangent speed.
    pub tangent_speed: f32,
    /// Whether the narrowphase produced an active manifold (including speculative contacts).
    pub has_manifold: bool,
    /// Currently physically overlapping/touching (`min_sep <= 0.0` or resolved impulse this step).
    pub touching: bool,
    /// Touched on the previous step (for Begin/End transitions).
    pub was_touching: bool,
    /// `true` if either shape is a sensor.
    pub is_sensor: bool,
    /// `true` when `is_sensor` and `shape_b` (rather than `shape_a`) is the sensor shape.
    pub sensor_is_b: bool,
    /// `true` if either shape requested hit events.
    pub enable_hit_events: bool,
    /// Tier-1 rollback-safe per-contact gameplay latch (e.g. `OneWaySurface`, ADR-0008).
    pub latch_state: u32,
    /// Maximum approach speed observed on this step.
    pub max_approach_speed: f32,
    /// Total normal impulse applied on this step.
    pub total_normal_impulse: f32,
}

impl ContactRecord2d {
    /// Combines surface friction deterministically via `sqrt(f_a * f_b)` (Box2D standard).
    #[inline(always)]
    pub fn mix_friction(a: f32, b: f32) -> f32 {
        sqrt_f32(max_f32(a * b, 0.0))
    }

    /// Combines surface restitution via `max(r_a, r_b)`.
    #[inline(always)]
    pub fn mix_restitution(a: f32, b: f32) -> f32 {
        max_f32(a, b)
    }

    /// Combines rolling resistance via `max(r_a, r_b)`.
    #[inline(always)]
    pub fn mix_rolling(a: f32, b: f32) -> f32 {
        max_f32(a, b)
    }
}
