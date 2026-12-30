//! Side-scrolling and top-down character controllers over published 2D queries.

mod geometry;

mod actions;
mod controller;
mod peer_batch;
mod root_motion;
mod scene;
mod update;
pub use root_motion::{CharacterMotionInput2d, CharacterMotionResult2d};

pub use peer_batch::{CharacterPairImpulse2d, CharacterPeerBatch2d, CharacterPushPeer2d};
#[cfg(feature = "f64-world")]
pub use peer_batch::{CharacterPairImpulse2dF64, CharacterPeerBatch2dF64, CharacterPushPeer2dF64};

pub use self::controller::{CharacterSnapshot2d, CharacterVirtual2d};
#[cfg(feature = "f64-world")]
pub use self::controller::{CharacterSnapshot2dF64, CharacterVirtual2dF64};

use self::geometry::rotation_valid;
use crate::state::*;
use alloc::vec::Vec;
use baryx_2d::{
    BackFaceMode2d, OneWaySurface2d, QueryFilter2d, WorldPos2,
    geom::{Capsule2d, Shape2d},
};
#[cfg(feature = "f64-world")]
use baryx_foundation::math::DVec2;
use baryx_foundation::{
    error::PhysicsError,
    hash::CanonicalHasher,
    id::{BodyId, ShapeId},
    math::{Rot2, Vec2},
};

/// Support classification for a 2D character.
pub type GroundState2d = GroundState;
/// Contact in 2D, using the world's position precision.
pub type CharacterContact2d<P = Vec2> = CharacterContact<Vec2, P>;
/// Contact in an f64 2D world.
#[cfg(feature = "f64-world")]
pub type CharacterContact2dF64 = CharacterContact2d<DVec2>;
/// Per-tick stair and snap assists for 2D.
pub type CharacterUpdateSettings2d = UpdateSettings;
/// Local-space ground-support bounding plane in 2D.
pub type SupportingPlane2d = SupportingPlane<Vec2>;
/// Climbable ledge geometry returned by 2D `probe_ledge`.
pub type LedgeHit2d<P = Vec2> = LedgeHit<Vec2, P>;
/// Climbable ledge geometry in an `f64` 2D world.
#[cfg(feature = "f64-world")]
pub type LedgeHit2dF64 = LedgeHit2d<DVec2>;
/// Submersion and fluid state returned by 2D `apply_buoyancy` and `sample_swimming_state`.
pub type SwimmingState2d = SwimmingState<Vec2>;

/// Read-only peer snapshot for deterministic 2D character-vs-character collision.
///
/// Supply a slice sorted strictly ascending by `id` to [`CharacterVirtual2d::extended_update_with`]
/// or [`CharacterVirtual2d::update_with`]. Peers whose `id` matches `self.peer_id()` are skipped.
#[derive(Clone, Copy, Debug)]
pub struct CharacterPeer2d<'a, P: WorldPos2 = Vec2> {
    /// Stable unique peer identifier for deterministic tie-breaking and self-exclusion.
    pub id: u64,
    /// Active solid convex shape of the peer character.
    pub shape: &'a Shape2d,
    /// World position of the peer's collision shape (including any `shape_offset`).
    pub position: P,
    /// Normalized world orientation of the peer.
    pub rotation: Rot2,
    /// World linear velocity of the peer.
    pub linear_velocity: Vec2,
    /// Peer character padding in meters (combined with `self`'s padding).
    pub padding: f32,
    /// Peer virtual mass in kilograms.
    pub mass: f32,
}

/// Read-only peer snapshot in an `f64` 2D world.
#[cfg(feature = "f64-world")]
pub type CharacterPeer2dF64<'a> = CharacterPeer2d<'a, DVec2>;

character_settings!(
    CharacterSettings2d,
    Shape2d,
    Vec2,
    QueryFilter2d,
    BackFaceMode2d,
    Shape2d::Capsule(Capsule2d {
        a: Vec2::new(0., -0.5),
        b: Vec2::new(0., 0.5),
        radius: 0.3
    }),
    true,
    /// Whether a platformer (`up != ZERO`) tilts its shape to match rotating platforms.
    /// Defaults to `false` so 2D platformer capsules stay upright on seesaws.
    /// Top-down mode (`up == ZERO`) always follows platform rotation.
    follow_platform_rotation: bool = false
);

/// One-way policies mirrored from the host's fixture registrations.
///
/// Register the world's one-way shape IDs and rules here so that rigid and virtual bodies
/// agree on which side is solid.
#[derive(Clone, Debug, Default)]
pub struct OneWaySurfaces2d {
    entries: Vec<(ShapeId, OneWaySurface2d)>,
}

impl OneWaySurfaces2d {
    /// Sets the rule for a fixture, converting its local blocking direction to body space.
    /// Pass the fixture's rotation relative to its body.
    pub fn insert(
        &mut self,
        shape: ShapeId,
        rule: OneWaySurface2d,
        fixture_rotation: Rot2,
    ) -> Result {
        if !live_shape(shape) {
            return Err(PhysicsError::InvalidHandle);
        }
        finite(
            rule.normal.is_finite() && rule.tolerance.is_finite() && fixture_rotation.is_finite(),
        )?;
        let normal = rule.normal.normalize_or_zero();
        check(normal != Vec2::ZERO && rule.tolerance >= 0. && rotation_valid(fixture_rotation))?;
        let rule = OneWaySurface2d {
            normal: fixture_rotation.rotate(normal).normalize_or_zero(),
            tolerance: rule.tolerance,
        };
        match self
            .entries
            .binary_search_by_key(&shape.raw(), |entry| entry.0.raw())
        {
            Ok(index) => self.entries[index].1 = rule,
            Err(index) => {
                self.entries
                    .try_reserve(1)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                self.entries.insert(index, (shape, rule));
            }
        }
        Ok(())
    }

    /// Removes a fixture's one-way rule.
    pub fn remove(&mut self, shape: ShapeId) -> bool {
        if let Ok(index) = self
            .entries
            .binary_search_by_key(&shape.raw(), |entry| entry.0.raw())
        {
            self.entries.remove(index);
            true
        } else {
            false
        }
    }

    fn get(&self, shape: ShapeId) -> Option<OneWaySurface2d> {
        let index = self
            .entries
            .binary_search_by_key(&shape.raw(), |entry| entry.0.raw())
            .ok()?;
        Some(self.entries[index].1)
    }

    fn digest(&self) -> [u8; 32] {
        let mut digest = CanonicalHasher::new("baryx.character.one-way.2d.v1");
        digest.wide(self.entries.len() as u64);
        for (shape, rule) in &self.entries {
            digest.wide(shape.raw());
            Vector::write(rule.normal, &mut digest);
            digest.float(rule.tolerance);
        }
        digest.finalize()
    }
}
