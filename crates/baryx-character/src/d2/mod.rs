//! Side-scrolling and top-down character controllers over published 2D queries.

mod geometry;
mod shared;
#[macro_use]
mod scene;
mod actions;
mod controller;
mod peer_batch;
mod root_motion;
mod update;
pub use root_motion::{CharacterMotionInput2d, CharacterMotionResult2d};

pub use peer_batch::{CharacterPairImpulse2d, CharacterPeerBatch2d, CharacterPushPeer2d};
#[cfg(feature = "f64-world")]
pub use peer_batch::{CharacterPeerBatch2dF64, CharacterPushPeer2dF64};

pub use self::controller::CharacterVirtual2d;
#[cfg(feature = "f64-world")]
pub use self::controller::CharacterVirtual2dF64;

use self::geometry::rotation_valid;
use crate::state::*;
use alloc::vec::Vec;
use baryx_2d::{
    BackFaceMode2d, BodyWrite2d, CommandBuffer2d, OneWaySurface2d, QueryFilter2d, ShapeDesc2d,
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
pub struct CharacterPeer2d<'a, P = Vec2> {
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

/// One capped impulse applied at a world contact point on a dynamic 2D body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterImpulse2d<P = Vec2> {
    /// Dynamic target body.
    pub body: BodyId,
    /// World-space application point (induces linear and angular response).
    pub point: P,
    /// World-space linear impulse.
    pub impulse: Vec2,
}

/// Reusable ordered 2D character command stream (impulses, inner-body poses, and shape updates).
///
/// Both `CharacterCommandBuffer2d<P>` and [`baryx_2d::CommandBuffer2d<P>`] implement
/// [`CharacterCommands2d<P>`] and may be passed directly to `update` / `extended_update` /
/// `sync_inner_body`.
pub struct CharacterCommandBuffer2d<P = Vec2> {
    impulses: Vec<CharacterImpulse2d<P>>,
    staged_velocities: Vec<(BodyId, Vec2, f32)>,
    poses: Vec<(BodyId, P, Rot2)>,
    shape_updates: Vec<(BodyId, ShapeId, ShapeDesc2d)>,
}

impl<P> Default for CharacterCommandBuffer2d<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P> CharacterCommandBuffer2d<P> {
    /// Creates an empty stream.
    pub const fn new() -> Self {
        Self {
            impulses: Vec::new(),
            staged_velocities: Vec::new(),
            poses: Vec::new(),
            shape_updates: Vec::new(),
        }
    }

    /// Returns impulse writes in emission order.
    pub fn impulses(&self) -> &[CharacterImpulse2d<P>] {
        &self.impulses
    }

    /// Returns queued inner-body poses in emission order.
    pub fn poses(&self) -> &[(BodyId, P, Rot2)] {
        &self.poses
    }

    /// Returns queued inner-body shape replacements in emission order.
    pub fn shape_updates(&self) -> &[(BodyId, ShapeId, ShapeDesc2d)] {
        &self.shape_updates
    }

    /// Clears submitted or abandoned commands without releasing their storage.
    pub fn clear(&mut self) {
        self.impulses.clear();
        self.staged_velocities.clear();
        self.poses.clear();
        self.shape_updates.clear();
    }

    /// Moves all recorded writes into an ordered [`CommandBuffer2d`] and clears `self`.
    pub fn drain_into(&mut self, out: &mut CommandBuffer2d<P>)
    where
        P: Copy,
    {
        for (body, sid, desc) in self.shape_updates.drain(..) {
            out.push(body, BodyWrite2d::SetShape(sid, desc));
        }
        for (body, pos, rot) in self.poses.drain(..) {
            out.push(body, BodyWrite2d::Pose(pos, rot));
        }
        for push in self.impulses.drain(..) {
            out.push(
                push.body,
                BodyWrite2d::ImpulseAtPoint(push.impulse, push.point),
            );
        }
    }
}

/// Push stream for a world with f64 positions.
#[cfg(feature = "f64-world")]
pub type CharacterCommandBuffer2dF64 = CharacterCommandBuffer2d<DVec2>;

mod sealed {
    pub trait Sealed {}
}

/// Command sink accepted by 2D character updates and inner-body synchronization.
///
/// Implemented for both [`CharacterCommandBuffer2d<P>`] and [`baryx_2d::CommandBuffer2d<P>`].
pub trait CharacterCommands2d<P>: sealed::Sealed {
    /// Records an impulse at a world-space application point.
    fn push_impulse_at_point(&mut self, body: BodyId, impulse: Vec2, point: P);
    /// Records an inner-body pose update without synthetic velocity.
    fn push_proxy_pose(&mut self, body: BodyId, position: P, rotation: Rot2);
    /// Records an inner-body fixture replacement.
    fn push_proxy_shape(&mut self, body: BodyId, shape: ShapeId, desc: ShapeDesc2d);
}

impl<P> sealed::Sealed for CharacterCommandBuffer2d<P> {}
impl<P: Copy> CharacterCommands2d<P> for CharacterCommandBuffer2d<P> {
    fn push_impulse_at_point(&mut self, body: BodyId, impulse: Vec2, point: P) {
        self.impulses.push(CharacterImpulse2d {
            body,
            point,
            impulse,
        });
    }

    fn push_proxy_pose(&mut self, body: BodyId, position: P, rotation: Rot2) {
        self.poses.push((body, position, rotation));
    }

    fn push_proxy_shape(&mut self, body: BodyId, shape: ShapeId, desc: ShapeDesc2d) {
        self.shape_updates.push((body, shape, desc));
    }
}

impl<P> sealed::Sealed for CommandBuffer2d<P> {}
impl<P: Copy> CharacterCommands2d<P> for CommandBuffer2d<P> {
    fn push_impulse_at_point(&mut self, body: BodyId, impulse: Vec2, point: P) {
        self.push(body, BodyWrite2d::ImpulseAtPoint(impulse, point));
    }

    fn push_proxy_pose(&mut self, body: BodyId, position: P, rotation: Rot2) {
        self.push(body, BodyWrite2d::Pose(position, rotation));
    }

    fn push_proxy_shape(&mut self, body: BodyId, shape: ShapeId, desc: ShapeDesc2d) {
        self.push(body, BodyWrite2d::SetShape(shape, desc));
    }
}
