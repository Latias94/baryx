//! 3D character controllers over a published Baryx query epoch.

mod actions;
mod controller;
mod geometry;
mod peer_batch;
mod root_motion;
mod scene;
pub use self::controller::CharacterSnapshot3d;
#[cfg(feature = "f64-world")]
pub use self::controller::CharacterSnapshot3dF64;
pub use peer_batch::*;
pub use root_motion::*;

mod update;

use self::geometry::QueryScratch3d;

use crate::{motion::Scratch, state::*};
use alloc::vec::Vec;
#[cfg(feature = "f64-world")]
use baryx_3d::DVec3;
use baryx_3d::{
    BackFaceMode, BodyId, Capsule3d, Quat, QueryFilter3d, Shape3d, ShapeId, Vec3, WorldPos3,
};
use baryx_foundation::{error::PhysicsError, hash::CanonicalHasher};

/// Support classification for a 3D character.
pub type GroundState3d = GroundState;
/// Contact with a 3D target, using the world's position precision.
pub type CharacterContact3d<P = Vec3> = CharacterContact<Vec3, P>;
/// Per-tick stair and snap assists for 3D.
pub type CharacterUpdateSettings3d = UpdateSettings;
/// Local-space ground-support bounding plane in 3D.
pub type SupportingPlane3d = SupportingPlane<Vec3>;
/// Climbable ledge geometry returned by 3D `probe_ledge`.
pub type LedgeHit3d<P = Vec3> = LedgeHit<Vec3, P>;
/// Climbable ledge geometry in an `f64` 3D world.
#[cfg(feature = "f64-world")]
pub type LedgeHit3dF64 = LedgeHit3d<DVec3>;
/// Submersion and fluid state returned by 3D `apply_buoyancy` and `sample_swimming_state`.
pub type SwimmingState3d = SwimmingState<Vec3>;

/// Read-only peer snapshot for deterministic 3D character-vs-character collision.
///
/// Supply a slice sorted strictly ascending by `id` to [`CharacterVirtual3d::extended_update_with`]
/// or [`CharacterVirtual3d::update_with`]. Peers whose `id` matches `self.peer_id()` are skipped.
#[derive(Clone, Copy, Debug)]
pub struct CharacterPeer3d<'a, P: WorldPos3 = Vec3> {
    /// Stable unique peer identifier for deterministic tie-breaking and self-exclusion.
    pub id: u64,
    /// Active solid convex shape of the peer character.
    pub shape: &'a Shape3d,
    /// World position of the peer's collision shape (including any `shape_offset`).
    pub position: P,
    /// Normalized world orientation of the peer.
    pub rotation: Quat,
    /// World linear velocity of the peer.
    pub linear_velocity: Vec3,
    /// Peer character padding in meters (combined with `self`'s padding).
    pub padding: f32,
    /// Peer virtual mass in kilograms.
    pub mass: f32,
}

/// Read-only peer snapshot in an `f64` 3D world.
#[cfg(feature = "f64-world")]
pub type CharacterPeer3dF64<'a> = CharacterPeer3d<'a, DVec3>;

character_settings!(
    CharacterSettings3d,
    Shape3d,
    Vec3,
    QueryFilter3d,
    BackFaceMode,
    Shape3d::Capsule(Capsule3d {
        a: Vec3::new(0., -0.5, 0.),
        b: Vec3::new(0., 0.5, 0.),
        radius: 0.3
    }),
    false
);

/// 3D kinematic controller over a published query view.
///
/// Submit the recorded command stream—covering rigid-body pushes, articulation link
/// impulses, and optional proxy updates—through [`baryx_3d::World3dCore::apply_batch_ordered`].
/// For an optional inner body, create a kinematic body in the host. Fixed ticks emit
/// `BodyWrite3d::Target` for motion. Manual `sync_inner_body` uses `BodyWrite3d::Pose`.
/// A pending collider change also emits `BodyWrite3d::SetShape`.
///
/// Reuse the command buffer and controller to retain sweep and contact capacity on steady ticks.
///
/// ```
/// # use baryx_3d::{PhysicsError, Vec3, World3d, CommandBuffer3d};
/// # use baryx_character::CharacterVirtual3d;
/// # fn main() -> Result<(), PhysicsError> {
/// let mut world = World3d::new();
/// let mut player = CharacterVirtual3d::new(Default::default(), Vec3::ZERO)?;
/// player.set_relative_velocity(Vec3::X)?;
/// let mut commands = CommandBuffer3d::default();
/// player.update(0.01, Vec3::ZERO, &world.sync_queries()?, &mut commands)?;
/// world.apply_batch_ordered(&mut [commands])?;
/// assert!(player.position().x > 0.0);
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Construction rejects invalid settings and nonfinite positions. Updates require a duration
/// in `1e-8..=1e3` seconds and a live, enabled kinematic body when a proxy is configured.
pub struct CharacterVirtual3d<P: WorldPos3 = Vec3> {
    static_cfg: StaticConfig,
    filter: QueryFilter3d<'static>,
    excluded_bodies: Vec<BodyId>,
    back_face_mode: BackFaceMode,
    proxy: Option<BodyId>,
    proxy_shape: Option<ShapeId>,
    config_digest: [u8; 32],
    state: Runtime<Vec3, P>,
    rotation: Quat,
    active_contacts: ActiveContacts<Vec3, P>,
    profiles: Vec<Profile<Shape3d>>,
    query_scratch: QueryScratch3d<P>,
    scratch: Scratch<Vec3, P>,
}

/// Controller with authoritative 64-bit world positions and 32-bit local motion.
#[cfg(feature = "f64-world")]
pub type CharacterVirtual3dF64 = CharacterVirtual3d<baryx_3d::DVec3>;
/// Supporting contact in an f64 world.
#[cfg(feature = "f64-world")]
pub type CharacterContact3dF64 = CharacterContact3d<baryx_3d::DVec3>;
