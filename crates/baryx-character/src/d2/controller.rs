use super::geometry::{
    QueryScratch2d, align_up, profile, rotation_distance, rotation_valid, validate_rotation,
};
use super::{CharacterContact2d, CharacterPeer2d, CharacterSettings2d, OneWaySurfaces2d};
use crate::{
    motion::{self, Scratch},
    state::*,
};
use alloc::{vec, vec::Vec};
use baryx_2d::{BackFaceMode2d, QueryFilter2d, ShapeDesc2d, geom::Shape2d};

#[cfg(feature = "f64-world")]
use baryx_foundation::math::DVec2;
use baryx_foundation::{
    error::PhysicsError,
    hash::CanonicalHasher,
    id::{BodyId, ShapeId},
    math::{Rot2, Transform2, Vec2},
};
pub(super) fn validate_proxy_shape(
    world: &baryx_2d::World2dCore<impl baryx_2d::WorldPos2>,
    body: BodyId,
    desc: &ShapeDesc2d,
) -> Result {
    desc.shape.validate()?;
    let local = desc.local_transform;
    let q = validate_rotation(local.q)?;
    finite(
        local.p.is_finite()
            && [
                desc.density,
                desc.friction,
                desc.restitution,
                desc.rolling_resistance,
                desc.tangent_speed,
            ]
            .into_iter()
            .all(f32::is_finite),
    )?;
    check(
        desc.density >= 0.
            && desc.friction >= 0.
            && (0. ..=1.).contains(&desc.restitution)
            && desc.rolling_resistance >= 0.,
    )?;
    let tf = world
        .body_local_transform(body)
        .ok_or(PhysicsError::InvalidHandle)?;
    let bounds = desc.shape.compute_aabb(Transform2 {
        p: tf.p + tf.q.rotate(local.p),
        q: tf.q * q,
    });
    finite(bounds.min.is_finite() && bounds.max.is_finite())
}

/// Query-driven character with world-precision positions and local f32 motion.
/// Fixed ticks emit kinematic targets. Manual synchronization teleports the proxy.
pub struct CharacterVirtual2d<P = Vec2> {
    pub(super) static_cfg: StaticConfig,
    pub(super) filter: QueryFilter2d<'static>,
    pub(super) excluded_bodies: Vec<BodyId>,
    pub(super) back_face_mode: BackFaceMode2d,
    pub(super) follow_platform_rotation: bool,
    pub(super) proxy: Option<BodyId>,
    pub(super) proxy_shape: Option<ShapeId>,
    pub(super) config_digest: [u8; 32],
    pub(super) state: Runtime<Vec2, P>,
    pub(super) rotation: Rot2,
    pub(super) active_contacts: ActiveContacts<Vec2, P>,
    pub(super) profiles: Vec<Profile<Shape2d>>,
    pub(super) surfaces: OneWaySurfaces2d,
    pub(super) surface_digest: [u8; 32],
    pub(super) ignored_surface: Option<Surface>,
    pub(super) passages: Vec<Surface>,
    pub(super) next_passages: Vec<Surface>,
    pub(super) query_scratch: QueryScratch2d<P>,
    pub(super) scratch: Scratch<Vec2, P>,
}

#[cfg(feature = "f64-world")]
/// Controller with absolute double-precision world coordinates.
pub type CharacterVirtual2dF64 = CharacterVirtual2d<DVec2>;

#[derive(Clone, Debug, PartialEq)]
struct CharacterSnapshotInner2d<P> {
    config_digest: [u8; 32],
    surface_digest: [u8; 32],
    profile_digest: [u8; 32],
    state: Runtime<Vec2, P>,
    rotation: Rot2,
    ignored_surface: Option<Surface>,
}

/// Typed, reusable rollback snapshot for [`CharacterVirtual2d`].
///
/// Pre-allocate one slot per rollback ring entry and pair with
/// [`CharacterVirtual2d::capture_snapshot`] and [`CharacterVirtual2d::restore_snapshot`] for
/// zero steady-state heap allocations during local rollback. Use
/// [`CharacterVirtual2d::encode_binary_state`] / [`CharacterVirtual2d::decode_binary_state`]
/// for portable network checkpoints.
#[derive(Clone, Debug, PartialEq)]
pub struct CharacterSnapshot2d<P = Vec2> {
    inner: Option<CharacterSnapshotInner2d<P>>,
    active_contacts: Vec<CharacterContact2d<P>>,
    passages: Vec<Surface>,
}

impl<P> Default for CharacterSnapshot2d<P> {
    fn default() -> Self {
        Self {
            inner: None,
            active_contacts: Vec::new(),
            passages: Vec::new(),
        }
    }
}

impl<P> CharacterSnapshot2d<P> {
    /// Returns whether this slot currently holds a captured character snapshot.
    pub fn is_valid(&self) -> bool {
        self.inner.is_some()
    }

    /// Invalidates the captured payload while retaining internal vector capacities.
    pub fn clear(&mut self) {
        self.inner = None;
        self.active_contacts.clear();
        self.passages.clear();
    }
}

#[cfg(feature = "f64-world")]
/// Typed rollback snapshot for [`CharacterVirtual2dF64`].
pub type CharacterSnapshot2dF64 = CharacterSnapshot2d<DVec2>;

impl<P: Copy> Clone for CharacterVirtual2d<P> {
    fn clone(&self) -> Self {
        let capacity = self.surfaces.entries.len();
        let mut passages = Vec::with_capacity(capacity);
        passages.clone_from(&self.passages);
        Self {
            static_cfg: self.static_cfg,
            filter: self.filter,
            excluded_bodies: self.excluded_bodies.clone(),
            back_face_mode: self.back_face_mode,
            follow_platform_rotation: self.follow_platform_rotation,
            proxy: self.proxy,
            proxy_shape: self.proxy_shape,
            config_digest: self.config_digest,
            state: self.state,
            rotation: self.rotation,
            active_contacts: self.active_contacts.clone(),
            profiles: self.profiles.clone(),
            surfaces: self.surfaces.clone(),
            surface_digest: self.surface_digest,
            ignored_surface: self.ignored_surface,
            passages,
            next_passages: Vec::with_capacity(capacity),
            query_scratch: QueryScratch2d::default(),
            scratch: Scratch::default(),
        }
    }
}

// Position is sealed by the supported precision modes.
#[allow(private_bounds)]
impl<P: Position<Vec2> + PartialEq + core::ops::Sub<Output = P>> CharacterVirtual2d<P> {
    /// Creates a controller with local Y aligned to up, or identity in top-down mode.
    pub fn new(settings: CharacterSettings2d, position: P) -> Result<Self> {
        finite(Position::finite(position))?;
        let (static_cfg, dynamic_cfg) = settings.split_tuning()?;
        let rotation = align_up(dynamic_cfg.up);
        let mut filter = settings.filter;
        // Merge once so the proxy and every user exclusion precede edge welding.
        let excluded_bodies = settings
            .exclusions()
            .chain(settings.enable_inner_body)
            .collect();
        filter.excluded_bodies = &[];
        let back_face_mode = settings.back_face_mode;
        let follow_platform_rotation = settings.follow_platform_rotation;
        let proxy = settings.enable_inner_body;
        let proxy_shape = settings.enable_inner_body_shape;
        let mut digest = CanonicalHasher::new("baryx.character.2d.v2");
        digest.word(size_of::<P>() as u32);
        static_cfg.write(&mut digest);
        digest.word(back_face_mode as u32);
        digest.word(u32::from(follow_platform_rotation));
        settings.write_filter(&mut digest);
        digest.wide(proxy.unwrap_or(BodyId::NULL).raw());
        digest.wide(proxy_shape.unwrap_or(ShapeId::NULL).raw());
        let surfaces = OneWaySurfaces2d::default();
        let surface_digest = surfaces.digest();
        Ok(Self {
            static_cfg,
            filter,
            excluded_bodies,
            back_face_mode,
            follow_platform_rotation,
            proxy,
            proxy_shape,
            config_digest: digest.finalize(),
            state: Runtime::new(position, dynamic_cfg),
            rotation,
            active_contacts: ActiveContacts::new(),
            profiles: vec![profile(settings.shape)?],
            surfaces,
            surface_digest,
            ignored_surface: None,
            passages: Vec::new(),
            next_passages: Vec::new(),
            query_scratch: QueryScratch2d::default(),
            scratch: Scratch::default(),
        })
    }

    controller_accessors!(
        P,
        Vec2,
        Shape2d,
        Rot2,
        CharacterContact2d<P>,
        true,
        /// Builds a read-only peer snapshot for character-vs-character collision with other 2D controllers.
        CharacterPeer2d
    );

    /// Installs one-way rules, reserving both passage buffers for allocation-free restores.
    pub fn try_with_one_way_surfaces(mut self, surfaces: OneWaySurfaces2d) -> Result<Self> {
        self.reset_support();
        self.next_passages.clear();
        for buffer in [&mut self.passages, &mut self.next_passages] {
            buffer
                .try_reserve(surfaces.entries.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        self.surface_digest = surfaces.digest();
        self.surfaces = surfaces;
        Ok(self)
    }
    /// Installs one-way rules and clears cached support.
    pub fn with_one_way_surfaces(mut self, surfaces: OneWaySurfaces2d) -> Self {
        self.reset_support();
        self.next_passages.clear();
        self.passages.reserve(surfaces.entries.len());
        self.next_passages.reserve(surfaces.entries.len());
        self.surface_digest = surfaces.digest();
        self.surfaces = surfaces;
        self
    }

    /// Drops through the current one-way support, ignoring it until leaving its contact band.
    /// Returns false if the character has no registered walkable one-way support.
    pub fn request_drop_through(&mut self) -> bool {
        let Some(contact) = self.state.support_contact().filter(|hit| {
            hit.peer.is_none()
                && self.state.ground == GroundState::OnGround
                && self.surfaces.get(hit.shape).is_some()
        }) else {
            return false;
        };
        self.ignored_surface = Some(contact.surface());
        self.state.velocity = (self.state.velocity + self.state.carry()).flush_subnormal();
        self.state.detach();
        self.state.departed = None;
        true
    }

    /// Subtracts an absolute coordinate delta from the character, cached support, and active contacts.
    /// A hybrid world's local frame change alone leaves absolute coordinates intact.
    pub fn shift_origin(&mut self, delta: P) -> Result {
        let mut next = self.state;
        next.rebase(|p| p - delta)?;
        self.active_contacts.rebase(|p| p - delta)?;
        self.state = next;
        Ok(())
    }

    /// Captures durable controller state into a reusable typed snapshot slot.
    ///
    /// After the first capture warms internal capacities up to [`MAX_ACTIVE_CONTACTS`] and the
    /// configured one-way surface table size, subsequent captures perform **0 allocations**.
    pub fn capture_snapshot(&self, out: &mut CharacterSnapshot2d<P>) {
        out.inner = Some(CharacterSnapshotInner2d {
            config_digest: self.config_digest,
            surface_digest: self.surface_digest,
            profile_digest: self.profiles[self.state.profile.0 as usize].digest,
            state: self.state,
            rotation: self.rotation,
            ignored_surface: self.ignored_surface,
        });
        out.active_contacts.clear();
        if out.active_contacts.capacity() < MAX_ACTIVE_CONTACTS {
            out.active_contacts.reserve_exact(MAX_ACTIVE_CONTACTS);
        }
        out.active_contacts
            .extend_from_slice(self.active_contacts.as_slice());
        out.passages.clear();
        let passage_cap = self.surfaces.entries.len();
        if out.passages.capacity() < passage_cap {
            out.passages.reserve_exact(passage_cap);
        }
        out.passages.extend_from_slice(&self.passages);
    }

    /// Atomically restores durable controller state from a typed snapshot (**0 allocations**).
    ///
    /// Rejects empty slots, mismatched structural settings, mismatched one-way surface tables,
    /// mismatched `peer_id`, or unregistered shape profiles without mutating the controller.
    pub fn restore_snapshot(&mut self, snapshot: &CharacterSnapshot2d<P>) -> Result {
        let Some(inner) = &snapshot.inner else {
            return Err(PhysicsError::InvalidParameter);
        };
        check(
            inner.config_digest == self.config_digest
                && inner.surface_digest == self.surface_digest
                && inner.state.peer_id == self.state.peer_id
                && snapshot.active_contacts.len() <= MAX_ACTIVE_CONTACTS
                && snapshot.passages.len() <= self.surfaces.entries.len(),
        )?;
        let profile = self
            .profiles
            .get(inner.state.profile.0 as usize)
            .ok_or(PhysicsError::InvalidHandle)?;
        check(profile.digest == inner.profile_digest)?;
        self.state = inner.state;
        self.rotation = inner.rotation;
        self.ignored_surface = inner.ignored_surface;
        self.active_contacts.entries.clear();
        self.active_contacts
            .entries
            .extend_from_slice(&snapshot.active_contacts);
        self.passages.clear();
        self.passages.extend_from_slice(&snapshot.passages);
        Ok(())
    }

    pub(super) fn reset_support(&mut self) {
        self.state.reset_support();
        self.ignored_surface = None;
        self.passages.clear();
        self.active_contacts.clear();
    }

    fn write_state(&self, out: &mut impl Write) {
        out.word(STATE_VERSION);
        out.signature(self.config_digest);
        out.signature(self.surface_digest);
        out.float(self.rotation.cos);
        out.float(self.rotation.sin);
        Surface::write_optional(self.ignored_surface, out);
        self.state
            .write_with(out, self.active_contacts.as_slice(), |id| {
                self.profiles[id.0 as usize].digest
            });
        out.wide(self.passages.len() as u64);
        for &surface in &self.passages {
            surface.write(out);
        }
    }

    fn decode<'a>(&self, bytes: &'a [u8]) -> Result<Snapshot<'a, P>> {
        let mut input = Read(bytes);
        input.read_header(self.config_digest)?;
        check(input.take::<32>()? == self.surface_digest)?;
        let rotation = Rot2 {
            cos: input.float()?,
            sin: input.float()?,
        };
        check(rotation_valid(rotation))?;
        let ignored = Surface::read_optional::<Vec2>(&mut input)?;
        let decoded = Decoded::<Vec2, P>::read(&mut input, self.static_cfg, &self.profiles, true)?;
        let state = &decoded.state;
        let allowed = |shape| {
            state
                .support_contact()
                .is_none_or(|contact| contact.shape != shape)
                && state.departed.is_none_or(|surface| surface.shape != shape)
                && self.surfaces.get(shape).is_some()
        };
        check(ignored.is_none_or(|ignored| allowed(ignored.shape)))?;
        let count = usize::try_from(input.wide()?).map_err(|_| PhysicsError::InvalidParameter)?;
        check(count <= self.surfaces.entries.len() && count <= input.0.len() / 16)?;
        let passages_bytes = input.0;
        let mut last_shape: Option<ShapeId> = None;
        for _ in 0..count {
            let surface =
                Surface::read_optional::<Vec2>(&mut input)?.ok_or(PhysicsError::InvalidHandle)?;
            check(
                allowed(surface.shape)
                    && ignored.is_none_or(|ignored| ignored.shape != surface.shape)
                    && last_shape.is_none_or(|last| last < surface.shape),
            )?;
            last_shape = Some(surface.shape);
        }
        finite((state.velocity + state.carry()).is_finite())?;
        check(input.0.is_empty())?;
        check(state.peer_id == self.state.peer_id)?;
        Ok(Snapshot {
            decoded,
            rotation,
            ignored,
            count,
            passages_bytes,
        })
    }
    fn read_state(&mut self, bytes: &[u8]) -> Result {
        let Snapshot {
            decoded,
            rotation,
            ignored,
            count,
            passages_bytes,
        } = self.decode(bytes)?;
        self.next_passages.clear();
        let mut cursor = Read(passages_bytes);
        for _ in 0..count {
            let surface =
                Surface::read_optional::<Vec2>(&mut cursor)?.ok_or(PhysicsError::InvalidHandle)?;
            self.next_passages.push(surface);
        }
        self.state = decoded.install(&mut self.active_contacts);
        self.rotation = rotation;
        self.ignored_surface = ignored;
        core::mem::swap(&mut self.passages, &mut self.next_passages);
        Ok(())
    }
}

impl<P: Position<Vec2> + PartialEq + core::ops::Sub<Output = P>> baryx_core::RollbackParticipant<P>
    for CharacterVirtual2d<P>
{
    rollback_payload!(P);
}

struct Snapshot<'a, P> {
    decoded: Decoded<Vec2, P>,
    rotation: Rot2,
    ignored: Option<Surface>,
    count: usize,
    passages_bytes: &'a [u8],
}
