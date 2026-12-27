use super::geometry::{QueryScratch2d, align_up, profile, rotation_distance, validate_rotation};
use super::shared::{CharacterExtension2d, Shared2d, parse_state_2d_array};
use super::{
    CharacterCommandBuffer2d, CharacterContact2d, CharacterPeer2d, CharacterSettings2d,
    OneWaySurfaces2d,
};
use crate::{
    motion::{self, Scratch},
    state::*,
};
use alloc::{sync::Arc, vec, vec::Vec};
use baryx_2d::{BackFaceMode2d, QueryFilter2d, ShapeDesc2d, World2d, geom::Shape2d};
use baryx_core::{extension::WorldExtension, solver_sets::BodyType};
use baryx_foundation::{
    error::PhysicsError,
    hash::CanonicalHasher,
    id::{BodyId, ShapeId},
    math::{Rot2, Transform2, Vec2, flush_subnormal_f32},
};
#[cfg(feature = "f64-world")]
use {
    baryx_2d::World2dF64,
    baryx_foundation::math::{DVec2, WorldTransform2F64},
};

fn validate_body(world: &World2d, id: BodyId, kind: BodyType) -> Result {
    let actual = world.body_type(id).ok_or(PhysicsError::InvalidHandle)?;
    check(actual == kind && world.is_body_enabled(id) == Some(true))
}

pub(super) fn validate_owner(world: &World2d, body: BodyId, sid: ShapeId) -> Result {
    let mut owner = None;
    world.visit_shapes(|id, body, _| {
        if id == sid {
            owner = Some(body);
        }
    });
    if owner != Some(body) {
        return Err(PhysicsError::InvalidHandle);
    }
    Ok(())
}

// Mirrors World2d::prepare_shape for a kinematic fixture. Such replacements
// never recompute dynamic mass, so successive edits cannot invalidate a pose
// or an impulse preflight. The world exposes ownership through visit_shapes.
pub(super) fn validate_proxy_shape(
    world: &World2d,
    body: BodyId,
    sid: ShapeId,
    desc: &ShapeDesc2d,
) -> Result {
    validate_body(world, body, BodyType::Kinematic)?;
    validate_owner(world, body, sid)?;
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
        .body_transform(body)
        .ok_or(PhysicsError::InvalidHandle)?;
    let bounds = desc.shape.compute_aabb(Transform2 {
        p: tf.p + tf.q.rotate(local.p),
        q: tf.q * q,
    });
    finite(bounds.min.is_finite() && bounds.max.is_finite())
}

impl<P> CharacterCommandBuffer2d<P> {
    fn preflight(&mut self, world: &World2d, origin: P) -> Result
    where
        P: Position<Vec2>,
    {
        for (body, sid, desc) in &self.shape_updates {
            validate_proxy_shape(world, *body, *sid, desc)?;
        }
        for (index, &(body, pos, rot)) in self.poses.iter().enumerate() {
            validate_body(world, body, BodyType::Kinematic)?;
            let p = pos.difference(origin);
            finite(pos.finite() && p.is_finite())?;
            let live = world
                .body_transform(body)
                .ok_or(PhysicsError::InvalidHandle)?;
            // Preserve rotation bits on position-only writes, including repeated poses.
            let mut q = live.q;
            for &(id, _, rotation) in &self.poses[..index] {
                if id == body && rotation != q {
                    q = rotation.normalize();
                }
            }
            let normalized = validate_rotation(rot)?;
            if q != rot {
                q = normalized;
            }
            let (center, _, _) = world
                .body_mobility_world(body)
                .ok_or(PhysicsError::InvalidHandle)?;
            let local_center = live.q.inv_rotate(center - live.p);
            finite((p + q.rotate(local_center)).is_finite())?;
            let mut valid = true;
            world.visit_shapes(|id, owner, live| {
                if owner != body {
                    return;
                }
                let (shape, local) = match self
                    .shape_updates
                    .iter()
                    .rev()
                    .find(|(_, sid, _)| *sid == id)
                {
                    Some((_, _, desc)) => {
                        let mut local = desc.local_transform;
                        local.q = local.q.normalize();
                        (&desc.shape, local)
                    }
                    None => (&live.shape, live.local_transform),
                };
                let tf = Transform2 {
                    p: p + q.rotate(local.p),
                    q: q * local.q,
                };
                let a = shape.compute_aabb(tf);
                let segment = matches!(
                    shape.primitive(),
                    Shape2d::Segment(_) | Shape2d::ChainSegment(_)
                );
                valid &= tf.p.is_finite()
                    && a.min.is_finite()
                    && a.max.is_finite()
                    && a.min.x <= a.max.x
                    && a.min.y <= a.max.y
                    && a.min != a.max
                    && (segment || (a.min.x < a.max.x && a.min.y < a.max.y));
            });
            finite(valid)?;
        }
        // Mirror apply_impulse_at_point in local f32 coordinates, including the
        // velocity rounding between consecutive pushes on the same dynamic body.
        self.staged_velocities.clear();
        for push in &self.impulses {
            let id = push.body;
            validate_body(world, id, BodyType::Dynamic)?;
            let point = push.point.difference(origin);
            let impulse = push.impulse;
            finite(push.point.finite() && point.is_finite() && impulse.is_finite())?;
            let (center, inv_mass, inv_inertia) = world
                .body_mobility_world(id)
                .ok_or(PhysicsError::InvalidHandle)?;
            let (v, w) = self
                .staged_velocities
                .iter()
                .rev()
                .find(|entry| entry.0 == id)
                .map(|&(_, v, w)| (v, w))
                .or_else(|| world.body_velocity(id))
                .ok_or(PhysicsError::InvalidHandle)?;
            let r = point - center;
            let w = w + (r.x * impulse.y - r.y * impulse.x) * inv_inertia;
            let v = v + impulse * inv_mass.x;
            finite(v.is_finite() && w.is_finite())?;
            self.staged_velocities
                .push((id, v.flush_subnormal(), flush_subnormal_f32(w)));
        }
        Ok(())
    }
}

macro_rules! controller2d_core {
    ($controller:ident, $world:ty, $point:ty, $transform:ident, $sync:ident, $origin:expr, $local:expr, $id:expr, $doc:literal) => {
        #[doc = $doc]
        /// Use an up axis for a platformer or a zero up vector and zero gravity for top-down sliding.
        /// For an optional kinematic proxy, both [`CharacterCommandBuffer2d`] and [`CommandBuffer2d`](baryx_2d::CommandBuffer2d)
        /// emit `Pose` and `SetShape` updates alongside `ImpulseAtPoint` pushes.
        pub struct $controller {
            pub(super) static_cfg: StaticConfig,
            pub(super) filter: QueryFilter2d,
            pub(super) back_face_mode: BackFaceMode2d,
            pub(super) follow_platform_rotation: bool,
            pub(super) proxy: Option<BodyId>,
            pub(super) proxy_shape: Option<ShapeId>,
            pub(super) peer_id: Option<u64>,
            pub(super) config_digest: [u8; 32],
            pub(super) state: Runtime<Vec2, $point>,
            pub(super) rotation: Rot2,
            pub(super) active_contacts: ActiveContacts<Vec2, $point>,
            pub(super) profiles: Vec<Profile<Shape2d>>,
            pub(super) surfaces: OneWaySurfaces2d,
            pub(super) surface_digest: [u8; 32],
            pub(super) ignored_surface: Option<Surface>,
            pub(super) passages: Vec<Surface>,
            pub(super) next_passages: Vec<Surface>,
            pub(super) extension_id: u32,
            pub(super) shared: Option<Arc<Shared2d<$point>>>,
            pub(super) query_scratch: QueryScratch2d<$point>,
            pub(super) scratch: Scratch<Vec2, $point>,
        }

        impl Clone for $controller {
            fn clone(&self) -> Self {
                let mut passages = Vec::new();
                let mut active_contacts = ActiveContacts::new();
                let (state, rotation, ignored_surface) = if let Some(shared) = &self.shared {
                    shared.load_full(&mut passages, &mut active_contacts.entries)
                } else {
                    passages.clone_from(&self.passages);
                    active_contacts
                        .entries
                        .clone_from(&self.active_contacts.entries);
                    (self.state, self.rotation, self.ignored_surface)
                };
                Self {
                    static_cfg: self.static_cfg,
                    filter: self.filter,
                    back_face_mode: self.back_face_mode,
                    follow_platform_rotation: self.follow_platform_rotation,
                    proxy: self.proxy,
                    proxy_shape: self.proxy_shape,
                    peer_id: self.peer_id,
                    config_digest: self.config_digest,
                    state,
                    rotation,
                    active_contacts,
                    profiles: self.profiles.clone(),
                    surfaces: self.surfaces.clone(),
                    surface_digest: self.surface_digest,
                    ignored_surface,
                    passages,
                    next_passages: Vec::new(),
                    extension_id: self.extension_id,
                    shared: None,
                    query_scratch: QueryScratch2d::default(),
                    scratch: Scratch::default(),
                }
            }
        }

        impl $controller {
            /// Creates a controller with local Y aligned to up, or identity in top-down mode.
            pub fn new(settings: CharacterSettings2d, position: $point) -> Result<Self> {
                finite(Position::finite(position))?;
                let (static_cfg, dynamic_cfg) = settings.split_tuning()?;
                let rotation = align_up(dynamic_cfg.up);
                let filter = settings.filter;
                let back_face_mode = settings.back_face_mode;
                let follow_platform_rotation = settings.follow_platform_rotation;
                let proxy = settings.enable_inner_body;
                let proxy_shape = settings.enable_inner_body_shape;
                let mut digest = CanonicalHasher::new("baryx.character.2d.v2");
                digest.word(size_of::<$point>() as u32);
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
                    back_face_mode,
                    follow_platform_rotation,
                    proxy,
                    proxy_shape,
                    peer_id: None,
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
                    extension_id: u32::from_le_bytes(*$id),
                    shared: None,
                    query_scratch: QueryScratch2d::default(),
                    scratch: Scratch::default(),
                })
            }

            /// Creates a controller and registers its rollback extension in `world` under
            /// the caller's stable, world-unique `extension_id`.
            ///
            /// Snapshot capture/restore, floating-origin shifts, and `BARYXWLD` binary state
            /// round-trips automatically synchronize with this live handle.
            pub fn register(
                world: &mut $world,
                extension_id: u32,
                settings: CharacterSettings2d,
                position: $point,
            ) -> Result<Self> {
                Self::register_with_one_way_surfaces(
                    world,
                    extension_id,
                    settings,
                    position,
                    OneWaySurfaces2d::default(),
                )
            }

            /// Creates a controller with immutable one-way fixture rules and registers its
            /// rollback extension in `world` under `extension_id`.
            pub fn register_with_one_way_surfaces(
                world: &mut $world,
                extension_id: u32,
                settings: CharacterSettings2d,
                position: $point,
                surfaces: OneWaySurfaces2d,
            ) -> Result<Self> {
                let mut controller = Self::new(settings, position)?
                    .with_extension_id(extension_id)
                    .with_one_way_surfaces(surfaces);
                controller
                    .passages
                    .try_reserve(controller.surfaces.entries.len())
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                controller
                    .next_passages
                    .try_reserve(controller.surfaces.entries.len())
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let shared = Arc::new(Shared2d::new(
                    extension_id,
                    controller.static_cfg,
                    controller.config_digest,
                    controller.surface_digest,
                    &controller.surfaces,
                    $local,
                    controller.state,
                    controller.rotation,
                    controller.ignored_surface,
                    &controller.passages,
                    controller.active_contacts.as_slice(),
                    &controller.profiles,
                )?);
                world.register_extension(CharacterExtension2d(Arc::clone(&shared)))?;
                controller.shared = Some(shared);
                Ok(controller)
            }

            pub(super) fn live_state(&self) -> (Runtime<Vec2, $point>, Rot2) {
                if let Some(shared) = &self.shared {
                    let (state, rotation, _) = shared.load_header();
                    (state, rotation)
                } else {
                    (self.state, self.rotation)
                }
            }

            pub(super) fn sync_from_shared(&mut self) {
                if let Some(shared) = &self.shared {
                    let (state, rotation, ignored) =
                        shared.load_full(&mut self.passages, &mut self.active_contacts.entries);
                    self.state = state;
                    self.rotation = rotation;
                    self.ignored_surface = ignored;
                }
            }

            pub(super) fn publish_shared(&self) {
                if let Some(shared) = &self.shared {
                    shared.store(
                        self.state,
                        self.rotation,
                        self.ignored_surface,
                        &self.passages,
                        self.active_contacts.as_slice(),
                    );
                }
            }

            fn ensure_shared_profile_capacity(&self, current_len: usize) -> Result {
                if self.shared.is_some() && current_len >= MAX_SHARED_PROFILES {
                    return Err(PhysicsError::CapacityExceeded);
                }
                Ok(())
            }

            fn push_shared_profile(&self, digest: [u8; 32]) -> Result {
                if let Some(shared) = &self.shared {
                    shared.push_profile(digest)?;
                }
                Ok(())
            }

            fn live_active_contact_count(&self) -> usize {
                if let Some(shared) = &self.shared {
                    let _guard = shared.lock.lock();
                    shared.load_header_locked().3
                } else {
                    self.active_contacts.entries.len()
                }
            }

            fn live_active_contact(&self, index: usize) -> Option<CharacterContact2d<$point>> {
                if let Some(shared) = &self.shared {
                    let _guard = shared.lock.lock();
                    let count = shared.load_header_locked().3;
                    (index < count).then(|| shared.load_active_contact_locked(index))
                } else {
                    self.active_contacts.entries.get(index).copied()
                }
            }

            fn copy_live_active_contacts(&self, out: &mut Vec<CharacterContact2d<$point>>) {
                if let Some(shared) = &self.shared {
                    let _guard = shared.lock.lock();
                    let count = shared.load_header_locked().3;
                    out.clear();
                    for i in 0..count {
                        out.push(shared.load_active_contact_locked(i));
                    }
                } else {
                    out.clear();
                    out.extend_from_slice(self.active_contacts.as_slice());
                }
            }

            fn live_has_collided_with(&self, body: BodyId) -> bool {
                if let Some(shared) = &self.shared {
                    let _guard = shared.lock.lock();
                    let count = shared.load_header_locked().3;
                    (0..count).any(|i| {
                        let c = shared.load_active_contact_locked(i);
                        c.peer.is_none() && c.body == body
                    })
                } else {
                    self.active_contacts
                        .entries
                        .iter()
                        .any(|c| c.peer.is_none() && c.body == body)
                }
            }

            fn live_has_collided_with_peer(&self, peer_id: u64) -> bool {
                if let Some(shared) = &self.shared {
                    let _guard = shared.lock.lock();
                    let count = shared.load_header_locked().3;
                    (0..count).any(|i| shared.load_active_contact_locked(i).peer == Some(peer_id))
                } else {
                    self.active_contacts
                        .entries
                        .iter()
                        .any(|c| c.peer == Some(peer_id))
                }
            }

            fn live_can_walk_stairs(&self, displacement: Vec2) -> bool {
                if let Some(shared) = &self.shared {
                    let _guard = shared.lock.lock();
                    let (state, _, _, count) = shared.load_header_locked();
                    let cfg = state.tuning(self.static_cfg);
                    let mut buf = [CharacterContact {
                        body: BodyId::NULL,
                        shape: ShapeId::NULL,
                        peer: None,
                        subshape: 0,
                        material: 0,
                        position: <$point>::default(),
                        normal: Vec2::ZERO,
                        surface_normal: Vec2::ZERO,
                        velocity: Vec2::ZERO,
                        separation: 0.,
                        is_sensor: false,
                        can_push_character: false,
                        can_receive_impulses: false,
                        had_collision: false,
                    }; MAX_ACTIVE_CONTACTS];
                    for (i, slot) in buf[..count].iter_mut().enumerate() {
                        *slot = shared.load_active_contact_locked(i);
                    }
                    motion::can_step(cfg, state, &buf[..count], displacement)
                } else {
                    let cfg = self.state.tuning(self.static_cfg);
                    motion::can_step(
                        cfg,
                        self.state,
                        self.active_contacts.as_slice(),
                        displacement,
                    )
                }
            }

            controller_accessors!(
                $point,
                Vec2,
                Shape2d,
                Rot2,
                CharacterContact2d<$point>,
                true
            );

            /// Builds a read-only peer snapshot for character-vs-character collision with other 2D controllers.
            pub fn as_peer(&self, id: u64) -> CharacterPeer2d<'_, $point> {
                let (state, rotation) = self.live_state();
                let shape_pos = state
                    .position
                    .shifted(rotation.rotate(state.params.shape_offset));
                CharacterPeer2d {
                    id,
                    shape: &self.profiles[state.profile.0 as usize].shape,
                    position: shape_pos,
                    rotation,
                    linear_velocity: (state.velocity + state.carry()).flush_subnormal(),
                    padding: self.static_cfg.padding,
                    mass: state.params.mass,
                }
            }

            /// Checked builder installing one-way rules before world registration.
            /// Returns `Err(PhysicsError::InvalidParameter)` if called on an already registered controller.
            pub fn try_with_one_way_surfaces(mut self, surfaces: OneWaySurfaces2d) -> Result<Self> {
                if self.shared.is_some() {
                    return Err(PhysicsError::InvalidParameter);
                }
                self.surface_digest = surfaces.digest();
                self.surfaces = surfaces;
                self.reset_support();
                Ok(self)
            }

            /// Installs one-way fixture rules on a controller. If already registered in a world,
            /// synchronizes the shared rollback table atomically when within capacity;
            /// prefer [`Self::register_with_one_way_surfaces`] or [`Self::try_with_one_way_surfaces`].
            pub fn with_one_way_surfaces(mut self, surfaces: OneWaySurfaces2d) -> Self {
                let digest = surfaces.digest();
                if let Some(shared) = &self.shared {
                    if shared.update_surfaces(&surfaces, digest).is_ok() {
                        self.sync_from_shared();
                        self.surface_digest = digest;
                        self.surfaces = surfaces;
                        self.reset_support();
                        self.publish_shared();
                    }
                    return self;
                }
                self.surface_digest = digest;
                self.surfaces = surfaces;
                self.reset_support();
                self
            }

            /// Drops through the current one-way support, ignoring it until leaving its contact band.
            /// Returns false if the character has no registered walkable one-way support.
            pub fn request_drop_through(&mut self) -> bool {
                self.sync_from_shared();
                let Some(contact) = self.state.support.filter(|hit| {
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
                self.publish_shared();
                true
            }

            /// Subtracts an absolute coordinate delta from the character, cached support, and active contacts.
            /// A hybrid world's local frame change alone leaves absolute coordinates intact.
            pub fn shift_origin(&mut self, delta: $point) -> Result {
                self.sync_from_shared();
                let mut next = self.state;
                next.rebase(|p| p - delta)?;
                self.active_contacts.rebase(|p| p - delta)?;
                self.state = next;
                self.publish_shared();
                Ok(())
            }

            pub(super) fn reset_support(&mut self) {
                self.state.detach();
                self.state.departed = None;
                self.state.max_hits_exceeded = false;
                self.ignored_surface = None;
                self.passages.clear();
                self.active_contacts.clear();
            }

            fn write_state(&self, out: &mut impl Write) {
                if let Some(shared) = &self.shared {
                    shared.write_state(out);
                    return;
                }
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

            fn read_state(&mut self, bytes: &[u8]) -> Result {
                if let Some(shared) = &self.shared {
                    shared.read_state(bytes)?;
                    self.sync_from_shared();
                    return Ok(());
                }
                let mut active_buf = [CharacterContact {
                    body: BodyId::NULL,
                    shape: ShapeId::NULL,
                    peer: None,
                    subshape: 0,
                    material: 0,
                    position: <$point>::default(),
                    normal: Vec2::ZERO,
                    surface_normal: Vec2::ZERO,
                    velocity: Vec2::ZERO,
                    separation: 0.,
                    is_sensor: false,
                    can_push_character: false,
                    can_receive_impulses: false,
                    had_collision: false,
                }; MAX_ACTIVE_CONTACTS];
                let (state, rotation, ignored, active_count, count, passages_bytes) =
                    parse_state_2d_array(
                        bytes,
                        self.config_digest,
                        self.surface_digest,
                        self.static_cfg,
                        self.surfaces.entries.len(),
                        |shape| self.surfaces.get(shape).is_some(),
                        |id| self.profiles.get(id.0 as usize).map(|entry| entry.digest),
                        &mut active_buf,
                    )?;
                self.next_passages.clear();
                let mut cursor = Read(passages_bytes);
                for _ in 0..count {
                    let surface =
                        Surface::read_optional(&mut cursor)?.ok_or(PhysicsError::InvalidHandle)?;
                    self.next_passages.push(surface);
                }
                self.active_contacts.entries.clear();
                self.active_contacts
                    .entries
                    .extend_from_slice(&active_buf[..active_count]);
                self.state = state;
                self.rotation = rotation;
                self.ignored_surface = ignored;
                core::mem::swap(&mut self.passages, &mut self.next_passages);
                Ok(())
            }
        }

        impl WorldExtension for $controller {
            extension_payload!();

            fn on_shift_origin_2d(&mut self, delta: Vec2) -> Result {
                if let Some(shared) = &self.shared {
                    shared.on_shift_origin_2d(delta)?;
                    self.sync_from_shared();
                    return Ok(());
                }
                // Hybrid queries already expose absolute positions across local frame shifts.
                finite(delta.is_finite())?;
                if $local {
                    self.shift_origin(delta.into())?;
                }
                Ok(())
            }
        }

        impl CharacterCommandBuffer2d<$point> {
            /// Applies validated kinematic fixture and pose writes followed by dynamic
            /// point impulses. On error the world and pending commands are unchanged.
            pub fn apply(&mut self, world: &mut $world) -> Result {
                self.preflight(world, ($origin)(world))?;
                for (_, sid, desc) in &self.shape_updates {
                    world.replace_shape(*sid, desc.clone())?;
                }
                for &(body, pos, rot) in &self.poses {
                    // A kinematic proxy has zero local COM. Ordinary pose sync
                    // preserves contact history and never creates target velocity.
                    world.$sync(body, $transform { p: pos, q: rot }, false)?;
                }
                for &(body, v, w) in &self.staged_velocities {
                    world.set_body_velocity(body, v, w)?;
                }
                self.clear();
                Ok(())
            }
        }
    };
}

controller2d_core!(
    CharacterVirtual2d,
    World2d,
    Vec2,
    Transform2,
    sync_body_transform,
    |_: &World2d| Vec2::ZERO,
    true,
    b"CH2D",
    "Query-driven kinematic controller for a 32-bit 2D world."
);

#[cfg(feature = "f64-world")]
controller2d_core!(
    CharacterVirtual2dF64,
    World2dF64,
    DVec2,
    WorldTransform2F64,
    sync_body_transform_f64,
    World2dF64::origin,
    false,
    b"CH2W",
    "Query-driven 2D controller with authoritative 64-bit positions and 32-bit local motion."
);
