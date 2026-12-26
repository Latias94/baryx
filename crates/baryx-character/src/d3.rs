//! 3D character controllers over a published Baryx query epoch.

use crate::{
    motion::{self, ContactKey, Hit, Rotation, Scene, SceneVelocity, Scratch, StepMotion},
    state::*,
};
use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};
use baryx_3d::{
    BackFaceMode, BodyId, BodyPose3d, BodyType, BodyWrite3d, BuoyancySurface3d, Capsule3d,
    CommandBuffer3d, ContactCollector3d, DVec3, PhysicsError, Quat, QueryFilter3d, QueryView3d,
    Shape3d, ShapeCastHit3d, ShapeCastScratch3d, ShapeId, ShapeQueryOptions3d, Sphere3d,
    TaperedCapsule3d, Transform3, Vec3, World3dCore, WorldExtension, WorldPos3,
    WorldShapeCastHit3d,
};
use baryx_core::SensorMode;
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{abs_f32, atan2, build_orthonormal_basis, max_f32, min_f32},
};
use core::{array, marker::PhantomData, sync::atomic::AtomicU32};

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
/// After updating, submit the caller's command stream with the world's ordered batch API.
/// For an optional inner body, create a kinematic body in the host; the controller emits
/// `BodyWrite3d::Pose` (preventing teleport velocity blasts) and `BodyWrite3d::SetShape`
/// when `set_shape` changes the active collider.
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
    filter: QueryFilter3d,
    back_face_mode: BackFaceMode,
    proxy: Option<BodyId>,
    proxy_shape: Option<ShapeId>,
    peer_id: Option<u64>,
    config_digest: [u8; 32],
    state: Runtime<Vec3, P>,
    rotation: Quat,
    active_contacts: ActiveContacts<Vec3, P>,
    profiles: Vec<Profile<Shape3d>>,
    extension_id: u32,
    shared: Option<Arc<Shared3d<P>>>,
    query_scratch: QueryScratch3d<P>,
    scratch: Scratch<Vec3, P>,
}

const CONTACT_3D_WORDS: usize = 26;
const SHARED_3D_HEADER_WORDS: usize = 75;

fn write_contact_3d<P: WorldPos3>(w: &mut AtomicWriter<'_>, c: CharacterContact<Vec3, P>) {
    w.wide(c.body.raw());
    w.wide(c.shape.raw());
    w.word(u32::from(c.peer.is_some()));
    w.wide(c.peer.unwrap_or(0));
    w.word(c.subshape);
    w.word(c.material);
    let d = c.position.to_dvec3();
    w.wide(d.x.to_bits());
    w.wide(d.y.to_bits());
    w.wide(d.z.to_bits());
    for v in [c.normal, c.surface_normal, c.velocity] {
        w.word(v.x.to_bits());
        w.word(v.y.to_bits());
        w.word(v.z.to_bits());
    }
    w.word(c.separation.to_bits());
    w.word(c.flags_bits());
}

fn read_contact_3d<P: WorldPos3>(r: &mut AtomicReader<'_>) -> CharacterContact<Vec3, P> {
    let body = read_body(r.wide());
    let shape = read_shape(r.wide());
    let has_peer = r.word();
    let peer_raw = r.wide();
    let peer = (has_peer != 0).then_some(peer_raw);
    let subshape = r.word();
    let material = r.word();
    let position = P::from_dvec3(DVec3::new(
        f64::from_bits(r.wide()),
        f64::from_bits(r.wide()),
        f64::from_bits(r.wide()),
    ));
    let mut get_vec = || {
        Vec3::new(
            f32::from_bits(r.word()),
            f32::from_bits(r.word()),
            f32::from_bits(r.word()),
        )
    };
    let normal = get_vec();
    let surface_normal = get_vec();
    let velocity = get_vec();
    let separation = f32::from_bits(r.word());
    let flags = r.word();
    CharacterContact {
        body,
        shape,
        peer,
        subshape,
        material,
        position,
        normal,
        surface_normal,
        velocity,
        separation,
        is_sensor: flags & CONTACT_FLAG_SENSOR != 0,
        can_push_character: flags & CONTACT_FLAG_CAN_PUSH != 0,
        can_receive_impulses: flags & CONTACT_FLAG_CAN_RECEIVE != 0,
        had_collision: flags & CONTACT_FLAG_HAD_COLLISION != 0,
    }
}

struct Shared3d<P> {
    extension_id: u32,
    static_cfg: StaticConfig,
    config_digest: [u8; 32],
    lock: SpinLock,
    words: [AtomicU32; SHARED_3D_HEADER_WORDS],
    active_words: Box<[AtomicU32]>,
    profiles: AtomicProfiles,
    _marker: PhantomData<fn() -> P>,
}

impl<P: WorldPos3> Shared3d<P> {
    fn new(
        extension_id: u32,
        static_cfg: StaticConfig,
        config_digest: [u8; 32],
        state: Runtime<Vec3, P>,
        rotation: Quat,
        active: &[CharacterContact<Vec3, P>],
        profiles: &[Profile<Shape3d>],
    ) -> Result<Self> {
        let total_active_words = MAX_ACTIVE_CONTACTS * CONTACT_3D_WORDS;
        let mut active_storage = Vec::new();
        active_storage
            .try_reserve_exact(total_active_words)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..total_active_words {
            active_storage.push(AtomicU32::new(0));
        }
        let shared = Self {
            extension_id,
            static_cfg,
            config_digest,
            lock: SpinLock::new(),
            words: array::from_fn(|_| AtomicU32::new(0)),
            active_words: active_storage.into_boxed_slice(),
            profiles: AtomicProfiles::new(profiles)?,
            _marker: PhantomData,
        };
        shared.store(state, rotation, active);
        Ok(shared)
    }

    fn store_locked(
        &self,
        state: Runtime<Vec3, P>,
        rotation: Quat,
        active: &[CharacterContact<Vec3, P>],
    ) {
        let mut w = AtomicWriter::new(&self.words);
        let put_vec = |w: &mut AtomicWriter<'_>, v: Vec3| {
            w.word(v.x.to_bits());
            w.word(v.y.to_bits());
            w.word(v.z.to_bits());
        };
        let put_pos = |w: &mut AtomicWriter<'_>, p: P| {
            let d = p.to_dvec3();
            w.wide(d.x.to_bits());
            w.wide(d.y.to_bits());
            w.wide(d.z.to_bits());
        };
        let rot = rotation.canonical_hemisphere();
        w.word(rot.x.to_bits());
        w.word(rot.y.to_bits());
        w.word(rot.z.to_bits());
        w.word(rot.w.to_bits());
        put_pos(&mut w, state.position);
        put_vec(&mut w, state.velocity);
        w.word(state.ground as u32);
        w.word(state.profile.0);
        if let Some(contact) = state.support {
            w.word(1);
            write_contact_3d(&mut w, contact);
        } else {
            w.zeros(1 + CONTACT_3D_WORDS);
        }
        w.surface_opt(state.departed);
        put_vec(&mut w, state.params.up);
        w.word(state.params.slope_cos.to_bits());
        w.word(state.params.mass.to_bits());
        w.word(state.params.max_strength.to_bits());
        put_vec(&mut w, state.params.shape_offset);
        if let Some(plane) = state.params.supporting_volume {
            w.word(1);
            put_vec(&mut w, plane.normal);
            w.word(plane.offset.to_bits());
        } else {
            w.zeros(5);
        }
        put_vec(&mut w, state.params.step_up);
        put_vec(&mut w, state.params.step_extra);
        put_vec(&mut w, state.params.snap);
        w.word(u32::from(state.params.knockback.enable_dynamic_knockback));
        w.word(state.params.knockback.mass_ratio_scale.to_bits());
        w.word(state.params.knockback.max_knockback_speed.to_bits());
        w.word(state.params.knockback.min_impact_speed.to_bits());
        w.word(state.flags_bits());
        let count = active.len().min(MAX_ACTIVE_CONTACTS);
        w.word(count as u32);
        w.finish();

        for (index, &contact) in active[..count].iter().enumerate() {
            let base = index * CONTACT_3D_WORDS;
            let mut cw = AtomicWriter::new(&self.active_words[base..base + CONTACT_3D_WORDS]);
            write_contact_3d(&mut cw, contact);
            cw.finish();
        }
    }

    fn load_header_locked(&self) -> (Runtime<Vec3, P>, Quat, usize) {
        let mut r = AtomicReader::new(&self.words);
        let get_vec = |r: &mut AtomicReader<'_>| {
            Vec3::new(
                f32::from_bits(r.word()),
                f32::from_bits(r.word()),
                f32::from_bits(r.word()),
            )
        };
        let get_pos = |r: &mut AtomicReader<'_>| {
            P::from_dvec3(DVec3::new(
                f64::from_bits(r.wide()),
                f64::from_bits(r.wide()),
                f64::from_bits(r.wide()),
            ))
        };
        let rotation = Quat::from_xyzw(
            f32::from_bits(r.word()),
            f32::from_bits(r.word()),
            f32::from_bits(r.word()),
            f32::from_bits(r.word()),
        );
        let position = get_pos(&mut r);
        let velocity = get_vec(&mut r);
        let ground = decode_ground(r.word());
        let profile = CharacterShapeId(r.word());
        let support = if r.word() != 0 {
            Some(read_contact_3d(&mut r))
        } else {
            r.skip(CONTACT_3D_WORDS);
            None
        };
        let departed = r.surface_opt();
        let up = get_vec(&mut r);
        let slope_cos = f32::from_bits(r.word());
        let mass = f32::from_bits(r.word());
        let max_strength = f32::from_bits(r.word());
        let shape_offset = get_vec(&mut r);
        let supporting_volume = if r.word() != 0 {
            let normal = get_vec(&mut r);
            let offset = f32::from_bits(r.word());
            Some(SupportingPlane { normal, offset })
        } else {
            r.skip(4);
            None
        };
        let step_up = get_vec(&mut r);
        let step_extra = get_vec(&mut r);
        let snap = get_vec(&mut r);
        let knockback = KnockbackSettings {
            enable_dynamic_knockback: r.word() != 0,
            mass_ratio_scale: f32::from_bits(r.word()),
            max_knockback_speed: f32::from_bits(r.word()),
            min_impact_speed: f32::from_bits(r.word()),
        };
        let flags = r.word();
        let active_count = (r.word() as usize).min(MAX_ACTIVE_CONTACTS);
        r.finish();
        (
            Runtime {
                position,
                velocity,
                ground,
                support,
                profile,
                departed,
                params: DynamicTuning {
                    up,
                    slope_cos,
                    mass,
                    max_strength,
                    shape_offset,
                    supporting_volume,
                    step_up,
                    step_extra,
                    snap,
                    enhanced_internal_edge_removal: flags
                        & RUNTIME_FLAG_ENHANCED_INTERNAL_EDGE_REMOVAL
                        != 0,
                    knockback,
                },
                max_hits_exceeded: flags & RUNTIME_FLAG_MAX_HITS_EXCEEDED != 0,
                proxy_shape_dirty: flags & RUNTIME_FLAG_PROXY_SHAPE_DIRTY != 0,
            },
            rotation,
            active_count,
        )
    }

    fn load_active_contact_locked(&self, index: usize) -> CharacterContact<Vec3, P> {
        let base = index * CONTACT_3D_WORDS;
        let mut r = AtomicReader::new(&self.active_words[base..base + CONTACT_3D_WORDS]);
        let c = read_contact_3d(&mut r);
        r.finish();
        c
    }

    fn load_header(&self) -> (Runtime<Vec3, P>, Quat) {
        let _guard = self.lock.lock();
        let (state, rotation, _) = self.load_header_locked();
        (state, rotation)
    }

    fn load_full(
        &self,
        active_out: &mut Vec<CharacterContact<Vec3, P>>,
    ) -> (Runtime<Vec3, P>, Quat) {
        let _guard = self.lock.lock();
        let (state, rotation, count) = self.load_header_locked();
        active_out.clear();
        for index in 0..count {
            active_out.push(self.load_active_contact_locked(index));
        }
        (state, rotation)
    }

    fn store(&self, state: Runtime<Vec3, P>, rotation: Quat, active: &[CharacterContact<Vec3, P>]) {
        let _guard = self.lock.lock();
        self.store_locked(state, rotation, active);
    }

    fn push_profile(&self, digest: [u8; 32]) -> Result {
        let _guard = self.lock.lock();
        self.profiles.push_locked(digest)?;
        Ok(())
    }

    fn write_state(&self, out: &mut impl Write) {
        let _guard = self.lock.lock();
        let (state, rotation, count) = self.load_header_locked();
        let mut buf = [CharacterContact {
            body: BodyId::NULL,
            shape: ShapeId::NULL,
            peer: None,
            subshape: 0,
            material: 0,
            position: P::default(),
            normal: Vec3::ZERO,
            surface_normal: Vec3::ZERO,
            velocity: Vec3::ZERO,
            separation: 0.,
            is_sensor: false,
            can_push_character: false,
            can_receive_impulses: false,
            had_collision: false,
        }; MAX_ACTIVE_CONTACTS];
        for (index, slot) in buf[..count].iter_mut().enumerate() {
            *slot = self.load_active_contact_locked(index);
        }
        encode_state_3d(
            out,
            self.config_digest,
            state,
            rotation,
            &buf[..count],
            |id| self.profiles.digest_locked(id).unwrap_or([0; 32]),
        );
    }

    fn read_state(
        &self,
        bytes: &[u8],
        active_out: &mut Vec<CharacterContact<Vec3, P>>,
    ) -> Result<(Runtime<Vec3, P>, Quat)> {
        let _guard = self.lock.lock();
        let (state, rotation) = parse_state_3d(
            bytes,
            self.config_digest,
            self.static_cfg,
            |id| self.profiles.digest_locked(id),
            active_out,
        )?;
        self.store_locked(state, rotation, active_out);
        Ok((state, rotation))
    }

    fn on_shift_origin_3d(&self, delta: DVec3) -> Result {
        finite(delta.is_finite())?;
        let _guard = self.lock.lock();
        let (mut state, rotation, count) = self.load_header_locked();
        let mut buf = [CharacterContact {
            body: BodyId::NULL,
            shape: ShapeId::NULL,
            peer: None,
            subshape: 0,
            material: 0,
            position: P::default(),
            normal: Vec3::ZERO,
            surface_normal: Vec3::ZERO,
            velocity: Vec3::ZERO,
            separation: 0.,
            is_sensor: false,
            can_push_character: false,
            can_receive_impulses: false,
            had_collision: false,
        }; MAX_ACTIVE_CONTACTS];
        for (index, slot) in buf[..count].iter_mut().enumerate() {
            let mut c = self.load_active_contact_locked(index);
            let shifted = P::from_dvec3(c.position.to_dvec3() - delta);
            finite(Position::finite(shifted))?;
            c.position = shifted;
            *slot = c;
        }
        state.rebase(|p| P::from_dvec3(p.to_dvec3() - delta))?;
        self.store_locked(state, rotation, &buf[..count]);
        Ok(())
    }
}

struct CharacterExtension3d<P: WorldPos3>(Arc<Shared3d<P>>);

impl<P: WorldPos3> WorldExtension for CharacterExtension3d<P> {
    fn extension_id(&self) -> u32 {
        self.0.extension_id
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        self.0.write_state(out);
    }

    fn restore_tier1(&mut self, bytes: &[u8]) -> Result {
        let _guard = self.0.lock.lock();
        let mut temp = [CharacterContact {
            body: BodyId::NULL,
            shape: ShapeId::NULL,
            peer: None,
            subshape: 0,
            material: 0,
            position: P::default(),
            normal: Vec3::ZERO,
            surface_normal: Vec3::ZERO,
            velocity: Vec3::ZERO,
            separation: 0.,
            is_sensor: false,
            can_push_character: false,
            can_receive_impulses: false,
            had_collision: false,
        }; MAX_ACTIVE_CONTACTS];
        let (state, rotation, count) = parse_state_3d_array(
            bytes,
            self.0.config_digest,
            self.0.static_cfg,
            |id| self.0.profiles.digest_locked(id),
            &mut temp,
        )?;
        self.0.store_locked(state, rotation, &temp[..count]);
        Ok(())
    }

    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        self.0.write_state(hasher);
    }

    fn on_shift_origin_3d(&mut self, delta: DVec3) -> Result {
        self.0.on_shift_origin_3d(delta)
    }
}

fn encode_state_3d<P: WorldPos3>(
    out: &mut impl Write,
    config_digest: [u8; 32],
    state: Runtime<Vec3, P>,
    rotation: Quat,
    active: &[CharacterContact<Vec3, P>],
    digest_of: impl Fn(CharacterShapeId) -> [u8; 32],
) {
    out.word(STATE_VERSION);
    out.signature(config_digest);
    let rotation = rotation.canonical_hemisphere();
    for value in [rotation.x, rotation.y, rotation.z, rotation.w] {
        out.float(value);
    }
    state.write_with(out, active, digest_of);
}

fn parse_state_3d<P: WorldPos3>(
    bytes: &[u8],
    config_digest: [u8; 32],
    static_cfg: StaticConfig,
    digest_of: impl Fn(CharacterShapeId) -> Option<[u8; 32]>,
    active_out: &mut Vec<CharacterContact<Vec3, P>>,
) -> Result<(Runtime<Vec3, P>, Quat)> {
    let mut temp = [CharacterContact {
        body: BodyId::NULL,
        shape: ShapeId::NULL,
        peer: None,
        subshape: 0,
        material: 0,
        position: P::default(),
        normal: Vec3::ZERO,
        surface_normal: Vec3::ZERO,
        velocity: Vec3::ZERO,
        separation: 0.,
        is_sensor: false,
        can_push_character: false,
        can_receive_impulses: false,
        had_collision: false,
    }; MAX_ACTIVE_CONTACTS];
    let (state, rotation, count) =
        parse_state_3d_array(bytes, config_digest, static_cfg, digest_of, &mut temp)?;
    active_out.clear();
    active_out.extend_from_slice(&temp[..count]);
    Ok((state, rotation))
}

/// Zero-allocation parser writing active contacts into a fixed stack array.
fn parse_state_3d_array<P: WorldPos3>(
    bytes: &[u8],
    config_digest: [u8; 32],
    static_cfg: StaticConfig,
    digest_of: impl Fn(CharacterShapeId) -> Option<[u8; 32]>,
    active_buf: &mut [CharacterContact<Vec3, P>; MAX_ACTIVE_CONTACTS],
) -> Result<(Runtime<Vec3, P>, Quat, usize)> {
    let mut input = Read(bytes);
    input.read_header(config_digest)?;
    let rotation = Quat::from_xyzw(
        input.float()?,
        input.float()?,
        input.float()?,
        input.float()?,
    );
    check((rotation.dot(rotation) - 1.).abs() <= 1e-4)?;
    let mut params = DynamicTuning::<Vec3>::read(&mut input, false)?;
    let flags = input.word()?;
    check(flags & !RUNTIME_FLAG_ALL == 0)?;
    let max_hits_exceeded = flags & RUNTIME_FLAG_MAX_HITS_EXCEEDED != 0;
    let proxy_shape_dirty = flags & RUNTIME_FLAG_PROXY_SHAPE_DIRTY != 0;
    params.enhanced_internal_edge_removal =
        flags & RUNTIME_FLAG_ENHANCED_INTERNAL_EDGE_REMOVAL != 0;
    if flags & RUNTIME_FLAG_CUSTOM_KNOCKBACK != 0 {
        let kb = KnockbackSettings::read(&mut input)?;
        check(!kb.is_default())?;
        params.knockback = kb;
    }
    let cfg = Tuning::from_parts(static_cfg, params);
    let position = P::read(&mut input)?;
    let velocity = <Vec3 as Vector>::read(&mut input)?;
    let ground = match input.word()? {
        0 => GroundState::OnGround,
        1 => GroundState::OnSteepGround,
        2 => GroundState::NotSupported,
        3 => GroundState::InAir,
        _ => return Err(PhysicsError::InvalidParameter),
    };
    let profile = CharacterShapeId(input.word()?);
    let signature = input.take::<32>()?;
    check(digest_of(profile).is_some_and(|expected| expected == signature))?;
    let support = if matches!(ground, GroundState::OnGround | GroundState::OnSteepGround) {
        let contact = CharacterContact::<Vec3, P>::read(&mut input)?;
        check(
            !contact.is_sensor
                && contact.normal.dot(cfg.up) > 1e-3
                && contact.surface_normal.dot(cfg.up) > 1e-3
                && cfg.in_support_band(contact.separation),
        )?;
        Some(contact)
    } else {
        None
    };
    let departed = Surface::read_optional(&mut input)?;
    check(departed.is_none() || support.is_none())?;
    let count = input.word()? as usize;
    check(count <= MAX_ACTIVE_CONTACTS)?;
    let mut last_key = None;
    let mut solid_active = 0usize;
    for slot in active_buf[..count].iter_mut() {
        let contact = CharacterContact::<Vec3, P>::read(&mut input)?;
        let key = contact.identity_key();
        check(last_key.is_none_or(|prev| prev < key))?;
        last_key = Some(key);
        if !contact.is_sensor {
            solid_active += 1;
        }
        *slot = contact;
    }
    if let Some(contact) = support {
        if ground == GroundState::OnSteepGround {
            check(cfg.steep(contact.surface_normal))?;
        } else {
            check(!cfg.steep(contact.surface_normal) || solid_active >= 2)?;
        }
    }
    check(input.0.is_empty())?;
    let state = Runtime {
        position,
        velocity,
        ground,
        support,
        profile,
        departed,
        params,
        max_hits_exceeded,
        proxy_shape_dirty,
    };
    finite((state.velocity + state.carry()).is_finite())?;
    Ok((state, rotation.canonical_hemisphere(), count))
}

fn validate_rotation(q: Quat) -> Result<Quat> {
    finite(q.is_finite())?;
    check((q.dot(q) - 1.).abs() <= 1e-4)?;
    Ok(q.normalize().canonical_hemisphere())
}

fn rotation_distance(a: Quat, b: Quat) -> f32 {
    let rel = a.inv_mul(b).canonical_hemisphere();
    let sin_half = Vec3::new(rel.x, rel.y, rel.z).length();
    2. * atan2(sin_half, rel.w.abs())
}

/// Controller with authoritative 64-bit world positions and 32-bit local motion.
#[cfg(feature = "f64-world")]
pub type CharacterVirtual3dF64 = CharacterVirtual3d<baryx_3d::DVec3>;
/// Supporting contact in an f64 world.
#[cfg(feature = "f64-world")]
pub type CharacterContact3dF64 = CharacterContact3d<baryx_3d::DVec3>;

impl<P: WorldPos3> Clone for CharacterVirtual3d<P> {
    fn clone(&self) -> Self {
        let mut active_contacts = ActiveContacts::new();
        let (state, rotation) = if let Some(shared) = &self.shared {
            shared.load_full(&mut active_contacts.entries)
        } else {
            active_contacts
                .entries
                .clone_from(&self.active_contacts.entries);
            (self.state, self.rotation)
        };
        Self {
            static_cfg: self.static_cfg,
            filter: self.filter,
            back_face_mode: self.back_face_mode,
            proxy: self.proxy,
            proxy_shape: self.proxy_shape,
            peer_id: self.peer_id,
            config_digest: self.config_digest,
            state,
            rotation,
            active_contacts,
            profiles: self.profiles.clone(),
            extension_id: self.extension_id,
            shared: None,
            query_scratch: QueryScratch3d::default(),
            scratch: Scratch::default(),
        }
    }
}

impl<P: WorldPos3 + 'static> CharacterVirtual3d<P> {
    /// Creates a controller and registers its rollback extension in `world` under
    /// the caller's stable, world-unique `extension_id`.
    ///
    /// Snapshot capture/restore, floating-origin shifts, and `BARYXWLD` binary state
    /// round-trips automatically synchronize with this live handle.
    pub fn register(
        world: &mut World3dCore<P>,
        extension_id: u32,
        settings: CharacterSettings3d,
        position: P,
    ) -> Result<Self> {
        let mut controller = Self::new(settings, position)?.with_extension_id(extension_id);
        let shared = Arc::new(Shared3d::new(
            extension_id,
            controller.static_cfg,
            controller.config_digest,
            controller.state,
            controller.rotation,
            controller.active_contacts.as_slice(),
            &controller.profiles,
        )?);
        world.register_extension(Box::new(CharacterExtension3d(Arc::clone(&shared))))?;
        controller.shared = Some(shared);
        Ok(controller)
    }
}

impl<P: WorldPos3> CharacterVirtual3d<P> {
    /// Creates a controller with local Y aligned to the configured up direction.
    pub fn new(settings: CharacterSettings3d, position: P) -> Result<Self> {
        finite(Position::finite(position))?;
        let (static_cfg, dynamic_cfg) = settings.split_tuning()?;
        let rotation = align_up(dynamic_cfg.up);
        let filter = settings.filter;
        let back_face_mode = if settings.back_face_mode == BackFaceMode::IgnoreBackFaces
            || filter.back_face_mode == BackFaceMode::IgnoreBackFaces
        {
            BackFaceMode::IgnoreBackFaces
        } else {
            BackFaceMode::CollideWithBackFaces
        };
        let proxy = settings.enable_inner_body;
        let proxy_shape = settings.enable_inner_body_shape;
        let mut digest = CanonicalHasher::new("baryx.character.3d.v2");
        digest.word(size_of::<P>() as u32);
        static_cfg.write(&mut digest);
        digest.word(back_face_mode as u32);
        settings.write_filter(&mut digest);
        digest.wide(proxy.unwrap_or(BodyId::NULL).raw());
        digest.wide(proxy_shape.unwrap_or(ShapeId::NULL).raw());
        Ok(Self {
            static_cfg,
            filter,
            back_face_mode,
            proxy,
            proxy_shape,
            peer_id: None,
            config_digest: digest.finalize(),
            state: Runtime::new(position, dynamic_cfg),
            rotation,
            active_contacts: ActiveContacts::new(),
            profiles: vec![profile(settings.shape)?],
            extension_id: u32::from_le_bytes(*b"CH3D"),
            shared: None,
            query_scratch: QueryScratch3d::default(),
            scratch: Scratch::default(),
        })
    }

    fn live_state(&self) -> (Runtime<Vec3, P>, Quat) {
        if let Some(shared) = &self.shared {
            shared.load_header()
        } else {
            (self.state, self.rotation)
        }
    }

    fn sync_from_shared(&mut self) {
        if let Some(shared) = &self.shared {
            let (state, rotation) = shared.load_full(&mut self.active_contacts.entries);
            self.state = state;
            self.rotation = rotation;
        }
    }

    fn publish_shared(&self) {
        if let Some(shared) = &self.shared {
            shared.store(self.state, self.rotation, self.active_contacts.as_slice());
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
            shared.load_header_locked().2
        } else {
            self.active_contacts.entries.len()
        }
    }

    fn live_active_contact(&self, index: usize) -> Option<CharacterContact3d<P>> {
        if let Some(shared) = &self.shared {
            let _guard = shared.lock.lock();
            let count = shared.load_header_locked().2;
            (index < count).then(|| shared.load_active_contact_locked(index))
        } else {
            self.active_contacts.entries.get(index).copied()
        }
    }

    fn copy_live_active_contacts(&self, out: &mut Vec<CharacterContact3d<P>>) {
        if let Some(shared) = &self.shared {
            let _ = shared.load_full(out);
        } else {
            out.clear();
            out.extend_from_slice(self.active_contacts.as_slice());
        }
    }

    fn live_has_collided_with(&self, body: BodyId) -> bool {
        if let Some(shared) = &self.shared {
            let _guard = shared.lock.lock();
            let count = shared.load_header_locked().2;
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
            let count = shared.load_header_locked().2;
            (0..count).any(|i| shared.load_active_contact_locked(i).peer == Some(peer_id))
        } else {
            self.active_contacts
                .entries
                .iter()
                .any(|c| c.peer == Some(peer_id))
        }
    }

    fn live_can_walk_stairs(&self, displacement: Vec3) -> bool {
        if let Some(shared) = &self.shared {
            let _guard = shared.lock.lock();
            let (state, _, count) = shared.load_header_locked();
            let cfg = state.tuning(self.static_cfg);
            let mut buf = [CharacterContact {
                body: BodyId::NULL,
                shape: ShapeId::NULL,
                peer: None,
                subshape: 0,
                material: 0,
                position: P::default(),
                normal: Vec3::ZERO,
                surface_normal: Vec3::ZERO,
                velocity: Vec3::ZERO,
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

    controller_accessors!(P, Vec3, Shape3d, Quat, CharacterContact3d<P>, false);

    /// Builds a read-only peer snapshot for character-vs-character collision with other controllers.
    pub fn as_peer(&self, id: u64) -> CharacterPeer3d<'_, P> {
        let (state, rotation) = self.live_state();
        let shape_pos = state
            .position
            .shifted(rotation.rotate(state.params.shape_offset));
        CharacterPeer3d {
            id,
            shape: &self.profiles[state.profile.0 as usize].shape,
            position: shape_pos,
            rotation,
            linear_velocity: (state.velocity + state.carry()).flush_subnormal(),
            padding: self.static_cfg.padding,
            mass: state.params.mass,
        }
    }

    /// Subtracts a world-precision delta from the character, cached support, and active contacts atomically.
    pub fn shift_origin(&mut self, delta: P) -> Result {
        self.on_shift_origin_3d(delta.to_dvec3())
    }

    fn validate_proxy(&self, query: &QueryView3d<'_, P>) -> Result {
        if let Some(body) = self.proxy {
            let kind = query.body_type(body).ok_or(PhysicsError::InvalidHandle)?;
            check(kind == BodyType::Kinematic && query.is_body_enabled(body) == Some(true))?;
        }
        if let Some(shape) = self.proxy_shape
            && query.shape(shape).is_none()
        {
            return Err(PhysicsError::InvalidHandle);
        }
        Ok(())
    }

    fn proxy_pose_for(state: Runtime<Vec3, P>, rotation: Quat) -> (P, Quat) {
        let pos = if state.params.shape_offset == Vec3::ZERO {
            state.position
        } else {
            state
                .position
                .shifted(rotation.rotate(state.params.shape_offset))
        };
        (pos, rotation)
    }

    fn emit_proxy_sync(
        &mut self,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
        sync_shape: bool,
    ) -> Result {
        let Some(proxy) = self.proxy else {
            return Ok(());
        };
        let (pos, rot) = Self::proxy_pose_for(self.state, self.rotation);
        // Always emit Pose (not Target!) so teleports never blast dynamic bodies and
        // max_strength == 0 is never bypassed by infinite-mass kinematic velocity (P0-7).
        commands.push(proxy, BodyWrite3d::Pose(pos, rot));
        if sync_shape && self.state.proxy_shape_dirty {
            let target_shape_id = if let Some(sid) = self.proxy_shape {
                Some(sid)
            } else {
                // Probe whether the proxy currently has an attached primary fixture without failing
                // when callers use a fixture-less proxy body.
                self.probe_proxy_shape(query, proxy)?
            };
            if let Some(sid) = target_shape_id {
                let shape = self.profiles[self.state.profile.0 as usize].shape.clone();
                commands.push(
                    proxy,
                    BodyWrite3d::SetShape {
                        shape_id: Some(sid),
                        shape,
                    },
                );
            }
            self.state.proxy_shape_dirty = false;
            self.publish_shared();
        }
        Ok(())
    }

    fn probe_proxy_shape(
        &mut self,
        query: &QueryView3d<'_, P>,
        proxy: BodyId,
    ) -> Result<Option<ShapeId>> {
        let Some(tf) = query.body_transform(proxy) else {
            return Ok(None);
        };
        let filter = QueryFilter3d {
            body_types: 1 << (BodyType::Kinematic as u8),
            sensor_mode: SensorMode::Exclude,
            ..QueryFilter3d::ALL
        };
        let probe_shape = &self.profiles[self.state.profile.0 as usize].shape;
        query.collide_shape_with_collector(
            probe_shape,
            tf,
            0.01,
            filter,
            &mut self.query_scratch.collector,
            &mut self.query_scratch.hits,
        )?;
        Ok(self
            .query_scratch
            .hits
            .iter()
            .find(|hit| hit.body == proxy)
            .map(|hit| hit.shape))
    }

    /// Queues the current pose (`BodyWrite3d::Pose`) and any pending shape change (`BodyWrite3d::SetShape`)
    /// after manual stairs, floor snap, teleport, or shape changes. Without an inner body this is a no-op.
    pub fn sync_inner_body(
        &mut self,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result {
        self.validate_proxy(query)?;
        self.sync_from_shared();
        self.emit_proxy_sync(query, commands, true)
    }

    /// Refreshes the cached support velocity using the platform's instantaneous velocity plus conveyor tangent speed.
    pub fn update_ground_velocity(&mut self, query: &QueryView3d<'_, P>) -> Result {
        self.sync_from_shared();
        motion::refresh_velocity(&mut self.state, |contact| {
            if contact.peer.is_some() {
                return Ok(Some(contact.velocity));
            }
            if query.is_body_enabled(contact.body) == Some(true) {
                let base = query.try_velocity_at_point(contact.body, contact.position)?;
                let conv = conveyor_velocity_3d(query, contact);
                Ok(Some((base + conv).flush_subnormal()))
            } else {
                Ok(None)
            }
        })?;
        self.publish_shared();
        Ok(())
    }

    /// Refreshes the cached support velocity matching `step()`'s exact carrier chord at the character origin
    /// (for target-driven or rotating platforms) plus conveyor tangent speed (`P1-3`).
    pub fn update_ground_velocity_for_step(
        &mut self,
        query: &QueryView3d<'_, P>,
        dt: f32,
    ) -> Result {
        finite(dt.is_finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        self.sync_from_shared();
        let position = self.state.position;
        motion::refresh_velocity(&mut self.state, |contact| {
            if contact.peer.is_some() {
                return Ok(Some(contact.velocity));
            }
            if query.is_body_enabled(contact.body) != Some(true) {
                return Ok(None);
            }
            let conv = conveyor_velocity_3d(query, contact);
            match query.body_type(contact.body) {
                Some(BodyType::Kinematic) => {
                    let start = query
                        .body_transform(contact.body)
                        .ok_or(PhysicsError::InvalidHandle)?;
                    let end = query.predicted_step_pose(contact.body, dt)?;
                    let motion = StepMotion::new(start.p, end.p, start.q, end.q);
                    let chord = motion.displacement(position, 1.) * (1. / dt);
                    Ok(Some((chord + conv).flush_subnormal()))
                }
                Some(BodyType::Dynamic) => {
                    let view = VelView3d { query, peers: &[] };
                    let base = if let Some(motion) = view.dynamic_motion(contact.body, dt) {
                        motion.displacement(position, 1.) * (1. / dt)
                    } else {
                        query
                            .velocity_at_point(contact.body, position)
                            .ok_or(PhysicsError::NonFinite)?
                    };
                    Ok(Some((base + conv).flush_subnormal()))
                }
                Some(BodyType::Static) => Ok(Some(conv.flush_subnormal())),
                None => Ok(None),
            }
        })?;
        self.publish_shared();
        Ok(())
    }

    /// Re-queries active contacts and ground support at the current pose without moving (`P1-7`).
    /// Call immediately after `set_position` or a teleporting `reconcile_state` to re-ground before `update`.
    pub fn refresh_contacts(&mut self, query: &QueryView3d<'_, P>) -> Result {
        self.refresh_contacts_with(query, &[], &mut DefaultContactListener)
    }

    /// Re-queries active contacts and ground support with optional peer characters and contact listener.
    pub fn refresh_contacts_with(
        &mut self,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
    ) -> Result {
        self.validate_proxy(query)?;
        validate_peers_3d(peers)?;
        self.sync_from_shared();
        let cfg = self.state.tuning(self.static_cfg);
        let shape = &self.profiles[self.state.profile.0 as usize].shape;
        let mut scene = self.query_scratch.bind(
            query,
            shape,
            self.rotation,
            cfg.shape_offset,
            self.filter,
            self.back_face_mode,
            cfg.enhanced_internal_edge_removal,
            self.proxy,
            peers,
            self.peer_id,
        );
        motion::refresh_contacts(
            cfg,
            &mut self.state,
            &mut self.active_contacts,
            &mut scene,
            listener,
            &mut self.scratch,
        )?;
        self.publish_shared();
        Ok(())
    }

    /// Runs recovery, swept sliding, ground selection and pushing without stair or floor assists.
    pub fn update(
        &mut self,
        dt: f32,
        gravity: Vec3,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result {
        self.extended_update(
            dt,
            gravity,
            UpdateSettings {
                walk_stairs: false,
                stick_to_floor: false,
            },
            query,
            commands,
        )
    }

    /// Runs recovery, sliding and pushing with optional peer characters and a contact listener.
    #[allow(clippy::too_many_arguments)]
    pub fn update_with(
        &mut self,
        dt: f32,
        gravity: Vec3,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result {
        self.extended_update_with(
            dt,
            gravity,
            UpdateSettings {
                walk_stairs: false,
                stick_to_floor: false,
            },
            query,
            peers,
            listener,
            commands,
        )
    }

    /// Runs one fixed-duration motion tick and appends ordered `ImpulseAtPoint` pushes and proxy `Pose`.
    /// Pass a finite positive duration and external gravity for airborne and steep-slope motion.
    pub fn extended_update(
        &mut self,
        dt: f32,
        gravity: Vec3,
        settings: CharacterUpdateSettings3d,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result {
        self.extended_update_with(
            dt,
            gravity,
            settings,
            query,
            &[],
            &mut DefaultContactListener,
            commands,
        )
    }

    /// Runs one fixed-duration motion tick with character-vs-character peers and a contact listener.
    #[allow(clippy::too_many_arguments)]
    pub fn extended_update_with(
        &mut self,
        dt: f32,
        gravity: Vec3,
        settings: CharacterUpdateSettings3d,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result {
        finite(dt.is_finite() && gravity.is_finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        self.validate_proxy(query)?;
        validate_peers_3d(peers)?;
        self.sync_from_shared();
        let cfg = self.state.tuning(self.static_cfg);
        let shape = &self.profiles[self.state.profile.0 as usize].shape;
        let mut scene = self.query_scratch.bind(
            query,
            shape,
            self.rotation,
            cfg.shape_offset,
            self.filter,
            self.back_face_mode,
            cfg.enhanced_internal_edge_removal,
            self.proxy,
            peers,
            self.peer_id,
        );
        let state = motion::step(
            cfg,
            self.state,
            &mut self.active_contacts,
            dt,
            gravity,
            settings,
            &mut scene,
            listener,
            &mut self.scratch,
        )?;
        let rotation = scene.rotation;
        for push in &self.scratch.pushes {
            commands.push(
                push.body,
                BodyWrite3d::ImpulseAtPoint {
                    impulse: push.impulse,
                    point: push.point,
                },
            );
        }
        self.rotation = rotation;
        self.state = state;
        self.emit_proxy_sync(query, commands, true)?;
        self.publish_shared();
        Ok(())
    }

    /// Tries a swept stair transition from the current pose. Returns false if blocked or climb gain is zero.
    /// After success, call [Self::sync_inner_body] if using a proxy.
    pub fn walk_stairs(&mut self, displacement: Vec3, query: &QueryView3d<'_, P>) -> Result<bool> {
        self.walk_stairs_with(displacement, query, &[], &mut DefaultContactListener)
    }
    /// Applies the same peer filtering and contact listener as an extended update.
    pub fn walk_stairs_with(
        &mut self,
        displacement: Vec3,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
    ) -> Result<bool> {
        self.validate_proxy(query)?;
        validate_peers_3d(peers)?;
        finite(displacement.length_squared().is_finite())?;
        self.sync_from_shared();
        let cfg = self.state.tuning(self.static_cfg);
        if !motion::stair_preconditions(cfg, self.state, displacement) {
            return Ok(false);
        }
        let mut scene = self.query_scratch.bind(
            query,
            &self.profiles[self.state.profile.0 as usize].shape,
            self.rotation,
            cfg.shape_offset,
            self.filter,
            self.back_face_mode,
            cfg.enhanced_internal_edge_removal,
            self.proxy,
            peers,
            self.peer_id,
        );

        let Some((position, contact)) = motion::stairs(
            cfg,
            self.state.position,
            displacement,
            &mut scene,
            listener,
            &mut self.scratch,
        )?
        else {
            return Ok(false);
        };
        let mut state = self.state;
        state.position = position;
        motion::install_ground(
            cfg,
            &mut state,
            &mut self.active_contacts,
            contact,
            &scene,
            listener,
        )?;
        self.state = state;
        self.publish_shared();
        Ok(true)
    }

    /// Tries a downward support sweep, preserving world-space velocity and active jumps.
    /// After success, call [Self::sync_inner_body] if using a proxy.
    pub fn stick_to_floor(&mut self, query: &QueryView3d<'_, P>) -> Result<bool> {
        self.stick_to_floor_with(query, &[], &mut DefaultContactListener)
    }
    /// Applies the same peer filtering and contact listener as an extended update.
    pub fn stick_to_floor_with(
        &mut self,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
    ) -> Result<bool> {
        self.validate_proxy(query)?;
        validate_peers_3d(peers)?;
        self.sync_from_shared();
        let cfg = self.state.tuning(self.static_cfg);
        let mut scene = self.query_scratch.bind(
            query,
            &self.profiles[self.state.profile.0 as usize].shape,
            self.rotation,
            cfg.shape_offset,
            self.filter,
            self.back_face_mode,
            cfg.enhanced_internal_edge_removal,
            self.proxy,
            peers,
            self.peer_id,
        );

        let snapped = motion::stick_to_floor(
            cfg,
            &mut self.state,
            &mut self.active_contacts,
            &mut scene,
            listener,
        )?;
        if snapped {
            self.publish_shared();
        }
        Ok(snapped)
    }

    /// Tries a registered shape at the same foot height using `collision_tolerance` as max penetration depth.
    /// A blocked swap changes no state. After success, call [Self::sync_inner_body] if using a proxy.
    pub fn set_shape(&mut self, id: CharacterShapeId, query: &QueryView3d<'_, P>) -> Result<bool> {
        self.set_shape_with_tolerance(id, self.static_cfg.tolerance, None, query)
    }

    /// Tries a registered shape at the same foot height allowing up to `max_penetration_depth`
    /// overlap and optional `dt` for predicted moving-platform velocity refresh (`P1-7`).
    pub fn set_shape_with_tolerance(
        &mut self,
        id: CharacterShapeId,
        max_penetration_depth: f32,
        dt: Option<f32>,
        query: &QueryView3d<'_, P>,
    ) -> Result<bool> {
        self.set_shape_with_listener(
            id,
            max_penetration_depth,
            dt,
            query,
            &[],
            &mut DefaultContactListener,
        )
    }
    /// Applies the same peer filtering and contact listener as an extended update.
    pub fn set_shape_with_listener(
        &mut self,
        id: CharacterShapeId,
        max_penetration_depth: f32,
        dt: Option<f32>,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
    ) -> Result<bool> {
        self.validate_proxy(query)?;
        validate_peers_3d(peers)?;
        if let Some(dt) = dt {
            finite(dt.is_finite())?;
            check((1e-8..=1e3).contains(&dt))?;
        }
        self.sync_from_shared();
        let cfg = self.state.tuning(self.static_cfg);
        let shape = &self
            .profiles
            .get(id.0 as usize)
            .ok_or(PhysicsError::InvalidHandle)?
            .shape;
        let current_shape = &self.profiles[self.state.profile.0 as usize].shape;
        let foot = |shape: &Shape3d| bottom(shape, self.rotation, cfg.up);
        let position = self
            .state
            .position
            .shifted(cfg.up * (foot(current_shape) - foot(shape)));
        let mut scene = self.query_scratch.bind(
            query,
            shape,
            self.rotation,
            cfg.shape_offset,
            self.filter,
            self.back_face_mode,
            cfg.enhanced_internal_edge_removal,
            self.proxy,
            peers,
            self.peer_id,
        );
        let candidate = Runtime {
            position,
            profile: id,
            proxy_shape_dirty: self.state.proxy_shape_dirty || id != self.state.profile,
            ..self.state
        };

        let Some(state) = motion::swap_shape(
            cfg,
            candidate,
            Some(&mut self.active_contacts),
            max_penetration_depth,
            dt,
            &mut scene,
            listener,
            &mut self.scratch,
        )?
        else {
            return Ok(false);
        };
        self.state = state;
        self.publish_shared();
        Ok(true)
    }

    /// Tries a registered shape and immediately queues inner-body `Pose` + `SetShape` commands on success.
    pub fn set_shape_with_commands(
        &mut self,
        id: CharacterShapeId,
        max_penetration_depth: f32,
        dt: Option<f32>,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result<bool> {
        let swapped = self.set_shape_with_tolerance(id, max_penetration_depth, dt, query)?;
        if swapped {
            self.emit_proxy_sync(query, commands, true)?;
        }
        Ok(swapped)
    }

    /// Attempts to switch to registered shape `id`, preserving foot height along `up`.
    ///
    /// If the centered pose is blocked beyond `max_penetration_depth`, deterministically searches
    /// bounded lateral and vertical clearance offsets within `max_offset` meters (verifying
    /// collision-free reachability so stance transitions never tunnel through thin walls) and
    /// commits the nearest valid pose. Returns `Ok(Some(applied_offset))` on success (`Vec3::ZERO`
    /// when centered succeeded), or `Ok(None)` without mutating state if no valid pose exists
    /// (for example, inside a low tunnel).
    pub fn try_switch_shape_with_offset(
        &mut self,
        id: CharacterShapeId,
        max_offset: f32,
        max_penetration_depth: f32,
        query: &QueryView3d<'_, P>,
    ) -> Result<Option<Vec3>> {
        finite(max_offset.is_finite() && max_penetration_depth.is_finite())?;
        check(max_offset >= 0.0 && max_penetration_depth >= 0.0)?;
        self.validate_proxy(query)?;
        self.sync_from_shared();
        let cfg = self.state.tuning(self.static_cfg);
        let target_shape = &self
            .profiles
            .get(id.0 as usize)
            .ok_or(PhysicsError::InvalidHandle)?
            .shape;
        let current_id = self.state.profile;
        let current_shape = &self.profiles[current_id.0 as usize].shape;
        let foot = |shape: &Shape3d| bottom(shape, self.rotation, cfg.up);
        let foot_delta = (cfg.up * (foot(current_shape) - foot(target_shape))).flush_subnormal();
        let center_shift = self
            .rotation
            .rotate(shape_center_local_3d(target_shape) - shape_center_local_3d(current_shape))
            .flush_subnormal();
        let orig_pos = self.state.position;
        let base_pos = orig_pos.shifted(foot_delta);
        let mut listener = DefaultContactListener;
        let centered_disp = (foot_delta + center_shift).flush_subnormal();
        let centered_reachable = motion::can_reach_shape_switch(
            cfg,
            orig_pos,
            base_pos,
            centered_disp,
            |use_target, start, delta| {
                let sweep_shape = if use_target {
                    target_shape
                } else {
                    current_shape
                };
                let mut sweep_scene = self.query_scratch.bind(
                    query,
                    sweep_shape,
                    self.rotation,
                    cfg.shape_offset,
                    self.filter,
                    self.back_face_mode,
                    cfg.enhanced_internal_edge_removal,
                    self.proxy,
                    &[],
                    self.peer_id,
                );
                motion::can_reach_offset(cfg, start, delta, &mut sweep_scene)
            },
        )?;
        let centered_candidate = Runtime {
            position: base_pos,
            profile: id,
            proxy_shape_dirty: self.state.proxy_shape_dirty || id != current_id,
            ..self.state
        };
        {
            let mut scene = self.query_scratch.bind(
                query,
                target_shape,
                self.rotation,
                cfg.shape_offset,
                self.filter,
                self.back_face_mode,
                cfg.enhanced_internal_edge_removal,
                self.proxy,
                &[],
                self.peer_id,
            );
            let centered_fit = motion::swap_shape(
                cfg,
                centered_candidate,
                centered_reachable.then_some(&mut self.active_contacts),
                max_penetration_depth,
                None,
                &mut scene,
                &mut listener,
                &mut self.scratch,
            )?;
            if centered_reachable && let Some(state) = centered_fit {
                self.state = state;
                self.publish_shared();
                return Ok(Some(Vec3::ZERO));
            }
        }
        if max_offset <= cfg.tolerance * 0.5 {
            return Ok(None);
        }
        let mut offsets = [Vec3::ZERO; 64];
        let count = motion::generate_clearance_offsets(
            cfg,
            self.rotation,
            max_offset,
            &self.scratch.reduced,
            &mut offsets,
        );
        for &offset in &offsets[..count] {
            let cand_pos = base_pos.shifted(offset);
            let total_disp = (foot_delta + offset + center_shift).flush_subnormal();
            let reachable = motion::can_reach_shape_switch(
                cfg,
                orig_pos,
                cand_pos,
                total_disp,
                |use_target, start, delta| {
                    let sweep_shape = if use_target {
                        target_shape
                    } else {
                        current_shape
                    };
                    let mut sweep_scene = self.query_scratch.bind(
                        query,
                        sweep_shape,
                        self.rotation,
                        cfg.shape_offset,
                        self.filter,
                        self.back_face_mode,
                        cfg.enhanced_internal_edge_removal,
                        self.proxy,
                        &[],
                        self.peer_id,
                    );
                    motion::can_reach_offset(cfg, start, delta, &mut sweep_scene)
                },
            )?;
            if !reachable {
                continue;
            }
            let candidate = Runtime {
                position: cand_pos,
                profile: id,
                proxy_shape_dirty: self.state.proxy_shape_dirty || id != current_id,
                ..self.state
            };
            let mut target_scene = self.query_scratch.bind(
                query,
                target_shape,
                self.rotation,
                cfg.shape_offset,
                self.filter,
                self.back_face_mode,
                cfg.enhanced_internal_edge_removal,
                self.proxy,
                &[],
                self.peer_id,
            );
            if let Some(state) = motion::swap_shape(
                cfg,
                candidate,
                Some(&mut self.active_contacts),
                max_penetration_depth,
                None,
                &mut target_scene,
                &mut listener,
                &mut self.scratch,
            )? {
                self.state = state;
                self.publish_shared();
                return Ok(Some(offset));
            }
        }
        Ok(None)
    }

    /// Deterministic 4-stage ledge / mantle probe: sweeps forward wall, probes downward past the
    /// lip for a walkable top surface, validates overhead ceiling and standing capsule fit, and
    /// returns exact climbable ledge geometry without mutating character state.
    pub fn probe_ledge(
        &mut self,
        forward: Vec3,
        settings: LedgeProbeSettings,
        query: &QueryView3d<'_, P>,
    ) -> Result<Option<LedgeHit3d<P>>> {
        self.validate_proxy(query)?;
        self.sync_from_shared();
        let cfg = self.state.tuning(self.static_cfg);
        let shape = &self.profiles[self.state.profile.0 as usize].shape;
        let mut scene = self.query_scratch.bind(
            query,
            shape,
            self.rotation,
            cfg.shape_offset,
            self.filter,
            self.back_face_mode,
            cfg.enhanced_internal_edge_removal,
            self.proxy,
            &[],
            self.peer_id,
        );
        motion::probe_ledge(
            cfg,
            self.state,
            forward,
            settings,
            &mut scene,
            &mut self.scratch,
        )
    }

    /// Samples the character's current submersion fraction, swimming status, head submersion,
    /// and fluid velocity against a [`BuoyancySurface3d`] without modifying velocity.
    pub fn sample_swimming_state(
        &self,
        surface: &BuoyancySurface3d<P>,
        settings: SwimmingSettings,
    ) -> Result<SwimmingState3d> {
        surface.validate()?;
        let settings = settings.validate()?;
        let (state, rotation) = self.live_state();
        let shape = &self.profiles[state.profile.0 as usize].shape;
        let rel_tf = Transform3 {
            p: rotation.rotate(state.params.shape_offset),
            q: rotation,
        };
        let sub = baryx_geom3d::submerged_volume_relative_3d(
            shape,
            state.position.to_dvec3(),
            rel_tf,
            surface.surface_point.to_dvec3(),
            surface.surface_normal,
        )?;
        let head_submerged = head_submerged_3d(
            shape,
            state.position,
            rotation,
            state.params.shape_offset,
            state.params.up,
            surface,
            settings.head_height_fraction,
        );
        let frac = sub.submerged_fraction;
        Ok(SwimmingState {
            submerged_fraction: frac,
            is_swimming: frac >= settings.swim_submersion_threshold,
            head_submerged,
            fluid_velocity: if frac > 0.0 {
                surface.fluid_velocity
            } else {
                Vec3::ZERO
            },
        })
    }

    /// Integrates deterministic Archimedes buoyancy acceleration, passive implicit linear +
    /// quadratic water drag, and fluid current drift against a [`BuoyancySurface3d`].
    ///
    /// Call before [`Self::extended_update`] on each fixed tick. Equilibrium depth satisfies
    /// `submerged_fraction == body_density / fluid_density` (where `body_density` defaults to
    /// `mass / active_shape_volume`).
    pub fn apply_buoyancy(
        &mut self,
        dt: f32,
        gravity: Vec3,
        surface: &BuoyancySurface3d<P>,
        settings: SwimmingSettings,
    ) -> Result<SwimmingState3d> {
        finite(dt.is_finite() && gravity.is_finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        surface.validate()?;
        let settings = settings.validate()?;
        self.sync_from_shared();
        let shape = &self.profiles[self.state.profile.0 as usize].shape;
        let rotation = self.rotation;
        let rel_tf = Transform3 {
            p: rotation.rotate(self.state.params.shape_offset),
            q: rotation,
        };
        let sub = baryx_geom3d::submerged_volume_relative_3d(
            shape,
            self.state.position.to_dvec3(),
            rel_tf,
            surface.surface_point.to_dvec3(),
            surface.surface_normal,
        )?;
        let head_submerged = head_submerged_3d(
            shape,
            self.state.position,
            rotation,
            self.state.params.shape_offset,
            self.state.params.up,
            surface,
            settings.head_height_fraction,
        );
        let frac = sub.submerged_fraction;
        let swim_state = SwimmingState {
            submerged_fraction: frac,
            is_swimming: frac >= settings.swim_submersion_threshold,
            head_submerged,
            fluid_velocity: if frac > 0.0 {
                surface.fluid_velocity
            } else {
                Vec3::ZERO
            },
        };
        if frac <= 0.0 {
            return Ok(swim_state);
        }
        let ratio = if let Some(rho_body) = settings.body_density {
            (f64::from(surface.fluid_density) / f64::from(rho_body)) * f64::from(frac)
        } else if sub.total_volume > 0.0 {
            (sub.submerged_volume * f64::from(surface.fluid_density))
                / f64::from(self.state.params.mass)
        } else {
            0.0
        };
        let upthrust_scale =
            (ratio * f64::from(surface.buoyancy_scale) * f64::from(settings.buoyancy_scale)) as f32;
        finite(upthrust_scale.is_finite())?;
        let a_buoy = (-gravity * upthrust_scale).flush_subnormal();
        let carry = self.state.carry();
        let v_world = (self.state.velocity + carry).flush_subnormal();
        let v_rel = (v_world - surface.fluid_velocity).flush_subnormal();
        let k_lin = (settings.linear_drag + surface.linear_drag) * frac;
        let k_quad = settings.quadratic_drag * v_rel.length() * frac;
        let alpha = (k_lin + k_quad) * dt;
        finite(alpha.is_finite())?;
        let v_rel_damped = (v_rel * (1.0 / (1.0 + alpha))).flush_subnormal();
        let v_next_world = (surface.fluid_velocity + v_rel_damped + a_buoy * dt).flush_subnormal();
        let mut relative = (v_next_world - carry).flush_subnormal();
        finite(v_next_world.is_finite() && relative.is_finite())?;
        let up = self.state.params.up;
        if self.state.ground == GroundState::OnGround && up != Vec3::ZERO {
            let prev_rel_up = self.state.velocity.dot(up);
            let free_rel_up = (v_next_world + gravity * dt - carry).dot(up);
            if prev_rel_up <= 1.0e-4 && free_rel_up <= 1.0e-6 {
                let cap_up = min_f32(prev_rel_up, 0.0);
                let excess = relative.dot(up) - cap_up;
                if excess > 0.0 {
                    relative = (relative - up * excess).flush_subnormal();
                }
            }
        }
        self.state.velocity = relative;
        self.publish_shared();
        Ok(swim_state)
    }

    /// Clearance-checked rotation update rejecting orientations that penetrate beyond `max_penetration_depth`.
    pub fn set_rotation_checked(
        &mut self,
        rotation: Quat,
        max_penetration_depth: f32,
        query: &QueryView3d<'_, P>,
    ) -> Result<bool> {
        let rotation = validate_rotation(rotation)?;
        finite(max_penetration_depth.is_finite())?;
        check(max_penetration_depth >= 0.)?;
        self.validate_proxy(query)?;
        self.sync_from_shared();
        let cfg = self.state.tuning(self.static_cfg);
        let shape = &self.profiles[self.state.profile.0 as usize].shape;
        let mut scene = self.query_scratch.bind(
            query,
            shape,
            rotation,
            cfg.shape_offset,
            self.filter,
            self.back_face_mode,
            cfg.enhanced_internal_edge_removal,
            self.proxy,
            &[],
            self.peer_id,
        );
        let mut listener = DefaultContactListener;
        let Some(state) = motion::swap_shape(
            cfg,
            self.state,
            Some(&mut self.active_contacts),
            max_penetration_depth,
            None,
            &mut scene,
            &mut listener,
            &mut self.scratch,
        )?
        else {
            return Ok(false);
        };
        self.rotation = rotation;
        self.state = state;
        self.publish_shared();
        Ok(true)
    }

    fn reset_support(&mut self) {
        self.state.detach();
        self.state.departed = None;
        self.state.max_hits_exceeded = false;
        self.active_contacts.clear();
    }

    fn write_state(&self, out: &mut impl Write) {
        if let Some(shared) = &self.shared {
            shared.write_state(out);
            return;
        }
        encode_state_3d(
            out,
            self.config_digest,
            self.state,
            self.rotation,
            self.active_contacts.as_slice(),
            |id| self.profiles[id.0 as usize].digest,
        );
    }

    fn read_state(&mut self, bytes: &[u8]) -> Result {
        if let Some(shared) = &self.shared {
            let (state, rotation) = shared.read_state(bytes, &mut self.active_contacts.entries)?;
            self.state = state;
            self.rotation = rotation;
            return Ok(());
        }
        let (state, rotation) = parse_state_3d(
            bytes,
            self.config_digest,
            self.static_cfg,
            |id| self.profiles.get(id.0 as usize).map(|entry| entry.digest),
            &mut self.active_contacts.entries,
        )?;
        self.state = state;
        self.rotation = rotation;
        Ok(())
    }
}

impl<P: WorldPos3> WorldExtension for CharacterVirtual3d<P> {
    extension_payload!();

    fn on_shift_origin_3d(&mut self, delta: DVec3) -> Result {
        if let Some(shared) = &self.shared {
            shared.on_shift_origin_3d(delta)?;
            self.sync_from_shared();
            return Ok(());
        }
        finite(delta.is_finite())?;
        let mut next = self.state;
        next.rebase(|p| P::from_dvec3(p.to_dvec3() - delta))?;
        self.active_contacts
            .rebase(|p| P::from_dvec3(p.to_dvec3() - delta))?;
        self.state = next;
        Ok(())
    }
}

fn validate_peers_3d<P: WorldPos3>(peers: &[CharacterPeer3d<'_, P>]) -> Result {
    let mut prev_id: Option<u64> = None;
    for peer in peers {
        if let Some(prev) = prev_id {
            if peer.id == prev {
                return Err(PhysicsError::DuplicateOrderKey);
            }
            check(peer.id > prev)?;
        }
        prev_id = Some(peer.id);
        finite(
            Position::finite(peer.position)
                && peer.rotation.is_finite()
                && peer.linear_velocity.is_finite()
                && peer.padding.is_finite()
                && peer.mass.is_finite(),
        )?;
        check(
            (peer.rotation.dot(peer.rotation) - 1.).abs() <= 1e-4
                && peer.padding >= 0.
                && peer.mass > 0.
                && !peer.shape.is_concave(),
        )?;
        peer.shape.validate()?;
    }
    Ok(())
}

fn align_up(up: Vec3) -> Quat {
    let axis = Vec3::Y.cross(up);
    let length = axis.length();
    if length > 1e-8 {
        Quat::from_axis_angle(axis * (1. / length), atan2(length, up.y))
            .normalize()
            .canonical_hemisphere()
    } else if up.y < 0. {
        Quat::from_xyzw(1., 0., 0., 0.)
    } else {
        Quat::IDENTITY
    }
}

fn bottom(shape: &Shape3d, rotation: Quat, up: Vec3) -> f32 {
    shape
        .compute_aabb(Transform3 {
            p: Vec3::ZERO,
            q: align_up(up).inv_mul(rotation).normalize(),
        })
        .min
        .y
}

fn shape_center_local_3d(shape: &Shape3d) -> Vec3 {
    let aabb = shape.compute_aabb(Transform3::default());
    ((aabb.min + aabb.max) * 0.5).flush_subnormal()
}

fn head_submerged_3d<P: WorldPos3>(
    shape: &Shape3d,
    position: P,
    rotation: Quat,
    shape_offset: Vec3,
    up: Vec3,
    surface: &BuoyancySurface3d<P>,
    head_height_fraction: f32,
) -> bool {
    let up_frame = align_up(up);
    let local_q = up_frame.inv_mul(rotation).normalize();
    let aabb = shape.compute_aabb(Transform3 {
        p: Vec3::ZERO,
        q: local_q,
    });
    let local_head = Vec3::new(
        (aabb.min.x + aabb.max.x) * 0.5,
        aabb.min.y + (aabb.max.y - aabb.min.y) * head_height_fraction,
        (aabb.min.z + aabb.max.z) * 0.5,
    );
    let head_offset =
        (rotation.rotate(shape_offset) + up_frame.rotate(local_head)).flush_subnormal();
    let head_pos = position.to_dvec3();
    let surf_pt = surface.surface_point.to_dvec3();
    let rel_head = DVec3::new(
        (head_pos.x - surf_pt.x) + f64::from(head_offset.x),
        (head_pos.y - surf_pt.y) + f64::from(head_offset.y),
        (head_pos.z - surf_pt.z) + f64::from(head_offset.z),
    );
    let n = surface.surface_normal;
    rel_head.x * f64::from(n.x) + rel_head.y * f64::from(n.y) + rel_head.z * f64::from(n.z) <= 0.0
}

fn horiz_extent_3d(shape: &Shape3d, rotation: Quat, up: Vec3) -> f32 {
    let aabb = shape.compute_aabb(Transform3 {
        p: Vec3::ZERO,
        q: align_up(up).inv_mul(rotation).normalize(),
    });
    max_f32(aabb.max.x - aabb.min.x, aabb.max.z - aabb.min.z) * 0.5
}

fn mid_up(shape: &Shape3d, rotation: Quat, up: Vec3) -> f32 {
    let aabb = shape.compute_aabb(Transform3 {
        p: Vec3::ZERO,
        q: align_up(up).inv_mul(rotation).normalize(),
    });
    (aabb.min.y + aabb.max.y) * 0.5
}

fn shape_radius_3d(shape: &Shape3d) -> f32 {
    match shape.baked() {
        Shape3d::Sphere(s) => s.radius,
        Shape3d::Capsule(c) => c.radius + (c.b - c.a).length() * 0.5,
        Shape3d::TaperedCapsule(c) => max_f32(c.radius_a, c.radius_b) + (c.b - c.a).length() * 0.5,
        _ => {
            let aabb = shape.compute_aabb(Transform3::default());
            (aabb.max - aabb.min).length() * 0.5
        }
    }
}

fn inflate_shape_3d(shape: &Shape3d, extra: f32) -> Option<Shape3d> {
    match shape.baked() {
        Shape3d::Sphere(s) => Some(Shape3d::Sphere(Sphere3d {
            center: s.center,
            radius: s.radius + extra,
        })),
        Shape3d::Capsule(c) => Some(Shape3d::Capsule(Capsule3d {
            a: c.a,
            b: c.b,
            radius: c.radius + extra,
        })),
        Shape3d::TaperedCapsule(t) => Some(Shape3d::TaperedCapsule(TaperedCapsule3d {
            a: t.a,
            b: t.b,
            radius_a: t.radius_a + extra,
            radius_b: t.radius_b + extra,
        })),
        _ => None,
    }
}

fn conveyor_velocity_3d<P: WorldPos3>(
    query: &QueryView3d<'_, P>,
    contact: CharacterContact<Vec3, P>,
) -> Vec3 {
    if contact.peer.is_some() {
        return Vec3::ZERO;
    }
    let Some(desc) = query.shape(contact.shape) else {
        return Vec3::ZERO;
    };
    if desc.tangent_speed == 0. || !desc.tangent_speed.is_finite() {
        return Vec3::ZERO;
    }
    let n = contact.surface_normal.normalize_or_zero();
    if n == Vec3::ZERO {
        return Vec3::ZERO;
    }
    (build_orthonormal_basis(n).0 * desc.tangent_speed).flush_subnormal()
}

fn merge_proxy_filter_3d(
    mut filter: QueryFilter3d,
    proxy: Option<BodyId>,
    back_face_mode: BackFaceMode,
) -> (QueryFilter3d, Option<BodyId>) {
    if back_face_mode == BackFaceMode::IgnoreBackFaces {
        filter.back_face_mode = BackFaceMode::IgnoreBackFaces;
    }
    let mut overflow_excluded = None;
    if let Some(proxy_id) = proxy {
        // Place BOTH proxy AND user exclude_body into QueryFilter3d BEFORE narrowphase and
        // InternalEdgeRemovingCollector3d so an excluded platform never welds away a neighbor (CPR-P1-11).
        if filter.exclude_body.is_none() || filter.exclude_body == Some(proxy_id) {
            filter.exclude_body = Some(proxy_id);
        } else if filter.excluded_bodies.contains(&Some(proxy_id)) {
            // Already excluded inline.
        } else if let Some(slot) = filter.excluded_bodies.iter_mut().find(|s| s.is_none()) {
            *slot = Some(proxy_id);
        } else {
            overflow_excluded = filter.exclude_body;
            filter.exclude_body = Some(proxy_id);
        }
    }
    (filter, overflow_excluded)
}

fn profile(shape: Shape3d) -> Result<Profile<Shape3d>> {
    check(!shape.is_concave())?;
    shape.validate()?;
    let bounds = shape.compute_aabb(Transform3::default());
    finite(
        bounds.min.is_finite()
            && bounds.max.is_finite()
            && (bounds.max - bounds.min).length_squared().is_finite(),
    )?;
    let mut digest = CanonicalHasher::new("baryx.character.shape.3d.v1");
    match shape.baked() {
        Shape3d::Sphere(sphere) => {
            digest.word(0);
            Vector::write(sphere.center, &mut digest);
            digest.float(sphere.radius);
        }
        Shape3d::Box(bbox) => {
            digest.word(1);
            Vector::write(bbox.half_extents, &mut digest);
        }
        Shape3d::Capsule(capsule) => {
            digest.word(2);
            Vector::write(capsule.a, &mut digest);
            Vector::write(capsule.b, &mut digest);
            digest.float(capsule.radius);
        }
        Shape3d::Cylinder(cylinder) => {
            digest.word(3);
            digest.float(cylinder.half_height);
            digest.float(cylinder.radius);
        }
        Shape3d::ConvexHull(hull) => {
            digest.word(4);
            digest.float(hull.radius());
            digest.word(hull.vertices().len() as u32);
            for &vertex in hull.vertices() {
                Vector::write(vertex, &mut digest);
            }
            digest.word(hull.faces().len() as u32);
            for (face, plane) in hull.faces().iter().zip(hull.planes()) {
                digest.word(u32::from(face.first_edge));
                digest.word(u32::from(face.edge_count));
                Vector::write(plane.normal, &mut digest);
                digest.float(plane.offset);
            }
            digest.word(hull.half_edges().len() as u32);
            for edge in hull.half_edges() {
                for value in [edge.next, edge.twin, edge.origin, edge.face] {
                    digest.word(u32::from(value));
                }
            }
        }
        Shape3d::TaperedCapsule(tc) => {
            digest.word(5);
            Vector::write(tc.a, &mut digest);
            Vector::write(tc.b, &mut digest);
            digest.float(tc.radius_a);
            digest.float(tc.radius_b);
        }
        _ => return Err(PhysicsError::InvalidParameter),
    }
    Ok(Profile {
        shape,
        digest: digest.finalize(),
    })
}

struct QueryScratch3d<P> {
    collector: ContactCollector3d,
    casts: ShapeCastScratch3d,
    hits: Vec<WorldShapeCastHit3d<P>>,
    excluded: Vec<ShapeId>,
}

impl<P> Default for QueryScratch3d<P> {
    fn default() -> Self {
        Self {
            collector: ContactCollector3d::default(),
            casts: ShapeCastScratch3d::default(),
            hits: Vec::new(),
            excluded: Vec::new(),
        }
    }
}

impl<P: WorldPos3> QueryScratch3d<P> {
    #[allow(clippy::too_many_arguments)]
    fn bind<'a>(
        &'a mut self,
        query: &'a QueryView3d<'_, P>,
        shape: &'a Shape3d,
        rotation: Quat,
        shape_offset: Vec3,
        filter: QueryFilter3d,
        back_face_mode: BackFaceMode,
        enhanced_internal_edge_removal: bool,
        proxy: Option<BodyId>,
        peers: &'a [CharacterPeer3d<'a, P>],
        self_peer_id: Option<u64>,
    ) -> Scene3d<'a, P> {
        let (effective_filter, overflow_excluded) =
            merge_proxy_filter_3d(filter, proxy, back_face_mode);
        let solid_filter = QueryFilter3d {
            sensor_mode: SensorMode::Exclude,
            ..effective_filter
        };
        Scene3d {
            query,
            shape,
            rotation,
            shape_offset,
            filter: effective_filter,
            solid_filter,
            back_face_mode,
            enhanced_internal_edge_removal,
            overflow_excluded,
            peers,
            self_peer_id,
            scratch: self,
        }
    }
}

struct Scene3d<'a, P: WorldPos3> {
    query: &'a QueryView3d<'a, P>,
    shape: &'a Shape3d,
    rotation: Quat,
    shape_offset: Vec3,
    filter: QueryFilter3d,
    solid_filter: QueryFilter3d,
    back_face_mode: BackFaceMode,
    enhanced_internal_edge_removal: bool,
    overflow_excluded: Option<BodyId>,
    peers: &'a [CharacterPeer3d<'a, P>],
    self_peer_id: Option<u64>,
    scratch: &'a mut QueryScratch3d<P>,
}

impl<P: WorldPos3> Scene3d<'_, P> {
    fn shape_pos(&self, position: P, rotation: Quat) -> P {
        if self.shape_offset == Vec3::ZERO {
            position
        } else {
            position.shifted(rotation.rotate(self.shape_offset))
        }
    }

    fn vel_view(&self) -> VelView3d<'_, P> {
        VelView3d {
            query: self.query,
            peers: self.peers,
        }
    }
}

struct VelView3d<'a, P: WorldPos3> {
    query: &'a QueryView3d<'a, P>,
    peers: &'a [CharacterPeer3d<'a, P>],
}

impl<P: WorldPos3> Clone for VelView3d<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: WorldPos3> Copy for VelView3d<'_, P> {}

impl<P: WorldPos3> VelView3d<'_, P> {
    fn dynamic_motion(&self, body: BodyId, dt: f32) -> Option<StepMotion<Vec3, P, Quat>> {
        let (origin, lin, ang) = self.body_motion_state(body, None)?;
        if ang == Vec3::ZERO {
            return None;
        }
        Some(Scene3d::<P>::step_motion_from_velocities(
            origin, lin, ang, dt,
        ))
    }
    fn peer_by_id(&self, id: u64) -> Option<&CharacterPeer3d<'_, P>> {
        let idx = self.peers.binary_search_by_key(&id, |p| p.id).ok()?;
        self.peers.get(idx)
    }
}

impl<P: WorldPos3> SceneVelocity<Vec3, P> for VelView3d<'_, P> {
    fn predicted_contact_velocity(
        &self,
        contact: CharacterContact<Vec3, P>,
        dt: f32,
    ) -> Result<Option<Vec3>> {
        if let Some(peer_id) = contact.peer {
            return Ok(self.peer_by_id(peer_id).map(|p| p.linear_velocity));
        }
        if self.query.is_body_enabled(contact.body) != Some(true) {
            return Ok(None);
        }
        let conv = conveyor_velocity_3d(self.query, contact);
        match self.query.body_type(contact.body) {
            Some(BodyType::Static) => Ok(Some(conv)),
            Some(BodyType::Kinematic) => {
                let base = self.query.try_predicted_velocity_at_point(
                    contact.body,
                    contact.position,
                    dt,
                )?;
                Ok(Some((base + conv).flush_subnormal()))
            }
            Some(BodyType::Dynamic) => {
                // Instantaneous velocity for Dynamic supports (P0-3): no unconstrained gravity fall!
                let base = self
                    .query
                    .try_velocity_at_point(contact.body, contact.position)?;
                Ok(Some((base + conv).flush_subnormal()))
            }
            None => Ok(None),
        }
    }

    fn contact_velocity(&self, contact: CharacterContact<Vec3, P>) -> Option<Vec3> {
        if let Some(peer_id) = contact.peer {
            return self.peer_by_id(peer_id).map(|p| p.linear_velocity);
        }
        let base = self
            .query
            .velocity_at_point(contact.body, contact.position)?;
        let conv = conveyor_velocity_3d(self.query, contact);
        Some((base + conv).flush_subnormal())
    }

    fn conveyor_velocity(&self, contact: CharacterContact<Vec3, P>) -> Vec3 {
        conveyor_velocity_3d(self.query, contact)
    }

    fn body_motion_state(&self, body: BodyId, dt: Option<f32>) -> Option<(P, Vec3, Vec3)> {
        let tf = self.query.body_transform(body)?;
        let (lin, ang) = match self.query.body_type(body)? {
            BodyType::Static => (Vec3::ZERO, Vec3::ZERO),
            BodyType::Kinematic => {
                if let Some(dt) = dt {
                    self.query
                        .try_predicted_step_velocity(body, dt)
                        .ok()
                        .or_else(|| self.query.body_velocity(body))?
                } else {
                    self.query.body_velocity(body)?
                }
            }
            BodyType::Dynamic => self.query.body_velocity(body)?,
        };
        let mut origin = tf.p;
        if self.query.body_type(body) == Some(BodyType::Dynamic) && ang.length_squared() > 1e-16 {
            // At the body origin v - v_com = omega x (origin - com). The component
            // parallel to omega cancels in both the chord and the point velocity.
            let dv = self.query.velocity_at_point(body, tf.p)? - lin;
            origin = tf.p.shifted(ang.cross(dv) * (1. / ang.length_squared()));
        }
        Some((origin, lin, ang))
    }

    fn adjusted_origin(&self, body: BodyId, origin: P) -> P {
        // A listener can supply a different rotation axis, including on a stationary
        // body. The public query view exposes inverse effective mass, whose sum over
        // orthogonal directions is a quadratic centered on the world COM. Recover
        // its minimum from symmetric samples only when the angular hook changes it.
        if self.query.body_type(body) != Some(BodyType::Dynamic) {
            return origin;
        }
        let estimate = (|| {
            let mass = |delta: Vec3| -> Option<f32> {
                let p = origin.shifted(delta);
                Some(
                    self.query.inverse_mass_at_point(body, p, Vec3::X)?
                        + self.query.inverse_mass_at_point(body, p, Vec3::Y)?
                        + self.query.inverse_mass_at_point(body, p, Vec3::Z)?,
                )
            };
            let base = mass(Vec3::ZERO)?;
            let plus = [mass(Vec3::X)?, mass(Vec3::Y)?, mass(Vec3::Z)?];
            let minus = [mass(-Vec3::X)?, mass(-Vec3::Y)?, mass(-Vec3::Z)?];
            let axes = [Vec3::X, Vec3::Y, Vec3::Z];
            let diagonal = |i: usize| plus[i] + minus[i] - 2. * base;
            let mixed = |i: usize, j: usize| -> Option<f32> {
                Some(mass(axes[i] + axes[j])? - plus[i] - plus[j] + base)
            };
            let xy = mixed(0, 1)?;
            let xz = mixed(0, 2)?;
            let yz = mixed(1, 2)?;
            let a = Vec3::new(diagonal(0), xy, xz);
            let b = Vec3::new(xy, diagonal(1), yz);
            let c = Vec3::new(xz, yz, diagonal(2));
            let det = a.dot(b.cross(c));
            if det <= 0. {
                return None;
            }
            Some(
                (b.cross(c) * (minus[0] - plus[0])
                    + c.cross(a) * (minus[1] - plus[1])
                    + a.cross(b) * (minus[2] - plus[2]))
                    * (0.5 / det),
            )
        })();
        estimate
            .filter(|delta| delta.is_finite())
            .map_or(origin, |delta| origin.shifted(delta))
    }
    fn point_velocity_from_body(origin: P, point: P, linear: Vec3, angular: Vec3) -> Vec3 {
        let arm = point.difference(origin);
        (linear + angular.cross(arm)).flush_subnormal()
    }
}

impl Rotation<Vec3> for Quat {
    const IDENTITY: Self = Self::IDENTITY;

    fn compose(self, rhs: Self) -> Self {
        (self * rhs).normalize().canonical_hemisphere()
    }

    fn inverse(self) -> Self {
        self.conjugate()
    }

    fn apply(self, vector: Vec3) -> Vec3 {
        self.rotate(vector)
    }

    fn interpolate(self, fraction: f32) -> Self {
        let axis = Vec3::new(self.x, self.y, self.z);
        let sine = axis.length();
        if sine > 0. {
            Self::from_axis_angle(axis * (1. / sine), 2. * atan2(sine, self.w) * fraction)
        } else {
            Self::IDENTITY
        }
    }
}

fn lift<P: WorldPos3>(query: &QueryView3d<'_, P>, hit: WorldShapeCastHit3d<P>) -> Hit<Vec3, P> {
    let is_sensor = query.shape(hit.shape).is_some_and(|desc| desc.is_sensor);
    Hit {
        fraction: hit.fraction,
        status: hit.status.into(),
        contact: CharacterContact {
            body: hit.body,
            shape: hit.shape,
            peer: None,
            subshape: hit.subshape,
            material: u32::from(hit.material),
            position: hit.witness_target,
            normal: hit.contact_normal,
            surface_normal: hit.surface_normal,
            velocity: Vec3::ZERO,
            separation: hit.separation,
            is_sensor,
            can_push_character: !is_sensor,
            can_receive_impulses: !is_sensor,
            had_collision: false,
        },
    }
}

impl<P: WorldPos3> SceneVelocity<Vec3, P> for Scene3d<'_, P> {
    fn predicted_contact_velocity(
        &self,
        contact: CharacterContact<Vec3, P>,
        dt: f32,
    ) -> Result<Option<Vec3>> {
        self.vel_view().predicted_contact_velocity(contact, dt)
    }

    fn contact_velocity(&self, contact: CharacterContact<Vec3, P>) -> Option<Vec3> {
        self.vel_view().contact_velocity(contact)
    }

    fn conveyor_velocity(&self, contact: CharacterContact<Vec3, P>) -> Vec3 {
        self.vel_view().conveyor_velocity(contact)
    }

    fn body_motion_state(&self, body: BodyId, dt: Option<f32>) -> Option<(P, Vec3, Vec3)> {
        self.vel_view().body_motion_state(body, dt)
    }

    fn adjusted_origin(&self, body: BodyId, origin: P) -> P {
        self.vel_view().adjusted_origin(body, origin)
    }
    fn point_velocity_from_body(origin: P, point: P, linear: Vec3, angular: Vec3) -> Vec3 {
        VelView3d::<P>::point_velocity_from_body(origin, point, linear, angular)
    }
}

impl<P: WorldPos3> Scene<Vec3, P> for Scene3d<'_, P> {
    type Rotation = Quat;

    fn rotation(&self) -> Quat {
        self.rotation
    }

    fn foot_offset(&self, up: Vec3) -> f32 {
        bottom(self.shape, self.rotation, up) + self.rotation.rotate(self.shape_offset).dot(up)
    }

    fn shape_mid_up(&self, up: Vec3) -> f32 {
        mid_up(self.shape, self.rotation, up)
    }

    fn shape_radius(&self) -> f32 {
        shape_radius_3d(self.shape)
    }

    fn shape_center(&self) -> Vec3 {
        self.rotation
            .rotate(self.shape_offset + shape_center_local_3d(self.shape))
            .flush_subnormal()
    }

    fn dynamic_candidates(
        &mut self,
        position: P,
        margin: f32,
        out: &mut Vec<Hit<Vec3, P>>,
    ) -> Result {
        out.clear();
        let dyn_bit = 1u8 << (BodyType::Dynamic as u8);
        let body_types = self.solid_filter.body_types & dyn_bit;
        if body_types == 0 {
            return Ok(());
        }
        let dyn_filter = QueryFilter3d {
            body_types,
            ..self.solid_filter
        };
        let shape_pos = self.shape_pos(position, self.rotation);
        let options = ShapeQueryOptions3d {
            back_face_mode: Some(self.back_face_mode),
            extra_convex_radius: 0.0,
            active_edge_movement_direction: None,
        };
        self.query.collide_shape_with_options(
            self.shape,
            BodyPose3d::new(shape_pos, self.rotation),
            margin,
            dyn_filter,
            options,
            &mut self.scratch.collector,
            &mut self.scratch.hits,
        )?;
        let query = self.query;
        out.extend(
            self.scratch
                .hits
                .iter()
                .copied()
                .filter(|hit| self.overflow_excluded != Some(hit.body))
                .map(|hit| lift(query, hit)),
        );
        Ok(())
    }

    fn contacts_at(
        &mut self,
        position: P,
        rotation: Quat,
        margin: f32,
        movement_hint: Option<Vec3>,
        out: &mut Vec<Hit<Vec3, P>>,
    ) -> Result {
        let shape_pos = self.shape_pos(position, rotation);
        let options = ShapeQueryOptions3d {
            back_face_mode: Some(self.back_face_mode),
            extra_convex_radius: 0.0,
            active_edge_movement_direction: movement_hint.filter(|v| *v != Vec3::ZERO),
        };
        self.query.collide_shape_with_options(
            self.shape,
            BodyPose3d::new(shape_pos, rotation),
            margin,
            self.filter,
            options,
            &mut self.scratch.collector,
            &mut self.scratch.hits,
        )?;
        out.clear();
        let query = self.query;
        out.extend(
            self.scratch
                .hits
                .iter()
                .copied()
                .filter(|hit| self.overflow_excluded != Some(hit.body))
                .map(|hit| lift(query, hit)),
        );

        // Pure read-only peer character-vs-character contacts with combined padding (P0-7).
        let simd_mode = self.query.config().simd_mode;
        let ta = Transform3 {
            p: Vec3::ZERO,
            q: rotation,
        };
        for peer in self.peers {
            if self.self_peer_id == Some(peer.id) {
                continue;
            }
            let rel_p = peer.position.difference(shape_pos);
            if !rel_p.is_finite() {
                continue;
            }
            let tb = Transform3 {
                p: rel_p,
                q: peer.rotation,
            };
            baryx_geom3d::manifold::visit_oriented_patches_3d_with_options(
                self.shape,
                ta,
                peer.shape,
                tb,
                margin + peer.padding,
                ShapeQueryOptions3d::default(),
                simd_mode,
                |sub, m, n, _back| {
                    for i in 0..m.point_count as usize {
                        if let Some(h) = ShapeCastHit3d::from_manifold(&m, i, ta, tb, sub) {
                            out.push(Hit {
                                fraction: 0.,
                                status: h.status.into(),
                                contact: CharacterContact {
                                    body: BodyId::NULL,
                                    shape: ShapeId::NULL,
                                    peer: Some(peer.id),
                                    subshape: sub,
                                    material: 0,
                                    position: shape_pos.shifted(h.witness_target),
                                    normal: h.contact_normal,
                                    surface_normal: -n,
                                    velocity: peer.linear_velocity,
                                    separation: h.separation - peer.padding,
                                    is_sensor: false,
                                    can_push_character: true,
                                    can_receive_impulses: false,
                                    had_collision: false,
                                },
                            });
                        }
                    }
                },
            );
        }
        Ok(())
    }

    fn cast(
        &mut self,
        position: P,
        rotation: Quat,
        delta: Vec3,
        extra_radius: f32,
        support: Option<CharacterContact<Vec3, P>>,
        dt: Option<f32>,
        listener: &mut impl CharacterContactListener<Vec3, P>,
        mut accept: impl FnMut(Hit<Vec3, P>) -> bool,
    ) -> Result<Option<Hit<Vec3, P>>> {
        let shape_pos = self.shape_pos(position, rotation);
        let query = self.query;
        let vel_view = VelView3d {
            query: self.query,
            peers: self.peers,
        };
        let overflow = self.overflow_excluded;
        let enhanced = self.enhanced_internal_edge_removal;
        let mut best: Option<Hit<Vec3, P>> = None;
        let mut callback_err: Option<PhysicsError> = None;
        let mut best_world_eval: Option<(f32, ContactKey, Vec3, bool, bool)> = None;

        // World solid sweep (sensors excluded via solid_filter).
        let world_hit = if extra_radius > 0. {
            if let Some(inflated) = inflate_shape_3d(self.shape, extra_radius) {
                let raw = query.cast_shape_with_scratch(
                    &inflated,
                    BodyPose3d::new(shape_pos, rotation),
                    delta,
                    self.solid_filter,
                    &mut self.scratch.casts,
                    |hit| {
                        if callback_err.is_some() {
                            return false;
                        }
                        let mut lifted = lift(query, *hit);
                        if overflow == Some(lifted.contact.body)
                            || support
                                .is_some_and(|s| grazes_support(query, lifted, s, delta, enhanced))
                            || !accept(lifted)
                        {
                            return false;
                        }
                        match motion::evaluate_sweep_hit(&vel_view, listener, &mut lifted, dt) {
                            Ok(true) => {
                                if best_world_eval
                                    .is_none_or(|(f, _, _, _, _)| lifted.fraction <= f)
                                {
                                    best_world_eval = Some((
                                        lifted.fraction,
                                        lifted.key(),
                                        lifted.contact.velocity,
                                        lifted.contact.can_push_character,
                                        lifted.contact.can_receive_impulses,
                                    ));
                                }
                                true
                            }
                            Ok(false) => false,
                            Err(e) => {
                                callback_err = Some(e);
                                false
                            }
                        }
                    },
                )?;
                if let Some(err) = callback_err {
                    return Err(err);
                }
                match raw {
                    Some(h) => {
                        let mut winner = lift(query, h);
                        if let Some((f, k, v, cp, cr)) = best_world_eval
                            && winner.key() == k
                            && winner.fraction.to_bits() == f.to_bits()
                        {
                            winner.contact.velocity = v;
                            winner.contact.can_push_character = cp;
                            winner.contact.can_receive_impulses = cr;
                            Some(winner)
                        } else if motion::evaluate_sweep_hit(&vel_view, listener, &mut winner, dt)?
                        {
                            Some(winner)
                        } else {
                            None
                        }
                    }
                    None => None,
                }
            } else {
                let options = ShapeQueryOptions3d {
                    back_face_mode: Some(self.back_face_mode),
                    extra_convex_radius: extra_radius,
                    active_edge_movement_direction: (delta != Vec3::ZERO).then_some(delta),
                };
                let mut found = None;
                let pose = BodyPose3d::new(shape_pos, rotation);
                let mut eligible = |hit: &mut Hit<Vec3, P>| -> Result<bool> {
                    Ok(overflow != Some(hit.contact.body)
                        && !support
                            .is_some_and(|s| grazes_support(query, *hit, s, delta, enhanced))
                        && accept(*hit)
                        && motion::evaluate_sweep_hit(&vel_view, listener, hit, dt)?)
                };
                if let Some(raw) = query.cast_shape_with_options(
                    self.shape,
                    pose,
                    delta,
                    self.solid_filter,
                    options,
                )? {
                    let mut first = lift(query, raw);
                    if eligible(&mut first)? {
                        found = Some(first);
                    } else {
                        // The options API accepts only one excluded shape. Enumerate nearby
                        // fixtures once and sweep each remaining shape with the same padding.
                        // A possible hit must be within the length of the cast at t=0.
                        let scratch = &mut self.scratch;
                        scratch.excluded.clear();
                        scratch.excluded.push(raw.shape);
                        query.collide_shape_with_options(
                            self.shape,
                            pose,
                            delta.length() + extra_radius,
                            self.solid_filter,
                            ShapeQueryOptions3d {
                                extra_convex_radius: 0.,
                                ..options
                            },
                            &mut scratch.collector,
                            &mut scratch.hits,
                        )?;
                        for &candidate in &scratch.hits {
                            if scratch.excluded.contains(&candidate.shape)
                                || overflow == Some(candidate.body)
                            {
                                continue;
                            }
                            scratch.excluded.push(candidate.shape);
                            let Some(desc) = query.shape(candidate.shape) else {
                                continue;
                            };
                            let Some(tf) = query.body_transform(candidate.body) else {
                                continue;
                            };
                            let rel = tf.p.to_dvec3();
                            let origin = shape_pos.to_dvec3();
                            let offset = tf.q.rotate(desc.local_transform.p);
                            let target = DVec3::new(
                                rel.x - origin.x + f64::from(offset.x),
                                rel.y - origin.y + f64::from(offset.y),
                                rel.z - origin.z + f64::from(offset.z),
                            );
                            baryx_geom3d::visit_wide_cast_hits_3d_with_options(
                                self.shape,
                                Transform3 {
                                    p: Vec3::ZERO,
                                    q: rotation,
                                },
                                delta,
                                Vec3::ZERO,
                                &desc.shape,
                                target,
                                tf.q * desc.local_transform.q,
                                options,
                                query.config().simd_mode,
                                |h| {
                                    if callback_err.is_some() {
                                        return;
                                    }
                                    let mut hit = lift(query, candidate);
                                    hit.status = h.status.into();
                                    hit.fraction = h.fraction;
                                    hit.contact.subshape = h.subshape;
                                    hit.contact.normal = h.contact_normal;
                                    hit.contact.surface_normal = h.surface_normal;
                                    hit.contact.separation = h.separation;
                                    hit.contact.position = shape_pos.shifted(h.witness_target);
                                    match eligible(&mut hit) {
                                        Ok(true)
                                            if found.is_none_or(|old| {
                                                hit.fraction
                                                    .total_cmp(&old.fraction)
                                                    .then(hit.key().cmp(&old.key()))
                                                    .is_lt()
                                            }) =>
                                        {
                                            found = Some(hit)
                                        }
                                        Err(e) => callback_err = Some(e),
                                        _ => {}
                                    }
                                },
                            );
                            if let Some(e) = callback_err {
                                return Err(e);
                            }
                        }
                    }
                }
                found
            }
        } else {
            let raw = query.cast_shape_with_scratch(
                self.shape,
                BodyPose3d::new(shape_pos, rotation),
                delta,
                self.solid_filter,
                &mut self.scratch.casts,
                |hit| {
                    if callback_err.is_some() {
                        return false;
                    }
                    let mut lifted = lift(query, *hit);
                    if overflow == Some(lifted.contact.body)
                        || support
                            .is_some_and(|s| grazes_support(query, lifted, s, delta, enhanced))
                        || !accept(lifted)
                    {
                        return false;
                    }
                    match motion::evaluate_sweep_hit(&vel_view, listener, &mut lifted, dt) {
                        Ok(true) => {
                            if best_world_eval.is_none_or(|(f, _, _, _, _)| lifted.fraction <= f) {
                                best_world_eval = Some((
                                    lifted.fraction,
                                    lifted.key(),
                                    lifted.contact.velocity,
                                    lifted.contact.can_push_character,
                                    lifted.contact.can_receive_impulses,
                                ));
                            }
                            true
                        }
                        Ok(false) => false,
                        Err(e) => {
                            callback_err = Some(e);
                            false
                        }
                    }
                },
            )?;
            if let Some(err) = callback_err {
                return Err(err);
            }
            match raw {
                Some(h) => {
                    let mut winner = lift(query, h);
                    if let Some((f, k, v, cp, cr)) = best_world_eval
                        && winner.key() == k
                        && winner.fraction.to_bits() == f.to_bits()
                    {
                        winner.contact.velocity = v;
                        winner.contact.can_push_character = cp;
                        winner.contact.can_receive_impulses = cr;
                        Some(winner)
                    } else if motion::evaluate_sweep_hit(&vel_view, listener, &mut winner, dt)? {
                        Some(winner)
                    } else {
                        None
                    }
                }
                None => None,
            }
        };
        if let Some(h) = world_hit {
            best = Some(h);
        }

        // Pure read-only peer sweeps with combined padding (`extra_radius + peer.padding`, P0-7).
        if !self.peers.is_empty() {
            let simd_mode = query.config().simd_mode;
            let ta = Transform3 {
                p: Vec3::ZERO,
                q: rotation,
            };
            let origin = shape_pos.to_dvec3();
            let mut peer_err: Option<PhysicsError> = None;
            for peer in self.peers {
                if self.self_peer_id == Some(peer.id) || peer_err.is_some() {
                    continue;
                }
                let peer_origin = peer.position.to_dvec3();
                let rel_d = DVec3::new(
                    peer_origin.x - origin.x,
                    peer_origin.y - origin.y,
                    peer_origin.z - origin.z,
                );
                let opts = ShapeQueryOptions3d {
                    back_face_mode: None,
                    extra_convex_radius: extra_radius + peer.padding,
                    active_edge_movement_direction: None,
                };
                baryx_geom3d::visit_wide_cast_hits_3d_with_options(
                    self.shape,
                    ta,
                    delta,
                    Vec3::ZERO,
                    peer.shape,
                    rel_d,
                    peer.rotation,
                    opts,
                    simd_mode,
                    |h| {
                        if peer_err.is_some() {
                            return;
                        }
                        let mut candidate = Hit {
                            fraction: h.fraction,
                            status: h.status.into(),
                            contact: CharacterContact {
                                body: BodyId::NULL,
                                shape: ShapeId::NULL,
                                peer: Some(peer.id),
                                subshape: h.subshape,
                                material: 0,
                                position: shape_pos.shifted(h.witness_target),
                                normal: h.contact_normal,
                                surface_normal: h.surface_normal,
                                velocity: peer.linear_velocity,
                                separation: h.separation,
                                is_sensor: false,
                                can_push_character: true,
                                can_receive_impulses: false,
                                had_collision: false,
                            },
                        };
                        if !accept(candidate) {
                            return;
                        }
                        match motion::evaluate_sweep_hit(&vel_view, listener, &mut candidate, dt) {
                            Ok(true) => {
                                if best.is_none_or(|old| {
                                    candidate
                                        .fraction
                                        .total_cmp(&old.fraction)
                                        .then(candidate.contact.peer.cmp(&old.contact.peer))
                                        .is_lt()
                                }) {
                                    best = Some(candidate);
                                }
                            }
                            Ok(false) => {}
                            Err(e) => peer_err = Some(e),
                        }
                    },
                );
            }
            if let Some(err) = peer_err {
                return Err(err);
            }
        }
        Ok(best)
    }

    fn step_motion(&self, body: BodyId, dt: f32) -> Result<Option<StepMotion<Vec3, P, Quat>>> {
        if self.query.is_body_enabled(body) != Some(true) {
            return Ok(None);
        }
        match self.query.body_type(body) {
            Some(BodyType::Dynamic) => return Ok(self.vel_view().dynamic_motion(body, dt)),
            Some(BodyType::Kinematic) => {}
            _ => return Ok(None),
        }

        let start = self
            .query
            .body_transform(body)
            .ok_or(PhysicsError::InvalidHandle)?;
        let end = self.query.predicted_step_pose(body, dt)?;
        Ok(Some(StepMotion::new(start.p, end.p, start.q, end.q)))
    }

    fn follow_rotation(
        &mut self,
        cfg: Tuning<Vec3>,
        position: P,
        body: BodyId,
        rotation: Quat,
    ) -> Result {
        let angle = rotation.twist_angle(cfg.up);
        if angle != 0. {
            let shape_pos = self.shape_pos(position, self.rotation);
            let overflow = self.overflow_excluded;
            let hit = self.query.cast_shape_nonlinear_with_scratch(
                self.shape,
                BodyPose3d::new(shape_pos, self.rotation),
                Quat::from_axis_angle(cfg.up, angle).rotate(self.rotation.rotate(cfg.shape_offset))
                    - self.rotation.rotate(cfg.shape_offset),
                cfg.up * angle,
                self.solid_filter,
                &mut self.scratch.casts,
                |hit| {
                    overflow != Some(hit.body)
                        && !(hit.body == body && hit.surface_normal.dot(cfg.up) >= cfg.slope_cos)
                        && !matches!(
                            hit.status,
                            baryx_3d::ShapeCastStatus::Separating
                                | baryx_3d::ShapeCastStatus::ZeroMotion
                        )
                },
            )?;
            let fraction = hit.map_or(1., |hit| hit.fraction);
            self.rotation = Quat::from_axis_angle(cfg.up, angle * fraction).compose(self.rotation);
        }
        Ok(())
    }

    fn body_type(&self, body: BodyId) -> Option<BodyType> {
        self.query.body_type(body)
    }

    fn is_body_awake(&self, body: BodyId) -> Option<bool> {
        self.query.is_body_awake(body)
    }

    fn inverse_mass(&self, body: BodyId, point: P, direction: Vec3) -> Option<f32> {
        self.query.inverse_mass_at_point(body, point, direction)
    }

    fn step_motion_from_velocities(
        origin: P,
        linear: Vec3,
        angular: Vec3,
        dt: f32,
    ) -> StepMotion<Vec3, P, Quat> {
        let end_p = origin.shifted(linear * dt);
        let ang_len = angular.length();
        let end_q = if ang_len > 1.0e-8 {
            Quat::from_axis_angle(angular * (1.0 / ang_len), ang_len * dt)
                .normalize()
                .canonical_hemisphere()
        } else {
            Quat::IDENTITY
        };
        StepMotion::new(origin, end_p, Quat::IDENTITY, end_q)
    }

    fn directional_extent(&self, dir: Vec3) -> f32 {
        use baryx_geom3d::ConvexSupport3d;
        let axis = self.rotation.inverse().apply(dir).unit();
        let core: &dyn ConvexSupport3d = match self.shape.baked() {
            Shape3d::Box(b) => b,
            Shape3d::Capsule(c) => c,
            Shape3d::Sphere(s) => s,
            Shape3d::Cylinder(c) => c,
            Shape3d::ConvexHull(h) => h.as_ref(),
            Shape3d::TaperedCapsule(c) => c,
            Shape3d::TaperedCylinder(c) => c,
            _ => {
                return -(bottom(self.shape, self.rotation, dir)
                    + bottom(self.shape, self.rotation, -dir))
                    * 0.5;
            }
        };
        (core.support(axis) - core.support(-axis)).dot(axis) * 0.5 + core.radius()
    }
    fn shape_horiz_extent(&self, up: Vec3) -> f32 {
        horiz_extent_3d(self.shape, self.rotation, up)
    }

    fn probe_sphere(&mut self, origin: P, delta: Vec3) -> Result<Option<Hit<Vec3, P>>> {
        let probe = Shape3d::Sphere(Sphere3d {
            center: Vec3::ZERO,
            radius: 0.01,
        });
        let query = self.query;
        let overflow = self.overflow_excluded;
        let hit = query.cast_shape_with_scratch(
            &probe,
            BodyPose3d::new(origin, Quat::IDENTITY),
            delta,
            self.solid_filter,
            &mut self.scratch.casts,
            |h| overflow != Some(h.body),
        )?;
        Ok(hit.map(|h| lift(query, h)))
    }

    fn grazes_support(
        &self,
        hit: Hit<Vec3, P>,
        support: CharacterContact<Vec3, P>,
        displacement: Vec3,
    ) -> bool {
        grazes_support(
            self.query,
            hit,
            support,
            displacement,
            self.enhanced_internal_edge_removal,
        )
    }
}

fn grazes_support<P: WorldPos3>(
    query: &QueryView3d<'_, P>,
    hit: Hit<Vec3, P>,
    support: CharacterContact<Vec3, P>,
    displacement: Vec3,
    enhanced: bool,
) -> bool {
    let contact = hit.contact;
    if contact.peer.is_some() || support.peer.is_some() {
        return false;
    }
    let normal = support.surface_normal;
    if enhanced {
        let cos_normal = normal.dot(contact.normal);
        if normal.dot(contact.surface_normal) >= 0.999
            && cos_normal > 0.7
            && cos_normal < 0.99999
            && abs_f32(contact.position.difference(support.position).dot(normal)) <= 2.0e-3
            && displacement.dot(normal) >= -1.0e-4 * displacement.length()
            && (contact.body == support.body
                || (support.velocity == Vec3::ZERO
                    && query.velocity_at_point(contact.body, contact.position) == Some(Vec3::ZERO)))
        {
            return true;
        }
    }
    contact.material == support.material
        && normal.dot(contact.surface_normal) >= 0.99999
        && normal.dot(support.normal) >= 0.99999
        && (0.999..0.99999).contains(&normal.dot(contact.normal))
        && contact
            .position
            .difference(support.position)
            .dot(normal)
            .abs()
            <= 1e-4
        && displacement.dot(normal) >= -1e-5 * displacement.length()
        && (contact.body == support.body
            || support.velocity == Vec3::ZERO
                && query.velocity_at_point(contact.body, contact.position) == Some(Vec3::ZERO))
        && query.shape(contact.shape).is_some_and(|target| {
            target.shape.is_concave()
                && query
                    .shape(support.shape)
                    .is_some_and(|floor| floor.filter.memberships == target.filter.memberships)
        })
}
