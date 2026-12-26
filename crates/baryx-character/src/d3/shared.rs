use crate::state::*;
use alloc::{boxed::Box, sync::Arc, vec::Vec};
use baryx_3d::{
    BodyId, DVec3, PhysicsError, Quat, Shape3d, ShapeId, Vec3, WorldExtension, WorldPos3,
};
use baryx_foundation::hash::CanonicalHasher;
use core::{array, marker::PhantomData, sync::atomic::AtomicU32};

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

pub(super) struct Shared3d<P> {
    extension_id: u32,
    static_cfg: StaticConfig,
    config_digest: [u8; 32],
    pub(super) lock: SpinLock,
    words: [AtomicU32; SHARED_3D_HEADER_WORDS],
    active_words: Box<[AtomicU32]>,
    profiles: AtomicProfiles,
    _marker: PhantomData<fn() -> P>,
}

impl<P: WorldPos3> Shared3d<P> {
    pub(super) fn new(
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

    pub(super) fn load_header_locked(&self) -> (Runtime<Vec3, P>, Quat, usize) {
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

    pub(super) fn load_active_contact_locked(&self, index: usize) -> CharacterContact<Vec3, P> {
        let base = index * CONTACT_3D_WORDS;
        let mut r = AtomicReader::new(&self.active_words[base..base + CONTACT_3D_WORDS]);
        let c = read_contact_3d(&mut r);
        r.finish();
        c
    }

    pub(super) fn load_header(&self) -> (Runtime<Vec3, P>, Quat) {
        let _guard = self.lock.lock();
        let (state, rotation, _) = self.load_header_locked();
        (state, rotation)
    }

    pub(super) fn load_full(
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

    pub(super) fn store(
        &self,
        state: Runtime<Vec3, P>,
        rotation: Quat,
        active: &[CharacterContact<Vec3, P>],
    ) {
        let _guard = self.lock.lock();
        self.store_locked(state, rotation, active);
    }

    pub(super) fn push_profile(&self, digest: [u8; 32]) -> Result {
        let _guard = self.lock.lock();
        self.profiles.push_locked(digest)?;
        Ok(())
    }

    pub(super) fn write_state(&self, out: &mut impl Write) {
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

    pub(super) fn read_state(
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

    pub(super) fn on_shift_origin_3d(&self, delta: DVec3) -> Result {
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

pub(super) struct CharacterExtension3d<P: WorldPos3>(pub(super) Arc<Shared3d<P>>);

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

pub(super) fn encode_state_3d<P: WorldPos3>(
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

pub(super) fn parse_state_3d<P: WorldPos3>(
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
pub(super) fn parse_state_3d_array<P: WorldPos3>(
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
