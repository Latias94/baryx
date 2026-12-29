use super::geometry::{QueryScratch3d, align_up, profile, rotation_distance, validate_rotation};
use super::{CharacterContact3d, CharacterPeer3d, CharacterSettings3d, CharacterVirtual3d};
use crate::{
    motion::{self, Scratch},
    state::*,
};
use alloc::{vec, vec::Vec};
use baryx_3d::{BackFaceMode, BodyId, PhysicsError, Quat, Shape3d, ShapeId, Vec3, WorldPos3};
use baryx_foundation::hash::CanonicalHasher;

impl<P: WorldPos3> Clone for CharacterVirtual3d<P> {
    fn clone(&self) -> Self {
        let mut active_contacts = ActiveContacts::new();
        active_contacts
            .entries
            .clone_from(&self.active_contacts.entries);
        Self {
            static_cfg: self.static_cfg,
            filter: self.filter,
            excluded_bodies: self.excluded_bodies.clone(),
            back_face_mode: self.back_face_mode,
            proxy: self.proxy,
            proxy_shape: self.proxy_shape,
            config_digest: self.config_digest,
            state: self.state,
            rotation: self.rotation,
            active_contacts,
            profiles: self.profiles.clone(),
            query_scratch: QueryScratch3d::default(),
            scratch: Scratch::default(),
        }
    }
}

impl<P: WorldPos3> CharacterVirtual3d<P> {
    /// Creates a controller with local Y aligned to the configured up direction.
    pub fn new(settings: CharacterSettings3d, position: P) -> Result<Self> {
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
            excluded_bodies,
            back_face_mode,
            proxy,
            proxy_shape,
            config_digest: digest.finalize(),
            state: Runtime::new(position, dynamic_cfg),
            rotation,
            active_contacts: ActiveContacts::new(),
            profiles: vec![profile(settings.shape)?],
            query_scratch: QueryScratch3d::default(),
            scratch: Scratch::default(),
        })
    }

    controller_accessors!(P, Vec3, Shape3d, Quat, CharacterContact3d<P>, false);

    /// Builds a read-only peer snapshot for character-vs-character collision with other controllers.
    pub fn as_peer(&self, id: u64) -> CharacterPeer3d<'_, P> {
        let (state, rotation) = (self.state, self.rotation);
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
        let delta = delta.to_dvec3();
        finite(delta.is_finite())?;
        let mut next = self.state;
        next.rebase(|p| P::from_dvec3(p.to_dvec3() - delta))?;
        self.active_contacts
            .rebase(|p| P::from_dvec3(p.to_dvec3() - delta))?;
        self.state = next;
        Ok(())
    }
    pub(super) fn reset_support(&mut self) {
        self.state.detach();
        self.state.departed = None;
        self.state.crushed = false;
        self.state.max_hits_exceeded = false;
        self.active_contacts.clear();
    }

    fn write_state(&self, out: &mut impl Write) {
        encode_state_3d(
            out,
            self.config_digest,
            self.state,
            self.rotation,
            self.active_contacts.as_slice(),
            |id| self.profiles[id.0 as usize].digest,
        );
    }

    #[allow(clippy::type_complexity)]
    fn decode(
        &self,
        bytes: &[u8],
    ) -> Result<(
        Runtime<Vec3, P>,
        Quat,
        [CharacterContact3d<P>; MAX_ACTIVE_CONTACTS],
        usize,
    )> {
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
            self.config_digest,
            self.static_cfg,
            |id| self.profiles.get(id.0 as usize).map(|entry| entry.digest),
            &mut temp,
        )?;
        check(state.peer_id == self.state.peer_id)?;
        Ok((state, rotation, temp, count))
    }
    fn read_state(&mut self, bytes: &[u8]) -> Result {
        let (state, rotation, temp, count) = self.decode(bytes)?;
        self.active_contacts.entries.clear();
        self.active_contacts
            .entries
            .extend_from_slice(&temp[..count]);
        self.state = state;
        self.rotation = rotation;
        Ok(())
    }
}
impl<P: WorldPos3> baryx_core::RollbackParticipant<P> for CharacterVirtual3d<P> {
    rollback_payload!(P);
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
    check(
        (rotation.dot(rotation) - 1.).abs() <= 1e-5 && rotation == rotation.canonical_hemisphere(),
    )?;
    let mut params = DynamicTuning::<Vec3>::read(&mut input, false)?;
    let flags = input.word()?;
    check(flags & !RUNTIME_FLAG_ALL == 0)?;
    let peer_id = (flags & RUNTIME_FLAG_PEER_ID != 0)
        .then(|| input.wide())
        .transpose()?;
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
        Some(GroundSupport::read(&mut input, peer_id, cfg)?)
    } else {
        None
    };
    let departed = Surface::read_optional::<Vec3>(&mut input)?;
    check(departed.is_none() || support.is_none())?;
    let count = input.word()? as usize;
    check(count <= MAX_ACTIVE_CONTACTS)?;
    let mut last_key = None;
    let mut solid_active = 0usize;
    for slot in active_buf[..count].iter_mut() {
        let contact = CharacterContact::<Vec3, P>::read(&mut input, peer_id)?;
        let key = contact.identity_key();
        check(last_key.is_none_or(|prev| prev < key))?;
        last_key = Some(key);
        if !contact.is_sensor {
            solid_active += 1;
        }
        *slot = contact;
    }
    if let Some(contact) = support.map(|s| s.contact) {
        if ground == GroundState::OnSteepGround {
            check(cfg.steep(contact.surface_normal))?;
        } else {
            check(!cfg.steep(contact.surface_normal) || solid_active >= 2)?;
        }
    }
    check(input.0.is_empty())?;
    let state = Runtime {
        peer_id,
        position,
        velocity,
        ground,
        support,

        profile,
        departed,
        params,
        max_hits_exceeded,
        proxy_shape_dirty,
        crushed: flags & RUNTIME_FLAG_CRUSHED != 0,
    };
    finite((state.velocity + state.carry()).is_finite())?;
    Ok((state, rotation, count))
}
