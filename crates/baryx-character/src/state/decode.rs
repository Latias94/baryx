use super::*;

/// Validated runtime payload. The dimension-specific envelope is checked before publication.
pub(crate) struct Decoded<V, P> {
    pub(crate) state: Runtime<V, P>,
    contacts: [CharacterContact<V, P>; MAX_ACTIVE_CONTACTS],
    count: usize,
}
impl<V: Vector, P: Position<V>> Decoded<V, P> {
    pub(crate) fn install(self, active: &mut ActiveContacts<V, P>) -> Runtime<V, P> {
        active.clear();
        active
            .entries
            .extend_from_slice(&self.contacts[..self.count]);
        self.state
    }
    pub(crate) fn read<S>(
        input: &mut Read<'_>,
        static_cfg: StaticConfig,
        profiles: &[Profile<S>],
        allow_top_down: bool,
    ) -> Result<Self> {
        let mut params = DynamicTuning::<V>::read(input, allow_top_down)?;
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
            let kb = KnockbackSettings::read(input)?;
            check(!kb.is_default())?;
            params.knockback = kb;
        }
        let cfg = Tuning::from_parts(static_cfg, params);
        let position = P::read(input)?;
        let velocity = <V as Vector>::read(input)?;
        let ground = match input.word()? {
            0 => GroundState::OnGround,
            1 => GroundState::OnSteepGround,
            2 => GroundState::NotSupported,
            3 => GroundState::InAir,
            _ => return Err(PhysicsError::InvalidParameter),
        };
        let profile = CharacterShapeId(input.word()?);
        let signature = input.take::<32>()?;
        check(
            profiles
                .get(profile.0 as usize)
                .is_some_and(|entry| entry.digest == signature),
        )?;
        let support = if matches!(ground, GroundState::OnGround | GroundState::OnSteepGround) {
            Some(GroundSupport::read(input, peer_id, cfg)?)
        } else {
            None
        };
        let departed = Surface::read_optional::<V>(input)?;
        check(departed.is_none() || support.is_none())?;
        let count = input.word()? as usize;
        check(count <= MAX_ACTIVE_CONTACTS)?;
        let mut last_key = None;
        let mut solid_active = 0usize;
        let mut active_buf = [CharacterContact {
            body: BodyId::NULL,
            shape: ShapeId::NULL,
            peer: None,
            subshape: 0,
            material: 0,
            position: P::default(),
            normal: V::ZERO,
            surface_normal: V::ZERO,
            velocity: V::ZERO,
            separation: 0.,
            is_sensor: false,
            can_push_character: false,
            can_receive_impulses: false,
            had_collision: false,
        }; MAX_ACTIVE_CONTACTS];
        for slot in active_buf[..count].iter_mut() {
            let contact = CharacterContact::<V, P>::read(input, peer_id)?;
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
        Ok(Self {
            state,
            contacts: active_buf,
            count,
        })
    }
}
