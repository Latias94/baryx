use super::geometry::{QueryScratch3d, align_up, profile, rotation_distance, validate_rotation};
use super::shared::{CharacterExtension3d, Shared3d, encode_state_3d, parse_state_3d};
use super::{CharacterContact3d, CharacterPeer3d, CharacterSettings3d, CharacterVirtual3d};
use crate::{
    motion::{self, Scratch},
    state::*,
};
use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};
use baryx_3d::{
    BackFaceMode, BodyId, DVec3, PhysicsError, Quat, Shape3d, ShapeId, Vec3, World3dCore,
    WorldExtension, WorldPos3,
};
use baryx_foundation::hash::CanonicalHasher;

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

    pub(super) fn live_state(&self) -> (Runtime<Vec3, P>, Quat) {
        if let Some(shared) = &self.shared {
            shared.load_header()
        } else {
            (self.state, self.rotation)
        }
    }

    pub(super) fn sync_from_shared(&mut self) {
        if let Some(shared) = &self.shared {
            let (state, rotation) = shared.load_full(&mut self.active_contacts.entries);
            self.state = state;
            self.rotation = rotation;
        }
    }

    pub(super) fn publish_shared(&self) {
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

    pub(super) fn reset_support(&mut self) {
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
