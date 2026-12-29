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
            active_contacts: self.active_contacts.clone(),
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

    controller_accessors!(
        P,
        Vec3,
        Shape3d,
        Quat,
        CharacterContact3d<P>,
        false,
        /// Builds a read-only peer snapshot for character-vs-character collision with other controllers.
        CharacterPeer3d
    );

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
        self.state.reset_support();
        self.active_contacts.clear();
    }

    fn write_state(&self, out: &mut impl Write) {
        out.word(STATE_VERSION);
        out.signature(self.config_digest);
        let rotation = self.rotation.canonical_hemisphere();
        for value in [rotation.x, rotation.y, rotation.z, rotation.w] {
            out.float(value);
        }
        self.state
            .write_with(out, self.active_contacts.as_slice(), |id| {
                self.profiles[id.0 as usize].digest
            });
    }
    fn decode(&self, bytes: &[u8]) -> Result<(Decoded<Vec3, P>, Quat)> {
        let mut input = Read(bytes);
        input.read_header(self.config_digest)?;
        let rotation = Quat::from_xyzw(
            input.float()?,
            input.float()?,
            input.float()?,
            input.float()?,
        );
        check(
            (rotation.dot(rotation) - 1.).abs() <= 1e-5
                && rotation == rotation.canonical_hemisphere(),
        )?;
        let decoded = Decoded::<Vec3, P>::read(&mut input, self.static_cfg, &self.profiles, false)?;
        check(input.0.is_empty())?;
        finite((decoded.state.velocity + decoded.state.carry()).is_finite())?;
        check(decoded.state.peer_id == self.state.peer_id)?;
        Ok((decoded, rotation))
    }
    fn read_state(&mut self, bytes: &[u8]) -> Result {
        let (decoded, rotation) = self.decode(bytes)?;
        self.state = decoded.install(&mut self.active_contacts);
        self.rotation = rotation;
        Ok(())
    }
}
impl<P: WorldPos3> baryx_core::RollbackParticipant<P> for CharacterVirtual3d<P> {
    rollback_payload!(P);
}
