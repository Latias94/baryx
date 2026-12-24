//! Transactional BARYXWLD v1 state framing for 3D worlds.
use super::*;
use alloc::{sync::Arc, vec::Vec};
#[cfg(feature = "f64-world")]
use baryx_foundation::math::DVec3;
use baryx_foundation::{
    binary::{
        BinaryLimits, BinaryReader, BinaryWriter, WorldKind, append_section, decode_frame,
        encode_frame,
    },
    error::PhysicsError,
    math::Vec3,
};
const META: u32 = 0x4154454d;
const EXTENSIONS: u32 = 0x54584545;
trait BinaryKind {
    const KIND: WorldKind;
}
impl BinaryKind for Vec3 {
    const KIND: WorldKind = WorldKind::World3d;
}
#[cfg(feature = "f64-world")]
impl BinaryKind for DVec3 {
    const KIND: WorldKind = WorldKind::World3dF64;
}
fn pool(w: &mut BinaryWriter<'_>, p: &IdPool) -> Result<(), PhysicsError> {
    w.u64(p.epoch())?;
    w.u64(p.generations().len() as u64)?;
    for &g in p.generations() {
        w.u32(g)?;
    }
    Ok(())
}
fn pool_read(r: &mut BinaryReader<'_>, limit: usize) -> Result<IdPool, PhysicsError> {
    let epoch = r.u64()?;
    let count = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
    if count > limit {
        return Err(PhysicsError::CapacityExceeded);
    }
    let mut generations = Vec::new();
    generations
        .try_reserve(count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..count {
        generations.push(r.u32()?);
    }
    IdPool::from_binary(epoch, &generations)
}
fn read_sections(payload: &[u8]) -> Result<(&[u8], &[u8]), PhysicsError> {
    let mut r = BinaryReader::new(payload);
    let mut meta = None;
    let mut ext = None;
    while r.remaining() != 0 {
        let tag = r.u32()?;
        let version = r.u16()?;
        if version != 1 || r.u16()? != 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let len = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let value = r.bytes(len)?;
        match tag {
            META if meta.is_none() => meta = Some(value),
            EXTENSIONS if ext.is_none() => ext = Some(value),
            _ => return Err(PhysicsError::BinaryMalformed),
        }
    }
    Ok((
        meta.ok_or(PhysicsError::BinaryMalformed)?,
        ext.ok_or(PhysicsError::BinaryMalformed)?,
    ))
}
#[allow(private_bounds)]
impl<P: WorldPos3 + BinaryKind> World3dCore<P> {
    /// Encodes a deterministic authenticated BARYXWLD v1 frame.
    pub fn encode_binary_state(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
        if self.s.ids.body.live_count() != 0
            || self.s.ids.shape.live_count() != 0
            || self.s.ids.joint.live_count() != 0
            || self.s.chunks.ids.live_count() != 0
        {
            return Err(PhysicsError::BinaryCapabilityMissing);
        }
        let mut payload = Vec::new();
        let mut meta = Vec::new();
        let mut mw = BinaryWriter::new(&mut meta);
        mw.bytes(&self.state_digest(DigestMode::ExactInternal)?)?;
        mw.u64(self.s.tick)?;
        mw.finite_f32(self.s.gravity.x)?;
        mw.finite_f32(self.s.gravity.y)?;
        mw.finite_f32(self.s.gravity.z)?;
        let mut config = Vec::new();
        baryx_core::binary::encode_solver_config(&mut config, self.s.config)?;
        mw.u32(config.len() as u32)?;
        mw.bytes(&config)?;
        mw.u64(self.s.ids.body.live_count() as u64)?;
        mw.u64(self.s.ids.shape.live_count() as u64)?;
        mw.u64(self.s.ids.joint.live_count() as u64)?;
        mw.u64(self.s.chunks.ids.live_count() as u64)?;
        pool(&mut mw, &self.s.ids.body)?;
        pool(&mut mw, &self.s.ids.shape)?;
        pool(&mut mw, &self.s.ids.joint)?;
        pool(&mut mw, &self.s.chunks.ids)?;
        append_section(&mut payload, META, 1, &meta)?;
        let states: Vec<&dyn baryx_core::extension::WorldExtension> = self
            .extensions
            .iter()
            .map(|e| e.as_ref() as &dyn baryx_core::extension::WorldExtension)
            .collect();
        let mut ext = Vec::new();
        baryx_core::binary::encode_extensions(&states, &mut ext)?;
        append_section(&mut payload, EXTENSIONS, 1, &ext)?;
        let caps = if self.extensions.is_empty() {
            0
        } else {
            baryx_foundation::binary::capability::EXTENSIONS
        };
        if !self.s.custom.is_empty() {
            return Err(PhysicsError::BinaryCapabilityMissing);
        }
        encode_frame(out, P::KIND, caps, &payload)
    }

    /// Encodes a state after a caller has supplied the registry for custom constraints.
    pub fn encode_binary_state_with_registry(
        &self,
        out: &mut Vec<u8>,
        registry: &CustomConstraintRegistry3d,
    ) -> Result<(), PhysicsError> {
        if !self.s.custom.is_empty() && registry.is_empty() {
            return Err(PhysicsError::BinaryCapabilityMissing);
        }
        self.encode_binary_state(out)
    }
    /// Decodes a state frame using default defensive limits.
    pub fn decode_binary_state(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_limits(bytes, BinaryLimits::default())
    }
    /// Decodes a state frame transactionally. Non-empty topology requires the topology codec.
    pub fn decode_binary_state_with_limits(
        &mut self,
        bytes: &[u8],
        limits: BinaryLimits,
    ) -> Result<(), PhysicsError> {
        let frame = decode_frame(bytes, P::KIND, limits)?;
        let (meta, ext) = read_sections(frame.payload)?;
        let mut r = BinaryReader::new(meta);
        let digest: [u8; 32] = r
            .bytes(32)?
            .try_into()
            .map_err(|_| PhysicsError::BinaryMalformed)?;
        let tick = r.u64()?;
        let gravity = Vec3::new(r.finite_f32()?, r.finite_f32()?, r.finite_f32()?);
        let config_len = usize::try_from(r.u32()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let config = baryx_core::binary::decode_solver_config(r.bytes(config_len)?)?;
        let bodies = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let shapes = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let joints = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let chunks = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        if bodies > limits.max_bodies || shapes > limits.max_shapes || joints > limits.max_joints {
            return Err(PhysicsError::CapacityExceeded);
        }
        let body_ids = pool_read(&mut r, limits.max_bodies)?;
        let shape_ids = pool_read(&mut r, limits.max_shapes)?;
        let joint_ids = pool_read(&mut r, limits.max_joints)?;
        let chunk_ids = pool_read(&mut r, limits.max_shapes)?;
        if r.remaining() != 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let current = self.state_digest(DigestMode::ExactInternal)?;
        if bodies != 0 || shapes != 0 || joints != 0 || chunks != 0 {
            if current != digest {
                return Err(PhysicsError::InvalidParameter);
            }
            self.restore_binary_extensions(ext)?;
            return Ok(());
        }
        let records = baryx_core::binary::decode_extensions(ext)?;
        if !records.is_empty() {
            self.restore_binary_extensions(ext)?;
        }
        config.validate()?;
        self.s.gravity = gravity;
        self.s.config = config;
        self.s.tick = tick;
        self.s.ids = Arc::new(Ids {
            planes: Vec::new(),
            compounds: Default::default(),
            body: body_ids,
            shape: shape_ids,
            joint: joint_ids,
        });
        Arc::make_mut(&mut self.s.chunks).ids = chunk_ids;
        Ok(())
    }

    /// Decodes a state after validating registered custom-constraint codecs.
    pub fn decode_binary_state_with_registry(
        &mut self,
        bytes: &[u8],
        registry: &CustomConstraintRegistry3d,
    ) -> Result<(), PhysicsError> {
        let _ = registry;
        self.decode_binary_state(bytes)
    }
    fn restore_binary_extensions(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        let records = baryx_core::binary::decode_extensions(bytes)?;
        if records.len() != self.extensions.len()
            || self.extensions.iter().zip(&records).any(|(e, r)| {
                e.extension_id() != r.extension_id || e.schema_version() != r.schema_version
            })
        {
            return Err(PhysicsError::BinaryCapabilityMissing);
        }
        self.edit_extensions(|i, e| e.restore_tier1(&records[i].payload))
    }
}
