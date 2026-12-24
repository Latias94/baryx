//! Transactional BARYXWLD v1 state framing for 2D worlds.
use super::*;
use alloc::vec::Vec;
use baryx_foundation::{
    binary::{
        BinaryLimits, BinaryReader, BinaryWriter, WorldKind, append_section, decode_frame,
        encode_frame,
    },
    error::PhysicsError,
    math::{DVec2, Vec2},
};
const META: u32 = 0x4154454d;
const EXTENSIONS: u32 = 0x54584545;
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
fn encode_meta(w: &World2d, out: &mut Vec<u8>, origin: Option<DVec2>) -> Result<(), PhysicsError> {
    let mut m = Vec::new();
    let mut mw = BinaryWriter::new(&mut m);
    mw.bytes(&w.canonical_digest(DigestMode::ExactInternal)?)?;
    mw.u64(w.step_index)?;
    mw.finite_f32(w.gravity.x)?;
    mw.finite_f32(w.gravity.y)?;
    let mut config = Vec::new();
    baryx_core::binary::encode_solver_config(&mut config, w.config)?;
    mw.u32(config.len() as u32)?;
    mw.bytes(&config)?;
    mw.u64(w.body_ids.live_count() as u64)?;
    mw.u64(w.shape_ids.live_count() as u64)?;
    mw.u64(w.joint_ids.live_count() as u64)?;
    pool(&mut mw, &w.body_ids)?;
    pool(&mut mw, &w.shape_ids)?;
    pool(&mut mw, &w.joint_ids)?;
    mw.u8(origin.is_some() as u8)?;
    if let Some(o) = origin {
        mw.finite_f64(o.x)?;
        mw.finite_f64(o.y)?;
    }
    append_section(out, META, 1, &m)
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
impl World2d {
    /// Encodes a deterministic authenticated BARYXWLD v1 frame.
    pub fn encode_binary_state(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
        if self.body_ids.live_count() != 0
            || self.shape_ids.live_count() != 0
            || self.joint_ids.live_count() != 0
        {
            return Err(PhysicsError::BinaryCapabilityMissing);
        }
        let mut payload = Vec::new();
        encode_meta(self, &mut payload, None)?;
        let mut ext = Vec::new();
        self.extensions.capture_binary(&mut ext)?;
        append_section(&mut payload, EXTENSIONS, 1, &ext)?;
        encode_frame(
            out,
            WorldKind::World2d,
            if self.extensions.is_empty() {
                0
            } else {
                baryx_foundation::binary::capability::EXTENSIONS
            },
            &payload,
        )
    }
    /// Decodes a state frame using default defensive limits.
    pub fn decode_binary_state(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_limits(bytes, BinaryLimits::default())
    }
    /// Decodes a state frame transactionally. Non-empty topology requires a future topology codec.
    pub fn decode_binary_state_with_limits(
        &mut self,
        bytes: &[u8],
        limits: BinaryLimits,
    ) -> Result<(), PhysicsError> {
        let frame = decode_frame(bytes, WorldKind::World2d, limits)?;
        let (meta, ext) = read_sections(frame.payload)?;
        let mut r = BinaryReader::new(meta);
        let digest: [u8; 32] = r
            .bytes(32)?
            .try_into()
            .map_err(|_| PhysicsError::BinaryMalformed)?;
        let tick = r.u64()?;
        let gravity = Vec2::new(r.finite_f32()?, r.finite_f32()?);
        let config_len = usize::try_from(r.u32()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let config = baryx_core::binary::decode_solver_config(r.bytes(config_len)?)?;
        let bodies = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let shapes = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let joints = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        if bodies > limits.max_bodies || shapes > limits.max_shapes || joints > limits.max_joints {
            return Err(PhysicsError::CapacityExceeded);
        }
        let body_ids = pool_read(&mut r, limits.max_bodies)?;
        let shape_ids = pool_read(&mut r, limits.max_shapes)?;
        let joint_ids = pool_read(&mut r, limits.max_joints)?;
        if r.u8()? != 0 || r.remaining() != 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let current = self.canonical_digest(DigestMode::ExactInternal)?;
        if bodies != 0 || shapes != 0 || joints != 0 {
            if current != digest {
                return Err(PhysicsError::InvalidParameter);
            }
            self.extensions.restore_binary(ext)?;
            return Ok(());
        }
        let records = baryx_core::binary::decode_extensions(ext)?;
        if !records.is_empty() {
            self.extensions.restore_binary(ext)?;
        }
        self.config.validate()?;
        self.gravity = gravity;
        self.config = config;
        self.step_index = tick;
        self.body_ids = body_ids;
        self.shape_ids = shape_ids;
        self.joint_ids = joint_ids;
        Ok(())
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Encodes a deterministic authenticated BARYXWLD v1 frame with the authoritative origin.
    pub fn encode_binary_state(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
        if self.inner.body_ids.live_count() != 0
            || self.inner.shape_ids.live_count() != 0
            || self.inner.joint_ids.live_count() != 0
        {
            return Err(PhysicsError::BinaryCapabilityMissing);
        }
        let mut payload = Vec::new();
        encode_meta(&self.inner, &mut payload, Some(self.origin))?;
        let mut ext = Vec::new();
        self.inner.extensions.capture_binary(&mut ext)?;
        append_section(&mut payload, EXTENSIONS, 1, &ext)?;
        encode_frame(
            out,
            WorldKind::World2dF64,
            if self.inner.extensions.is_empty() {
                0
            } else {
                baryx_foundation::binary::capability::EXTENSIONS
            },
            &payload,
        )
    }
    /// Decodes a state frame using default defensive limits.
    pub fn decode_binary_state(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_limits(bytes, BinaryLimits::default())
    }
    /// Decodes a state frame transactionally.
    pub fn decode_binary_state_with_limits(
        &mut self,
        bytes: &[u8],
        limits: BinaryLimits,
    ) -> Result<(), PhysicsError> {
        let frame = decode_frame(bytes, WorldKind::World2dF64, limits)?;
        let (meta, ext) = read_sections(frame.payload)?;
        let mut r = BinaryReader::new(meta);
        let digest: [u8; 32] = r
            .bytes(32)?
            .try_into()
            .map_err(|_| PhysicsError::BinaryMalformed)?;
        let tick = r.u64()?;
        let gravity = Vec2::new(r.finite_f32()?, r.finite_f32()?);
        let config_len = usize::try_from(r.u32()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let config = baryx_core::binary::decode_solver_config(r.bytes(config_len)?)?;
        let bodies = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let shapes = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let joints = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        if bodies > limits.max_bodies || shapes > limits.max_shapes || joints > limits.max_joints {
            return Err(PhysicsError::CapacityExceeded);
        }
        let body_ids = pool_read(&mut r, limits.max_bodies)?;
        let shape_ids = pool_read(&mut r, limits.max_shapes)?;
        let joint_ids = pool_read(&mut r, limits.max_joints)?;
        if r.u8()? == 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let origin = DVec2::new(r.finite_f64()?, r.finite_f64()?);
        if r.remaining() != 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let current = self.canonical_digest(DigestMode::ExactInternal)?;
        if bodies != 0 || shapes != 0 || joints != 0 {
            if current != digest {
                return Err(PhysicsError::InvalidParameter);
            }
            self.inner.extensions.restore_binary(ext)?;
            return Ok(());
        }
        let records = baryx_core::binary::decode_extensions(ext)?;
        if !records.is_empty() {
            self.inner.extensions.restore_binary(ext)?;
        }
        self.inner.gravity = gravity;
        self.inner.config = config;
        self.inner.step_index = tick;
        self.inner.body_ids = body_ids;
        self.inner.shape_ids = shape_ids;
        self.inner.joint_ids = joint_ids;
        self.origin = origin;
        Ok(())
    }
}
