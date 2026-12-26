//! Authenticated world frame and section framing.
use crate::{
    binary::{BinaryBudget, BinaryLimits, BinaryReader, BinaryWriter, WorldKind},
    error::{BinaryLimitKind, PhysicsError},
};
use alloc::vec::Vec;
/// Fixed wire magic.
pub const MAGIC: &[u8; 8] = b"BARYXWLD";
/// Major schema version.
pub const SCHEMA_MAJOR: u16 = 1;
/// Minor schema version.
pub const SCHEMA_MINOR: u16 = 0;
const HEADER_LEN: usize = 57;
/// Borrowed validated frame payload.
pub struct Frame<'a> {
    /// Dimension and precision marker.
    pub world_kind: WorldKind,
    /// Required capability bitset.
    pub required_capabilities: u32,
    /// Concatenated section bytes.
    pub payload: &'a [u8],
}
/// Encodes a complete authenticated frame. The output changes only after validation succeeds.
pub fn encode_frame(
    out: &mut Vec<u8>,
    kind: WorldKind,
    capabilities: u32,
    payload: &[u8],
) -> Result<(), PhysicsError> {
    let total = HEADER_LEN
        .checked_add(payload.len())
        .ok_or(PhysicsError::CapacityExceeded)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve(total)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&SCHEMA_MAJOR.to_le_bytes());
    bytes.extend_from_slice(&SCHEMA_MINOR.to_le_bytes());
    bytes.push(kind as u8);
    bytes.extend_from_slice(&capabilities.to_le_bytes());
    bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&[0; 32]);
    bytes.extend_from_slice(payload);
    let mut hasher = blake3::Hasher::new();
    hasher.update(&bytes[..25]);
    hasher.update(payload);
    bytes[25..57].copy_from_slice(hasher.finalize().as_bytes());
    out.try_reserve(bytes.len().saturating_sub(out.len()))
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    out.clear();
    out.extend_from_slice(&bytes);
    Ok(())
}
/// Validates a complete frame and all section bounds.
pub fn decode_frame<'a>(
    bytes: &'a [u8],
    expected: WorldKind,
    limits: BinaryLimits,
) -> Result<Frame<'a>, PhysicsError> {
    let mut budget = BinaryBudget::new(limits);
    decode_frame_with_budget(bytes, expected, &mut budget)
}
/// Validates a complete frame and charges total bytes and sections against `budget`.
pub fn decode_frame_with_budget<'a>(
    bytes: &'a [u8],
    expected: WorldKind,
    budget: &mut BinaryBudget,
) -> Result<Frame<'a>, PhysicsError> {
    budget.charge(BinaryLimitKind::TotalBytes, bytes.len())?;
    if bytes.len() < HEADER_LEN || &bytes[..8] != MAGIC {
        return Err(PhysicsError::BinaryMalformed);
    }
    let mut r = BinaryReader::new(bytes);
    if r.bytes(8)? != MAGIC || r.u16()? != SCHEMA_MAJOR || r.u16()? != SCHEMA_MINOR {
        return Err(PhysicsError::BinarySchema);
    }
    let kind = WorldKind::from_u8(r.u8()?)?;
    if kind != expected {
        return Err(PhysicsError::BinarySchema);
    }
    let required_capabilities = r.u32()?;
    let payload_len = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
    let checksum = r.bytes(32)?;
    if payload_len != bytes.len().saturating_sub(HEADER_LEN) {
        return Err(PhysicsError::BinaryMalformed);
    }
    let payload = &bytes[HEADER_LEN..];
    let mut hasher = blake3::Hasher::new();
    hasher.update(&bytes[..25]);
    hasher.update(payload);
    if hasher.finalize().as_bytes() != checksum {
        return Err(PhysicsError::BinaryChecksum);
    }
    let mut p = BinaryReader::new(payload);
    while p.remaining() != 0 {
        if p.remaining() < 16 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let _tag = p.u32()?;
        let _version = p.u16()?;
        if p.u16()? != 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let len = usize::try_from(p.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        if len > p.remaining() {
            return Err(PhysicsError::BinaryMalformed);
        }
        p.bytes(len)?;
        budget.charge(BinaryLimitKind::Sections, 1)?;
    }
    Ok(Frame {
        world_kind: kind,
        required_capabilities,
        payload,
    })
}
/// Appends a fixed-order section to a payload buffer.
pub fn append_section(
    out: &mut Vec<u8>,
    tag: u32,
    version: u16,
    payload: &[u8],
) -> Result<(), PhysicsError> {
    let mut w = BinaryWriter::new(out);
    w.u32(tag)?;
    w.u16(version)?;
    w.u16(0)?;
    w.u64(payload.len() as u64)?;
    w.bytes(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_ceilings_and_trusted_frames_keep_structural_checks() {
        let mut payload = Vec::new();
        append_section(&mut payload, 1, 1, &[]).unwrap();
        let mut bytes = Vec::new();
        let kind = WorldKind::World2d;
        encode_frame(&mut bytes, kind, 0, &payload).unwrap();
        let mut limits = BinaryLimits {
            max_sections: 0,
            ..BinaryLimits::default()
        };
        assert_eq!(
            decode_frame(&bytes, kind, limits).err(),
            Some(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Sections,
                limit: 0,
                requested: 1
            })
        );
        limits.max_total_bytes = 0;
        assert_eq!(
            decode_frame(&bytes, kind, limits).err(),
            Some(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::TotalBytes,
                limit: 0,
                requested: bytes.len()
            })
        );
        assert!(decode_frame(&bytes, kind, BinaryLimits::unbounded()).is_ok());
        bytes.pop();
        assert_eq!(
            decode_frame(&bytes, kind, BinaryLimits::unbounded()).err(),
            Some(PhysicsError::BinaryMalformed)
        );
    }
}
