//! Versioned Tier-1 world extension records.
use crate::extension::WorldExtension;
use alloc::vec::Vec;
use baryx_foundation::{
    binary::{BinaryReader, BinaryWriter},
    error::PhysicsError,
};
/// A detached extension record used during transactional decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtensionRecord {
    /// Stable extension identifier.
    pub extension_id: u32,
    /// Extension schema version.
    pub schema_version: u32,
    /// Captured Tier-1 bytes.
    pub payload: Vec<u8>,
}
/// Captures registered extension state in registration order.
pub fn encode_extensions(
    extensions: &[&dyn WorldExtension],
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    let mut w = BinaryWriter::new(out);
    let count = u32::try_from(extensions.len()).map_err(|_| PhysicsError::CapacityExceeded)?;
    w.u32(count)?;
    for e in extensions {
        let mut payload = Vec::new();
        e.capture_tier1(&mut payload);
        w.u32(e.extension_id())?;
        w.u32(e.schema_version())?;
        w.u64(payload.len() as u64)?;
        w.bytes(&payload)?;
    }
    Ok(())
}
/// Parses extension records without calling any restore hook.
pub fn decode_extensions(bytes: &[u8]) -> Result<Vec<ExtensionRecord>, PhysicsError> {
    let mut r = BinaryReader::new(bytes);
    let count = usize::try_from(r.u32()?).map_err(|_| PhysicsError::CapacityExceeded)?;
    if count > r.remaining() / 16 {
        return Err(PhysicsError::BinaryMalformed);
    }
    let mut result = Vec::new();
    result
        .try_reserve(count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..count {
        let extension_id = r.u32()?;
        let schema_version = r.u32()?;
        let len = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let raw = r.bytes(len)?;
        let mut payload = Vec::new();
        payload
            .try_reserve(raw.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        payload.extend_from_slice(raw);
        result.push(ExtensionRecord {
            extension_id,
            schema_version,
            payload,
        });
    }
    if r.remaining() != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_extensions_rejects_amplified_count_before_reserve() {
        // count = 67_108_864 in 4 bytes must fail immediately as BinaryMalformed.
        assert_eq!(
            decode_extensions(&[0x00, 0x00, 0x00, 0x04]),
            Err(PhysicsError::BinaryMalformed)
        );
    }
}
