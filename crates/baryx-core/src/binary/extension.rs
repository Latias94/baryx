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
    w.u32(extensions.len() as u32)?;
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
    let mut result = Vec::new();
    result
        .try_reserve(count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..count {
        let extension_id = r.u32()?;
        let schema_version = r.u32()?;
        let len = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        let payload = r.bytes(len)?.to_vec();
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
