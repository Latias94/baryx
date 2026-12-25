//! Core validation precedes all application callbacks. Journal opaque extension bytes
//! until their restored deterministic digest is also known to match.
use super::*;

pub(super) fn encode<P: WorldPos3>(world: &World3dCore<P>) -> Res<Vec<u8>> {
    let states: Vec<_> = world
        .extensions
        .iter()
        .map(|e| e.as_ref() as &dyn WorldExtension)
        .collect();
    let mut out = Vec::new();
    baryx_core::binary::encode_extensions(&states, &mut out)?;
    Ok(out)
}
pub(super) fn commit<P: WorldPos3>(
    world: &mut World3dCore<P>,
    mut staged: World3dCore<P>,
    ext: &[u8],
    digest: [u8; 32],
    limits: BinaryLimits,
) -> Res {
    let n = BinaryReader::new(ext).u32()? as usize;
    check(n <= limits.max_sections && n <= ext.len() / 16)?;
    if n != world.extensions.len() {
        return Err(PhysicsError::BinaryCapabilityMissing);
    }
    let records = baryx_core::binary::decode_extensions(ext)?;
    if world
        .extensions
        .iter()
        .zip(&records)
        .any(|(e, x)| e.extension_id() != x.extension_id || e.schema_version() != x.schema_version)
    {
        return Err(PhysicsError::BinaryCapabilityMissing);
    }
    for (check, record) in world.owner_checks.iter().zip(&records) {
        if let Some(validate) = check {
            validate(&record.payload, &|id| staged.s.slot(id).is_ok())?;
        }
    }
    staged.extensions = ::core::mem::take(&mut world.extensions);
    if let Err(error) = staged.edit_extensions(|i, e| e.restore_tier1(&records[i].payload)) {
        world.extensions = staged.extensions;
        return Err(error);
    }
    let result = staged
        .state_digest(DigestMode::ExactInternal)
        .and_then(|actual| {
            if actual == digest {
                Ok(())
            } else {
                Err(PhysicsError::BinaryMalformed)
            }
        });
    if let Err(mut error) = result {
        world.extensions = staged.extensions;
        for (e, old) in world
            .extensions
            .iter_mut()
            .zip(&staged.pools.extension_backup)
            .rev()
        {
            if let Err(err) = e.restore_tier1(old) {
                error = err;
            }
        }
        return Err(error);
    }
    staged.owner_checks = ::core::mem::take(&mut world.owner_checks);
    *world = staged;
    Ok(())
}
