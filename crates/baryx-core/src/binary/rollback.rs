//! Shared rollback-budget ceiling checks for untrusted binary world frames.

use baryx_foundation::{
    binary::{BinaryLimits, check_limit},
    error::{BinaryLimitKind, PhysicsError},
};

/// Bounds rollback pool counts encoded in a binary `META` header against `limits`
/// before any pool allocation occurs.
///
/// Both 2D and 3D encode rollback capacity ceilings independently of the live topology
/// size; sharing one check keeps body, shape, pair, page, and aggregate byte ceilings
/// consistent across dimensions.
pub fn validate_rollback_binary_limits(
    bodies: usize,
    shapes: usize,
    pairs: usize,
    pages: usize,
    pair_bytes: usize,
    max_pages: Option<usize>,
    limits: BinaryLimits,
) -> Result<(), PhysicsError> {
    let pair_bytes = pair_bytes.max(1);
    check_limit(BinaryLimitKind::Bodies, bodies, limits.max_bodies)?;
    check_limit(BinaryLimitKind::Shapes, shapes, limits.max_shapes)?;
    let max_pairs =
        (limits.max_total_bytes / pair_bytes).min(limits.max_shapes.max(64).saturating_mul(64));
    let requested_pair_bytes = pairs.saturating_mul(pair_bytes);
    check_limit(
        BinaryLimitKind::TotalBytes,
        requested_pair_bytes,
        max_pairs.saturating_mul(pair_bytes),
    )?;
    let page_bytes = pages.saturating_mul(
        bodies
            .max(1)
            .saturating_mul(128)
            .saturating_add(shapes.max(1).saturating_mul(128)),
    );
    let reserved = bodies
        .saturating_mul(1024)
        .saturating_add(shapes.saturating_mul(512))
        .saturating_add(requested_pair_bytes)
        .saturating_add(page_bytes);
    check_limit(
        BinaryLimitKind::TotalBytes,
        reserved,
        limits.max_total_bytes,
    )?;
    if let Some(cap) = max_pages
        && pages > cap
    {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rollback_binary_limits_reject_oversized_counts_without_overflow() {
        let limits = BinaryLimits {
            max_bodies: 8,
            max_shapes: 8,
            max_total_bytes: 64 * 1024,
            ..Default::default()
        };
        assert_eq!(
            validate_rollback_binary_limits(8, 8, 8, 0, 2048, None, limits),
            Ok(())
        );
        assert!(matches!(
            validate_rollback_binary_limits(9, 8, 8, 0, 2048, None, limits),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Bodies,
                ..
            })
        ));
        assert!(matches!(
            validate_rollback_binary_limits(8, 9, 8, 0, 2048, None, limits),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Shapes,
                ..
            })
        ));
        assert!(matches!(
            validate_rollback_binary_limits(8, 8, usize::MAX, 0, 2048, None, limits),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::TotalBytes,
                ..
            })
        ));
        assert!(matches!(
            validate_rollback_binary_limits(8, 8, 8, 64, 4096, Some(8192), limits),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::TotalBytes,
                ..
            })
        ));
        let generous = BinaryLimits {
            max_total_bytes: usize::MAX,
            ..Default::default()
        };
        assert_eq!(
            validate_rollback_binary_limits(1, 1, 1, 8193, 4096, Some(8192), generous),
            Err(PhysicsError::BinaryMalformed)
        );
    }
}
