//! Defensive limits for untrusted binary world state.
use crate::error::{BinaryLimitKind, PhysicsError};
/// Explicit bounds applied before any length-prefixed allocation or iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryLimits {
    /// Maximum body slots.
    pub max_bodies: usize,
    /// Maximum shape slots.
    pub max_shapes: usize,
    /// Maximum joint slots.
    pub max_joints: usize,
    /// Maximum mesh vertices.
    pub max_vertices: usize,
    /// Maximum mesh triangles.
    pub max_triangles: usize,
    /// Maximum sections.
    pub max_sections: usize,
    /// Maximum extension records.
    pub max_extensions: usize,
    /// Maximum complete frame bytes.
    pub max_total_bytes: usize,
}
impl Default for BinaryLimits {
    fn default() -> Self {
        Self {
            max_bodies: 65_536,
            max_shapes: 131_072,
            max_joints: 65_536,
            max_vertices: 1_048_576,
            max_triangles: 1_048_576,
            max_sections: 64,
            max_extensions: 64,
            max_total_bytes: 32 << 20,
        }
    }
}

/// Rejects requests above an inclusive resource ceiling without allocation.
pub const fn check_limit(
    kind: BinaryLimitKind,
    requested: usize,
    limit: usize,
) -> Result<(), PhysicsError> {
    if requested > limit {
        Err(PhysicsError::BinaryLimitExceeded {
            kind,
            limit,
            requested,
        })
    } else {
        Ok(())
    }
}

impl BinaryLimits {
    /// Removes resource ceilings for trusted archives. Wire checks still apply.
    pub const fn unbounded() -> Self {
        Self {
            max_total_bytes: usize::MAX,
            max_sections: usize::MAX,
            max_bodies: usize::MAX,
            max_shapes: usize::MAX,
            max_joints: usize::MAX,
            max_vertices: usize::MAX,
            max_triangles: usize::MAX,
            max_extensions: usize::MAX,
        }
    }
    /// Checks that the byte budget can accommodate a world header.
    pub fn validate(self) -> Result<Self, PhysicsError> {
        check_limit(BinaryLimitKind::TotalBytes, 57, self.max_total_bytes)?;
        Ok(self)
    }
}

impl super::BinaryReader<'_> {
    /// Reads a u64 length prefix subject to an inclusive resource budget.
    pub fn limited_len(
        &mut self,
        kind: BinaryLimitKind,
        limit: usize,
    ) -> Result<usize, PhysicsError> {
        let wire = self.u64()?;
        let n = usize::try_from(wire).unwrap_or(usize::MAX);
        check_limit(kind, n, limit)?;
        usize::try_from(wire).map_err(|_| PhysicsError::CapacityExceeded)
    }

    /// Additionally bounds allocation by the minimum encoded width of each record.
    pub fn limited_records(
        &mut self,
        kind: BinaryLimitKind,
        limit: usize,
        width: usize,
    ) -> Result<usize, PhysicsError> {
        let n = self.limited_len(kind, limit)?;
        let available = self
            .remaining()
            .checked_div(width)
            .ok_or(PhysicsError::InvalidParameter)?;
        if n > available {
            return Err(PhysicsError::BinaryMalformed);
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn inclusive_ceiling_and_actionable_diagnostic() {
        assert_eq!(check_limit(BinaryLimitKind::Bodies, 7, 7), Ok(()));
        let error = check_limit(BinaryLimitKind::Bodies, 8, 7).unwrap_err();
        assert_eq!(
            error.to_string(),
            "binary decode limit exceeded (max_bodies: requested 8 > limit 7); pass a larger limit via *_with_limits(...) or use *_unchecked(...) for trusted inputs"
        );
        let unlimited = BinaryLimits::unbounded();
        let wire = 500u64.to_le_bytes();
        assert_eq!(
            super::super::BinaryReader::new(&wire).limited_records(
                BinaryLimitKind::Bodies,
                unlimited.max_bodies,
                4
            ),
            Err(PhysicsError::BinaryMalformed)
        );
    }
}
