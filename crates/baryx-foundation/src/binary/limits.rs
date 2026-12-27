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
            max_vertices: 16_785_409,
            max_triangles: 16_777_216,
            max_sections: 64,
            max_extensions: 64,
            max_total_bytes: 160 << 20,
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

/// Overflow-safe cumulative charge against one resource counter (`*used += add <= limit`).
///
/// Commits the updated counter only if the sum does not overflow and stays within `limit`.
#[inline]
pub fn charge_limit(
    used: &mut usize,
    add: usize,
    limit: usize,
    kind: BinaryLimitKind,
) -> Result<(), PhysicsError> {
    let next = used
        .checked_add(add)
        .ok_or(PhysicsError::CapacityExceeded)?;
    check_limit(kind, next, limit)?;
    *used = next;
    Ok(())
}

/// Non-`Copy`, non-`Clone` cumulative resource accumulator for decoding one [`BinaryLimits`]
/// frame across nested tables, shapes, trees, streaming chunks, and embedded cooked blobs.
///
/// Passing `&mut BinaryBudget` structurally prevents sub-decoders from accidentally forking a
/// fresh per-item limit ceiling and allowing `max_shapes × max_vertices` amplification.
#[derive(Debug, PartialEq, Eq)]
pub struct BinaryBudget {
    limits: BinaryLimits,
    used_bodies: usize,
    used_shapes: usize,
    used_joints: usize,
    used_vertices: usize,
    used_triangles: usize,
    used_sections: usize,
    used_extensions: usize,
    used_total_bytes: usize,
}

impl BinaryBudget {
    /// Starts a fresh zero-used cumulative budget bounded by `limits`.
    #[inline]
    pub const fn new(limits: BinaryLimits) -> Self {
        Self {
            limits,
            used_bodies: 0,
            used_shapes: 0,
            used_joints: 0,
            used_vertices: 0,
            used_triangles: 0,
            used_sections: 0,
            used_extensions: 0,
            used_total_bytes: 0,
        }
    }

    /// Returns the underlying immutable ceilings.
    #[inline]
    pub const fn limits(&self) -> BinaryLimits {
        self.limits
    }

    /// Returns the current cumulative consumption for `kind`.
    #[inline]
    pub const fn used(&self, kind: BinaryLimitKind) -> usize {
        match kind {
            BinaryLimitKind::TotalBytes => self.used_total_bytes,
            BinaryLimitKind::Sections => self.used_sections,
            BinaryLimitKind::Bodies => self.used_bodies,
            BinaryLimitKind::Shapes => self.used_shapes,
            BinaryLimitKind::Joints => self.used_joints,
            BinaryLimitKind::Vertices => self.used_vertices,
            BinaryLimitKind::Triangles => self.used_triangles,
            BinaryLimitKind::Extensions => self.used_extensions,
            BinaryLimitKind::Frames
            | BinaryLimitKind::Commands
            | BinaryLimitKind::CommandBytes
            | BinaryLimitKind::RemovedBodies => 0,
        }
    }

    /// Returns the remaining headroom (`limit.saturating_sub(used)`) for `kind`.
    #[inline]
    pub const fn remaining(&self, kind: BinaryLimitKind) -> usize {
        match kind {
            BinaryLimitKind::TotalBytes => self
                .limits
                .max_total_bytes
                .saturating_sub(self.used_total_bytes),
            BinaryLimitKind::Sections => {
                self.limits.max_sections.saturating_sub(self.used_sections)
            }
            BinaryLimitKind::Bodies => self.limits.max_bodies.saturating_sub(self.used_bodies),
            BinaryLimitKind::Shapes => self.limits.max_shapes.saturating_sub(self.used_shapes),
            BinaryLimitKind::Joints => self.limits.max_joints.saturating_sub(self.used_joints),
            BinaryLimitKind::Vertices => {
                self.limits.max_vertices.saturating_sub(self.used_vertices)
            }
            BinaryLimitKind::Triangles => self
                .limits
                .max_triangles
                .saturating_sub(self.used_triangles),
            BinaryLimitKind::Extensions => self
                .limits
                .max_extensions
                .saturating_sub(self.used_extensions),
            BinaryLimitKind::Frames
            | BinaryLimitKind::Commands
            | BinaryLimitKind::CommandBytes
            | BinaryLimitKind::RemovedBodies => 0,
        }
    }

    /// Cumulatively charges `count` units against `kind`.
    ///
    /// Commits only on success. Reports [`PhysicsError::BinaryLimitExceeded`] when the cumulative
    /// total exceeds the configured limit, or [`PhysicsError::CapacityExceeded`] on `usize` overflow.
    #[inline]
    pub fn charge(&mut self, kind: BinaryLimitKind, count: usize) -> Result<(), PhysicsError> {
        let (used, limit) = match kind {
            BinaryLimitKind::TotalBytes => {
                (&mut self.used_total_bytes, self.limits.max_total_bytes)
            }
            BinaryLimitKind::Sections => (&mut self.used_sections, self.limits.max_sections),
            BinaryLimitKind::Bodies => (&mut self.used_bodies, self.limits.max_bodies),
            BinaryLimitKind::Shapes => (&mut self.used_shapes, self.limits.max_shapes),
            BinaryLimitKind::Joints => (&mut self.used_joints, self.limits.max_joints),
            BinaryLimitKind::Vertices => (&mut self.used_vertices, self.limits.max_vertices),
            BinaryLimitKind::Triangles => (&mut self.used_triangles, self.limits.max_triangles),
            BinaryLimitKind::Extensions => (&mut self.used_extensions, self.limits.max_extensions),
            BinaryLimitKind::Frames
            | BinaryLimitKind::Commands
            | BinaryLimitKind::CommandBytes
            | BinaryLimitKind::RemovedBodies => return Err(PhysicsError::InvalidParameter),
        };
        charge_limit(used, count, limit, kind)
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

    /// Reads a `u64` length prefix and cumulatively charges it against `budget`.
    pub fn budget_len(
        &mut self,
        budget: &mut BinaryBudget,
        kind: BinaryLimitKind,
    ) -> Result<usize, PhysicsError> {
        let wire = self.u64()?;
        let n = usize::try_from(wire).unwrap_or(usize::MAX);
        budget.charge(kind, n)?;
        usize::try_from(wire).map_err(|_| PhysicsError::CapacityExceeded)
    }

    /// Reads a `u64` record count, verifies at least `n * width` bytes remain, and cumulatively
    /// charges `n` against `budget`.
    pub fn budget_records(
        &mut self,
        budget: &mut BinaryBudget,
        kind: BinaryLimitKind,
        width: usize,
    ) -> Result<usize, PhysicsError> {
        let wire = self.u64()?;
        let n = usize::try_from(wire).unwrap_or(usize::MAX);
        // Check budget first so oversized untrusted counts report BinaryLimitExceeded deterministically.
        budget.charge(kind, n)?;
        let n = usize::try_from(wire).map_err(|_| PhysicsError::CapacityExceeded)?;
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

    #[test]
    fn binary_budget_enforces_cumulative_charges_and_rolls_back_on_error() {
        let limits = BinaryLimits {
            max_vertices: 10,
            max_triangles: 6,
            ..BinaryLimits::default()
        };
        let mut budget = BinaryBudget::new(limits);
        assert_eq!(budget.remaining(BinaryLimitKind::Vertices), 10);
        assert_eq!(budget.charge(BinaryLimitKind::Vertices, 6), Ok(()));
        assert_eq!(budget.used(BinaryLimitKind::Vertices), 6);
        assert_eq!(budget.remaining(BinaryLimitKind::Vertices), 4);
        assert_eq!(
            budget.charge(BinaryLimitKind::Vertices, 5),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Vertices,
                limit: 10,
                requested: 11,
            })
        );
        // Failed charge leaves accumulator untouched.
        assert_eq!(budget.used(BinaryLimitKind::Vertices), 6);
        assert_eq!(budget.charge(BinaryLimitKind::Vertices, 4), Ok(()));
        assert_eq!(budget.remaining(BinaryLimitKind::Vertices), 0);
        // Overflow reports CapacityExceeded.
        assert_eq!(
            budget.charge(BinaryLimitKind::Vertices, usize::MAX),
            Err(PhysicsError::CapacityExceeded)
        );
    }
}
