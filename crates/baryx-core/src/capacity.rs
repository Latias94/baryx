//! Shared rollback capacity and dense-slot growth checks for 2D and 3D worlds.

use crate::MAX_DENSE_SLOTS;
use baryx_foundation::error::PhysicsError;

/// Maximum spare copy-on-write page budget supported by rollback reservations.
pub const MAX_ROLLBACK_PAGES: usize = 8192;

/// Requested rollback capacity ceilings for one world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RollbackCapacity {
    /// Body capacity ceiling.
    pub bodies: usize,
    /// Shape capacity ceiling.
    pub shapes: usize,
    /// Candidate contact pair capacity ceiling.
    pub pairs: usize,
    /// Spare copy-on-write page budget.
    pub pages: usize,
}

/// Live entity counts currently occupying a world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapacityUsage {
    /// Current live body count.
    pub bodies: usize,
    /// Current live shape count.
    pub shapes: usize,
    /// Current candidate contact pair count.
    pub pairs: usize,
}

impl RollbackCapacity {
    /// Validates a `validate_rollback_capacity` request against live usage.
    ///
    /// Invalid bounds or live body/shape floors return [`PhysicsError::InvalidParameter`];
    /// an insufficient pair ceiling for the current candidate set returns
    /// [`PhysicsError::CapacityExceeded`].
    #[inline]
    pub const fn validate_request(self, usage: CapacityUsage) -> Result<(), PhysicsError> {
        if self.bodies < usage.bodies
            || self.shapes < usage.shapes
            || self.bodies > MAX_DENSE_SLOTS
            || self.shapes > MAX_DENSE_SLOTS
            || self.pairs > MAX_DENSE_SLOTS
            || self.pages > MAX_ROLLBACK_PAGES
        {
            return Err(PhysicsError::InvalidParameter);
        }
        if self.pairs < usage.pairs {
            return Err(PhysicsError::CapacityExceeded);
        }
        Ok(())
    }

    /// Validates a `reserve_rollback_capacity` request against live usage.
    ///
    /// Any ceiling below current usage or above dense/page limits returns
    /// [`PhysicsError::InvalidParameter`].
    #[inline]
    pub const fn validate_reservation(self, usage: CapacityUsage) -> Result<(), PhysicsError> {
        if self.bodies < usage.bodies
            || self.shapes < usage.shapes
            || self.pairs < usage.pairs
            || self.bodies > MAX_DENSE_SLOTS
            || self.shapes > MAX_DENSE_SLOTS
            || self.pairs > MAX_DENSE_SLOTS
            || self.pages > MAX_ROLLBACK_PAGES
        {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }
}

/// Checks whether growing a dense generational table by `additional` live items fits both
/// the optional configured live limit and the addressable `MAX_DENSE_SLOTS` space.
///
/// For single-entity growth (`additional == 1`), passing `next_slot` also verifies that
/// the next slot index will not exceed `MAX_DENSE_SLOTS` before any side effects commit.
/// Batch operations must still verify that the allocator can satisfy every slot in the
/// batch without overflowing `MAX_DENSE_SLOTS`.
#[inline]
pub const fn check_dense_growth(
    live: usize,
    additional: usize,
    limit: Option<usize>,
    next_slot: usize,
) -> Result<(), PhysicsError> {
    let Some(next_live) = live.checked_add(additional) else {
        return Err(PhysicsError::CapacityExceeded);
    };
    if next_live > MAX_DENSE_SLOTS {
        return Err(PhysicsError::CapacityExceeded);
    }
    if let Some(cap) = limit
        && next_live > cap
    {
        return Err(PhysicsError::CapacityExceeded);
    }
    if additional > 0 && next_slot >= MAX_DENSE_SLOTS {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rollback_capacity_preserves_request_and_reservation_error_semantics() {
        let usage = CapacityUsage {
            bodies: 4,
            shapes: 6,
            pairs: 10,
        };
        let valid = RollbackCapacity {
            bodies: 4,
            shapes: 6,
            pairs: 10,
            pages: MAX_ROLLBACK_PAGES,
        };
        assert_eq!(valid.validate_request(usage), Ok(()));
        assert_eq!(valid.validate_reservation(usage), Ok(()));

        let low_pairs = RollbackCapacity { pairs: 9, ..valid };
        assert_eq!(
            low_pairs.validate_request(usage),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(
            low_pairs.validate_reservation(usage),
            Err(PhysicsError::InvalidParameter)
        );

        for invalid in [
            RollbackCapacity { bodies: 3, ..valid },
            RollbackCapacity { shapes: 5, ..valid },
            RollbackCapacity {
                bodies: MAX_DENSE_SLOTS + 1,
                ..valid
            },
            RollbackCapacity {
                shapes: MAX_DENSE_SLOTS + 1,
                ..valid
            },
            RollbackCapacity {
                pairs: MAX_DENSE_SLOTS + 1,
                ..valid
            },
            RollbackCapacity {
                pages: MAX_ROLLBACK_PAGES + 1,
                ..valid
            },
        ] {
            assert_eq!(
                invalid.validate_request(usage),
                Err(PhysicsError::InvalidParameter)
            );
            assert_eq!(
                invalid.validate_reservation(usage),
                Err(PhysicsError::InvalidParameter)
            );
        }
    }

    #[test]
    fn check_dense_growth_guards_overflow_limits_and_next_slot() {
        assert_eq!(check_dense_growth(0, 0, Some(0), MAX_DENSE_SLOTS), Ok(()));
        assert_eq!(
            check_dense_growth(3, 1, Some(4), MAX_DENSE_SLOTS - 1),
            Ok(())
        );
        assert_eq!(
            check_dense_growth(4, 1, Some(4), 4),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(
            check_dense_growth(1, 1, None, MAX_DENSE_SLOTS),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(
            check_dense_growth(MAX_DENSE_SLOTS, 1, None, 0),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(
            check_dense_growth(usize::MAX, 1, None, 0),
            Err(PhysicsError::CapacityExceeded)
        );
    }
}
