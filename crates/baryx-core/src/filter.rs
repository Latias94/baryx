//! Composable read-only narrowphase policies.
//!
//! In both 2D and 3D, [PureParallelContactFilter::should_collide] receives
//! the two shapes' `user_data` values alongside their shape and owner handles.
use crate::PureParallelContactFilter;
use alloc::vec::Vec;
use baryx_foundation::{
    binary::{BinaryReader, BinaryWriter},
    error::PhysicsError,
    hash::CanonicalHasher,
    id::{BodyId, ShapeId},
};

/// Evaluate the second filter only when the first permits contact.
#[derive(Clone, Copy, Debug)]
pub struct FilterAnd<A, B>(pub A, pub B);

impl<A: PureParallelContactFilter, B: PureParallelContactFilter> PureParallelContactFilter
    for FilterAnd<A, B>
{
    #[inline]
    fn should_collide(
        &self,
        a: ShapeId,
        ba: BodyId,
        ua: u64,
        b: ShapeId,
        bb: BodyId,
        ub: u64,
    ) -> bool {
        self.0.should_collide(a, ba, ua, b, bb, ub) && self.1.should_collide(a, ba, ua, b, bb, ub)
    }
}

/// Evaluate filters in order up to the first rejection. An empty list permits contact.
#[derive(Clone, Copy)]
pub struct AllFilters<'a>(pub &'a [&'a dyn PureParallelContactFilter]);
impl PureParallelContactFilter for AllFilters<'_> {
    #[inline]
    fn should_collide(
        &self,
        a: ShapeId,
        ba: BodyId,
        ua: u64,
        b: ShapeId,
        bb: BodyId,
        ub: u64,
    ) -> bool {
        self.0
            .iter()
            .all(|f| f.should_collide(a, ba, ua, b, bb, ub))
    }
}

/// A shape `user_data` convention with group in the high word and subgroup in the low word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupFilterTag {
    /// Zero bypasses group filtering.
    pub group_id: u32,
    /// Zero-based index in the shared table.
    pub sub_group_id: u32,
}
impl GroupFilterTag {
    /// Pack both identifiers into a shape's user data.
    pub const fn encode(group_id: u32, sub_group_id: u32) -> u64 {
        ((group_id as u64) << 32) | sub_group_id as u64
    }
    /// Unpack the identifiers passed to a contact filter.
    pub const fn decode(value: u64) -> Self {
        Self {
            group_id: (value >> 32) as u32,
            sub_group_id: value as u32,
        }
    }
}

/// Symmetric collision matrix shared by independent groups, with one bit per unordered pair.
/// As a contact filter, reads both shape tags using [GroupFilterTag].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupFilterTable {
    n: u16,
    disabled: Vec<u64>,
}
impl GroupFilterTable {
    // Row i of the lower triangle includes the diagonal. The product fits u32 for u16 indices.
    fn row(i: u32) -> usize {
        (i * (i + 1) / 2) as usize
    }

    /// Create a table with all collisions enabled, including the diagonal.
    pub fn new(num_sub_groups: u16) -> Self {
        Self {
            n: num_sub_groups,
            disabled: alloc::vec![0; Self::row(num_sub_groups.into()).div_ceil(64)],
        }
    }
    /// Fallibly create a table with all collisions enabled, returning
    /// [`PhysicsError::CapacityExceeded`] if backing storage cannot be reserved.
    pub fn try_new(num_sub_groups: u16) -> Result<Self, PhysicsError> {
        let words = Self::row(num_sub_groups.into()).div_ceil(64);
        let mut disabled = Vec::new();
        disabled
            .try_reserve_exact(words)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        disabled.resize(words, 0);
        Ok(Self {
            n: num_sub_groups,
            disabled,
        })
    }
    fn bit(&self, a: u32, b: u32) -> Option<(usize, u64)> {
        if a.max(b) >= u32::from(self.n) {
            return None;
        }
        let i = Self::row(a.max(b)) + a.min(b) as usize;
        Some((i / 64, 1 << (i % 64)))
    }
    /// Suppress this pair in either order. Return false for an unknown subgroup.
    pub fn disable_collision(&mut self, a: u32, b: u32) -> bool {
        let Some((i, mask)) = self.bit(a, b) else {
            return false;
        };
        self.disabled[i] |= mask;
        true
    }
    /// Restore this pair in either order. Return false for an unknown subgroup.
    pub fn enable_collision(&mut self, a: u32, b: u32) -> bool {
        let Some((i, mask)) = self.bit(a, b) else {
            return false;
        };
        self.disabled[i] &= !mask;
        true
    }
    /// Only equal nonzero groups consult the table. Unknown subgroups pass through.
    #[inline]
    pub fn can_collide(&self, group_a: u32, sub_a: u32, group_b: u32, sub_b: u32) -> bool {
        group_a == 0
            || group_a != group_b
            || self
                .bit(sub_a, sub_b)
                .is_none_or(|(i, mask)| self.disabled[i] & mask == 0)
    }
    /// Include the size and lower triangle in a deterministic host digest.
    pub fn encode_canonical(&self, h: &mut CanonicalHasher) {
        h.push_u32(self.n.into());
        for &word in &self.disabled {
            h.push_u64(word);
        }
    }
    /// Append the v1 table with zero flags and zero padding.
    pub fn encode_v1(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
        let mut w = BinaryWriter::new(out);
        w.u16(1)?;
        w.u16(0)?;
        w.u16(self.n)?;
        for &word in &self.disabled {
            w.u64(word)?;
        }
        Ok(())
    }
    /// Decode exactly one table, validating the size before allocating.
    pub fn decode_v1(bytes: &[u8]) -> Result<Self, PhysicsError> {
        let mut r = BinaryReader::new(bytes);
        if (r.u16()?, r.u16()?) != (1, 0) {
            return Err(PhysicsError::BinaryMalformed);
        }
        let n = r.u16()?;
        let bits = Self::row(n.into());
        let words = bits.div_ceil(64);
        if r.remaining() != words * 8 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut disabled = Vec::new();
        disabled
            .try_reserve_exact(words)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..words {
            disabled.push(r.u64()?);
        }
        if !bits.is_multiple_of(64) && disabled.last().is_some_and(|last| last >> (bits % 64) != 0)
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        Ok(Self { n, disabled })
    }
}
impl PureParallelContactFilter for GroupFilterTable {
    #[inline]
    fn should_collide(
        &self,
        _: ShapeId,
        _: BodyId,
        ua: u64,
        _: ShapeId,
        _: BodyId,
        ub: u64,
    ) -> bool {
        let a = GroupFilterTag::decode(ua);
        let b = GroupFilterTag::decode(ub);
        self.can_collide(a.group_id, a.sub_group_id, b.group_id, b.sub_group_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::AllowAllContactFilter;

    struct Unreachable;
    impl PureParallelContactFilter for Unreachable {
        fn should_collide(
            &self,
            _: ShapeId,
            _: BodyId,
            _: u64,
            _: ShapeId,
            _: BodyId,
            _: u64,
        ) -> bool {
            panic!("filter ran after rejection")
        }
    }
    fn permits(f: &dyn PureParallelContactFilter) -> bool {
        f.should_collide(
            ShapeId::from_raw(1, 1),
            BodyId::from_raw(3, 1),
            GroupFilterTag::encode(42, 1),
            ShapeId::from_raw(2, 1),
            BodyId::from_raw(4, 1),
            GroupFilterTag::encode(42, 2),
        )
    }
    #[test]
    fn filter_and_short_circuits_tagged_pairs() {
        let mut t = GroupFilterTable::new(3);
        assert!(permits(&FilterAnd(AllowAllContactFilter, t.clone())));
        t.disable_collision(1, 2);
        assert!(!permits(&FilterAnd(t, Unreachable)));
    }
    #[test]
    fn all_filters_preserve_order_and_accept_empty_lists() {
        let mut t = GroupFilterTable::new(3);
        assert!(permits(&AllFilters(&[])));
        assert!(permits(&AllFilters(&[&AllowAllContactFilter, &t])));
        t.disable_collision(2, 1);
        assert!(!permits(&AllFilters(&[
            &AllowAllContactFilter,
            &t,
            &Unreachable
        ])));
    }
    #[test]
    fn group_table_is_symmetric_across_word_boundaries_and_canonical() {
        let mut t = GroupFilterTable::new(17);
        let digest = |table: &GroupFilterTable| {
            let mut h = CanonicalHasher::new("group.test");
            table.encode_canonical(&mut h);
            h.finalize()
        };
        let original = digest(&t);
        for (a, b) in [(8, 10), (10, 9), (16, 16)] {
            assert!(t.disable_collision(a, b));
        }
        for i in 0..17 {
            for j in 0..17 {
                assert_eq!(
                    t.can_collide(5, i, 5, j),
                    !matches!((i.min(j), i.max(j)), (8 | 9, 10) | (16, 16))
                );
                assert!(t.can_collide(0, i, 0, j));
                assert!(t.can_collide(5, i, 6, j));
            }
        }
        assert!(!t.disable_collision(17, 0));
        assert!(t.can_collide(5, 17, 5, 0));
        let mut bytes = Vec::new();
        t.encode_v1(&mut bytes).unwrap();
        assert_eq!(GroupFilterTable::decode_v1(&bytes).unwrap(), t);
        for i in [0, 2, bytes.len() - 1] {
            let mut invalid = bytes.clone();
            invalid[i] ^= 128;
            assert!(GroupFilterTable::decode_v1(&invalid).is_err());
        }
        assert!(GroupFilterTable::decode_v1(&bytes[..bytes.len() - 1]).is_err());
        assert_ne!(digest(&t), original);
        for (a, b) in [(10, 8), (9, 10), (16, 16)] {
            assert!(t.enable_collision(a, b));
        }
        assert_eq!(digest(&t), original);
    }
}
