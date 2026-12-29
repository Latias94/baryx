//! Canonical dense-rank attachment ordering for recycled shape slots.
//!
//! Legacy binary frames and non-recycled worlds imply strictly ascending live slot
//! order (`1..=live_count`), emitting zero suffix bytes and allocating nothing.
//! Only worlds with at least one slot-recycling order inversion produce dense
//! 1-based ranks (`1..=live_count`), validated as an inverted permutation on decode.

use alloc::vec::Vec;
use baryx_foundation::{binary::BinaryReader, error::PhysicsError};

/// Reusable scratch and epoch-keyed cache for dense 1-based live-shape order ranks.
#[derive(Default)]
pub struct ShapeOrderCache {
    /// `IdPool::epoch()` at which [`Self::ranks`] was computed, or `None` if invalid.
    pub epoch: Option<u64>,
    order: Vec<(u64, usize)>,
    /// Empty when live shapes already follow ascending slot order; otherwise one
    /// 1-based rank per live shape in ascending slot order.
    pub ranks: Vec<u32>,
}

impl ShapeOrderCache {
    /// Preallocates internal scratch for up to `shapes` live shapes without allocating later.
    pub fn try_reserve(&mut self, shapes: usize) -> Result<(), PhysicsError> {
        if self.order.capacity() < shapes {
            self.order
                .try_reserve(shapes - self.order.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        if self.ranks.capacity() < shapes {
            self.ranks
                .try_reserve(shapes - self.ranks.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        Ok(())
    }
    /// Recomputes [`Self::ranks`] for `epoch` from live-shape attachment epochs in
    /// ascending slot order. Leaves [`Self::ranks`] empty without allocating when
    /// epochs are already monotonically non-decreasing.
    pub fn fill<I>(&mut self, epoch: u64, live_epochs: I)
    where
        I: IntoIterator<Item = u64>,
        I::IntoIter: Clone,
    {
        self.epoch = Some(epoch);
        compute_dense_shape_order_ranks(live_epochs, &mut self.order, &mut self.ranks);
    }
}

/// Computes canonical 1-based dense ranks for live shapes in ascending slot order.
///
/// Clears `ranks` without allocating when `live_epochs` is already sorted (ascending).
pub fn compute_dense_shape_order_ranks<I>(
    live_epochs: I,
    order: &mut Vec<(u64, usize)>,
    ranks: &mut Vec<u32>,
) where
    I: IntoIterator<Item = u64>,
    I::IntoIter: Clone,
{
    ranks.clear();
    order.clear();
    let iter = live_epochs.into_iter();
    if iter.clone().is_sorted() {
        return;
    }
    order.extend(
        iter.enumerate()
            .map(|(ordinal, attached_at)| (attached_at, ordinal)),
    );
    order.sort_unstable();
    ranks.resize(order.len(), 0);
    for (rank, &(_, ordinal)) in order.iter().enumerate() {
        ranks[ordinal] = (rank + 1) as u32;
    }
}

/// Write the v1 shape-order flag and the dense ranks for a non-identity permutation.
pub fn encode_shape_order(
    w: &mut baryx_foundation::binary::BinaryWriter<'_>,
    ranks: &[u32],
) -> Result<(), PhysicsError> {
    w.u8(u8::from(!ranks.is_empty()))?;
    for &rank in ranks {
        w.u32(rank)?;
    }
    Ok(())
}

/// Read the v1 shape-order flag and validate each explicit rank.
/// Returns `Ok(false)` (leaving `out` empty) when no suffix is present (ascending order).
/// Returns `Ok(true)` with `out.len() == live_count` when a valid inverted permutation
/// `1..=live_count` was decoded and `live_count as u64 <= shape_epoch`.
pub fn decode_shape_order_suffix(
    r: &mut BinaryReader<'_>,
    live_count: usize,
    shape_epoch: u64,
    out: &mut Vec<u32>,
) -> Result<bool, PhysicsError> {
    out.clear();
    match r.u8()? {
        0 => return Ok(false),
        1 => (),
        _ => return Err(PhysicsError::BinaryMalformed),
    }
    if live_count > r.remaining() / 4 || (live_count as u64) > shape_epoch {
        return Err(PhysicsError::BinaryMalformed);
    }
    let mut seen = Vec::new();
    seen.try_reserve_exact(live_count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    seen.resize(live_count, false);
    out.try_reserve_exact(live_count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    let mut prev = 0u32;
    let mut inverted = false;
    for _ in 0..live_count {
        let rank = r.u32()?;
        if rank == 0
            || (rank as usize) > live_count
            || core::mem::replace(&mut seen[(rank as usize) - 1], true)
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        inverted |= rank < prev;
        prev = rank;
        out.push(rank);
    }
    if !inverted {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(true)
}
