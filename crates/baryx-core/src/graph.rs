//! Transposed per-body `u32` 32-color `ConstraintGraph` (ADR-0007).
//!
//! Each body owns one `u32` bitmask (`4 B/body`) where bit `c` indicates whether that dynamic body
//! already participates in color `c`:
//! - Dynamic–dynamic (and multi-body `UserConstraint`) edges search ascending `0..24` (`tzcnt`).
//! - Dynamic–static/kinematic edges search descending `30..=24` (`lzcnt`) so ground contacts solve
//!   strictly last in each Gauss-Seidel substep without overlapping dynamic–dynamic colors.
//! - Saturated or duplicate-body edges spill to serial scalar color `31` (`OVERFLOW_COLOR_INDEX`).
//!
//! Because assignment depends solely on canonical constraint ordering and per-body bitmasks, color
//! assignments are strictly independent of SIMD width (`W4`/`W8`) and worker thread count (`1..=16`).

use alloc::vec::Vec;

use crate::disjoint::{DYNAMIC_COLOR_COUNT, GRAPH_COLOR_COUNT, OVERFLOW_COLOR_INDEX};

/// Bitmask covering dynamic–dynamic parallel colors `0..24`.
const DYNAMIC_COLOR_MASK: u32 = (1u32 << DYNAMIC_COLOR_COUNT) - 1;

/// Bitmask covering dynamic–static/kinematic parallel colors `24..=30`.
const STATIC_COLOR_MASK: u32 = 0x7F00_0000;

/// Single color bucket storing indices of mutually body-disjoint constraints.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ColorBucket {
    /// Contact constraint indices assigned to this color.
    pub contacts: Vec<u32>,
    /// Joint constraint indices assigned to this color.
    pub joints: Vec<u32>,
}

impl ColorBucket {
    /// Clears entries while retaining allocated capacity for zero steady-state allocations.
    #[inline]
    pub fn clear_preserving_capacity(&mut self) {
        self.contacts.clear();
        self.joints.clear();
    }

    /// Total constraints in this color.
    #[inline(always)]
    pub fn total_count(&self) -> usize {
        self.contacts.len() + self.joints.len()
    }
}

/// Flat 32-color `ConstraintGraph` with O(1) transposed `u32` per-body masks.
#[derive(Clone, Debug)]
pub struct ConstraintGraph {
    /// Transposed color occupancy bitmask per body index (`bit c == 1` iff occupied in color `c`).
    body_color_masks: Vec<u32>,
    /// 31 parallel colors (`0..=30`) + 1 serial scalar overflow color (`31`).
    colors: [ColorBucket; GRAPH_COLOR_COUNT],
}

impl Default for ConstraintGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl ConstraintGraph {
    /// Creates an empty 32-color constraint graph.
    pub fn new() -> Self {
        Self {
            body_color_masks: Vec::new(),
            colors: core::array::from_fn(|_| ColorBucket::default()),
        }
    }

    /// Ensures `body_color_masks` covers at least `body_capacity` body slots without reallocating
    /// when capacity is already sufficient.
    #[inline]
    pub fn ensure_body_capacity(&mut self, body_capacity: usize) {
        if self.body_color_masks.len() < body_capacity {
            self.body_color_masks.resize(body_capacity, 0);
        }
    }

    /// Clears all color buckets and per-body occupancy masks while preserving all heap buffers.
    pub fn clear_preserving_capacity(&mut self) {
        self.body_color_masks.fill(0);
        for bucket in &mut self.colors {
            bucket.clear_preserving_capacity();
        }
    }

    /// Copies graph contents into `dst` without heap allocation when `dst` has warmed capacities.
    pub fn copy_into(&self, dst: &mut Self) {
        dst.body_color_masks.clear();
        dst.body_color_masks
            .extend_from_slice(&self.body_color_masks);
        for (src_b, dst_b) in self.colors.iter().zip(dst.colors.iter_mut()) {
            dst_b.contacts.clear();
            dst_b.contacts.extend_from_slice(&src_b.contacts);
            dst_b.joints.clear();
            dst_b.joints.extend_from_slice(&src_b.joints);
        }
    }

    /// Finds and marks a conflict-free color for `dynamic_body_indices` (`&[u32]` slice supporting
    /// 1-body static/kinematic contacts, 2-body dynamic constraints, and K-body `UserConstraint`s).
    ///
    /// Returns the assigned color index in `0..32` (`OVERFLOW_COLOR_INDEX` if saturated).
    #[inline]
    pub fn reserve_color(&mut self, dynamic_body_indices: &[u32]) -> usize {
        if dynamic_body_indices.is_empty() {
            return OVERFLOW_COLOR_INDEX;
        }
        // Any constraint referencing the same dynamic body more than once cannot safely execute in
        // a parallel disjoint color and must route to serial overflow color 31.
        for i in 0..dynamic_body_indices.len() {
            for j in (i + 1)..dynamic_body_indices.len() {
                if dynamic_body_indices[i] == dynamic_body_indices[j] {
                    return OVERFLOW_COLOR_INDEX;
                }
            }
        }

        let max_idx = dynamic_body_indices.iter().copied().max().unwrap_or(0) as usize;
        self.ensure_body_capacity(max_idx + 1);

        let color_index = if dynamic_body_indices.len() == 1 {
            // Dynamic-static / dynamic-kinematic: search descending `30..=24` so ground solves last.
            let mask = self.body_color_masks[dynamic_body_indices[0] as usize];
            let free = (!mask) & STATIC_COLOR_MASK;
            if free != 0 {
                (31 - free.leading_zeros()) as usize
            } else {
                OVERFLOW_COLOR_INDEX
            }
        } else {
            // Dynamic-dynamic (or K-body custom constraint): search ascending `0..24`.
            let mut combined = 0u32;
            for &idx in dynamic_body_indices {
                combined |= self.body_color_masks[idx as usize];
            }
            let free = (!combined) & DYNAMIC_COLOR_MASK;
            if free != 0 {
                free.trailing_zeros() as usize
            } else {
                OVERFLOW_COLOR_INDEX
            }
        };

        if color_index != OVERFLOW_COLOR_INDEX {
            let bit = 1u32 << (color_index as u32);
            for &idx in dynamic_body_indices {
                self.body_color_masks[idx as usize] |= bit;
            }
        }
        color_index
    }

    /// Assigns a contact index into a conflict-free color for the given dynamic body indices.
    #[inline]
    pub fn add_contact(&mut self, contact_index: u32, dynamic_body_indices: &[u32]) -> usize {
        let color = self.reserve_color(dynamic_body_indices);
        self.colors[color].contacts.push(contact_index);
        color
    }

    /// Assigns a joint index into a conflict-free color for the given dynamic body indices.
    #[inline]
    pub fn add_joint(&mut self, joint_index: u32, dynamic_body_indices: &[u32]) -> usize {
        let color = self.reserve_color(dynamic_body_indices);
        self.colors[color].joints.push(joint_index);
        color
    }

    /// Returns a read-only reference to color bucket `color_index` (`0..32`).
    #[inline(always)]
    pub fn color(&self, color_index: usize) -> &ColorBucket {
        &self.colors[color_index]
    }

    /// Checked read-only accessor for color bucket `color_index` (`0..32`).
    #[inline(always)]
    pub fn get_color(&self, color_index: usize) -> Option<&ColorBucket> {
        self.colors.get(color_index)
    }

    /// Returns all 32 color buckets.
    #[inline(always)]
    pub fn colors(&self) -> &[ColorBucket; GRAPH_COLOR_COUNT] {
        &self.colors
    }

    /// Returns the transposed per-body occupancy masks (for deterministic digesting & inspection).
    #[inline(always)]
    pub fn body_color_masks(&self) -> &[u32] {
        &self.body_color_masks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_static_edges_fill_descending_and_dynamic_edges_fill_ascending() {
        let mut graph = ConstraintGraph::new();

        // Ground contacts on body 0 should land on 30, then 29, then 28.
        assert_eq!(graph.add_contact(0, &[0]), 30);
        assert_eq!(graph.add_contact(1, &[0]), 29);
        assert_eq!(graph.add_contact(2, &[0]), 28);

        // Dynamic-dynamic contacts between bodies (0, 1) and (2, 3) both fit in color 0.
        assert_eq!(graph.add_contact(3, &[0, 1]), 0);
        assert_eq!(graph.add_contact(4, &[2, 3]), 0);

        // Another edge touching body 1 moves to color 1.
        assert_eq!(graph.add_contact(5, &[1, 2]), 1);

        // Joint touching body 0 and 1 cannot share color 0 with contact 3 -> lands on color 1 or 2.
        let j_color = graph.add_joint(0, &[0, 1]);
        assert_eq!(j_color, 2);
    }

    #[test]
    fn saturated_hub_body_spills_cleanly_into_overflow_color_31() {
        let mut graph = ConstraintGraph::new();
        for i in 0..30u32 {
            let c = graph.add_contact(i, &[0, i + 1]);
            if (i as usize) < DYNAMIC_COLOR_COUNT {
                assert_eq!(c, i as usize);
            } else {
                assert_eq!(c, OVERFLOW_COLOR_INDEX);
            }
        }
        assert_eq!(graph.color(OVERFLOW_COLOR_INDEX).contacts.len(), 6);

        // Static contacts use strictly `30..=24` (7 slots) and then spill to overflow color 31
        // without intruding into dynamic colors `0..24`.
        let mut static_graph = ConstraintGraph::new();
        for i in 0..9u32 {
            let c = static_graph.add_contact(i, &[0]);
            if i < 7 {
                assert_eq!(c, 30 - i as usize);
            } else {
                assert_eq!(c, OVERFLOW_COLOR_INDEX);
            }
        }
        assert_eq!(static_graph.get_color(32), None);
        assert!(static_graph.get_color(OVERFLOW_COLOR_INDEX).is_some());

        // Duplicate body indices in a single constraint must always spill to overflow color 31.
        assert_eq!(static_graph.add_contact(99, &[4, 4]), OVERFLOW_COLOR_INDEX);
        assert_eq!(
            static_graph.add_joint(100, &[1, 2, 1]),
            OVERFLOW_COLOR_INDEX
        );
    }
}
