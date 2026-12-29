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
//!
//! Out-of-domain owners return a capacity error without inserting a constraint.

use alloc::boxed::Box;
use alloc::vec::Vec;
use baryx_foundation::error::PhysicsError;

use crate::disjoint::{DYNAMIC_COLOR_COUNT, OVERFLOW_COLOR_INDEX};
use crate::{check_dense_len, dense_len, reserve_to};

/// Bitmask covering dynamic–dynamic parallel colors `0..24`.
const DYNAMIC_COLOR_MASK: u32 = (1u32 << DYNAMIC_COLOR_COUNT) - 1;

/// Bitmask covering dynamic–static/kinematic parallel colors `24..=30`.
const STATIC_COLOR_MASK: u32 = 0x7F00_0000;

/// Exclusive write domain used by graph coloring.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SolverOwner {
    /// Independent dynamic body.
    Rigid(u32),
    /// Whole reduced-coordinate tree.
    Articulation(u32),
}
/// Solver operand with explicit access semantics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SolverParticipant {
    /// Independent dynamic body.
    Rigid(u32),
    /// A link writes shared articulation state.
    Link {
        /// Tree slot.
        articulation: u32,
        /// Link within the tree.
        link: u32,
    },
    /// Static or kinematic operand.
    ReadOnly(u32),
}
impl SolverParticipant {
    /// Returns the write domain, if any.
    pub fn owner(self) -> Option<SolverOwner> {
        match self {
            Self::Rigid(i) => Some(SolverOwner::Rigid(i)),
            Self::Link { articulation, .. } => Some(SolverOwner::Articulation(articulation)),
            Self::ReadOnly(_) => None,
        }
    }
}
/// Physical solver pass in strict ground-last order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ColorStage {
    /// Parallel dynamic color.
    Dynamic(usize),
    /// Serial dynamic spill.
    DynamicOverflow,
    /// Parallel ground color.
    Static(usize),
    /// Serial ground spill.
    StaticOverflow,
}

/// Constraint indices for one stage. Only parallel colors guarantee disjoint bodies.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ColorBucket {
    /// Contact constraint indices assigned to this color.
    pub contacts: Vec<u32>,
    /// Mesh pairs and their manifold counts, separate from convex batches.
    pub mesh_contacts: Vec<(u32, u8)>,
    /// Joint constraint indices assigned to this color.
    pub joints: Vec<u32>,
}

impl ColorBucket {
    /// Clears entries while retaining allocated capacity for zero steady-state allocations.
    #[inline]
    pub fn clear_preserving_capacity(&mut self) {
        self.contacts.clear();
        self.mesh_contacts.clear();
        self.joints.clear();
    }

    /// Stable counting sort using reusable storage. Counts above eight sort to the end.
    pub fn sort_mesh_contacts(&mut self, scratch: &mut Vec<(u32, u8)>) {
        let mut starts = [0usize; 10];
        for &(_, count) in &self.mesh_contacts {
            starts[count.min(9) as usize] += 1;
        }
        let mut offset = 0;
        for n in &mut starts {
            let len = *n;
            *n = offset;
            offset += len;
        }
        scratch.resize(offset, (0, 0));
        for &item in &self.mesh_contacts {
            let start = &mut starts[item.1.min(9) as usize];
            scratch[*start] = item;
            *start += 1;
        }
        self.mesh_contacts.copy_from_slice(scratch);
    }
    fn copy_into(&self, dst: &mut Self) {
        dst.contacts.clone_from(&self.contacts);
        dst.joints.clone_from(&self.joints);
        dst.mesh_contacts.clone_from(&self.mesh_contacts);
    }

    /// Total constraints in this color.
    #[inline(always)]
    pub fn total_count(&self) -> usize {
        self.contacts.len() + self.joints.len() + self.mesh_contacts.len()
    }
}

static EMPTY_COLORS: [ColorBucket; OVERFLOW_COLOR_INDEX] = [const {
    ColorBucket {
        contacts: Vec::new(),
        mesh_contacts: Vec::new(),
        joints: Vec::new(),
    }
}; OVERFLOW_COLOR_INDEX];

/// Flat 32-color `ConstraintGraph` with O(1) transposed `u32` per-body masks.
#[derive(Clone, Debug)]
pub struct ConstraintGraph {
    /// Transposed color occupancy bitmask per body index (`bit c == 1` iff occupied in color `c`).
    body_color_masks: Vec<u32>,
    articulation_masks: Vec<u32>,
    dynamic_overflow: ColorBucket,
    static_overflow: ColorBucket,
    mesh_scratch: Vec<(u32, u8)>,
    /// 31 parallel colors (`0..=30`) only, lazily heap-allocated on first insert. Tag `31` selects
    /// one of the two serial spills.
    colors: Option<Box<[ColorBucket]>>,
}

impl Default for ConstraintGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl ConstraintGraph {
    /// Creates an empty 32-color constraint graph without heap allocation.
    pub fn new() -> Self {
        Self {
            body_color_masks: Vec::new(),
            articulation_masks: Vec::new(),
            dynamic_overflow: ColorBucket::default(),
            static_overflow: ColorBucket::default(),
            mesh_scratch: Vec::new(),
            colors: None,
        }
    }

    #[inline]
    fn colors_mut(&mut self) -> &mut [ColorBucket] {
        self.colors.get_or_insert_with(|| {
            let mut buckets = Vec::with_capacity(OVERFLOW_COLOR_INDEX);
            buckets.resize_with(OVERFLOW_COLOR_INDEX, ColorBucket::default);
            buckets.into_boxed_slice()
        })
    }

    /// Extends the mask array or reports an unsupported dense capacity.
    pub fn try_ensure_body_capacity(&mut self, body_capacity: usize) -> Result<(), PhysicsError> {
        check_dense_len(body_capacity)?;
        if self.body_color_masks.len() < body_capacity {
            reserve_to(&mut self.body_color_masks, body_capacity)?;
            self.body_color_masks.resize(body_capacity, 0);
        }
        Ok(())
    }

    /// Reset a dense graph after migration, keeping capacity without clearing
    /// the historical high-water mark of sleeping body indices every tick.
    pub fn clear_for_awake_set(&mut self, awake: usize) {
        self.body_color_masks.truncate(awake);
        self.clear_preserving_capacity();
    }
    /// Clears all color buckets and per-body occupancy masks while preserving all heap buffers.
    pub fn clear_preserving_capacity(&mut self) {
        self.body_color_masks.fill(0);
        self.articulation_masks.fill(0);
        self.dynamic_overflow.clear_preserving_capacity();
        self.static_overflow.clear_preserving_capacity();
        if let Some(colors) = &mut self.colors {
            for bucket in colors.iter_mut() {
                bucket.clear_preserving_capacity();
            }
        }
    }

    /// Copies graph contents into `dst` without heap allocation when `dst` has warmed capacities.
    pub fn copy_into(&self, dst: &mut Self) {
        dst.body_color_masks.clear();
        dst.body_color_masks
            .extend_from_slice(&self.body_color_masks);
        dst.articulation_masks.clone_from(&self.articulation_masks);
        self.dynamic_overflow.copy_into(&mut dst.dynamic_overflow);
        self.static_overflow.copy_into(&mut dst.static_overflow);
        if let Some(src_colors) = &self.colors {
            for (src, target) in src_colors.iter().zip(dst.colors_mut().iter_mut()) {
                src.copy_into(target);
            }
        } else if let Some(dst_colors) = &mut dst.colors {
            for target in dst_colors.iter_mut() {
                target.clear_preserving_capacity();
            }
        }
    }

    /// Reserves a color or rejects out-of-domain rigid owners without changing the graph.
    pub fn try_reserve_color(&mut self, bodies: &[u32]) -> Result<usize, PhysicsError> {
        if let &[a, b] = bodies
            && a != b
        {
            self.try_ensure_body_capacity(dense_len(a.max(b))?)?;
            let (a, b) = (a as usize, b as usize);
            let masks = &mut self.body_color_masks;
            let free = !(masks[a] | masks[b]) & DYNAMIC_COLOR_MASK;
            if free == 0 {
                return Ok(OVERFLOW_COLOR_INDEX);
            }
            let bit = free & free.wrapping_neg();
            masks[a] |= bit;
            masks[b] |= bit;
            return Ok(bit.trailing_zeros() as usize);
        }
        self.reserve(bodies.iter().copied().map(SolverOwner::Rigid))
    }

    /// Checks both owner namespaces before growing either mask array.
    pub fn try_reserve_color_owners(
        &mut self,
        owners: &[SolverOwner],
    ) -> Result<usize, PhysicsError> {
        self.reserve(owners.iter().copied())
    }
    fn reserve(
        &mut self,
        owners: impl ExactSizeIterator<Item = SolverOwner> + Clone,
    ) -> Result<usize, PhysicsError> {
        if owners.len() == 0 {
            return Ok(OVERFLOW_COLOR_INDEX);
        }
        let mut used = 0;
        let mut bodies = self.body_color_masks.len();
        let mut trees = self.articulation_masks.len();
        let mut duplicate = false;
        for (pos, owner) in owners.clone().enumerate() {
            duplicate = duplicate || owners.clone().take(pos).any(|prev| prev == owner);
            let (masks, len, id) = match owner {
                SolverOwner::Rigid(i) => (&self.body_color_masks, &mut bodies, i),
                SolverOwner::Articulation(i) => (&self.articulation_masks, &mut trees, i),
            };
            *len = (*len).max(dense_len(id)?);
            used |= masks.get(id as usize).copied().unwrap_or(0);
        }
        if duplicate {
            return Ok(OVERFLOW_COLOR_INDEX);
        }
        if bodies > self.body_color_masks.len() || trees > self.articulation_masks.len() {
            reserve_to(&mut self.body_color_masks, bodies)?;
            reserve_to(&mut self.articulation_masks, trees)?;
            self.body_color_masks.resize(bodies, 0);
            self.articulation_masks.resize(trees, 0);
        }
        let ground = owners.len() == 1;
        let free = !used
            & if ground {
                STATIC_COLOR_MASK
            } else {
                DYNAMIC_COLOR_MASK
            };
        if free == 0 {
            return Ok(OVERFLOW_COLOR_INDEX);
        }
        let color = if ground {
            31 - free.leading_zeros()
        } else {
            free.trailing_zeros()
        };
        for owner in owners {
            let mask = match owner {
                SolverOwner::Rigid(i) => &mut self.body_color_masks[i as usize],
                SolverOwner::Articulation(i) => &mut self.articulation_masks[i as usize],
            };
            *mask |= 1 << color;
        }
        Ok(color as usize)
    }
    fn insert(&mut self, color: usize, ground: bool, add: impl FnOnce(&mut ColorBucket)) {
        let bucket = if color != OVERFLOW_COLOR_INDEX {
            &mut self.colors_mut()[color]
        } else if ground {
            &mut self.static_overflow
        } else {
            &mut self.dynamic_overflow
        };
        add(bucket);
    }

    /// Adds a contact only if all body indices fit the dense domain.
    pub fn try_add_contact(&mut self, index: u32, bodies: &[u32]) -> Result<usize, PhysicsError> {
        let color = self.try_reserve_color(bodies)?;
        self.insert(color, bodies.len() == 1, |b| b.contacts.push(index));
        Ok(color)
    }

    /// Adds a joint only if all body indices fit the dense domain.
    pub fn try_add_joint(&mut self, index: u32, bodies: &[u32]) -> Result<usize, PhysicsError> {
        let color = self.try_reserve_color(bodies)?;
        self.insert(color, bodies.len() == 1, |b| b.joints.push(index));
        Ok(color)
    }
    /// Assign a rigid mesh with the same greedy owner rule as a convex pair.
    /// Manifold count affects stable bucket sorting, never color selection.
    pub fn try_add_rigid_mesh_contact(
        &mut self,
        index: u32,
        count: u8,
        bodies: &[u32],
    ) -> Result<Option<usize>, PhysicsError> {
        if !(1..=8).contains(&count) {
            return Ok(None);
        }
        let color = self.try_reserve_color(bodies)?;
        self.insert(color, bodies.len() == 1, |b| {
            b.mesh_contacts.push((index, count))
        });
        Ok(Some(color))
    }

    /// Rejects unsupported owners and returns Ok(None) for invalid manifold counts.
    pub fn try_add_mesh_contact(
        &mut self,
        index: u32,
        count: u8,
        owners: &[SolverOwner],
    ) -> Result<Option<usize>, PhysicsError> {
        if !(1..=8).contains(&count) {
            return Ok(None);
        }
        let color = self.try_reserve_color_owners(owners)?;
        self.insert(color, owners.len() == 1, |b| {
            b.mesh_contacts.push((index, count))
        });
        Ok(Some(color))
    }
    /// Groups mesh pairs after coloring while retaining insertion order within each count.
    pub fn sort_mesh_contacts(&mut self) {
        if let Some(colors) = &mut self.colors {
            for b in colors.iter_mut() {
                b.sort_mesh_contacts(&mut self.mesh_scratch);
            }
        }
        self.dynamic_overflow
            .sort_mesh_contacts(&mut self.mesh_scratch);
        self.static_overflow
            .sort_mesh_contacts(&mut self.mesh_scratch);
    }
    /// Serial dynamic constraints.
    pub fn dynamic_overflow(&self) -> &ColorBucket {
        &self.dynamic_overflow
    }
    /// Serial ground constraints.
    pub fn static_overflow(&self) -> &ColorBucket {
        &self.static_overflow
    }
    /// Visits each physical bucket once, including empty passes.
    pub fn ordered_color_stages(&self) -> impl Iterator<Item = (ColorStage, &ColorBucket)> {
        let colors = self.colors();
        (0..DYNAMIC_COLOR_COUNT)
            .map(move |i| (ColorStage::Dynamic(i), &colors[i]))
            .chain([(ColorStage::DynamicOverflow, &self.dynamic_overflow)])
            .chain(
                (DYNAMIC_COLOR_COUNT..OVERFLOW_COLOR_INDEX)
                    .map(move |i| (ColorStage::Static(i), &colors[i])),
            )
            .chain([(ColorStage::StaticOverflow, &self.static_overflow)])
    }

    /// Returns a parallel bucket, or an empty bucket for the overflow tag or an
    /// invalid index. Use [`Self::ordered_color_stages`] to include both serial spills.
    pub fn color(&self, color_index: usize) -> &ColorBucket {
        static EMPTY: ColorBucket = ColorBucket {
            contacts: Vec::new(),
            joints: Vec::new(),
            mesh_contacts: Vec::new(),
        };
        self.get_color(color_index).unwrap_or(&EMPTY)
    }

    /// Returns a parallel bucket for indices 0 through 30 only.
    pub fn get_color(&self, color_index: usize) -> Option<&ColorBucket> {
        self.colors().get(color_index)
    }

    /// All parallel buckets in ascending color order, excluding serial spills.
    pub fn colors(&self) -> &[ColorBucket; OVERFLOW_COLOR_INDEX] {
        self.colors.as_deref().map_or(&EMPTY_COLORS, |buckets| {
            buckets
                .try_into()
                .expect("ConstraintGraph parallel color slice has fixed length")
        })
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
    fn sparse_owner_failure_keeps_masks_and_buckets_unchanged() {
        let mut graph = ConstraintGraph::new();
        graph.try_add_contact(0, &[0, 1]).unwrap();
        let before = graph.clone();
        let huge = 0x2000_0000;
        let owners = [SolverOwner::Rigid(9), SolverOwner::Articulation(huge)];
        let error = PhysicsError::CapacityExceeded;
        assert_eq!(graph.try_ensure_body_capacity(usize::MAX), Err(error));
        assert_eq!(graph.try_reserve_color(&[0, huge]), Err(error));
        assert_eq!(graph.try_add_contact(1, &[huge]), Err(error));
        assert_eq!(graph.try_add_joint(2, &[9, 9, huge]), Err(error));
        assert_eq!(graph.try_add_mesh_contact(3, 1, &owners), Err(error));
        assert_eq!(graph.body_color_masks, before.body_color_masks);
        assert_eq!(graph.articulation_masks, before.articulation_masks);
        assert_eq!(graph.colors, before.colors);
        assert_eq!(graph.dynamic_overflow, before.dynamic_overflow);
        assert_eq!(graph.static_overflow, before.static_overflow);
    }

    #[test]
    fn dynamic_static_edges_fill_descending_and_dynamic_edges_fill_ascending() {
        let mut graph = ConstraintGraph::new();

        // Ground contacts on body 0 should land on 30, then 29, then 28.
        assert_eq!(graph.try_add_contact(0, &[0]).unwrap(), 30);
        assert_eq!(graph.try_add_contact(1, &[0]).unwrap(), 29);
        assert_eq!(graph.try_add_contact(2, &[0]).unwrap(), 28);

        // Dynamic-dynamic contacts between bodies (0, 1) and (2, 3) both fit in color 0.
        assert_eq!(graph.try_add_contact(3, &[0, 1]).unwrap(), 0);
        assert_eq!(graph.try_add_contact(4, &[2, 3]).unwrap(), 0);

        // Another edge touching body 1 moves to color 1.
        assert_eq!(graph.try_add_contact(5, &[1, 2]).unwrap(), 1);

        // Joint touching body 0 and 1 cannot share color 0 with contact 3 -> lands on color 1 or 2.
        let j_color = graph.try_add_joint(0, &[0, 1]).unwrap();
        assert_eq!(j_color, 2);
    }

    #[test]
    fn saturated_hub_body_spills_cleanly_into_overflow_color_31() {
        let mut graph = ConstraintGraph::new();
        for i in 0..30u32 {
            let c = graph.try_add_contact(i, &[0, i + 1]).unwrap();
            if (i as usize) < DYNAMIC_COLOR_COUNT {
                assert_eq!(c, i as usize);
            } else {
                assert_eq!(c, OVERFLOW_COLOR_INDEX);
            }
        }
        assert_eq!(graph.dynamic_overflow().contacts.len(), 6);

        // Static contacts use strictly `30..=24` (7 slots) and then spill to overflow color 31
        // without intruding into dynamic colors `0..24`.
        let mut static_graph = ConstraintGraph::new();
        for i in 0..9u32 {
            let c = static_graph.try_add_contact(i, &[0]).unwrap();
            if i < 7 {
                assert_eq!(c, 30 - i as usize);
            } else {
                assert_eq!(c, OVERFLOW_COLOR_INDEX);
            }
        }
        assert_eq!(static_graph.get_color(32), None);
        assert!(static_graph.get_color(OVERFLOW_COLOR_INDEX).is_none());
        assert_eq!(static_graph.static_overflow().contacts, [7, 8]);
        assert_eq!(static_graph.color(usize::MAX).total_count(), 0);
        assert_eq!(static_graph.colors().len(), OVERFLOW_COLOR_INDEX);

        // Duplicate body indices in a single constraint must always spill to overflow color 31.
        assert_eq!(
            static_graph.try_add_contact(99, &[4, 4]).unwrap(),
            OVERFLOW_COLOR_INDEX
        );
        assert_eq!(
            static_graph.try_add_joint(100, &[1, 2, 1]).unwrap(),
            OVERFLOW_COLOR_INDEX
        );
    }

    #[test]
    fn tree_conflicts_and_ground_last_overflow() {
        let mut g = ConstraintGraph::new();
        for link in 0..2 {
            let tree = SolverParticipant::Link {
                articulation: 0,
                link,
            }
            .owner()
            .unwrap();
            assert_eq!(
                g.try_reserve_color_owners(&[tree, SolverOwner::Rigid(link)])
                    .unwrap(),
                link as usize
            );
        }
        g.clear_preserving_capacity();
        for i in 0..25 {
            g.try_add_contact(i, &[0, i + 1]).unwrap();
        }
        for i in 25..33 {
            g.try_add_contact(i, &[0]).unwrap();
        }
        let stages: Vec<_> = g.ordered_color_stages().collect();
        assert_eq!(
            stages[24],
            (ColorStage::DynamicOverflow, g.dynamic_overflow())
        );
        assert_eq!(stages[24].1.contacts, [24]);
        assert_eq!(stages[25].0, ColorStage::Static(24));
        assert_eq!(stages[32].1.contacts, [32]);
        for (i, n) in [(1, 8), (2, 2), (3, 4), (4, 2)] {
            g.try_add_mesh_contact(i, n, &[SolverOwner::Articulation(i)])
                .unwrap();
        }
        g.sort_mesh_contacts();
        assert_eq!(g.color(30).mesh_contacts, [(2, 2), (4, 2), (3, 4), (1, 8)]);
    }
}
