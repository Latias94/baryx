//! Dimension-agnostic orchestration core for Baryx (ADR-0003, ADR-0004, ADR-0007, ADR-0008).
//!
//! Houses unified handle storage, `SolverSets`, intrusive `IslandGraph`, 32-color `ConstraintGraph`,
//! Miri-clean `DisjointBodyStates`, pluggable `TaskScheduler`, Two-Tier CoW rollback snapshots,
//! and modular extension seams.

#![no_std]
#![warn(missing_docs)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod dim;
pub mod disjoint;
pub mod events;
pub mod extension;
pub mod graph;
pub mod island;
pub mod pair_table;
pub mod rollback;
pub mod scheduler;
pub mod solver_sets;

/// Maximum number of dense slots addressable by caller-supplied indices.
pub const MAX_DENSE_SLOTS: usize = 1 << 24;

use baryx_foundation::error::PhysicsError;

#[inline]
fn check_dense_len(len: usize) -> Result<(), PhysicsError> {
    if len > MAX_DENSE_SLOTS {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok(())
}

#[inline]
fn dense_len(index: u32) -> Result<usize, PhysicsError> {
    if index as usize >= MAX_DENSE_SLOTS {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok(index as usize + 1)
}

/// Preflight growth without changing any logical lengths or contents.
#[inline]
fn reserve_to<T>(slots: &mut alloc::vec::Vec<T>, len: usize) -> Result<(), PhysicsError> {
    slots
        .try_reserve(len.saturating_sub(slots.len()))
        .map_err(|_| PhysicsError::CapacityExceeded)
}

/// Sensor inclusion policy shared by spatial queries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SensorMode {
    /// Match both solid shapes and sensors.
    #[default]
    Include,
    /// Match only solid shapes.
    Exclude,
    /// Match only sensors.
    Only,
}
impl SensorMode {
    /// Apply the policy. The legacy exclusion flag always vetoes sensors.
    pub fn accepts(self, sensor: bool, exclude_sensors: bool) -> bool {
        if sensor {
            !exclude_sensors && self != Self::Exclude
        } else {
            self != Self::Only
        }
    }
}
/// Select geometry to emit to a host debug renderer.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct DebugDrawFlags {
    /// Rigid origins and solid wireframes.
    pub bodies: bool,
    /// Trigger wireframes.
    pub sensors: bool,
    /// Joint anchors and connections.
    pub joints: bool,
    /// Contact witnesses and normals.
    pub contacts: bool,
    /// Tight shape bounds.
    pub aabbs: bool,
    /// Published broadphase hierarchy.
    pub bvh: bool,
}
impl DebugDrawFlags {
    /// Draw every layer.
    pub const ALL: Self = Self {
        bodies: true,
        sensors: true,
        joints: true,
        contacts: true,
        aabbs: true,
        bvh: true,
    };
}

/// Sorted, generation-aware collision exclusions shared by snapshot roots.
#[derive(Clone, Debug, Default)]
pub struct IgnoredPairs(alloc::sync::Arc<alloc::vec::Vec<(BodyId, BodyId)>>);
use baryx_foundation::id::BodyId;
impl IgnoredPairs {
    /// Whether two snapshots still share the same exclusion directory.
    pub fn shares_root(&self, other: &Self) -> bool {
        alloc::sync::Arc::ptr_eq(&self.0, &other.0)
    }
    /// Canonical entries in deterministic order.
    fn entries(&self) -> &[(BodyId, BodyId)] {
        &self.0
    }
    /// Test either ordering.
    pub fn contains(&self, a: BodyId, b: BodyId) -> bool {
        self.0.binary_search(&(a.min(b), a.max(b))).is_ok()
    }
    /// Update membership after the owning world validates the endpoints.
    pub fn set(&mut self, a: BodyId, b: BodyId, value: bool) {
        let key = (a.min(b), a.max(b));
        match self.0.binary_search(&key) {
            Ok(i) if !value => {
                alloc::sync::Arc::make_mut(&mut self.0).remove(i);
            }
            Err(i) if value => alloc::sync::Arc::make_mut(&mut self.0).insert(i, key),
            _ => {}
        }
    }
    /// Release every exclusion owned by a retired body.
    pub fn retire(&mut self, id: BodyId) {
        if self.0.iter().any(|&(a, b)| a == id || b == id) {
            alloc::sync::Arc::make_mut(&mut self.0).retain(|&(a, b)| a != id && b != id);
        }
    }
    /// Append a tagged non-empty section, retaining legacy empty-world hashes.
    pub fn encode_canonical(&self, h: &mut baryx_foundation::hash::CanonicalHasher) {
        if !self.0.is_empty() {
            h.push_u32(0x50414952);
            h.push_u64(self.0.len() as u64);
            for (a, b) in self.entries() {
                h.push_u64(a.raw());
                h.push_u64(b.raw());
            }
        }
    }
}
