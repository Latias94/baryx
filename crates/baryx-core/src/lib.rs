//! Dimension-independent scheduling, solver graphs, events and rollback.
//!
//! Use this crate directly to implement a host [scheduler::TaskScheduler] or to manage
//! [rollback::RollbackRing] slots. Both engines build on this layer and their own geometry
//! crate. Core depends only on `baryx-foundation` and has no concrete world.
//!
//! ## Execution contract
//!
//! Dispatch each logical worker exactly once and join before returning. Constraint colors
//! and input order stay independent of lane width and worker count. Preallocate rollback
//! slots before play. Use [rollback::DigestMode::ExactInternal] to compare full replay
//! state, including contact caches, and [rollback::DigestMode::Semantic] for observable motion.
//!
//! ## First steps
//!
//! ```rust
//! use baryx_core::scheduler::{InlineScheduler, TaskKind, TaskScheduler};
//! use std::sync::atomic::{AtomicUsize, Ordering};
//! let calls = AtomicUsize::new(0);
//! InlineScheduler.scope_workers(TaskKind::FinalizeBodies, 1, &|worker| {
//!     assert_eq!(worker, 0);
//!     calls.fetch_add(1, Ordering::Relaxed);
//! });
//! assert_eq!(calls.load(Ordering::Relaxed), 1);
//! ```
//!
//! To record checkpoints, set [solver_sets::SolverConfig::enable_determinism_log]
//! to `true` at runtime. Determinism is always on.
//!
//! ## Safety & Unsafe Confinement
//!
//! `baryx-core` is one of only two workspace library crates permitted to contain `unsafe`
//! code (11 of 13 Baryx workspace libraries enforce `#![forbid(unsafe_code)]`). All
//! `unsafe` code in this crate is mechanically confined by `ci/check_boundaries.py` to
//! [disjoint]:
//!
//! - Graph-colored parallel state gather/scatter (`DisjointBodyStates`, `DisjointColorSlice`)
//!   downgrades `&mut [T]` to `&[UnsafeCell<T>]` before dispatch and performs raw-pointer-only
//!   reads/writes—never materializing overlapping `&mut T`—after `DisjointVerifier` proves
//!   bounds and whole-color dynamic-index uniqueness across all batches.
//! - Contiguous dense-slice chunking and the lock-free resident thread pool
//!   (`ResidentThreadPool`) enforce capped atomic chunk claims and strict fork-join
//!   synchronization before returning control to callers.
//!
//! Every `unsafe` block carries a `// SAFETY:` proof (`undocumented_unsafe_blocks` and
//! `unsafe_op_in_unsafe_fn` are denied), and the module is continuously audited under
//! `cargo +nightly miri test --locked --lib -p verim -p baryx-core`.
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `glam` | Provide component conversions at the math boundary. |
//! | `bytemuck` | Implement `Pod` and `Zeroable` for supported plain data types. |
//! | `serde` | Enable `no_std` zero-allocation `Serialize`/`Deserialize` on `verim` math types. |
//!
//! [Guide](https://frankorz.com/baryx/) | [Workspace architecture](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md)

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://frankorz.com/baryx/mark.svg")]
#![doc(html_favicon_url = "https://frankorz.com/baryx/mark.svg")]
#![warn(missing_docs)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod binary;
pub mod dim;
pub mod disjoint;
pub mod events;
pub mod extension;
pub use extension::RollbackParticipant;
/// Maximum scalar rows in a 3D user constraint block.
pub const MAX_USER_CONSTRAINT_ROWS_3D: usize = 136;
const _: () = assert!(MAX_USER_CONSTRAINT_ROWS_3D == 136);
pub mod graph;
pub mod island;
pub mod material;
pub use material::CoefficientCombineRule;
pub mod pair_table;
pub mod reconcile;
pub use reconcile::{BodyChangeFlags, ReconcileOutcome, ReconcilePolicy};
pub mod rollback;
pub mod scheduler;
pub mod solver_sets;

/// How a host fluid buoyancy sample interacts with a sleeping island.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BuoyancyWakePolicy {
    /// Leave equilibrated bodies parked until their environment changes.
    #[default]
    PreserveSleep,
    /// Wake a submerged body after a change of level or current.
    Wake,
}

/// Stable registration key for a custom/user constraint block.
///
/// Keys are never reused along one simulation timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Ord, PartialOrd, Hash)]
pub struct UserConstraintId(u64, u64, u64);

/// Process-local binding identity, excluded from simulation ordering and wire state.
#[derive(Debug)]
pub struct ConstraintOwner(u64);
impl Default for ConstraintOwner {
    fn default() -> Self {
        Self(fresh_binding())
    }
}
fn fresh_binding() -> u64 {
    use ::core::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}
impl ConstraintOwner {
    /// Issue a new handle even when a discarded timeline used this ordinal.
    pub fn bind(&self, raw: u64) -> UserConstraintId {
        UserConstraintId(raw, self.0, fresh_binding())
    }
    /// Preserve same-world bindings and isolate imported snapshots.
    pub fn adopt(&self, id: &mut UserConstraintId) {
        if id.1 != self.0 {
            *id = self.bind(id.raw());
        }
    }
}

impl UserConstraintId {
    /// Constructs an unbound timeline key. Resolve it in the receiving world before use.
    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw, 0, 0)
    }

    /// Returns the monotonic raw identifier.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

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
    /// Apply the policy.
    pub fn accepts(self, sensor: bool) -> bool {
        if sensor {
            self != Self::Exclude
        } else {
            self != Self::Only
        }
    }
}
/// Coloring scheme for debug-drawn bodies and shapes.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum DebugColorMode {
    /// Color rigid bodies by mobility class (static, kinematic, dynamic).
    #[default]
    MotionType,
    /// Color rigid bodies by activity state (awake, sleeping, disabled, static).
    SleepState,
    /// Color dynamic bodies by their deterministic simulation island identifier.
    Island,
    /// Color shapes by their underlying collision primitive type.
    ShapeType,
}

/// Rendering style applied to rigid body and sensor shapes.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum DebugShapeMode {
    /// Emit wireframe outlines via `line()` only (default for backward compatibility).
    #[default]
    Wireframe,
    /// Emit outward-wound triangles via `triangle()` without shape wireframes.
    Solid,
    /// Emit both outward-wound triangles and wireframe outlines (e.g. X-Ray or shaded + edges).
    SolidWithWireframe,
}

impl DebugShapeMode {
    /// Whether this mode emits shape wireframe lines.
    pub const fn draws_wireframe(self) -> bool {
        matches!(self, Self::Wireframe | Self::SolidWithWireframe)
    }

    /// Whether this mode emits solid shape triangles.
    pub const fn draws_solid(self) -> bool {
        matches!(self, Self::Solid | Self::SolidWithWireframe)
    }
}

/// Select geometry to emit to a host debug renderer.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct DebugDrawFlags {
    /// Rigid origins and shape geometry (wireframe and/or solid per [`Self::shape_mode`]).
    pub bodies: bool,
    /// Trigger shape geometry.
    pub sensors: bool,
    /// Joint anchors and connections.
    pub joints: bool,
    /// Contact witnesses and normals.
    pub contacts: bool,
    /// Tight shape bounds.
    pub aabbs: bool,
    /// Published broadphase hierarchy.
    pub bvh: bool,
    /// Coloring scheme applied to rigid body shapes.
    pub color_mode: DebugColorMode,
    /// Rendering style (wireframe, solid, or both) applied to body and sensor shapes.
    pub shape_mode: DebugShapeMode,
    /// Body center-of-mass cross or triad markers.
    pub center_of_mass: bool,
    /// Linear velocity arrows originating at body centers of mass.
    pub velocities: bool,
    /// Joint angular arcs, prismatic rails, and swing-twist limit cones.
    pub joint_limits: bool,
    /// Contact normal and friction impulse arrows scaled by solved impulse.
    pub contact_impulses: bool,
    /// Bounds of mounted static streaming chunks.
    pub streaming_chunks: bool,
    /// Surface velocity arrows from the latest contact edits.
    pub surface_motion: bool,
    /// Color constraints by deterministic solver graph color instead of fixed layer colors.
    pub graph_colors: bool,
    /// Reduced-coordinate articulation link frames, parent-child bones, and joint axes.
    pub articulations: bool,
}
impl DebugDrawFlags {
    /// Draw every layer using the default [`DebugColorMode::MotionType`] palette and
    /// [`DebugShapeMode::SolidWithWireframe`].
    pub const ALL: Self = Self {
        bodies: true,
        sensors: true,
        joints: true,
        contacts: true,
        aabbs: true,
        bvh: true,
        color_mode: DebugColorMode::MotionType,
        shape_mode: DebugShapeMode::SolidWithWireframe,
        center_of_mass: true,
        velocities: true,
        joint_limits: true,
        contact_impulses: true,
        streaming_chunks: true,
        surface_motion: true,
        graph_colors: true,
        articulations: true,
    };
}

/// Sorted, generation-aware collision exclusions shared by snapshot roots.
#[derive(Clone, Debug, Default)]
pub struct IgnoredPairs(alloc::sync::Arc<PairDirectory>);
use baryx_foundation::id::BodyId;
#[derive(Clone, Debug, Default)]
struct PairDirectory {
    pairs: alloc::vec::Vec<(BodyId, BodyId)>,
    masks: alloc::vec::Vec<u64>,
}
impl IgnoredPairs {
    /// Whether two snapshots still share the same exclusion directory.
    pub fn shares_root(&self, other: &Self) -> bool {
        alloc::sync::Arc::ptr_eq(&self.0, &other.0)
    }
    /// Canonical union of all layers.
    pub fn entries(&self) -> &[(BodyId, BodyId)] {
        &self.0.pairs
    }
    /// Source bits parallel to the sorted entries. Bit zero belongs to the host.
    pub fn masks(&self) -> &[u64] {
        &self.0.masks
    }
    /// All owners of a pair, in either order.
    pub fn mask(&self, a: BodyId, b: BodyId) -> u64 {
        self.entries()
            .binary_search(&(a.min(b), a.max(b)))
            .map_or(0, |i| self.0.masks[i])
    }
    /// Test the union of all exclusions.
    pub fn contains(&self, a: BodyId, b: BodyId) -> bool {
        self.mask(a, b) != 0
    }
    /// Change the host layer only.
    pub fn set(&mut self, a: BodyId, b: BodyId, value: bool) {
        let old = self.mask(a, b);
        self.set_mask(a, b, if value { old | 1 } else { old & !1 });
    }
    /// Install the complete validated source mask for a pair.
    pub fn set_mask(&mut self, a: BodyId, b: BodyId, mask: u64) {
        let key = (a.min(b), a.max(b));
        match self.entries().binary_search(&key) {
            Ok(i) if mask != self.0.masks[i] => {
                let d = alloc::sync::Arc::make_mut(&mut self.0);
                if mask == 0 {
                    d.pairs.remove(i);
                    d.masks.remove(i);
                } else {
                    d.masks[i] = mask;
                }
            }
            Err(i) if mask != 0 => {
                let d = alloc::sync::Arc::make_mut(&mut self.0);
                d.pairs.insert(i, key);
                d.masks.insert(i, mask);
            }
            _ => {}
        }
    }
    /// Release all layers for a retired generation.
    pub fn retire(&mut self, id: BodyId) {
        if self.entries().iter().any(|&(a, b)| a == id || b == id) {
            let d = alloc::sync::Arc::make_mut(&mut self.0);
            let mut i = 0;
            d.pairs.retain(|&(a, b)| {
                let keep = a != id && b != id;
                if !keep {
                    d.masks[i] = 0;
                }
                i += 1;
                keep
            });
            d.masks.retain(|&m| m != 0);
        }
    }
    /// Encode host-only pairs in their original format. Reversed endpoints
    /// introduce a non-default mask, impossible in a legacy sorted pair.
    pub fn encode_binary(
        &self,
        w: &mut baryx_foundation::binary::BinaryWriter<'_>,
    ) -> Result<(), PhysicsError> {
        w.u64(self.entries().len() as u64)?;
        for (&(a, b), &mask) in self.entries().iter().zip(self.masks()) {
            if mask == 1 {
                w.u64(a.raw())?;
                w.u64(b.raw())?;
            } else {
                w.u64(b.raw())?;
                w.u64(a.raw())?;
                w.u64(mask)?;
            }
        }
        Ok(())
    }
    /// Read the ownership suffix and normalize the pair before ordering checks.
    pub fn decode_pair(
        a: BodyId,
        b: BodyId,
        r: &mut baryx_foundation::binary::BinaryReader<'_>,
    ) -> Result<(BodyId, BodyId, u64), PhysicsError> {
        if a <= b {
            return Ok((a, b, 1));
        }
        let mask = r.u64()?;
        if mask < 2 {
            return Err(PhysicsError::BinaryMalformed);
        }
        Ok((b, a, mask))
    }
    /// Include ownership while preserving legacy host-only hashes.
    pub fn encode_canonical(&self, h: &mut baryx_foundation::hash::CanonicalHasher) {
        if !self.entries().is_empty() {
            h.push_u32(0x50414952);
            h.push_u64(self.entries().len() as u64);
            for (&(a, b), &mask) in self.entries().iter().zip(self.masks()) {
                if mask == 1 {
                    h.push_u64(a.raw());
                    h.push_u64(b.raw());
                } else {
                    h.push_u64(b.raw());
                    h.push_u64(a.raw());
                    h.push_u64(mask);
                }
            }
        }
    }
}
