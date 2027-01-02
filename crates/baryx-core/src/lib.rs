//! Dimension-independent scheduling, solver graphs, events and rollback.
//!
//! Use this crate directly to implement a host [scheduler::TaskScheduler], compose read-only
//! contact filters ([PureParallelContactFilter], [FilterAnd], [AllFilters], [GroupFilterTable],
//! [GroupFilterTag]), configure deterministic contact hooks via [hooks] ([ContactHookScope] /
//! [ContactHookScope::OptInShapes], [ContactResponseMode], [ContactMassScale]), integrate
//! host-owned controllers via zero-lock [RollbackParticipant], or manage [rollback::RollbackRing]
//! slots. Both engines build on this layer and their own geometry crate. Core depends only on
//! `baryx-foundation` and has no concrete world.
//!
//! ## Execution contract
//!
//! Dispatch each logical worker exactly once and join before returning. Constraint colors
//! and input order stay independent of lane width and worker count. Preallocate rollback
//! slots before play. Use [rollback::DigestMode::ExactInternal] to compare full replay
//! state, including contact caches, and [rollback::DigestMode::Semantic] for observable motion.
//!
//! ## Reconciliation and transactions
//!
//! Set [ReconcilePolicy::on_exceed_threshold] to [OverThresholdAction::RejectWithoutMutation]
//! when the host needs to rewind on large corrections. [ReconcileOutcome::ExceededThreshold]
//! leaves the prediction intact. For atomic world edits, [TransactionError::Operation] carries
//! the host error after a successful rollback. [TransactionError::RescueFailed] carries both
//! errors and requires the host to stop using the damaged state.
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
#[doc(hidden)]
pub mod capacity;
mod debug_draw;
pub use debug_draw::{DebugColorMode, DebugDrawFlags, DebugShapeMode};
mod diff;
pub use diff::{DiffValue, SleepTransition};
pub mod disjoint;
pub mod events;
mod filter;
pub use events::PureParallelContactFilter;
pub use filter::{AllFilters, FilterAnd, GroupFilterTable, GroupFilterTag};
pub mod extension;
pub use extension::RollbackParticipant;
/// Maximum scalar rows in a 3D user constraint block.
pub const MAX_USER_CONSTRAINT_ROWS_3D: usize = 136;
const _: () = assert!(MAX_USER_CONSTRAINT_ROWS_3D == 136);
pub mod graph;
pub mod hooks;
pub use hooks::{ContactHookScope, ContactMassScale, ContactResponseMode};
mod ignored_pairs;
pub use ignored_pairs::IgnoredPairs;
pub mod island;
pub mod material;
pub use material::CoefficientCombineRule;

/// Pure surface coefficient callback in canonical shape order, with each shape's user data.
pub type MaterialCombiner = fn(f32, u64, f32, u64) -> f32;
pub mod pair_table;
pub mod reconcile;
pub use reconcile::{
    BodyChangeFlags, OverThresholdAction, ReconcileOutcome, ReconcilePolicy, TransactionError,
};
pub mod rollback;
pub mod scheduler;
#[doc(hidden)]
pub mod sleep;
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
/// Keys are never reused along one simulation timeline. Equality includes the
/// process-local binding. Different bindings of the same ordinal are incomparable.
/// Use [Self::raw] for deterministic sorting within a timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UserConstraintId(u64, u64, u64);

impl PartialOrd for UserConstraintId {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        match self.raw().cmp(&other.raw()) {
            core::cmp::Ordering::Equal if self != other => None,
            order => Some(order),
        }
    }
}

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
    // A wrapped counter must never issue the reserved unbound identity.
    loop {
        let binding = NEXT.fetch_add(1, Ordering::Relaxed);
        if binding != 0 {
            return binding;
        }
    }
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

#[cfg(test)]
#[test]
fn constraint_order_key_survives_rebinding_without_aliasing_handles() {
    let owner = ConstraintOwner::default();
    let original = owner.bind(7);
    let mut adopted = original;
    owner.adopt(&mut adopted);
    assert_eq!(adopted, original);
    ConstraintOwner::default().adopt(&mut adopted);
    assert_eq!(adopted.raw(), original.raw());
    assert_ne!(adopted, original);
    assert_eq!(
        original.partial_cmp(&original),
        Some(core::cmp::Ordering::Equal)
    );
    assert_eq!(adopted.partial_cmp(&original), None);
    assert_eq!(original.partial_cmp(&adopted), None);
    assert!(owner.bind(6) < adopted && adopted < owner.bind(8));
    assert_ne!(owner.bind(7), original);
    assert_ne!(adopted, UserConstraintId::from_raw(7));
}
