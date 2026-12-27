//! Zero-cost modular extension seams (`WorldExtension` & `UserConstraint`, ADR-0008).

use crate::{graph::SolverOwner, solver_sets::Softness};
use baryx_foundation::error::PhysicsError;
use baryx_foundation::hash::CanonicalHasher;
use baryx_foundation::id::BodyId;
use baryx_foundation::math::{DVec3, Vec2};

/// Fallible rollback contract for host-owned simulation state.
pub trait RollbackParticipant<P> {
    /// Append a complete checkpoint to reusable storage.
    fn capture_state(&self, out: &mut alloc::vec::Vec<u8>);
    /// Validate a detached payload before committing a restore.
    fn validate_state(&self, bytes: &[u8]) -> Result<(), PhysicsError>;
    /// Install a checkpoint, rejecting incompatible state.
    fn restore_state(&mut self, bytes: &[u8]) -> Result<(), PhysicsError>;
    /// Rebase cached coordinates.
    fn shift_origin(&mut self, delta: P) -> Result<(), PhysicsError>;
    /// Hash simulation-affecting state in canonical order.
    fn encode_deterministic(&self, hasher: &mut CanonicalHasher);
}

/// Lifecycle contract allowing external gameplay modules (`character`, `vehicle`, `ragdoll`,
/// `one-way`, `areas`, or custom host physics) to participate automatically in Two-Tier CoW
/// rollback snapshots, floating-origin shifts, and canonical digests.
pub trait WorldExtension {
    /// Unique stable identifier for snapshot framing.
    fn extension_id(&self) -> u32;

    /// Snapshot schema, incremented whenever the payload layout changes.
    fn schema_version(&self) -> u32 {
        1
    }

    /// Rebase any cached 2D world coordinates.
    fn on_shift_origin_2d(&mut self, _delta: Vec2) -> Result<(), PhysicsError> {
        Ok(())
    }

    /// Rebase any cached 3D world coordinates.
    fn on_shift_origin_3d(&mut self, _delta: DVec3) -> Result<(), PhysicsError> {
        Ok(())
    }

    /// Captures Tier-1 POD extension state into a reusable byte buffer without heap churn.
    fn capture_tier1(&self, out: &mut alloc::vec::Vec<u8>);

    /// Restores Tier-1 POD extension state from a previously captured byte slice.
    fn restore_tier1(&mut self, bytes: &[u8]) -> Result<(), PhysicsError>;

    /// Appends all simulation-affecting state after the host's ID and schema framing.
    fn encode_deterministic(&self, hasher: &mut CanonicalHasher);
}

/// Scalar row coefficients. Dimension-specific implementations retain the Jacobians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConstraintRow {
    /// Inverse effective inertia along the row.
    pub effective_mass: f32,
    /// Target velocity correction.
    pub bias: f32,
    /// Compliance coefficients.
    pub softness: Softness,
    /// Lower impulse limit.
    pub min_impulse: f32,
    /// Upper impulse limit.
    pub max_impulse: f32,
    /// Warm start and running impulse.
    pub impulse: f32,
}

/// Execution context for one ordered block of scalar rows.
///
/// ```compile_fail,E0616
/// use baryx_core::extension::ConstraintStageContext;
/// fn replace(ctx: &mut ConstraintStageContext<'_>) {
///     ctx.rows = &mut [];
/// }
/// ```
pub struct ConstraintStageContext<'a> {
    /// Simulation tick.
    pub step: u64,
    /// Substep ordinal.
    pub substep: u32,
    /// Duration of one substep.
    pub h: f32,
    /// Stable block ordinal for multi-block constraints.
    pub block_order: u32,
    /// True for biased push, false for unbiased relaxation.
    pub use_bias: bool,
    /// Reusable scalar row storage owned by the solver.
    supports: &'a [BodyId],
    rows: &'a mut [ConstraintRow],
}
impl<'a> ConstraintStageContext<'a> {
    /// Borrow the host's active rows for one callback.
    pub fn new(
        step: u64,
        substep: u32,
        h: f32,
        block_order: u32,
        use_bias: bool,
        rows: &'a mut [ConstraintRow],
    ) -> Self {
        Self {
            step,
            substep,
            h,
            block_order,
            use_bias,
            supports: &[],
            rows,
        }
    }
    /// Bind the awake transient participants in solver order.
    pub fn with_live_supports(mut self, supports: &'a [BodyId]) -> Self {
        self.supports = supports;
        self
    }
    /// Sorted unique awake dynamic supports, excluding permanent endpoints.
    pub fn live_supports(&self) -> &[BodyId] {
        self.supports
    }
    /// Inspect the active rows.
    pub fn rows(&self) -> &[ConstraintRow] {
        self.rows
    }
    /// Edit row values without exposing the host's slice binding.
    pub fn rows_mut(&mut self) -> &mut [ConstraintRow] {
        self.rows
    }
}

/// Seven-stage custom constraint lifecycle (ADR-0012).
pub trait UserConstraint {
    /// Returns the slice of bodies coupled by this constraint for graph coloring and islands.
    fn bodies(&self) -> &[BodyId];
    /// Declares additional shared write domains before coloring.
    fn collect_dependencies(&self, _owners: &mut alloc::vec::Vec<SolverOwner>) {}
    /// Initializes the step's persistent row data.
    fn prepare_step(&mut self, _ctx: &mut ConstraintStageContext<'_>) {}
    /// Refreshes Jacobians, bias, softness and limits.
    fn prepare_substep(&mut self, _ctx: &mut ConstraintStageContext<'_>) {}
    /// Applies cached impulses.
    fn warm_start(&mut self, _ctx: &mut ConstraintStageContext<'_>) {}
    /// Executes the current biased or unbiased pass.
    fn solve_rows(&mut self, _ctx: &mut ConstraintStageContext<'_>) {}
    /// Persists impulses for the next step and rollback.
    fn store_impulses(&mut self, _ctx: &ConstraintStageContext<'_>) {}
    /// Releases dependencies on detach or destruction.
    fn on_removed(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    struct Counter(u32);
    impl WorldExtension for Counter {
        fn extension_id(&self) -> u32 {
            7
        }
        fn capture_tier1(&self, out: &mut Vec<u8>) {
            out.extend_from_slice(&self.0.to_le_bytes());
        }
        fn restore_tier1(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
            self.0 = u32::from_le_bytes(bytes.try_into().map_err(|_| PhysicsError::InvalidHandle)?);
            Ok(())
        }
        fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
            hasher.push_u32(self.0);
        }
    }
    impl UserConstraint for Counter {
        fn bodies(&self) -> &[BodyId] {
            &[]
        }
    }
    #[test]
    fn versioned_extension_restores_digest_and_optional_hooks() {
        let mut c = Counter(91);
        let mut bytes = Vec::with_capacity(4);
        let digest = |ext: &dyn WorldExtension| {
            let mut h = CanonicalHasher::new("extension.test");
            h.push_u32(ext.extension_id());
            h.push_u32(ext.schema_version());
            ext.encode_deterministic(&mut h);
            h.finalize()
        };
        let original = digest(&c);
        c.capture_tier1(&mut bytes);
        c.0 = 0;
        assert_ne!(original, digest(&c));
        assert!(c.restore_tier1(&bytes[..3]).is_err());
        c.restore_tier1(&bytes).unwrap();
        c.on_shift_origin_2d(Vec2::ZERO).unwrap();
        c.on_shift_origin_3d(DVec3::ZERO).unwrap();
        let mut rows = [ConstraintRow::default(); 6];
        let mut ctx = ConstraintStageContext::new(0, 0, 0.01, 0, true, &mut rows);
        c.collect_dependencies(&mut Vec::new());
        c.prepare_step(&mut ctx);
        c.prepare_substep(&mut ctx);
        c.warm_start(&mut ctx);
        c.solve_rows(&mut ctx);
        c.store_impulses(&ctx);
        c.on_removed();
        assert_eq!(original, digest(&c));
    }
}
