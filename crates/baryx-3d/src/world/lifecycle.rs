use super::*;

impl<P: WorldPos3> World3dCore<P> {
    /// Retire a registered extension and its owner validator together. Existing
    /// snapshots require the same extension topology to be restored.
    pub fn unregister_extension(&mut self, id: u32) -> Res {
        let index = self
            .extensions
            .binary_search_by_key(&id, |e| e.extension_id())
            .map_err(|_| PhysicsError::InvalidHandle)?;
        self.extensions.remove(index);
        self.owner_checks.remove(index);
        Ok(())
    }

    /// Empty world with Earth gravity along negative Y.
    pub fn new() -> Self {
        Self::default()
    }
    /// Build a world with validated parameters.
    pub fn try_with_config(gravity: Vec3, c: SolverConfig) -> Res<Self> {
        let mut w = Self::new();
        w.set_gravity(gravity)?;
        w.set_config(c)?;
        Ok(w)
    }
    /// Current step settings.
    pub fn config(&self) -> &SolverConfig {
        &self.s.config
    }
    /// Validate and apply solver settings.
    pub fn set_config(&mut self, c: SolverConfig) -> Res {
        c.validate()?;
        if self.limits.is_some() && self.s.config.speculative_distance != c.speculative_distance {
            for i in 0..self.s.ids.shape.high_water_mark() {
                let sh = self.s.by_index(i as u32);
                if sh.proxy_owner == ProxyOwner::Inactive {
                    self.shape_mut(sh.id)?;
                }
            }
        }
        if !c.enable_sleeping && self.s.config.enable_sleeping {
            self.wake_all()?;
        }
        let changed = self.s.config.speculative_distance != c.speculative_distance;
        self.s.config = c;
        if changed {
            self.refresh_all()?;
        }
        Ok(())
    }
    /// Gravity acceleration.
    pub fn gravity(&self) -> Vec3 {
        self.s.gravity
    }
    /// Update world gravity.
    pub fn set_gravity(&mut self, v: Vec3) -> Res {
        finite(v.is_finite())?;
        if self.s.gravity != v {
            self.wake_all()?;
            for body in &mut self.s.sets.awake_set.sims {
                body.sleep = 0.;
            }
            #[cfg(feature = "articulation")]
            self.s.trees.wake_all();
            self.s.gravity = v;
        }
        Ok(())
    }
    /// Runtime solver backend and width.
    pub fn provenance(&self) -> Provenance {
        runtime_provenance(solver_mode(self.s.config.simd_mode))
    }
    /// Completed fixed ticks.
    pub fn step_index(&self) -> u64 {
        self.s.tick
    }
    /// Number of live bodies.
    pub fn body_count(&self) -> usize {
        self.s.ids.body.live_count()
    }
    /// Number of dynamic awake bodies.
    pub fn awake_dynamic_body_count(&self) -> usize {
        self.s
            .sets
            .awake_set
            .sims
            .iter()
            .filter(|b| {
                self.s
                    .slot(b.id)
                    .is_ok_and(|s| s.body_type() == BodyType::Dynamic)
            })
            .count()
    }
    /// Last completed event stream.
    pub fn events(&self) -> &StepEvents {
        &self.events
    }
    /// Joint failures published by the last completed step.
    pub fn broken_joints(&self) -> &[JointBrokenEvent] {
        &self.events.broken_joints
    }
    /// Last diagnostic checkpoints, empty when tracing is off.
    pub fn last_determinism_log(&self) -> &DeterminismLog {
        &self.log
    }
}

/// Per-step observations excluded from snapshots and deterministic state.
#[derive(Default, Clone, Debug)]
pub struct StepProfile3d {
    pub(super) clock: Option<fn() -> u64>,
    pub(super) last: u64,
    /// Wall time in nanoseconds indexed by [Self::PHASES].
    pub nanos: [u64; 10],
    /// Tight proxy pairs including the speculative margin before narrow phase.
    pub candidates: usize,
    /// Pairs reaching geometry tests.
    pub tight: usize,
    /// Sum of worker nanoseconds spent in the general box/box narrow phase.
    pub box_nanos: u64,
    /// Full box/box geometry calls, excluding the aligned-face fast path.
    pub box_pairs: usize,
    /// Number of components whose edges were traversed for a split.
    pub splits: usize,
    /// Number of edges visited to establish island connectivity.
    pub links: usize,
    /// Nonempty manifolds.
    pub active: usize,
    /// The canonical coloring and packed lane plan both matched this step.
    pub reused_solver_plan: bool,
    /// Serial dynamic contact constraints.
    pub overflow: usize,
    /// Inactive proxy lookups during tight candidate filtering, including static supports.
    pub inactive_touches: usize,
    /// Loaded patches transferred to a different manifold count before solving.
    pub warm_transfers: usize,
    /// Deepest detected contact in metres, sampled before integration.
    pub penetration: f32,
}
impl StepProfile3d {
    /// Non-overlapping wall clock intervals, accumulated across wake retries.
    pub const PHASES: [&'static str; 10] = [
        "publish",
        "narrow",
        "merge",
        "graph",
        "prepare_verify",
        "solve",
        "store",
        "finalize",
        "republish",
        "events",
    ];
    pub(super) fn begin(&mut self) {
        self.inactive_touches = 0;
        self.warm_transfers = 0;
        if let Some(clock) = self.clock {
            self.nanos.fill(0);
            self.last = clock();
        }
    }
    pub(super) fn mark(&mut self, i: usize) {
        if let Some(clock) = self.clock {
            let t = clock();
            self.nanos[i] += t.saturating_sub(self.last);
            self.last = t;
        }
    }
}
