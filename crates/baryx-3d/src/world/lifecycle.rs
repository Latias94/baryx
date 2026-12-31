use super::*;

impl<P: WorldPos3> World3dCore<P> {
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
        check(c.contact_hertz > 0.)?;
        if self.limits.is_some() && self.s.config.speculative_distance != c.speculative_distance {
            for i in 0..self.s.ids.shape.high_water_mark() {
                let sh = self.s.by_index(i as u32);
                if sh.proxy_owner.cold() {
                    self.shape_mut(sh.id)?;
                }
            }
        }
        if !c.enable_sleeping && self.s.config.enable_sleeping {
            self.wake_all()?;
        }
        let changed = self.s.config.speculative_distance != c.speculative_distance;
        self.s.config = c;
        self.layers.awake.set_margin(c.awake_bvh_margin());
        if changed {
            self.refresh_all()?;
        }
        Ok(())
    }
    /// Toggles [`SolverConfig::enable_determinism_log`] in O(1) without re-validating
    /// solver parameters or refreshing broadphase proxies.
    #[inline]
    pub fn set_determinism_log_enabled(&mut self, enabled: bool) {
        self.s.config.enable_determinism_log = enabled;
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
                body.reset_sleep();
            }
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
    pub(super) ccd_nanos: u64,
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
    /// Number of canonical constraint rows retained without recoloring.
    pub reused_color_rows: usize,
    /// Persistent multi-manifold pairs refreshed in their existing slabs.
    pub refreshed_slabs: usize,
    /// Box pairs whose exact geometric inputs matched a previous query.
    pub recycled_boxes: usize,
    /// Number of independent groups executed in the local solver wave.
    pub island_groups: usize,
    /// Serial dynamic contact constraints.
    pub overflow: usize,
    /// Inactive proxy lookups during tight candidate filtering, including static supports.
    pub inactive_touches: usize,
    /// Loaded patches transferred across subshapes or to a different manifold count before solving.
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
    /// Broadphase proxy publication in nanoseconds.
    pub fn broadphase_ns(&self) -> u64 {
        self.nanos[0]
    }
    /// Narrowphase collision detection in nanoseconds.
    pub fn narrowphase_ns(&self) -> u64 {
        self.nanos[1]
    }
    /// Solver execution in nanoseconds.
    pub fn solver_ns(&self) -> u64 {
        self.nanos[5]
    }
    /// Updated query publication in nanoseconds.
    pub fn republish_ns(&self) -> u64 {
        self.nanos[8]
    }
    /// Saturating sum of non-overlapping phases in nanoseconds.
    pub fn total_ns(&self) -> u64 {
        self.nanos.iter().copied().fold(0, u64::saturating_add)
    }
    /// Broadphase proxy publication in microseconds.
    pub fn broadphase_us(&self) -> f64 {
        self.nanos[0] as f64 / 1000.
    }
    /// Narrowphase collision detection in microseconds.
    pub fn narrowphase_us(&self) -> f64 {
        self.nanos[1] as f64 / 1000.
    }
    /// Contact merge and island maintenance in microseconds.
    pub fn islands_us(&self) -> f64 {
        self.nanos[2] as f64 / 1000.
    }
    /// Constraint graph and body preparation in microseconds.
    pub fn graph_us(&self) -> f64 {
        self.nanos[3] as f64 / 1000.
    }
    /// Solver plan preparation and verification in microseconds.
    pub fn prepare_verify_us(&self) -> f64 {
        self.nanos[4] as f64 / 1000.
    }
    /// Solver execution in microseconds, excluding preparation and storage.
    pub fn solver_us(&self) -> f64 {
        self.nanos[5] as f64 / 1000.
    }
    /// Ordered solver writeback in microseconds.
    pub fn store_us(&self) -> f64 {
        self.nanos[6] as f64 / 1000.
    }
    /// Body finalization and sleep in microseconds, including CCD.
    pub fn finalize_us(&self) -> f64 {
        self.nanos[7] as f64 / 1000.
    }
    /// Updated query publication in microseconds.
    pub fn republish_us(&self) -> f64 {
        self.nanos[8] as f64 / 1000.
    }
    /// Event and move publication in microseconds.
    pub fn events_us(&self) -> f64 {
        self.nanos[9] as f64 / 1000.
    }
    /// Time in rigid and sensor sweep passes, already included in [Self::finalize_us].
    pub fn ccd_us(&self) -> f64 {
        self.ccd_nanos as f64 / 1000.
    }
    /// Sum of non-overlapping wall-clock phases in microseconds.
    pub fn total_us(&self) -> f64 {
        self.nanos.iter().map(|&n| n as f64).sum::<f64>() / 1000.
    }

    pub(super) fn begin(&mut self) {
        self.links = 0;
        self.splits = 0;
        self.ccd_nanos = 0;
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

impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn time_ccd<T>(&mut self, pass: impl FnOnce(&mut Self) -> Res<T>) -> Res<T> {
        let Some(clock) = self.profile.clock else {
            return pass(self);
        };
        let start = clock();
        let result = pass(self);
        self.profile.ccd_nanos += clock().saturating_sub(start);
        result
    }
}

#[test]
fn island_counters_start_each_step_at_zero() {
    let mut profile = StepProfile3d {
        links: 7,
        splits: 3,
        ..Default::default()
    };
    profile.begin();
    assert_eq!((profile.links, profile.splits), (0, 0));
}

#[test]
fn profile_accessors_keep_ccd_within_finalize() {
    let p = StepProfile3d {
        nanos: [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        ccd_nanos: 250,
        ..Default::default()
    };
    assert_eq!(
        [
            p.broadphase_us(),
            p.narrowphase_us(),
            p.islands_us(),
            p.graph_us(),
            p.prepare_verify_us(),
            p.solver_us(),
            p.store_us(),
            p.finalize_us(),
            p.republish_us(),
            p.events_us()
        ],
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]
    );
    assert_eq!(p.ccd_us(), 0.25);
    assert_eq!(p.total_us(), 5.5);
}

#[test]
fn nanosecond_accessors_preserve_integer_precision_and_saturate() {
    let p = StepProfile3d {
        nanos: [u64::MAX - 2, 3, 0, 0, 0, 5, 0, 0, 7, 0],
        ..Default::default()
    };
    assert_eq!(
        [
            p.broadphase_ns(),
            p.narrowphase_ns(),
            p.solver_ns(),
            p.republish_ns(),
            p.total_ns()
        ],
        [u64::MAX - 2, 3, 5, 7, u64::MAX]
    );
}
