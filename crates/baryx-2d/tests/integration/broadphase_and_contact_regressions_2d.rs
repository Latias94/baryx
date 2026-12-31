//! Comprehensive cross-audit regression suite for `baryx-2d` covering every
//! confirmed P0, P1, and P2 finding (Findings 1–7 and 9; Finding 8 is covered in
//! `baryx-geom2d::decomp::tests`).

use std::sync::atomic::{AtomicUsize, Ordering};

use baryx_2d::{
    core::{
        extension::{ConstraintStageContext, UserConstraint},
        graph::SolverOwner,
        solver_sets::Softness,
    },
    foundation::hash::CanonicalHasher,
    prelude::*,
};

const DT: f32 = 1.0 / 60.0;

fn box_desc(hx: f32, hy: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(hx, hy)).unwrap()))
}

fn circle_desc(r: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(r).unwrap()))
}

fn step_pull(w: &mut World2d, dt: f32, max_units: usize) -> Result<(), PhysicsError> {
    let mut step = w.begin_step(dt)?;
    while step.continue_step_batched(max_units)? {}
    step.finish_step()
}

// ============================================================================
// Shared test custom constraints, codecs, extensions, and hooks
// ============================================================================

#[derive(Clone)]
struct SimplePushCustom {
    bodies: [BodyId; 1],
    support: Option<BodyId>,
    force_y: f32,
}

impl UserConstraint for SimplePushCustom {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn collect_dependencies(&self, out: &mut Vec<SolverOwner>) {
        out.push(SolverOwner::Rigid(self.bodies[0].index));
        if let Some(sup) = self.support {
            out.push(SolverOwner::Rigid(sup.index));
        }
    }

    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let row = &mut ctx.rows_mut()[0];
        row.effective_mass = 1.0;
        row.bias = 0.0;
        row.min_impulse = -100.0;
        row.max_impulse = 100.0;
        row.softness = Softness::RIGID;
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        ctx.rows_mut()[0].impulse = self.force_y * ctx.h;
    }
}

impl UserConstraint2d for SimplePushCustom {
    fn prevents_sleep(&self) -> bool {
        self.force_y != 0.0
    }

    fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        if let Some(sup) = self.support {
            out.push(sup);
        }
    }

    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec2, f32) {
        if body == self.bodies[0] {
            (Vec2::Y, 0.0)
        } else {
            (Vec2::ZERO, 0.0)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.bodies[0].raw());
        h.push_u64(self.support.map_or(0, |b| b.raw()));
        h.push_f32(self.force_y)
    }
}

struct SimplePushCodec;

impl UserConstraintCodec2d for SimplePushCodec {
    fn codec_id(&self) -> u32 {
        0x5732_0001
    }

    fn schema_version(&self) -> u32 {
        1
    }

    fn validate_payload(&self, bytes: &[u8]) -> Result<(), PhysicsError> {
        if bytes.len() != 12 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let f = f32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if !f.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(())
    }

    fn encode_payload(
        &self,
        object: &dyn std::any::Any,
        out: &mut Vec<u8>,
    ) -> Result<bool, PhysicsError> {
        let Some(c) = object.downcast_ref::<SimplePushCustom>() else {
            return Ok(false);
        };
        let sup_raw = c.support.map_or(u64::MAX, |b| b.raw());
        out.extend_from_slice(&sup_raw.to_le_bytes());
        out.extend_from_slice(&c.force_y.to_le_bytes());
        Ok(true)
    }

    fn decode_payload(
        &self,
        bodies: &[BodyId],
        bytes: &[u8],
    ) -> Result<DecodedConstraint2d, PhysicsError> {
        if bodies.len() != 1 || bytes.len() != 12 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let sup_raw = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let support = if sup_raw == u64::MAX {
            None
        } else {
            Some(BodyId::from_raw(
                (sup_raw >> 32) as u32,
                (sup_raw & 0xffff_ffff) as u32,
            ))
        };
        let force_y = f32::from_le_bytes(bytes[8..12].try_into().unwrap());
        Ok(DecodedConstraint2d::new(SimplePushCustom {
            bodies: [bodies[0]],
            support,
            force_y,
        }))
    }
}

#[derive(Clone)]
struct TimedWake {
    ids: Vec<BodyId>,
    wake_step: u64,
    ticks: u32,
}

impl UserConstraint2d for TimedWake {
    fn prevents_sleep(&self) -> bool {
        false
    }
    fn jacobian(&self, _: usize, id: BodyId) -> (Vec2, f32) {
        (if self.ids[0] == id { -Vec2::X } else { Vec2::X }, 0.)
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(self.ticks);
        h.push_u64(self.wake_step);
        Ok(())
    }
}

impl UserConstraint for TimedWake {
    fn bodies(&self) -> &[BodyId] {
        &self.ids
    }

    fn collect_dependencies(&self, _out: &mut Vec<SolverOwner>) {}

    fn prepare_step(&mut self, _ctx: &mut ConstraintStageContext<'_>) {
        self.ticks += 1;
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        if ctx.step == self.wake_step {
            ctx.rows_mut()[0].impulse = 0.25;
        }
    }
}

#[derive(Clone)]
struct QuarantineTriggerCustom {
    bodies: [BodyId; 2],
    explode_step: u64,
    fail_with_nan_row: bool,
}

impl UserConstraint for QuarantineTriggerCustom {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn collect_dependencies(&self, out: &mut Vec<SolverOwner>) {
        for &b in &self.bodies {
            out.push(SolverOwner::Rigid(b.index));
        }
    }

    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let row = &mut ctx.rows_mut()[0];
        row.effective_mass = 1.0;
        row.bias = if self.fail_with_nan_row {
            f32::NAN
        } else {
            0.0
        };
        row.min_impulse = -f32::MAX;
        row.max_impulse = f32::MAX;
        row.softness = Softness::RIGID;
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        if ctx.step == self.explode_step {
            // Finite push on body[1] to verify StepTrial retry rolls back any impulse
            // contaminated by body[0]'s output quarantine during `finalize_step`.
            ctx.rows_mut()[0].impulse = 1.0;
        }
    }
}

impl UserConstraint2d for QuarantineTriggerCustom {
    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec2, f32) {
        if body == self.bodies[0] {
            (Vec2::X, 0.0)
        } else if body == self.bodies[1] {
            (Vec2::Y, 0.0)
        } else {
            (Vec2::ZERO, 0.0)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.bodies[0].raw());
        h.push_u64(self.bodies[1].raw());
        h.push_u64(self.explode_step);
        h.push_u32(u32::from(self.fail_with_nan_row));
        Ok(())
    }
}

// ============================================================================
// Finding 1 [P0]: 2D Pull-Step RAII borrow guard, progress inspection,
// drop-rollback, split()/poll_batch execution, abort rejection, StepTrial parity
// ============================================================================

#[test]
fn w2_01_pull_step_raii_progress_drop_rollback_split_and_f64_parity() {
    let mut w = World2d::new();
    let ground = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    let _gs = w.attach_shape(ground, box_desc(20.0, 0.5)).unwrap();
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 1.5)))
        .unwrap();
    let _bs = w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
    let k = w
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(5.0, 1.0)))
        .unwrap();
    w.attach_shape(k, circle_desc(0.3)).unwrap();
    let _j = w
        .create_joint(JointDesc2d::distance(
            ground,
            b,
            Vec2::new(0.0, 0.0),
            Vec2::ZERO,
            2.0,
        ))
        .unwrap();
    let _cid = w
        .register_user_constraint(SimplePushCustom {
            bodies: [b],
            support: None,
            force_y: 1.0,
        })
        .unwrap();
    let _chain = w
        .attach_chain(
            ground,
            &ChainDesc2d::open(vec![Vec2::new(-10.0, -2.0), Vec2::new(10.0, -2.0)]),
        )
        .unwrap();

    // Advance one tick so previous events/moves exist.
    w.step(DT).unwrap();

    let pre_digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    let pre_moves = w.moved_bodies().to_vec();
    let cloned = w.clone();

    // 1. Mid-step RAII drop rolls back to exact pre-step committed state & clears scratch.
    {
        let mut step = w.begin_step(DT).unwrap();
        assert_eq!(step.stage_count(), 5);
        assert_eq!(step.current_stage(), 0);
        assert!(!step.is_complete() && !step.is_aborted());

        for expected_stage in [1usize, 2, 3] {
            assert!(step.continue_step().unwrap());
            assert_eq!(step.current_stage(), expected_stage);
        }
        // Advance one substep inside stage 3, then drop without calling finish_step.
        assert!(step.continue_step().unwrap());
        assert!(!step.is_complete() && !step.is_aborted());
    }
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        pre_digest
    );
    assert_eq!(w.moved_bodies(), pre_moves.as_slice());

    // 2. Even after draining all 5 stages (`is_complete() == true`), dropping without
    // calling `finish_step()` rolls back cleanly.
    {
        let mut step = w.begin_step(DT).unwrap();
        while step.continue_step_batched(2).unwrap() {}
        assert!(step.is_complete());
        assert_eq!(step.current_stage(), step.stage_count());
    }
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        pre_digest
    );
    assert_eq!(w.moved_bodies(), pre_moves.as_slice());

    // 3. `split()` abandoned batch sets `is_aborted()` and `finish_step()` rejects & rolls back.
    {
        let mut step = w.begin_step(DT).unwrap();
        {
            let (session, _exec) = step.split();
            let batch = match session.poll_batch(1) {
                baryx_2d::core::scheduler::StepBatchPoll::Work(b) => b,
                _ => panic!("expected Work from StepSession::poll_batch"),
            };
            drop(batch); // Abandon claimed batch without executing.
        }
        assert!(step.is_aborted());
        assert!(!step.is_complete());
        assert_eq!(step.finish_step(), Err(PhysicsError::InvalidParameter));
    }
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        pre_digest
    );

    // 4. `split()` bypassing executor causes `finish_step()` to reject & roll back.
    {
        let mut step = w.begin_step(DT).unwrap();
        {
            let (session, _exec) = step.split();
            while let baryx_2d::core::scheduler::StepBatchPoll::Work(batch) = session.poll_batch(64)
            {
                batch.execute(|_, _, _| {}); // Skips physical executor!
            }
        }
        assert!(!step.is_complete());
        assert_eq!(step.finish_step(), Err(PhysicsError::InvalidParameter));
    }
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        pre_digest
    );

    // 5. After drop-rollback, `split()` + `execute_batch` + `finish_step` produces 0-bit parity.
    let mut expected = cloned.clone();
    expected.step(DT).unwrap();
    {
        let mut step = w.begin_step(DT).unwrap();
        {
            let (session, exec) = step.split();
            loop {
                match session.poll_batch(2) {
                    baryx_2d::core::scheduler::StepBatchPoll::Work(batch) => {
                        exec.execute_batch(batch).unwrap();
                    }
                    baryx_2d::core::scheduler::StepBatchPoll::Complete => break,
                    _ => panic!("unexpected StepBatchPoll state"),
                }
            }
        }
        assert!(step.is_complete());
        step.finish_step().unwrap();
    }
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        expected.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(w.moved_bodies(), expected.moved_bodies());

    // 6. World2dF64 RAII parity: drop-rollback restores f64 positions; split+finish matches step.
    #[cfg(feature = "f64-world")]
    {
        let origin = DVec2::new(1.0e7, -2.0e7);
        let mut wf =
            World2dF64::try_with_origin(origin, Vec2::new(0.0, -9.81), SolverConfig::default())
                .unwrap();
        let fb = wf
            .create_body_f64(
                origin.offset(Vec2::new(0.0, 2.0)),
                BodyDesc2d::dynamic_at(Vec2::ZERO),
            )
            .unwrap();
        wf.attach_shape(fb, circle_desc(0.4)).unwrap();
        wf.step_with_scheduler(DT, &InlineScheduler).unwrap();
        let pre_pos = wf.body_transform_f64(fb).unwrap();
        let pre_f64_digest = wf.state_digest(DigestMode::ExactInternal).unwrap();
        let mut wf_ref = wf.clone();
        wf_ref.step(DT).unwrap();

        {
            let mut step = wf.begin_step(DT).unwrap();
            assert_eq!(step.stage_count(), 5);
            for _ in 0..4 {
                assert!(step.continue_step().unwrap());
            }
            // Drop without finish_step -> rollback!
        }
        assert_eq!(wf.body_transform_f64(fb).unwrap(), pre_pos);
        assert_eq!(
            wf.state_digest(DigestMode::ExactInternal).unwrap(),
            pre_f64_digest
        );

        // Full `split()` + `execute_work` + `finish_step()` parity on World2dF64.
        {
            let mut step = wf.begin_step(DT).unwrap();
            {
                let (session, exec) = step.split();
                loop {
                    match session.poll_work() {
                        baryx_2d::core::scheduler::StepPoll::Work(work) => {
                            exec.execute_work(work).unwrap();
                        }
                        baryx_2d::core::scheduler::StepPoll::Complete => break,
                        _ => panic!("unexpected StepPoll state"),
                    }
                }
            }
            assert!(step.is_complete());
            step.finish_step().unwrap();
        }
        assert_eq!(
            wf.state_digest(DigestMode::ExactInternal).unwrap(),
            wf_ref.state_digest(DigestMode::ExactInternal).unwrap()
        );
        assert_eq!(wf.moved_bodies_f64(), wf_ref.moved_bodies_f64());
    }
}

#[test]
fn w2_01_pull_step_matches_step_on_timed_wake_quarantine_retry_and_error_rollback() {
    // 1. Sleeping extension waking on tick 91 (`Mode::Timed` retry parity).
    let make_timed_world = || {
        let mut w =
            World2d::try_with_config(Vec2::new(0.0, -9.81), SolverConfig::default()).unwrap();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        w.attach_shape(floor, box_desc(20.0, 0.5)).unwrap();
        let a = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
            .unwrap();
        w.attach_shape(a, box_desc(0.5, 0.5)).unwrap();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(3.0, 0.5)))
            .unwrap();
        w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
        let key = w
            .register_user_constraint(TimedWake {
                ids: vec![a, b],
                wake_step: 91,
                ticks: 0,
            })
            .unwrap();
        (w, a, key)
    };

    let (mut ref_w, ref_a, _ref_b) = make_timed_world();
    let (mut pull_w, pull_a, _pull_b) = make_timed_world();
    for _ in 0..90 {
        ref_w.step(DT).unwrap();
        pull_w.step(DT).unwrap();
    }
    assert!(!ref_w.is_body_awake(ref_a).unwrap());
    assert!(!pull_w.is_body_awake(pull_a).unwrap());

    ref_w.user_constraint_mut::<TimedWake>(_ref_b).unwrap();
    pull_w.user_constraint_mut::<TimedWake>(_pull_b).unwrap();
    for _ in 91..=96 {
        ref_w.step(DT).unwrap();
        step_pull(&mut pull_w, DT, 1).unwrap();
        assert_eq!(
            ref_w.state_digest(DigestMode::ExactInternal).unwrap(),
            pull_w.state_digest(DigestMode::ExactInternal).unwrap(),
            "timed wake retry diverged between step and pull_step at tick {}",
            ref_w.step_index()
        );
    }
    assert!(pull_w.is_body_awake(pull_a).unwrap());

    // 2. Quarantine retry parity between `step` and `pull_step`.
    let make_quarantine_world = |fail_nan: bool| {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        // Start `a` near `f32::MAX` with positive velocity so `commit_motion` overflows to Inf
        // and quarantines `a`, triggering a StepTrial retry isolating `a` from the custom block!
        let a = w
            .create_body(BodyDesc2d {
                position: Vec2::new(3.4e38, 0.0),
                linear_velocity: Vec2::new(2.0e38, 0.0),
                ..BodyDesc2d::dynamic_at(Vec2::ZERO)
            })
            .unwrap();
        w.attach_shape(a, circle_desc(0.5)).unwrap();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(3.0, 0.0)))
            .unwrap();
        w.attach_shape(b, circle_desc(0.5)).unwrap();
        w.register_user_constraint(QuarantineTriggerCustom {
            bodies: [a, b],
            explode_step: 1,
            fail_with_nan_row: fail_nan,
        })
        .unwrap();
        (w, a, b)
    };

    let (mut ref_q, ref_qa, ref_qb) = make_quarantine_world(false);
    let (mut pull_q, pull_qa, pull_qb) = make_quarantine_world(false);
    for _ in 0..3 {
        ref_q.step(1.0).unwrap();
        step_pull(&mut pull_q, 1.0, 1).unwrap();
        assert_eq!(
            ref_q.state_digest(DigestMode::ExactInternal).unwrap(),
            pull_q.state_digest(DigestMode::ExactInternal).unwrap()
        );
        assert_eq!(ref_q.events().quarantined, pull_q.events().quarantined);
    }
    assert!(!ref_q.is_body_enabled(ref_qa).unwrap());
    assert!(!pull_q.is_body_enabled(pull_qa).unwrap());
    assert_eq!(ref_q.body_velocity(ref_qb), pull_q.body_velocity(pull_qb));
    assert!(
        pull_q.body_velocity(pull_qb).unwrap().0.y.abs() < 1.0e-6,
        "quarantine retry must isolate contaminated custom block from b"
    );

    // 3. Error rollback in pull-step leaves exact pre-step committed state.
    let (mut err_w, _, _) = make_quarantine_world(true);
    let before_digest = err_w.state_digest(DigestMode::ExactInternal).unwrap();
    let err = step_pull(&mut err_w, DT, 1).unwrap_err();
    assert_eq!(err, PhysicsError::NonFinite);
    assert_eq!(
        err_w.state_digest(DigestMode::ExactInternal).unwrap(),
        before_digest
    );
}

// ============================================================================
// Finding 2 [P0]: StepTrial must NEVER resurrect a removed custom constraint
// ============================================================================

struct NanContactHook;

impl PhysicsHooks2d for NanContactHook {
    fn hook_scope(&self) -> baryx_2d::ContactHookScope {
        baryx_2d::ContactHookScope::All
    }
    fn modify_solver_contacts(&self, _pair: ContactContext2d, out: &mut SolverContact2d) {
        out.friction = f32::NAN;
    }
}

#[test]
fn w2_02_step_trial_does_not_resurrect_removed_custom_constraint() {
    let mut w = World2d::new();
    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w.attach_shape(floor, box_desc(10.0, 0.5)).unwrap();
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.45)))
        .unwrap();
    w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();

    // Register a custom constraint and step so `self.trial.custom` caches `id0`.
    let id0 = w
        .register_user_constraint(SimplePushCustom {
            bodies: [b],
            support: None,
            force_y: 2.0,
        })
        .unwrap();
    w.step(DT).unwrap();

    // Remove the custom constraint so `self.custom` is empty (`next == 1`).
    w.remove_user_constraint(id0).unwrap();
    assert!(w.user_constraint::<SimplePushCustom>(id0).is_none());

    // Trigger a trial abort via failing PhysicsHooks2d (`out.friction = NAN`).
    let res = w.step_with_hooks(DT, &InlineScheduler, &NanContactHook);
    assert_eq!(res, Err(PhysicsError::NonFinite));

    // `id0` MUST NOT be resurrected, and `next` MUST NOT regress to 0!
    assert!(
        w.user_constraint::<SimplePushCustom>(id0).is_none(),
        "removed custom constraint was resurrected by StepTrial abort"
    );
    let id1 = w
        .register_user_constraint(SimplePushCustom {
            bodies: [b],
            support: None,
            force_y: 0.0,
        })
        .unwrap();
    assert!(
        id1 > id0,
        "custom constraint ID regressed: id0={id0:?}, id1={id1:?}"
    );
}

// ============================================================================
// Finding 3 [P1]: Flat v1 + CUST binary codec preserves custom.next, dynamic supports,
// and receiver friction/restitution combiners
// ============================================================================

#[test]
fn w2_03_v04_binary_codec_preserves_custom_next_supports_and_combiners() {
    // Part A: `custom.next` preserved across binary encode/decode even when all blocks removed;
    // untouched world omits the optional `CUST` section, and no legacy `V04A` tag is ever emitted.
    let mut clean = World2d::new();
    let _ = clean.create_body(BodyDesc2d::dynamic_at(Vec2::Y)).unwrap();
    let mut clean_bytes = Vec::new();
    clean.encode_binary_state(&mut clean_bytes).unwrap();
    assert!(
        !clean_bytes.windows(4).any(|w| w == b"CUST" || w == b"V04A"),
        "untouched world must emit neither CUST nor legacy V04A sections"
    );

    let mut w = World2d::new();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::Y)).unwrap();
    let id0 = w
        .register_user_constraint(SimplePushCustom {
            bodies: [b],
            support: None,
            force_y: 0.0,
        })
        .unwrap();
    w.remove_user_constraint(id0).unwrap();

    let mut reg = CustomConstraintRegistry2d::new();
    reg.register(SimplePushCodec).unwrap();
    let mut encoded = Vec::new();
    w.encode_binary_state_with_registry(&mut encoded, &reg)
        .unwrap();
    assert!(
        encoded.len() > clean_bytes.len(),
        "deleted custom constraint ID history must emit CUST section"
    );
    assert!(
        encoded.windows(4).any(|w| w == b"CUST"),
        "deleted custom constraint ID history must emit dedicated CUST section"
    );
    assert!(
        !encoded.windows(4).any(|w| w == b"V04A"),
        "flat v1 codec must never emit legacy V04A section"
    );

    let mut decoded = World2d::new();
    decoded
        .decode_binary_state_with_registry(&encoded, &reg)
        .unwrap();
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        decoded.state_digest(DigestMode::ExactInternal).unwrap()
    );
    let next_id = decoded
        .register_user_constraint(SimplePushCustom {
            bodies: [b],
            support: None,
            force_y: 0.0,
        })
        .unwrap();
    assert!(
        next_id > id0,
        "deleted custom constraint next ID was lost across binary decode: id0={id0:?}, next_id={next_id:?}"
    );
    let orig_next_id = w
        .register_user_constraint(SimplePushCustom {
            bodies: [b],
            support: None,
            force_y: 0.0,
        })
        .unwrap();
    assert_eq!(next_id.raw(), orig_next_id.raw());
    assert_ne!(next_id, orig_next_id);
    assert_eq!(
        w.remove_user_constraint(next_id),
        Err(PhysicsError::InvalidHandle)
    );

    // Part B: Dynamic `supports` persisted & hashed in CUST so `set_body_sleeping(A, true)`
    // matches identically between binary decode and in-memory snapshot.
    let mut ws = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let a = ws
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.0)))
        .unwrap();
    ws.attach_shape(a, circle_desc(0.4)).unwrap();
    let sup = ws
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(5.0, 0.0)))
        .unwrap();
    ws.attach_shape(sup, circle_desc(0.4)).unwrap();
    ws.register_user_constraint(SimplePushCustom {
        bodies: [a],
        support: Some(sup),
        force_y: 0.0,
    })
    .unwrap();
    ws.step(DT).unwrap();

    let mut snap = World2dSnapshot::default();
    ws.capture_snapshot(&mut snap);
    let mut from_snap = World2d::new();
    from_snap.restore_snapshot(&snap).unwrap();

    let mut sup_bytes = Vec::new();
    ws.encode_binary_state_with_registry(&mut sup_bytes, &reg)
        .unwrap();
    let mut from_bin = World2d::new();
    from_bin
        .decode_binary_state_with_registry(&sup_bytes, &reg)
        .unwrap();
    assert_eq!(
        from_snap.state_digest(DigestMode::ExactInternal).unwrap(),
        from_bin.state_digest(DigestMode::ExactInternal).unwrap()
    );

    from_snap.set_body_sleeping(a, true).unwrap();
    from_bin.set_body_sleeping(a, true).unwrap();
    assert_eq!(
        from_snap.is_body_awake(sup),
        from_bin.is_body_awake(sup),
        "dynamic support sleep coupling diverged after binary decode"
    );
    assert_eq!(
        from_snap.state_digest(DigestMode::ExactInternal).unwrap(),
        from_bin.state_digest(DigestMode::ExactInternal).unwrap()
    );

    // Part C: `decode_binary_state` preserves receiver's installed friction & restitution combiners
    // on both `World2d` and `World2dF64`.
    let mut src = World2d::try_with_config(Vec2::new(0.0, -9.81), SolverConfig::default()).unwrap();
    let floor = src
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    src.attach_shape(floor, box_desc(20.0, 0.5)).unwrap();
    let ball = src
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::new(4.0, -5.0),
            ..BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.6))
        })
        .unwrap();
    let mut sdesc = circle_desc(0.5);
    sdesc.friction = 0.0;
    sdesc.restitution = 0.0;
    src.attach_shape(ball, sdesc).unwrap();
    let mut src_bytes = Vec::new();
    src.encode_binary_state(&mut src_bytes).unwrap();

    static CALLS_F: AtomicUsize = AtomicUsize::new(0);
    static CALLS_R: AtomicUsize = AtomicUsize::new(0);

    let mut dst = World2d::new();
    dst.set_friction_combiner(Some(|_, _, _, _| {
        CALLS_F.fetch_add(1, Ordering::Relaxed);
        0.9
    }))
    .unwrap();
    dst.set_restitution_combiner(Some(|_, _, _, _| {
        CALLS_R.fetch_add(1, Ordering::Relaxed);
        0.8
    }))
    .unwrap();
    dst.decode_binary_state(&src_bytes).unwrap();
    for _ in 0..8 {
        dst.step(DT).unwrap();
    }
    assert!(
        CALLS_F.load(Ordering::Relaxed) > 0 && CALLS_R.load(Ordering::Relaxed) > 0,
        "World2d::decode_binary_state wiped receiver combiners"
    );

    #[cfg(feature = "f64-world")]
    {
        let mut src64 = World2dF64::new();
        let f64_floor = src64
            .create_body_f64(DVec2::new(0.0, -0.5), BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        src64.attach_shape(f64_floor, box_desc(20.0, 0.5)).unwrap();
        let f64_ball = src64
            .create_body_f64(
                DVec2::new(0.0, 0.6),
                BodyDesc2d {
                    linear_velocity: Vec2::new(4.0, -5.0),
                    ..BodyDesc2d::dynamic_at(Vec2::ZERO)
                },
            )
            .unwrap();
        src64.attach_shape(f64_ball, circle_desc(0.5)).unwrap();
        let mut b64 = Vec::new();
        src64.encode_binary_state(&mut b64).unwrap();

        static CALLS_F64: AtomicUsize = AtomicUsize::new(0);
        static CALLS_R64: AtomicUsize = AtomicUsize::new(0);

        let mut dst64 = World2dF64::new();
        dst64
            .set_friction_combiner(Some(|_, _, _, _| {
                CALLS_F64.fetch_add(1, Ordering::Relaxed);
                0.8
            }))
            .unwrap();
        dst64
            .set_restitution_combiner(Some(|_, _, _, _| {
                CALLS_R64.fetch_add(1, Ordering::Relaxed);
                0.7
            }))
            .unwrap();
        dst64.decode_binary_state(&b64).unwrap();
        for _ in 0..8 {
            dst64.step_with_scheduler(DT, &InlineScheduler).unwrap();
        }
        assert!(
            CALLS_F64.load(Ordering::Relaxed) > 0 && CALLS_R64.load(Ordering::Relaxed) > 0,
            "World2dF64::decode_binary_state wiped receiver combiners"
        );
    }
}

// ============================================================================
// Finding 4 [P1]: 2D `enable_restitution_propagation` passivity, Newton's cradle,
// and oblique Coulomb friction/spin
// ============================================================================

#[test]
fn w2_04_restitution_propagation_cradle_passivity_and_oblique_friction() {
    let cfg = SolverConfig {
        enable_sleeping: false,
        enable_restitution_propagation: true,
        restitution_iterations: 8,
        restitution_threshold: 0.2,
        ..Default::default()
    };

    // Part A: 5-ball Newton's cradle transfers >= 0.95 v0 cleanly.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let r = 0.5f32;
        let v0 = 5.0f32;
        let mut balls = Vec::new();
        for i in 0..5 {
            let x = if i == 0 { -0.02 } else { i as f32 * (2.0 * r) };
            let b = w
                .create_body(BodyDesc2d {
                    linear_velocity: if i == 0 {
                        Vec2::new(v0, 0.0)
                    } else {
                        Vec2::ZERO
                    },
                    ..BodyDesc2d::dynamic_at(Vec2::new(x, 0.0))
                })
                .unwrap();
            let mut s = circle_desc(r);
            s.friction = 0.0;
            s.restitution = 1.0;
            w.attach_shape(b, s).unwrap();
            balls.push(b);
        }
        for _ in 0..10 {
            w.step(DT).unwrap();
        }
        let v_end = w.body_velocity(balls[4]).unwrap().0.x;
        assert!(
            v_end >= 0.95 * v0,
            "5-ball Newton's cradle exit velocity too low: {v_end} < {}",
            0.95 * v0
        );
    }

    // Part B: Zero energy gain after removing heavy static/resting load from a bouncy body.
    {
        let mut w = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        let mut floor_s = box_desc(10.0, 0.5);
        floor_s.restitution = 1.0;
        w.attach_shape(floor, floor_s).unwrap();

        let base = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
            .unwrap();
        let mut base_s = box_desc(0.5, 0.5);
        base_s.restitution = 1.0;
        w.attach_shape(base, base_s).unwrap();

        let heavy = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 1.5)))
            .unwrap();
        let mut heavy_s = box_desc(0.5, 0.5);
        heavy_s.density = 200.0;
        heavy_s.restitution = 0.0;
        w.attach_shape(heavy, heavy_s).unwrap();

        for _ in 0..30 {
            w.step(DT).unwrap();
        }
        // Remove heavy load — warm-start cache on `base <-> floor` is huge, but propagation
        // must run BEFORE warm-start on real incoming velocity so NO spurious jump occurs!
        w.destroy_body(heavy).unwrap();
        for _ in 0..10 {
            w.step(DT).unwrap();
            let (v, _) = w.body_velocity(base).unwrap();
            assert!(
                v.y < 0.05,
                "restitution propagation manufactured upward velocity from warm-start cache: vy={}",
                v.y
            );
        }
    }

    // Part C: Oblique bouncy ball keeps real Coulomb friction & spin transfer.
    {
        let mut w = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        let mut fs = box_desc(20.0, 0.5);
        fs.friction = 0.6;
        fs.restitution = 0.95;
        w.attach_shape(floor, fs).unwrap();

        let ball = w
            .create_body(BodyDesc2d {
                linear_velocity: Vec2::new(4.0, -6.0),
                angular_velocity: 0.0,
                ..BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.55))
            })
            .unwrap();
        let mut bs = circle_desc(0.5);
        bs.friction = 0.6;
        bs.restitution = 0.95;
        w.attach_shape(ball, bs).unwrap();

        for _ in 0..6 {
            w.step(DT).unwrap();
        }
        let (v, ang) = w.body_velocity(ball).unwrap();
        assert!(v.y > 3.5, "ball failed to bounce elastically: v={v:?}");
        assert!(
            v.x < 3.6 && ang.abs() > 1.0,
            "oblique bouncy ball lost Coulomb friction / spin transfer: v={v:?}, ang={ang}"
        );
    }
}

// ============================================================================
// Finding 5 [P1/P2]: 2D Joints spring clamp, hertz==0 zeroing, Distance
// coincident spring fallback, Wheel disabled motor zeroing, breakage rounding
// ============================================================================

#[test]
fn w2_05_joints_spring_clamp_zero_hertz_distance_fallback_wheel_motor_and_breakage() {
    let no_sleep = SolverConfig {
        enable_sleeping: false,
        ..Default::default()
    };

    // Part A: `spring_impulse` clamped to `±max_effort * h` after lowering limits across all 3 joints.
    for kind_idx in 0..3 {
        let mut w = World2d::try_with_config(Vec2::ZERO, no_sleep).unwrap();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(2.0, 0.0)))
            .unwrap();
        w.attach_shape(b, circle_desc(0.5)).unwrap();
        let j = match kind_idx {
            0 => w
                .create_joint(JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO))
                .unwrap(),
            1 => w
                .create_joint(JointDesc2d::prismatic(
                    a,
                    b,
                    Vec2::ZERO,
                    Vec2::ZERO,
                    Vec2::X,
                ))
                .unwrap(),
            _ => w
                .create_joint(JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 2.0))
                .unwrap(),
        };
        if kind_idx == 2 {
            w.set_joint_limits(j, Some((0.0, 10.0))).unwrap();
        }
        let target = if kind_idx == 0 { 1.2 } else { 5.0 };
        w.set_joint_spring(
            j,
            Some(JointSpring2d::new(15.0, 0.5, target).with_max_effort(200.0)),
        )
        .unwrap();
        for _ in 0..5 {
            w.step(DT).unwrap();
        }
        // Now zero velocity and clamp effort tightly to 0.5 N / N*m.
        w.set_body_velocity(b, Vec2::ZERO, 0.0).unwrap();
        w.set_joint_spring_limits(j, Some(0.5)).unwrap();
        w.step(DT).unwrap();
        let (v, ang) = w.body_velocity(b).unwrap();
        let mass = std::f32::consts::PI * 0.25;
        let inertia = 0.5 * mass * 0.25;
        if kind_idx == 0 {
            assert!(
                ang.abs() * inertia <= 0.5 * DT * 1.15,
                "revolute spring leaked unclamped warm-start impulse: tau_imp={}",
                ang.abs() * inertia
            );
        } else {
            assert!(
                v.length() * mass <= 0.5 * DT * 1.15,
                "joint {kind_idx} spring leaked unclamped warm-start impulse: lin_imp={}",
                v.length() * mass
            );
        }
    }

    // Part B: `hertz == 0.0` spring zeroes stale `spring_impulse` and applies 0 warm-start.
    for kind_idx in 0..3 {
        let mut w = World2d::try_with_config(Vec2::ZERO, no_sleep).unwrap();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(2.0, 0.0)))
            .unwrap();
        w.attach_shape(b, circle_desc(0.5)).unwrap();
        let j = match kind_idx {
            0 => w
                .create_joint(JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO))
                .unwrap(),
            1 => w
                .create_joint(JointDesc2d::prismatic(
                    a,
                    b,
                    Vec2::ZERO,
                    Vec2::ZERO,
                    Vec2::X,
                ))
                .unwrap(),
            _ => w
                .create_joint(JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 2.0))
                .unwrap(),
        };
        if kind_idx == 2 {
            w.set_joint_limits(j, Some((0.0, 10.0))).unwrap();
        }
        w.set_joint_spring(j, Some(JointSpring2d::new(10.0, 0.5, 4.0)))
            .unwrap();
        w.step(DT).unwrap();
        w.set_body_velocity(b, Vec2::ZERO, 0.0).unwrap();
        w.set_joint_spring(j, Some(JointSpring2d::new(0.0, 0.5, 4.0)))
            .unwrap();
        w.step(DT).unwrap();
        let (v, ang) = w.body_velocity(b).unwrap();
        assert!(
            v.length() < 1.0e-6 && ang.abs() < 1.0e-6,
            "joint {kind_idx} with hertz==0 applied stale spring warm-start: v={v:?}, ang={ang}"
        );
    }

    // Part C: `Distance` with `min_length == 0`, coincident anchors, and active spring pushes
    // along fallback axis `q_a.rotate(Vec2::X)` instead of early-returning.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, no_sleep).unwrap();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        w.attach_shape(b, circle_desc(0.5)).unwrap();
        let j = w
            .create_joint(JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 0.0))
            .unwrap();
        w.set_joint_limits(j, Some((0.0, 5.0))).unwrap();
        w.set_joint_spring(j, Some(JointSpring2d::new(8.0, 0.5, 2.0)))
            .unwrap();
        w.step(DT).unwrap();
        let pos = w.body_transform(b).unwrap().p;
        assert!(
            pos.x > 1.0e-3 && pos.y.abs() < 1.0e-5,
            "Distance joint at coincident anchors skipped active spring: pos={pos:?}"
        );
    }

    // Part D: `Wheel` with `!enable_motor` zeroes stale `motor_impulse` during warm-start.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, no_sleep).unwrap();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        w.attach_shape(b, circle_desc(0.5)).unwrap();
        let j = w
            .create_joint(JointDesc2d::wheel(a, b, Vec2::ZERO, Vec2::ZERO, Vec2::Y))
            .unwrap();
        w.set_joint_drive(
            j,
            Some(JointDrive2d {
                speed: 20.0,
                max_effort: 50.0,
            }),
        )
        .unwrap();
        for _ in 0..3 {
            w.step(DT).unwrap();
        }
        w.set_body_velocity(b, Vec2::ZERO, 0.0).unwrap();
        w.set_joint_drive(j, None).unwrap();
        w.step(DT).unwrap();
        let (_, ang) = w.body_velocity(b).unwrap();
        assert!(
            ang.abs() < 1.0e-6,
            "Wheel joint leaked stale motor_impulse after motor disabled: ang={ang}"
        );
    }

    // Part E: Breakage rounding false-positive — saturated Mover / Wheel / Spring at exact
    // `max_effort == break_force == 6.0` must NEVER false-break across dt/substeps,
    // while `break_force = 5.99` DOES break.
    for &(dt, substeps) in &[
        (1.0 / 60.0, 4u32),
        (1.0 / 60.0, 1),
        (1.0 / 90.0, 6),
        (1.0 / 120.0, 4),
    ] {
        let cfg = SolverConfig {
            enable_sleeping: false,
            substeps,
            ..Default::default()
        };
        // 1. Mover saturated at exact max_force == break_force == 6.0.
        let mut wm = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let g = wm.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = wm.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let mut sd = circle_desc(1.0);
        sd.density = 10.0;
        wm.attach_shape(b, sd.clone()).unwrap();
        let mut jd = JointDesc2d::mover(g, b, Vec2::new(100.0, 0.0), Vec2::new(6.0, 0.0));
        jd.break_force = Some(6.0);
        let jm = wm.create_joint(jd).unwrap();
        for _ in 0..5 {
            wm.step(dt).unwrap();
        }
        assert!(
            wm.events().broken_joints.is_empty(),
            "Mover false-broke at exact max_force == break_force == 6.0 (dt={dt}, sub={substeps})"
        );
        wm.set_joint_break_limits(jm, Some(5.99), None).unwrap();
        wm.step(dt).unwrap();
        assert_eq!(wm.events().broken_joints.len(), 1);

        // 2. Wheel motor saturated at exact max_motor_torque == break_torque == 6.0.
        let mut ww = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let wg = ww.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let wb = ww.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        ww.attach_shape(wb, sd.clone()).unwrap();
        let mut wjd = JointDesc2d::wheel(wg, wb, Vec2::ZERO, Vec2::ZERO, Vec2::Y);
        wjd.break_torque = Some(6.0);
        let jw = ww.create_joint(wjd).unwrap();
        ww.set_joint_drive(
            jw,
            Some(JointDrive2d {
                speed: 100.0,
                max_effort: 6.0,
            }),
        )
        .unwrap();
        for _ in 0..5 {
            ww.step(dt).unwrap();
        }
        assert!(
            ww.events().broken_joints.is_empty(),
            "Wheel false-broke at exact max_torque == break_torque == 6.0 (dt={dt}, sub={substeps})"
        );
        ww.set_joint_break_limits(jw, None, Some(5.99)).unwrap();
        ww.step(dt).unwrap();
        assert_eq!(ww.events().broken_joints.len(), 1);

        // 3. Prismatic spring saturated at exact max_effort == break_force == 6.0.
        let mut ws = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let sg = ws.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let sb = ws.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        ws.attach_shape(sb, sd).unwrap();
        let mut sjd = JointDesc2d::prismatic(sg, sb, Vec2::ZERO, Vec2::ZERO, Vec2::X);
        sjd.break_force = Some(6.0);
        let js = ws.create_joint(sjd).unwrap();
        ws.set_joint_spring(
            js,
            Some(JointSpring2d::new(30.0, 0.5, 50.0).with_max_effort(6.0)),
        )
        .unwrap();
        for _ in 0..5 {
            ws.step(dt).unwrap();
        }
        assert!(
            ws.events().broken_joints.is_empty(),
            "Prismatic spring false-broke at exact max_effort == break_force == 6.0 (dt={dt}, sub={substeps})"
        );
        ws.set_joint_break_limits(js, Some(5.99), None).unwrap();
        ws.step(dt).unwrap();
        assert_eq!(ws.events().broken_joints.len(), 1);
    }
}

mod constraints_and_motion;

#[test]
fn manual_sleep_checks_live_supports_before_first_step() {
    let mut w = World2d::new();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::Y)).unwrap();
    let id = w
        .register_user_constraint(SimplePushCustom {
            bodies: [a],
            support: Some(b),
            force_y: 1.,
        })
        .unwrap();
    assert_eq!(
        w.set_body_sleeping(b, true),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w.is_body_awake(b), Some(true));

    w.step(DT).unwrap();
    let c = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    w.user_constraint_mut::<SimplePushCustom>(id)
        .unwrap()
        .support = Some(c);
    assert_eq!(
        w.set_body_sleeping(c, true),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w.is_body_awake(c), Some(true));
}
