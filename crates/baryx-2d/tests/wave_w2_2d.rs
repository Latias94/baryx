//! Comprehensive Wave 2 cross-audit regression suite for `baryx-2d` covering every
//! confirmed P0, P1, and P2 finding (Findings 1–7 and 9; Finding 8 is covered in
//! `baryx-geom2d::decomp::tests`).
#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use baryx_2d::{
    core::{
        extension::{ConstraintStageContext, UserConstraint, WorldExtension},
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
    w.begin_step(dt)?;
    while w.continue_step(max_units)? != StepStatus2d::Complete {}
    Ok(())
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

impl CustomConstraint2d for SimplePushCustom {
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
struct TimedWakeExtension {
    ids: Vec<BodyId>,
    wake_step: u64,
    ticks: u32,
    ext_id: u32,
}

impl WorldExtension for TimedWakeExtension {
    fn extension_id(&self) -> u32 {
        self.ext_id
    }

    fn capture_tier1(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.ticks.to_le_bytes());
    }

    fn restore_tier1(&mut self, data: &[u8]) -> Result<(), PhysicsError> {
        if data.len() != 4 {
            return Err(PhysicsError::BinaryMalformed);
        }
        self.ticks = u32::from_le_bytes(data.try_into().unwrap());
        Ok(())
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) {
        h.push_u32(self.ticks);
    }
}

impl UserConstraint for TimedWakeExtension {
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

impl CustomConstraint2d for QuarantineTriggerCustom {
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
// Finding 1 [P0]: 2D Pull-Step read-only progress, mid-step mutation guards,
// committed snapshot/clone, cancel_step, solver scratch clear, StepTrial parity
// ============================================================================

#[test]
fn w2_01_pull_step_progress_guards_committed_snapshot_clone_and_cancel() {
    let mut w = World2d::new();
    let ground = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    let gs = w.attach_shape(ground, box_desc(20.0, 0.5)).unwrap();
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 1.5)))
        .unwrap();
    let bs = w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
    let k = w
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(5.0, 1.0)))
        .unwrap();
    w.attach_shape(k, circle_desc(0.3)).unwrap();
    let j = w
        .create_joint(JointDesc2d::distance(
            ground,
            b,
            Vec2::new(0.0, 0.0),
            Vec2::ZERO,
            2.0,
        ))
        .unwrap();
    let cid = w
        .register_custom_constraint(SimplePushCustom {
            bodies: [b],
            support: None,
            force_y: 1.0,
        })
        .unwrap();
    let chain = w
        .attach_chain(
            ground,
            &ChainDesc2d::open(vec![Vec2::new(-10.0, -2.0), Vec2::new(10.0, -2.0)]),
        )
        .unwrap();

    // Advance one tick so previous events/moves exist.
    w.step_default(DT).unwrap();

    assert_eq!(w.step_progress(), StepProgress2d::default());
    assert_eq!(w.pull_step_stage(), 0);
    assert_eq!(w.pull_step_stage_count(), 0);

    let pre_digest = w.canonical_digest(DigestMode::ExactInternal).unwrap();
    let pre_moves = w.moved_bodies().to_vec();
    let mut pre_snap = World2dSnapshot::default();
    w.capture_snapshot(&mut pre_snap);

    w.begin_step(DT).unwrap();
    assert!(w.is_step_in_progress());
    assert_eq!(w.pull_step_stage_count(), 5);
    assert_eq!(w.pull_step_stage(), 0);
    assert!(!w.step_progress().complete && !w.step_progress().aborted);

    // Advance through stages 0, 1, 2, and half of stage 3 (substeps).
    for expected_stage in [1usize, 2, 3] {
        let st = w.continue_step(1).unwrap();
        assert!(matches!(st, StepStatus2d::InProgress { .. }));
        assert_eq!(w.pull_step_stage(), expected_stage);
    }
    let st = w.continue_step(1).unwrap();
    assert!(matches!(st, StepStatus2d::InProgress { .. }));

    // Mid-step: every mutator & binary codec MUST reject cleanly with InvalidParameter,
    // and custom_constraint_mut must return None.
    assert_eq!(
        w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w.destroy_body(b), Err(PhysicsError::InvalidParameter));
    assert_eq!(
        w.attach_shape(b, circle_desc(0.2)),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w.detach_shape(bs), Err(PhysicsError::InvalidParameter));
    assert_eq!(
        w.replace_shape(bs, circle_desc(0.4)),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.create_joint(JointDesc2d::filter(ground, b)),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w.destroy_joint(j), Err(PhysicsError::InvalidParameter));
    assert_eq!(
        w.set_body_transform(b, Transform2::IDENTITY),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.set_body_velocity(b, Vec2::X, 1.0),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.apply_force(b, Vec2::Y),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.apply_impulse(b, Vec2::Y),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.set_config(SolverConfig::default()),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.set_gravity(Vec2::ZERO),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w.shift_origin(Vec2::X), Err(PhysicsError::InvalidParameter));
    assert_eq!(
        w.register_custom_constraint(SimplePushCustom {
            bodies: [b],
            support: None,
            force_y: 0.0,
        }),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.remove_custom_constraint(cid),
        Err(PhysicsError::InvalidParameter)
    );
    assert!(w.custom_constraint_mut::<SimplePushCustom>(cid).is_none());
    let mut bin = Vec::new();
    assert_eq!(
        w.encode_binary_state(&mut bin),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.decode_binary_state(&bin),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.explode(ExplosionDesc2d::new(Vec2::ZERO, 5.0, 0.0, 10.0)),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.apply_wind(bs, WindDesc2d::new(Vec2::X, 1.0, 0.0)),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.set_body_target_transform(k, Transform2::IDENTITY, DT),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.set_kinematic_target(k, Vec2::ZERO, Rot2::IDENTITY),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.reconcile_body_state(
            b,
            Transform2::IDENTITY,
            Vec2::ZERO,
            0.0,
            ReconcilePolicy::default()
        ),
        Err(PhysicsError::InvalidParameter)
    );
    let mut cmds = [CommandBuffer2d::new(1, 0, 0)];
    assert_eq!(
        w.apply_batch_ordered(&mut cmds),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w.detach_chain(&chain), Err(PhysicsError::InvalidParameter));
    assert_eq!(
        w.set_one_way_surface(
            gs,
            Some(OneWaySurface2d {
                normal: Vec2::Y,
                tolerance: 0.01,
            }),
        ),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.set_body_sleeping(b, true),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.set_joint_break_limits(j, Some(10.0), None),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w.step_default(DT), Err(PhysicsError::InvalidParameter));
    assert_eq!(w.begin_step(DT), Err(PhysicsError::InvalidParameter));

    // Mid-step capture_snapshot and clone MUST reflect committed pre-step state!
    let mut mid_snap = World2dSnapshot::default();
    w.capture_snapshot(&mut mid_snap);
    let cloned = w.clone();
    assert!(!cloned.is_step_in_progress());
    assert_eq!(
        cloned.canonical_digest(DigestMode::ExactInternal).unwrap(),
        pre_digest
    );
    assert_eq!(cloned.moved_bodies(), pre_moves.as_slice());

    let mut from_mid_snap = cloned.clone();
    from_mid_snap.step_default(DT).unwrap();
    from_mid_snap.restore_snapshot(&mid_snap).unwrap();
    assert_eq!(
        from_mid_snap
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap(),
        pre_digest
    );

    // Cancel mid-step: restores exact pre-step committed state and clears scratch mappings.
    w.cancel_step();
    assert!(!w.is_step_in_progress());
    assert_eq!(w.step_progress(), StepProgress2d::default());
    assert_eq!(
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        pre_digest
    );
    assert_eq!(w.moved_bodies(), pre_moves.as_slice());

    // After cancel (and after putting b to sleep / restoring), stepping produces identical state
    // to a clean world without aliasing stale solver_scratch.body_to_encoded entries.
    let mut expected = cloned.clone();
    expected.step_default(DT).unwrap();
    step_pull(&mut w, DT, 1).unwrap();
    assert_eq!(
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        expected
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap()
    );
    assert_eq!(w.moved_bodies(), expected.moved_bodies());

    // Restoring a snapshot mid-pull-step cancels the pull-step and clears scratch cleanly.
    w.begin_step(DT).unwrap();
    w.continue_step(1).unwrap();
    w.continue_step(1).unwrap();
    w.continue_step(1).unwrap();
    w.restore_snapshot(&pre_snap).unwrap();
    assert!(!w.is_step_in_progress());
    assert_eq!(
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        pre_digest
    );

    // World2dF64 parity: mid-step guards, snapshot/clone, and cancel_step restore f64 positions.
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
        wf.step(DT, &InlineScheduler).unwrap();
        let pre_pos = wf.body_transform_f64(fb).unwrap();
        let pre_f64_digest = wf.canonical_digest(DigestMode::ExactInternal).unwrap();

        wf.begin_step(DT).unwrap();
        for _ in 0..4 {
            assert!(matches!(
                wf.continue_step(1).unwrap(),
                StepStatus2d::InProgress { .. }
            ));
        }
        assert_eq!(
            wf.set_origin(origin + DVec2::new(10.0, 0.0)),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            wf.create_body_f64(origin, BodyDesc2d::dynamic_at(Vec2::ZERO)),
            Err(PhysicsError::InvalidParameter)
        );

        let wf_clone = wf.clone();
        assert!(!wf_clone.is_step_in_progress());
        assert_eq!(wf_clone.body_transform_f64(fb).unwrap(), pre_pos);
        assert_eq!(
            wf_clone
                .canonical_digest(DigestMode::ExactInternal)
                .unwrap(),
            pre_f64_digest
        );

        let mut wf_snap = World2dF64Snapshot::default();
        wf.capture_snapshot(&mut wf_snap);
        assert_eq!(wf_snap.body_transform(fb).unwrap().0, pre_pos.p);

        wf.cancel_step();
        assert!(!wf.is_step_in_progress());
        assert_eq!(wf.body_transform_f64(fb).unwrap(), pre_pos);
        assert_eq!(
            wf.canonical_digest(DigestMode::ExactInternal).unwrap(),
            pre_f64_digest
        );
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
        w.register_constraint_rows(
            TimedWakeExtension {
                ids: vec![a, b],
                wake_step: 91,
                ticks: 0,
                ext_id: 7001,
            },
            1,
            0,
            &[
                Jacobian2d {
                    row: 0,
                    body: a,
                    linear: -Vec2::X,
                    angular: 0.0,
                },
                Jacobian2d {
                    row: 0,
                    body: b,
                    linear: Vec2::X,
                    angular: 0.0,
                },
            ],
        )
        .unwrap();
        (w, a, b)
    };

    let (mut ref_w, ref_a, _ref_b) = make_timed_world();
    let (mut pull_w, pull_a, _pull_b) = make_timed_world();
    for _ in 0..90 {
        ref_w.step_default(DT).unwrap();
        pull_w.step_default(DT).unwrap();
    }
    assert!(!ref_w.is_body_awake(ref_a).unwrap());
    assert!(!pull_w.is_body_awake(pull_a).unwrap());

    for _ in 91..=96 {
        ref_w.step_default(DT).unwrap();
        step_pull(&mut pull_w, DT, 1).unwrap();
        assert_eq!(
            ref_w.canonical_digest(DigestMode::ExactInternal).unwrap(),
            pull_w.canonical_digest(DigestMode::ExactInternal).unwrap(),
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
        w.register_custom_constraint(QuarantineTriggerCustom {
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
        ref_q.step_default(1.0).unwrap();
        step_pull(&mut pull_q, 1.0, 1).unwrap();
        assert_eq!(
            ref_q.canonical_digest(DigestMode::ExactInternal).unwrap(),
            pull_q.canonical_digest(DigestMode::ExactInternal).unwrap()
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
    let before_digest = err_w.canonical_digest(DigestMode::ExactInternal).unwrap();
    let err = step_pull(&mut err_w, DT, 1).unwrap_err();
    assert_eq!(err, PhysicsError::NonFinite);
    assert!(!err_w.is_step_in_progress());
    assert_eq!(
        err_w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        before_digest
    );
}

// ============================================================================
// Finding 2 [P0]: StepTrial must NEVER resurrect a removed custom constraint
// ============================================================================

struct NanContactHook;

impl PhysicsHooks2d for NanContactHook {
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
        .register_custom_constraint(SimplePushCustom {
            bodies: [b],
            support: None,
            force_y: 2.0,
        })
        .unwrap();
    w.step_default(DT).unwrap();

    // Remove the custom constraint so `self.custom` is empty (`next == 1`).
    w.remove_custom_constraint(id0).unwrap();
    assert!(w.custom_constraint::<SimplePushCustom>(id0).is_none());

    // Trigger a trial abort via failing PhysicsHooks2d (`out.friction = NAN`).
    let res = w.step_with_hooks(DT, &InlineScheduler, &NanContactHook);
    assert_eq!(res, Err(PhysicsError::NonFinite));

    // `id0` MUST NOT be resurrected, and `next` MUST NOT regress to 0!
    assert!(
        w.custom_constraint::<SimplePushCustom>(id0).is_none(),
        "removed custom constraint was resurrected by StepTrial abort"
    );
    let id1 = w
        .register_custom_constraint(SimplePushCustom {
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
        .register_custom_constraint(SimplePushCustom {
            bodies: [b],
            support: None,
            force_y: 0.0,
        })
        .unwrap();
    w.remove_custom_constraint(id0).unwrap();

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
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        decoded.canonical_digest(DigestMode::ExactInternal).unwrap()
    );
    let next_id = decoded
        .register_custom_constraint(SimplePushCustom {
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
        .register_custom_constraint(SimplePushCustom {
            bodies: [b],
            support: None,
            force_y: 0.0,
        })
        .unwrap();
    assert_eq!(next_id, orig_next_id);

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
    ws.register_custom_constraint(SimplePushCustom {
        bodies: [a],
        support: Some(sup),
        force_y: 0.0,
    })
    .unwrap();
    ws.step_default(DT).unwrap();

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
        from_snap
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap(),
        from_bin
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap()
    );

    from_snap.set_body_sleeping(a, true).unwrap();
    from_bin.set_body_sleeping(a, true).unwrap();
    assert_eq!(
        from_snap.is_body_awake(sup),
        from_bin.is_body_awake(sup),
        "dynamic support sleep coupling diverged after binary decode"
    );
    assert_eq!(
        from_snap
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap(),
        from_bin
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap()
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

    let calls_f = Arc::new(AtomicUsize::new(0));
    let calls_r = Arc::new(AtomicUsize::new(0));
    let cf = calls_f.clone();
    let cr = calls_r.clone();
    let mut dst = World2d::new();
    dst.set_friction_combiner(Some(Arc::new(move |_, _, _, _| {
        cf.fetch_add(1, Ordering::Relaxed);
        0.9
    })));
    dst.set_restitution_combiner(Some(Arc::new(move |_, _, _, _| {
        cr.fetch_add(1, Ordering::Relaxed);
        0.8
    })));
    dst.decode_binary_state(&src_bytes).unwrap();
    for _ in 0..8 {
        dst.step_default(DT).unwrap();
    }
    assert!(
        calls_f.load(Ordering::Relaxed) > 0 && calls_r.load(Ordering::Relaxed) > 0,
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

        let calls_f64 = Arc::new(AtomicUsize::new(0));
        let calls_r64 = Arc::new(AtomicUsize::new(0));
        let cf64 = calls_f64.clone();
        let cr64 = calls_r64.clone();
        let mut dst64 = World2dF64::new();
        dst64.set_friction_combiner(Some(Arc::new(move |_, _, _, _| {
            cf64.fetch_add(1, Ordering::Relaxed);
            0.8
        })));
        dst64.set_restitution_combiner(Some(Arc::new(move |_, _, _, _| {
            cr64.fetch_add(1, Ordering::Relaxed);
            0.7
        })));
        dst64.decode_binary_state(&b64).unwrap();
        for _ in 0..8 {
            dst64.step(DT, &InlineScheduler).unwrap();
        }
        assert!(
            calls_f64.load(Ordering::Relaxed) > 0 && calls_r64.load(Ordering::Relaxed) > 0,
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
            w.step_default(DT).unwrap();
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
            w.step_default(DT).unwrap();
        }
        // Remove heavy load — warm-start cache on `base <-> floor` is huge, but propagation
        // must run BEFORE warm-start on real incoming velocity so NO spurious jump occurs!
        w.destroy_body(heavy).unwrap();
        for _ in 0..10 {
            w.step_default(DT).unwrap();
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
            w.step_default(DT).unwrap();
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
            w.step_default(DT).unwrap();
        }
        // Now zero velocity and clamp effort tightly to 0.5 N / N*m.
        w.set_body_velocity(b, Vec2::ZERO, 0.0).unwrap();
        w.set_joint_spring_limits(j, Some(0.5)).unwrap();
        w.step_default(DT).unwrap();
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
        w.step_default(DT).unwrap();
        w.set_body_velocity(b, Vec2::ZERO, 0.0).unwrap();
        w.set_joint_spring(j, Some(JointSpring2d::new(0.0, 0.5, 4.0)))
            .unwrap();
        w.step_default(DT).unwrap();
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
        w.step_default(DT).unwrap();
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
            w.step_default(DT).unwrap();
        }
        w.set_body_velocity(b, Vec2::ZERO, 0.0).unwrap();
        w.set_joint_drive(j, None).unwrap();
        w.step_default(DT).unwrap();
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
        let mut jd = BreakableJointDesc2d::from(JointDesc2d::mover(
            g,
            b,
            Vec2::new(100.0, 0.0),
            Vec2::new(6.0, 0.0),
        ));
        jd.break_force = Some(6.0);
        let jm = wm.create_joint(jd).unwrap();
        for _ in 0..5 {
            wm.step_default(dt).unwrap();
        }
        assert!(
            wm.events().broken_joints.is_empty(),
            "Mover false-broke at exact max_force == break_force == 6.0 (dt={dt}, sub={substeps})"
        );
        wm.set_joint_break_limits(jm, Some(5.99), None).unwrap();
        wm.step_default(dt).unwrap();
        assert_eq!(wm.events().broken_joints.len(), 1);

        // 2. Wheel motor saturated at exact max_motor_torque == break_torque == 6.0.
        let mut ww = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let wg = ww.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let wb = ww.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        ww.attach_shape(wb, sd.clone()).unwrap();
        let mut wjd =
            BreakableJointDesc2d::from(JointDesc2d::wheel(wg, wb, Vec2::ZERO, Vec2::ZERO, Vec2::Y));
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
            ww.step_default(dt).unwrap();
        }
        assert!(
            ww.events().broken_joints.is_empty(),
            "Wheel false-broke at exact max_torque == break_torque == 6.0 (dt={dt}, sub={substeps})"
        );
        ww.set_joint_break_limits(jw, None, Some(5.99)).unwrap();
        ww.step_default(dt).unwrap();
        assert_eq!(ww.events().broken_joints.len(), 1);

        // 3. Prismatic spring saturated at exact max_effort == break_force == 6.0.
        let mut ws = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let sg = ws.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let sb = ws.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        ws.attach_shape(sb, sd).unwrap();
        let mut sjd = BreakableJointDesc2d::from(JointDesc2d::prismatic(
            sg,
            sb,
            Vec2::ZERO,
            Vec2::ZERO,
            Vec2::X,
        ));
        sjd.break_force = Some(6.0);
        let js = ws.create_joint(sjd).unwrap();
        ws.set_joint_spring(
            js,
            Some(JointSpring2d::new(30.0, 0.5, 50.0).with_max_effort(6.0)),
        )
        .unwrap();
        for _ in 0..5 {
            ws.step_default(dt).unwrap();
        }
        assert!(
            ws.events().broken_joints.is_empty(),
            "Prismatic spring false-broke at exact max_effort == break_force == 6.0 (dt={dt}, sub={substeps})"
        );
        ws.set_joint_break_limits(js, Some(5.99), None).unwrap();
        ws.step_default(dt).unwrap();
        assert_eq!(ws.events().broken_joints.len(), 1);
    }
}

// ============================================================================
// Finding 6 [P1/P2]: CustomConstraint2d ground-last order, impulse clamp &
// zero effective_mass, transitive wake closure, disabled endpoint, stationary kinematic
// ============================================================================

#[derive(Clone)]
struct DownwardPairPush {
    bodies: [BodyId; 2],
}

impl UserConstraint for DownwardPairPush {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn collect_dependencies(&self, out: &mut Vec<SolverOwner>) {
        out.push(SolverOwner::Rigid(self.bodies[0].index));
        out.push(SolverOwner::Rigid(self.bodies[1].index));
    }

    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let r = &mut ctx.rows_mut()[0];
        r.effective_mass = 1.0;
        r.min_impulse = -100.0;
        r.max_impulse = 100.0;
        r.softness = Softness::RIGID;
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        // Applies a strong downward impulse to bodies[0] and upward to bodies[1].
        if ctx.use_bias {
            ctx.rows_mut()[0].impulse = 10.0;
        }
    }
}

impl CustomConstraint2d for DownwardPairPush {
    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec2, f32) {
        if body == self.bodies[0] {
            (-Vec2::Y, 0.0)
        } else if body == self.bodies[1] {
            (Vec2::Y, 0.0)
        } else {
            (Vec2::ZERO, 0.0)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.bodies[0].raw());
        h.push_u64(self.bodies[1].raw());
        Ok(())
    }
}

#[derive(Clone)]
struct ClampAndZeroMassCustom {
    bodies: [BodyId; 1],
}

impl UserConstraint for ClampAndZeroMassCustom {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn collect_dependencies(&self, out: &mut Vec<SolverOwner>) {
        out.push(SolverOwner::Rigid(self.bodies[0].index));
    }

    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let rows = ctx.rows_mut();
        // Row 0: clamped to [0, 1.0], callback tries to force 999.0.
        rows[0].effective_mass = 1.0;
        rows[0].min_impulse = 0.0;
        rows[0].max_impulse = 1.0;
        rows[0].softness = Softness::RIGID;
        // Row 1: effective_mass == 0.0 (inactive), callback tries to inject 50.0 along +Y!
        rows[1].effective_mass = 0.0;
        rows[1].min_impulse = -100.0;
        rows[1].max_impulse = 100.0;
        rows[1].softness = Softness::RIGID;
    }

    fn warm_start(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let rows = ctx.rows_mut();
        rows[0].impulse = 500.0;
        rows[1].impulse = 50.0;
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let rows = ctx.rows_mut();
        rows[0].impulse = 999.0;
        rows[1].impulse = 50.0;
    }
}

impl CustomConstraint2d for ClampAndZeroMassCustom {
    fn row_count(&self) -> usize {
        2
    }

    fn jacobian(&self, row: usize, body: BodyId) -> (Vec2, f32) {
        if body == self.bodies[0] {
            if row == 0 {
                (Vec2::X, 0.0)
            } else {
                (Vec2::Y, 0.0)
            }
        } else {
            (Vec2::ZERO, 0.0)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.bodies[0].raw());
        Ok(())
    }
}

#[derive(Clone)]
struct PairLinkCustom {
    bodies: [BodyId; 2],
    body0_is_dynamic: bool,
    push_x: f32,
}

impl UserConstraint for PairLinkCustom {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn collect_dependencies(&self, out: &mut Vec<SolverOwner>) {
        if self.body0_is_dynamic {
            out.push(SolverOwner::Rigid(self.bodies[0].index));
        }
        out.push(SolverOwner::Rigid(self.bodies[1].index));
    }

    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let r = &mut ctx.rows_mut()[0];
        r.effective_mass = 1.0;
        r.min_impulse = -10.0;
        r.max_impulse = 10.0;
        r.softness = Softness::RIGID;
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        ctx.rows_mut()[0].impulse = self.push_x;
    }
}

impl CustomConstraint2d for PairLinkCustom {
    fn prevents_sleep(&self) -> bool {
        self.push_x != 0.0
    }

    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec2, f32) {
        if body == self.bodies[1] {
            (Vec2::X, 0.0)
        } else {
            (Vec2::ZERO, 0.0)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.bodies[0].raw());
        h.push_u64(self.bodies[1].raw());
        h.push_f32(self.push_x)
    }
}

#[test]
fn w2_06_custom_constraint_ground_last_clamp_transitive_wake_disabled_and_kinematic() {
    // Part A: Dynamic custom block runs BEFORE built-in ground contact (ground-last), so the
    // static floor catches a strong downward dynamic custom push in the very same substep.
    {
        let cfg = SolverConfig {
            enable_sleeping: false,
            substeps: 1,
            ..Default::default()
        };
        let mut w = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        w.attach_shape(floor, box_desc(10.0, 0.5)).unwrap();
        let lower = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
            .unwrap();
        w.attach_shape(lower, box_desc(0.5, 0.5)).unwrap();
        let upper = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 3.0)))
            .unwrap();
        w.attach_shape(upper, box_desc(0.5, 0.5)).unwrap();
        w.register_custom_constraint(DownwardPairPush {
            bodies: [lower, upper],
        })
        .unwrap();
        w.step_default(DT).unwrap();
        let (v_lower, _) = w.body_velocity(lower).unwrap();
        assert!(
            v_lower.y >= -0.05,
            "ground contact failed to catch dynamic custom push in same substep (ground-last violated): vy={}",
            v_lower.y
        );
    }

    // Part B: Custom row impulse clamped to `[min, max]` and `effective_mass == 0.0` zeroed.
    {
        let cfg = SolverConfig {
            enable_sleeping: false,
            substeps: 1,
            ..Default::default()
        };
        let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        w.attach_shape(b, box_desc(0.5, 0.5)).unwrap(); // area = 1.0 => mass = 1.0
        w.register_custom_constraint(ClampAndZeroMassCustom { bodies: [b] })
            .unwrap();
        w.step_default(DT).unwrap();
        let (v, _) = w.body_velocity(b).unwrap();
        assert!(
            (v.x - 1.0).abs() < 1.0e-5,
            "custom row impulse was not clamped to max_impulse=1.0: vx={}",
            v.x
        );
        assert!(
            v.y.abs() < 1.0e-6,
            "inactive effective_mass==0.0 custom row leaked impulse: vy={}",
            v.y
        );
    }

    // Part C: Transitive dynamic support wake closure `A -> B -> C` even when `B -> C` is
    // registered BEFORE `A -> B`.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let mut desc = BodyDesc2d::dynamic_at(Vec2::ZERO);
        desc.start_asleep = true;
        let a = w.create_body(desc).unwrap();
        let b = w
            .create_body(BodyDesc2d {
                position: Vec2::new(5.0, 0.0),
                ..desc
            })
            .unwrap();
        let c = w
            .create_body(BodyDesc2d {
                position: Vec2::new(10.0, 0.0),
                ..desc
            })
            .unwrap();
        for body in [a, b, c] {
            w.attach_shape(body, circle_desc(0.4)).unwrap();
        }
        // Register B->C BEFORE A->B to guarantee fixed-point closure is order-independent.
        w.register_custom_constraint(SimplePushCustom {
            bodies: [b],
            support: Some(c),
            force_y: 0.0,
        })
        .unwrap();
        w.register_custom_constraint(SimplePushCustom {
            bodies: [a],
            support: Some(b),
            force_y: 0.0,
        })
        .unwrap();
        // Put A, B, C to sleep after registration; step once to verify they stay asleep.
        for body in [a, b, c] {
            w.set_body_sleeping(body, true).unwrap();
        }
        w.step_default(DT).unwrap();
        assert!(!w.is_body_awake(a).unwrap());
        assert!(!w.is_body_awake(b).unwrap());
        assert!(!w.is_body_awake(c).unwrap());

        // Now wake A only — B and C MUST both wake transitively on the very next tick!
        w.wake_body(a).unwrap();
        w.step_default(DT).unwrap();
        assert!(w.is_body_awake(b).unwrap(), "B did not wake from A -> B");
        assert!(
            w.is_body_awake(c).unwrap(),
            "C did not wake transitively from A -> B -> C"
        );
    }

    // Part D: Disabled permanent endpoint skips the entire block (no wake, no impulse).
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(5.0, 0.0)))
            .unwrap();
        w.attach_shape(a, box_desc(0.5, 0.5)).unwrap();
        w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
        w.register_custom_constraint(PairLinkCustom {
            bodies: [a, b],
            body0_is_dynamic: true,
            push_x: 5.0,
        })
        .unwrap();
        w.set_body_enabled(a, false).unwrap();
        w.step_default(DT).unwrap();
        let (vb, _) = w.body_velocity(b).unwrap();
        assert!(
            vb.length() < 1.0e-6,
            "disabled permanent endpoint still let custom block push B: vb={vb:?}"
        );
        // Sleeping B must stay asleep while A is disabled.
        w.set_body_sleeping(b, true).unwrap();
        w.step_default(DT).unwrap();
        assert!(!w.is_body_awake(b).unwrap());
    }

    // Part E: Stationary kinematic in custom constraint does NOT wake sleeping dynamic partner;
    // moving/teleported kinematic DOES wake it.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let kin = w.create_body(BodyDesc2d::kinematic_at(Vec2::ZERO)).unwrap();
        w.attach_shape(kin, box_desc(0.5, 0.5)).unwrap();
        let dyn_b = w
            .create_body(BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::new(5.0, 0.0))
            })
            .unwrap();
        w.attach_shape(dyn_b, box_desc(0.5, 0.5)).unwrap();
        w.register_custom_constraint(PairLinkCustom {
            bodies: [kin, dyn_b],
            body0_is_dynamic: false,
            push_x: 0.0,
        })
        .unwrap();
        w.set_body_sleeping(dyn_b, true).unwrap();

        // Stationary kinematic must NOT wake sleeping dynamic partner.
        w.step_default(DT).unwrap();
        assert!(
            !w.is_body_awake(dyn_b).unwrap(),
            "stationary kinematic woke sleeping dynamic custom partner"
        );

        // Moving kinematic MUST wake sleeping dynamic partner.
        w.set_body_velocity(kin, Vec2::new(1.0, 0.0), 0.0).unwrap();
        w.step_default(DT).unwrap();
        assert!(
            w.is_body_awake(dyn_b).unwrap(),
            "moving kinematic failed to wake sleeping dynamic custom partner"
        );
    }
}

// ============================================================================
// Finding 7 [P1]: `set_body_target_transform` exact substep rotation (90 deg,
// 1 and 4 substeps) aligned with `predicted_step_pose`
// ============================================================================

#[test]
fn w2_07_set_body_target_transform_90_deg_exact_1_and_4_substeps() {
    for substeps in [1u32, 4] {
        let cfg = SolverConfig {
            substeps,
            ..Default::default()
        };
        let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let k = w
            .create_body(BodyDesc2d::kinematic_at(Vec2::new(1.0, 2.0)))
            .unwrap();
        // Attach an offset shape so non-zero local_center is also exercised.
        let mut sd = box_desc(0.5, 0.25);
        sd.local_transform = Transform2 {
            p: Vec2::new(0.4, -0.2),
            q: Rot2::IDENTITY,
        };
        w.attach_shape(k, sd).unwrap();

        let target = Transform2 {
            p: Vec2::new(3.0, -1.0),
            q: Rot2::from_radians(std::f32::consts::FRAC_PI_2),
        };
        w.set_body_target_transform(k, target, DT).unwrap();
        let predicted = w.predicted_step_pose(k, DT).unwrap();
        w.step_default(DT).unwrap();
        let actual = w.body_transform(k).unwrap();

        assert_eq!(
            actual, predicted,
            "predicted_step_pose diverged from step(dt) for substeps={substeps}"
        );
        assert!(
            (actual.p - target.p).length() < 1.0e-4,
            "translation error too large for substeps={substeps}: actual={:?}, target={:?}",
            actual.p,
            target.p
        );
        let rel = target.q.inv_mul(actual.q);
        let angle_err = baryx_foundation::math::atan2(rel.sin, rel.cos).abs();
        let tol = if substeps == 1 { 2.0e-4 } else { 1.0e-5 };
        assert!(
            angle_err < tol,
            "90-deg rotation error {angle_err} >= {tol} for substeps={substeps}"
        );
    }
}

// ============================================================================
// Finding 9 [P1/P2]: `apply_wind`, `explode`, `chain.rs`, and `Multiply`
// friction overflow guard
// ============================================================================

#[test]
fn w2_09_wind_clamps_drag_lift_angular_and_compound_once() {
    // 1. Pure lift (`drag = 0.0, lift = 50.0`) on an asymmetric tilted airfoil must be clamped
    // so body does not explode past wind speed while still producing non-zero lift.
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let b = w
        .create_body(BodyDesc2d {
            rotation: Rot2::from_radians(0.35),
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    let s = w.attach_shape(b, box_desc(1.0, 0.1)).unwrap();
    // Establish an actual step dt of 0.1s (6x larger than default 1/60) to verify wind uses
    // the world's actual step dt rather than hardcoded 1/60!
    w.step_default(0.1).unwrap();
    w.apply_wind(s, WindDesc2d::new(Vec2::new(10.0, 0.0), 0.0, 50.0))
        .unwrap();
    w.step_default(0.1).unwrap();
    let (v, _) = w.body_velocity(b).unwrap();
    assert!(
        v.length() <= 10.05,
        "pure lift wind overshot wind speed with dt=0.1: v={v:?}"
    );
    assert!(
        v.y.abs() > 0.1,
        "pure lift wind produced no lift impulse: v={v:?}"
    );

    // 2. Multi-shape compound `apply_wind_to_body` clamps total impulse across all shapes once.
    let mut wc = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let comp = wc.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    for i in 0..4 {
        let mut sd = box_desc(0.5, 0.5);
        sd.local_transform.p = Vec2::new((i as f32 - 1.5) * 1.2, 0.0);
        wc.attach_shape(comp, sd).unwrap();
    }
    wc.step_default(DT).unwrap();
    wc.apply_wind_to_body(comp, WindDesc2d::new(Vec2::new(5.0, 0.0), 500.0, 500.0))
        .unwrap();
    wc.step_default(DT).unwrap();
    let (vc, ang_c) = wc.body_velocity(comp).unwrap();
    assert!(
        vc.length() <= 5.05 && ang_c.abs() < 20.0,
        "compound apply_wind_to_body overshot wind speed: v={vc:?}, ang={ang_c}"
    );

    // 3. Spinning body with offset fixture (distinct from body COM via central hub) accounts
    // for angular lever arm `v + w x r` and damps spin passively without overshoot.
    let mut ws = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let spin = ws
        .create_body(BodyDesc2d {
            angular_velocity: 20.0,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    let mut hub = circle_desc(0.5);
    hub.density = 50.0;
    ws.attach_shape(spin, hub).unwrap();
    let mut off = box_desc(0.5, 0.5);
    off.local_transform.p = Vec2::new(2.0, 0.0);
    off.density = 0.5;
    let ss = ws.attach_shape(spin, off).unwrap();
    ws.step_default(DT).unwrap();
    ws.apply_wind(ss, WindDesc2d::new(Vec2::ZERO, 200.0, 0.0))
        .unwrap();
    ws.step_default(DT).unwrap();
    let (_, ang_after) = ws.body_velocity(spin).unwrap();
    assert!(
        ang_after > -0.5 && ang_after < 19.5,
        "wind on spinning offset fixture failed to damp spin passively: ang={ang_after}"
    );
}

#[test]
fn w2_09_explode_sensor_only_atomic_finiteness_and_f64_far_origin() {
    // 1. SensorMode::Only returns Ok(0) immediately without waking any body.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let b = w
            .create_body(BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::new(1.0, 0.0))
            })
            .unwrap();
        let mut sd = circle_desc(0.5);
        sd.is_sensor = true;
        w.attach_shape(b, sd).unwrap();
        let mut desc = ExplosionDesc2d::new(Vec2::ZERO, 5.0, 0.0, 50.0);
        desc.filter.sensor_mode = SensorMode::Only;
        assert_eq!(w.explode(desc), Ok(0));
        assert!(!w.is_body_awake(b).unwrap());
    }

    // 2. Atomic finiteness: multi-shape body whose per-shape impulses are individually finite
    // but sum to +Inf MUST return Err(NonFinite) without waking or mutating ANY body.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let bystander = w
            .create_body(BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::new(-1.0, 0.0))
            })
            .unwrap();
        w.attach_shape(bystander, circle_desc(0.5)).unwrap();

        let target = w
            .create_body(BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::new(1.0, 0.0))
            })
            .unwrap();
        for y in [-0.25, 0.25] {
            let mut sd = box_desc(0.5, 0.2);
            sd.local_transform.p = Vec2::new(0.0, y);
            sd.density = 1.0e-3;
            w.attach_shape(target, sd).unwrap();
        }
        w.sync_queries();
        let desc = ExplosionDesc2d::new(Vec2::ZERO, 5.0, 0.0, 1.0e38);
        assert_eq!(w.explode(desc), Err(PhysicsError::NonFinite));
        assert!(
            !w.is_body_awake(bystander).unwrap(),
            "bystander was woken before atomic explosion finiteness validation failed"
        );
        assert!(
            !w.is_body_awake(target).unwrap(),
            "target was woken before atomic explosion finiteness validation failed"
        );
        assert_eq!(w.body_velocity(bystander).unwrap().0, Vec2::ZERO);
        assert_eq!(w.body_velocity(target).unwrap().0, Vec2::ZERO);
    }

    // 3. World2dF64 far-origin (1e8 m) explode & apply_wind match origin behavior.
    #[cfg(feature = "f64-world")]
    {
        let far = DVec2::new(1.0e8, -1.0e8);
        let run_explode = |origin: DVec2, world_off: DVec2| {
            let mut w =
                World2dF64::try_with_origin(origin, Vec2::ZERO, SolverConfig::default()).unwrap();
            let b = w
                .create_body_f64(
                    world_off.offset(Vec2::new(2.0, 0.0)),
                    BodyDesc2d::dynamic_at(Vec2::ZERO),
                )
                .unwrap();
            w.attach_shape(b, circle_desc(0.5)).unwrap();
            let hit = w
                .explode(ExplosionDesc2d::new(world_off, 5.0, 0.0, 20.0))
                .unwrap();
            (hit, w.body_velocity(b).unwrap())
        };
        let (h0, v0) = run_explode(DVec2::ZERO, DVec2::ZERO);
        let (h1, v1) = run_explode(far, far);
        assert_eq!(h0, 1);
        assert_eq!(h1, 1);
        assert!((v0.0 - v1.0).length() < 1.0e-4);

        // Wind lever arm at far origin (1e8 m) computed in local space without f32 cancellation!
        let run_wind = |origin: DVec2| {
            let mut w =
                World2dF64::try_with_origin(origin, Vec2::ZERO, SolverConfig::default()).unwrap();
            let b = w
                .create_body_f64(origin, BodyDesc2d::dynamic_at(Vec2::ZERO))
                .unwrap();
            let mut sd = box_desc(0.5, 0.25);
            sd.local_transform.p = Vec2::new(0.0, 1.0);
            let s = w.attach_shape(b, sd).unwrap();
            w.apply_wind(s, WindDesc2d::new(Vec2::new(10.0, 0.0), 1.0, 0.0))
                .unwrap();
            w.step(DT, &InlineScheduler).unwrap();
            w.body_velocity(b).unwrap()
        };
        let w0 = run_wind(DVec2::ZERO);
        let w1 = run_wind(far);
        assert!(
            (w0.0 - w1.0).length() < 1.0e-5 && (w0.1 - w1.1).abs() < 1.0e-5,
            "World2dF64 far-origin wind diverged: origin={w0:?}, far={w1:?}"
        );
    }
}

#[test]
fn w2_09_chain_prevalidation_atomic_and_multiply_friction_finite() {
    // Part A: `chain.rs` pre-validates EVERY handle before mutating or detaching ANY segment.
    {
        let mut w = World2d::new();
        let ground = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let chain = w
            .attach_chain(
                ground,
                &ChainDesc2d::open(vec![
                    Vec2::new(0.0, 0.0),
                    Vec2::new(1.0, 0.0),
                    Vec2::new(2.0, 0.0),
                    Vec2::new(3.0, 0.0),
                ]),
            )
            .unwrap();
        let shapes = chain.shapes().to_vec();
        assert_eq!(shapes.len(), 3);

        // Replace the LAST segment handle with a Circle shape (not a ChainSegment).
        w.replace_shape(shapes[2], circle_desc(0.25)).unwrap();

        // `set_chain_all_materials` and `detach_chain` MUST reject atomically without touching shapes[0..2].
        let orig_f0 = w.shape(shapes[0]).unwrap().friction;
        assert_eq!(
            w.set_chain_all_materials(
                &chain,
                ChainMaterial2d {
                    friction: 0.9,
                    restitution: 0.5,
                    rolling_resistance: 0.1,
                    tangent_speed: 0.0,
                    ..Default::default()
                },
            ),
            Err(PhysicsError::InvalidHandle)
        );
        assert_eq!(w.shape(shapes[0]).unwrap().friction, orig_f0);
        assert_eq!(w.detach_chain(&chain), Err(PhysicsError::InvalidHandle));
        // Verify shapes[0] and shapes[1] are still live and unmodified!
        assert!(w.shape(shapes[0]).is_some());
        assert!(w.shape(shapes[1]).is_some());
        assert!(w.shape(shapes[2]).is_some());
    }

    // Part B: Quarantined chain owner rejected atomically.
    {
        let mut w = World2d::new();
        let kin = w
            .create_body(BodyDesc2d::kinematic_at(Vec2::new(2.5e38, 0.0)))
            .unwrap();
        let chain = w
            .attach_chain(
                kin,
                &ChainDesc2d::open(vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0)]),
            )
            .unwrap();
        w.set_body_velocity(kin, Vec2::new(2.5e38, 0.0), 0.0)
            .unwrap();
        w.step_default(1.0).unwrap();
        assert!(
            !w.events().quarantined.is_empty(),
            "expected kinematic body to be quarantined"
        );
        assert_eq!(
            w.set_chain_all_materials(
                &chain,
                ChainMaterial2d {
                    friction: 0.5,
                    restitution: 0.2,
                    rolling_resistance: 0.0,
                    tangent_speed: 0.0,
                    ..Default::default()
                },
            ),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(w.detach_chain(&chain), Err(PhysicsError::NonFinite));
        assert!(w.shape(chain.shapes()[0]).is_some());
    }

    // Part C: `CoefficientCombineRule::Multiply` with `1e20 * 1e20` friction clamps cleanly to
    // finite `f32::MAX` without quarantine or binary encoding failure.
    {
        let mut w =
            World2d::try_with_config(Vec2::new(0.0, -9.81), SolverConfig::default()).unwrap();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        let mut fs = box_desc(10.0, 0.5);
        fs.friction = 1.0e20;
        let f_id = w.attach_shape(floor, fs).unwrap();
        w.set_shape_combine_rules(
            f_id,
            CoefficientCombineRule::Multiply,
            CoefficientCombineRule::Max,
        )
        .unwrap();

        let box_b = w
            .create_body(BodyDesc2d {
                linear_velocity: Vec2::new(2.0, -1.0),
                ..BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.49))
            })
            .unwrap();
        let mut bs = box_desc(0.5, 0.5);
        bs.friction = 1.0e20;
        let b_id = w.attach_shape(box_b, bs).unwrap();
        w.set_shape_combine_rules(
            b_id,
            CoefficientCombineRule::Multiply,
            CoefficientCombineRule::Max,
        )
        .unwrap();

        for _ in 0..5 {
            w.step_default(DT).unwrap();
            assert!(
                w.events().quarantined.is_empty(),
                "Multiply 1e20 * 1e20 friction triggered quarantine"
            );
        }
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes)
            .expect("binary encode must succeed with clamped finite Multiply friction");
        let mut roundtrip = World2d::new();
        roundtrip.decode_binary_state(&bytes).unwrap();
        assert_eq!(
            w.canonical_digest(DigestMode::ExactInternal).unwrap(),
            roundtrip
                .canonical_digest(DigestMode::ExactInternal)
                .unwrap()
        );
    }
}
