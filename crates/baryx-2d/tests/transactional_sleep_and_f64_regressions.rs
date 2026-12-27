//! Wave 5D regression tests for transactional edits, sleep, and hybrid precision.
#![forbid(unsafe_code)]
use baryx_2d::{foundation::hash::CanonicalHasher, *};
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering::SeqCst},
};

#[cfg(feature = "std")]
#[global_allocator]
static COUNTER: core::disjoint::CountingSystem = core::disjoint::CountingSystem::new();
const DT: f32 = 1. / 60.;
fn world() -> World2d {
    World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap()
}
fn disk() -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()))
}
fn at(x: f32) -> Transform2 {
    Transform2 {
        p: Vec2::X * x,
        q: Rot2::IDENTITY,
    }
}

#[derive(Clone)]
struct SharedCounter([BodyId; 1], Arc<AtomicU8>);
impl WorldExtension for SharedCounter {
    fn extension_id(&self) -> u32 {
        1
    }
    fn capture_tier1(&self, out: &mut Vec<u8>) {
        out.push(self.1.load(SeqCst));
    }
    fn restore_tier1(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.1.store(bytes[0], SeqCst);
        Ok(())
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) {
        h.push_u32(self.1.load(SeqCst).into());
    }
}
impl UserConstraint for SharedCounter {
    fn bodies(&self) -> &[BodyId] {
        &self.0
    }
    fn prepare_step(&mut self, _: &mut ConstraintStageContext<'_>) {
        self.1.fetch_add(1, SeqCst);
    }
    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        if ctx.step == 2 {
            ctx.rows_mut()[0].impulse = 0.25;
        }
    }
}

fn dropped_trial_restores_shared_constraint_payload() {
    let mut w = world();
    let id = w.create_body(BodyDesc2d::default()).unwrap();
    let count = Arc::new(AtomicU8::new(7));
    w.attach_shape(id, disk()).unwrap();
    w.register_constraint_rows(
        SharedCounter([id], count.clone()),
        1,
        0,
        &[Jacobian2d {
            row: 0,
            body: id,
            linear: Vec2::X,
            angular: 0.,
        }],
    )
    .unwrap();
    {
        let mut step = w.begin_step(DT).unwrap();
        while step.continue_step().unwrap() {}
        assert_eq!(count.load(SeqCst), 8);
    }
    assert_eq!(count.load(SeqCst), 7);
    w.step_default(DT).unwrap();
    assert_eq!(count.load(SeqCst), 8);

    // The second tick requests a wake during the solver, forcing an attempt restart.
    w.set_body_sleeping(id, true).unwrap();
    {
        let mut step = w.begin_step(DT).unwrap();
        for _ in 0..step.stage_count() {
            assert!(step.continue_step_batched(usize::MAX).unwrap());
        }
        assert_eq!(step.current_stage(), 0);
        assert_eq!(count.load(SeqCst), 8);
        while step.continue_step().unwrap() {}
        assert_eq!(count.load(SeqCst), 9);
    }
    assert_eq!(count.load(SeqCst), 8);
    assert_eq!(w.is_body_awake(id), Some(false));
}

fn failed_sleep_preserves_teleported_contacts_and_events() {
    for blocked_by_neighbor in [false, true] {
        let mut w = world();
        let ground = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let id = w
            .create_body(BodyDesc2d {
                enable_sleep: blocked_by_neighbor,
                ..BodyDesc2d::dynamic_at(Vec2::X)
            })
            .unwrap();
        for body in [ground, id] {
            w.attach_shape(body, disk()).unwrap();
        }
        w.step_default(DT).unwrap();
        assert_eq!(w.events().contacts[0].kind, ContactEventKind::Begin);
        w.set_body_transform(id, at(4.)).unwrap();
        if blocked_by_neighbor {
            let other = w
                .create_body(BodyDesc2d {
                    enable_sleep: false,
                    ..BodyDesc2d::dynamic_at(Vec2::X * 6.)
                })
                .unwrap();
            w.create_joint(JointDesc2d::filter(id, other)).unwrap();
        }
        let mut before = Vec::new();
        w.encode_binary_state(&mut before).unwrap();
        assert_eq!(
            w.set_body_sleeping(id, true),
            Err(PhysicsError::InvalidParameter)
        );
        let mut after = Vec::new();
        w.encode_binary_state(&mut after).unwrap();
        assert!(before == after, "failed sleep changed world state");
        w.step_default(DT).unwrap();
        assert_eq!(w.events().contacts.len(), 1);
        assert_eq!(w.events().contacts[0].kind, ContactEventKind::End);
    }
}

#[cfg(feature = "std")]
fn unstepped_static_edits_stop_allocating() {
    let mut w = world();
    let id = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    w.attach_shape(id, disk()).unwrap();
    w.set_body_transform(id, at(1.)).unwrap();
    let before = COUNTER.counts();
    for x in 2..1024 {
        w.set_body_transform(id, at(x as f32)).unwrap();
    }
    assert_eq!(COUNTER.counts(), before);
}

fn soft_reconcile_respects_joint_exclusions_and_real_sleeping_overlaps() {
    for synced in [false, true] {
        for excluded in [false, true] {
            let mut w = world();
            let a = w.create_body(BodyDesc2d::default()).unwrap();
            let b = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::X * 1.02))
                .unwrap();
            for id in [a, b] {
                w.attach_shape(id, disk()).unwrap();
            }
            if excluded {
                w.create_joint(JointDesc2d::filter(a, b)).unwrap();
            }
            w.set_body_sleeping(a, true).unwrap();
            w.set_body_sleeping(b, true).unwrap();
            if synced {
                w.sync_queries().unwrap();
            }
            assert_eq!(
                w.reconcile_body_state(b, at(0.98), Vec2::ZERO, 0., Default::default()),
                Ok(ReconcileOutcome::SoftReconciled)
            );
            assert_eq!(w.is_body_awake(b), Some(!excluded));
        }
    }
}

#[cfg(feature = "f64-world")]
mod hybrid {
    use super::*;
    fn moving_world() -> World2dF64 {
        let mut w = World2dF64::try_with_config(Vec2::ZERO, Default::default()).unwrap();
        let id = w
            .create_body_f64(DVec2::X * 1e8, BodyDesc2d::default())
            .unwrap();
        w.attach_shape(id, disk()).unwrap();
        w.set_body_velocity(id, Vec2::X, 0.).unwrap();
        w.step_default(DT).unwrap();
        assert_eq!(w.moved_bodies_f64().len(), 1);
        w
    }
    fn bytes(w: &World2dF64) -> Vec<u8> {
        let mut out = Vec::new();
        w.encode_binary_state(&mut out).unwrap();
        out
    }
    pub(super) fn sync_error_preserves_decodable_move_history() {
        let mut w = moving_world();
        let before = bytes(&w);
        let result: Result<(), _> = w.try_sync_transaction(|trial| {
            trial.step_default(DT)?;
            Err(PhysicsError::InvalidParameter)
        });
        assert_eq!(result, Err(PhysicsError::InvalidParameter));
        let after = bytes(&w);
        World2dF64::new().decode_binary_state(&after).unwrap();
        assert!(before == after);
    }
    pub(super) fn dropped_finalized_step_restores_previous_positions() {
        let mut w = moving_world();
        let before = bytes(&w);
        {
            let mut step = w.begin_step(DT).unwrap();
            while step.continue_step().unwrap() {}
            assert!(step.is_complete());
        }
        assert!(before == bytes(&w));
    }
    pub(super) fn point_impulse_preserves_sub_ulp_lever_arm() {
        let mut w = World2dF64::new();
        let position = DVec2::X * 1e8;
        let id = w.create_body_f64(position, BodyDesc2d::default()).unwrap();
        w.set_body_mass_properties(id, 1., Vec2::X * 0.25, 2.)
            .unwrap();
        w.apply_impulse_at_point(id, Vec2::Y, position + DVec2::X * 0.75)
            .unwrap();
        assert_eq!(w.body_velocity(id), Some((Vec2::Y, 0.25)));
    }
}

// CountingSystem measures the entire process. Keep all cases in one test even under libtest.
#[test]
fn world_2d_transactional_sleep_and_f64() {
    #[cfg(feature = "std")]
    unstepped_static_edits_stop_allocating();
    dropped_trial_restores_shared_constraint_payload();
    failed_sleep_preserves_teleported_contacts_and_events();
    soft_reconcile_respects_joint_exclusions_and_real_sleeping_overlaps();
    #[cfg(feature = "f64-world")]
    {
        hybrid::sync_error_preserves_decodable_move_history();
        hybrid::dropped_finalized_step_restores_previous_positions();
        hybrid::point_impulse_preserves_sub_ulp_lever_arm();
    }
}
