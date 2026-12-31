use super::*;
const DT: f32 = 1. / 60.;

fn ball() -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.25).unwrap()))
}
fn scene(count: usize, bullet: bool) -> (World2d, ShapeId, Vec<ShapeId>) {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_dynamic_ccd: true,
            ..Default::default()
        },
    )
    .unwrap();
    let id = w
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
        .unwrap();
    let floor = w
        .attach_shape(
            id,
            ShapeDesc2d::new(Shape2d::Box(
                baryx_geom2d::Box2d::try_new(Vec2::new(200., 0.5)).unwrap(),
            )),
        )
        .unwrap();
    let shapes = (0..count)
        .map(|i| {
            let mut d = BodyDesc2d::dynamic_at(Vec2::new(i as f32, if bullet { 2. } else { 0.25 }));
            d.is_bullet = bullet;
            d.linear_velocity = -Vec2::Y * if bullet { 240. } else { 1. };
            let owner = w.create_body(d).unwrap();
            w.attach_shape(owner, ball()).unwrap()
        })
        .collect();
    (w, floor, shapes)
}

#[test]
fn live_hook_count_survives_restores_and_rejects_drift() {
    let mut w = World2d::new();
    let body = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let mut d = ball();
    d.enable_contact_hooks = true;
    let a = w.attach_shape(body, d).unwrap();
    let b = w.attach_shape(body, ball()).unwrap();
    assert_eq!(w.hooked_shape_count, 1);
    for _ in 0..2 {
        w.set_shape_contact_hooks(b, true).unwrap();
    }
    assert_eq!(w.hooked_shape_count, 2);
    w.validate_invariants().unwrap();
    w.hooked_shape_count -= 1;
    assert!(w.validate_invariants().is_err());
    w.hooked_shape_count += 1;
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.set_shape_contact_hooks(a, false).unwrap();
    w.detach_shape(b).unwrap();
    assert_eq!(w.hooked_shape_count, 0);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(w.hooked_shape_count, 2);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    w.destroy_body(body).unwrap();
    assert_eq!(w.hooked_shape_count, 0);
    w.decode_binary_state(&bytes).unwrap();
    assert_eq!(w.hooked_shape_count, 2);
    w.validate_invariants().unwrap();
    let mut again = Vec::new();
    w.encode_binary_state(&mut again).unwrap();
    assert_eq!(bytes, again);
}

struct RejectAll;
impl PureParallelContactFilter for RejectAll {
    fn should_collide(&self, _: ShapeId, _: BodyId, _: u64, _: ShapeId, _: BodyId, _: u64) -> bool {
        false
    }
}
impl PhysicsHooks2d for RejectAll {
    fn pair_filter(&self) -> &dyn PureParallelContactFilter {
        self
    }
    fn modify_solver_contacts(&self, _: ContactContext2d, _: &mut SolverContact2d) {
        panic!("unexpected ordered hook");
    }
}
#[test]
fn dormant_opt_in_keeps_pair_filter() {
    for bullet in [false, true] {
        let (mut w, _, _) = scene(3, bullet);
        let (mut reference, _, _) = scene(3, bullet);
        w.step_with_hooks(DT, &InlineScheduler, &RejectAll).unwrap();
        reference
            .step_with_filter(DT, &InlineScheduler, RejectAll.pair_filter())
            .unwrap();
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            reference.state_digest(DigestMode::ExactInternal).unwrap()
        );
        assert!(w.trial.is_none());
    }
}

struct Invalid;
impl PhysicsHooks2d for Invalid {
    fn modify_solver_contacts(&self, _: ContactContext2d, c: &mut SolverContact2d) {
        c.friction = f32::NAN;
    }
}
#[test]
fn sparse_invalid_discrete_and_ccd_retry_exactly() {
    for bullet in [false, true] {
        let setup = || {
            let (mut w, _, shapes) = scene(99, bullet);
            w.set_shape_contact_hooks(shapes[91], true).unwrap();
            w
        };
        let mut w = setup();
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            w.step_with_hooks(DT, &InlineScheduler, &Invalid),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(before, w.state_digest(DigestMode::ExactInternal).unwrap());
        w.validate_invariants().unwrap();
        let mut reference = setup();
        reference.step(DT).unwrap();
        w.step(DT).unwrap();
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            reference.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}

#[cfg(feature = "std")]
mod sparse {
    use super::*;
    use crate::SimdMode;
    use ::core::cell::Cell;
    use baryx_core::disjoint::CountingSystem;
    use baryx_core::scheduler::ResidentThreadPool;

    #[global_allocator]
    static COUNTER: CountingSystem = CountingSystem::new();

    struct Policy {
        mode: ContactResponseMode,
        solved: Cell<u32>,
    }
    impl PhysicsHooks2d for Policy {
        fn modify_solver_contacts(&self, _: ContactContext2d, c: &mut SolverContact2d) {
            c.friction = 0.37;
            c.restitution = 0.05;
            c.mass_scale.inv_mass[1] = 0.75;
            c.report_solved = true;
        }
        fn ordered_pre_solve(&self, pair: ContactContext2d, c: &mut SolverContact2d, _: &mut u64) {
            if pair.b.0.index == 46 {
                c.mode = self.mode;
            }
        }
        fn on_contact_solved(&self, pair: ContactContext2d, _: ContactImpulse2d) {
            assert!(pair.b.0.index > self.solved.get());
            self.solved.set(pair.b.0.index);
        }
    }
    fn stack(simd_mode: SimdMode) -> World2d {
        let (mut w, _, shapes) = scene(199, false);
        w.set_config(SolverConfig {
            simd_mode,
            enable_sleeping: false,
            min_parallel_color_constraints: 32,
            ..*w.config()
        })
        .unwrap();
        w.set_gravity(-Vec2::Y * 10.).unwrap();
        for i in [45, 178] {
            w.set_shape_contact_hooks(shapes[i], true).unwrap();
        }
        w
    }
    #[test]
    fn opt_in_one_percent_replays_across_workers_and_widths() {
        use ContactResponseMode::{Ignore, Sensor, Solve};
        let mut expected = None;
        for workers in [1, 8] {
            let scheduler = ResidentThreadPool::new(workers);
            for simd_mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                let mut w = stack(simd_mode);

                let mut replay = Vec::new();
                for mode in [Solve, Solve, Solve, Sensor, Ignore, Solve] {
                    let policy = Policy {
                        mode,
                        solved: Cell::new(0),
                    };
                    w.step_with_hooks(DT, &scheduler, &policy).unwrap();
                    assert_eq!(policy.solved.get(), 179);
                    if mode == Sensor {
                        assert!(w.events().sensors.iter().any(|e| e.entered));
                    }
                    w.validate_invariants().unwrap();
                    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();

                    replay.push(digest);
                }
                assert_eq!(expected.get_or_insert_with(|| replay.clone()), &replay);
            }
        }
    }
    #[test]
    fn opt_in_one_percent_steady_step_does_not_allocate() {
        extern crate std;
        // Process-wide counters include unrelated tests under parallel libtest.
        let isolated = std::env::args().any(|arg| arg == "--exact");
        let mut w = stack(SimdMode::Auto);
        let scheduler = ResidentThreadPool::new(8);
        let policy = Policy {
            mode: ContactResponseMode::Solve,
            solved: Cell::new(0),
        };
        for _ in 0..12 {
            policy.solved.set(0);
            w.step_with_hooks(DT, &scheduler, &policy).unwrap();
        }
        let before = COUNTER.counts();
        for _ in 0..4 {
            policy.solved.set(0);
            w.step_with_hooks(DT, &scheduler, &policy).unwrap();
            assert_eq!(policy.solved.get(), 179);
        }
        if isolated {
            assert_eq!(COUNTER.counts(), before);
        }
    }
}
