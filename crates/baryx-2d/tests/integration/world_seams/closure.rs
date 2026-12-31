use super::*;
use baryx_2d::{
    core::{events::ContactEventKind, solver_sets::Softness},
    foundation::{
        bvh::Ray2d,
        math::{Aabb2, Rot2, sqrt_f32},
    },
    geom::Segment2d,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
fn at(p: V) -> T {
    T {
        p,
        ..Default::default()
    }
}
fn empty() -> World2d {
    World2d::try_with_config(V::ZERO, Default::default()).unwrap()
}
fn add(w: &mut World2d, d: BodyDesc2d, s: ShapeDesc2d) -> (BodyId, ShapeId) {
    let b = w.create_body(d).unwrap();
    (b, w.attach_shape(b, s).unwrap())
}
fn disk(r: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(r).unwrap()))
}
fn rect(x: f32, y: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(V::new(x, y)).unwrap()))
}
fn pair() -> (World2d, BodyId, BodyId) {
    let mut w = empty();
    let a = add(&mut w, BodyDesc2d::default(), disk(0.5)).0;
    let b = add(&mut w, BodyDesc2d::dynamic_at(V::X * 2.), disk(0.5)).0;
    (w, a, b)
}
#[derive(Clone, Copy)]
enum Mode {
    Take,
    Change,
    Push,
    BadPrepare,
    BadSolve,
    Extra(u32),
    Tree(u32),
    Quiet,
    Timed,
    Motor,
}
#[derive(Clone)]
struct Rows {
    ids: Vec<BodyId>,
    mode: Mode,
    calls: Arc<AtomicUsize>,
    ticks: u32,
}
fn rows(ids: &[BodyId], mode: Mode) -> Rows {
    Rows {
        ids: ids.to_vec(),
        mode,
        calls: Arc::default(),
        ticks: 0,
    }
}
impl UserConstraint for Rows {
    fn bodies(&self) -> &[BodyId] {
        if matches!(self.mode, Mode::Change) && self.calls.fetch_add(1, Ordering::SeqCst) > 0 {
            &[]
        } else {
            &self.ids
        }
    }
    fn collect_dependencies(&self, v: &mut Vec<SolverOwner>) {
        match self.mode {
            Mode::Extra(i) => v.push(SolverOwner::Rigid(i)),
            Mode::Tree(i) => v.push(SolverOwner::Articulation(i)),
            _ => {}
        }
    }
    fn prepare_step(&mut self, c: &mut ConstraintStageContext<'_>) {
        let row = &mut c.rows_mut()[0];
        row.effective_mass = 1.;
        row.min_impulse = -0.1;
        row.max_impulse = 0.1;
        if matches!(self.mode, Mode::Motor) {
            row.softness = Softness::RIGID;
            row.effective_mass = std::f32::consts::PI * 0.125;
            row.bias = -1.;
        }
        self.ticks += 1;
        if matches!(self.mode, Mode::BadPrepare) {
            c.rows_mut()[0].bias = f32::NAN
        }
    }
    fn solve_rows(&mut self, c: &mut ConstraintStageContext<'_>) {
        match self.mode {
            Mode::Take => {
                c.rows_mut()[0].impulse = 0.1;
                *c = ConstraintStageContext::new(0, 0, 1, 0., 0, false, &mut []);
            }
            Mode::Timed if c.step == 91 => c.rows_mut()[0].impulse = 0.1,
            Mode::Push => c.rows_mut()[0].impulse = 0.1,
            Mode::BadSolve => c.rows_mut()[0].softness.mass_scale = f32::NAN,
            Mode::Motor => panic!("host solves this row"),
            _ => {}
        }
    }
}
impl UserConstraint2d for Rows {
    fn jacobian(&self, _: usize, id: BodyId) -> (V, f32) {
        (
            if self.ids.len() == 2 && id == self.ids[0] {
                -V::X
            } else {
                V::X
            },
            0.,
        )
    }
    fn prevents_sleep(&self) -> bool {
        !matches!(self.mode, Mode::Quiet | Mode::Timed)
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(self.ticks);
        Ok(())
    }
    fn sequential_rows(&self) -> bool {
        matches!(self.mode, Mode::Motor)
    }
    fn solve_row(&mut self, _: usize, v: f32, c: &mut ConstraintStageContext<'_>) {
        let row = &mut c.rows_mut()[0];
        solve_tgs_row(row, v, true);
    }
}
#[test]
fn replacing_context_preserves_host_rows() {
    let (mut w, a, _) = pair();
    w.register_user_constraint(rows(&[a], Mode::Take)).unwrap();
    advance(&mut w, 1);
    assert!(w.body_velocity(a).unwrap().0.x > 0.);
}
#[test]
fn registration_snapshots_bodies_once() {
    let (mut w, a, _) = pair();
    let r = rows(&[a], Mode::Change);
    let calls = r.calls.clone();
    w.register_user_constraint(r).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        w.step_with_scheduler(DT, &InlineScheduler),
        Err(PhysicsError::InvalidHandle)
    );
    let bad = BodyId::from_raw(u32::MAX, 1);
    let mut other = empty();
    assert_eq!(
        other.register_user_constraint(rows(&[bad], Mode::Change)),
        Err(PhysicsError::InvalidHandle)
    );
}
#[test]
fn cold_impulses_reset_per_substep_frame_and_toggle() {
    let (mut w, a, _) = pair();
    w.register_user_constraint(rows(&[a], Mode::Push)).unwrap();
    let dv = w.inverse_mass_at_point(a, V::ZERO, V::X).unwrap() * 0.1;
    let mut expected = 0.;
    for enable_warm_starting in [false, false, true, false, true] {
        w.set_config(SolverConfig {
            enable_warm_starting,
            substeps: 3,
            ..Default::default()
        })
        .unwrap();
        advance(&mut w, 1);
        expected += 3. * dv;
        assert!((w.body_velocity(a).unwrap().0.x - expected).abs() < 1e-5);
    }
}
#[test]
fn invalid_row_rolls_back_and_round_trips() {
    for mode in [Mode::BadPrepare, Mode::BadSolve] {
        let (mut w, a, _) = pair();
        let id = w.register_user_constraint(rows(&[a], mode)).unwrap();
        let hash = exact(&w);
        assert_eq!(
            w.step_with_scheduler(DT, &InlineScheduler),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(exact(&w), hash);
        assert_eq!(w.user_constraint::<Rows>(id).unwrap().ticks, 0);
        let mut s = World2dSnapshot::default();
        w.capture_snapshot(&mut s);
        w.restore_snapshot(&s).unwrap();
        assert_eq!(exact(&w), hash);
    }
}
#[test]
fn quarantine_cancels_whole_block() {
    // With the smaller force the first substep is finite and applies impulses.
    // The second overflows, so simply skipping subsequent solves is insufficient.
    for force in [f32::MAX, f32::MAX * 0.04] {
        let mut w = empty();
        let a = add(&mut w, BodyDesc2d::default(), disk(0.01)).0;
        let b = add(&mut w, BodyDesc2d::dynamic_at(V::X * 2.), disk(0.5)).0;
        let id = w
            .register_user_constraint(rows(&[a, b], Mode::Push))
            .unwrap();
        w.apply_force(a, V::Y * force).unwrap();
        advance(&mut w, 1);
        assert_eq!(w.events().quarantined[0].body_id, a);
        assert_eq!(w.body_velocity(b).unwrap().0, V::ZERO);
        advance(&mut w, 2);
        assert_eq!(w.body_velocity(b).unwrap().0, V::ZERO);
        let _ = exact(&w);
        assert_eq!(w.user_constraint::<Rows>(id).unwrap().ticks, 0);
    }
}
#[test]
fn undeclared_rigid_rejected_across_reuse() {
    let (mut w, a, b) = pair();
    assert_eq!(
        w.register_user_constraint(rows(&[a], Mode::Extra(b.index))),
        Err(PhysicsError::InvalidHandle)
    );
    w.destroy_body(b).unwrap();
    let c = w.create_body(BodyDesc2d::default()).unwrap();
    assert_eq!(b.index, c.index);
    assert_ne!(b, c);
    assert_eq!(
        w.register_user_constraint(rows(&[a], Mode::Extra(b.index))),
        Err(PhysicsError::InvalidHandle)
    );
}
#[test]
fn live_motor_converges_with_cumulative_limits() {
    for warm in [true, false] {
        let (mut w, a, b) = pair();
        w.set_config(SolverConfig {
            enable_warm_starting: warm,
            substeps: 2,
            extra_solver_iterations: 3,
            ..Default::default()
        })
        .unwrap();
        w.register_user_constraint(rows(&[a, b], Mode::Motor))
            .unwrap();
        advance(&mut w, 1);
        let v = w.body_velocity(b).unwrap().0.x;
        assert!((v - 0.2 * w.inverse_mass_at_point(b, V::ZERO, V::X).unwrap()).abs() < 1e-5);
        advance(&mut w, 3);
        assert!((w.body_velocity(b).unwrap().0.x - 0.5).abs() < 1e-5);
        assert!((w.body_velocity(a).unwrap().0.x + 0.5).abs() < 1e-5);
    }
}
#[test]
fn quiet_constraints_sleep_and_wake_as_one() {
    let (mut w, a, b) = pair();
    w.register_user_constraint(rows(&[a, b], Mode::Quiet))
        .unwrap();
    w.set_body_velocity(a, V::Y, 0.).unwrap();
    advance(&mut w, 60);
    assert_eq!(w.is_body_awake(b), Some(true));
    w.set_body_velocity(a, V::ZERO, 0.).unwrap();
    advance(&mut w, 60);
    for id in [a, b] {
        assert_eq!(w.is_body_awake(id), Some(false))
    }
    w.apply_impulse(a, V::Y).unwrap();
    advance(&mut w, 1);
    assert_eq!(w.is_body_awake(b), Some(true));
}
#[test]
fn rejects_articulation_dependencies_and_rebuilds_rigid_blocks() {
    let run = |i| {
        let (mut w, a, _) = pair();
        assert_eq!(
            w.register_user_constraint(rows(&[a], Mode::Tree(i))),
            Err(PhysicsError::InvalidParameter)
        );
        w.register_user_constraint(rows(&[a], Mode::Push)).unwrap();
        advance(&mut w, 1);
        let mut s = World2dSnapshot::default();
        w.capture_snapshot(&mut s);
        let hash = exact(&w);
        advance(&mut w, 1);
        let next = exact(&w);
        w.restore_snapshot(&s).unwrap();
        assert_eq!(exact(&w), hash);
        advance(&mut w, 1);
        assert_eq!(exact(&w), next);
        hash
    };
    assert_eq!(run(1), run(2));
}

struct Edit {
    continuous: bool,
    bounce: f32,
    disable: bool,
}
impl PhysicsHooks2d for Edit {
    fn hook_scope(&self) -> baryx_2d::ContactHookScope {
        baryx_2d::ContactHookScope::All
    }
    fn modify_solver_contacts(&self, c: ContactContext2d, out: &mut SolverContact2d) {
        if c.continuous == self.continuous {
            out.enabled = !self.disable;
            out.restitution = self.bounce;
            out.friction = 1.;
            out.tangent_velocity = 2.;
        }
    }
}
#[test]
fn failed_hook_retry_keeps_begin_end_and_sensor_exit() {
    let mut w = empty();
    let (b, _) = add(&mut w, BodyDesc2d::default(), disk(0.5));
    let (old, _) = add(&mut w, BodyDesc2d::static_at(V::Y), disk(0.5));
    let mut sensor = disk(1.);
    sensor.is_sensor = true;
    w.attach_shape(old, sensor).unwrap();
    advance(&mut w, 1);
    assert!(w.events().sensors[0].entered);
    w.destroy_body(old).unwrap();
    let (new, _) = add(&mut w, BodyDesc2d::static_at(-V::Y), disk(0.5));
    w.sync_queries().unwrap();
    let epoch = w.query_view().unwrap().epoch;
    let before = exact(&w);
    assert_eq!(
        w.step_with_hooks(
            DT,
            &InlineScheduler,
            &Edit {
                continuous: false,
                bounce: f32::NAN,
                disable: false
            }
        ),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(exact(&w), before);
    assert_eq!(w.query_view().unwrap().epoch, epoch);
    assert!(w.events().sensors[0].entered);
    w.step_with_hooks(
        DT,
        &InlineScheduler,
        &Edit {
            continuous: false,
            bounce: 0.,
            disable: false,
        },
    )
    .unwrap();
    let e = w.events();
    assert_eq!(e.contacts.len(), 2);
    assert!(
        e.contacts
            .iter()
            .any(|c| matches!(c.kind, ContactEventKind::Begin)
                && [c.body_a, c.body_b].contains(&new))
    );
    assert!(e.contacts.iter().any(|c|matches!(c.kind,ContactEventKind::End)&&[c.body_a,c.body_b].contains(&old)));
    assert_eq!(e.sensors.len(), 1);
    assert_eq!(e.sensors[0].visitor_body, b);
    assert!(!e.sensors[0].entered);
}
#[test]
fn disabled_support_wakes_sleeping_box() {
    let mut w = World2d::new();
    let (floor, _) = add(&mut w, BodyDesc2d::static_at(V::ZERO), platform());
    let (b, _) = add(&mut w, BodyDesc2d::dynamic_at(V::Y * 0.75), rect(0.5, 0.5));
    advance(&mut w, 180);
    assert_eq!(w.is_body_awake(b), Some(false));
    let y = w.body_transform(b).unwrap().p.y;
    w.wake_touching(floor).unwrap();
    w.step_with_hooks(
        DT,
        &InlineScheduler,
        &Edit {
            continuous: false,
            bounce: 0.,
            disable: true,
        },
    )
    .unwrap();
    assert!(w.body_transform(b).unwrap().p.y < y);
}
#[test]
fn disabled_pair_latch_survives_until_separation() {
    struct Latch(u64);
    impl PhysicsHooks2d for Latch {
        fn hook_scope(&self) -> baryx_2d::ContactHookScope {
            baryx_2d::ContactHookScope::All
        }
        fn modify_solver_contacts(&self, _: ContactContext2d, out: &mut SolverContact2d) {
            assert_eq!(out.latch_state, self.0);
            out.latch_state += 1;
            out.enabled = false;
        }
    }
    let mut w = empty();
    let (b, _) = add(&mut w, BodyDesc2d::default(), disk(0.5));
    add(&mut w, BodyDesc2d::static_at(V::Y * 0.9), disk(0.5));
    let tick = |w: &mut World2d, n| w.step_with_hooks(DT, &InlineScheduler, &Latch(n)).unwrap();
    tick(&mut w, 0);
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    tick(&mut w, 1);
    let h = exact(&w);
    w.restore_snapshot(&snap).unwrap();
    tick(&mut w, 1);
    assert_eq!(exact(&w), h);
    w.set_body_transform(b, at(V::X * 4.)).unwrap();
    advance(&mut w, 1);
    w.set_body_transform(b, T::default()).unwrap();
    tick(&mut w, 0);
}
#[test]
fn compound_rear_gap_does_not_latch() {
    let (mut w, b, _) = scene(0.75, 0., true);
    w.set_gravity(V::ZERO).unwrap();
    let mut lower = disk(0.5);
    lower.local_transform.p = -V::Y * 1.51;
    w.attach_shape(b, lower).unwrap();
    advance(&mut w, 1);
    w.set_gravity(-V::Y * 10.).unwrap();
    advance(&mut w, 60);
    assert!(w.body_transform(b).unwrap().p.y > 0.74);
}
#[test]
fn replacing_moving_fixture_clears_drop() {
    let mut w = World2d::new();
    let (_, floor) = add(&mut w, BodyDesc2d::static_at(V::ZERO), platform());
    w.set_one_way_surface(floor, policy()).unwrap();
    let (b, s) = add(&mut w, BodyDesc2d::dynamic_at(V::Y * 0.75), disk(0.5));
    w.request_drop_through(b, floor).unwrap();
    w.replace_shape(s, disk(0.5).shape).unwrap();
    advance(&mut w, 40);
    assert!(w.body_transform(b).unwrap().p.y > 0.74);
}
#[test]
fn tiny_circle_passes_from_below_tolerance() {
    let mut w = empty();
    let (_, floor) = add(&mut w, BodyDesc2d::static_at(V::ZERO), rect(2., 0.003));
    w.set_one_way_surface(floor, policy()).unwrap();
    let (b, _) = add(&mut w, BodyDesc2d::dynamic_at(-V::Y * 0.0065), disk(0.003));
    w.set_body_velocity(b, V::Y * 0.12, 0.).unwrap();
    advance(&mut w, 12);
    assert!(w.body_transform(b).unwrap().p.y > 0.01);
}
fn rising(bullet: bool) -> (World2d, BodyId, BodyId) {
    let mut w = empty();
    let (k, s) = add(&mut w, BodyDesc2d::kinematic_at(-V::Y * 2.), platform());
    w.set_one_way_surface(s, policy()).unwrap();
    let (b, _) = add(
        &mut w,
        BodyDesc2d {
            is_bullet: bullet,
            ..Default::default()
        },
        disk(0.5),
    );
    (w, k, b)
}
#[test]
fn kinematic_sweep_wakes_sleeping_circle() {
    let (mut w, k, b) = rising(false);
    advance(&mut w, 90);
    assert_eq!(w.is_body_awake(b), Some(false));
    w.set_body_velocity(k, V::Y * 180., 0.).unwrap();
    advance(&mut w, 1);
    assert!(w.body_transform(b).unwrap().p.y >= 1.749);
    assert_eq!(w.body_velocity(b).unwrap().0.y, 180.);
}
#[test]
fn platform_push_stops_at_ceiling() {
    let (mut w, k, b) = rising(true);
    add(&mut w, BodyDesc2d::static_at(V::Y * 1.5), platform());
    w.set_body_velocity(k, V::Y * 240., 0.).unwrap();
    advance(&mut w, 1);
    let y = w.body_transform(b).unwrap().p.y;
    assert!((0.749..=0.75001).contains(&y), "{y}");
    assert!(w.body_velocity(b).unwrap().0.y <= 0.001);
}
#[test]
fn rotating_kinematic_bar_transfers_contact_velocity() {
    let mut w = empty();
    let (k, _) = add(&mut w, BodyDesc2d::kinematic_at(V::ZERO), rect(3., 0.05));
    let (b, _) = add(&mut w, BodyDesc2d::dynamic_at(V::new(1.5, 1.5)), disk(0.2));
    w.set_body_velocity(k, V::ZERO, 90.).unwrap();
    advance(&mut w, 1);
    let v = w.body_velocity(b).unwrap().0;
    assert!(v.y > 50. && v.x < -50., "{v:?}");
    assert!(w.body_transform(b).unwrap().p.y > 1.5);
}
#[test]
fn targeted_half_turn_sweeps_eccentric_circle_past_120_degrees() {
    let run = |substeps| {
        let mut w = World2d::try_with_config(
            V::ZERO,
            SolverConfig {
                substeps,
                ..Default::default()
            },
        )
        .unwrap();
        let mut eccentric = disk(0.2);
        eccentric.local_transform.p = V::X * 2.;
        let (kinematic, _) = add(&mut w, BodyDesc2d::kinematic_at(V::ZERO), eccentric);
        let start = V::new(-1., sqrt_f32(3.));
        let (dynamic, _) = add(&mut w, BodyDesc2d::dynamic_at(start), disk(0.2));
        assert_eq!(w.body_velocity(dynamic), Some((V::ZERO, 0.)));
        let end = Rot2 { cos: -1., sin: 0. };
        w.set_kinematic_target(kinematic, V::ZERO, end).unwrap();

        w.step_with_scheduler(1., &InlineScheduler).unwrap();

        assert_eq!(w.body_transform(kinematic).unwrap().q, end);
        let velocity = w.body_velocity(dynamic).unwrap().0;
        let position = w.body_transform(dynamic).unwrap().p;
        assert!(
            velocity.x < -1. && position.x < start.x - 0.1,
            "{velocity:?} {position:?}"
        );
        (position, velocity)
    };
    assert_eq!(run(1), run(SolverConfig::default().substeps));
}

fn one_step() -> World2d {
    World2d::try_with_config(
        V::ZERO,
        SolverConfig {
            substeps: 1,
            ..Default::default()
        },
    )
    .unwrap()
}
#[test]
fn spinning_bar_commits_impact_pose() {
    let mut w = one_step();
    add(&mut w, BodyDesc2d::static_at(V::X * 0.5), rect(0.5, 5.));
    let bar = rect(2., 0.05);
    let (b, _) = add(
        &mut w,
        BodyDesc2d {
            is_bullet: true,
            linear_velocity: V::X * 3.,
            angular_velocity: 1.,
            ..BodyDesc2d::dynamic_at(-V::X * 3.)
        },
        bar.clone(),
    );
    w.step_with_scheduler(1., &InlineScheduler).unwrap();
    let tf = w.body_transform(b).unwrap();
    let x = bar.shape.compute_aabb(tf).max.x;
    assert!(tf.q.sin > 0.2 && (-1e-4..=0.).contains(&x), "{tf:?}, {x}");
}
#[test]
fn large_spin_uses_integrated_arc() {
    let mut w = one_step();
    add(&mut w, BodyDesc2d::static_at(-V::X), disk(0.1));
    let (b, _) = add(
        &mut w,
        BodyDesc2d {
            is_bullet: true,
            ..Default::default()
        },
        disk(0.1),
    );
    let mut arm = disk(0.1);
    arm.density = 0.;
    arm.local_transform.p = V::X;
    w.attach_shape(b, arm).unwrap();
    w.set_body_velocity(b, V::ZERO, 4.).unwrap();
    w.step_with_scheduler(1., &InlineScheduler).unwrap();
    let q = w.body_transform(b).unwrap().q;
    assert!((q.sin / q.cos - 4.).abs() < 1e-5, "{q:?}");
}
#[test]
fn continuous_hook_bounces_and_drives_tangent() {
    let (mut w, b, _) = scene(2., -240., true);
    w.set_gravity(V::ZERO).unwrap();
    w.step_with_hooks(
        DT,
        &InlineScheduler,
        &Edit {
            continuous: true,
            bounce: 1.,
            disable: false,
        },
    )
    .unwrap();
    let v = w.body_velocity(b).unwrap().0;
    assert!((v.y - 240.).abs() < 1e-4 && v.x > 0., "{v:?}");
}
#[test]
fn invalid_continuous_hook_rolls_back_motion() {
    let (mut w, b, _) = scene(2., -240., true);
    let before = exact(&w);
    assert_eq!(
        w.step_with_hooks(
            DT,
            &InlineScheduler,
            &Edit {
                continuous: true,
                bounce: f32::NAN,
                disable: false
            }
        ),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(exact(&w), before);
    advance(&mut w, 1);
    assert!(w.body_transform(b).unwrap().p.y >= 0.749);
}
#[test]
fn dynamic_last_mass_change_is_atomic() {
    let (mut w, a, _) = pair();
    let mut zero = disk(0.2);
    zero.density = 0.;
    let decoration = w.attach_shape(a, zero.clone()).unwrap();
    w.sync_queries().unwrap();
    let solid = w
        .cast_ray(
            Ray2d {
                origin: -V::X,
                dir: V::X,
                max_t: 2.,
            },
            QueryFilter2d::ALL,
        )
        .unwrap()
        .unwrap()
        .shape_id;
    let hash = exact(&w);
    assert_eq!(w.detach_shape(solid), Err(PhysicsError::InvalidParameter));
    assert_eq!(
        w.set_shape_density(solid, zero.density),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(exact(&w), hash);
    w.detach_shape(decoration).unwrap();
    w.detach_shape(solid).unwrap();
    assert_eq!(w.inverse_mass_at_point(a, V::ZERO, V::X), Some(0.));
}

#[test]
fn far_sweep_keeps_endpoint_gap() {
    let mut w = empty();
    add(&mut w, BodyDesc2d::static_at(V::X * 2.), disk(0.5));
    w.sync_queries().unwrap();
    let d = V::X * 1e8;
    assert!(
        w.cast_shape(&ball(), at(-d), d, QueryFilter2d::ALL)
            .unwrap()
            .is_none()
    );
    #[cfg(feature = "f64-world")]
    {
        use baryx_2d::foundation::math::{DVec2, WorldTransform2F64};
        let mut w = World2dF64::new();
        let a = w
            .create_body(BodyDesc2d::static_at((V::X * 2.).into()))
            .unwrap();
        w.attach_shape(a, disk(0.5)).unwrap();
        w.sync_queries().unwrap();
        assert!(
            w.cast_shape(
                &ball(),
                WorldTransform2F64 {
                    p: DVec2::new(-1e8, 0.),
                    ..Default::default()
                },
                d,
                QueryFilter2d::ALL
            )
            .unwrap()
            .is_none()
        );
    }
}
fn segment(axis: V) -> Shape2d {
    Shape2d::Segment(Segment2d::try_new(-axis, axis).unwrap())
}
#[test]
fn mirrored_segment_cast_and_contact_agree() {
    let mut w = empty();
    let s = ScaledShape2d::try_new(segment(V::X), V::new(1., -1.)).unwrap();
    add(
        &mut w,
        BodyDesc2d::static_at(V::ZERO),
        ShapeDesc2d::new(Shape2d::Scaled(s.into())),
    );
    w.sync_queries().unwrap();
    let mut out = Vec::new();
    for n in [V::Y, -V::Y] {
        let hit = w
            .cast_shape(&ball(), at(n), -n, QueryFilter2d::ALL)
            .unwrap()
            .unwrap();
        w.collide_shape(&ball(), at(n * 0.5), 0., QueryFilter2d::ALL, &mut out)
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(hit.back_face, out[0].back_face);
        assert_eq!(hit.surface_normal, out[0].surface_normal);
        assert_eq!(hit.surface_normal, n);
    }
}
#[test]
fn crossing_segments_have_intersection_witness() {
    let mut w = empty();
    let (_, s) = add(
        &mut w,
        BodyDesc2d::static_at(V::ZERO),
        ShapeDesc2d::new(segment(V::X)),
    );
    w.sync_queries().unwrap();
    let mut ids = vec![];
    let mut out = vec![];
    let tf = at(V::X * 0.25);
    w.overlap_shape(&segment(V::Y), tf, QueryFilter2d::ALL, &mut ids)
        .unwrap();
    assert_eq!(ids, [s]);
    w.collide_shape(&segment(V::Y), tf, 0., QueryFilter2d::ALL, &mut out)
        .unwrap();
    assert_eq!(out[0].witness_target, tf.p);
    assert_eq!(out[0].separation, 0.);
}
#[test]
fn dirty_queries_ignore_reused_leaves() {
    let mut w = empty();
    let (a, s) = add(&mut w, BodyDesc2d::static_at(V::ZERO), disk(0.5));
    w.sync_queries().unwrap();
    w.detach_shape(s).unwrap();
    let mut shape = disk(0.5);
    shape.local_transform.p = V::X * 8.;
    let fresh = w.attach_shape(a, shape).unwrap();
    assert_eq!(s.index, fresh.index);
    assert_ne!(s, fresh);
    assert!(matches!(
        w.query_view(),
        Err(PhysicsError::InvalidParameter)
    ));
    assert_eq!(w.shape_owner(fresh), Some(a));
    let f = QueryFilter2d::ALL;
    let mut ids = vec![];
    for x in [0., 8.] {
        let p = V::X * x;
        let expected = if x == 0. { None } else { Some(fresh) };
        let ray = Ray2d {
            origin: p + V::Y,
            dir: -V::Y,
            max_t: 2.,
        };
        assert_eq!(w.cast_ray(ray, f).unwrap().map(|h| h.shape_id), expected);
        w.query_aabb(
            Aabb2::new(p - V::splat(0.2), p + V::splat(0.2)),
            f,
            &mut ids,
        )
        .unwrap();
        assert_eq!(ids, expected.as_slice());
        w.overlap_point(p, f, &mut ids).unwrap();
        assert_eq!(ids, expected.as_slice());
    }
}
#[cfg(feature = "f64-world")]
#[test]
fn distant_hybrid_ray_uses_fixture_origin() {
    use baryx_2d::foundation::math::DVec2;
    let mut w = World2dF64::new();
    let b = w
        .create_body_f64(DVec2::new(1e8, 0.), BodyDesc2d::static_at(V::ZERO))
        .unwrap();
    w.attach_shape(b, disk(0.5)).unwrap();
    w.sync_queries().unwrap();
    let hit = w
        .cast_ray_f64(DVec2::new(1e8 + 3., 0.), -V::X, 10., QueryFilter2d::ALL)
        .unwrap()
        .unwrap();
    assert_eq!(hit.t, 2.5);
    assert_eq!(hit.point.x, 1e8 + 0.5);
    let distant = w
        .cast_ray_f64(DVec2::ZERO, V::X, 1e8, QueryFilter2d::ALL)
        .unwrap()
        .unwrap();
    assert_eq!(distant.t, 1e8 - 0.5);
    assert_eq!(distant.point.x, distant.t);
}
#[test]
fn nonlinear_collector_skips_nearer_surface() {
    let mut w = empty();
    let (_, far) = add(&mut w, BodyDesc2d::static_at(V::ZERO), platform());
    let (_, near) = add(&mut w, BodyDesc2d::static_at(V::Y * 2.), platform());
    w.sync_queries().unwrap();
    let view = w.query_view().unwrap();
    let hit = view
        .cast_shape_nonlinear_with_collector(
            &ball(),
            at(V::Y * 4.),
            -V::Y * 6.,
            0.5,
            QueryFilter2d::ALL,
            |hit| hit.shape != near,
        )
        .unwrap()
        .unwrap();
    assert_eq!(hit.shape, far);
    #[cfg(feature = "f64-world")]
    {
        use baryx_2d::foundation::math::{DVec2, WorldTransform2F64};
        let mut w = World2dF64::new();
        for y in [0., 2.] {
            let a = w
                .create_body(BodyDesc2d::static_at((V::Y * y).into()))
                .unwrap();
            w.attach_shape(a, platform()).unwrap();
        }
        w.sync_queries().unwrap();
        let hit = w
            .query_view()
            .unwrap()
            .cast_shape_nonlinear_with_collector(
                &ball(),
                WorldTransform2F64 {
                    p: DVec2::new(0., 4.),
                    ..Default::default()
                },
                -V::Y * 6.,
                0.5,
                QueryFilter2d::ALL,
                |h| h.witness_target.y < 1.,
            )
            .unwrap()
            .unwrap();
        assert_eq!(hit.witness_target.y, 0.25);
    }
}

#[test]
fn sleeping_block_actuates_on_requested_tick() {
    let (mut w, a, b) = pair();
    let id = w
        .register_user_constraint(rows(&[a, b], Mode::Timed))
        .unwrap();
    advance(&mut w, 90);
    assert_eq!(w.is_body_awake(a), Some(false));
    let prior = w.user_constraint::<Rows>(id).unwrap().ticks;
    w.user_constraint_mut::<Rows>(id).unwrap();
    advance(&mut w, 1);
    assert!(w.body_velocity(a).unwrap().0.x < 0.);
    assert!(w.body_velocity(b).unwrap().0.x > 0.);
    assert_eq!(w.user_constraint::<Rows>(id).unwrap().ticks, prior + 1);
}
#[cfg(feature = "f64-world")]
#[test]
fn hybrid_continuous_failure_restores_earlier_body() {
    use baryx_2d::foundation::math::DVec2;
    let mut w =
        World2dF64::try_with_origin(DVec2::new(1e8, 1e8), V::ZERO, Default::default()).unwrap();
    let first = w
        .create_body(BodyDesc2d::dynamic_at(w.origin().offset(V::X * 10.)))
        .unwrap();
    w.attach_shape(first, disk(0.5)).unwrap();
    w.set_body_velocity(first, V::X, 0.).unwrap();
    let floor = w
        .create_body(BodyDesc2d::static_at(w.origin().offset(V::ZERO)))
        .unwrap();
    w.attach_shape(floor, platform()).unwrap();
    let b = w
        .create_body(BodyDesc2d {
            is_bullet: true,
            linear_velocity: -V::Y * 240.,
            ..BodyDesc2d::dynamic_at(w.origin().offset(V::Y * 2.))
        })
        .unwrap();
    w.attach_shape(b, disk(0.5)).unwrap();
    let h = w.state_digest(DigestMode::ExactInternal).unwrap();
    let pos = w.body_transform(first).unwrap();
    assert_eq!(
        w.step_with_hooks(
            DT,
            &InlineScheduler,
            &Edit {
                continuous: true,
                bounce: f32::NAN,
                disable: false
            }
        ),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(w.body_transform(first).unwrap(), pos);
    assert_eq!(h, w.state_digest(DigestMode::ExactInternal).unwrap());
}

#[cfg(feature = "std")]
#[test]
fn solved_motor_replays_across_widths_and_workers() {
    let mut reference = None;
    for workers in 1..=16 {
        let scheduler = ResidentThreadPool::new(workers);
        for simd_mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let (mut w, a, b) = pair();
            w.set_config(SolverConfig {
                simd_mode,
                ..Default::default()
            })
            .unwrap();
            w.register_user_constraint(rows(&[a, b], Mode::Motor))
                .unwrap();
            w.step_with_scheduler(DT, &scheduler).unwrap();
            let mut snap = World2dSnapshot::default();
            w.capture_snapshot(&mut snap);
            for _ in 0..2 {
                w.restore_snapshot(&snap).unwrap();
                w.step_with_scheduler(DT, &scheduler).unwrap();
                let h = exact(&w);
                assert_eq!(*reference.get_or_insert(h), h);
            }
        }
    }
}

#[test]
fn manual_sleep_honors_active_custom_constraints_across_the_island() {
    let (mut w, a, b) = pair();
    let key = w
        .register_user_constraint(rows(&[a, b], Mode::Push))
        .unwrap();
    for id in [a, b] {
        assert_eq!(
            w.set_body_sleeping(id, true),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(w.is_body_awake(id), Some(true));
    }
    w.remove_user_constraint(key).unwrap();
    w.set_body_sleeping(a, true).unwrap();
}
