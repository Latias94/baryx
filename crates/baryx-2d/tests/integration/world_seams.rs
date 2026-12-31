//! Public integration gates for the 2D open-world and rollback contracts.
#[cfg(feature = "std")]
use baryx_2d::{core::scheduler::ResidentThreadPool, foundation::simd::SimdMode};
use baryx_2d::{
    core::{scheduler::InlineScheduler, solver_sets::SolverConfig},
    foundation::{
        bvh::CollisionFilter,
        error::PhysicsError,
        hash::CanonicalHasher,
        id::{BodyId, ShapeId},
        math::{Transform2 as T, Vec2 as V},
    },
    geom::{Box2d, Circle2d, Shape2d},
    *,
};
const DT: f32 = 1. / 60.;
mod prediction;
fn ball() -> Shape2d {
    Shape2d::Scaled(
        ScaledShape2d::try_new(
            Shape2d::Circle(Circle2d::try_new(0.25).unwrap()),
            V::splat(2.),
        )
        .unwrap()
        .into(),
    )
}
fn platform() -> ShapeDesc2d {
    let mut s = ShapeDesc2d::new(Shape2d::Scaled(
        ScaledShape2d::try_new(
            Shape2d::Box(Box2d::try_new(V::splat(0.5)).unwrap()),
            V::new(-8., 0.5),
        )
        .unwrap()
        .into(),
    ));
    s.material_id = 12;
    s
}
fn policy() -> Option<OneWaySurface2d> {
    Some(OneWaySurface2d {
        normal: V::Y,
        tolerance: 0.01,
    })
}
fn exact(w: &World2d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}
macro_rules! query_suite {
    ($world:expr,$pose:expr,$snap:ty) => {{
        let mut w = $world;
        let at = $pose;
        let ground = w.create_body(BodyDesc2d::static_at(at(V::ZERO).p)).unwrap();
        let floor = w.attach_shape(ground, platform()).unwrap();
        let k = w
            .create_body(BodyDesc2d::kinematic_at(at(V::Y * 2.).p))
            .unwrap();
        let mut sensor = platform();
        sensor.is_sensor = true;
        let trigger = w.attach_shape(k, sensor).unwrap();
        w.set_body_velocity(k, V::Y, 2.).unwrap();
        let body = w
            .create_body(BodyDesc2d::dynamic_at(at(V::X * 6.).p))
            .unwrap();
        w.attach_shape(body, ShapeDesc2d::new(ball())).unwrap();
        assert!(matches!(
            w.query_view(),
            Err(PhysicsError::InvalidParameter)
        ));
        w.sync_queries().unwrap();
        let view = w.query_view().unwrap();
        assert_eq!(view.shape_owner(trigger), Some(k));
        let epoch = view.epoch;
        let all = QueryFilter2d::ALL;
        let d = -V::Y * 6.;
        let start = at(V::Y * 4.);
        let a = ball();
        let hit = view.cast_shape(&a, start, d, all).unwrap().unwrap();
        assert_eq!(hit.shape, trigger);
        assert_eq!(hit.body, k);
        assert_eq!(hit.surface_normal, V::Y);
        let accepted = view
            .cast_shape_with_collector(&a, start, d, all, |h| h.body != k)
            .unwrap()
            .unwrap();
        assert_eq!(accepted.shape, floor);
        assert_eq!(accepted.material, 12);
        assert_eq!(accepted.witness_target, at(V::Y * 0.25).p);
        for f in [
            QueryFilter2d {
                sensor_mode: baryx_core::SensorMode::Exclude,
                ..all
            },
            QueryFilter2d {
                exclude_body: Some(k),
                ..all
            },
            QueryFilter2d {
                body_types: 1,
                ..all
            },
        ] {
            assert_eq!(
                view.cast_shape_nonlinear(&a, start, d, 0.5, f)
                    .unwrap()
                    .unwrap()
                    .shape,
                floor
            )
        }
        assert!(
            view.cast_shape(&a, start, d, CollisionFilter::NONE)
                .unwrap()
                .is_none()
        );
        assert!(
            view.cast_shape(
                &a,
                start,
                d,
                QueryFilter2d {
                    body_types: 8,
                    ..all
                }
            )
            .is_err()
        );
        let mut hits = Vec::new();
        view.collide_shape(&a, at(V::Y * 0.8), 0.1, all, &mut hits)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].separation > 0.);
        view.collide_shape_with_collector(
            &a,
            at(V::Y * 0.6),
            0.,
            all,
            &mut InternalEdgeRemovingCollector2d::new(),
            0.5,
            &mut hits,
        )
        .unwrap();
        assert!(hits[0].separation < 0.);
        let mut ids = Vec::new();
        view.overlap_shape(&a, at(V::Y * 0.6), all, &mut ids)
            .unwrap();
        assert_eq!(ids, [floor]);
        let p = view
            .project_point(at(V::Y * 0.1).p, f32::INFINITY, all)
            .unwrap()
            .unwrap();
        assert!(p.inside);
        assert_eq!(p.shape, floor);
        assert_eq!(p.normal, V::Y);
        assert_eq!(
            view.velocity_at_point(k, at(V::Y * 2. + V::X).p),
            Some(V::Y * 3.)
        );
        assert_eq!(view.inverse_mass_at_point(k, start.p, V::X), Some(0.));
        assert!(
            view.inverse_mass_at_point(body, at(V::X * 7.).p, V::Y)
                .unwrap()
                > view
                    .inverse_mass_at_point(body, at(V::X * 6.).p, V::Y)
                    .unwrap()
        );
        let mut snapshot = <$snap>::default();
        w.capture_snapshot(&mut snapshot);
        let hash = w.state_digest(DigestMode::ExactInternal).unwrap();
        w.detach_shape(floor).unwrap();
        w.restore_snapshot(&snapshot).unwrap();
        assert!(w.query_view().unwrap().epoch > epoch);
        assert_eq!(hash, w.state_digest(DigestMode::ExactInternal).unwrap());
    }};
}
#[test]
fn coherent_queries() {
    query_suite!(World2d::new(), |p| T { p, ..T::default() }, World2dSnapshot);
}
#[cfg(feature = "f64-world")]
#[test]
fn authoritative_queries() {
    use baryx_2d::foundation::math::{DVec2, WorldTransform2F64};
    let origin = DVec2::new(1e8, -1e8);
    query_suite!(
        World2dF64::try_with_origin(origin, V::ZERO, SolverConfig::default()).unwrap(),
        |p| WorldTransform2F64 {
            p: origin.offset(p),
            ..Default::default()
        },
        World2dF64Snapshot
    );
}
fn scene(y: f32, v: f32, bullet: bool) -> (World2d, BodyId, ShapeId) {
    let mut w = World2d::new();
    let floor = w.create_body(BodyDesc2d::static_at(V::ZERO)).unwrap();
    let shape = w.attach_shape(floor, platform()).unwrap();
    w.set_one_way_surface(shape, policy()).unwrap();
    let body = w
        .create_body(BodyDesc2d {
            is_bullet: bullet,
            linear_velocity: V::Y * v,
            ..BodyDesc2d::dynamic_at(V::Y * y)
        })
        .unwrap();
    w.attach_shape(body, ShapeDesc2d::new(ball())).unwrap();
    (w, body, shape)
}
fn advance(w: &mut World2d, n: usize) {
    for _ in 0..n {
        w.step_with_scheduler(DT, &InlineScheduler).unwrap()
    }
}
#[test]
fn jump_land_sleep_drop_and_rewind() {
    for bullet in [false, true] {
        let (mut w, b, s) = scene(-1.5, 9., bullet);
        advance(&mut w, 22);
        assert!(w.body_transform(b).unwrap().p.y > 1.);
        advance(&mut w, 180);
        let y = w.body_transform(b).unwrap().p.y;
        assert!((y - 0.75).abs() < 0.02, "{y}");
        let before = exact(&w);
        w.request_drop_through(b, s).unwrap();
        assert_ne!(before, exact(&w));
        advance(&mut w, 12);
        let mut snap = World2dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let hash = exact(&w);
        advance(&mut w, 44);
        let end = exact(&w);
        assert!(w.body_transform(b).unwrap().p.y < -1.);
        w.restore_snapshot(&snap).unwrap();
        assert_eq!(hash, exact(&w));
        advance(&mut w, 44);
        assert_eq!(end, exact(&w));
        w.replace_shape(s, platform().shape).unwrap();
        assert!(w.request_drop_through(b, s).is_err());
        w.detach_shape(s).unwrap();
        assert!(w.set_one_way_surface(s, policy()).is_err());
    }
}
#[test]
fn first_ccd_crossing_survives_reversal_and_rollback() {
    let (mut w, b, _) = scene(-1.5, 115., true);
    advance(&mut w, 1);
    let y = w.body_transform(b).unwrap().p.y;
    assert!(y > 0.25 && y < 0.75, "{y}");
    w.set_body_velocity(b, -V::Y * 4., 0.).unwrap();
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    advance(&mut w, 24);
    let after = exact(&w);
    assert!(w.body_transform(b).unwrap().p.y < -0.8);
    w.restore_snapshot(&snap).unwrap();
    advance(&mut w, 24);
    assert_eq!(after, exact(&w));
    let (mut w, b, _) = scene(2., -240., true);
    advance(&mut w, 1);
    assert!(w.body_transform(b).unwrap().p.y >= 0.749);
}
struct Belt;
impl PhysicsHooks2d for Belt {
    fn hook_scope(&self) -> baryx_2d::ContactHookScope {
        baryx_2d::ContactHookScope::All
    }
    fn modify_solver_contacts(&self, _: ContactContext2d, out: &mut SolverContact2d) {
        out.friction = 1.;
        out.tangent_velocity = 2.;
        out.restitution = 0.;
    }
    fn ordered_pre_solve(&self, _: ContactContext2d, out: &mut SolverContact2d, latch: &mut u64) {
        assert_eq!(out.friction, 1.);
        *latch += 1;
    }
}
#[test]
fn conveyor_drives_locked_body() {
    let (mut w, b, _) = scene(0.75, 0., false);
    w.destroy_body(b).unwrap();
    let id = w
        .create_body(BodyDesc2d {
            fixed_rotation: true,
            ..BodyDesc2d::dynamic_at(V::Y * 0.75)
        })
        .unwrap();
    let mut s = ShapeDesc2d::new(ball());
    s.friction = 0.;
    w.attach_shape(id, s).unwrap();
    assert_eq!(
        w.inverse_mass_at_point(id, V::X, V::Y),
        w.inverse_mass_at_point(id, V::ZERO, V::Y)
    );
    for _ in 0..30 {
        w.step_with_hooks(DT, &InlineScheduler, &Belt).unwrap()
    }
    assert!(w.body_velocity(id).unwrap().0.x.abs() > 1.);
}

#[derive(Clone)]
struct Module {
    id: u32,
    body: [BodyId; 1],
    state: u32,
    fail: bool,
}
impl UserConstraint2d for Module {
    fn block_order(&self) -> u32 {
        7
    }
    fn jacobian(&self, _: usize, _: BodyId) -> (V, f32) {
        (V::X, 0.)
    }
    fn shift_origin(&mut self, delta: baryx_2d::DVec2) -> Result<(), PhysicsError> {
        self.state += 1000;
        if self.fail && delta == baryx_2d::DVec2::Y {
            return Err(PhysicsError::NonFinite);
        }
        Ok(())
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(self.id);
        h.push_u32(self.state);
        Ok(())
    }
}
impl UserConstraint for Module {
    fn bodies(&self) -> &[BodyId] {
        &self.body
    }
    fn prepare_step(&mut self, c: &mut ConstraintStageContext<'_>) {
        assert_eq!(c.block_order, 7);
        assert_eq!(c.rows().len(), 1);
        let row = &mut c.rows_mut()[0];
        row.effective_mass = 1.;
        row.max_impulse = 0.1;
        self.state += 1;
    }
    fn prepare_substep(&mut self, c: &mut ConstraintStageContext<'_>) {
        c.rows_mut()[0].impulse = 0.;
        self.state += 2;
    }
    fn warm_start(&mut self, _: &mut ConstraintStageContext<'_>) {
        self.state += 4;
    }
    fn solve_rows(&mut self, c: &mut ConstraintStageContext<'_>) {
        if c.use_bias {
            c.rows_mut()[0].impulse = 0.1;
            self.state += 8;
        } else {
            self.state += 16;
        }
    }
    fn store_impulses(&mut self, _: &ConstraintStageContext<'_>) {
        self.state += 32;
    }
    fn on_removed(&mut self) {
        self.state = 0;
    }
}
fn module(id: u32, b: BodyId) -> Module {
    Module {
        id,
        body: [b],
        state: 0,
        fail: false,
    }
}
#[test]
fn atomic_failure_and_constraint_replay() {
    let (mut w, b, _) = scene(3., 0., false);
    w.register_user_constraint(module(1, b)).unwrap();
    w.register_user_constraint(Module {
        fail: true,
        ..module(2, b)
    })
    .unwrap();
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = exact(&w);
    assert_eq!(w.shift_origin(V::Y), Err(PhysicsError::NonFinite));
    assert_eq!(exact(&w), before);
    w.shift_origin(V::X).unwrap();
    advance(&mut w, 1);
    let hash = exact(&w);
    w.restore_snapshot(&snap).unwrap();
    assert_ne!(hash, exact(&w));
    assert_eq!(before, exact(&w));
    let (mut w, b, _) = scene(3., 0., false);
    let id = w.register_user_constraint(module(2, b)).unwrap();
    advance(&mut w, 1);
    assert!(w.body_velocity(b).unwrap().0.x > 0.);
    let expected = 1 + (2 + 4 + 8 + 16) * w.config().substeps + 32;
    assert_eq!(w.user_constraint::<Module>(id).unwrap().state, expected);
    w.capture_snapshot(&mut snap);
    advance(&mut w, 2);
    let end = exact(&w);
    w.destroy_body(b).unwrap();
    w.restore_snapshot(&snap).unwrap();
    advance(&mut w, 2);
    assert_eq!(end, exact(&w));
    w.remove_user_constraint(id).unwrap();
    assert!(w.user_constraint::<Module>(id).is_none());
    assert_ne!(end, exact(&w));
}
#[cfg(feature = "std")]
#[test]
fn parity_across_widths_and_workers() {
    let mut expected = None;
    for n in 1..=16 {
        let pool = ResidentThreadPool::new(n);
        for simd_mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            SimdMode::Auto,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let (mut w, b, s) = scene(0.75, 0., true);
            w.set_config(SolverConfig {
                simd_mode,
                min_parallel_color_constraints: 1,
                ..Default::default()
            })
            .unwrap();
            // Enough independent contacts to exercise full native and wide batches.
            for col in 1..=16 {
                let x = col as f32 * 10.;
                let floor = w.create_body(BodyDesc2d::static_at(V::X * x)).unwrap();
                w.attach_shape(floor, platform()).unwrap();
                let ball_id = w
                    .create_body(BodyDesc2d::dynamic_at(V::new(x, 0.75)))
                    .unwrap();
                w.attach_shape(ball_id, ShapeDesc2d::new(ball())).unwrap();
            }
            w.register_user_constraint(module(4, b)).unwrap();
            for i in 0..12 {
                if i == 4 {
                    w.request_drop_through(b, s).unwrap()
                }
                w.step_with_hooks(DT, &pool, &Belt).unwrap()
            }
            let h = exact(&w);
            assert_eq!(*expected.get_or_insert(h), h)
        }
    }
}

#[test]
fn translating_platform_sweeps_a_stationary_body_and_fast_nonbullet_lands() {
    let (mut w, b, _) = scene(2., -240., false);
    advance(&mut w, 1);
    assert!(w.body_transform(b).unwrap().p.y >= 0.749);
    let mut w = World2d::try_with_config(V::ZERO, SolverConfig::default()).unwrap();
    let k = w.create_body(BodyDesc2d::kinematic_at(-V::Y * 2.)).unwrap();
    w.set_body_velocity(k, V::Y * 180., 0.).unwrap();
    let s = w.attach_shape(k, platform()).unwrap();
    w.set_one_way_surface(s, policy()).unwrap();
    let body = w.create_body(BodyDesc2d::default()).unwrap();
    w.attach_shape(body, ShapeDesc2d::new(ball())).unwrap();
    advance(&mut w, 1);
    assert!((w.body_transform(body).unwrap().p.y - 1.75).abs() < 1e-4);
    assert_eq!(w.body_velocity(body).unwrap().0.y, 180.);
}
#[test]
fn shared_geometry_revision_survives_replacement_and_slot_reuse() {
    let (mut w, b, s) = scene(0.75, 0., true);
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let first = exact(&w);
    w.replace_shape(s, ball()).unwrap();
    let second = exact(&w);
    assert_ne!(first, second);
    let mut newer = World2dSnapshot::default();
    w.capture_snapshot(&mut newer);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(first, exact(&w));
    w.request_drop_through(b, s).unwrap();
    w.detach_shape(s).unwrap();
    w.restore_snapshot(&newer).unwrap();
    assert_eq!(second, exact(&w));
    assert!(w.request_drop_through(b, s).is_err());
}
#[cfg(feature = "f64-world")]
#[test]
fn hybrid_platform_extension_and_constraint_replay() {
    use baryx_2d::foundation::math::DVec2;
    let origin = DVec2::new(1e8, 1e8);
    let mut w = World2dF64::try_with_origin(origin, -V::Y * 10., Default::default()).unwrap();
    let k = w
        .create_body(BodyDesc2d::kinematic_at(w.origin().offset(V::ZERO)))
        .unwrap();
    let s = w.attach_shape(k, platform()).unwrap();
    w.set_one_way_surface(s, policy()).unwrap();
    let b = w
        .create_body(BodyDesc2d {
            is_bullet: true,
            ..BodyDesc2d::dynamic_at(w.origin().offset(V::Y * 0.75))
        })
        .unwrap();
    w.attach_shape(b, ShapeDesc2d::new(ball())).unwrap();
    w.register_user_constraint(module(2, b)).unwrap();
    w.step_with_hooks(DT, &InlineScheduler, &Belt).unwrap();
    w.request_drop_through(b, s).unwrap();
    for _ in 0..10 {
        w.step_with_scheduler(DT, &InlineScheduler).unwrap()
    }
    let mut snap = World2dF64Snapshot::default();
    w.capture_snapshot(&mut snap);
    let replay = |w: &mut World2dF64| {
        w.set_origin(origin.offset(V::X)).unwrap();
        for _ in 0..36 {
            w.step_with_scheduler(DT, &InlineScheduler).unwrap()
        }
        assert!(w.body_transform(b).unwrap().p.y < origin.y - 1.);
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let hash = replay(&mut w);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(hash, replay(&mut w));
    let state = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert!(w.restore_snapshot(&World2dF64Snapshot::default()).is_err());
    assert_eq!(state, w.state_digest(DigestMode::ExactInternal).unwrap());
}

#[test]
fn query_ties_and_hook_disable_are_stable() {
    struct Disable;
    impl PhysicsHooks2d for Disable {
        fn hook_scope(&self) -> baryx_2d::ContactHookScope {
            baryx_2d::ContactHookScope::All
        }
        fn modify_solver_contacts(&self, _: ContactContext2d, out: &mut SolverContact2d) {
            out.enabled = false;
        }
    }
    let (mut w, b, s) = scene(2., -240., true);
    let k = w.create_body(BodyDesc2d::kinematic_at(V::ZERO)).unwrap();
    w.attach_shape(k, platform()).unwrap();
    w.sync_queries().unwrap();
    let f = QueryFilter2d {
        exclude_body: Some(b),
        ..Default::default()
    };
    let tf = T {
        p: V::Y * 2.,
        ..Default::default()
    };
    assert_eq!(w.query_view().unwrap().kind, QueryEpoch2d::Synced);
    assert_eq!(
        w.cast_shape(&ball(), tf, -V::Y * 4., f)
            .unwrap()
            .unwrap()
            .shape,
        s
    );
    assert_eq!(
        w.cast_ray(
            foundation::bvh::Ray2d {
                origin: tf.p,
                dir: -V::Y,
                max_t: 4.
            },
            f
        )
        .unwrap()
        .unwrap()
        .shape_id,
        s
    );
    w.step_with_hooks(DT, &InlineScheduler, &Disable).unwrap();
    assert_eq!(w.query_view().unwrap().kind, QueryEpoch2d::Committed);
    assert!(w.body_transform(b).unwrap().p.y < -1.);
}

#[test]
fn drop_request_precedes_first_sweep_and_expires_on_separation() {
    let (mut w, b, s) = scene(2., -240., true);
    w.request_drop_through(b, s).unwrap();
    advance(&mut w, 1);
    assert!(w.body_transform(b).unwrap().p.y < -1.);
    w.set_body_transform(
        b,
        T {
            p: V::Y * 2.,
            ..Default::default()
        },
    )
    .unwrap();
    advance(&mut w, 1);
    assert!(w.body_transform(b).unwrap().p.y >= 0.749);
}

mod closure;

#[test]
fn analytic_box_rays_match_polygon_bits() {
    use foundation::{bvh::Ray2d, math::Rot2};
    let bits = |hit: geom::ShapeRayHit2d| {
        [hit.t, hit.point.x, hit.point.y, hit.normal.x, hit.normal.y].map(f32::to_bits)
    };
    for half in [V::splat(1.), V::new(0.125, 4.)] {
        let rect = Box2d::try_new(half).unwrap();
        let shape = Shape2d::Box(rect);
        let polygon = Shape2d::Polygon(rect.to_polygon());
        for angle in [0., 0.37, -1.57, 2.4] {
            let tf = T {
                p: V::new(2., -3.),
                q: Rot2::from_radians(angle),
            };
            let compare = |p: V, d: V, max_t| {
                let ray = Ray2d {
                    origin: tf.p + tf.q.rotate(p),
                    dir: tf.q.rotate(d),
                    max_t,
                };
                assert_eq!(
                    geom::raycast_shape_2d(&shape, tf, ray).map(bits),
                    geom::raycast_shape_2d(&polygon, tf, ray).map(bits),
                    "{tf:?} {ray:?}"
                );
            };
            for p in [
                V::ZERO,
                half,
                -half,
                half * 2.,
                -half * 2.,
                V::new(-half.x, half.y),
            ] {
                for d in [
                    V::ZERO,
                    V::X,
                    -V::Y,
                    half,
                    -half,
                    V::new(-0., 3.),
                    V::new(1.0e-21, -2.),
                ] {
                    for t in [0., 1., 1.0f32.next_down(), 10.] {
                        compare(p, d, t);
                    }
                }
            }
            for i in -128..=128 {
                let p = V::new(i as f32 * 0.03125, 6.);
                compare(p, V::new(-p.x * 0.7, -4.25), 4.);
            }
        }
    }
}

#[test]
fn shared_ray_limit_keeps_equal_hits_and_predicate_order() {
    use foundation::bvh::Ray2d;
    let mut w = World2d::try_with_config(V::ZERO, Default::default()).unwrap();
    let mut shapes = Vec::new();
    for b in [
        BodyDesc2d::dynamic_at(V::ZERO),
        BodyDesc2d::static_at(V::ZERO),
        BodyDesc2d::kinematic_at(V::X * 4.),
    ] {
        let owner = w.create_body(b).unwrap();
        let mut desc = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(V::splat(0.5)).unwrap()));
        desc.is_sensor = true;
        shapes.push(w.attach_shape(owner, desc).unwrap());
    }
    let ray = Ray2d {
        origin: -V::X * 2.,
        dir: V::X,
        max_t: 10.,
    };
    for tick in [0, 1, 60] {
        advance(&mut w, tick);
        let hit = w.cast_ray(ray, CollisionFilter::ALL).unwrap().unwrap();
        assert_eq!(hit.shape_id, shapes[0]);
        assert_eq!(hit.t.to_bits(), 1.5f64.to_bits());
        let mut visited = Vec::new();
        let selected = w
            .cast_ray_with_predicate(ray, CollisionFilter::ALL, |id, _| {
                visited.push(id);
                id == shapes[2]
            })
            .unwrap()
            .unwrap();
        assert_eq!(selected.shape_id, shapes[2]);
        assert_eq!(visited.len(), 3);
    }
    assert_eq!(w.awake_dynamic_body_count(), 0);
}

#[cfg(feature = "std")]
#[test]
fn configured_color_cutoff_dispatches_and_matches_one_worker() {
    use baryx_2d::core::scheduler::{TaskKind, TaskScheduler};
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Counted(ResidentThreadPool, AtomicUsize);
    impl TaskScheduler for Counted {
        fn worker_count(&self) -> usize {
            self.0.worker_count()
        }
        fn scope_workers(&self, kind: TaskKind, count: usize, f: &(dyn Fn(usize) + Send + Sync)) {
            if kind == TaskKind::SolverGang {
                self.1.fetch_add(1, Ordering::Relaxed);
            }
            self.0.scope_workers(kind, count, f);
        }
    }
    let pool = Counted(ResidentThreadPool::new(8), AtomicUsize::new(0));
    let mut serial = World2d::try_with_config(
        -V::Y * 10.,
        SolverConfig {
            min_parallel_color_constraints: 32,
            ..Default::default()
        },
    )
    .unwrap();
    let ground = serial
        .create_body(BodyDesc2d::static_at(-V::Y * 0.5))
        .unwrap();
    serial
        .attach_shape(
            ground,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(V::new(100., 0.5)).unwrap())),
        )
        .unwrap();
    for i in 0..40 {
        let id = serial
            .create_body(BodyDesc2d::dynamic_at(V::new(i as f32 * 2., 0.49)))
            .unwrap();
        let mut desc = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(V::splat(0.5)).unwrap()));
        if i == 0 {
            desc.rolling_resistance = 0.15;
        }
        serial.attach_shape(id, desc).unwrap();
    }
    let mut parallel = serial.clone();
    let mut below = serial.clone();
    below
        .set_config(SolverConfig {
            min_parallel_color_constraints: 41,
            ..Default::default()
        })
        .unwrap();
    below.step_with_scheduler(DT, &pool).unwrap();
    assert_eq!(pool.1.load(Ordering::Relaxed), 0);
    for _ in 0..12 {
        serial.step_with_scheduler(DT, &InlineScheduler).unwrap();
        parallel.step_with_scheduler(DT, &pool).unwrap();
        assert_eq!(exact(&serial), exact(&parallel));
    }
    assert!(pool.1.load(Ordering::Relaxed) > 0);
}

#[test]
fn custom_constraint_diff() {
    let (mut w, b, _) = scene(3., 0., false);
    let mut other = w.clone();
    w.register_user_constraint(module(1, b)).unwrap();
    let id = other.register_user_constraint(module(1, b)).unwrap();
    other.user_constraint_mut::<Module>(id).unwrap().state += 1;
    assert_ne!(exact(&w), exact(&other));
    assert!(matches!(
        diff_world_state_2d(&w, &other),
        Some(WorldStateDiff2d::GlobalField {
            field: "UserConstraint2d",
            ..
        })
    ));
}

#[cfg(feature = "std")]
#[test]
fn parked_bullet_recasts_match_every_width_and_worker_count() {
    let mut expected = None;
    for n in 1..=16 {
        let pool = ResidentThreadPool::new(n);
        for simd_mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            SimdMode::Auto,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let mut w = World2d::try_with_config(
                V::ZERO,
                SolverConfig {
                    simd_mode,
                    min_parallel_color_constraints: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            for lane in 0..16 {
                let p = V::X * (lane as f32 * 5.);
                let support = w
                    .create_body(BodyDesc2d::static_at(p - V::Y * 0.1))
                    .unwrap();
                w.attach_shape(
                    support,
                    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(V::new(0.4, 0.1)).unwrap())),
                )
                .unwrap();
                for (offset, linear_velocity, is_bullet) in [
                    (V::Y, -V::Y * 120., true),
                    (V::new(-1.8, 0.12), V::X * 132., false),
                ] {
                    let id = w
                        .create_body(BodyDesc2d {
                            is_bullet,
                            linear_velocity,
                            ..BodyDesc2d::dynamic_at(p + offset)
                        })
                        .unwrap();
                    w.attach_shape(
                        id,
                        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.12).unwrap())),
                    )
                    .unwrap();
                }
            }
            w.step_with_scheduler(DT, &pool).unwrap();
            let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
            assert_eq!(*expected.get_or_insert(digest), digest);
        }
    }
}
