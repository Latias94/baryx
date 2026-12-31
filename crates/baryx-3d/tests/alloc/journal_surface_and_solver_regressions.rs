//! Journal, surface and solver regression gates.
use baryx_3d::*;
use std::f32::consts::PI;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU8, Ordering::SeqCst},
};

const DT: f32 = 1. / 60.;
fn cube() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()))
}
fn add(w: &mut World3d, d: BodyDesc3d) -> (BodyId, ShapeId) {
    let b = w.create_body(d).unwrap();
    (b, w.attach_shape(b, cube()).unwrap())
}
#[derive(Default)]
struct Shared {
    value: AtomicU8,
    reject: AtomicBool,
    captures: AtomicU8,
}
struct Participant(Arc<Shared>);
impl RollbackParticipant<Vec3> for Participant {
    fn shift_origin(&mut self, _: Vec3) -> Result<(), PhysicsError> {
        Ok(())
    }
    fn validate_state(&self, b: &[u8]) -> Result<(), PhysicsError> {
        if b.len() == 1 {
            Ok(())
        } else {
            Err(PhysicsError::InvalidParameter)
        }
    }
    fn capture_state(&self, out: &mut Vec<u8>) {
        self.0.captures.fetch_add(1, SeqCst);
        out.push(self.0.value.load(SeqCst));
    }
    fn restore_state(&mut self, data: &[u8]) -> Result<(), PhysicsError> {
        if self.0.reject.load(SeqCst) {
            return Err(PhysicsError::CapacityExceeded);
        }
        self.0.value.store(data[0], SeqCst);
        Ok(())
    }
    fn encode_deterministic(&self, h: &mut foundation::hash::CanonicalHasher) {
        h.push_u64(self.0.value.load(SeqCst) as u64);
    }
}
struct Hook(Arc<Shared>, bool);
impl PhysicsHooks3d for Hook {
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::All
    }
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        self.0.value.fetch_add(1, SeqCst);
        if self.1 {
            c.friction = f32::NAN;
        }
    }
}
fn journal() -> (World3d, Arc<Shared>) {
    let mut w = World3d::new();
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO));
    add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.99));
    let shared = Arc::new(Shared::default());
    w.sync_queries().unwrap();
    (w, shared)
}
#[test]
fn pull_step_drop_and_error_restore_host_participants() {
    crate::measure();
    let (mut w, shared) = journal();
    let mut host = Participant(shared.clone());
    let mut bytes = Vec::new();
    host.capture_state(&mut bytes);
    let epoch = w.query_view().unwrap().epoch;
    let hook = Hook(shared.clone(), false);
    for abort in [false, true] {
        let mut step = w
            .begin_step_with_options(DT, &InlineScheduler, &AllowAllContactFilter, Some(&hook))
            .unwrap();
        while step.continue_step().unwrap() {}
        assert_ne!(shared.value.load(SeqCst), 0);
        if abort {
            step.abort_step().unwrap();
        } else {
            drop(step);
        }
        host.restore_state(&bytes).unwrap();
        assert_eq!(shared.value.load(SeqCst), 0);
        assert_eq!(w.query_view().unwrap().epoch, epoch);
    }
    let fail = Hook(shared.clone(), true);
    for reject in [false, true] {
        shared.reject.store(reject, SeqCst);
        let step = w
            .begin_step_with_options(DT, &InlineScheduler, &AllowAllContactFilter, Some(&fail))
            .unwrap();
        assert_eq!(step.finish_step(), Err(PhysicsError::NonFinite));
        assert_eq!(w.query_view().unwrap().epoch, epoch);
        let result = host.restore_state(&bytes);
        if reject {
            assert_eq!(result, Err(PhysicsError::CapacityExceeded));
        } else {
            result.unwrap();
            assert_eq!(shared.value.load(SeqCst), 0);
        }
    }
    w.begin_step(DT).unwrap().abort_step().unwrap();
}
#[test]
fn step_transaction_error_restores_host_participants() {
    crate::measure();
    let (mut w, shared) = journal();
    let hook = Hook(shared.clone(), true);
    let run = |w: &mut World3d| {
        w.step_with_options(DT, &InlineScheduler, &AllowAllContactFilter, Some(&hook))
    };
    let mut host = Participant(shared.clone());
    let mut bytes = Vec::new();
    host.capture_state(&mut bytes);
    assert_eq!(run(&mut w), Err(PhysicsError::NonFinite));
    host.restore_state(&bytes).unwrap();
    assert!(shared.captures.load(SeqCst) > 0);
    assert_eq!(shared.value.load(SeqCst), 0);
    assert!(w.query_view().is_ok());
    shared.reject.store(true, SeqCst);
    assert_eq!(run(&mut w), Err(PhysicsError::NonFinite));
    assert_eq!(
        host.restore_state(&bytes),
        Err(PhysicsError::CapacityExceeded)
    );
    assert!(w.query_view().is_ok());
    let (mut w, shared) = journal();
    w.step(DT).unwrap();
    assert_eq!(shared.captures.load(SeqCst), 0);
}
#[test]
fn swing_twist_tiny_stiffness_damping_no_nan_or_inf() {
    crate::measure();
    for (k, c) in [(1e-25, 0.), (0., 1e-25), (1e-40, 0.), (0., 1e-40)] {
        let mut w = World3d::new();
        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO)).0;
        let tiny = AngularMotorSpring3d::stiffness_damping(k, c, 2.);
        let drive = AngularMotor3d {
            twist: tiny,
            swing: tiny,
            target_orientation: Quat::from_axis_angle(Vec3::X, 0.7),
            ..Default::default()
        };
        w.create_joint(JointDesc3d::swing_twist(
            a,
            b,
            Default::default(),
            SwingTwistJoint3d::new(PI, PI, -PI, PI).with_motor(drive),
        ))
        .unwrap();
        for _ in 0..4 {
            w.step(DT).unwrap();
            let pose = w.body_transform(b).unwrap();
            let (v, r) = w.body_velocity(b).unwrap();
            assert!(pose.p.is_finite() && pose.q.is_finite() && v.is_finite() && r.is_finite());
            assert!(w.events().quarantined.is_empty());
        }
    }
}
#[test]
fn set_one_way_surface_wakes_kinematic_and_articulation_sleepers() {
    crate::measure();
    for desc in [
        BodyDesc3d::kinematic_at(Vec3::ZERO),
        BodyDesc3d::static_at(Vec3::ZERO),
    ] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        w.reserve_rollback_capacity(16, 16, 32, 8).unwrap();
        let shape = add(&mut w, desc).1;
        #[cfg(feature = "articulation")]
        let tree = {
            let mut tree = ArticulationTree::new(
                Base::Fixed,
                Transform3 {
                    p: Vec3::Y,
                    q: Quat::IDENTITY,
                },
            )
            .unwrap();
            let idx = tree
                .add_link(
                    0,
                    Transform3::IDENTITY,
                    LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::splat(0.2)),
                    ArticulationJoint::Prismatic {
                        axis: Vec3::X,
                        limits: None,
                        drive: None,
                    },
                    JointState::default(),
                )
                .unwrap();
            let id = w.create_articulation(tree).unwrap();
            let link = w.articulation_link(id, idx).unwrap();
            w.attach_articulation_shape(link, cube()).unwrap();
            id
        };
        let mut parked = BodyDesc3d::dynamic_at(-Vec3::Y);
        parked.start_asleep = true;
        let body = add(&mut w, parked).0;
        for normal in [Some(Vec3::Y), Some(Vec3::X), None] {
            #[cfg(feature = "articulation")]
            {
                for _ in 0..80 {
                    w.step(DT).unwrap();
                    if w.is_articulation_sleeping(tree) == Some(true) {
                        break;
                    }
                }
                assert_eq!(w.is_articulation_sleeping(tree), Some(true));
            }
            assert_eq!(w.is_body_awake(body), Some(false));
            w.set_one_way_surface(shape, normal.map(|normal| OneWaySurface3d { normal }))
                .unwrap();
            assert_eq!(w.is_body_awake(body), Some(true));
            #[cfg(feature = "articulation")]
            assert_eq!(w.is_articulation_sleeping(tree), Some(false));
            w.set_body_sleeping(body, true).unwrap();
        }
    }
}
#[test]
fn buoyancy_quadratic_drag_zero_convex_shapes_stays_finite() {
    crate::measure();
    let mut w = World3d::new();
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let mut sensor = cube();
    sensor.is_sensor = true;
    w.attach_shape(id, sensor).unwrap();
    w.set_body_mass_properties(id, 1., Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    let mut fluid = BuoyancySurface3d::try_new(Vec3::Y, Vec3::Y, 1.).unwrap();
    fluid.fluid_velocity = Vec3::X;
    let sample = BuoyancyResult3d {
        total_volume: 1.,
        submerged_volume: 0.5,
        ..Default::default()
    };
    let r = w
        .apply_buoyancy_with_options(
            id,
            sample,
            &fluid,
            DT,
            BuoyancyWakePolicy::PreserveSleep,
            1.,
        )
        .unwrap();
    assert_eq!(r.linear_drag_impulse, Vec3::ZERO);
    assert!(r.applied);
    assert!(r.buoyancy_impulse.is_finite() && r.angular_drag_impulse.is_finite());
}

fn solver_scene(mode: SimdMode, scene: usize) -> World3d {
    let mut w = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            simd_mode: mode,
            enable_sleeping: false,
            substeps: 3,
            min_parallel_color_constraints: 1,
            ..Default::default()
        },
    )
    .unwrap();
    match scene {
        0 => {
            let mesh = Shape3d::TriMesh(Arc::new(
                TriMesh3d::try_new(
                    vec![
                        Vec3::new(-4., 0., -4.),
                        Vec3::new(0., 0., 4.),
                        Vec3::new(4., 0., -4.),
                    ],
                    vec![[0, 1, 2]],
                )
                .unwrap(),
            ));
            for i in 0..131 {
                let p = Vec3::Z * (i as f32 * 10.);
                let ground = w.create_body(BodyDesc3d::static_at(p)).unwrap();
                let mut desc = BodyDesc3d::dynamic_at(p + Vec3::Y * 0.299);
                desc.angular_velocity = Vec3::new(0.02, 1., 0.03);
                let body = w.create_body(desc).unwrap();
                let shape = ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(0.4, 0.3, 0.5)).unwrap(),
                ));
                let floor = ShapeDesc3d::new(mesh.clone());
                if i % 32 < 16 {
                    w.attach_shape(ground, floor).unwrap();
                    w.attach_shape(body, shape).unwrap();
                } else {
                    w.attach_shape(body, shape).unwrap();
                    w.attach_shape(ground, floor).unwrap();
                }
            }
        }
        1 => {
            let ground = w
                .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
                .unwrap();
            w.attach_shape(
                ground,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(12., 0.5, 12.)).unwrap(),
                )),
            )
            .unwrap();
            for y in 0..5 {
                for x in 0..5 - y {
                    for z in 0..5 - y {
                        let p = Vec3::new(
                            x as f32 + y as f32 * 0.5,
                            y as f32 + 0.5,
                            z as f32 + y as f32 * 0.5,
                        );
                        add(&mut w, BodyDesc3d::dynamic_at(p));
                    }
                }
            }
        }
        _ => {
            let mut ids = Vec::new();
            for i in 0..100 {
                let p = Vec3::new((i % 10) as f32 * 2., -((i / 10) as f32) * 2., 0.);
                let b = add(
                    &mut w,
                    if i < 10 {
                        BodyDesc3d::static_at(p)
                    } else {
                        BodyDesc3d::dynamic_at(p)
                    },
                )
                .0;
                for (link, arm) in [(i >= 10, Vec3::Y), (i % 10 != 0 && i >= 10, -Vec3::X)] {
                    if link {
                        let a = ids[i - if arm == Vec3::Y { 10 } else { 1 }];
                        w.create_joint(JointDesc3d::spherical(
                            a,
                            b,
                            JointFrame3d {
                                local_anchor_a: -arm,
                                local_anchor_b: arm,
                                ..Default::default()
                            },
                        ))
                        .unwrap();
                    }
                }
                ids.push(b);
            }
        }
    }
    w
}
fn replay(mode: SimdMode, scene: usize, workers: usize) -> [[u8; 32]; 6] {
    let pool = ResidentThreadPool::new(workers);
    let mut w = solver_scene(mode, scene);
    let mut result = [[0; 32]; 6];
    for digest in &mut result {
        w.step_with_scheduler(DT, &pool).unwrap();
        assert!(w.events().quarantined.is_empty());
        *digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    }
    result
}
fn refit_allocations() {
    use foundation::bvh::DynamicBvh4_3d;
    let mut tree = DynamicBvh4_3d::default();
    let area = |x| Aabb3::new(Vec3::X * x, Vec3::X * x + Vec3::ONE);
    let ids: Vec<_> = (0..768)
        .map(|i| {
            tree.insert_proxy(
                area(i as f32),
                Vec3::ZERO,
                CollisionFilter::ALL,
                i,
                i as u64,
            )
            .unwrap()
        })
        .collect();
    tree.commit_updates(1.);
    for tick in 0..6 {
        let before = crate::ALLOC.counts();
        for (i, &id) in ids.iter().enumerate() {
            assert!(
                tree.try_update_proxy(id, area(i as f32 + tick as f32 + 1.), Vec3::ZERO)
                    .unwrap()
            );
        }
        tree.commit_updates(1.);
        assert_eq!(crate::ALLOC.counts(), before);
    }
}
#[test]
fn phase_h3_solver_cross_isa_and_thread_bit_exact() {
    crate::measure();
    for scene in 0..3 {
        let expected = replay(SimdMode::Scalar4, scene, 1);

        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            for workers in 1..=16 {
                assert_eq!(
                    replay(mode, scene, workers),
                    expected,
                    "{mode:?} {scene} {workers}"
                );
            }
        }
    }
    refit_allocations();
    for scene in 0..3 {
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            for workers in [1, 4] {
                let pool = ResidentThreadPool::new(workers);
                let mut w = solver_scene(mode, scene);
                for _ in 0..12 {
                    w.step_with_scheduler(DT, &pool).unwrap();
                }
                let before = crate::ALLOC.counts();
                for _ in 0..4 {
                    w.step_with_scheduler(DT, &pool).unwrap();
                }
                assert_eq!(
                    crate::ALLOC.counts(),
                    before,
                    "scene {scene}, {mode:?}, {workers} workers"
                );
            }
        }
    }
    let (mut w, shared) = journal();
    let hook = Hook(shared.clone(), false);
    let mut host = Participant(shared.clone());
    let mut bytes = Vec::new();
    let mut cycle = || {
        bytes.clear();
        host.capture_state(&mut bytes);
        let mut step = w
            .begin_step_with_options(DT, &InlineScheduler, &AllowAllContactFilter, Some(&hook))
            .unwrap();
        while step.continue_step().unwrap() {}
        step.abort_step().unwrap();
        host.restore_state(&bytes).unwrap();
        assert_eq!(shared.value.load(SeqCst), 0);
    };
    for _ in 0..6 {
        cycle();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..4 {
        cycle();
    }
    assert_eq!(crate::ALLOC.counts(), before);
}

#[test]
fn idle_static_scene_skips_the_sweep_dispatch_but_preserves_moves() {
    crate::measure();
    #[derive(Default)]
    struct Count(AtomicU8);
    impl TaskScheduler for Count {
        fn worker_count(&self) -> usize {
            2
        }
        fn scope_workers(&self, kind: TaskKind, count: usize, run: &(dyn Fn(usize) + Send + Sync)) {
            if kind == TaskKind::FinalizeBodies {
                self.0.fetch_add(1, SeqCst);
            }
            for i in 0..count {
                run(i);
            }
        }
    }
    let run = |ground: bool, fast: bool| {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        if ground {
            add(&mut w, BodyDesc3d::static_at(-Vec3::Y * 5.));
        }
        for i in 0..512 {
            let mut d = BodyDesc3d::dynamic_at(Vec3::X * (i as f32 * 2.));
            if i == 0 {
                d.linear_velocity = -Vec3::Y * if fast { 8. } else { 0.001 };
            }
            add(&mut w, d);
        }
        let scheduler = Count::default();
        w.step_with_scheduler(DT, &scheduler).unwrap();
        assert_eq!(w.moved_bodies().len(), 1);
        (scheduler.0.load(SeqCst), w.moved_bodies()[0].pose)
    };
    let idle = run(true, false);
    assert_eq!(idle, run(false, false));
    assert!(run(true, true).0 > idle.0);
}

#[test]
fn one_way_preflight_covers_sleepers_on_another_cow_page() {
    crate::measure();
    let mut w = World3d::new();
    let shape = add(&mut w, BodyDesc3d::kinematic_at(Vec3::ZERO)).1;
    for _ in 0..255 {
        w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    }
    let mut parked = BodyDesc3d::dynamic_at(Vec3::Y * 0.99);
    parked.start_asleep = true;
    let body = add(&mut w, parked).0;
    w.reserve_rollback_capacity(260, 4, 8, 1).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        w.set_one_way_surface(shape, Some(OneWaySurface3d { normal: Vec3::Y })),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(w.is_body_awake(body), Some(false));
    assert_eq!(digest, w.state_digest(DigestMode::ExactInternal).unwrap());
}

#[cfg(feature = "articulation")]
#[test]
fn articulation_bounds_are_transactional_and_clamps_invalidate_views() {
    crate::measure();
    for soft in [false, true] {
        let mut w = World3d::new();
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let i = tree
            .add_link(
                0,
                Transform3::IDENTITY,
                LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::splat(0.2)),
                ArticulationJoint::Spherical {
                    swing_limit: None,
                    twist_limit: None,
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap();
        let id = w.create_articulation_at(tree, Vec3::Z * 2e38).unwrap();
        let link = w.articulation_link(id, i).unwrap();
        let mut bad = cube();
        bad.local_transform.p = Vec3::Z * 2e38;
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            w.attach_articulation_shape(link, bad),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        let mut offset = cube();
        offset.local_transform.p = Vec3::Y * 1.6e38;
        w.attach_articulation_shape(link, offset).unwrap();
        let limits = Some((1.5, 1.6));
        if soft {
            w.set_articulation_joint_soft_limit(link, ArticulationSoftLimit::new(1., 1.))
                .unwrap();
            w.set_articulation_joint_limits(link, limits, None).unwrap();
        }
        let epoch = w.sync_queries().unwrap().epoch;
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        let result = if soft {
            w.set_articulation_joint_soft_limit(link, ArticulationSoftLimit::HARD)
        } else {
            w.set_articulation_joint_limits(link, limits, None)
        };
        assert_eq!(result, Err(PhysicsError::NonFinite));
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        assert_eq!(w.query_view().unwrap().epoch, epoch);
        w.set_articulation_joint_limits(link, Some((0.1, 0.2)), None)
            .unwrap();
        if soft {
            w.sync_queries().unwrap();
            w.set_articulation_joint_soft_limit(link, ArticulationSoftLimit::HARD)
                .unwrap();
        }
        assert_ne!(
            w.articulation_joint_state(link).unwrap().orientation,
            Quat::IDENTITY
        );
        assert!(w.query_view().is_err());
    }
}

#[test]
fn reserved_spherical_replay_is_allocation_free() {
    crate::measure();
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        let mut w = solver_scene(mode, 2);
        w.reserve_rollback_capacity(100, 100, 256, 64).unwrap();
        let mut snap = World3dSnapshot::default();
        let mut cycle = || {
            w.capture_snapshot(&mut snap);
            w.step(DT).unwrap();
            w.restore_snapshot(&snap).unwrap();
        };
        for _ in 0..4 {
            cycle();
        }
        let before = crate::ALLOC.counts();
        for _ in 0..4 {
            cycle();
        }
        assert_eq!(crate::ALLOC.counts(), before, "{mode:?}");
    }
}
