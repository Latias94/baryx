//! Host API contracts and allocation-free debug drawing.
use baryx_2d::{core::scheduler::ScopedThreadScheduler, foundation::simd::SimdMode, prelude::*};
const DT: f32 = 1. / 60.;
fn sphere() -> Shape2d {
    Shape2d::Circle(Circle2d::try_new(0.5).unwrap())
}
fn ray() -> Ray2d {
    Ray2d {
        origin: Vec2::ZERO,
        dir: Vec2::X,
        max_t: 10.,
    }
}
fn digest(w: &World2d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}
#[derive(Default)]
struct Sink {
    lines: usize,
    points: Vec<Vec2>,
}
impl DebugDraw2d for Sink {
    fn line(&mut self, a: Vec2, b: Vec2, _: u32) {
        assert!(a.is_finite() && b.is_finite());
        self.lines += 1;
    }
    fn point(&mut self, p: Vec2, _: f32, _: u32) {
        self.points.push(p);
    }
}
fn filtered_queries() {
    let mut w = World2d::new();
    let mut ids = Vec::new();
    let mut shapes = Vec::new();
    for i in 0..3 {
        let id = w
            .create_body(BodyDesc2d::static_at(Vec2::X * (i as f32 * 2.)))
            .unwrap();
        let mut d = ShapeDesc2d::new(sphere());
        d.is_sensor = i == 1;
        shapes.push(w.attach_shape(id, d).unwrap());
        ids.push(id);
    }
    w.sync_queries().unwrap();
    let cast = |f: QueryFilter2d| w.cast_ray(ray(), f).unwrap();
    let all = QueryFilter2d::ALL;
    assert!(cast(all).unwrap().started_inside);
    let trigger = cast(QueryFilter2d {
        sensor_mode: SensorMode::Only,
        ..all
    })
    .unwrap();
    assert_eq!(trigger.shape_id, shapes[1]);
    assert!(!trigger.started_inside);
    assert!(
        cast(QueryFilter2d {
            sensor_mode: SensorMode::Only,
            exclude_shape: Some(shapes[1]),
            ..all
        })
        .is_none()
    );
    let last = cast(QueryFilter2d {
        sensor_mode: SensorMode::Exclude,
        exclude_shape: Some(shapes[0]),
        ..all
    })
    .unwrap();
    assert_eq!(last.body_id, ids[2]);
    assert_eq!(cast(all.exclude_bodies(&ids[..2])).unwrap().body_id, ids[2]);
    assert!(cast(all.exclude_bodies(&ids)).is_none());
    let mut sink = Sink::default();
    w.debug_draw(
        DebugDrawFlags {
            sensors: true,
            ..Default::default()
        },
        &mut sink,
    );
    assert!(sink.lines >= 12);
}
fn contacts_and_rollback() {
    let mut w = World2d::new();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::X * 0.9))
        .unwrap();
    for id in [a, b] {
        w.attach_shape(id, ShapeDesc2d::new(sphere())).unwrap();
    }
    let mut snap = World2dSnapshot::default();
    w.ignore_body_pair(a, b).unwrap();
    w.capture_snapshot(&mut snap);
    let initial = digest(&w);
    assert!(w.is_body_pair_ignored(b, a));
    assert!(w.ignore_body_pair(a, a).is_err());
    w.step(DT).unwrap();
    assert!(w.events().contacts.is_empty());
    w.remove_ignored_body_pair(b, a).unwrap();
    w.step(DT).unwrap();
    assert!(!w.events().contacts.is_empty());
    let mut count = [0; 4];
    w.visit_bodies(|_, _| count[0] += 1);
    w.visit_shapes(|_, _, _| count[1] += 1);
    w.visit_contact_manifolds(|_, _, m| {
        assert!(!m.points().is_empty());
        count[2] += 1;
    });
    w.visit_bvh_nodes(|_| count[3] += 1);
    assert_eq!(count[..2], [2, 2]);
    assert!(count[2] > 0 && count[3] > 0);
    let mut sink = Sink::default();
    w.debug_draw(DebugDrawFlags::ALL, &mut sink);
    assert!(sink.lines > 0 && sink.points.len() > 2);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), initial);
    assert!(w.is_body_pair_ignored(a, b));
    w.destroy_body(b).unwrap();
    assert!(!w.is_body_pair_ignored(a, b));
    assert!(w.remove_ignored_body_pair(a, b).is_err());
    assert!(w.set_body_bullet(b, true).is_err());
}
fn properties_and_joints() {
    let mut w = World2d::new();
    let mut d = BodyDesc2d::dynamic_at(Vec2::ZERO);
    d.start_asleep = true;
    d.user_data = 42;
    let a = w.create_body(d).unwrap();
    let shape = w.attach_shape(a, ShapeDesc2d::new(sphere())).unwrap();
    assert_eq!(w.body_user_data(a), Some(42));
    assert!(w.shape(shape).is_some());
    assert_eq!(w.is_body_awake(a), Some(false));
    w.step(DT).unwrap();
    assert!(w.moved_bodies().is_empty());
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    w.attach_shape(b, ShapeDesc2d::new(sphere())).unwrap();
    let j = w
        .create_joint(JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO))
        .unwrap();
    w.set_body_sleeping(a, true).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = digest(&w);
    let original = *w.joint_desc(j).unwrap();
    assert!(w.set_body_damping(a, -1., 0.).is_err());
    assert!(w.set_body_gravity_scale(a, f32::NAN).is_err());
    assert!(
        w.set_joint_drive(
            j,
            Some(JointDrive2d {
                speed: 0.,
                max_effort: -1.
            })
        )
        .is_err()
    );
    assert_eq!(digest(&w), before);
    w.set_joint_drive(
        j,
        Some(JointDrive2d {
            speed: 1.,
            max_effort: 4.,
        }),
    )
    .unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    w.set_joint_limits(j, Some((-0.5, 0.5))).unwrap();
    w.set_joint_softness(j, 10., 0.5).unwrap();
    let mut updated = *w.joint_desc(j).unwrap();
    updated.hertz = 8.;
    w.set_joint_parameters(j, updated).unwrap();
    assert_eq!(w.joint_desc(j), Some(&updated));
    let mut count = 0;
    w.visit_joints(|id, _| {
        assert_eq!(id, j);
        count += 1;
    });
    assert_eq!(count, 1);
    let mut sink = Sink::default();
    w.debug_draw(
        DebugDrawFlags {
            joints: true,
            ..Default::default()
        },
        &mut sink,
    );
    assert!(sink.lines > 0);
    w.set_body_can_sleep(a, false).unwrap();
    assert!(w.set_body_sleeping(a, true).is_err());
    w.set_body_bullet(a, true).unwrap();
    w.set_body_damping(a, 0.2, 0.3).unwrap();
    w.set_body_gravity_scale(a, -1.).unwrap();
    w.set_body_mass_properties(a, 2., Vec2::ZERO, 2.).unwrap();
    w.apply_impulse_at_point(a, Vec2::Y * 2., Vec2::X).unwrap();
    assert_eq!(w.body_velocity(a).unwrap(), (Vec2::Y, 1.));
    w.step(DT).unwrap();
    assert_ne!(digest(&w), before);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(w.joint_desc(j), Some(&original));
    assert_eq!(digest(&w), before);
    w.set_body_sleeping(b, false).unwrap();
    assert_eq!(w.is_body_awake(a), Some(true));
    w.destroy_joint(j).unwrap();
    assert!(w.joint_desc(j).is_none());
    assert!(w.set_joint_limits(j, None).is_err());
}
fn exercise(mode: SimdMode, workers: usize) -> ([u8; 32], [u8; 32]) {
    let mut w = World2d::new();
    let mut cfg = *w.config();
    cfg.simd_mode = mode;
    cfg.enable_determinism_log = true;
    cfg.min_parallel_color_constraints = 1;
    w.set_config(cfg).unwrap();
    let scheduler = ScopedThreadScheduler::new(workers);
    for i in 0..10 {
        let p = Vec2::X * (i as f32 * 2.);
        let a = w.create_body(BodyDesc2d::dynamic_at(p)).unwrap();
        let b = w
            .create_body(BodyDesc2d::static_at(p - Vec2::Y * 0.95))
            .unwrap();
        for id in [a, b] {
            w.attach_shape(id, ShapeDesc2d::new(sphere())).unwrap();
        }
        w.set_body_damping(a, 0.2, 0.1).unwrap();
        if i == 0 {
            w.ignore_body_pair(a, b).unwrap();
        }
    }
    w.step_with_scheduler(DT, &scheduler).unwrap();
    (
        digest(&w),
        w.last_determinism_log().entries().last().unwrap().digest,
    )
}
fn steady_state() {
    let mut w = World2d::new();
    let id = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(id, ShapeDesc2d::new(sphere())).unwrap();
    let b = w.create_body(BodyDesc2d::static_at(Vec2::X)).unwrap();
    w.ignore_body_pair(id, b).unwrap();
    let mut snapshot = World2dSnapshot::default();
    let mut run = || {
        w.capture_snapshot(&mut snapshot);
        w.step(DT).unwrap();
        assert!(w.cast_ray(ray(), QueryFilter2d::ALL).unwrap().is_some());
        w.restore_snapshot(&snapshot).unwrap();
    };
    for _ in 0..8 {
        run();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..16 {
        run();
    }
    assert_eq!(crate::ALLOC.counts(), before);
}
#[test]
fn host_contracts() {
    crate::measure();
    filtered_queries();
    contacts_and_rollback();
    properties_and_joints();
    dimension_specific();
    debug_draw_stats_profile_and_diff_2d();
    steady_state();
    let oracle = exercise(SimdMode::Scalar4, 1);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        for workers in 1..=16 {
            assert_eq!(exercise(mode, workers), oracle);
        }
    }
}

fn dimension_specific() {
    let mut w = World2d::new();
    let id = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    w.attach_shape(id, ShapeDesc2d::new(sphere())).unwrap();
    w.set_body_type(id, BodyType::Dynamic).unwrap();
    w.set_body_enabled(id, false).unwrap();
    assert_eq!(w.is_body_enabled(id), Some(false));
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let hash = digest(&w);
    assert!(w.cast_ray(ray(), QueryFilter2d::ALL).unwrap().is_none());
    w.step(DT).unwrap();
    assert_eq!(w.body_transform(id).unwrap().p, Vec2::ZERO);
    w.set_body_enabled(id, true).unwrap();
    w.step(DT).unwrap();
    assert!(w.body_transform(id).unwrap().p.y < 0.);
    w.set_body_type(id, BodyType::Static).unwrap();
    assert_eq!(w.awake_dynamic_body_count(), 0);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), hash);
    assert_eq!(w.is_body_enabled(id), Some(false));
    assert_eq!(w.body_type(id), Some(BodyType::Dynamic));
    assert!(w.cast_ray(ray(), QueryFilter2d::ALL).unwrap().is_none());
}

#[test]
fn static_floor_then_start_asleep_stays_asleep() {
    crate::measure();
    let mut w = World2d::new();
    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap())),
    )
    .unwrap();
    let mut d = BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5));
    d.start_asleep = true;
    let sleeper = w.create_body(d).unwrap();
    w.attach_shape(
        sleeper,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap())),
    )
    .unwrap();
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let d0 = digest(&w);
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(sleeper), Some(false));
    assert_eq!(w.awake_dynamic_body_count(), 0);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), d0);
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(sleeper), Some(false));
}

#[derive(Default)]
struct CountSink2d {
    lines: usize,
    points: usize,
    first_line_color: Option<u32>,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
}

impl CountSink2d {
    fn new() -> Self {
        Self {
            min_x: f32::INFINITY,
            max_x: f32::NEG_INFINITY,
            min_y: f32::INFINITY,
            max_y: f32::NEG_INFINITY,
            ..Default::default()
        }
    }
}

impl DebugDraw2d for CountSink2d {
    fn line(&mut self, a: Vec2, b: Vec2, color: u32) {
        assert!(a.is_finite() && b.is_finite());
        self.lines += 1;
        if self.first_line_color.is_none() {
            self.first_line_color = Some(color);
        }
        for p in [a, b] {
            if p.x < self.min_x {
                self.min_x = p.x;
            }
            if p.x > self.max_x {
                self.max_x = p.x;
            }
            if p.y < self.min_y {
                self.min_y = p.y;
            }
            if p.y > self.max_y {
                self.max_y = p.y;
            }
        }
    }
    fn point(&mut self, p: Vec2, size: f32, _: u32) {
        assert!(p.is_finite() && size.is_finite());
        self.points += 1;
    }
}

fn debug_draw_stats_profile_and_diff_2d() {
    use std::sync::Arc;

    // 1. Shape2d::Scaled emits exact finite scaled wireframes for all primitive kinds.
    {
        let mut w = World2d::new();
        let scaled_shapes = [
            Shape2d::Scaled(Arc::new(
                ScaledShape2d::try_new(
                    Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap()),
                    Vec2::new(2.0, 3.0),
                )
                .unwrap(),
            )),
            Shape2d::Scaled(Arc::new(
                ScaledShape2d::try_new(
                    Shape2d::Polygon(
                        ConvexPolygon2d::try_from_points(
                            &[
                                Vec2::new(-0.5, -0.5),
                                Vec2::new(0.5, -0.5),
                                Vec2::new(0.0, 0.5),
                            ],
                            0.0,
                        )
                        .unwrap(),
                    ),
                    Vec2::new(2.0, 2.0),
                )
                .unwrap(),
            )),
            Shape2d::Scaled(Arc::new(
                ScaledShape2d::try_new(
                    Shape2d::Circle(Circle2d::try_new(0.4).unwrap()),
                    Vec2::new(2.0, 2.0),
                )
                .unwrap(),
            )),
            Shape2d::Scaled(Arc::new(
                ScaledShape2d::try_new(
                    Shape2d::Capsule(
                        Capsule2d::try_from_segment(
                            Vec2::new(0.0, -0.25),
                            Vec2::new(0.0, 0.25),
                            0.2,
                        )
                        .unwrap(),
                    ),
                    Vec2::new(2.0, 2.0),
                )
                .unwrap(),
            )),
            Shape2d::Scaled(Arc::new(
                ScaledShape2d::try_new(
                    Shape2d::Segment(
                        Segment2d::try_new(Vec2::new(-0.5, 0.0), Vec2::new(0.5, 0.0)).unwrap(),
                    ),
                    Vec2::new(3.0, 1.0),
                )
                .unwrap(),
            )),
        ];
        for (idx, shape) in scaled_shapes.into_iter().enumerate() {
            let mut single = World2d::new();
            let b = single
                .create_body(BodyDesc2d::static_at(Vec2::ZERO))
                .unwrap();
            single
                .attach_shape(b, ShapeDesc2d::new(shape.clone()))
                .unwrap();
            let mut s = CountSink2d::new();
            single.debug_draw(
                DebugDrawFlags {
                    bodies: true,
                    ..Default::default()
                },
                &mut s,
            );
            assert!(s.lines > 0, "scaled shape {idx} drew zero lines");
            if idx == 0 {
                // Box(0.5, 0.5) scaled by (2.0, 3.0) => extents [-1, 1] x [-1.5, 1.5]
                assert!(baryx_2d::foundation::math::abs_f32(s.max_x - 1.0) < 1e-4);
                assert!(baryx_2d::foundation::math::abs_f32(s.max_y - 1.5) < 1e-4);
            }
            if idx == 4 {
                // Segment(-0.5..0.5) scaled by 3.0 => [-1.5, 1.5]
                assert!(baryx_2d::foundation::math::abs_f32(s.max_x - 1.5) < 1e-4);
            }
            let b_all = w
                .create_body(BodyDesc2d::static_at(Vec2::X * (idx as f32 * 5.0)))
                .unwrap();
            w.attach_shape(b_all, ShapeDesc2d::new(shape)).unwrap();
        }
    }

    // 2. Color modes, layers, bounds culling, WorldStats2d, StepProfile2d, and zero-alloc draw/stats/diff.
    let mut w = World2d::new();
    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(20.0, 0.5)).unwrap())),
    )
    .unwrap();
    let mut sensor_desc = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4).unwrap()));
    sensor_desc.is_sensor = true;
    w.attach_shape(floor, sensor_desc).unwrap();

    let kin = w
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(-5.0, 2.0)))
        .unwrap();
    w.attach_shape(
        kin,
        ShapeDesc2d::new(Shape2d::Capsule(
            Capsule2d::try_from_segment(Vec2::new(0.0, -0.3), Vec2::new(0.0, 0.3), 0.2).unwrap(),
        )),
    )
    .unwrap();
    w.set_body_velocity(kin, Vec2::new(1.0, 0.0), 0.0).unwrap();

    // Awake island 1: resting box on floor with revolute limit joint to a linked box.
    let dyn_a = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.48)))
        .unwrap();
    w.attach_shape(
        dyn_a,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
    )
    .unwrap();
    let dyn_b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(1.0, 0.98)))
        .unwrap();
    w.attach_shape(
        dyn_b,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4).unwrap())),
    )
    .unwrap();
    let mut rev = JointDesc2d::revolute(dyn_a, dyn_b, Vec2::new(0.5, 0.5), Vec2::new(-0.5, 0.0));
    if let JointKind2d::Revolute {
        enable_limit,
        lower_angle,
        upper_angle,
        ..
    } = &mut rev.kind
    {
        *enable_limit = true;
        *lower_angle = -0.5;
        *upper_angle = 0.5;
    }
    let j_rev = w.create_joint(rev).unwrap();

    // Awake island 2: far away body for distinct island color & bounds culling.
    let dyn_far = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(100.0, 2.0)))
        .unwrap();
    w.attach_shape(
        dyn_far,
        ShapeDesc2d::new(Shape2d::Polygon(
            ConvexPolygon2d::try_from_points(
                &[
                    Vec2::new(-0.4, -0.4),
                    Vec2::new(0.4, -0.4),
                    Vec2::new(0.0, 0.4),
                ],
                0.0,
            )
            .unwrap(),
        )),
    )
    .unwrap();
    w.set_body_velocity(dyn_far, Vec2::new(0.0, -2.0), 0.0)
        .unwrap();

    // Sleeping body (island 3)
    let mut sleep_desc = BodyDesc2d::dynamic_at(Vec2::new(-10.0, 4.0));
    sleep_desc.start_asleep = true;
    let sleeper = w.create_body(sleep_desc).unwrap();
    w.attach_shape(
        sleeper,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();

    // Disabled body
    let disabled = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(10.0, 4.0)))
        .unwrap();
    w.attach_shape(
        disabled,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();
    w.set_body_enabled(disabled, false).unwrap();

    // Step with optional profile clock
    fn fake_clock() -> u64 {
        use std::sync::atomic::{AtomicU64, Ordering};
        static T: AtomicU64 = AtomicU64::new(1000);
        T.fetch_add(100, Ordering::Relaxed)
    }
    w.set_profile_clock(Some(fake_clock));
    for _ in 0..4 {
        w.step(DT).unwrap();
    }

    // Verify StepProfile2d populated non-zero counts
    let prof = w.step_profile();
    assert!(prof.broadphase_pairs > 0);
    assert!(prof.narrowphase_manifolds > 0);
    assert_eq!(prof.active_joints, 1);
    assert!(prof.substeps >= 1);
    assert_eq!(prof.awake_bodies, 3);
    assert!(prof.islands >= 2);
    assert_eq!(prof.sleeping_bodies, 1);
    assert!(prof.nanos.iter().sum::<u64>() > 0);

    // Verify WorldStats2d matches exact counts
    let stats = w.stats();
    assert_eq!(stats.body_count, 7);
    assert_eq!(stats.static_body_count, 1);
    assert_eq!(stats.kinematic_body_count, 1);
    assert_eq!(stats.dynamic_body_count, 4);
    assert_eq!(stats.awake_dynamic_body_count, 3);
    assert_eq!(stats.sleeping_dynamic_body_count, 1);
    assert_eq!(stats.disabled_body_count, 1);
    assert_eq!(stats.shape_count, 8);
    assert_eq!(stats.sensor_shape_count, 1);
    assert_eq!(stats.joint_count, 1);
    assert!(stats.contact_pair_count >= 1);
    assert!(stats.contact_point_count >= 1);
    assert_eq!(stats.awake_island_count, 2);
    assert_eq!(stats.sleeping_island_count, 1);
    assert!(stats.broadphase_node_count >= 1);

    // Verify DebugColorMode distinct colors via tight AABB queries on individual bodies
    let sample_color = |world: &World2d, center: Vec2, mode: DebugColorMode| -> u32 {
        let mut s = CountSink2d::new();
        let clip = Aabb2::new(center - Vec2::splat(0.15), center + Vec2::splat(0.15));
        world.debug_draw_in_bounds(
            Some(clip),
            DebugDrawFlags {
                bodies: true,
                color_mode: mode,
                ..Default::default()
            },
            &mut s,
        );
        s.first_line_color.expect("expected wireframe line in clip")
    };
    let c_static = sample_color(&w, Vec2::new(0.0, -0.5), DebugColorMode::MotionType);
    let c_kin = sample_color(
        &w,
        w.body_transform(kin).unwrap().p,
        DebugColorMode::MotionType,
    );
    let c_dyn = sample_color(
        &w,
        w.body_transform(dyn_far).unwrap().p,
        DebugColorMode::MotionType,
    );
    assert_ne!(c_static, c_kin);
    assert_ne!(c_kin, c_dyn);
    assert_ne!(c_static, c_dyn);

    let c_awake = sample_color(
        &w,
        w.body_transform(dyn_far).unwrap().p,
        DebugColorMode::SleepState,
    );
    let c_sleep = sample_color(
        &w,
        w.body_transform(sleeper).unwrap().p,
        DebugColorMode::SleepState,
    );
    let c_dis = sample_color(
        &w,
        w.body_transform(disabled).unwrap().p,
        DebugColorMode::SleepState,
    );
    assert_ne!(c_awake, c_sleep);
    assert_ne!(c_awake, c_dis);
    assert_ne!(c_sleep, c_dis);

    let c_isl_a = sample_color(
        &w,
        w.body_transform(dyn_b).unwrap().p,
        DebugColorMode::Island,
    );
    let c_isl_far = sample_color(
        &w,
        w.body_transform(dyn_far).unwrap().p,
        DebugColorMode::Island,
    );
    assert_ne!(c_isl_a, c_isl_far);

    let c_box = sample_color(&w, Vec2::new(0.0, -0.5), DebugColorMode::ShapeType);
    let c_cap = sample_color(
        &w,
        w.body_transform(kin).unwrap().p,
        DebugColorMode::ShapeType,
    );
    let c_cir = sample_color(
        &w,
        w.body_transform(dyn_b).unwrap().p,
        DebugColorMode::ShapeType,
    );
    let c_poly = sample_color(
        &w,
        w.body_transform(dyn_far).unwrap().p,
        DebugColorMode::ShapeType,
    );
    assert_ne!(c_box, c_cap);
    assert_ne!(c_box, c_cir);
    assert_ne!(c_cir, c_poly);

    // Verify bounds culling excludes dyn_far at x = 100
    let mut near_sink = CountSink2d::new();
    w.debug_draw_in_bounds(
        Some(Aabb2::new(Vec2::new(-2.0, -2.0), Vec2::new(3.0, 3.0))),
        DebugDrawFlags {
            bodies: true,
            ..Default::default()
        },
        &mut near_sink,
    );
    assert!(near_sink.lines > 0 && near_sink.max_x < 50.0);

    // Verify new layers emit geometry
    for layer_flags in [
        DebugDrawFlags {
            center_of_mass: true,
            ..Default::default()
        },
        DebugDrawFlags {
            velocities: true,
            ..Default::default()
        },
        DebugDrawFlags {
            joint_limits: true,
            ..Default::default()
        },
        DebugDrawFlags {
            contact_impulses: true,
            ..Default::default()
        },
        DebugDrawFlags {
            contacts: true,
            joints: true,
            graph_colors: true,
            ..Default::default()
        },
    ] {
        let mut s = CountSink2d::new();
        w.debug_draw(layer_flags, &mut s);
        assert!(s.lines > 0, "expected lines for {layer_flags:?}");
    }

    // 3. Offline diff_world_state_2d: None on identical worlds, exact 1-ULP pinpointing on divergence.
    let clone_base = w.clone();
    assert_eq!(diff_world_state_2d(&w, &clone_base), None);

    // 1-ULP position diff
    let mut w_pos = w.clone();
    let mut tf = w_pos.body_transform(dyn_far).unwrap();
    let orig_bits = tf.p.x.to_bits();
    let ulp_x = f32::from_bits(orig_bits + 1);
    tf.p.x = ulp_x;
    w_pos.set_body_transform(dyn_far, tf).unwrap();
    assert_eq!(
        diff_world_state_2d(&w, &w_pos),
        Some(WorldStateDiff2d::BodyPosition {
            a: w.body_transform(dyn_far).unwrap().p,
            b: tf.p,
            id: dyn_far,
            field: "position.x",
            a_bits: u64::from(orig_bits),
            b_bits: u64::from(orig_bits + 1),
        })
    );

    // 1-ULP velocity diff
    let mut w_vel = w.clone();
    let (mut v, ang) = w_vel.body_velocity(dyn_far).unwrap();
    let vy_bits = v.y.to_bits();
    v.y = f32::from_bits(vy_bits + 1);
    w_vel.set_body_velocity(dyn_far, v, ang).unwrap();
    assert_eq!(
        diff_world_state_2d(&w, &w_vel),
        Some(WorldStateDiff2d::BodyField {
            id: dyn_far,
            field: "linear_velocity.y",
            a_bits: u64::from(vy_bits),
            b_bits: u64::from(vy_bits + 1),
        })
    );

    // Sleep state diff
    let mut w_sleep = w.clone();
    w_sleep.set_body_sleeping(sleeper, false).unwrap();
    assert_eq!(
        diff_world_state_2d(&w, &w_sleep),
        Some(WorldStateDiff2d::BodyField {
            id: sleeper,
            field: "awake",
            a_bits: 0,
            b_bits: 1,
        })
    );

    // Joint parameter diff
    let mut w_joint = w.clone();
    let mut jd = *w_joint.joint_desc(j_rev).unwrap();
    let h_before = jd.hertz.to_bits();
    jd.hertz = 12.0;
    w_joint.set_joint_parameters(j_rev, jd).unwrap();
    assert_eq!(
        diff_world_state_2d(&w, &w_joint),
        Some(WorldStateDiff2d::JointField {
            id: j_rev,
            field: "hertz",
            a_bits: u64::from(h_before),
            b_bits: u64::from(12.0_f32.to_bits()),
        })
    );

    // Zero-allocation check on debug_draw, stats, and diff_world_state_2d
    let mut zero_sink = CountSink2d::new();
    let before_alloc = crate::ALLOC.counts();
    w.debug_draw(DebugDrawFlags::ALL, &mut zero_sink);
    w.debug_draw_in_bounds(
        Some(Aabb2::new(Vec2::splat(-5.0), Vec2::splat(5.0))),
        DebugDrawFlags::ALL,
        &mut zero_sink,
    );
    let _ = w.stats();
    let _ = diff_world_state_2d(&w, &clone_base);
    assert_eq!(crate::ALLOC.counts(), before_alloc);

    // 4. World2dF64 debug_draw_relative_to precision at 100 km + 1-ULP f64 diff
    #[cfg(feature = "f64-world")]
    {
        let origin = DVec2::new(100_000.0, -100_000.0);
        let mut wf = World2dF64::new();
        let b_near = wf
            .create_body_f64(
                DVec2::new(origin.x + 0.25, origin.y - 0.125),
                BodyDesc2d::static_at(Vec2::ZERO),
            )
            .unwrap();
        wf.attach_shape(b_near, ShapeDesc2d::new(sphere())).unwrap();
        let b_far = wf
            .create_body_f64(
                DVec2::new(origin.x + 50.0, origin.y),
                BodyDesc2d::static_at(Vec2::ZERO),
            )
            .unwrap();
        wf.attach_shape(b_far, ShapeDesc2d::new(sphere())).unwrap();

        let mut sink = Sink::default();
        wf.debug_draw_relative_to_in_bounds(
            origin,
            Some(Aabb2::new(Vec2::splat(-2.0), Vec2::splat(2.0))),
            DebugDrawFlags {
                bodies: true,
                ..Default::default()
            },
            &mut sink,
        );
        assert_eq!(sink.points, [Vec2::new(0.25, -0.125)]);
        assert_eq!(wf.stats().body_count, 2);

        let mut wf2 = wf.clone();
        assert_eq!(diff_world_state_2d_f64(&wf, &wf2), None);
        let mut tf64 = wf2.body_transform_f64(b_near).unwrap();
        let x64_bits = tf64.p.x.to_bits();
        tf64.p.x = f64::from_bits(x64_bits + 1);
        wf2.set_body_transform_f64(b_near, tf64).unwrap();
        assert_eq!(
            diff_world_state_2d_f64(&wf, &wf2),
            Some(WorldStateDiff2d::BodyPosition {
                a: wf.body_transform(b_near).unwrap().p,
                b: tf64.p,
                id: b_near,
                field: "position.x",
                a_bits: x64_bits,
                b_bits: x64_bits + 1,
            })
        );
    }
}

#[test]
fn debug_draw_solid_shapes_ccw_winding_and_modes_2d() {
    crate::measure();
    #[derive(Default)]
    struct TriSink2d {
        lines: usize,
        points: usize,
        tris: Vec<(Vec2, Vec2, Vec2, u32)>,
    }
    impl DebugDraw2d for TriSink2d {
        fn line(&mut self, a: Vec2, b: Vec2, _: u32) {
            assert!(a.is_finite() && b.is_finite());
            self.lines += 1;
        }
        fn point(&mut self, p: Vec2, _: f32, _: u32) {
            assert!(p.is_finite());
            self.points += 1;
        }
        fn triangle(&mut self, a: Vec2, b: Vec2, c: Vec2, color: u32) {
            assert!(a.is_finite() && b.is_finite() && c.is_finite());
            self.tris.push((a, b, c, color));
        }
    }

    let poly = ConvexPolygon2d::try_from_points(
        &[
            Vec2::new(-0.4, -0.3),
            Vec2::new(0.5, -0.2),
            Vec2::new(0.3, 0.5),
            Vec2::new(-0.3, 0.4),
        ],
        0.0,
    )
    .unwrap();
    let scaled_poly = std::sync::Arc::new(
        baryx_2d::geom::ScaledShape2d::try_new(Shape2d::Polygon(poly), Vec2::new(-1.2, 1.5))
            .unwrap(),
    );

    let shapes = [
        Shape2d::Box(Box2d::try_new(Vec2::new(0.6, 0.4)).unwrap()),
        Shape2d::Circle(Circle2d::try_new(0.5).unwrap()),
        Shape2d::Capsule(Capsule2d::try_vertical(0.4, 0.25).unwrap()),
        Shape2d::Polygon(poly),
        Shape2d::Scaled(scaled_poly),
    ];

    let mut w = World2d::new();
    for (idx, shape) in shapes.into_iter().enumerate() {
        let mut desc = BodyDesc2d::dynamic_at(Vec2::new(idx as f32 * 3.0, 1.0));
        desc.rotation = Rot2::from_radians(0.4 * idx as f32);
        let id = w.create_body(desc).unwrap();
        w.attach_shape(id, ShapeDesc2d::new(shape)).unwrap();
    }

    let mut wire = TriSink2d::default();
    w.debug_draw(
        DebugDrawFlags {
            bodies: true,
            shape_mode: DebugShapeMode::Wireframe,
            ..Default::default()
        },
        &mut wire,
    );
    assert!(wire.lines > 0 && wire.tris.is_empty());

    let mut solid = TriSink2d::default();
    w.debug_draw(
        DebugDrawFlags {
            bodies: true,
            shape_mode: DebugShapeMode::Solid,
            ..Default::default()
        },
        &mut solid,
    );
    assert_eq!(
        solid.lines, 0,
        "Solid mode must omit closed-shape wireframes"
    );
    assert_eq!(solid.points, 0, "Solid mode must omit interior origin dots");
    assert!(solid.tris.len() >= 2 + 24 + 26 + 2 + 2);
    for (a, b, c, _) in &solid.tris {
        let area2 = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        assert!(
            area2 > 1e-6,
            "non-CCW 2D triangle: a={a:?} b={b:?} c={c:?} area2={area2}"
        );
    }

    let mut both = TriSink2d::default();
    w.debug_draw(
        DebugDrawFlags {
            bodies: true,
            shape_mode: DebugShapeMode::SolidWithWireframe,
            ..Default::default()
        },
        &mut both,
    );
    assert_eq!(both.lines, wire.lines);
    assert_eq!(both.tris.len(), solid.tris.len());
}

#[test]
fn ray_skips_sixteen_borrowed_bodies_without_allocating() {
    crate::measure();
    let mut w = World2d::new();
    let ids: [BodyId; 17] = ::core::array::from_fn(|i| {
        let id = w
            .create_body(BodyDesc2d::static_at(Vec2::X * (i as f32 * 2.)))
            .unwrap();
        w.attach_shape(id, ShapeDesc2d::new(sphere())).unwrap();
        id
    });
    w.sync_queries().unwrap();
    let ray = Ray2d {
        max_t: 40.,
        ..ray()
    };
    let filter = QueryFilter2d::ALL.exclude_bodies(&ids[..16]);
    let cast = |f: QueryFilter2d<'_>| w.cast_ray(ray, f).unwrap();
    assert_eq!(cast(filter).unwrap().body_id, ids[16]);
    let before = crate::ALLOC.counts();
    for n in [0, 5, 15, 16] {
        assert_eq!(
            cast(filter.exclude_bodies(&ids[..n])).unwrap().body_id,
            ids[n]
        );
    }
    assert!(
        cast(QueryFilter2d {
            exclude_body: Some(ids[16]),
            ..filter
        })
        .is_none()
    );
    assert_eq!(crate::ALLOC.counts(), before);
}
