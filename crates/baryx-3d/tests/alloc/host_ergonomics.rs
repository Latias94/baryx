//! Host API contracts and allocation-free debug drawing.
use baryx_3d::{core::scheduler::ScopedThreadScheduler, foundation::simd::SimdMode, prelude::*};
const DT: f32 = 1. / 60.;
fn sphere() -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())
}
fn ray() -> Ray3d {
    Ray3d {
        origin: Vec3::ZERO,
        dir: Vec3::X,
        max_t: 10.,
    }
}
fn digest(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}
#[derive(Default)]
struct Sink {
    lines: usize,
    points: Vec<Vec3>,
}
impl DebugDraw3d for Sink {
    fn line(&mut self, a: Vec3, b: Vec3, _: u32) {
        assert!(a.is_finite() && b.is_finite());
        self.lines += 1;
    }
    fn point(&mut self, p: Vec3, _: f32, _: u32) {
        self.points.push(p);
    }
}
fn filtered_queries() {
    let mut w = World3d::new();
    let mut ids = Vec::new();
    let mut shapes = Vec::new();
    for i in 0..3 {
        let id = w
            .create_body(BodyDesc3d::static_at(Vec3::X * (i as f32 * 2.)))
            .unwrap();
        let mut d = ShapeDesc3d::new(sphere());
        d.is_sensor = i == 1;
        shapes.push(w.attach_shape(id, d).unwrap());
        ids.push(id);
    }
    w.sync_queries().unwrap();
    let cast = |f: QueryFilter3d| w.cast_ray(ray(), f).unwrap();
    let all = QueryFilter3d::ALL;
    assert!(cast(all).unwrap().started_inside);
    let trigger = cast(QueryFilter3d {
        sensor_mode: SensorMode::Only,
        ..all
    })
    .unwrap();
    assert_eq!(trigger.shape_id, shapes[1]);
    assert!(!trigger.started_inside);
    assert!(
        cast(QueryFilter3d {
            sensor_mode: SensorMode::Only,
            exclude_shape: Some(shapes[1]),
            ..all
        })
        .is_none()
    );
    let last = cast(QueryFilter3d {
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
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let b = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::X * 0.9))
        .unwrap();
    for id in [a, b] {
        w.attach_shape(id, ShapeDesc3d::new(sphere())).unwrap();
    }
    let mut snap = World3dSnapshot::default();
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
    let mut w = World3d::new();
    let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
    d.start_asleep = true;
    d.user_data = 42;
    let a = w.create_body(d).unwrap();
    let shape = w.attach_shape(a, ShapeDesc3d::new(sphere())).unwrap();
    assert_eq!(w.body_user_data(a), Some(42));
    assert!(w.shape(shape).is_some());
    assert_eq!(w.is_body_awake(a), Some(false));
    w.step(DT).unwrap();
    assert!(w.moved_bodies().is_empty());
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::X)).unwrap();
    w.attach_shape(b, ShapeDesc3d::new(sphere())).unwrap();
    let j = w
        .create_joint(JointDesc3d::revolute(
            a,
            b,
            JointFrame3d::default(),
            None,
            None,
        ))
        .unwrap();
    w.set_body_sleeping(a, true).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = digest(&w);
    let original = *w.joint_desc(j).unwrap();
    assert!(w.set_body_damping(a, -1., 0.).is_err());
    assert!(w.set_body_gravity_scale(a, f32::NAN).is_err());
    assert!(
        w.set_joint_drive(
            j,
            Some(JointDrive3d {
                speed: 0.,
                max_effort: -1.
            })
        )
        .is_err()
    );
    assert_eq!(digest(&w), before);
    w.set_joint_drive(
        j,
        Some(JointDrive3d {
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
    w.set_body_mass_properties(
        a,
        2.,
        Vec3::ZERO,
        foundation::math::SymMat3::from_diagonal(Vec3::splat(2.)),
    )
    .unwrap();
    w.apply_impulse_at_point(a, Vec3::Y * 2., Vec3::X).unwrap();
    assert_eq!(w.body_velocity(a).unwrap(), (Vec3::Y, Vec3::Z));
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
    let mut w = World3d::new();
    let mut cfg = *w.config();
    cfg.simd_mode = mode;
    cfg.enable_determinism_log = true;
    cfg.min_parallel_color_constraints = 1;
    w.set_config(cfg).unwrap();
    let scheduler = ScopedThreadScheduler::new(workers);
    for i in 0..10 {
        let p = Vec3::X * (i as f32 * 2.);
        let a = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
        let b = w
            .create_body(BodyDesc3d::static_at(p - Vec3::Y * 0.95))
            .unwrap();
        for id in [a, b] {
            w.attach_shape(id, ShapeDesc3d::new(sphere())).unwrap();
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
    let mut w = World3d::new();
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.attach_shape(id, ShapeDesc3d::new(sphere())).unwrap();
    let b = w.create_body(BodyDesc3d::static_at(Vec3::X)).unwrap();
    w.ignore_body_pair(id, b).unwrap();
    let mut snapshot = World3dSnapshot::default();
    let mut run = || {
        w.capture_snapshot(&mut snapshot);
        w.step(DT).unwrap();
        assert!(w.cast_ray(ray(), QueryFilter3d::ALL).unwrap().is_some());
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
    debug_draw_stats_and_diff_3d();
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
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let mut desc = BodyDesc3d::dynamic_at(Vec3::ZERO);
    desc.user_data = 99;
    let a = w.create_body(desc).unwrap();
    w.attach_shape(a, ShapeDesc3d::new(sphere())).unwrap();
    let k = w
        .create_body(BodyDesc3d::kinematic_at(Vec3::X * 5.))
        .unwrap();
    w.set_kinematic_target(k, Vec3::X * 6., Quat::IDENTITY)
        .unwrap();
    let b = w.create_body(BodyDesc3d::static_at(Vec3::X * 2.)).unwrap();
    w.attach_shape(b, ShapeDesc3d::new(sphere())).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = digest(&w);
    assert!(w.shift_origin(Vec3::splat(f32::NAN)).is_err());
    assert_eq!(digest(&w), before);
    w.shift_origin(Vec3::X * 2.).unwrap();
    assert!(w.query_view().is_ok());
    assert_eq!(
        w.cast_ray(ray(), QueryFilter3d::ALL)
            .unwrap()
            .unwrap()
            .body_id,
        b
    );
    w.step(DT).unwrap();
    assert_eq!(w.body_transform(k).unwrap().p, Vec3::X * 4.);
    assert_eq!(w.moved_bodies().len(), 1);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), before);
    assert!(w.moved_bodies().is_empty());
    assert_eq!(
        w.cast_ray(ray(), QueryFilter3d::ALL)
            .unwrap()
            .unwrap()
            .body_id,
        a
    );
    w.set_body_transform(a, Vec3::Y, Quat::IDENTITY).unwrap();
    w.set_body_velocity(a, Vec3::Z, Vec3::X).unwrap();
    w.step(DT).unwrap();
    let mut out = vec![];
    w.copy_moved_bodies_into(&mut out);
    assert_eq!(w.moved_bodies(), out);
    let m = out.iter().find(|m| m.body_id == a).unwrap();
    assert!(m.teleported);
    assert_eq!(m.user_data, 99);
    assert_eq!(m.prev_pose.p, Vec3::ZERO);
    assert_eq!(BodyPose3d::from(Transform3::from(m.pose)), m.pose);
    w.set_body_sleeping(a, true).unwrap();
    w.step(DT).unwrap();
    assert!(
        w.moved_bodies()
            .iter()
            .any(|m| m.body_id == a && m.went_to_sleep)
    );
    w.step(DT).unwrap();
    assert!(w.moved_bodies().is_empty());
    w.set_body_sleeping(a, false).unwrap();
    w.step(DT).unwrap();
    assert!(w.moved_bodies()[0].woke_up);
    #[cfg(feature = "f64-world")]
    large_world();
    #[cfg(feature = "articulation")]
    mixed();
}
#[cfg(feature = "f64-world")]
fn large_world() {
    let mut w = World3dF64::new();
    let o = DVec3::new(1e10, 0., 0.);
    let p = o.offset(Vec3::X * 0.25);
    let mut desc = BodyDesc3d::dynamic_at(p);
    desc.start_asleep = true;
    let id = w.create_body(desc).unwrap();
    w.attach_shape(id, ShapeDesc3d::new(sphere())).unwrap();
    let mut sink = Sink::default();
    w.debug_draw_relative_to(o, DebugDrawFlags::ALL, &mut sink);
    assert_eq!(sink.points, [Vec3::X * 0.25]);
    let mut snap = World3dF64Snapshot::default();
    w.capture_snapshot(&mut snap);
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    w.shift_origin(o).unwrap();
    assert_eq!(w.body_transform(id).unwrap().p, DVec3::new(0.25, 0., 0.));
    assert_eq!(w.is_body_awake(id), Some(false));
    assert!(
        w.cast_ray(ray(), QueryFilter3d::ALL)
            .unwrap()
            .unwrap()
            .started_inside
    );
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    assert_eq!(w.body_transform(id).unwrap().p, p);
    assert!(
        w.cast_ray_f64(o, Vec3::X, 1., QueryFilter3d::ALL)
            .unwrap()
            .is_some()
    );
}
#[cfg(feature = "articulation")]
fn mixed() {
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::static_at(Vec3::X * 4.)).unwrap();
    w.attach_shape(a, ShapeDesc3d::new(sphere())).unwrap();
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::splat(1.))),
        Transform3 {
            p: Vec3::X * 2.,
            q: Quat::IDENTITY,
        },
    )
    .unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    let before = w.sync_queries().unwrap().epoch;
    w.attach_articulation_shape(link, ShapeDesc3d::new(sphere()))
        .unwrap();
    assert!(w.query_view().is_err());
    assert!(w.sync_queries().unwrap().epoch > before);
    let hit = w
        .cast_ray_all_targets(ray(), QueryFilter3d::ALL)
        .unwrap()
        .unwrap();
    assert_eq!(hit.target, QueryTarget3d::ArticulationLink(link));
    let h = w
        .cast_shape_all_targets(
            &sphere(),
            Transform3::default(),
            Vec3::X * 6.,
            QueryFilter3d::ALL,
        )
        .unwrap()
        .unwrap();
    assert_eq!(h.target, hit.target);
    assert_eq!(
        w.cast_ray_all_targets(
            ray(),
            QueryFilter3d {
                exclude_shape: Some(hit.shape_id),
                ..QueryFilter3d::ALL
            }
        )
        .unwrap()
        .unwrap()
        .target,
        QueryTarget3d::RigidBody(a)
    );
    w.set_body_transform(a, Vec3::X * 2., Quat::IDENTITY)
        .unwrap();
    w.sync_queries().unwrap();
    assert_eq!(
        w.cast_ray_all_targets(ray(), QueryFilter3d::ALL)
            .unwrap()
            .unwrap()
            .target,
        QueryTarget3d::RigidBody(a)
    );
    let before = w.query_view().unwrap().epoch;
    w.destroy_articulation(id).unwrap();
    assert!(w.query_view().is_err());
    assert!(w.sync_queries().unwrap().epoch > before);
}

#[derive(Default)]
struct CountSink3d {
    lines: usize,
    points: usize,
    first_line_color: Option<u32>,
    max_x: f32,
}

impl CountSink3d {
    fn new() -> Self {
        Self {
            max_x: f32::NEG_INFINITY,
            ..Default::default()
        }
    }
}

impl DebugDraw3d for CountSink3d {
    fn line(&mut self, a: Vec3, b: Vec3, color: u32) {
        assert!(a.is_finite() && b.is_finite());
        self.lines += 1;
        if self.first_line_color.is_none() {
            self.first_line_color = Some(color);
        }
        for p in [a, b] {
            if p.x > self.max_x {
                self.max_x = p.x;
            }
        }
    }
    fn point(&mut self, p: Vec3, size: f32, _: u32) {
        assert!(p.is_finite() && size.is_finite());
        self.points += 1;
    }
}

fn debug_draw_stats_and_diff_3d() {
    let mut w = World3d::new();
    let floor = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(20.0, 0.5, 20.0)).unwrap(),
        )),
    )
    .unwrap();
    let mut sensor_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap()));
    sensor_desc.is_sensor = true;
    w.attach_shape(floor, sensor_desc).unwrap();

    let kin = w
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(-5.0, 2.0, 0.0)))
        .unwrap();
    w.attach_shape(
        kin,
        ShapeDesc3d::new(Shape3d::Capsule(
            Capsule3d::try_from_segment(Vec3::new(0.0, -0.3, 0.0), Vec3::new(0.0, 0.3, 0.0), 0.2)
                .unwrap(),
        )),
    )
    .unwrap();
    w.set_body_velocity(kin, Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO)
        .unwrap();

    // Awake island 1: resting box + swing-twist linked cylinder
    let dyn_a = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.48, 0.0)))
        .unwrap();
    w.attach_shape(
        dyn_a,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
    )
    .unwrap();
    let dyn_b = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.0, 0.98, 0.0)))
        .unwrap();
    w.attach_shape(
        dyn_b,
        ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.4, 0.3).unwrap())),
    )
    .unwrap();
    let j_st = w
        .create_joint(JointDesc3d::new(
            dyn_a,
            dyn_b,
            JointFrame3d {
                local_anchor_a: Vec3::new(0.5, 0.5, 0.0),
                local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
                ..Default::default()
            },
            JointKind3d::SwingTwist(SwingTwistJoint3d::new(0.6, 0.4, -0.5, 0.5)),
        ))
        .unwrap();
    let mut rev_desc = JointDesc3d::revolute(
        floor,
        dyn_a,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.0, 0.98, 0.0),
            local_anchor_b: Vec3::ZERO,
            ..Default::default()
        },
        Some((-0.4, 0.4)),
        None,
    );
    rev_desc.collide_connected = true;
    let j_rev = w.create_joint(rev_desc).unwrap();

    // Awake island 2: far dynamic sphere (also verifies bounds culling)
    let dyn_far = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(100.0, 2.0, 0.0)))
        .unwrap();
    w.attach_shape(dyn_far, ShapeDesc3d::new(sphere())).unwrap();
    w.set_body_velocity(dyn_far, Vec3::new(0.0, -2.0, 0.0), Vec3::ZERO)
        .unwrap();

    // Sleeping dynamic body
    let mut sleep_desc = BodyDesc3d::dynamic_at(Vec3::new(-10.0, 4.0, 0.0));
    sleep_desc.start_asleep = true;
    let sleeper = w.create_body(sleep_desc).unwrap();
    w.attach_shape(sleeper, ShapeDesc3d::new(sphere())).unwrap();

    // Disabled body
    let disabled = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(10.0, 4.0, 0.0)))
        .unwrap();
    w.attach_shape(disabled, ShapeDesc3d::new(sphere()))
        .unwrap();
    w.set_body_enabled(disabled, false).unwrap();

    #[cfg(feature = "articulation")]
    {
        let mut tree = ArticulationTree::new(
            Base::Fixed,
            Transform3 {
                p: Vec3::new(0.0, 3.0, 3.0),
                q: Quat::IDENTITY,
            },
        )
        .unwrap();
        tree.add_link(
            0,
            Transform3 {
                p: Vec3::new(0.0, -0.5, 0.0),
                q: Quat::IDENTITY,
            },
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.1)),
            ArticulationJoint::Revolute {
                axis: Vec3::X,
                limits: Some((-1.0, 1.0)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
        let art_id = w.create_articulation(tree).unwrap();
        let link = w.articulation_link(art_id, 1).unwrap();
        w.attach_articulation_shape(link, ShapeDesc3d::new(sphere()))
            .unwrap();
    }

    for _ in 0..4 {
        w.step(DT).unwrap();
    }

    // Verify WorldStats3d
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
    assert_eq!(stats.joint_count, 2);
    #[cfg(feature = "articulation")]
    assert_eq!(stats.articulation_count, 1);
    assert!(stats.contact_pair_count >= 1);
    assert!(stats.contact_point_count >= 1);
    assert_eq!(stats.awake_island_count, 2);
    assert_eq!(stats.sleeping_island_count, 1);
    assert!(stats.broadphase_node_count >= 1);
    assert_eq!(stats.static_chunk_count, 0);

    // Verify DebugColorMode distinct colors
    let sample_color = |world: &World3d, center: Vec3, mode: DebugColorMode| -> u32 {
        let mut s = CountSink3d::new();
        let clip = Aabb3::new(center - Vec3::splat(0.15), center + Vec3::splat(0.15));
        world.debug_draw_relative_to_in_bounds(
            Vec3::ZERO,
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
    let c_static = sample_color(&w, Vec3::new(0.0, -0.5, 0.0), DebugColorMode::MotionType);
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

    let c_box = sample_color(&w, Vec3::new(0.0, -0.5, 0.0), DebugColorMode::ShapeType);
    let c_cap = sample_color(
        &w,
        w.body_transform(kin).unwrap().p,
        DebugColorMode::ShapeType,
    );
    let c_cyl = sample_color(
        &w,
        w.body_transform(dyn_b).unwrap().p,
        DebugColorMode::ShapeType,
    );
    let c_sph = sample_color(
        &w,
        w.body_transform(dyn_far).unwrap().p,
        DebugColorMode::ShapeType,
    );
    assert_ne!(c_box, c_cap);
    assert_ne!(c_box, c_cyl);
    assert_ne!(c_cyl, c_sph);

    // Bounds culling excludes dyn_far at x = 100
    let mut near_sink = CountSink3d::new();
    w.debug_draw_relative_to_in_bounds(
        Vec3::ZERO,
        Some(Aabb3::new(
            Vec3::new(-2.0, -2.0, -2.0),
            Vec3::new(3.0, 3.0, 3.0),
        )),
        DebugDrawFlags {
            bodies: true,
            ..Default::default()
        },
        &mut near_sink,
    );
    assert!(near_sink.lines > 0 && near_sink.max_x < 50.0);

    // All new layers emit finite geometry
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
        #[cfg(feature = "articulation")]
        DebugDrawFlags {
            articulations: true,
            ..Default::default()
        },
    ] {
        let mut s = CountSink3d::new();
        w.debug_draw(layer_flags, &mut s);
        assert!(s.lines > 0, "expected lines for {layer_flags:?}");
    }

    // Offline diff_world_state_3d: identical worlds => None, 1-ULP diffs => exact field & bits.
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut w2 = World3d::new();
    w2.restore_snapshot(&snap).unwrap();
    assert_eq!(diff_world_state_3d(&w, &w2), None);

    // 1-ULP position diff
    let pose = w2.body_transform(dyn_far).unwrap();
    let x_bits = pose.p.x.to_bits();
    let mut p_ulp = pose.p;
    p_ulp.x = f32::from_bits(x_bits + 1);
    w2.set_body_transform(dyn_far, p_ulp, pose.q).unwrap();
    assert_eq!(
        diff_world_state_3d(&w, &w2),
        Some(WorldStateDiff3d::BodyPosition {
            id: dyn_far,
            field: "position.x",
            a: pose.p,
            b: p_ulp,
            a_bits: u64::from(x_bits),
            b_bits: u64::from(x_bits + 1),
        })
    );

    // 1-ULP velocity diff
    w2.restore_snapshot(&snap).unwrap();
    let (mut v, ang) = w2.body_velocity(dyn_far).unwrap();
    let vy_bits = v.y.to_bits();
    v.y = f32::from_bits(vy_bits + 1);
    w2.set_body_velocity(dyn_far, v, ang).unwrap();
    assert_eq!(
        diff_world_state_3d(&w, &w2),
        Some(WorldStateDiff3d::BodyField {
            id: dyn_far,
            field: "linear_velocity.y",
            a_bits: u64::from(vy_bits),
            b_bits: u64::from(vy_bits + 1),
        })
    );

    // Sleep state diff
    w2.restore_snapshot(&snap).unwrap();
    w2.set_body_sleeping(sleeper, false).unwrap();
    assert!(matches!(
        diff_world_state_3d(&w, &w2),
        Some(WorldStateDiff3d::BodyField {
            id,
            field: "set_index",
            ..
        }) if id == sleeper
    ));

    // Joint parameter diff
    w2.restore_snapshot(&snap).unwrap();
    let mut jd = *w2.joint_desc(j_st).unwrap();
    let hz_before = jd.hertz.to_bits();
    jd.hertz = 9.0;
    w2.set_joint_parameters(j_st, jd).unwrap();
    assert_eq!(
        diff_world_state_3d(&w, &w2),
        Some(WorldStateDiff3d::JointField {
            id: j_st,
            field: "hertz",
            a_bits: u64::from(hz_before),
            b_bits: u64::from(9.0_f32.to_bits()),
        })
    );
    let _ = j_rev;

    // Zero-allocation verification for debug_draw, stats, and diff_world_state_3d
    w2.restore_snapshot(&snap).unwrap();
    let mut zero_sink = CountSink3d::new();
    let before_alloc = crate::ALLOC.counts();
    w.debug_draw_relative_to_in_bounds(Vec3::ZERO, None, DebugDrawFlags::ALL, &mut zero_sink);
    w.debug_draw_relative_to_in_bounds(
        Vec3::ZERO,
        Some(Aabb3::new(Vec3::splat(-5.0), Vec3::splat(5.0))),
        DebugDrawFlags::ALL,
        &mut zero_sink,
    );
    let _ = w.stats();
    let _ = diff_world_state_3d(&w, &w2);
    assert_eq!(crate::ALLOC.counts(), before_alloc);

    // f64 1-ULP position diff at 100 km
    #[cfg(feature = "f64-world")]
    {
        let origin = DVec3::new(100_000.0, 0.0, -100_000.0);
        let mut wa = World3dF64::new();
        let id = wa.create_body(BodyDesc3d::dynamic_at(origin)).unwrap();
        let mut s64 = World3dF64Snapshot::default();
        wa.capture_snapshot(&mut s64);
        let mut wb = World3dF64::new();
        wb.restore_snapshot(&s64).unwrap();
        assert_eq!(diff_world_state_3d(&wa, &wb), None);
        let mut p_next = origin;
        let bits = origin.x.to_bits();
        p_next.x = f64::from_bits(bits + 1);
        wb.set_body_transform(id, p_next, Quat::IDENTITY).unwrap();
        assert_eq!(
            diff_world_state_3d(&wa, &wb),
            Some(WorldStateDiff3d::BodyPosition {
                id,
                field: "position.x",
                a: origin,
                b: p_next,
                a_bits: bits,
                b_bits: bits + 1,
            })
        );
    }
}

#[test]
fn debug_draw_solid_shapes_outward_winding_and_modes_3d() {
    crate::measure();
    #[derive(Default)]
    struct TriSink3d {
        lines: usize,
        points: usize,
        tris: Vec<(Vec3, Vec3, Vec3, u32)>,
    }
    impl DebugDraw3d for TriSink3d {
        fn line(&mut self, a: Vec3, b: Vec3, _: u32) {
            assert!(a.is_finite() && b.is_finite());
            self.lines += 1;
        }
        fn point(&mut self, p: Vec3, _: f32, _: u32) {
            assert!(p.is_finite());
            self.points += 1;
        }
        fn triangle(&mut self, a: Vec3, b: Vec3, c: Vec3, color: u32) {
            assert!(a.is_finite() && b.is_finite() && c.is_finite());
            self.tris.push((a, b, c, color));
        }
    }

    let hull = std::sync::Arc::new(
        ConvexHull3d::try_from_points(
            &[
                Vec3::new(-0.5, -0.5, -0.5),
                Vec3::new(0.5, -0.5, -0.5),
                Vec3::new(0.0, -0.5, 0.6),
                Vec3::new(0.0, 0.6, 0.0),
            ],
            0.0,
        )
        .unwrap(),
    );
    let scaled_box = std::sync::Arc::new(
        ScaledShape3d::try_new(
            Shape3d::Box(Box3d::try_new(Vec3::new(0.4, 0.5, 0.6)).unwrap()),
            Vec3::new(-1.0, 1.2, 0.8),
        )
        .unwrap(),
    );
    let voxel = std::sync::Arc::new(
        VoxelGrid3d::try_new([1, 1, 1], Vec3::splat(0.8), vec![1u8], None).unwrap(),
    );

    let closed_cases: Vec<(&str, Shape3d, Vec3)> = vec![
        (
            "box",
            Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 0.4, 0.3)).unwrap()),
            Vec3::ZERO,
        ),
        (
            "sphere",
            Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()),
            Vec3::ZERO,
        ),
        (
            "cylinder",
            Shape3d::Cylinder(Cylinder3d::try_new(0.4, 0.6).unwrap()),
            Vec3::ZERO,
        ),
        (
            "capsule",
            Shape3d::Capsule(
                Capsule3d::try_from_segment(
                    Vec3::new(0.0, -0.5, 0.0),
                    Vec3::new(0.0, 0.5, 0.0),
                    0.3,
                )
                .unwrap(),
            ),
            Vec3::ZERO,
        ),
        (
            "tapered_capsule",
            Shape3d::TaperedCapsule(
                TaperedCapsule3d::try_new(
                    Vec3::new(0.0, -0.5, 0.0),
                    Vec3::new(0.0, 0.5, 0.0),
                    0.4,
                    0.2,
                )
                .unwrap(),
            ),
            Vec3::ZERO,
        ),
        ("hull", Shape3d::ConvexHull(hull), Vec3::ZERO),
        ("scaled_box", Shape3d::Scaled(scaled_box), Vec3::ZERO),
        ("voxel", Shape3d::Voxels(voxel), Vec3::splat(0.4)),
    ];

    for (label, shape, local_center) in closed_cases {
        let mut w = World3d::new();
        let mut desc = BodyDesc3d::static_at(Vec3::new(1.5, 2.0, -0.5));
        desc.rotation = Quat::from_axis_angle(Vec3::new(0.3, 0.8, -0.5).normalize_or_zero(), 0.7);
        let id = w.create_body(desc).unwrap();
        w.attach_shape(id, ShapeDesc3d::new(shape)).unwrap();
        let tf = w.body_transform(id).unwrap();
        let center = tf.p + tf.q.rotate(local_center);

        let mut wire = TriSink3d::default();
        w.debug_draw(
            DebugDrawFlags {
                bodies: true,
                shape_mode: DebugShapeMode::Wireframe,
                ..Default::default()
            },
            &mut wire,
        );
        assert!(
            wire.lines > 0 && wire.tris.is_empty(),
            "{label}: wireframe mismatch"
        );

        let mut solid = TriSink3d::default();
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
            "{label}: Solid mode must omit shape wireframes"
        );
        assert_eq!(solid.points, 0, "{label}: Solid mode must omit origin dots");
        assert!(
            !solid.tris.is_empty(),
            "{label}: Solid mode emitted 0 triangles"
        );
        for (a, b, c, _) in &solid.tris {
            let n = (*b - *a).cross(*c - *a);
            let area2 = n.length();
            assert!(
                area2 > 1e-6,
                "{label}: degenerate triangle a={a:?} b={b:?} c={c:?}"
            );
            let centroid = (*a + *b + *c) * (1.0 / 3.0);
            let outward = n.dot(centroid - center);
            assert!(
                outward > 0.0,
                "{label}: inward-facing triangle! outward={outward} a={a:?} b={b:?} c={c:?}"
            );
        }

        let mut both = TriSink3d::default();
        w.debug_draw(
            DebugDrawFlags {
                bodies: true,
                shape_mode: DebugShapeMode::SolidWithWireframe,
                ..Default::default()
            },
            &mut both,
        );
        assert_eq!(
            both.lines, wire.lines,
            "{label}: SolidWithWireframe lines mismatch"
        );
        assert_eq!(
            both.tris.len(),
            solid.tris.len(),
            "{label}: SolidWithWireframe tris mismatch"
        );
    }

    // HalfSpace emits outward-facing disk + normal line in Solid mode
    let mut wh = World3d::new();
    let hb = wh.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    wh.attach_shape(
        hb,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
        )),
    )
    .unwrap();
    let mut hs = TriSink3d::default();
    wh.debug_draw(
        DebugDrawFlags {
            bodies: true,
            shape_mode: DebugShapeMode::Solid,
            ..Default::default()
        },
        &mut hs,
    );
    assert_eq!(hs.tris.len(), 16);
    assert_eq!(hs.lines, 1);
    for (a, b, c, _) in &hs.tris {
        assert!((*b - *a).cross(*c - *a).y > 0.0);
    }
}

#[test]
fn ray_skips_sixteen_borrowed_bodies_without_allocating() {
    crate::measure();
    let mut w = World3d::new();
    let ids: [BodyId; 17] = ::core::array::from_fn(|i| {
        let id = w
            .create_body(BodyDesc3d::static_at(Vec3::X * (i as f32 * 2.)))
            .unwrap();
        w.attach_shape(id, ShapeDesc3d::new(sphere())).unwrap();
        id
    });
    w.sync_queries().unwrap();
    let ray = Ray3d {
        max_t: 40.,
        ..ray()
    };
    let filter = QueryFilter3d::ALL.exclude_bodies(&ids[..16]);
    let cast = |f: QueryFilter3d<'_>| w.cast_ray(ray, f).unwrap();
    assert_eq!(cast(filter).unwrap().body_id, ids[16]);
    let before = crate::ALLOC.counts();
    for n in [0, 5, 15, 16] {
        assert_eq!(
            cast(filter.exclude_bodies(&ids[..n])).unwrap().body_id,
            ids[n]
        );
    }
    assert!(
        cast(QueryFilter3d {
            exclude_body: Some(ids[16]),
            ..filter
        })
        .is_none()
    );
    assert_eq!(crate::ALLOC.counts(), before);
}

#[cfg(feature = "articulation")]
#[test]
fn read_only_dynamics_match_tree_and_reuse_ik_storage() {
    crate::measure();
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    for i in 0..2 {
        tree.add_link(
            i,
            Transform3 {
                p: Vec3::X,
                q: Quat::IDENTITY,
            },
            LinkBody::from_diagonal(1., Vec3::X * 0.5, Vec3::ONE),
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState {
                position: 0.3,
                velocity: Vec3::X,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let mut w = World3d::new();
    let id = w
        .create_articulation_at(tree.clone(), Vec3::Z * 100.)
        .unwrap();
    let link = w.articulation_link(id, 2).unwrap();
    let before = digest(&w);
    let mut g = [0.; 2];
    let mut c = [0.; 2];
    tree.compute_generalized_gravity_force(w.gravity(), &mut g)
        .unwrap();
    tree.compute_coriolis_and_centrifugal_force(&mut c).unwrap();
    assert_ne!(g, [0.; 2]);
    assert_ne!(c, [0.; 2]);
    let target = IkTarget3d::position(2, Vec3::X, Vec3::new(2., 1., 0.));
    let expected = tree
        .solve_ik_target(target, IkSettings3d::default(), None)
        .unwrap();
    assert!(expected.converged);
    let settings = IkSettings3d {
        apply_to_tree: false,
        ..Default::default()
    };
    let mut scratch = ArticulationPredictScratch::default();
    let mut poses = [Transform3::IDENTITY; 3];
    assert!(
        w.articulation_generalized_gravity_force(id, Vec3::Y, &mut [0.])
            .is_err()
    );
    assert!(
        w.articulation_coriolis_and_centrifugal_force(id, &mut [])
            .is_err()
    );
    assert!(
        w.articulation_solve_ik(id, target, settings, &mut scratch, &mut poses[..2])
            .is_err()
    );
    let mut query = || {
        assert_eq!(w.articulation_dof_count(id), Ok(2));
        assert_eq!(w.articulation_link_dof_range(link), Ok((1, 1)));
        let mut tau = [0.; 2];
        w.articulation_generalized_gravity_force(id, w.gravity(), &mut tau)
            .unwrap();
        assert_eq!(tau, g);
        w.articulation_coriolis_and_centrifugal_force(id, &mut tau)
            .unwrap();
        assert_eq!(tau, c);
        assert_eq!(
            w.articulation_solve_ik(id, target, settings, &mut scratch, &mut poses)
                .unwrap(),
            expected
        );
        for (i, pose) in poses.iter().enumerate() {
            assert_eq!(*pose, tree.link_world_pose(i).unwrap());
        }
    };
    query();
    let allocations = crate::ALLOC.counts();
    for _ in 0..16 {
        query();
    }
    assert_eq!(crate::ALLOC.counts(), allocations);
    assert_eq!(digest(&w), before);
}
