//! One test process keeps the global allocation counter independent of other test threads.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]
use baryx_2d::{
    core::{disjoint::CountingSystem, scheduler::ScopedThreadScheduler},
    foundation::simd::SimdMode,
    prelude::*,
};
#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();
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
    w.canonical_digest(DigestMode::ExactInternal).unwrap()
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
    w.sync_queries();
    let cast = |f: QueryFilter2d| w.cast_ray(ray(), f);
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
            exclude_sensors: true,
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
    assert_eq!(
        cast(all.exclude_bodies(&ids[..2]).unwrap())
            .unwrap()
            .body_id,
        ids[2]
    );
    assert!(all.exclude_bodies(&[ids[0]; 5]).is_err());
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
    w.step_default(DT).unwrap();
    assert!(w.events().contacts.is_empty());
    w.remove_ignored_body_pair(b, a).unwrap();
    w.step_default(DT).unwrap();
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
    w.try_restore_snapshot(&snap).unwrap();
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
    w.step_default(DT).unwrap();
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
    w.step_default(DT).unwrap();
    assert_ne!(digest(&w), before);
    w.try_restore_snapshot(&snap).unwrap();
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
    w.step(DT, &scheduler).unwrap();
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
        w.step_default(DT).unwrap();
        assert!(w.cast_ray(ray(), QueryFilter2d::ALL).is_some());
        w.try_restore_snapshot(&snapshot).unwrap();
    };
    for _ in 0..8 {
        run();
    }
    let before = COUNTER.counts();
    for _ in 0..16 {
        run();
    }
    assert_eq!(COUNTER.counts(), before);
}
#[test]
fn host_contracts() {
    filtered_queries();
    contacts_and_rollback();
    properties_and_joints();
    dimension_specific();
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
    assert!(w.cast_ray(ray(), QueryFilter2d::ALL).is_none());
    w.step_default(DT).unwrap();
    assert_eq!(w.body_transform(id).unwrap().p, Vec2::ZERO);
    w.set_body_enabled(id, true).unwrap();
    w.step_default(DT).unwrap();
    assert!(w.body_transform(id).unwrap().p.y < 0.);
    w.set_body_type(id, BodyType::Static).unwrap();
    assert_eq!(w.awake_dynamic_body_count(), 0);
    w.try_restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), hash);
    assert_eq!(w.is_body_enabled(id), Some(false));
    assert_eq!(w.body_type(id), Some(BodyType::Dynamic));
    assert!(w.cast_ray(ray(), QueryFilter2d::ALL).is_none());
}

#[test]
fn static_floor_then_start_asleep_stays_asleep() {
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
    w.step_default(DT).unwrap();
    assert_eq!(w.is_body_awake(sleeper), Some(false));
    assert_eq!(w.awake_dynamic_body_count(), 0);
    w.try_restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), d0);
    w.step_default(DT).unwrap();
    assert_eq!(w.is_body_awake(sleeper), Some(false));
}
