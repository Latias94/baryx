use super::*;
use baryx_core::scheduler::InlineScheduler;
use baryx_geom2d::Circle2d;

// Exercise the real creation paths without allocating u32::MAX slots or exposing
// the foundation pool's private high-water mark. All other operations delegate.
#[derive(Clone, Debug, Default)]
pub(super) struct TestPool {
    pool: baryx_foundation::id::IdPool,
    exhausted: bool,
}

impl core::ops::Deref for TestPool {
    type Target = baryx_foundation::id::IdPool;
    fn deref(&self) -> &Self::Target {
        &self.pool
    }
}

impl core::ops::DerefMut for TestPool {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.pool
    }
}

impl TestPool {
    pub(super) fn new() -> Self {
        Self::default()
    }
    pub(super) fn try_alloc(&mut self) -> Result<(u32, u32), PhysicsError> {
        if self.exhausted {
            Err(PhysicsError::CapacityExceeded)
        } else {
            self.pool.try_alloc()
        }
    }
}

fn circle() -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()))
}

#[test]
fn exhausted_pools_preserve_slot_zero_and_all_existing_state() {
    let mut w = World2d::new();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    let b = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    w.attach_shape(a, circle()).unwrap();
    w.create_joint(JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.0))
        .unwrap();
    let before = w.canonical_digest(DigestMode::ExactInternal).unwrap();
    w.body_ids.exhausted = true;
    w.shape_ids.exhausted = true;
    w.joint_ids.exhausted = true;
    assert_eq!(
        w.create_body(BodyDesc2d::default()),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        w.attach_shape(a, circle()),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        w.create_joint(JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO)),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        before,
        w.canonical_digest(DigestMode::ExactInternal).unwrap()
    );
}

#[test]
fn kinematic_input_and_damping_are_canonical_before_stepping() {
    let mut w = World2d::new();
    let b = w
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::new(-0.0, -1e-30),
            angular_velocity: 1e-30,
            linear_damping: -0.0,
            angular_damping: 1e-30,
            ..BodyDesc2d::kinematic_at(Vec2::ZERO)
        })
        .unwrap();
    for value in [w.bodies[0].linear_damping, w.bodies[0].angular_damping] {
        assert_eq!(value.to_bits(), 0);
    }
    for _ in 0..2 {
        let (v, omega) = w.body_velocity(b).unwrap();
        assert_eq!((v.x.to_bits(), v.y.to_bits(), omega.to_bits()), (0, 0, 0));
        w.set_body_velocity(b, Vec2::new(1e-30, -0.0), -0.0)
            .unwrap();
    }
    w.step(1.0, &InlineScheduler).unwrap();
    assert!(w.moved_bodies().is_empty());
}

#[test]
fn stage_digest_covers_normal_feature_velocity_and_event_payloads() {
    let mut w = World2d::with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_determinism_log: true,
            ..Default::default()
        },
    );
    for desc in [
        BodyDesc2d::static_at(Vec2::ZERO),
        BodyDesc2d::dynamic_at(Vec2::X),
    ] {
        let id = w.create_body(desc).unwrap();
        w.attach_shape(id, circle()).unwrap();
    }
    w.step(1.0 / 60.0, &InlineScheduler).unwrap();
    fn digest(w: &mut World2d, stage: DeterminismStage) -> [u8; 32] {
        w.last_log.clear();
        w.record_stage_digest(w.step_index, stage);
        w.last_log.entries()[0].digest
    }
    let narrow = DeterminismStage::NarrowPhaseManifolds;
    let before = digest(&mut w, narrow);
    w.contacts[0].manifold.normal = Vec2::Y;
    let changed = digest(&mut w, narrow);
    assert_ne!(changed, before);
    w.contacts[0].manifold.points[0].feature_id.0 ^= 1;
    assert_ne!(digest(&mut w, narrow), changed);
    let post = DeterminismStage::PostIntegration;
    let before = digest(&mut w, post);
    w.bodies[1].ang_vel = 1.0;
    assert_ne!(digest(&mut w, post), before);
    let events = DeterminismStage::PostSleepAndEvents;
    let before = digest(&mut w, events);
    w.events.contacts[0].kind = ContactEventKind::End;
    assert_ne!(digest(&mut w, events), before);
    let mut last = before;
    for normal_impulse in [1.0, 2.0] {
        w.events.contacts[0].kind = ContactEventKind::Hit {
            normal_impulse,
            approach_speed: 3.0,
        };
        let next = digest(&mut w, events);
        assert_ne!(next, last);
        last = next;
    }
}

#[test]
fn teleport_into_distance_interval_clears_cached_negative_impulse() {
    let mut world = World2d::with_config(Vec2::ZERO, SolverConfig::default());
    let a = world
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    let b = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::X * 2.1))
        .unwrap();
    let mut desc = JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.5);
    if let JointKind2d::Distance {
        min_length,
        max_length,
        ..
    } = &mut desc.kind
    {
        *min_length = 1.0;
        *max_length = 2.0;
    }
    let id = world.create_joint(desc).unwrap();
    world.joints[id.index as usize].linear_impulse.x = -1.0;
    let released = Transform2 {
        p: Vec2::X * 1.5,
        q: Rot2::IDENTITY,
    };
    world.set_body_transform(b, released).unwrap();
    world.set_body_velocity(b, Vec2::ZERO, 0.0).unwrap();
    world.step(1.0 / 60.0, &InlineScheduler).unwrap();
    assert_eq!(world.body_transform(b), Some(released));
    assert_eq!(world.body_velocity(b), Some((Vec2::ZERO, 0.0)));
    assert_eq!(world.joints[id.index as usize].linear_impulse, Vec2::ZERO);
}

#[test]
fn parked_contacts_and_dense_indices_survive_replay_and_slot_reuse() {
    let mut world = World2d::with_config(
        Vec2::ZERO,
        SolverConfig {
            sleep_time_threshold: 0.,
            enable_determinism_log: true,
            ..Default::default()
        },
    );
    let mut ids = Vec::new();
    for i in 0..64 {
        let body = world
            .create_body(BodyDesc2d::dynamic_at(Vec2::X * i as f32))
            .unwrap();
        world.attach_shape(body, circle()).unwrap();
        ids.push(body);
    }
    let awake = world
        .create_body(BodyDesc2d {
            enable_sleep: false,
            ..BodyDesc2d::dynamic_at(Vec2::Y * 5.)
        })
        .unwrap();
    world.attach_shape(awake, circle()).unwrap();
    let step = |w: &mut World2d| w.step(1. / 60., &InlineScheduler).unwrap();
    step(&mut world);
    step(&mut world);
    assert_eq!(world.sleeping_bvh.leaf_count(), 64);
    assert_eq!(world.awake_bvh.leaf_count(), 1);
    assert_eq!(world.active, [awake.index as usize]);
    assert_eq!(world.graph.body_color_masks().len(), 1);
    assert_eq!(world.sleeping_contacts.len(), 63);
    assert!(world.contacts.is_empty() && world.candidate_pairs.is_empty());
    assert!(world.events.contacts.is_empty());
    let mut snap = World2dSnapshot::default();
    world.capture_snapshot(&mut snap);
    let replay = |w: &mut World2d| {
        w.apply_impulse(ids[32], Vec2::Y).unwrap();
        w.sync_queries();
        step(w);
        assert_eq!(w.awake_dynamic_body_count(), 65);
        assert_eq!(w.contacts.len(), 63);
        assert!(w.events.contacts.is_empty());
        w.canonical_digest(DigestMode::ExactInternal).unwrap()
    };
    let expected = replay(&mut world);
    world.restore_snapshot(&snap);
    assert_eq!(replay(&mut world), expected);
    world.restore_snapshot(&snap);
    world.destroy_body(ids[32]).unwrap();
    let replacement = world
        .create_body(BodyDesc2d::static_at(Vec2::Y * 3.))
        .unwrap();
    assert_eq!(replacement.index, ids[32].index);
    step(&mut world);
    assert_eq!(world.events.contacts.len(), 2);
    assert!(world.events.contacts.iter().all(
        |e| matches!(e.kind, ContactEventKind::End) && [e.body_a, e.body_b].contains(&ids[32])
    ));
}

#[test]
fn specialized_box_contacts_match_polygon_clipping() {
    use baryx_geom2d::Box2d;
    let rect = |x, y| Shape2d::Box(Box2d::try_new(Vec2::new(x, y)).unwrap());
    for a in [rect(0.5, 0.5), rect(8., 0.05)] {
        let b = rect(0.5, 0.5);
        for angle in [0., 1.0e-7, 0.25, 1.57, 2.25] {
            for i in -50..=50 {
                let ta = Transform2 {
                    p: Vec2::new(1., -0.5),
                    q: Rot2::from_radians(angle),
                };
                let tb = Transform2 {
                    p: Vec2::new(1. + i as f32 * 0.025, 0.25),
                    q: Rot2::from_radians(i as f32 * 0.018),
                };
                assert_eq!(
                    boxes::collide(&a, ta, &b, tb, 0.02),
                    collide_shapes_2d(&a, ta, &b, tb, 0.02)
                );
            }
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn hybrid_sleeping_queries_tie_break_and_replay_through_rebase() {
    let origin = DVec2::new(1.0e9, 2.0e9);
    let mut world = World2dF64::with_origin(
        origin,
        Vec2::ZERO,
        SolverConfig {
            sleep_time_threshold: 0.,
            ..Default::default()
        },
    );
    let mut ids = Vec::new();
    for desc in [
        BodyDesc2d::dynamic_at(Vec2::ZERO),
        BodyDesc2d::static_at(Vec2::ZERO),
        BodyDesc2d::kinematic_at(Vec2::ZERO),
    ] {
        let body = world.create_body_f64(origin, desc).unwrap();
        let id = world
            .attach_shape(
                body,
                ShapeDesc2d {
                    is_sensor: true,
                    ..circle()
                },
            )
            .unwrap();
        ids.push((body, id));
    }
    world.step(1. / 60., &InlineScheduler).unwrap();
    assert_eq!(world.is_body_awake(ids[0].0), Some(false));
    let mut snap = World2dF64Snapshot::default();
    world.capture_snapshot(&mut snap);
    let run = |w: &mut World2dF64| {
        let mut all = Vec::new();
        w.query_aabb(
            Aabb2::new(-Vec2::X, Vec2::X),
            CollisionFilter::ALL,
            &mut all,
        );
        assert_eq!(all, [ids[0].1, ids[1].1, ids[2].1]);
        let start = -Vec2::X * 2.;
        let ray = Ray2d {
            origin: start,
            dir: Vec2::X,
            max_t: 4.,
        };
        assert_eq!(
            w.cast_ray(ray, CollisionFilter::ALL).unwrap().shape_id,
            ids[0].1
        );
        w.shift_origin(origin.offset(Vec2::Y)).unwrap();
        assert_eq!(
            w.cast_ray_f64(origin.offset(start), Vec2::X, 4., CollisionFilter::ALL)
                .unwrap()
                .shape_id,
            ids[0].1
        );
        w.apply_impulse(ids[0].0, Vec2::X).unwrap();
        w.step(1. / 60., &InlineScheduler).unwrap();
        [DigestMode::ExactInternal, DigestMode::Semantic]
            .map(|mode| w.canonical_digest(mode).unwrap())
    };
    let expected = run(&mut world);
    world.try_restore_snapshot(&snap).unwrap();
    assert_eq!(run(&mut world), expected);
}
