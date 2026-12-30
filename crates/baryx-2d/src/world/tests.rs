use super::*;
mod rollback_and_motion;
use baryx_core::scheduler::InlineScheduler;
use baryx_geom2d::Circle2d;

#[test]
fn profile_nanoseconds_preserve_low_bits_and_saturate() {
    let large = (1_u64 << 54) + 1;
    let mut profile = StepProfile2d {
        nanos: [large, 2, 3, 4, 5, 6, 7],
        ccd_nanos: 1,
        ..Default::default()
    };
    assert_eq!(profile.broadphase_ns(), large);
    assert_eq!(profile.narrowphase_ns(), 2);
    assert_eq!(profile.solver_ns(), 5);
    assert_eq!(profile.republish_ns(), 7);
    assert_eq!(profile.total_ns(), large + 27);
    profile.nanos[4] = u64::MAX;
    assert_eq!(profile.total_ns(), u64::MAX);
}

#[test]
fn named_profile_intervals_count_ccd_once() {
    let profile = StepProfile2d {
        nanos: [1000, 2000, 3000, 4000, 5000, 6000, 7000],
        ccd_nanos: 1500,
        ..Default::default()
    };
    assert_eq!(
        [
            profile.broadphase_us(),
            profile.narrowphase_us(),
            profile.islands_us(),
            profile.graph_us(),
            profile.solver_us(),
            profile.finalize_us(),
            profile.republish_us()
        ],
        [1., 2., 3., 4., 5., 6., 7.]
    );
    assert_eq!(profile.ccd_us(), 1.5);
    assert_eq!(profile.total_us(), 28.);
}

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

    pub(super) fn from_binary(epoch: u64, generations: &[u32]) -> Result<Self, PhysicsError> {
        Ok(Self {
            pool: baryx_foundation::id::IdPool::from_binary(epoch, generations)?,
            exhausted: false,
        })
    }
}

fn circle() -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()))
}

#[test]
fn attached_inertia_uses_the_compounds_rounded_local_center() {
    let mut compound = baryx_geom2d::MutableCompoundShape2d::new();
    for x in [16_777_216., 16_777_218.] {
        let tf = Transform2 {
            p: Vec2::X * x,
            q: Rot2::IDENTITY,
        };
        compound.add_child(circle().shape, tf, 1.).unwrap();
    }
    let props = compound.compute_mass_properties(1.);
    let mut w = World2d::new();
    let id = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_mutable_compound(id, &compound).unwrap();
    let b = w.bodies[id.index as usize];
    assert_eq!(props.center, Vec2::X * 16_777_216.);
    assert_eq!(props.center, b.local_center);
    assert_eq!(props.inertia, b.inertia);
    assert_eq!(props.inv_inertia, b.inv_inertia);
}

#[test]
fn exhausted_pools_preserve_slot_zero_and_all_existing_state() {
    let mut w = World2d::new();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    let b = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    w.attach_shape(a, circle()).unwrap();
    w.create_joint(JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.0))
        .unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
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
    assert_eq!(before, w.state_digest(DigestMode::ExactInternal).unwrap());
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
    w.step_with_scheduler(1.0, &InlineScheduler).unwrap();
    assert!(w.moved_bodies().is_empty());
}

#[test]
fn stage_digest_covers_normal_feature_velocity_and_event_payloads() {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap();
    for desc in [
        BodyDesc2d::static_at(Vec2::ZERO),
        BodyDesc2d::dynamic_at(Vec2::X),
    ] {
        let id = w.create_body(desc).unwrap();
        w.attach_shape(id, circle()).unwrap();
    }
    w.step_with_scheduler(1.0 / 60.0, &InlineScheduler).unwrap();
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
    let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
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
    world
        .step_with_scheduler(1.0 / 60.0, &InlineScheduler)
        .unwrap();
    assert_eq!(world.body_transform(b), Some(released));
    assert_eq!(world.body_velocity(b), Some((Vec2::ZERO, 0.0)));
    assert_eq!(world.joints[id.index as usize].linear_impulse, Vec2::ZERO);
}

#[test]
fn parked_contacts_and_dense_indices_survive_replay_and_slot_reuse() {
    let mut world = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            sleep_time_threshold: 0.,
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap();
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
    let step = |w: &mut World2d| w.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
    step(&mut world);
    step(&mut world);
    assert_eq!(world.sleeping_bvh.committed().leaf_count(), 64);
    assert_eq!(world.awake_bvh.committed().leaf_count(), 1);
    assert_eq!(world.active, [awake.index as usize]);
    assert_eq!(world.graph.body_color_masks().len(), 1);
    assert_eq!(world.sleeping_contacts.len(), 63);
    assert!(world.contacts.is_empty() && world.candidate_pairs.is_empty());
    assert!(world.events.contacts.is_empty());
    let mut snap = World2dSnapshot::default();
    world.capture_snapshot(&mut snap);
    let replay = |w: &mut World2d| {
        w.apply_impulse(ids[32], Vec2::Y).unwrap();
        w.sync_queries().unwrap();
        step(w);
        assert_eq!(w.awake_dynamic_body_count(), 65);
        assert_eq!(w.contacts.len(), 63);
        assert!(w.events.contacts.is_empty());
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let expected = replay(&mut world);
    world.restore_snapshot(&snap).unwrap();
    assert_eq!(replay(&mut world), expected);
    world.restore_snapshot(&snap).unwrap();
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
    let mut world = World2dF64::try_with_origin(
        origin,
        Vec2::ZERO,
        SolverConfig {
            sleep_time_threshold: 0.,
            ..Default::default()
        },
    )
    .unwrap();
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
    world
        .step_with_scheduler(1. / 60., &InlineScheduler)
        .unwrap();
    assert_eq!(world.is_body_awake(ids[0].0), Some(false));
    let mut snap = World2dF64Snapshot::default();
    world.capture_snapshot(&mut snap);
    let run = |w: &mut World2dF64| {
        let mut all = Vec::new();
        w.query_aabb(
            Aabb2::new(-Vec2::X, Vec2::X),
            CollisionFilter::ALL,
            &mut all,
        )
        .unwrap();
        assert_eq!(all, [ids[0].1, ids[1].1, ids[2].1]);
        let start = -Vec2::X * 2.;
        assert_eq!(
            w.cast_ray_f64(origin.offset(start), Vec2::X, 4., CollisionFilter::ALL)
                .unwrap()
                .unwrap()
                .shape_id,
            ids[0].1
        );
        w.set_origin(origin.offset(Vec2::Y)).unwrap();
        assert_eq!(
            w.cast_ray_f64(origin.offset(start), Vec2::X, 4., CollisionFilter::ALL)
                .unwrap()
                .unwrap()
                .shape_id,
            ids[0].1
        );
        w.apply_impulse(ids[0].0, Vec2::X).unwrap();
        w.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
        [DigestMode::ExactInternal, DigestMode::Semantic].map(|mode| w.state_digest(mode).unwrap())
    };
    let expected = run(&mut world);
    world.restore_snapshot(&snap).unwrap();
    assert_eq!(run(&mut world), expected);
}

#[test]
fn batch_removal_hides_retired_edges_and_replays_ends_once() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let mut ids = Vec::new();
    for i in 0..8 {
        let id = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::X * i as f32))
            .unwrap();
        let mut desc = circle();
        desc.is_sensor = i == 2;
        w.attach_shape(id, desc).unwrap();
        ids.push(id);
    }
    w.step(1. / 60.).unwrap();
    let joint = |a, b| JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.);
    let j1 = w.create_joint(joint(ids[5], ids[4])).unwrap();
    let j2 = w.create_joint(joint(ids[4], ids[7])).unwrap();
    let kept = w.create_joint(joint(ids[0], ids[7])).unwrap();
    for i in [4, 5, 2, 1] {
        w.destroy_body(ids[i]).unwrap();
    }
    assert!(w.joint_desc(j1).is_none() && w.joint_desc(j2).is_none());
    assert!(w.joint_desc(kept).is_some());
    let mut visible = 0;
    w.visit_contact_manifolds(|_, _, _| visible += 1);
    assert_eq!(visible, 1);
    assert_eq!(w.awake_dynamic_body_count(), 4);
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    assert_eq!(snap.contacts.len(), 1);
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    let replay = |w: &mut World2d| {
        let new = w.create_body(BodyDesc2d::dynamic_at(Vec2::Y * 8.)).unwrap();
        w.attach_shape(new, circle()).unwrap();
        assert_eq!(new.index, ids[1].index);
        assert_ne!(new, ids[1]);
        w.destroy_body(new).unwrap();
        w.step(1. / 60.).unwrap();
        assert_eq!(
            w.events
                .contacts
                .iter()
                .filter(|e| matches!(e.kind, ContactEventKind::End))
                .count(),
            4
        );
        assert_eq!(w.events.sensors.len(), 2);
        assert!(
            w.events
                .sensors
                .iter()
                .all(|e| !e.entered && e.sensor_body == ids[2])
        );
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let expected = replay(&mut w);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    assert_eq!(replay(&mut w), expected);
}

#[test]
fn destroying_static_support_retires_parked_contacts_before_reuse() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let support = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let old = w.attach_shape(support, circle()).unwrap();
    let ball = w.create_body(BodyDesc2d::dynamic_at(Vec2::Y)).unwrap();
    w.attach_shape(ball, circle()).unwrap();
    w.step(1. / 60.).unwrap();
    w.set_body_sleeping(ball, true).unwrap();
    assert_eq!(w.sleeping_contacts.len(), 1);
    w.destroy_body(support).unwrap();
    assert_eq!(w.is_body_awake(ball), Some(true));
    let new = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let shape = w.attach_shape(new, circle()).unwrap();
    assert_eq!(old.index, shape.index);
    w.step(1. / 60.).unwrap();
    assert!(
        w.events
            .contacts
            .iter()
            .any(|e| e.shape_a == old && matches!(e.kind, ContactEventKind::End))
    );
    assert!(
        w.events
            .contacts
            .iter()
            .any(|e| e.shape_a == shape && matches!(e.kind, ContactEventKind::Begin))
    );
}

#[test]
fn capsule_and_box_queries_agree_with_general_geometry() {
    use baryx_geom2d::{Box2d, Capsule2d, cast_shape_2d, overlap_shape_2d};
    let mut w = World2d::new();
    let b = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let target = Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap());
    let shape = w.attach_shape(b, ShapeDesc2d::new(target.clone())).unwrap();
    w.sync_queries().unwrap();
    let cap = Shape2d::Capsule(Capsule2d::try_vertical(0.25, 0.2).unwrap());
    let mut out = Vec::new();
    for dir in [Vec2::Y, -Vec2::Y, Vec2::X, -Vec2::X] {
        let tangent = Vec2::new(dir.y, -dir.x);
        for distance in [0., 0.95, 1., 2., 3.95] {
            for side in [0., 0.25, 0.49, 0.5, 0.55, 0.7, 1.] {
                let p = tangent * side - dir * distance;
                let ta = Transform2 {
                    p,
                    ..Default::default()
                };
                let tb = Transform2 {
                    p: -p,
                    ..Default::default()
                };
                let d = dir * 3.;
                let mode = w.config.simd_mode;
                let actual = w.cast_shape(&cap, ta, d, QueryFilter2d::ALL).unwrap();
                let expected = cast_shape_2d(&cap, Transform2::default(), d, &target, tb, 1., mode);
                assert_eq!(actual.is_some(), expected.is_some());
                if let (Some(h), Some(e)) = (actual, expected) {
                    assert_eq!(h.fraction.to_bits(), e.fraction.to_bits());
                    assert_eq!(h.status, e.status);
                    assert_eq!(h.feature, e.feature);
                    assert_eq!(h.contact_normal, e.contact_normal);
                    assert_eq!(h.separation, e.separation);
                    assert_eq!(h.witness_query, p + e.witness_query);
                    assert_eq!(h.witness_target, p + e.witness_target);
                }
                w.overlap_shape(&target, ta, QueryFilter2d::ALL, &mut out)
                    .unwrap();
                assert_eq!(
                    out.contains(&shape),
                    overlap_shape_2d(&target, Transform2::default(), &target, tb, mode)
                );
            }
        }
    }
}

#[test]
fn joint_graph_reuse_tracks_edits_and_restore() {
    let mut w = World2d::try_with_config(
        -Vec2::Y,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let ground = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    w.attach_shape(ground, circle()).unwrap();
    let mut desc = circle();
    desc.filter = CollisionFilter::NONE;
    let fixture = w.attach_shape(b, desc).unwrap();
    let mut pin = JointDesc2d::revolute(ground, b, Vec2::X, Vec2::ZERO);
    pin.collide_connected = true;
    let j = w.create_joint(pin).unwrap();
    let mut snap = World2dSnapshot::default();
    for _ in 0..2 {
        w.step(1. / 60.).unwrap();
    }
    assert!(w.solver_scratch.reuse_joint_graph);
    assert_eq!(w.awake_bvh.committed().leaf_count(), 0);
    w.capture_snapshot(&mut snap);
    w.step(1. / 60.).unwrap();
    let expected = w.state_digest(DigestMode::ExactInternal).unwrap();
    w.set_joint_softness(j, 5., 1.).unwrap();
    w.step(1. / 60.).unwrap();
    assert!(!w.solver_scratch.reuse_joint_graph);
    w.replace_shape(fixture, circle().shape).unwrap();
    w.set_shape_filter(fixture, CollisionFilter::ALL).unwrap();
    w.step(1. / 60.).unwrap();
    assert_eq!(w.awake_bvh.committed().leaf_count(), 1);
    assert_eq!(w.contacts.len(), 1);
    w.restore_snapshot(&snap).unwrap();
    w.step(1. / 60.).unwrap();
    assert_eq!(expected, w.state_digest(DigestMode::ExactInternal).unwrap());
}

#[test]
fn shifted_manifolds_and_moves_round_trip_in_both_frames() {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            sleep_time_threshold: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    for y in [0., 4.] {
        for x in [0., 1.] {
            let mut d = BodyDesc2d::dynamic_at(Vec2::new(x, y));
            d.enable_sleep = y == 0.;
            let b = w.create_body(d).unwrap();
            w.attach_shape(b, circle()).unwrap();
        }
    }
    w.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
    let points = |w: &World2d| {
        [
            w.contacts[0].manifold.points()[0].point,
            w.sleeping_contacts[0].manifold.points()[0].point,
        ]
    };
    let initial = points(&w);
    let moves = w.moved_bodies().to_vec();
    assert!(!moves.is_empty());
    let delta = Vec2::new(8., -2.);
    let verify = |w: &World2d| {
        assert_eq!(points(w), initial.map(|p| p - delta));
        assert_eq!(w.moved_bodies().len(), moves.len());
        for (old, new) in moves.iter().zip(w.moved_bodies()) {
            assert_eq!(new.prev_pose.p, old.prev_pose.p - delta);
            assert_eq!(new.pose.p, old.pose.p - delta);
        }
    };
    let mode = DigestMode::ExactInternal;
    let before = w.state_digest(mode).unwrap();
    w.shift_origin(delta).unwrap();
    verify(&w);
    w.shift_origin(-delta).unwrap();
    assert_eq!(w.state_digest(mode).unwrap(), before);
    #[cfg(feature = "f64-world")]
    {
        let mut hybrid = World2dF64::try_with_config(Vec2::ZERO, w.config).unwrap();
        for y in [0., 4.] {
            for x in [0., 1.] {
                let mut desc = BodyDesc2d::dynamic_at(Vec2::ZERO);
                desc.enable_sleep = y == 0.;
                let id = hybrid.create_body_f64(DVec2::new(x, y), desc).unwrap();
                hybrid.attach_shape(id, circle()).unwrap();
            }
        }
        hybrid.step(1. / 60.).unwrap();
        assert_eq!(hybrid.moved_bodies().len(), moves.len());
        let before = hybrid.state_digest(mode).unwrap();
        hybrid.set_origin(DVec2::ZERO.offset(delta)).unwrap();
        assert_eq!(
            hybrid.contacts[0].manifold.points()[0].point,
            initial[0] - delta
        );
        assert_eq!(
            hybrid.sleeping_contacts[0].manifold.points()[0].point,
            initial[1] - delta
        );
        for (old, new) in moves.iter().zip(&hybrid.moved_bodies) {
            assert_eq!(new.prev_pose.p, old.prev_pose.p - delta);
            assert_eq!(new.pose.p, old.pose.p - delta);
        }
        hybrid.set_origin(DVec2::ZERO).unwrap();
        assert_eq!(hybrid.state_digest(mode).unwrap(), before);
    }
    w.sleeping_contacts[0].manifold.points_mut()[0].point.x = f32::MAX;
    let before = w.state_digest(mode).unwrap();
    assert_eq!(
        w.shift_origin(-Vec2::X * f32::MAX),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(w.state_digest(mode).unwrap(), before);
    assert_eq!(w.moved_bodies(), moves);
}

#[cfg(feature = "f64-world")]
#[test]
fn hybrid_sub_ulp_kinematic_motion_is_published_and_logged() {
    let start = DVec2::new(100_000_000., 0.);
    let run = |dx| {
        let mut w = World2dF64::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                enable_determinism_log: true,
                ..Default::default()
            },
        )
        .unwrap();
        let b = w
            .create_body_f64(start, BodyDesc2d::kinematic_at(Vec2::ZERO))
            .unwrap();
        let end = DVec2::new(start.x + dx, 0.);
        w.set_kinematic_target(b, end, Rot2::IDENTITY).unwrap();
        w.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
        assert!(w.targets.is_empty());
        assert_eq!(w.moved_bodies_f64().len(), 1);
        let m = w.moved_bodies_f64()[0];
        assert_eq!((m.body_id, m.prev_pose.p, m.pose.p), (b, start, end));
        let log = w.last_determinism_log().entries().to_vec();
        w.set_origin(start).unwrap();
        assert_eq!(w.moved_bodies[0].prev_pose.p, Vec2::ZERO);
        assert_eq!(w.moved_bodies[0].pose.p, Vec2::X * dx as f32);
        assert_eq!(w.moved_bodies_f64(), [m]);
        log
    };
    let a = run(1.);
    let b = run(2.);
    assert_ne!(a[4], b[4]);
    assert_ne!(a[5], b[5]);
}

#[test]
fn derived_load_overflow_does_not_modify_the_body() {
    let mut w = World2d::new();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(b, circle()).unwrap();
    let max = Vec2::X * f32::MAX;
    w.apply_force(b, max).unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(w.apply_force(b, max), Err(PhysicsError::NonFinite));
    assert_eq!(w.apply_impulse(b, max), Err(PhysicsError::NonFinite));
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
}

#[test]
fn m3_p1_9_incremental_bvh_refit_avoids_full_rebuild_and_rebalances_on_drift() {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let mut bodies = Vec::new();
    for i in 0..128 {
        let x = (i % 16) as f32 * 3.0;
        let y = (i / 16) as f32 * 3.0;
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(x, y)))
            .unwrap();
        w.attach_shape(b, circle()).unwrap();
        bodies.push(b);
    }
    w.step_with_scheduler(1.0 / 60.0, &InlineScheduler).unwrap();
    let builds_after_init = w.awake_bvh.rebuild_count();

    // Move a single body faster than fat margin for 10 steps: must refit incrementally without full SAH rebuilds.
    w.set_body_velocity(bodies[0], Vec2::new(8.0, 0.0), 0.0)
        .unwrap();
    for _ in 0..10 {
        w.step_with_scheduler(1.0 / 60.0, &InlineScheduler).unwrap();
    }
    assert_eq!(
        w.awake_bvh.rebuild_count(),
        builds_after_init,
        "single mover should refit incrementally without full SAH rebuild"
    );

    // Drive a subset monotonically across a 400m span so SAH ancestor perimeter bloats past 1.5x.
    for (i, &b) in bodies.iter().enumerate().take(12) {
        let dir = if i % 2 == 0 {
            Vec2::new(300.0, 250.0)
        } else {
            Vec2::new(-300.0, -250.0)
        };
        w.set_body_velocity(b, dir, 0.0).unwrap();
    }
    for _ in 0..30 {
        w.step_with_scheduler(1.0 / 60.0, &InlineScheduler).unwrap();
    }
    assert!(
        w.awake_bvh.rebuild_count() > builds_after_init,
        "SAH watchdog must trigger rebalance after spatial scrambling"
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn m4_p0_5_world2d_f64_raycast_visits_sublinear_leaves_and_matches_bruteforce() {
    let origin = DVec2::new(100_000.1234567, 100_000.9876543);
    let mut w = World2dF64::try_with_origin(origin, Vec2::ZERO, SolverConfig::default()).unwrap();
    let mut shapes = Vec::new();
    for gx in 0..32 {
        for gy in 0..32 {
            let pos = DVec2::new(origin.x + gx as f64 * 4.0, origin.y + gy as f64 * 4.0);
            let b = w
                .create_body_f64(pos, BodyDesc2d::static_at(Vec2::ZERO))
                .unwrap();
            let s = w
                .attach_shape(
                    b,
                    ShapeDesc2d::new(Shape2d::Box(
                        baryx_geom2d::Box2d::try_new(Vec2::splat(0.5)).unwrap(),
                    )),
                )
                .unwrap();
            shapes.push(s);
        }
    }
    w.sync_queries().unwrap();

    let ray_origin = DVec2::new(origin.x - 10.0, origin.y + 6.0 * 4.0);
    let dir = Vec2::new(1.0, 0.03).normalize_or_zero();
    let max_t = 300.0;

    let mut visited = 0usize;
    let pred_hit = w
        .cast_ray_f64_with_predicate(ray_origin, dir, max_t, QueryFilter2d::ALL, |_, _| {
            visited += 1;
            true
        })
        .unwrap()
        .expect("f64 diagonal ray should hit grid");
    assert!(
        visited < 64,
        "expected O(log N) leaf visits on 1024-box grid, visited {visited}"
    );

    let closest = w
        .cast_ray_f64(ray_origin, dir, max_t, QueryFilter2d::ALL)
        .unwrap()
        .unwrap();
    assert_eq!(closest.shape_id, pred_hit.shape_id);
    assert!((closest.t - pred_hit.t).abs() < 1.0e-9);
    // Expected hit is column 0, row 6 (x = origin.x - 0.5 => dist ~ 9.5).
    assert_eq!(closest.shape_id, shapes[6]);
}

#[test]
fn m4_p1_6_bounded_project_point_visits_sublinear_leaves_and_matches_bruteforce() {
    let mut w = World2d::new();
    for gx in 0..32 {
        for gy in 0..32 {
            let b = w
                .create_body(BodyDesc2d::static_at(Vec2::new(
                    gx as f32 * 4.0,
                    gy as f32 * 4.0,
                )))
                .unwrap();
            w.attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Box(
                    baryx_geom2d::Box2d::try_new(Vec2::splat(0.5)).unwrap(),
                )),
            )
            .unwrap();
        }
    }
    w.sync_queries().unwrap();

    let query = Vec2::new(20.8, 12.1);
    let mut leaf_visits = 0usize;
    w.static_bvh.committed().visit_closest_point(
        query,
        f32::INFINITY,
        CollisionFilter::ALL,
        |leaf, _, _| {
            leaf_visits += 1;
            let s = &w.shapes[leaf.leaf_id as usize];
            let b = &w.bodies[s.body_id.index as usize];
            let tf = compose_transform_2d(
                Transform2 {
                    p: b.transform.p - query,
                    q: b.transform.q,
                },
                s.local_transform,
            );
            let h = baryx_geom2d::project_point_2d(&s.shape, tf, Vec2::ZERO, w.config.simd_mode);
            VisitControl::Clip(h.distance * h.distance)
        },
    );
    assert!(
        leaf_visits < 40,
        "expected O(log N) project_point leaf visits on 1024-box grid, visited {leaf_visits}"
    );

    let proj = w
        .project_point(query, f32::INFINITY, QueryFilter2d::ALL)
        .unwrap()
        .unwrap();
    // Nearest box is centered at (20, 12) with half_extents 0.5 -> right face x = 20.5, dist = 0.3.
    assert!((proj.distance - 0.3).abs() < 1.0e-5);
    assert!((proj.point - Vec2::new(20.5, 12.1)).length() < 1.0e-5);

    // Bounded max_distance smaller than 0.3 returns None; larger returns exact same hit.
    assert!(
        w.project_point(query, 0.2, QueryFilter2d::ALL)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        w.project_point(query, 0.5, QueryFilter2d::ALL).unwrap(),
        Some(proj)
    );
}

#[test]
fn lc_11_moving_disabled_body_does_not_dirty_bvh() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    for i in 0..64 {
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(i as f32 * 3.0, 0.0)))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Box(
                baryx_geom2d::Box2d::try_new(Vec2::splat(0.5)).unwrap(),
            )),
        )
        .unwrap();
    }
    let disabled_dyn = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 20.0)))
        .unwrap();
    w.attach_shape(
        disabled_dyn,
        ShapeDesc2d::new(Shape2d::Circle(
            baryx_geom2d::Circle2d::try_new(0.5).unwrap(),
        )),
    )
    .unwrap();
    w.set_body_enabled(disabled_dyn, false).unwrap();

    let disabled_static = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 30.0)))
        .unwrap();
    w.attach_shape(
        disabled_static,
        ShapeDesc2d::new(Shape2d::Circle(
            baryx_geom2d::Circle2d::try_new(0.5).unwrap(),
        )),
    )
    .unwrap();
    w.set_body_enabled(disabled_static, false).unwrap();

    // Stabilize BVH trees.
    w.step(1.0 / 60.0).unwrap();
    w.step(1.0 / 60.0).unwrap();
    assert!(!w.awake_bvh_dirty && !w.static_bvh_dirty);

    for tick in 0..60 {
        w.set_body_transform(
            disabled_dyn,
            Transform2 {
                p: Vec2::new(tick as f32, 20.0),
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
        w.set_body_transform(
            disabled_static,
            Transform2 {
                p: Vec2::new(tick as f32, 30.0),
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
        assert!(
            !w.awake_bvh_dirty && !w.static_bvh_dirty && w.changed_statics.is_empty(),
            "moving disabled bodies must not dirty BVH on tick {tick}"
        );
        w.step(1.0 / 60.0).unwrap();
    }
}

#[test]
fn lc_03_sensor_edit_preserves_exact_mass_override_fields() {
    let mut w = World2d::new();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(
        b,
        ShapeDesc2d::new(Shape2d::Box(
            baryx_geom2d::Box2d::try_new(Vec2::splat(0.5)).unwrap(),
        )),
    )
    .unwrap();
    w.set_body_mass_properties(b, 10.0, Vec2::new(0.0, -0.3), 5.0)
        .unwrap();
    let mut sd = ShapeDesc2d::new(Shape2d::Circle(
        baryx_geom2d::Circle2d::try_new(1.0).unwrap(),
    ));
    sd.density = 0.0;
    sd.is_sensor = true;
    let sid = w.attach_shape(b, sd.clone()).unwrap();
    w.replace_shape(sid, sd.shape).unwrap();
    w.detach_shape(sid).unwrap();
    let bd = &w.bodies[b.index as usize];
    assert_eq!(bd.mass, 10.0);
    assert_eq!(bd.local_center, Vec2::new(0.0, -0.3));
    assert_eq!(bd.inertia, 5.0);
}

#[test]
fn lc_09_teleport_sleep_leaves_zero_stranded_sleeping_contacts() {
    let mut w = World2d::new();
    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc2d::new(Shape2d::Box(
            baryx_geom2d::Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap(),
        )),
    )
    .unwrap();
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
        .unwrap();
    w.attach_shape(
        b,
        ShapeDesc2d::new(Shape2d::Box(
            baryx_geom2d::Box2d::try_new(Vec2::splat(0.5)).unwrap(),
        )),
    )
    .unwrap();
    w.step(1.0 / 60.0).unwrap();
    assert_eq!(w.contacts.len(), 1);

    w.set_body_transform(
        b,
        Transform2 {
            p: Vec2::new(0.0, 20.0),
            q: Rot2::IDENTITY,
        },
    )
    .unwrap();
    w.set_body_velocity(b, Vec2::ZERO, 0.0).unwrap();
    w.set_body_sleeping(b, true).unwrap();
    assert!(
        w.sleeping_contacts.is_empty(),
        "teleported+slept contact must not be stranded in sleeping_contacts"
    );
    w.step(1.0 / 60.0).unwrap();
    assert_eq!(w.events().contacts.len(), 1);
    assert_eq!(w.events().contacts[0].kind, ContactEventKind::End);
}

#[test]
fn ca2_p2_4_damping_impulse_velocity_and_gravity_scale_flush_subnormals() {
    let mut w = World2d::new();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.set_body_damping(b, -0.0, 1.0e-30).unwrap();
    w.set_body_gravity_scale(b, -0.0).unwrap();
    w.apply_impulse(b, Vec2::new(-0.0, 1.0e-30)).unwrap();
    w.apply_angular_impulse(b, 1.0e-30).unwrap();
    w.apply_force(b, Vec2::new(1.0e-25, -0.0)).unwrap();
    w.apply_torque(b, -0.0).unwrap();

    let bd = &w.bodies[b.index as usize];
    for val in [
        bd.linear_damping,
        bd.angular_damping,
        bd.gravity_scale,
        bd.lin_vel.x,
        bd.lin_vel.y,
        bd.ang_vel,
        bd.force.x,
        bd.force.y,
        bd.torque,
    ] {
        assert_eq!(val.to_bits(), 0, "expected canonical +0.0, got {val:e}");
    }

    // Values at the exact 1e-20 threshold must be preserved.
    w.set_body_damping(b, 1.0e-20, 1.0e-20).unwrap();
    w.set_body_velocity(b, Vec2::new(1.0e-20, 1.0e-21), 1.0e-20)
        .unwrap();
    let bd = &w.bodies[b.index as usize];
    assert_eq!(bd.linear_damping, 1.0e-20);
    assert_eq!(bd.angular_damping, 1.0e-20);
    assert_eq!(bd.lin_vel.x, 1.0e-20);
    assert_eq!(bd.lin_vel.y.to_bits(), 0);
    assert_eq!(bd.ang_vel, 1.0e-20);
}

#[cfg(all(feature = "std", feature = "f64-world"))]
extern crate std;
#[cfg(all(feature = "std", feature = "f64-world"))]
std::thread_local! {
    pub(super) static FILTER_VISITS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}
#[cfg(all(feature = "std", feature = "f64-world"))]
#[test]
fn absolute_queries_prune_distant_leaves() {
    let origin = DVec2::new(1e9, 1e9);
    let mut w = World2dF64::try_with_origin(origin, Vec2::ZERO, Default::default()).unwrap();
    let mut ids = Vec::new();
    for i in 0..128 {
        let b = w
            .create_body_f64(
                origin.offset(Vec2::X * (4. * i as f32)),
                BodyDesc2d::static_at(Vec2::ZERO),
            )
            .unwrap();
        ids.push(w.attach_shape(b, circle()).unwrap());
    }
    w.sync_queries().unwrap();
    let mut out = Vec::new();
    let p = origin.offset(Vec2::X * 128.);
    for point in [false, true] {
        FILTER_VISITS.with(|v| v.set(0));
        if point {
            w.overlap_point(p, QueryFilter2d::ALL, &mut out).unwrap();
        } else {
            w.query_aabb_f64(p, p, QueryFilter2d::ALL, &mut out)
                .unwrap();
        }
        assert_eq!(out, [ids[32]]);
        assert!(FILTER_VISITS.with(|v| v.get()) < 8);
    }
}
#[test]
fn exact_state_differences() {
    let mut a = World2d::new();
    let b = a.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let k = a.create_body(BodyDesc2d::kinematic_at(Vec2::ZERO)).unwrap();
    let s = a.attach_shape(k, circle()).unwrap();
    a.set_kinematic_target(k, Vec2::X, Rot2::IDENTITY).unwrap();
    for i in 0..7 {
        let mut other = a.clone();
        let body = &mut other.bodies[b.index as usize];
        match i {
            0 => other.config.contact_hertz += 1.,
            1 => body.force = Vec2::X,
            2 => body.torque = 1.,
            3 => other.prev_substep_h = 0.01,
            4 => other.targets[0].displacement = Vec2::Y,
            5 => {
                other.shapes[s.index as usize].one_way = Some(OneWaySurface2d {
                    normal: Vec2::Y,
                    tolerance: 0.01,
                })
            }
            _ => other.changed_statics.push(0),
        }
        assert_ne!(
            a.state_digest(DigestMode::ExactInternal),
            other.state_digest(DigestMode::ExactInternal)
        );
        let field = match diff_world_state_2d(&a, &other).expect("missing exact difference") {
            WorldStateDiff2d::GlobalField { field, .. }
            | WorldStateDiff2d::BodyField { field, .. }
            | WorldStateDiff2d::ShapeField { field, .. } => field,
            d => panic!("unexpected difference {d:?}"),
        };
        assert_eq!(
            field,
            [
                "config.contact_hertz",
                "force.x",
                "torque",
                "prev_substep_h",
                "target.displacement.x",
                "one_way",
                "queued_edits"
            ][i]
        );
    }
}

#[test]
fn digest_fallback_detects_contact_partition() {
    let mut a = World2d::new();
    for desc in [
        BodyDesc2d::static_at(Vec2::ZERO),
        BodyDesc2d::dynamic_at(Vec2::Y),
    ] {
        let b = a.create_body(desc).unwrap();
        a.attach_shape(b, circle()).unwrap();
    }
    a.step(1. / 60.).unwrap();
    let mut b = a.clone();
    // The detailed comparison merges the two streams by key, while the
    // exact digest also records which stream owns the contact.
    assert_eq!(b.contacts.len(), 1);
    b.sleeping_contacts.append(&mut b.contacts);
    assert_ne!(
        a.state_digest(DigestMode::ExactInternal),
        b.state_digest(DigestMode::ExactInternal)
    );
    assert!(matches!(
        diff_world_state_2d(&a, &b),
        Some(WorldStateDiff2d::GlobalField {
            field: "ExactInternal",
            ..
        })
    ));
}

#[test]
fn rollback_restages_reparked_sleepers_and_shares_unchanged_sets() {
    let mut world = World2d::new();
    let id = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::ZERO))
        .unwrap();
    let shape = world.attach_shape(id, circle()).unwrap();
    world.set_body_sleeping(id, true).unwrap();
    world.sync_queries().unwrap();
    let mut before = World2dSnapshot::default();
    world.capture_snapshot(&mut before);
    assert!(world.bodies.same_sleepers(&before.bodies));
    assert!(world.bodies.same_fixed_sets(&before.bodies));
    let digest = world.state_digest(DigestMode::ExactInternal).unwrap();
    let ray = |w: &World2d| {
        w.cast_ray(
            baryx_foundation::bvh::Ray2d {
                origin: -Vec2::X * 2.,
                dir: Vec2::X,
                max_t: 4.,
            },
            CollisionFilter::ALL,
        )
        .unwrap()
        .map(|h| h.shape_id)
    };
    assert_eq!(ray(&world), Some(shape));
    world
        .set_body_transform(
            id,
            Transform2 {
                p: Vec2::Y * 12.,
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
    world.set_body_sleeping(id, true).unwrap();
    world.sync_queries().unwrap();
    assert_eq!(ray(&world), None);
    world.restore_snapshot(&before).unwrap();
    assert_eq!(ray(&world), Some(shape));
    let mut after = World2dSnapshot::default();
    world.capture_snapshot(&mut after);
    assert!(after.bodies.same_sleepers(&before.bodies));
    world.restore_snapshot(&after).unwrap();
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        digest
    );
}

#[test]
fn awake_islands_survive_root_removal_and_slot_reuse_until_next_solve() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let mut ids = Vec::new();
    for x in 0..3 {
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::X * x as f32))
            .unwrap();
        w.attach_shape(b, circle()).unwrap();
        ids.push(b);
    }
    w.step(1. / 60.).unwrap();
    assert_eq!(w.stats().awake_island_count, 1);
    w.destroy_body(ids[0]).unwrap();
    assert_eq!(w.stats().awake_island_count, 1);
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let new = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::Y * 10.))
        .unwrap();
    assert_eq!(new.index, ids[0].index);
    assert_eq!(w.stats().awake_island_count, 2);
    w.step(1. / 60.).unwrap();
    w.restore_snapshot(&snapshot).unwrap();
    assert_eq!(w.stats().awake_island_count, 1);
}

#[test]
fn deferred_bvh_publication_batches_sah_and_exposes_unsynced_queries() {
    let mut w = World2d::new();
    let box_shape = || {
        ShapeDesc2d::new(Shape2d::Box(
            baryx_geom2d::Box2d::try_new(Vec2::splat(0.5)).unwrap(),
        ))
    };
    let mut first_body = BodyId::NULL;
    let mut first_shape = ShapeId::NULL;
    for i in 0..1024usize {
        let p = Vec2::new((i % 32) as f32 * 4.0, (i / 32) as f32 * 4.0);
        let b = w.create_body(BodyDesc2d::static_at(p)).unwrap();
        let s = w.attach_shape(b, box_shape()).unwrap();
        if i == 0 {
            first_body = b;
            first_shape = s;
        }
    }
    // Deferred staging builds 0 trees before sync_queries, yet read-only queries still see edits.
    assert_eq!(w.stats().static_bvh_rebuilds, 0);
    let ray = Ray2d {
        origin: Vec2::new(-5.0, 0.0),
        dir: Vec2::X,
        max_t: 200.0,
    };
    assert_eq!(
        w.cast_ray(ray, QueryFilter2d::ALL)
            .unwrap()
            .unwrap()
            .shape_id,
        first_shape
    );
    let mut hits = Vec::new();
    w.query_aabb(
        Aabb2::new(Vec2::splat(-0.6), Vec2::splat(0.6)),
        QueryFilter2d::ALL,
        &mut hits,
    )
    .unwrap();
    assert_eq!(hits, [first_shape]);
    assert_eq!(
        w.project_point(Vec2::new(-0.8, 0.0), f32::INFINITY, QueryFilter2d::ALL)
            .unwrap()
            .unwrap()
            .shape,
        first_shape
    );

    // One sync_queries builds one SAH tree for all 1,024 static boxes with sublinear visits.
    w.sync_queries().unwrap();
    assert_eq!(w.stats().static_bvh_rebuilds, 1);
    let mut visited = 0usize;
    let synced_hit = w
        .cast_ray_with_predicate(ray, QueryFilter2d::ALL, |_, _| {
            visited += 1;
            true
        })
        .unwrap()
        .unwrap();
    assert_eq!(synced_hit.shape_id, first_shape);
    assert!(
        visited < 32,
        "expected O(log N) SAH visits on 1,024-box grid, visited {visited}"
    );

    // Un-synced move and destroy remain immediately visible to read-only queries.
    w.set_body_transform(
        first_body,
        Transform2 {
            p: Vec2::new(-2.0, 0.0),
            q: Rot2::IDENTITY,
        },
    )
    .unwrap();
    let moved_hit = w.cast_ray(ray, QueryFilter2d::ALL).unwrap().unwrap();
    assert_eq!(moved_hit.shape_id, first_shape);
    assert!((moved_hit.t - 2.5).abs() < 1e-4);

    w.destroy_body(first_body).unwrap();
    let after_destroy = w.cast_ray(ray, QueryFilter2d::ALL).unwrap().unwrap();
    assert_ne!(after_destroy.shape_id, first_shape);
    assert!((after_destroy.t - 8.5).abs() < 1e-4);
    w.query_aabb(
        Aabb2::new(Vec2::new(-2.6, -0.6), Vec2::new(-1.4, 0.6)),
        QueryFilter2d::ALL,
        &mut hits,
    )
    .unwrap();
    assert!(hits.is_empty());
}

#[test]
fn stationary_box_plan_is_transient_and_tracks_replaced_edges() {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = w
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
        .unwrap();
    let rect = |x| {
        ShapeDesc2d::new(Shape2d::Box(
            baryx_geom2d::Box2d::try_new(Vec2::new(x, 0.5)).unwrap(),
        ))
    };
    w.attach_shape(floor, rect(5.)).unwrap();
    let mut fixtures = Vec::new();
    for x in [-2., 2.] {
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(x, 0.5)))
            .unwrap();
        fixtures.push(w.attach_shape(b, rect(0.5)).unwrap());
    }
    w.set_shape_filter(fixtures[1], CollisionFilter::NONE)
        .unwrap();
    w.step(1. / 60.).unwrap();
    assert_eq!(w.contacts.len(), 1);
    assert!(w.islands.boxes.iter().any(Option::is_some));
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    assert!(snapshot.islands.boxes.is_empty());
    w.step(1. / 60.).unwrap();
    assert!(w.solver_scratch.reuse_joint_graph);
    let expected = w.state_digest(DigestMode::ExactInternal).unwrap();
    w.set_shape_filter(fixtures[0], CollisionFilter::NONE)
        .unwrap();
    w.set_shape_filter(fixtures[1], CollisionFilter::ALL)
        .unwrap();
    w.step(1. / 60.).unwrap();
    assert_eq!(w.contacts.len(), 1);
    assert!(!w.solver_scratch.reuse_joint_graph);
    w.restore_snapshot(&snapshot).unwrap();
    assert!(w.islands.boxes.is_empty());
    w.step(1. / 60.).unwrap();
    assert!(!w.solver_scratch.reuse_joint_graph);
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), expected);
}

#[test]
fn quarantine_rebuild_commits_zero_duration_sleep_in_slot_order() {
    let mut w = World2d::try_with_config(
        -Vec2::Y,
        SolverConfig {
            enable_sleeping: true,
            sleep_time_threshold: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    let c = w.create_body(BodyDesc2d::dynamic_at(-Vec2::X)).unwrap();
    for id in [a, b, c] {
        w.attach_shape(id, circle()).unwrap();
    }
    for id in [c, a] {
        w.bodies[id.index as usize].force.x = f32::INFINITY;
    }
    w.step(1. / 60.).unwrap();
    assert_eq!(
        w.events
            .quarantined
            .iter()
            .map(|q| q.body_id)
            .collect::<Vec<_>>(),
        [a, c]
    );
    assert_eq!(w.moved_bodies.len(), 1);
    assert_eq!(w.moved_bodies[0].body_id, b);
    assert!(w.moved_bodies[0].went_to_sleep);
    assert!(!w.bodies[b.index as usize].awake);
}

#[cfg(test)]
#[test]
fn static_overlap_rebinds_edits_reuse_and_restore() {
    let mut w = World2d::new();
    let rect = |r| Shape2d::Box(baryx_geom2d::Box2d::try_new(Vec2::splat(r)).unwrap());
    let position = Vec2::X * 1.5;
    let b = w.create_body(BodyDesc2d::static_at(position)).unwrap();
    let id = w.attach_shape(b, ShapeDesc2d::new(rect(1.))).unwrap();
    let check = |w: &World2d, expected: &[ShapeId]| {
        let mut hits = Vec::new();
        w.overlap_shape(
            &rect(0.75),
            Transform2::IDENTITY,
            QueryFilter2d::ALL,
            &mut hits,
        )
        .unwrap();
        assert_eq!(hits, expected);
    };
    w.sync_queries().unwrap();
    check(&w, &[id]);
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    w.replace_shape(id, rect(0.25)).unwrap();
    check(&w, &[]);
    w.sync_queries().unwrap();
    check(&w, &[]);
    w.destroy_body(b).unwrap();
    w.sync_queries().unwrap();
    check(&w, &[]);
    let b = w.create_body(BodyDesc2d::static_at(position)).unwrap();
    let other = w.attach_shape(b, ShapeDesc2d::new(rect(1.))).unwrap();
    assert_eq!(id.index, other.index);
    assert_ne!(id, other);
    w.sync_queries().unwrap();
    check(&w, &[other]);
    w.restore_snapshot(&snapshot).unwrap();
    check(&w, &[id]);
    w.sync_queries().unwrap();
    check(&w, &[id]);
    w.set_shape_filter(id, CollisionFilter::NONE).unwrap();
    w.sync_queries().unwrap();
    check(&w, &[]);
}

#[test]
fn unplaced_awake_proxy_returns_after_kinematic_overflow() {
    let mut w = World2d::new();
    let b = w.create_body(BodyDesc2d::kinematic_at(Vec2::ZERO)).unwrap();
    let id = w
        .attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.5e38).unwrap())),
        )
        .unwrap();
    w.set_kinematic_target(b, Vec2::new(2e38, 0.), Rot2::IDENTITY)
        .unwrap();
    w.step_with_scheduler(1., &InlineScheduler).unwrap();
    assert_eq!(w.awake_bvh.active_count(), 0);
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    for replay in [false, true] {
        if replay {
            w.restore_snapshot(&snapshot).unwrap();
        }
        w.set_kinematic_target(b, Vec2::ZERO, Rot2::IDENTITY)
            .unwrap();
        w.step_with_scheduler(1., &InlineScheduler).unwrap();
        assert_eq!(w.awake_bvh.active_count(), 1);
        assert!(!w.has_unplaced_awake_proxies);
        let mut hits = Vec::new();
        w.query_aabb(
            Aabb2::new(-Vec2::ONE, Vec2::ONE),
            QueryFilter2d::ALL,
            &mut hits,
        )
        .unwrap();
        assert_eq!(hits, [id]);
    }
}

#[test]
fn rotated_offset_capsule_matches_corner_oracle() {
    use baryx_geom2d::{Box2d, Capsule2d, LinearRoundedBoxSweep2d};
    let q = Rot2 {
        cos: core::f32::consts::FRAC_1_SQRT_2,
        sin: core::f32::consts::FRAC_1_SQRT_2,
    };
    let cap = Shape2d::Capsule(
        Capsule2d::try_from_segment(
            Vec2::new(100000., -100000.),
            Vec2::new(100002., -99998.),
            0.498,
        )
        .unwrap(),
    );
    let d = -Vec2::Y * 8.;
    let sweep = LinearRoundedBoxSweep2d::new(&cap, q, d).unwrap();
    // The lower cap travels down x = 200000 cos(45°) from y = 0.
    // Intersect its center line with the circle around the top right corner.
    let x = 200000. * f64::from(q.cos);
    let r = f64::from(0.498_f32);
    let rect = Box2d::try_new(Vec2::ONE).unwrap();
    assert!(f64::from(sweep.bounds().min.x) <= x - r);
    assert!(f64::from(sweep.bounds().max.x) >= x + r);
    let center = Vec2::new(141_419.86, -4.);
    let side = x - f64::from(center.x) - 1.;
    let expected = (3. - baryx_foundation::math::sqrt_f64(r * r - side * side)) / 8.;
    let mut w = World2d::new();
    let b = w.create_body(BodyDesc2d::static_at(center)).unwrap();
    w.attach_shape(b, ShapeDesc2d::new(Shape2d::Box(rect)))
        .unwrap();
    for synced in [false, true] {
        if synced {
            w.sync_queries().unwrap();
        }
        let hit = w
            .cast_shape(&cap, Transform2 { p: Vec2::ZERO, q }, d, QueryFilter2d::ALL)
            .unwrap()
            .unwrap();
        assert!((f64::from(hit.fraction) - expected).abs() < 1.0e-7);
        assert!((f64::from(hit.contact_normal.x) - side / r).abs() < 1.0e-6);
    }
    for margin in [-1e-4, -1e-8, 0., 1e-8, 1e-4] {
        let offset = DVec2::new(x - 1. - r + margin, -4.);
        let result = sweep.cast_box(rect, offset);
        if margin.abs() < 1e-6 {
            assert!(result.is_none());
        } else if margin < 0. {
            assert_eq!(result, Some(None));
        } else {
            let reach = baryx_foundation::math::sqrt_f64(r * r - (r - margin) * (r - margin));
            let hit = result.unwrap().unwrap();
            assert!((f64::from(hit.fraction) - (3. - reach) / 8.).abs() < 1e-7);
        }
    }
}

#[test]
fn recycled_roots_transaction_and_aborted_step() {
    let mut w = World2d::new();
    let mut snap = World2dSnapshot::default();
    assert_eq!(
        w.restore_snapshot(&snap),
        Err(PhysicsError::InvalidParameter)
    );
    let id = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(id, circle()).unwrap();
    let mut joints = Arc::default();
    w.joints.capture_into(&mut joints);
    let mut contacts = Arc::default();
    w.sleeping_contacts.capture_into(&mut contacts);
    w.capture_snapshot(&mut snap);
    assert_eq!(Arc::strong_count(&joints), 3);
    assert_eq!(Arc::strong_count(&contacts), 3);
    w.recycle_snapshot(&mut snap);
    assert_eq!(Arc::strong_count(&joints), 2);
    assert_eq!(Arc::strong_count(&contacts), 2);
    assert_eq!(Arc::strong_count(&w.compounds), 1);
    let other = w.create_body(BodyDesc2d::static_at(Vec2::X * 0.9)).unwrap();
    w.attach_shape(other, circle()).unwrap();
    w.step(1. / 60.).unwrap();
    let candidates = w.candidate_pairs.clone();
    assert!(!candidates.is_empty());
    assert!(
        w.try_sync_transaction(|world| {
            world.candidate_pairs.clear();
            Err::<(), _>(())
        })
        .is_err()
    );
    assert_eq!(w.candidate_pairs, candidates);
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut step = w.begin_step(1. / 60.).unwrap();
    assert!(step.continue_step_batched(0).unwrap());
    step.abort_step().unwrap();
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
}

#[test]
fn material_geometry_and_checked_mobility() {
    let mut w = World2d::new();
    let id = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let mut d = circle();
    d.user_data = u64::MAX;
    d.local_transform.p = Vec2::X;
    d.material_id = 9;
    let shape = w.attach_shape(id, d).unwrap();
    assert!(matches!(
        w.query_view(),
        Err(PhysicsError::InvalidParameter)
    ));
    w.sync_queries().unwrap();
    w.query_view().unwrap();
    w.set_shape_tangent_speed(shape, 4.).unwrap();
    w.set_shape_material(shape, 0.5, 0.2, 0.3).unwrap();
    w.replace_shape(shape, Shape2d::Circle(Circle2d::try_new(1.).unwrap()))
        .unwrap();
    let d = w.shape(shape).unwrap();
    assert_eq!(
        (
            d.friction,
            d.restitution,
            d.rolling_resistance,
            d.tangent_speed
        ),
        (0.5, 0.2, 0.3, 4.)
    );
    assert_eq!(
        (d.local_transform.p, d.user_data, d.material_id),
        (Vec2::X, u64::MAX, 9)
    );
    assert!(w.query_view().is_err());
    assert_eq!(
        w.inverse_mass_at_point(id, Vec2::X, Vec2::X * 3.),
        w.inverse_mass_at_point(id, Vec2::X, Vec2::X)
    );
    assert_eq!(
        w.try_inverse_mass_at_point(id, Vec2::ZERO, Vec2::ZERO),
        Err(PhysicsError::InvalidParameter)
    );
    w.set_body_sleeping(id, true).unwrap();
    assert_eq!(w.body_sleep_time(id), Some(w.config.sleep_time_threshold));
    w.step(1. / 60.).unwrap();
    assert!(
        w.moved_bodies()
            .iter()
            .any(|m| m.body_id == id && m.went_to_sleep)
    );
    w.set_body_velocity(id, Vec2::ZERO, 0.).unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
    let semantic = |w: &World2d| w.state_digest(DigestMode::Semantic).unwrap();
    let before = semantic(&w);
    w.set_gravity(Vec2::X).unwrap();
    assert_ne!(before, semantic(&w));
    let before = semantic(&w);
    w.set_body_type(id, BodyType::Kinematic).unwrap();
    assert_ne!(before, semantic(&w));
    for kind in [BodyType::Kinematic, BodyType::Static, BodyType::Dynamic] {
        w.set_body_type(id, kind).unwrap();
        if kind == BodyType::Dynamic {
            w.set_body_enabled(id, false).unwrap();
        }
        let err = Err(PhysicsError::InvalidParameter);
        if kind != BodyType::Kinematic {
            assert_eq!(w.set_body_velocity(id, Vec2::X, 0.), err);
        }
        assert_eq!(w.apply_force(id, Vec2::X), err);
        assert_eq!(w.apply_impulse(id, Vec2::X), err);
        assert_eq!(w.apply_force_at_point(id, Vec2::X, Vec2::ZERO), err);
        assert_eq!(w.apply_impulse_at_point(id, Vec2::X, Vec2::ZERO), err);
        assert_eq!(w.apply_torque(id, 1.), err);
        assert_eq!(w.apply_angular_impulse(id, 1.), err);
        assert_eq!(w.set_body_gravity_scale(id, 1.), err);
        assert_eq!(w.set_body_damping(id, 0., 0.), err);
        assert_eq!(w.set_body_bullet(id, true), err);
        assert_eq!(w.set_body_can_sleep(id, true), err);
        assert_eq!(w.set_body_mass_properties(id, 1., Vec2::ZERO, 1.), err);
    }
}

#[test]
fn soft_sleep_correction_enters_awake_sensor() {
    let mut w = World2d::new();
    let id = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(id, circle()).unwrap();
    let sensor = w
        .create_body(BodyDesc2d::kinematic_at(Vec2::X * 1.02))
        .unwrap();
    let mut d = circle();
    d.is_sensor = true;
    w.attach_shape(sensor, d).unwrap();
    w.set_body_sleeping(id, true).unwrap();
    w.sync_queries().unwrap();
    w.reconcile_body_state(
        id,
        Transform2 {
            p: Vec2::X * 0.05,
            q: Rot2::IDENTITY,
        },
        Vec2::ZERO,
        0.,
        Default::default(),
    )
    .unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
}

#[test]
fn checked_combiner_and_wide_hook_latch() {
    struct Hook;
    impl PhysicsHooks2d for Hook {
        fn ordered_pre_solve(&self, _: ContactContext2d, _: &mut SolverContact2d, latch: &mut u64) {
            *latch = u64::MAX;
        }
    }
    let mut w = World2d::new();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::static_at(Vec2::X * 0.9)).unwrap();
    let mut d = circle();
    d.user_data = u64::MAX;
    let x = w.attach_shape(a, d).unwrap();
    let y = w.attach_shape(b, circle()).unwrap();
    w.set_friction_combiner(Some(|_, a, _, b| {
        assert_eq!((a, b), (u64::MAX, 0));
        f32::NAN
    }))
    .unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(w.step(1. / 60.), Err(PhysicsError::NonFinite));
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    w.set_friction_combiner(Some(|_, _, _, _| -1.)).unwrap();
    assert_eq!(w.step(1. / 60.), Err(PhysicsError::InvalidParameter));
    w.set_friction_combiner(None).unwrap();
    w.set_restitution_combiner(Some(|_, _, _, _| 1.1)).unwrap();
    assert_eq!(w.step(1. / 60.), Err(PhysicsError::InvalidParameter));
    w.set_restitution_combiner(None).unwrap();
    w.step_with_hooks(1. / 60., &InlineScheduler, &Hook)
        .unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut dst = World2d::new();
    dst.decode_binary_state(&bytes).unwrap();
    assert_eq!(dst.one_way_latch(x, y), u64::MAX);
}
