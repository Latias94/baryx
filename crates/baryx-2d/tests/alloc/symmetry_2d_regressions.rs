//! 2D API and runtime symmetry regressions.
use baryx_2d::{
    foundation::{
        binary::{WorldKind, decode_frame, encode_frame},
        hash::{CanonicalHasher, DeterminismStage},
    },
    *,
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU8, Ordering::SeqCst},
};

const DT: f32 = 1. / 60.;
fn disk() -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()))
}
fn empty() -> World2d {
    World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap()
}
fn pose(position: Vec2) -> Transform2 {
    Transform2 {
        p: position,
        q: Rot2::IDENTITY,
    }
}
fn bytes(world: &World2d) -> Vec<u8> {
    let mut out = Vec::new();
    world.encode_binary_state(&mut out).unwrap();
    out
}
fn edit_section(frame: &[u8], tag: &[u8; 4], edit: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    let decoded = decode_frame(frame, WorldKind::World2d, BinaryLimits::default()).unwrap();
    let mut payload = decoded.payload.to_vec();
    let mut start = 0;
    loop {
        let length =
            u64::from_le_bytes(payload[start + 8..start + 16].try_into().unwrap()) as usize;
        let data = start + 16;
        if &payload[start..start + 4] == tag {
            let mut section = payload[data..data + length].to_vec();
            edit(&mut section);
            payload[start + 8..data].copy_from_slice(&(section.len() as u64).to_le_bytes());
            payload.splice(data..data + length, section);
            break;
        }
        start = data + length;
    }
    let mut out = Vec::new();
    encode_frame(
        &mut out,
        WorldKind::World2d,
        decoded.required_capabilities,
        &payload,
    )
    .unwrap();
    out
}

#[derive(Clone)]
struct Shared {
    id: u32,
    value: Arc<AtomicU8>,
    order: Arc<Mutex<Vec<u32>>>,
}
impl RollbackParticipant<Vec2> for Shared {
    fn validate_state(&self, data: &[u8]) -> Result<(), PhysicsError> {
        match data {
            [9] if self.id == 2 => Err(PhysicsError::InvalidParameter),
            [_] => Ok(()),
            _ => Err(PhysicsError::BinaryMalformed),
        }
    }
    fn capture_state(&self, out: &mut Vec<u8>) {
        out.push(self.value.load(SeqCst));
    }
    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        hasher.push_u32(self.value.load(SeqCst).into());
    }
    fn shift_origin(&mut self, _delta: Vec2) -> Result<(), PhysicsError> {
        self.value.fetch_add(1, SeqCst);
        if self.id == 2 {
            return Err(PhysicsError::NonFinite);
        }
        Ok(())
    }
    fn restore_state(&mut self, data: &[u8]) -> Result<(), PhysicsError> {
        self.value.store(data[0], SeqCst);
        self.order.lock().unwrap().push(self.id);
        if self.id == 2 && data[0] == 9 {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }
}
fn participant_atomicity() {
    let mut world = empty();
    let order = Arc::new(Mutex::new(Vec::new()));
    let values = [Arc::new(AtomicU8::new(9)), Arc::new(AtomicU8::new(9))];
    let mut participants = std::array::from_fn::<_, 2, _>(|i| Shared {
        id: i as u32 + 1,
        value: values[i].clone(),
        order: order.clone(),
    });
    let mut snapshot = World2dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    let bad = participants.each_ref().map(|p| {
        let mut v = Vec::new();
        p.capture_state(&mut v);
        v
    });
    for value in &values {
        value.store(7, SeqCst);
    }
    let wrong_digest = edit_section(&bytes(&world), b"META", |section| section[0] ^= 1);
    for value in &values {
        value.store(3, SeqCst);
    }
    let original = bytes(&world);
    let check = |world: &World2d, expected: &[u32]| {
        assert_eq!(values.each_ref().map(|value| value.load(SeqCst)), [3, 3]);
        assert_eq!(bytes(world), original);
        let mut trace = order.lock().unwrap();
        assert_eq!(trace.as_slice(), expected);
        trace.clear();
    };
    let saved = participants.each_ref().map(|p| {
        let mut v = Vec::new();
        p.capture_state(&mut v);
        v
    });
    assert!(
        participants
            .iter_mut()
            .try_for_each(|p| p.shift_origin(Vec2::Y))
            .is_err()
    );
    for (p, v) in participants.iter_mut().zip(&saved).rev() {
        p.restore_state(v).unwrap();
    }
    check(&world, &[2, 1]);
    assert!(
        participants
            .iter()
            .zip(&bad)
            .try_for_each(|(p, v)| p.validate_state(v))
            .is_err()
    );
    check(&world, &[]);
    assert!(
        participants
            .iter_mut()
            .zip(&bad)
            .try_for_each(|(p, v)| p.restore_state(v))
            .is_err()
    );
    for (p, v) in participants.iter_mut().zip(&saved).rev() {
        p.restore_state(v).unwrap();
    }
    check(&world, &[1, 2, 2, 1]);
    world.restore_snapshot(&snapshot).unwrap();
    let original = bytes(&world);
    assert_eq!(
        world.decode_binary_state(&wrong_digest),
        Err(PhysicsError::BinaryMalformed)
    );
    assert_eq!(bytes(&world), original);
}
fn binary_limits() {
    let mut world = empty();
    let owner = world.create_body(BodyDesc2d::default()).unwrap();
    world.attach_shape(owner, disk()).unwrap();
    let original = bytes(&world);
    let invalid = edit_section(&original, b"SHAP", |section| {
        let policy = 8 + 1 + 8 + 4 + 13 + 2;
        assert_eq!(section[policy], 0);
        section[policy] = 1;
        section.splice(
            policy + 1..policy + 1,
            [0.0f32, 1., 0.01].into_iter().flat_map(f32::to_le_bytes),
        );
    });
    assert_eq!(
        world.decode_binary_state(&invalid),
        Err(PhysicsError::InvalidParameter)
    );
    for offset in [8, 16, 24] {
        let too_many = edit_section(&original, b"CNST", |section| {
            section[offset..offset + 8].copy_from_slice(&2u64.to_le_bytes())
        });
        assert_eq!(
            world.decode_binary_state_with_limits(
                &too_many,
                BinaryLimits {
                    max_shapes: 1,
                    ..Default::default()
                }
            ),
            Err(PhysicsError::CapacityExceeded)
        );
    }
    let combined = edit_section(&original, b"CNST", |section| {
        const CONTACT_BYTES: usize = 164;
        section[8..16].copy_from_slice(&1u64.to_le_bytes());
        section[16..24].copy_from_slice(&1u64.to_le_bytes());
        section.splice(16..16, [0; CONTACT_BYTES]);
    });
    assert_eq!(
        world.decode_binary_state_with_limits(
            &combined,
            BinaryLimits {
                max_shapes: 1,
                ..Default::default()
            }
        ),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(bytes(&world), original);
}
fn checked_poses_and_sleep() {
    let mut world = empty();
    let zero = Rot2 { cos: 0., sin: 0. };
    assert_eq!(
        world.create_body(BodyDesc2d {
            rotation: zero,
            ..Default::default()
        }),
        Err(PhysicsError::InvalidParameter)
    );
    let body = world.create_body(BodyDesc2d::default()).unwrap();
    let invalid = Transform2 {
        p: Vec2::ZERO,
        q: zero,
    };
    assert!(
        world
            .attach_shape(body, {
                let mut desc = disk();
                desc.local_transform = invalid;
                desc
            })
            .is_err()
    );
    world.attach_shape(body, disk()).unwrap();
    let original = bytes(&world);
    assert!(world.sync_body_transform(body, invalid, false).is_err());
    let extreme = pose(Vec2::X * f32::MAX);
    assert!(world.sync_body_transform(body, extreme, false).is_err());
    assert!(
        world
            .reconcile_body_state(body, extreme, Vec2::ZERO, 0., Default::default())
            .is_err()
    );
    assert!(world.shift_origin(-extreme.p).is_err());
    assert_eq!(bytes(&world), original);
    let ray = Ray2d {
        origin: Vec2::ZERO,
        dir: Vec2::ZERO,
        max_t: 5.,
    };
    assert!(world.cast_ray(ray, QueryFilter2d::ALL).is_err());
    world.sync_queries().unwrap();
    assert!(world.cast_ray(ray, QueryFilter2d::ALL).is_err());
    world.set_body_sleeping(body, true).unwrap();
    for (position, outcome) in [
        (Vec2::ZERO, ReconcileOutcome::Skipped),
        (Vec2::X * 0.001, ReconcileOutcome::SoftReconciled),
    ] {
        assert_eq!(
            world.reconcile_body_state(
                body,
                pose(position),
                Vec2::Y * 0.001,
                0.001,
                Default::default()
            ),
            Ok(outcome)
        );
        assert_eq!(world.body_velocity(body), Some((Vec2::ZERO, 0.)));
        assert_eq!(world.is_body_awake(body), Some(false));
    }
    world.apply_force_at_point(body, Vec2::Y, Vec2::X).unwrap();
    world.clear_body_forces(body).unwrap();
    world.step(DT).unwrap();
    assert!(world.moved_bodies()[0].woke_up);
    assert_eq!(world.body_velocity(body), Some((Vec2::ZERO, 0.)));
    let frozen = bytes(&world);
    let mut restored = empty();
    restored.decode_binary_state(&frozen).unwrap();
    assert_eq!(bytes(&restored), frozen);
    assert!(restored.moved_bodies()[0].woke_up);
    world.step(DT).unwrap();
    assert!(!world.moved_bodies()[0].woke_up);
}
#[derive(Clone)]
struct Support {
    owners: [BodyId; 1],
    support: BodyId,
}
impl UserConstraint for Support {
    fn bodies(&self) -> &[BodyId] {
        &self.owners
    }
}
impl UserConstraint2d for Support {
    fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        out.push(self.support);
    }
    fn prevents_sleep(&self) -> bool {
        false
    }
    fn jacobian(&self, _row: usize, _body: BodyId) -> (Vec2, f32) {
        (Vec2::X, 0.)
    }
    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        hasher.push_u64(self.support.raw());
        Ok(())
    }
}
fn wake_sources() {
    let mut world = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            sleep_time_threshold: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    let anchor = world
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    let body = world.create_body(BodyDesc2d::default()).unwrap();
    let joint = world
        .create_joint(
            JointDesc2d::revolute(anchor, body, Vec2::ZERO, Vec2::ZERO).with_user_data(42),
        )
        .unwrap();
    assert_eq!(world.joint_user_data(joint), Some(42));
    world.set_joint_user_data(joint, 16).unwrap();
    assert_eq!(world.joint_user_data(joint), Some(16));
    world
        .set_joint_spring(
            joint,
            Some(JointSpring2d {
                max_effort: Some(1e-6),
                ..JointSpring2d::new(1., 1., 0.8)
            }),
        )
        .unwrap();
    world.step(DT).unwrap();
    assert_eq!(world.is_body_awake(body), Some(true));
    world.set_joint_spring_limits(joint, Some(0.)).unwrap();
    world.step(DT).unwrap();
    assert_eq!(world.is_body_awake(body), Some(false));
    world
        .sync_body_transform(anchor, pose(Vec2::Y), false)
        .unwrap();
    assert_eq!(world.is_body_awake(body), Some(true));
    world.set_body_sleeping(body, true).unwrap();
    world.reset_joint_warm_start(joint).unwrap();
    assert_eq!(world.is_body_awake(body), Some(true));
    let support = world.create_body(BodyDesc2d::default()).unwrap();
    let custom = world
        .register_user_constraint(Support {
            owners: [body],
            support,
        })
        .unwrap();
    world.step(DT).unwrap();
    world.set_body_sleeping(support, true).unwrap();
    world.remove_user_constraint(custom).unwrap();
    assert_eq!(world.is_body_awake(support), Some(true));
}
fn warm_digest(parked_dt: f32, joint: bool) -> [u8; 32] {
    let mut world = World2d::try_with_config(
        -Vec2::Y * 10.,
        SolverConfig {
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap();
    let anchor = world
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    let body = world.create_body(BodyDesc2d::dynamic_at(Vec2::Y)).unwrap();
    let ground = world.attach_shape(anchor, disk()).unwrap();
    let ball = world.attach_shape(body, disk()).unwrap();
    if joint {
        world
            .create_joint(JointDesc2d::revolute(anchor, body, Vec2::Y, Vec2::ZERO))
            .unwrap();
    }
    for _ in 0..3 {
        world.step(DT).unwrap();
    }
    world.set_body_sleeping(body, true).unwrap();
    world.step(parked_dt).unwrap();
    assert_eq!(world.is_body_awake(body), Some(false));
    if !joint {
        assert_eq!(world.manifold_count(ball, ground), 1);
        assert!(world.contact_impulse(ground, ball, 0).unwrap().load > 0.);
    }
    world.wake_body(body).unwrap();
    world.step(DT * 0.75).unwrap();
    world
        .last_determinism_log()
        .entries()
        .iter()
        .find(|entry| entry.stage == DeterminismStage::PostWarmStart)
        .unwrap()
        .digest
}
fn fixture_edits() {
    let mut world = empty();
    let anchor = world
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    let surface = world.attach_shape(anchor, disk()).unwrap();
    world
        .set_one_way_surface(
            surface,
            Some(OneWaySurface2d {
                normal: Vec2::Y,
                tolerance: 0.01,
            }),
        )
        .unwrap();
    let body = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::X * 3.))
        .unwrap();
    let solid = world.attach_shape(body, disk()).unwrap();
    let sensor = world.attach_shape(body, disk()).unwrap();
    world.set_shape_sensor(sensor, true).unwrap();
    world
        .set_body_mass_properties(body, 4., Vec2::ZERO, 2.)
        .unwrap();
    let mobility = world.body_mobility_world(body);
    let filter = CollisionFilter {
        memberships: 1,
        filters: 3,
    };
    world.set_shape_filter(solid, filter).unwrap();
    world.set_shape_density(sensor, 7.).unwrap();
    world
        .set_shape_local_transform(sensor, pose(Vec2::Y))
        .unwrap();
    world.set_shape_tangent_speed(solid, 2.).unwrap();
    assert_eq!(world.body_mobility_world(body), mobility);
    assert_eq!(world.shape(solid).unwrap().filter, filter);
    assert_eq!(world.shape(solid).unwrap().tangent_speed, 2.);
    assert_eq!(world.shape(sensor).unwrap().density, 7.);
    world.set_body_sleeping(body, true).unwrap();
    world
        .set_shape_local_transform(surface, pose(Vec2::X * 3.))
        .unwrap();
    assert_eq!(world.is_body_awake(body), Some(true));
    world.set_shape_density(surface, 3.).unwrap();
    world.set_shape_filter(surface, filter).unwrap();
    world.set_shape_tangent_speed(surface, 2.).unwrap();
    assert!(world.set_shape_sensor(surface, true).is_err());
    world.request_drop_through(body, surface).unwrap();
    assert!(world.set_shape_density(solid, -1.).is_err());
    assert_eq!(world.body_gravity_scale(body), Some(1.));
    let callback: MaterialCombiner2d = |first, _, second, _| first + second;
    world.set_friction_combiner(Some(callback)).unwrap();
    world.set_restitution_combiner(Some(callback)).unwrap();
    assert!(std::ptr::fn_addr_eq(
        world.friction_combiner().unwrap(),
        callback
    ));
    assert!(std::ptr::fn_addr_eq(
        world.restitution_combiner().unwrap(),
        callback
    ));
}
struct Hooks;
impl PhysicsHooks2d for Hooks {
    fn hook_scope(&self) -> baryx_2d::ContactHookScope {
        baryx_2d::ContactHookScope::All
    }
    fn modify_solver_contacts(&self, _pair: ContactContext2d, contact: &mut SolverContact2d) {
        contact.friction = 0.25;
    }
}
fn queries_and_steps() {
    let mut world = empty();
    let anchor = world
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    let target = world.attach_shape(anchor, disk()).unwrap();
    world.sync_queries().unwrap();
    let shape = disk().shape;
    let options = ShapeCastOptions2d {
        extra_convex_radius: 0.25,
        ..Default::default()
    };
    let start = pose(Vec2::Y * 1.2);
    let mut hits = Vec::new();
    world
        .collide_shape(&shape, start, 0., QueryFilter2d::ALL, &mut hits)
        .unwrap();
    assert!(hits.is_empty());
    world
        .collide_shape_with_options(&shape, start, 0., QueryFilter2d::ALL, options, &mut hits)
        .unwrap();
    assert_eq!(hits[0].shape, target);
    let sweep = |accept| {
        world
            .cast_shape_nonlinear_with_options(
                &shape,
                pose(Vec2::Y * 2.),
                -Vec2::Y * 0.9,
                0.25,
                QueryFilter2d::ALL,
                options,
                |_| accept,
            )
            .unwrap()
    };
    assert_eq!(sweep(true).unwrap().shape, target);
    assert!(sweep(false).is_none());
    let body = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::Y * 0.99))
        .unwrap();
    world.attach_shape(body, disk()).unwrap();
    let mut pull = world.clone();
    world
        .step_with_options(DT, &InlineScheduler, Hooks.pair_filter(), Some(&Hooks))
        .unwrap();
    let mut session = pull
        .begin_step_with_hooks(DT, &InlineScheduler, &Hooks)
        .unwrap();
    while session.continue_step().unwrap() {}
    session.finish_step().unwrap();
    assert_eq!(bytes(&pull), bytes(&world));
}
fn checkpoints_and_blast() {
    let mut world = empty();
    let body = world.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    let shape = world.attach_shape(body, disk()).unwrap();
    world.step(DT).unwrap();
    let original = bytes(&world);
    let epoch = world.query_view().unwrap().epoch;
    let mut backup = World2dCoreCheckpoint::default();
    let mut scratch = ExplosionScratch2d::default();
    scratch.reserve(1, 1).unwrap();
    scratch.set_collect_damage(true);
    let mut exercise = || {
        let result: Result<(), _> = world.try_core_transaction(&mut backup, |trial| {
            let report = trial
                .explode_with_scratch(ExplosionDesc2d::new(Vec2::ZERO, 2., 1., 5.), &mut scratch)?;
            assert_eq!(
                report,
                ExplosionReport2d {
                    affected_bodies: 1,
                    damage_samples: 1
                }
            );
            let sample = scratch.damage_samples()[0];
            assert_eq!((sample.body, sample.shape), (body, shape));
            assert!(sample.impulse.x > 0.);
            trial.step(DT)?;
            Err(PhysicsError::InvalidParameter)
        });
        assert_eq!(result, Err(PhysicsError::InvalidParameter));
        assert_eq!(world.query_view().unwrap().epoch, epoch);
    };
    for _ in 0..6 {
        exercise();
    }
    #[cfg(feature = "std")]
    let before = crate::ALLOC.counts();
    for _ in 0..16 {
        exercise();
    }
    #[cfg(feature = "std")]
    assert_eq!(before, crate::ALLOC.counts());
    assert_eq!(bytes(&world), original);
    world
        .try_core_transaction(&mut backup, |trial| trial.set_body_gravity_scale(body, 3.))
        .unwrap();
    assert_eq!(world.body_gravity_scale(body), Some(3.));
    assert!(
        world
            .explode_with_scratch(ExplosionDesc2d::new(Vec2::ZERO, -1., 1., 5.), &mut scratch)
            .is_err()
    );
    assert!(scratch.damage_samples().is_empty());
}
#[cfg(feature = "f64-world")]
fn hybrid() {
    #[derive(Default)]
    struct Lines(Vec<Vec2>);
    impl DebugDraw2d for Lines {
        fn line(&mut self, start: Vec2, end: Vec2, _color: u32) {
            self.0.extend([start, end]);
        }
        fn point(&mut self, point: Vec2, _size: f32, _color: u32) {
            self.0.push(point);
        }
    }
    let origin = DVec2::new(1024., 0.);
    let mut world = World2dF64::try_with_origin(origin, Vec2::ZERO, Default::default()).unwrap();
    let body = world
        .create_body_f64(origin, BodyDesc2d::default())
        .unwrap();
    let shape = world.attach_shape(body, disk()).unwrap();
    let position = origin + DVec2::X;
    let transform = WorldTransform2F64 {
        p: position,
        q: Rot2::IDENTITY,
    };
    world.sync_body_transform(body, transform, false).unwrap();
    world.set_shape_filter(shape, CollisionFilter::ALL).unwrap();
    world.set_shape_sensor(shape, true).unwrap();
    world.set_shape_sensor(shape, false).unwrap();
    world
        .set_shape_local_transform(shape, Transform2::IDENTITY)
        .unwrap();
    world.set_shape_density(shape, 2.).unwrap();
    world.set_shape_tangent_speed(shape, 1.).unwrap();
    world.sync_queries().unwrap();
    assert!(world.set_origin(DVec2::X * f64::from(f32::MAX)).is_err());
    assert_eq!(world.origin(), origin);
    let mut ids = Vec::new();
    world
        .query_aabb_f64(
            position - DVec2::ONE,
            position + DVec2::ONE,
            QueryFilter2d::ALL,
            &mut ids,
        )
        .unwrap();
    assert_eq!(ids, [shape]);
    world
        .overlap_point(position, QueryFilter2d::ALL, &mut ids)
        .unwrap();
    assert_eq!(ids, [shape]);
    world
        .overlap_point_local(Vec2::X, QueryFilter2d::ALL, &mut ids)
        .unwrap();
    assert_eq!(ids, [shape]);
    assert_eq!(
        world
            .cast_ray_f64(origin, Vec2::X, f64::MAX, QueryFilter2d::ALL)
            .unwrap()
            .unwrap()
            .shape_id,
        shape
    );
    let mut sink = Lines::default();
    world.debug_draw(DebugDrawFlags::ALL, &mut sink);
    assert!(sink.0.iter().any(|point| point.x > 1024.));
    sink.0.clear();
    world.debug_draw_in_bounds(
        Some(Aabb2::new(Vec2::new(1024., -1.), Vec2::new(1026., 1.))),
        DebugDrawFlags::ALL,
        &mut sink,
    );
    assert!(!sink.0.is_empty());
    let mut hits = Vec::new();
    world
        .collide_shape_with_options(
            &disk().shape,
            transform,
            0.,
            QueryFilter2d::ALL,
            Default::default(),
            &mut hits,
        )
        .unwrap();
    assert!(!hits.is_empty());
    let cast_start = WorldTransform2F64 {
        p: origin - DVec2::X,
        ..transform
    };
    assert!(
        world
            .cast_shape_nonlinear_with_options(
                &disk().shape,
                cast_start,
                Vec2::X * 2.,
                0.1,
                QueryFilter2d::ALL,
                Default::default(),
                |_| true
            )
            .unwrap()
            .is_some()
    );
    let mut checkpoint = World2dF64CoreCheckpoint::default();
    let mut blast = ExplosionScratch2d::default();
    blast.set_collect_damage(true);
    let mut rollback = || {
        let outcome: Result<(), _> = world.try_core_transaction(&mut checkpoint, |trial| {
            trial.set_origin(position)?;
            trial.apply_force_at_point(body, Vec2::Y, origin)?;
            trial.clear_body_forces(body)?;
            trial.explode_with_scratch(ExplosionDesc2d::new(origin, 2., 1., 1.), &mut blast)?;
            assert_eq!(blast.damage_samples()[0].point, origin + DVec2::X * 0.5);
            trial.step_with_options(DT, &InlineScheduler, Hooks.pair_filter(), Some(&Hooks))?;
            Err(PhysicsError::InvalidHandle)
        });
        assert_eq!(outcome, Err(PhysicsError::InvalidHandle));
        assert_eq!(world.origin(), origin);
        assert_eq!(world.body_transform(body), Some(transform));
    };
    for _ in 0..6 {
        rollback();
    }
    #[cfg(feature = "std")]
    let before = crate::ALLOC.counts();
    for _ in 0..8 {
        rollback();
    }
    #[cfg(feature = "std")]
    assert_eq!(before, crate::ALLOC.counts());
    let mut session = world
        .begin_step_with_hooks(DT, &InlineScheduler, &Hooks)
        .unwrap();
    while session.continue_step().unwrap() {}
    session.finish_step().unwrap();
}
#[test]
fn world_2d_symmetry_and_zero_alloc() {
    #[cfg(feature = "std")]
    crate::measure();
    participant_atomicity();
    binary_limits();
    checked_poses_and_sleep();
    wake_sources();
    for joint in [false, true] {
        assert_eq!(warm_digest(DT, joint), warm_digest(DT * 2., joint));
    }
    fixture_edits();
    queries_and_steps();
    checkpoints_and_blast();
    #[cfg(feature = "f64-world")]
    hybrid();
}
