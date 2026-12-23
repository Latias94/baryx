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
