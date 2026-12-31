//! Host editing, inspection, and exchange layout regressions.
use baryx_3d::*;
use baryx_foundation::{
    bvh::{Bvh4Leaf3d, StaticChunkBvh4_3d},
    hash::CanonicalHasher,
    math::SymMat3,
};

const DT: f32 = 1. / 60.;

fn ball() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()))
}

fn pair(sensor: bool) -> (World3d, BodyId, BodyId, ShapeId, ShapeId) {
    let mut world = World3d::new();
    let ground = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let body = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.99))
        .unwrap();
    let mut surface = ball();
    surface.is_sensor = sensor;
    let floor = world.attach_shape(ground, surface).unwrap();
    let shape = world.attach_shape(body, ball()).unwrap();
    (world, ground, body, floor, shape)
}

#[test]
fn joint_parameter_edit_rebuilds_collision_exclusions() {
    let (mut world, ground, body, floor, shape) = pair(false);
    let mut desc = JointDesc3d::distance(ground, body, JointFrame3d::default(), 0., 2.);
    desc.collide_connected = false;
    let joint = world.create_joint(desc).unwrap();
    for enabled in [false, true, false, true] {
        desc.collide_connected = enabled;
        world.set_joint_parameters(joint, desc).unwrap();
        world.step(DT).unwrap();
        assert_eq!(world.contact_impulse(floor, shape, 0).is_some(), enabled);
    }
}

#[derive(Clone)]
struct Block {
    endpoints: [BodyId; 1],
    support: BodyId,
    value: u32,
}
impl UserConstraint for Block {
    fn bodies(&self) -> &[BodyId] {
        &self.endpoints
    }
    fn prepare_step(&mut self, _: &mut ConstraintStageContext<'_>) {}
    fn solve_rows(&mut self, _: &mut ConstraintStageContext<'_>) {}
}
impl UserConstraint3d for Block {
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
        (Vec3::X, Vec3::ZERO)
    }
    fn prevents_sleep(&self) -> bool {
        false
    }
    fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        out.push(self.support);
    }
    fn encode_deterministic(&self, hash: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        hash.push_u32(self.value);
        Ok(())
    }
}

#[test]
fn retiring_custom_block_wakes_endpoints_and_supports() {
    let mut world = World3d::new();
    let [body, support] = [Vec3::ZERO, Vec3::X * 3.].map(|position| {
        let id = world.create_body(BodyDesc3d::dynamic_at(position)).unwrap();
        world.attach_shape(id, ball()).unwrap();
        id
    });
    let id = world
        .register_user_constraint(Block {
            endpoints: [body],
            support,
            value: 0,
        })
        .unwrap();
    world.user_constraint_mut::<Block>(id).unwrap().value = 19;
    assert_eq!(world.user_constraint::<Block>(id).unwrap().value, 19);
    assert!(world.user_constraint::<u32>(id).is_none());
    world.reserve_rollback_capacity(8, 8, 16, 16).unwrap();
    world.step(DT).unwrap();
    for member in [body, support] {
        world.set_body_sleeping(member, true).unwrap();
    }
    world.remove_user_constraint(id).unwrap();
    assert!(world.user_constraint::<Block>(id).is_none());
    for member in [body, support] {
        assert_eq!(world.is_body_awake(member), Some(true));
    }
}

#[test]
fn soft_correction_detects_support_loss_penetration_and_sensor_exit() {
    for (sensor, delta) in [(false, 0.05), (false, -0.05), (true, 0.05)] {
        let (mut world, _, body, _, _) = pair(sensor);
        world.step(DT).unwrap();
        world.set_body_sleeping(body, true).unwrap();
        let mut pose = world.body_transform(body).unwrap();
        pose.p += Vec3::Y * delta;
        let result = world
            .reconcile_body_state(
                body,
                pose,
                Vec3::ZERO,
                Vec3::ZERO,
                ReconcilePolicy::default(),
            )
            .unwrap();
        assert_eq!(result, ReconcileOutcome::SoftReconciled);
        assert_eq!(
            world.is_body_awake(body),
            Some(true),
            "sensor={sensor}, delta={delta}"
        );
    }
}

#[test]
fn sleeping_sensor_exits_an_awake_visitor() {
    let mut world = World3d::new();
    let owner = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    let visitor = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::X * 0.99))
        .unwrap();
    let mut sensor = ball();
    sensor.is_sensor = true;
    world.attach_shape(owner, sensor).unwrap();
    world.attach_shape(visitor, ball()).unwrap();
    world.step(DT).unwrap();
    world.set_body_sleeping(owner, true).unwrap();
    assert_eq!(world.is_body_awake(visitor), Some(true));
    let mut pose = world.body_transform(owner).unwrap();
    pose.p.x -= 0.05;
    world
        .reconcile_body_state(
            owner,
            pose,
            Vec3::ZERO,
            Vec3::ZERO,
            ReconcilePolicy::default(),
        )
        .unwrap();
    assert_eq!(world.is_body_awake(owner), Some(true));
}

#[test]
fn mass_override_survives_sensor_and_filter_edits() {
    let (mut world, _, body, _, shape) = pair(false);
    world
        .set_body_mass_properties(
            body,
            4.,
            Vec3::X * 0.1,
            SymMat3::from_diagonal(Vec3::splat(2.)),
        )
        .unwrap();
    let original = world.body_mobility_world(body).unwrap();
    let mut sensor = ball();
    sensor.is_sensor = true;
    let id = world.attach_shape(body, sensor).unwrap();
    assert_eq!(world.body_mobility_world(body), Some(original));
    world.detach_shape(id).unwrap();
    assert_eq!(world.body_mobility_world(body), Some(original));
    world
        .set_shape_filter(shape, CollisionFilter::new(1, 2))
        .unwrap();
    assert_eq!(world.body_mobility_world(body), Some(original));
}

#[test]
fn host_edits_normalize_gravity_and_diff_empty_compounds() {
    let make = |scale| {
        let mut world = World3d::new();
        let mut desc = BodyDesc3d::dynamic_at(Vec3::ZERO);
        desc.gravity_scale = scale;
        let id = world.create_body(desc).unwrap();
        (world, id)
    };
    let (mut world, id) = make(1.0e-25);
    let (reference, _) = make(0.);
    assert!(diff_world_state_3d(&world, &reference).is_none());
    world.set_body_gravity_scale(id, -1.0e-25).unwrap();
    assert!(diff_world_state_3d(&world, &reference).is_none());
    world
        .attach_mutable_compound(id, &MutableCompoundShape3d::new())
        .unwrap();
    assert!(matches!(
        diff_world_state_3d(&world, &reference),
        Some(WorldStateDiff3d::GlobalField {
            field: "compounds.len",
            ..
        })
    ));
}

#[test]
fn repeated_platform_policy_keeps_drop_request_and_touching_wakes() {
    let (mut world, ground, body, floor, _) = pair(false);
    world
        .set_one_way_surface(floor, Some(OneWaySurface3d { normal: Vec3::Y }))
        .unwrap();
    world.step(DT).unwrap();
    world.set_body_sleeping(body, true).unwrap();
    world.wake_touching(ground).unwrap();
    assert_eq!(world.is_body_awake(body), Some(true));
    world.request_drop_through(body, floor).unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    world
        .set_one_way_surface(
            floor,
            Some(OneWaySurface3d {
                normal: Vec3::Y * 2.,
            }),
        )
        .unwrap();
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
    for _ in 0..40 {
        world.step(DT).unwrap();
    }
    assert!(world.body_transform(body).unwrap().p.y < 0.);
}

#[derive(Default)]
struct Lines(Vec<(Vec3, Vec3, u32)>);
impl DebugDraw3d for Lines {
    fn line(&mut self, start: Vec3, end: Vec3, color: u32) {
        self.0.push((start, end, color));
    }
    fn point(&mut self, _: Vec3, _: f32, _: u32) {}
}
struct Belt;
impl PhysicsHooks3d for Belt {
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::All
    }
    fn modify_solver_contacts(&self, edit: &mut SolverContact3d) {
        edit.surface_motion.linear = Vec3::X * 2.;
    }
}

#[test]
fn streaming_contact_and_motion_layers_are_opt_in() {
    let (mut world, _, _, _, _) = pair(false);
    let leaf = Bvh4Leaf3d {
        bounds: Aabb3::new(Vec3::splat(-1.), Vec3::splat(1.)),
        leaf_id: 5,
        tie_key: 7,
        filter: CollisionFilter::ALL,
    };
    world
        .mount_static_chunk(StaticChunkBvh4_3d::prepare(
            DVec3::new(8., 0., 0.),
            vec![leaf],
        ))
        .unwrap();
    world
        .step_with_hooks(DT, &baryx_3d::InlineScheduler, &Belt)
        .unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let render = |flags| {
        let mut lines = Lines::default();
        world.debug_draw(flags, &mut lines);
        lines.0
    };
    assert!(render(DebugDrawFlags::default()).is_empty());
    let chunk = render(DebugDrawFlags {
        streaming_chunks: true,
        ..Default::default()
    });
    assert_eq!(chunk.len(), 12);
    assert!(
        chunk
            .iter()
            .all(|(start, end, _)| start.x >= 7. && end.x <= 9.)
    );
    let velocity = render(DebugDrawFlags {
        surface_motion: true,
        ..Default::default()
    });
    assert!(
        velocity
            .iter()
            .any(|(start, end, _)| end.x - start.x > 0.49)
    );
    let impulse = render(DebugDrawFlags {
        contact_impulses: true,
        ..Default::default()
    });
    assert!(impulse.iter().any(|line| line.2 == 0xffca28ff));
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
    let mut snapshot = World3dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    world.restore_snapshot(&snapshot).unwrap();
    let mut restored = Lines::default();
    world.debug_draw(
        DebugDrawFlags {
            surface_motion: true,
            ..Default::default()
        },
        &mut restored,
    );
    assert!(restored.0.is_empty());
}

#[test]
fn fracture_bond_heatmap_uses_relative_endpoints() {
    let mut world = World3d::new();
    let parent = world
        .create_body(BodyDesc3d::static_at(Vec3::X * 10.))
        .unwrap();
    let chunks = [0., 1.].map(|offset| {
        let mut shape = ball();
        shape.local_transform.p = Vec3::X * offset;
        FractureChunkDesc3d {
            shape,
            anchored: true,
        }
    });
    let bond = FractureBondDesc3d {
        a: 0,
        b: 1,
        centroid: Vec3::X * 0.5,
        normal: Vec3::X,
        area: 1.,
        strength: 2.,
        impulse_threshold: 0.,
    };
    let asset = FractureAsset3d::new(chunks.to_vec(), vec![bond]).unwrap();
    let mut fracture = FractureSystem3d::attach(&mut world, parent, asset.into()).unwrap();
    for (step, color) in [0x00ff00ff, 0xffff00ff, 0xff0000ff].into_iter().enumerate() {
        if step > 0 {
            fracture
                .apply_damage(
                    &mut world,
                    &mut [FractureDamageEvent3d {
                        chunk: 0,
                        point: bond.centroid,
                        impulse: Vec3::X,
                        radius: 0.,
                    }],
                )
                .unwrap();
        }
        let mut lines = Lines::default();
        fracture.debug_draw(&world, DVec3::new(10., 0., 0.), &mut lines);
        assert_eq!(lines.0, [(Vec3::ZERO, Vec3::X, color)]);
    }
}

#[test]
fn stable_categories_and_exchange_offsets() {
    use baryx_core::events::{JointBrokenEvent, SensorEvent};
    use std::mem::{offset_of, size_of};
    const INVALID: u32 = PhysicsError::InvalidHandle.category_code();
    assert_eq!(INVALID, 1);
    assert_eq!(PhysicsError::BinaryCapabilityMissing.category_code(), 10);
    assert_eq!(size_of::<BodyId>(), 8);
    assert_eq!(offset_of!(SensorEvent, entered), 32);
    assert_eq!(offset_of!(JointBrokenEvent, torque), 28);
    assert_eq!(offset_of!(ContactImpulse3d, friction), 32);
    assert_eq!(offset_of!(SurfaceMotion3d, reference_offset), 24);
    assert_eq!(offset_of!(ContactMassScale3d, inv_inertia), 8);
}
