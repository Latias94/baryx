use baryx_3d::{
    ArticulationTree, Base, BodyDesc3d, Box3d, CommandBuffer3d, DigestMode, LinkBody, Shape3d,
    ShapeDesc3d, Sphere3d, Transform3, TriMesh3d, Vec3, World3d, World3dCore, WorldPos3,
};
use baryx_character::*;

const DT: f32 = 1. / 60.;
fn player<P: WorldPos3>(p: P) -> CharacterVirtual3d<P> {
    CharacterVirtual3d::new(
        CharacterSettings3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap())),
        p,
    )
    .unwrap()
}
fn block(half: Vec3) -> ShapeDesc3d {
    let mut desc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
    desc.material_id = 7;
    desc.friction = 0.85;
    desc
}
fn link<P: WorldPos3>(
    world: &mut World3dCore<P>,
    origin: P,
    desc: ShapeDesc3d,
) -> baryx_3d::ArticulationLinkId {
    world.set_gravity(Vec3::ZERO).unwrap();
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(10., Vec3::ZERO, Vec3::splat(4.))),
        Transform3::IDENTITY,
    )
    .unwrap();
    let id = world.create_articulation_at(tree, origin).unwrap();
    let link = world.articulation_link(id, 0).unwrap();
    world.attach_articulation_shape(link, desc).unwrap();
    link
}
struct Policy {
    material: u32,
    receive: bool,
    seen: bool,
}
impl<P> CharacterContactListener<Vec3, P> for Policy {
    fn validate(&mut self, c: &CharacterContact3d<P>) -> bool {
        assert_eq!(c.material, self.material);
        self.seen = true;
        true
    }
    fn contact_settings(&mut self, _: &CharacterContact3d<P>) -> CharacterContactSettings {
        CharacterContactSettings {
            can_receive_impulses: self.receive,
            ..Default::default()
        }
    }
}

#[test]
fn rigid_sweeps_report_box_and_triangle_materials() {
    for material in [7, 11] {
        let mut world = World3d::new();
        let body = world
            .create_body(BodyDesc3d::static_at(Vec3::ZERO))
            .unwrap();
        let mut desc = block(Vec3::new(0.1, 2., 2.));
        if material == 11 {
            desc.shape = Shape3d::TriMesh(
                TriMesh3d::try_new(
                    vec![
                        Vec3::new(0., -3., -3.),
                        Vec3::new(0., 0., 3.),
                        Vec3::new(0., 3., -3.),
                    ],
                    vec![[0, 1, 2]],
                )
                .unwrap()
                .with_triangle_materials(vec![11])
                .unwrap()
                .into(),
            );
        }
        world.attach_shape(body, desc).unwrap();
        let mut p = player(-Vec3::X);
        p.set_relative_velocity(Vec3::X * 120.).unwrap();
        let mut policy = Policy {
            material,
            receive: true,
            seen: false,
        };
        p.update_with(
            DT,
            Vec3::ZERO,
            &world.sync_queries().unwrap(),
            &[],
            &mut policy,
            &mut CommandBuffer3d::default(),
        )
        .unwrap();
        assert!(policy.seen && p.position().x < -0.29);
    }
}

fn door<P: WorldPos3>(mut world: World3dCore<P>, origin: P) {
    let id = link(&mut world, origin, block(Vec3::new(0.1, 2., 2.)));
    for _ in 0..180 {
        world.step(DT).unwrap();
    }
    assert_eq!(
        world.is_articulation_sleeping(id.articulation()),
        Some(true)
    );
    let mut p = player(origin.add_f32(-Vec3::X));
    p.set_relative_velocity(Vec3::X * 120.).unwrap();
    let mut snapshot = Default::default();
    world.capture_snapshot(&mut snapshot);
    let mut state = Vec::new();
    p.capture_state(&mut state);
    let mut replay = |receive| {
        world.restore_snapshot(&snapshot).unwrap();
        p.restore_state(&state).unwrap();
        let mut commands = CommandBuffer3d::default();
        let mut policy = Policy {
            material: 7,
            receive,
            seen: false,
        };
        p.update_with(
            DT,
            Vec3::ZERO,
            &world.sync_queries().unwrap(),
            &[],
            &mut policy,
            &mut commands,
        )
        .unwrap();
        world
            .apply_batch_ordered(core::slice::from_mut(&mut commands))
            .unwrap();
        let once = world.articulation_link_velocity(id).unwrap();
        world
            .apply_batch_ordered(core::slice::from_mut(&mut commands))
            .unwrap();
        assert_eq!(once, world.articulation_link_velocity(id).unwrap());
        assert!(policy.seen && p.position().sub_to_f32(origin).x < -0.39);
        assert_eq!(
            world.articulation_link_velocity(id).unwrap().linear.x > 0.01,
            receive
        );
        assert_eq!(
            world.is_articulation_sleeping(id.articulation()),
            Some(!receive)
        );
        let mut result = Vec::new();
        p.capture_state(&mut result);
        p.restore_state(&result).unwrap();
        (
            result,
            world.state_digest(DigestMode::ExactInternal).unwrap(),
        )
    };
    replay(false);
    assert_eq!(replay(true), replay(true));
}
fn bridge<P: WorldPos3>(mut world: World3dCore<P>, origin: P) {
    let id = link(&mut world, origin, block(Vec3::new(3., 0.2, 3.)));
    world
        .apply_articulation_link_impulse(id, origin, Vec3::X * 10., Vec3::ZERO)
        .unwrap();
    let mut p = player(origin.add_f32(Vec3::Y * 0.52));
    p.refresh_contacts(&world.sync_queries().unwrap()).unwrap();
    assert_eq!(p.ground_state(), GroundState::OnGround);
    assert_eq!(p.ground_material(), 7);
    let contact = p.ground_contact().unwrap();
    assert_eq!(
        contact.target_3d(&world),
        Some(baryx_3d::QueryTarget3d::ArticulationLink(id))
    );
    assert_eq!(contact.friction_3d(&world), Some(0.85));
    let mut state = Vec::new();
    p.capture_state(&mut state);
    let mut snapshot = Default::default();
    world.capture_snapshot(&mut snapshot);
    let mut ride = || {
        world.restore_snapshot(&snapshot).unwrap();
        p.restore_state(&state).unwrap();
        let mut commands = CommandBuffer3d::default();
        for _ in 0..30 {
            p.update(
                DT,
                Vec3::ZERO,
                &world.sync_queries().unwrap(),
                &mut commands,
            )
            .unwrap();
            world
                .apply_batch_ordered(core::slice::from_mut(&mut commands))
                .unwrap();
            world.step(DT).unwrap();
            assert_eq!(p.ground_state(), GroundState::OnGround);
            assert!(
                (p.position()
                    .sub_to_f32(world.articulation_link_pose(id).unwrap().p)
                    .x)
                    .abs()
                    < 1e-4
            );
        }
        assert!(p.position().sub_to_f32(origin).x > 0.45);
        (
            p.state_digest(),
            world.state_digest(DigestMode::ExactInternal).unwrap(),
        )
    };
    assert_eq!(ride(), ride());
}
#[test]
fn articulated_door_push_wake_listener_and_replay() {
    door(World3d::new(), Vec3::ZERO);
    #[cfg(feature = "f64-world")]
    door(
        baryx_3d::World3dF64::new(),
        baryx_3d::DVec3::new(1e9, 0., 0.),
    );
}
#[test]
fn articulated_bridge_carries_character_in_both_precisions() {
    bridge(World3d::new(), Vec3::ZERO);
    #[cfg(feature = "f64-world")]
    bridge(
        baryx_3d::World3dF64::new(),
        baryx_3d::DVec3::new(1e9, 0., 0.),
    );
}

#[test]
fn pivot_rotation_reports_fixture_material() {
    for articulated in [false, true] {
        let mut world = World3d::new();
        let position = Vec3::new(1.4, 0., -1.4);
        let desc = block(Vec3::splat(0.15));
        if articulated {
            link(&mut world, position, desc);
        } else {
            let body = world.create_body(BodyDesc3d::static_at(position)).unwrap();
            world.attach_shape(body, desc).unwrap();
        }
        let mut settings =
            CharacterSettings3d::new(Shape3d::Sphere(Sphere3d::try_new(0.12).unwrap()));
        settings.shape_offset = Vec3::X * 2.;
        let mut p = CharacterVirtual3d::new(settings, Vec3::ZERO).unwrap();
        let mut policy = Policy {
            material: 7,
            receive: true,
            seen: false,
        };
        let input = CharacterMotionInput3d {
            root_delta: Transform3 {
                p: Vec3::ZERO,
                q: baryx_3d::Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2),
            },
            ..Default::default()
        };
        p.update_with_root_motion_with(
            DT,
            Vec3::ZERO,
            input,
            &world.sync_queries().unwrap(),
            &[],
            &mut policy,
            &mut CommandBuffer3d::default(),
        )
        .unwrap();
        assert!(policy.seen);
    }
}

#[cfg(feature = "std")]
#[test]
fn hinged_child_receives_torque_and_reports_witness_velocity() {
    use baryx_3d::{ArticulationJoint, JointState, ResidentThreadPool, SimdMode};
    let run = |mode, workers| {
        let mut world = World3d::new();
        let mut config = *world.config();
        config.simd_mode = mode;
        world.set_config(config).unwrap();
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        tree.add_link(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(10., Vec3::Z, Vec3::splat(4.)),
            ArticulationJoint::Revolute {
                axis: Vec3::Y,
                limits: None,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
        let tree = world.create_articulation(tree).unwrap();
        let child = world.articulation_link(tree, 1).unwrap();
        let mut panel = block(Vec3::new(0.1, 1., 1.));
        panel.local_transform.p = Vec3::Z;
        world.attach_articulation_shape(child, panel).unwrap();
        let mut p = player(Vec3::Z - Vec3::X);
        p.set_relative_velocity(Vec3::X * 120.).unwrap();
        let mut commands = CommandBuffer3d::default();
        p.update(
            DT,
            Vec3::ZERO,
            &world.sync_queries().unwrap(),
            &mut commands,
        )
        .unwrap();
        world
            .apply_batch_ordered(core::slice::from_mut(&mut commands))
            .unwrap();
        let v = world.articulation_link_velocity(child).unwrap();
        assert!(v.angular.y > 0.01);
        p.refresh_contacts(&world.sync_queries().unwrap()).unwrap();
        let contact = p
            .active_contacts()
            .iter()
            .find(|c| c.material == 7)
            .unwrap();
        assert_eq!(
            contact.target_3d(&world),
            Some(baryx_3d::QueryTarget3d::ArticulationLink(child))
        );
        assert_eq!(contact.velocity, v.angular.cross(contact.position));
        world
            .step_with_scheduler(DT, &ResidentThreadPool::new(workers))
            .unwrap();
        (
            p.state_digest(),
            world.state_digest(DigestMode::ExactInternal).unwrap(),
        )
    };
    let scalar = run(SimdMode::Scalar4, 1);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        for workers in 1..=16 {
            assert_eq!(run(mode, workers), scalar);
        }
    }
}

#[test]
fn rigid_and_articulated_pushes_share_command_buffer_budget_and_knockback() {
    // 1. Fair proportional max_strength budget across a rigid box and an articulated door
    //    pushed simultaneously in one unified CommandBuffer3d submission.
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let rigid = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.42, 0.0, -0.35)))
        .unwrap();
    world
        .attach_shape(rigid, block(Vec3::new(0.1, 1.0, 0.35)))
        .unwrap();
    let art = link(
        &mut world,
        Vec3::new(0.42, 0.0, 0.35),
        block(Vec3::new(0.1, 1.0, 0.35)),
    );
    let mut settings = CharacterSettings3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap()));
    settings.max_strength = 60.0; // budget = 1.0 N·s per tick (tight enough to scale both)
    let mut p = CharacterVirtual3d::new(settings, Vec3::ZERO).unwrap();
    p.set_relative_velocity(Vec3::X * 50.0).unwrap();
    let mut commands = CommandBuffer3d::default();
    p.update(
        DT,
        Vec3::ZERO,
        &world.sync_queries().unwrap(),
        &mut commands,
    )
    .unwrap();
    world
        .apply_batch_ordered(core::slice::from_mut(&mut commands))
        .unwrap();
    let rigid_vx = world.body_velocity(rigid).unwrap().0.x;
    let art_vx = world.articulation_link_velocity(art).unwrap().linear.x;
    assert!(
        rigid_vx > 0.01 && art_vx > 0.01,
        "rigid box ({rigid_vx}) and articulated link ({art_vx}) must both receive proportional shares of max_strength budget"
    );

    // 2. Dynamic knockback FROM a fast moving articulated link onto the character works
    //    natively through read-only `articulation_link_impulse_response_with_scratch`.
    let mut kb_world = World3d::new();
    let striker = link(
        &mut kb_world,
        Vec3::new(0.55, 0.0, 0.0),
        block(Vec3::splat(0.2)),
    );
    kb_world
        .apply_articulation_link_impulse(
            striker,
            Vec3::new(0.55, 0.0, 0.0),
            -Vec3::X * 150.0,
            Vec3::ZERO,
        )
        .unwrap();
    let mut kb_settings =
        CharacterSettings3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap()));
    kb_settings.knockback = KnockbackSettings {
        enable_dynamic_knockback: true,
        min_impact_speed: 1.0,
        mass_ratio_scale: 1.0,
        max_knockback_speed: 20.0,
    };
    let mut defender = CharacterVirtual3d::new(kb_settings, Vec3::ZERO).unwrap();
    let mut kb_commands = CommandBuffer3d::default();
    defender
        .update(
            DT,
            Vec3::ZERO,
            &kb_world.sync_queries().unwrap(),
            &mut kb_commands,
        )
        .unwrap();
    assert!(
        defender.linear_velocity().x < -1.0,
        "fast articulated limb should impart dynamic knockback velocity onto character, got {:?}",
        defender.linear_velocity()
    );
}

#[test]
fn articulation_sensor_reports_overlap_without_grounding() {
    let mut world = World3d::new();
    let mut desc = block(Vec3::new(2., 0.1, 2.));
    desc.is_sensor = true;
    link(&mut world, -Vec3::Y * 0.1, desc);
    let mut cfg = CharacterSettings3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap()));
    cfg.filter.sensor_mode = baryx_3d::SensorMode::Include;
    let mut actor = CharacterVirtual3d::new(cfg, Vec3::Y * 0.29).unwrap();
    actor
        .refresh_contacts(&world.sync_queries().unwrap())
        .unwrap();
    assert!(actor.ground_contact().is_none());
    assert!(
        actor
            .active_contacts()
            .iter()
            .any(|c| c.is_sensor && !c.can_push_character && !c.can_receive_impulses)
    );
}
