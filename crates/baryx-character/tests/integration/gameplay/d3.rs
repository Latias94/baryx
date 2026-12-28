#![forbid(unsafe_code)]
use baryx_3d::{foundation::hash::CanonicalHasher, *};
use baryx_character::{CharacterSettings3d, CharacterVirtual3d, GroundState3d, UpdateSettings};

mod fuzz;
mod regressions;

const DT: f32 = 1. / 60.;
const GRAVITY: Vec3 = Vec3::new(0., -9.81, 0.);

fn cuboid(half: Vec3) -> Shape3d {
    Shape3d::Box(Box3d::try_new(half).unwrap())
}

fn slab(world: &mut World3d, position: Vec3, half: Vec3) -> BodyId {
    let body = world.create_body(BodyDesc3d::static_at(position)).unwrap();
    world
        .attach_shape(body, ShapeDesc3d::new(cuboid(half)))
        .unwrap();
    body
}

fn floor(world: &mut World3d) -> BodyId {
    slab(world, Vec3::new(0., -0.25, 0.), Vec3::new(12., 0.25, 12.))
}

fn walk(
    controller: &mut CharacterVirtual3d,
    world: &World3d,
    dt: f32,
    velocity: Vec3,
    commands: &mut CommandBuffer3d,
) {
    controller.set_relative_velocity(velocity).unwrap();
    controller
        .extended_update(
            dt,
            GRAVITY,
            UpdateSettings::default(),
            &world.query_view().unwrap(),
            commands,
        )
        .unwrap();
}

fn close_vec(actual: Vec3, expected: Vec3, tolerance: f32) {
    assert!(
        (actual - expected).length() <= tolerance,
        "actual {actual:?}, expected {expected:?}"
    );
}

#[test]
fn welded_heightfield_and_mesh_chunks_have_no_ghost_bounce() {
    for heightfield in [true, false] {
        let mut world = World3d::new();
        for (key, offset) in [0., 4.].into_iter().enumerate() {
            let origin = DVec3::new(offset, 0., 0.);
            let surface = if heightfield {
                prepare_static_chunk_heightfield(
                    HeightField3d::try_new(
                        3,
                        5,
                        Vec3::splat(1.),
                        vec![0.; 15],
                        None,
                        Some(vec![7; 8]),
                    )
                    .unwrap(),
                    origin,
                )
            } else {
                let vertices = (0..=4)
                    .flat_map(|column| {
                        [
                            Vec3::new(column as f32, 0., 0.),
                            Vec3::new(column as f32, 0., 2.),
                        ]
                    })
                    .collect();
                let triangles = (0..4)
                    .flat_map(|column| {
                        let left = column * 2;
                        [[left, left + 1, left + 3], [left, left + 3, left + 2]]
                    })
                    .collect();
                prepare_static_chunk_mesh(TriMesh3d::try_new(vertices, triangles).unwrap(), origin)
            }
            .unwrap();
            world
                .queue_static_chunk_mount(0, key as u64, 1, surface)
                .unwrap();
        }
        world.commit_static_chunks().unwrap();
        world.sync_queries().unwrap();
        let mut controller =
            CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.5, 0.8, 0.75))
                .unwrap();
        let mut commands = CommandBuffer3d::default();
        for _ in 0..96 {
            walk(&mut controller, &world, DT, Vec3::X * 4., &mut commands);
            assert_eq!(
                controller.ground_state(),
                GroundState3d::OnGround,
                "{:?}",
                controller.position()
            );
            assert!(
                (controller.position().y - 0.8).abs() < 0.002,
                "{:?}",
                controller.position()
            );
            assert!(controller.ground_normal().dot(Vec3::Y) > 0.9999);
            assert_eq!(
                controller.ground_material(),
                if heightfield { 7 } else { 0 }
            );
        }
        assert!(
            controller.position().x > 6.89,
            "{:?}",
            controller.position()
        );
    }
}

#[test]
fn walkable_slope_is_planted_and_steep_slope_does_not_climb() {
    for angle in [0.55, 1.1] {
        let mut world = World3d::new();
        let rotation = Quat::from_axis_angle(Vec3::Z, angle);
        let normal = rotation.rotate(Vec3::Y);
        let mut desc = BodyDesc3d::static_at(normal * -0.25);
        desc.rotation = rotation;
        let body = world.create_body(desc).unwrap();
        world
            .attach_shape(body, ShapeDesc3d::new(cuboid(Vec3::new(8., 0.25, 3.))))
            .unwrap();
        world.sync_queries().unwrap();
        let start = Vec3::Y * (0.5 + 0.315 / normal.y);
        let mut controller =
            CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap();
        let mut commands = CommandBuffer3d::default();
        if angle < 1. {
            for _ in 0..120 {
                walk(&mut controller, &world, DT, Vec3::ZERO, &mut commands);
            }
            assert_eq!(controller.ground_state(), GroundState3d::OnGround);
            assert_eq!(controller.position(), start);
            walk(&mut controller, &world, 0.1, Vec3::X, &mut commands);
            assert!(controller.position().x > 0.095 && controller.position().y > start.y);
        } else {
            for _ in 0..45 {
                walk(&mut controller, &world, DT, Vec3::X * 2., &mut commands);
            }
            assert!(
                controller.position().x < -0.035 && controller.position().y < start.y - 0.05,
                "{:?}",
                controller.position()
            );
            assert!(controller.is_slope_too_steep(normal));
        }
    }
}

#[test]
fn stairs_clear_the_riser_but_not_a_tall_step_or_low_ceiling() {
    for (height, ceiling, allowed) in [
        (0.25, false, true),
        (0.55, false, false),
        (0.25, true, false),
    ] {
        let mut world = World3d::new();
        floor(&mut world);
        slab(
            &mut world,
            Vec3::new(0.75, height * 0.5, 0.),
            Vec3::new(0.75, height * 0.5, 2.),
        );
        if ceiling {
            slab(&mut world, Vec3::new(0., 1.3, 0.), Vec3::new(2., 0.18, 2.));
        }
        world.sync_queries().unwrap();
        let settings = CharacterSettings3d::new(cuboid(Vec3::new(0.25, 0.5, 0.25)));
        let start = Vec3::new(-0.33, 0.52, 0.);
        let mut controller = CharacterVirtual3d::new(settings, start).unwrap();
        let mut commands = CommandBuffer3d::default();
        walk(&mut controller, &world, DT, Vec3::ZERO, &mut commands);
        let mut modular = controller.clone();
        assert_eq!(
            modular
                .walk_stairs(Vec3::X, &world.query_view().unwrap())
                .unwrap(),
            allowed
        );
        walk(&mut controller, &world, 0.125, Vec3::X * 8., &mut commands);
        if allowed {
            assert!(
                controller.position().x > 0.6 && (controller.position().y - 0.77).abs() < 0.01,
                "{:?}",
                controller.position()
            );
            walk(&mut controller, &world, 0.2, Vec3::X * 8., &mut commands);
            assert!(
                controller.position().x > 2. && (controller.position().y - start.y).abs() < 0.01,
                "{:?}",
                controller.position()
            );
            assert_eq!(controller.ground_state(), GroundState3d::OnGround);
            controller.set_relative_velocity(Vec3::Y * 3.).unwrap();
            assert!(
                !controller
                    .stick_to_floor(&world.query_view().unwrap())
                    .unwrap()
            );
            controller
                .extended_update(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &world.query_view().unwrap(),
                    &mut commands,
                )
                .unwrap();
            assert!(controller.position().y > start.y + 0.025);
            assert_eq!(controller.ground_state(), GroundState3d::InAir);
        } else {
            assert!(
                controller.position().x < -0.24
                    && (controller.position().y - start.y).abs() < 0.003,
                "{:?}",
                controller.position()
            );
        }
    }
}

#[test]
fn capsule_walks_over_stairs_in_short_fixed_ticks() {
    let mut world = World3d::new();
    floor(&mut world);
    for (center, height) in [(0.5, 0.25), (1.5, 0.5), (2.5, 0.75)] {
        slab(
            &mut world,
            Vec3::new(center, height * 0.5, 0.),
            Vec3::new(0.5, height * 0.5, 2.),
        );
    }
    world.sync_queries().unwrap();
    let start = Vec3::new(-0.75, 0.82, 0.);
    let mut controller = CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap();
    let mut commands = CommandBuffer3d::default();
    for tick in 0..96 {
        let before = controller.position();
        walk(&mut controller, &world, DT, Vec3::X * 2., &mut commands);
        assert!(
            controller.position().x > before.x,
            "tick {tick}: {:?}",
            controller.position()
        );
        assert!(controller.position().x <= before.x + 0.034);
        assert!(controller.position().y <= before.y + 0.401);
    }
    assert!(
        controller.position().x > 2.25,
        "{:?}",
        controller.position()
    );
    close_vec(
        controller.position(),
        Vec3::new(controller.position().x, 1.57, 0.),
        0.005,
    );
    assert_eq!(controller.ground_state(), GroundState3d::OnGround);
}

#[test]
fn downhill_snap_finds_a_walkable_ramp_below_the_departure_plane() {
    let mut world = World3d::new();
    slab(
        &mut world,
        Vec3::new(-2., -0.25, 0.),
        Vec3::new(2., 0.25, 2.),
    );
    let rotation = Quat::from_axis_angle(Vec3::Z, -0.35);
    let mut ramp = BodyDesc3d::static_at(rotation.rotate(Vec3::new(2., -0.25, 0.)));
    ramp.rotation = rotation;
    let body = world.create_body(ramp).unwrap();
    world
        .attach_shape(body, ShapeDesc3d::new(cuboid(Vec3::new(2., 0.25, 2.))))
        .unwrap();
    world.sync_queries().unwrap();
    let start = Vec3::new(-0.4, 0.82, 0.);
    let mut controller = CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap();
    let mut commands = CommandBuffer3d::default();
    let view = world.query_view().unwrap();
    walk(&mut controller, &world, DT, Vec3::ZERO, &mut commands);
    let mut without_snap = controller.clone();
    without_snap.set_relative_velocity(Vec3::X * 8.).unwrap();
    without_snap
        .update(0.125, GRAVITY, &view, &mut commands)
        .unwrap();
    assert_eq!(without_snap.ground_state(), GroundState3d::InAir);
    assert_eq!(without_snap.position().y, start.y);
    walk(&mut controller, &world, 0.125, Vec3::X * 8., &mut commands);
    assert_eq!(controller.ground_body(), Some(body));
    assert_eq!(controller.ground_state(), GroundState3d::OnGround);
    assert_eq!(controller.position().x, without_snap.position().x);
    assert!(controller.position().y < start.y - 0.17);
    close_vec(controller.ground_normal(), rotation.rotate(Vec3::Y), 1e-5);
}

#[test]
fn recovers_a_shallow_overlap_without_lateral_motion() {
    let mut world = World3d::new();
    floor(&mut world);
    world.sync_queries().unwrap();
    let mut controller =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::Y * 0.75).unwrap();
    walk(
        &mut controller,
        &world,
        DT,
        Vec3::ZERO,
        &mut CommandBuffer3d::default(),
    );
    assert_eq!(controller.ground_state(), GroundState3d::OnGround);
    close_vec(controller.position(), Vec3::Y * 0.799, 1e-5);
    assert_eq!(controller.relative_velocity(), Vec3::ZERO);
}

#[test]
fn carries_point_velocity_and_yaw_from_a_kinematic_platform() {
    let mut world = World3d::new();
    let platform_origin = Vec3::new(0., -0.25, 0.);
    let platform = world
        .create_body(BodyDesc3d::kinematic_at(platform_origin))
        .unwrap();
    world
        .attach_shape(platform, ShapeDesc3d::new(cuboid(Vec3::new(5., 0.25, 5.))))
        .unwrap();
    world.sync_queries().unwrap();
    let start = Vec3::new(2., 0.82, 0.5);
    let mut controller = CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap();
    let mut commands = CommandBuffer3d::default();
    walk(&mut controller, &world, DT, Vec3::ZERO, &mut commands);
    assert_eq!(controller.ground_body(), Some(platform));
    let linear = Vec3::new(1.25, 0.3, -0.25);
    let angular = Vec3::Y * 1.2;
    world.set_body_linear_velocity(platform, linear).unwrap();
    world.set_body_angular_velocity(platform, angular).unwrap();
    world.sync_queries().unwrap();
    let expected = linear + angular.cross(controller.ground_position() - platform_origin);
    let query = world.query_view().unwrap();
    controller.update_ground_velocity(&query).unwrap();
    assert_eq!(controller.ground_velocity(), expected);
    let mut bytes = Vec::new();
    controller.capture_state(&mut bytes);
    let mut corrected = CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap();
    corrected.restore_state(&bytes).unwrap();
    let target = corrected.position() + Vec3::X * 0.001;
    let velocity = expected + Vec3::X;
    let policy = baryx_core::ReconcilePolicy::default();
    assert_eq!(
        corrected.reconcile_state(target, velocity, policy),
        Ok(baryx_core::ReconcileOutcome::SoftReconciled)
    );
    assert_eq!(corrected.position(), target);
    assert_eq!(corrected.linear_velocity(), velocity);
    assert_eq!(corrected.ground_state(), GroundState3d::OnGround);
    assert_eq!(corrected.ground_body(), Some(platform));
    assert_eq!(corrected.ground_velocity(), expected);
    assert_eq!(
        corrected.reconcile_state(target + Vec3::X, velocity, policy),
        Ok(baryx_core::ReconcileOutcome::Teleported)
    );
    assert_eq!(corrected.ground_state(), GroundState3d::InAir);
    assert_eq!(corrected.ground_body(), None);
    let pose = query.predicted_step_pose(platform, DT).unwrap();
    walk(&mut controller, &world, DT, Vec3::ZERO, &mut commands);
    close_vec(
        controller.position(),
        pose.p + pose.q.rotate(start - platform_origin),
        1e-5,
    );
    close_vec(
        controller.rotation().rotate(Vec3::X),
        Quat::from_axis_angle(Vec3::Y, 1.2 * DT).rotate(Vec3::X),
        1e-6,
    );
    assert_eq!(controller.ground_body(), Some(platform));
}

#[test]
fn jump_inherits_descending_platform_velocity_without_being_blocked_by_its_old_pose() {
    let mut world = World3d::new();
    let platform = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::Y * -0.25))
        .unwrap();
    world
        .attach_shape(platform, ShapeDesc3d::new(cuboid(Vec3::new(3., 0.25, 3.))))
        .unwrap();
    world
        .set_body_linear_velocity(platform, -Vec3::Y * 4.)
        .unwrap();
    world.sync_queries().unwrap();
    let start = Vec3::Y * 0.8;
    let mut controller = CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap();
    let mut commands = CommandBuffer3d::default();
    walk(&mut controller, &world, DT, Vec3::ZERO, &mut commands);
    world.step(DT).unwrap();
    assert_eq!(controller.ground_body(), Some(platform));
    let before = controller.position();
    walk(&mut controller, &world, DT, Vec3::Y * 2., &mut commands);
    assert_eq!(controller.ground_state(), GroundState3d::InAir);
    close_vec(
        controller.position(),
        before + (Vec3::Y * -2. + GRAVITY * DT) * DT,
        1e-6,
    );
    world.step(DT).unwrap();
    assert!(
        !controller
            .stick_to_floor(&world.query_view().unwrap())
            .unwrap()
    );
    assert_eq!(controller.ground_state(), GroundState3d::InAir);
}

#[test]
fn capped_dynamic_push_and_proxy_target_use_the_ordered_command_buffer() {
    let mut world = World3d::new();
    let target = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::X * 1.1))
        .unwrap();
    let shape = cuboid(Vec3::splat(0.25));
    world.attach_shape(target, ShapeDesc3d::new(shape)).unwrap();
    let proxy = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(proxy, ShapeDesc3d::new(cuboid(Vec3::splat(0.2))))
        .unwrap();
    world.sync_queries().unwrap();
    let settings = CharacterSettings3d {
        max_strength: 2.,
        enable_inner_body: Some(proxy),
        ..Default::default()
    };
    let mut controller = CharacterVirtual3d::new(settings, Vec3::ZERO).unwrap();
    let mut commands = CommandBuffer3d::new(0, 0, 1);
    controller.set_relative_velocity(Vec3::X * 10.).unwrap();
    controller
        .update(0.1, Vec3::ZERO, &world.query_view().unwrap(), &mut commands)
        .unwrap();
    world
        .apply_batch_ordered(std::slice::from_mut(&mut commands))
        .unwrap();
    let (linear, angular) = world.body_velocity(target).unwrap();
    assert!(linear.x > 0. && linear.x <= 1.6 + 1e-6, "{linear:?}");
    assert_eq!(angular, Vec3::ZERO);
    assert!(controller.position().x > 0.2 && controller.position().x < 0.56);
    world.step(0.1).unwrap();
    close_vec(
        world.body_transform(proxy).unwrap().p,
        controller.position(),
        1e-6,
    );
}

#[test]
fn feet_anchored_shape_swap_respects_headroom() {
    let mut world = World3d::new();
    floor(&mut world);
    slab(
        &mut world,
        Vec3::new(1.5, 1.1, 0.),
        Vec3::new(0.7, 0.15, 1.),
    );
    world.sync_queries().unwrap();
    let mut controller =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::Y * 0.82).unwrap();
    let standing = controller.shape_id();
    let crouched = controller
        .register_shape(cuboid(Vec3::new(0.25, 0.32, 0.25)))
        .unwrap();
    let view = world.query_view().unwrap();
    assert!(controller.set_shape(crouched, &view).unwrap());
    assert!((controller.position().y - 0.34).abs() < 1e-6);
    walk(
        &mut controller,
        &world,
        0.15,
        Vec3::X * 10.,
        &mut CommandBuffer3d::default(),
    );
    assert!(controller.position().x > 1.4);
    let before = controller.position();
    assert!(!controller.set_shape(standing, &view).unwrap());
    assert_eq!(controller.position(), before);
    assert_eq!(controller.shape_id(), crouched);
}

fn exact_digest(world: &World3d, controller: &CharacterVirtual3d) -> ([u8; 32], [u8; 32]) {
    let mut hasher = CanonicalHasher::new("character.3d.replay");
    baryx_core::RollbackParticipant::encode_deterministic(controller, &mut hasher);
    (
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        hasher.finalize(),
    )
}

#[test]
fn exact_rollback_replays_motion_push_and_shape_swap_and_rebases_support() {
    let scalar = replay_motion(SimdMode::Scalar4);
    for mode in [
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        assert_eq!(replay_motion(mode), scalar, "{mode:?}");
    }
}

fn replay_motion(simd_mode: SimdMode) -> Vec<([u8; 32], [u8; 32])> {
    let mut world = World3d::try_with_config(
        GRAVITY,
        SolverConfig {
            simd_mode,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = floor(&mut world);
    let target = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.4, 0.28, 0.)))
        .unwrap();
    world
        .attach_shape(target, ShapeDesc3d::new(cuboid(Vec3::splat(0.25))))
        .unwrap();
    let mut controller =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::Y * 0.82).unwrap();
    let crouched = controller
        .register_shape(cuboid(Vec3::new(0.3, 0.35, 0.3)))
        .unwrap();
    world.sync_queries().unwrap();
    let mut commands = CommandBuffer3d::new(0, 0, 1);
    walk(&mut controller, &world, DT, Vec3::ZERO, &mut commands);
    assert_eq!(controller.ground_body(), Some(floor));

    let mut snapshot = World3dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    let mut controller_bytes = Vec::new();
    baryx_core::RollbackParticipant::capture_state(&controller, &mut controller_bytes);
    let run = |world: &mut World3d,
               controller: &mut CharacterVirtual3d,
               commands: &mut CommandBuffer3d| {
        (0..28)
            .map(|tick| {
                if tick == 7 {
                    assert!(
                        controller
                            .set_shape(crouched, &world.query_view().unwrap())
                            .unwrap()
                    );
                }
                commands.clear(tick);
                let velocity = if tick == 18 {
                    Vec3::new(1., 3., 0.)
                } else {
                    Vec3::X * 2.
                };
                walk(controller, world, DT, velocity, commands);
                world
                    .apply_batch_ordered(std::slice::from_mut(commands))
                    .unwrap();
                world.step(DT).unwrap();
                exact_digest(world, controller)
            })
            .collect::<Vec<_>>()
    };
    let expected = run(&mut world, &mut controller, &mut commands);
    world.restore_snapshot(&snapshot).unwrap();
    baryx_core::RollbackParticipant::restore_state(&mut controller, &controller_bytes).unwrap();
    assert_eq!(run(&mut world, &mut controller, &mut commands), expected);
    controller.restore_state(&controller_bytes).unwrap();
    let position = controller.position();
    let support = controller.ground_position();
    let shift = Vec3::new(16., 1., -4.);
    controller.shift_origin(shift).unwrap();
    assert_eq!(controller.position(), position - shift);
    assert_eq!(controller.ground_position(), support - shift);
    expected
}

#[cfg(feature = "f64-world")]
#[test]
fn f64_controller_retains_sub_ulp_locomotion_at_fifty_kilometers() {
    use baryx_character::CharacterVirtual3dF64;
    let origin = DVec3::new(50_000., 50_000., -50_000.);
    let mut world = World3dF64::new();
    let floor = world
        .create_body(BodyDesc3d::static_at(
            origin.offset(Vec3::new(0., -0.25, 0.)),
        ))
        .unwrap();
    world
        .attach_shape(floor, ShapeDesc3d::new(cuboid(Vec3::new(3., 0.25, 3.))))
        .unwrap();
    world.sync_queries().unwrap();
    let start = origin.offset(Vec3::Y * 0.82);
    let mut controller = CharacterVirtual3dF64::new(CharacterSettings3d::default(), start).unwrap();
    let mut commands = CommandBuffer3d::default();
    controller.set_relative_velocity(Vec3::X * 0.04).unwrap();
    controller
        .update(0.01, GRAVITY, &world.query_view().unwrap(), &mut commands)
        .unwrap();
    assert!((controller.position().x - start.x - 0.0004).abs() < 1e-8);
    assert_eq!(controller.position().y, start.y);
    assert_eq!(controller.ground_body(), Some(floor));
}

#[test]
fn participant_character3d_rollback_shift_and_binary_roundtrip() {
    let mut world = World3d::new();
    let floor_id = floor(&mut world);
    let target = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.4, 0.28, 0.)))
        .unwrap();
    world
        .attach_shape(target, ShapeDesc3d::new(cuboid(Vec3::splat(0.25))))
        .unwrap();
    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::Y * 0.82).unwrap();

    let crouch_shape = cuboid(Vec3::new(0.3, 0.35, 0.3));
    let standing = player.shape_id();
    let crouched = player.register_shape(crouch_shape.clone()).unwrap();
    world.sync_queries().unwrap();

    let mut commands = CommandBuffer3d::new(0, 0, 1);
    walk(&mut player, &world, DT, Vec3::ZERO, &mut commands);
    assert_eq!(player.ground_body(), Some(floor_id));

    let mut snapshot = World3dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    let mut checkpoint = Vec::new();
    player.capture_state(&mut checkpoint);
    let mut binary = Vec::new();
    world.encode_binary_state(&mut binary).unwrap();
    let saved_pos = player.position();
    let saved_support = player.ground_position();
    let saved_digest = world.state_digest(DigestMode::ExactInternal).unwrap();

    let run =
        |world: &mut World3d, player: &mut CharacterVirtual3d, commands: &mut CommandBuffer3d| {
            (0..24)
                .map(|tick| {
                    if tick == 6 {
                        assert!(
                            player
                                .set_shape(crouched, &world.query_view().unwrap())
                                .unwrap()
                        );
                    }
                    commands.clear(tick);
                    let velocity = if tick == 14 {
                        Vec3::new(1., 3., 0.)
                    } else {
                        Vec3::X * 2.
                    };
                    walk(player, world, DT, velocity, commands);
                    world
                        .apply_batch_ordered(std::slice::from_mut(commands))
                        .unwrap();
                    world.step(DT).unwrap();
                    exact_digest(world, player)
                })
                .collect::<Vec<_>>()
        };

    let expected = run(&mut world, &mut player, &mut commands);
    assert_ne!(player.position(), saved_pos);
    assert_eq!(player.shape_id(), crouched);

    world.restore_snapshot(&snapshot).unwrap();
    player.restore_state(&checkpoint).unwrap();
    assert_eq!(player.position(), saved_pos);
    assert_eq!(player.ground_position(), saved_support);
    assert_eq!(player.ground_body(), Some(floor_id));
    assert_eq!(player.shape_id(), standing);
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        saved_digest
    );
    assert_eq!(run(&mut world, &mut player, &mut commands), expected);

    world.restore_snapshot(&snapshot).unwrap();
    player.restore_state(&checkpoint).unwrap();
    let shift = Vec3::new(16., 1., -4.);
    world.shift_origin(shift).unwrap();
    player.shift_origin(shift).unwrap();
    assert_eq!(player.position(), saved_pos - shift);
    assert_eq!(player.ground_position(), saved_support - shift);
    world.sync_queries().unwrap();
    commands.clear(99);
    walk(&mut player, &world, DT, Vec3::X * 2., &mut commands);
    assert!(player.position().x > (saved_pos - shift).x);

    world.decode_binary_state(&binary).unwrap();
    player.restore_state(&checkpoint).unwrap();
    assert_eq!(player.position(), saved_pos);
    assert_eq!(player.ground_body(), Some(floor_id));
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        saved_digest
    );
    assert_eq!(run(&mut world, &mut player, &mut commands), expected);

    let mut fresh_world = World3d::new();
    let mut fresh_player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::ZERO).unwrap();
    let fresh_crouched = fresh_player.register_shape(crouch_shape).unwrap();
    assert_eq!(fresh_crouched, crouched);
    fresh_world.decode_binary_state(&binary).unwrap();
    fresh_player.restore_state(&checkpoint).unwrap();
    assert_eq!(fresh_player.position(), saved_pos);
    assert_eq!(fresh_player.ground_body(), Some(floor_id));
    assert_eq!(
        fresh_world.state_digest(DigestMode::ExactInternal).unwrap(),
        saved_digest
    );
    assert_eq!(
        run(&mut fresh_world, &mut fresh_player, &mut commands),
        expected
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn participant_character3d_f64_rollback_shift_and_binary_roundtrip() {
    use baryx_3d::World3dF64Snapshot;
    use baryx_character::CharacterVirtual3dF64;

    let origin = DVec3::new(50_000., 50_000., -50_000.);
    let mut world = World3dF64::new();
    let floor_id = world
        .create_body(BodyDesc3d::static_at(
            origin.offset(Vec3::new(0., -0.25, 0.)),
        ))
        .unwrap();
    world
        .attach_shape(floor_id, ShapeDesc3d::new(cuboid(Vec3::new(6., 0.25, 6.))))
        .unwrap();
    let start = origin.offset(Vec3::Y * 0.82);
    let mut player = CharacterVirtual3dF64::new(CharacterSettings3d::default(), start).unwrap();
    world.sync_queries().unwrap();

    let mut commands = CommandBuffer3d::default();
    player.set_relative_velocity(Vec3::X * 0.5).unwrap();
    player
        .extended_update(
            DT,
            GRAVITY,
            UpdateSettings::default(),
            &world.query_view().unwrap(),
            &mut commands,
        )
        .unwrap();
    assert_eq!(player.ground_body(), Some(floor_id));

    let mut snap = World3dF64Snapshot::default();
    world.capture_snapshot(&mut snap);
    let mut checkpoint = Vec::new();
    player.capture_state(&mut checkpoint);
    let mut binary = Vec::new();
    world.encode_binary_state(&mut binary).unwrap();
    let saved_pos = player.position();
    let saved_support = player.ground_position();

    for _ in 0..8 {
        player.set_relative_velocity(Vec3::X * 1.5).unwrap();
        player
            .extended_update(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut commands,
            )
            .unwrap();
        world.step(DT).unwrap();
    }
    let advanced_pos = player.position();
    assert!(advanced_pos.x > saved_pos.x + 0.1);

    world.restore_snapshot(&snap).unwrap();
    player.restore_state(&checkpoint).unwrap();
    assert_eq!(player.position(), saved_pos);
    assert_eq!(player.ground_position(), saved_support);

    let delta = DVec3::new(1_000., -500., 250.);
    world.shift_origin(delta).unwrap();
    player.shift_origin(delta).unwrap();
    assert_eq!(player.position(), saved_pos - delta);
    assert_eq!(player.ground_position(), saved_support - delta);

    world.decode_binary_state(&binary).unwrap();
    player.restore_state(&checkpoint).unwrap();
    assert_eq!(player.position(), saved_pos);
    assert_eq!(player.ground_body(), Some(floor_id));
    for _ in 0..8 {
        player.set_relative_velocity(Vec3::X * 1.5).unwrap();
        player
            .extended_update(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut commands,
            )
            .unwrap();
        world.step(DT).unwrap();
    }
    assert_eq!(player.position(), advanced_pos);
}

#[test]
fn peer_identity_participates_in_rollback() {
    let mut actor = CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::ZERO).unwrap();
    let initial = actor.state_digest();
    let mut unassigned = Vec::new();
    actor.capture_state(&mut unassigned);
    for id in [0, u64::MAX] {
        actor.set_peer_id(Some(id));
        let assigned = actor.state_digest();
        assert_ne!(initial, assigned);
        let mut bytes = Vec::new();
        actor.capture_state(&mut bytes);
        actor.restore_state(&unassigned).unwrap();
        assert_eq!(actor.peer_id(), None);
        assert_eq!(actor.state_digest(), initial);
        actor.restore_state(&bytes).unwrap();
        assert_eq!(actor.peer_id(), Some(id));
        assert_eq!(actor.state_digest(), assigned);
    }
}
