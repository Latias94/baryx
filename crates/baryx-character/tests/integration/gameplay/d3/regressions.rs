use super::*;

#[test]
fn stair_step_preserves_the_push_on_an_approaching_crate() {
    let mut world = World3d::new();
    floor(&mut world);
    let tread = slab(
        &mut world,
        Vec3::new(0.5, 0.125, 0.),
        Vec3::new(0.5, 0.125, 1.),
    );
    let body = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-1.35, 0.55, 0.)))
        .unwrap();
    let mut shape = ShapeDesc3d::new(cuboid(Vec3::splat(0.25)));
    shape.density = 200.;
    world.attach_shape(body, shape).unwrap();
    world.set_body_linear_velocity(body, Vec3::X * 10.).unwrap();
    world.sync_queries().unwrap();

    let settings = CharacterSettings3d {
        knockback: baryx_character::KnockbackSettings {
            enable_dynamic_knockback: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut controller = CharacterVirtual3d::new(settings, Vec3::new(-0.45, 0.82, 0.)).unwrap();
    let mut commands = baryx_3d::CommandBuffer3d::default();
    walk(&mut controller, &world, 0.125, Vec3::X * 2., &mut commands);
    assert_eq!(
        controller.ground_body(),
        Some(tread),
        "{:?}",
        controller.position()
    );
    world
        .apply_batch_ordered(std::slice::from_mut(&mut commands))
        .unwrap();
    assert!(world.body_velocity(body).unwrap().0.x < 10.);
}

fn moving_platform(world: &mut World3d, half: Vec3) -> BodyId {
    let body = world
        .create_body(BodyDesc3d::kinematic_at(-Vec3::Y * half.y))
        .unwrap();
    world
        .attach_shape(body, ShapeDesc3d::new(cuboid(half)))
        .unwrap();
    body
}

fn ramp(world: &mut World3d, degrees: f32) -> BodyId {
    let rotation = Quat::from_axis_angle(Vec3::Z, degrees * std::f32::consts::PI / 180.);
    let mut desc = BodyDesc3d::static_at(rotation.rotate(-Vec3::Y * 0.25));
    desc.rotation = rotation;
    let body = world.create_body(desc).unwrap();
    world
        .attach_shape(body, ShapeDesc3d::new(cuboid(Vec3::new(8., 0.25, 3.))))
        .unwrap();
    world.sync_queries().unwrap();
    body
}

#[test]
fn descending_platform_jump_continues_relative_motion_after_rollback() {
    let mut world = World3d::new();
    let platform = moving_platform(&mut world, Vec3::new(3., 0.25, 3.));
    world
        .set_body_linear_velocity(platform, -Vec3::Y * 4.)
        .unwrap();
    world.sync_queries().unwrap();
    let mut controller =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::Y * 0.8).unwrap();
    let mut commands = CommandBuffer3d::default();
    walk(&mut controller, &world, DT, Vec3::ZERO, &mut commands);
    world.step(DT).unwrap();
    let before = controller.position();
    walk(&mut controller, &world, DT, Vec3::Y * 2., &mut commands);
    close_vec(
        controller.position(),
        before + (-Vec3::Y * 2. + GRAVITY * DT) * DT,
        1e-6,
    );
    world.step(DT).unwrap();

    let mut checkpoint = Vec::new();
    let mut snapshot = World3dSnapshot::default();
    controller.capture_state(&mut checkpoint);
    world.capture_snapshot(&mut snapshot);
    let run = |world: &mut World3d, controller: &mut CharacterVirtual3d| {
        let mut commands = CommandBuffer3d::default();
        let mut expected = controller.position();
        let mut velocity = -Vec3::Y * 2. + GRAVITY * DT;
        (0..8)
            .map(|tick| {
                let platform_speed = if tick == 0 { -5. } else { -4. };
                world
                    .set_body_linear_velocity(platform, Vec3::Y * platform_speed)
                    .unwrap();
                world.sync_queries().unwrap();
                controller
                    .update(DT, GRAVITY, &world.query_view().unwrap(), &mut commands)
                    .unwrap();
                velocity += GRAVITY * DT;
                expected += velocity * DT;
                close_vec(controller.position(), expected, 2e-6);
                close_vec(controller.linear_velocity(), velocity, 2e-6);
                assert_eq!(
                    controller.ground_state(),
                    GroundState3d::InAir,
                    "tick {tick}"
                );
                world.step(DT).unwrap();
                exact_digest(world, controller)
            })
            .collect::<Vec<_>>()
    };
    let expected = run(&mut world, &mut controller);
    world.restore_snapshot(&snapshot).unwrap();
    let mut restored = CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::ZERO).unwrap();
    restored.restore_state(&checkpoint).unwrap();
    assert_eq!(run(&mut world, &mut restored), expected);
}

#[test]
fn glancing_wall_preserves_tangential_displacement() {
    let mut world = World3d::new();
    slab(&mut world, Vec3::X * 1.25, Vec3::new(0.25, 5., 5.));
    world.sync_queries().unwrap();
    let shape = cuboid(Vec3::splat(0.25));
    let mut controller =
        CharacterVirtual3d::new(CharacterSettings3d::new(shape), Vec3::X * 0.728).unwrap();
    controller
        .set_relative_velocity(Vec3::new(0.023, 0., 1.))
        .unwrap();
    controller
        .update(
            1.,
            Vec3::ZERO,
            &world.query_view().unwrap(),
            &mut CommandBuffer3d::default(),
        )
        .unwrap();
    close_vec(controller.position(), Vec3::new(0.73, 0., 1.), 2e-5);
    close_vec(controller.relative_velocity(), Vec3::Z, 2e-5);
}

#[test]
fn sphere_does_not_climb_or_bounce_off_a_step_above_its_limit() {
    let shape = Shape3d::Sphere(Sphere3d::try_new(1.).unwrap());
    let defaults = CharacterSettings3d::new(shape);
    for (tilt, slope_limit) in [
        (0., defaults.max_slope_angle),
        (-0.0005, std::f32::consts::FRAC_PI_2 - 0.0001),
    ] {
        let mut world = World3d::new();
        let floor = floor(&mut world);
        let mut desc = BodyDesc3d::static_at(Vec3::new(2., 0.275, 0.));
        desc.rotation = Quat::from_axis_angle(Vec3::Z, tilt);
        let step = world.create_body(desc).unwrap();
        world
            .attach_shape(step, ShapeDesc3d::new(cuboid(Vec3::new(2., 0.275, 2.))))
            .unwrap();
        world.sync_queries().unwrap();
        let start = Vec3::new(-1.15, 1.02, 0.);
        let settings = CharacterSettings3d {
            max_slope_angle: slope_limit,
            ..defaults.clone()
        };
        let mut controller = CharacterVirtual3d::new(settings, start).unwrap();
        let mut commands = CommandBuffer3d::default();
        for _ in 0..90 {
            walk(&mut controller, &world, DT, Vec3::X * 2., &mut commands);
            assert!(
                controller.position().y <= start.y + 0.001,
                "tilt {tilt}: {:?}",
                controller.position()
            );
            assert_eq!(controller.ground_body(), Some(floor));
        }
        assert!((-1.1..-0.85).contains(&controller.position().x));
    }
}

#[test]
fn rotating_platform_preserves_radius_local_position_and_yaw_for_ten_seconds() {
    let mut world = World3d::new();
    let platform = moving_platform(&mut world, Vec3::new(5., 0.25, 5.));
    world
        .set_body_angular_velocity(platform, Vec3::Y * 1.2)
        .unwrap();
    world.sync_queries().unwrap();
    let start = Vec3::new(2., 0.82, 0.);
    let local = start + Vec3::Y * 0.25;
    let mut controller = CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap();
    let mut commands = CommandBuffer3d::default();
    for tick in 0..600 {
        controller
            .update(DT, GRAVITY, &world.query_view().unwrap(), &mut commands)
            .unwrap();
        assert_eq!(controller.ground_body(), Some(platform), "tick {tick}");
        world.step(DT).unwrap();
        let pose = world.body_transform(platform).unwrap();
        let arm = controller.position() - pose.p;
        assert!((Vec3::new(arm.x, 0., arm.z).length() - 2.).abs() < 0.001);
        close_vec(pose.q.inv_rotate(arm), local, 0.001);
        close_vec(
            controller.rotation().rotate(Vec3::X),
            pose.q.rotate(Vec3::X),
            0.001,
        );
    }
}

#[test]
fn target_driven_platform_carries_translation_yaw_and_point_velocity() {
    let mut world = World3d::new();
    let platform = moving_platform(&mut world, Vec3::new(5., 0.25, 5.));
    world.sync_queries().unwrap();
    let start = Vec3::new(2., 0.82, 0.5);
    let local = start + Vec3::Y * 0.25;
    let mut controller = CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap();
    let mut commands = CommandBuffer3d::default();
    walk(&mut controller, &world, DT, Vec3::ZERO, &mut commands);
    for tick in 1..=180 {
        let t = tick as f32 * DT;
        let target = Vec3::new(t * 1.5, t * 0.2 - 0.25, -t * 0.2);
        let rotation = Quat::from_axis_angle(Vec3::Y, 1.2 * t);
        if tick % 2 == 0 {
            world
                .set_kinematic_target(platform, target, rotation)
                .unwrap();
        } else {
            commands.clear(tick);
            commands.push(platform, BodyWrite3d::Target(target, rotation));
            world
                .apply_batch_ordered(std::slice::from_mut(&mut commands))
                .unwrap();
        }
        let view = world.query_view().unwrap();
        let expected_velocity =
            (target + rotation.rotate(local) - controller.position()) * (1. / DT);

        controller
            .update(DT, GRAVITY, &view, &mut commands)
            .unwrap();
        assert_eq!(controller.ground_body(), Some(platform));
        close_vec(
            controller.position(),
            target + rotation.rotate(local),
            0.001,
        );
        close_vec(
            controller.rotation().rotate(Vec3::X),
            rotation.rotate(Vec3::X),
            0.001,
        );
        close_vec(controller.ground_velocity(), expected_velocity, 0.001);
        world.step(DT).unwrap();
    }
}

#[test]
fn vertical_impact_on_walkable_slope_does_not_create_downhill_motion() {
    let mut world = World3d::new();
    let slope = ramp(&mut world, 30.);
    let mut controller =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::Y * 2.).unwrap();
    controller.set_relative_velocity(-Vec3::Y * 5.).unwrap();
    let query = world.query_view().unwrap();
    let mut commands = CommandBuffer3d::default();
    for _ in 0..90 {
        controller
            .update(DT, GRAVITY, &query, &mut commands)
            .unwrap();
        assert!(
            controller.position().x.abs() < 1e-5,
            "{:?}",
            controller.position()
        );
    }
    assert_eq!(controller.ground_body(), Some(slope));
    close_vec(controller.relative_velocity(), Vec3::ZERO, 1e-5);
}

#[test]
fn stairs_use_available_headroom_instead_of_the_full_rise_limit() {
    let mut world = World3d::new();
    floor(&mut world);
    let step = slab(&mut world, Vec3::new(1., 0.1, 0.), Vec3::new(1., 0.1, 2.));
    slab(&mut world, Vec3::new(0., 2.02, 0.), Vec3::new(4., 0.1, 2.));
    world.sync_queries().unwrap();
    let start = Vec3::new(-0.6, 0.82, 0.);
    let mut controller = CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap();
    let mut commands = CommandBuffer3d::default();
    for _ in 0..36 {
        walk(&mut controller, &world, DT, Vec3::X * 2., &mut commands);
    }
    assert_eq!(controller.ground_body(), Some(step));
    close_vec(controller.position(), Vec3::new(0.6, 1.02, 0.), 0.004);
}

#[test]
fn a_jump_separating_from_a_steep_slope_keeps_uphill_velocity() {
    let mut world = World3d::new();
    ramp(&mut world, 60.);
    let start = Vec3::Y * 1.14;
    let mut controller = CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap();
    let query = world.query_view().unwrap();
    let mut commands = CommandBuffer3d::default();
    controller
        .update(DT, Vec3::ZERO, &query, &mut commands)
        .unwrap();
    assert_eq!(controller.ground_state(), GroundState3d::OnSteepGround);
    let velocity = Vec3::new(1., 4., 0.);
    controller.set_relative_velocity(velocity).unwrap();
    controller
        .update(0.125, Vec3::ZERO, &query, &mut commands)
        .unwrap();
    close_vec(controller.position(), start + velocity * 0.125, 1e-5);
    assert_eq!(controller.relative_velocity(), velocity);
    assert_eq!(controller.ground_state(), GroundState3d::InAir);
}

#[test]
fn slow_penetration_recovery_applies_even_small_corrections() {
    let mut world = World3d::new();
    floor(&mut world);
    world.sync_queries().unwrap();
    let settings = CharacterSettings3d {
        penetration_recovery_speed: 0.1,
        ..Default::default()
    };
    let mut controller = CharacterVirtual3d::new(settings, Vec3::Y * 0.798).unwrap();
    let mut commands = CommandBuffer3d::default();
    walk(&mut controller, &world, DT, Vec3::ZERO, &mut commands);
    close_vec(controller.position(), Vec3::Y * 0.7981, 2e-6);
    for _ in 0..65 {
        walk(&mut controller, &world, DT, Vec3::ZERO, &mut commands);
    }
    close_vec(controller.position(), Vec3::Y * 0.799, 2e-6);
}

#[test]
fn shrinking_at_the_edge_clears_support_and_preserves_world_velocity() {
    let mut world = World3d::new();
    let platform = moving_platform(&mut world, Vec3::new(0.45, 0.25, 2.));
    world.set_body_linear_velocity(platform, -Vec3::X).unwrap();
    world.sync_queries().unwrap();
    let mut controller = CharacterVirtual3d::new(
        CharacterSettings3d::new(cuboid(Vec3::new(0.4, 0.3, 0.4))),
        Vec3::new(0.7, 0.32, 0.),
    )
    .unwrap();
    let narrow = controller
        .register_shape(cuboid(Vec3::new(0.1, 0.3, 0.1)))
        .unwrap();
    walk(
        &mut controller,
        &world,
        DT,
        Vec3::ZERO,
        &mut CommandBuffer3d::default(),
    );
    world.step(DT).unwrap();
    assert_eq!(controller.ground_body(), Some(platform));
    assert_eq!(controller.ground_state(), GroundState3d::OnGround);
    assert!(!controller.can_walk_stairs(Vec3::X));
    let velocity = controller.linear_velocity();
    assert!(
        controller
            .set_shape(narrow, &world.query_view().unwrap())
            .unwrap()
    );
    assert_eq!(controller.ground_body(), None);
    assert_eq!(controller.ground_velocity(), Vec3::ZERO);
    assert!(!controller.can_walk_stairs(Vec3::X));
    assert_eq!(controller.linear_velocity(), velocity);
    assert_eq!(controller.relative_velocity(), velocity);
}

fn supported_character() -> (CharacterVirtual3d, Vec<u8>) {
    let mut world = World3d::new();
    let floor = floor(&mut world);
    world.sync_queries().unwrap();
    let mut controller =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::Y * 0.82).unwrap();
    walk(
        &mut controller,
        &world,
        DT,
        Vec3::ZERO,
        &mut CommandBuffer3d::default(),
    );
    assert_eq!(controller.ground_body(), Some(floor));
    let mut state = Vec::new();
    controller.capture_state(&mut state);
    (controller, state)
}

#[test]
fn full_length_corrupt_support_payloads_are_rejected_atomically() {
    let (mut controller, good) = supported_character();
    // v2 3D layout: header(52) + params(76) + flags(4) + pos(24) + vel(12) + ground(4) + profile(4) + digest(32) = 208.
    let support = 208;
    let normal = support + 60;
    let surface_normal = support + 72;
    let separation = support + 96;
    let mut steep = (-0.866_025_4_f32).to_le_bytes().to_vec();
    steep.extend_from_slice(&0.5_f32.to_le_bytes());
    let cases = [
        (normal + 4, 0_f32.to_le_bytes().to_vec()),
        (surface_normal + 4, (-1_f32).to_le_bytes().to_vec()),
        (surface_normal, steep),
        (separation, 1_f32.to_le_bytes().to_vec()),
    ];
    controller.set_position(Vec3::new(2., 3., 4.)).unwrap();
    let mut before = Vec::new();
    let mut after = Vec::new();
    controller.capture_state(&mut before);
    for (offset, replacement) in cases {
        let mut corrupted = good.clone();
        corrupted[offset..offset + replacement.len()].copy_from_slice(&replacement);
        assert_eq!(
            controller.restore_state(&corrupted),
            Err(PhysicsError::InvalidParameter),
            "offset {offset}"
        );
        controller.capture_state(&mut after);
        assert_eq!(after, before);
    }
    controller.restore_state(&good).unwrap();
    controller.capture_state(&mut after);
    assert_eq!(after, good);
}

#[test]
fn controller_and_snapshot_reject_noncanonical_null_and_even_handles() {
    let (mut controller, good) = supported_character();
    let support = 208;
    let departed = support + 104 + 12;
    for generation in [0, 2] {
        let body = BodyId::from_raw(1, generation);
        let shape = ShapeId::from_raw(1, generation);
        let mut settings = CharacterSettings3d {
            enable_inner_body: Some(body),
            ..Default::default()
        };
        assert!(matches!(
            CharacterVirtual3d::new(settings.clone(), Vec3::ZERO),
            Err(PhysicsError::InvalidHandle)
        ));
        settings.enable_inner_body = None;
        settings.filter.exclude_body = Some(body);
        assert!(matches!(
            CharacterVirtual3d::new(settings, Vec3::ZERO),
            Err(PhysicsError::InvalidHandle)
        ));

        for (offset, raw) in [
            (support, body.raw()),
            (support + 8, shape.raw()),
            (departed, body.raw()),
        ] {
            let mut corrupted = good.clone();
            corrupted[offset..offset + 8].copy_from_slice(&raw.to_le_bytes());
            assert_eq!(
                controller.restore_state(&corrupted),
                Err(PhysicsError::InvalidHandle)
            );
            let mut after = Vec::new();
            controller.capture_state(&mut after);
            assert_eq!(after, good);
        }
    }
}

#[test]
fn filters_and_world_precision_rebases_are_part_of_rollback() {
    filter_contract!(CharacterSettings3d, CharacterVirtual3d, Vec3::ZERO);
    let start = Vec3::X * f32::MAX;
    let mut player = CharacterVirtual3d::new(Default::default(), start).unwrap();
    assert_eq!(player.shift_origin(-start), Err(PhysicsError::NonFinite));
    assert_eq!(
        baryx_core::RollbackParticipant::shift_origin(&mut player, -start),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(player.position(), start);
    #[cfg(feature = "f64-world")]
    {
        use baryx_character::CharacterVirtual3dF64;
        use baryx_foundation::math::DVec3;
        filter_contract!(CharacterSettings3d, CharacterVirtual3dF64, DVec3::ZERO);
        let start = DVec3::new(50_000.125_001, 0., 0.);
        let delta = DVec3::new(50_000.125, 0., 0.);
        let mut player = CharacterVirtual3dF64::new(Default::default(), delta).unwrap();
        player.shift_origin(start).unwrap();
        assert_eq!(player.position().x, delta.x - start.x);
    }
}

#[test]
fn proxy_and_dt_preflight_leave_controller_and_command_stream_untouched() {
    let mut world = World3d::new();
    let proxy = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    let mut player = CharacterVirtual3d::new(
        CharacterSettings3d {
            enable_inner_body: Some(proxy),
            ..Default::default()
        },
        Vec3::Y,
    )
    .unwrap();
    let mut before = Vec::new();
    player.capture_state(&mut before);
    for (kind, enabled, dt) in [
        (BodyType::Dynamic, true, DT),
        (BodyType::Static, true, DT),
        (BodyType::Kinematic, false, DT),
        (BodyType::Kinematic, true, 1e-9),
        (BodyType::Kinematic, true, 1001.),
    ] {
        world.set_body_type(proxy, kind).unwrap();
        world.set_body_enabled(proxy, enabled).unwrap();
        let query = world.sync_queries().unwrap();
        let mut commands = CommandBuffer3d::default();
        assert_eq!(
            player.update(dt, GRAVITY, &query, &mut commands),
            Err(PhysicsError::InvalidParameter)
        );
        let mut after = Vec::new();
        player.capture_state(&mut after);
        assert_eq!(before, after);
        world.apply_batch_ordered(&mut [commands]).unwrap();
        assert_eq!(world.pending_kinematic_target(proxy), None);
    }
}

#[test]
fn manual_assists_publish_the_final_proxy_pose() {
    let mut world = World3d::new();
    floor(&mut world);
    slab(&mut world, Vec3::new(1., 0.1, 0.), Vec3::new(1., 0.1, 2.));
    let proxy = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::ZERO))
        .unwrap();
    let query = world.sync_queries().unwrap();
    let mut player = CharacterVirtual3d::new(
        CharacterSettings3d {
            enable_inner_body: Some(proxy),
            ..Default::default()
        },
        Vec3::new(-0.6, 1., 0.),
    )
    .unwrap();
    assert!(player.stick_to_floor(&query).unwrap());
    assert!(player.walk_stairs(Vec3::X, &query).unwrap());
    let crouch = player.register_shape(cuboid(Vec3::splat(0.25))).unwrap();
    assert!(player.set_shape(crouch, &query).unwrap());
    let mut commands = CommandBuffer3d::default();
    player.sync_inner_body(&query, &mut commands).unwrap();
    world.apply_batch_ordered(&mut [commands]).unwrap();
    assert_eq!(world.pending_kinematic_target(proxy), None);
    assert_eq!(
        world.body_transform(proxy),
        Some(BodyPose3d::new(player.position(), player.rotation()))
    );
}

#[test]
fn support_velocity_overflow_is_atomic() {
    let mut world = World3d::new();
    let platform = moving_platform(&mut world, Vec3::new(3., 0.25, 3.));
    let mut player = CharacterVirtual3d::new(Default::default(), Vec3::Y).unwrap();
    assert!(
        player
            .stick_to_floor(&world.sync_queries().unwrap())
            .unwrap()
    );
    let speed = Vec3::X * f32::MAX;
    player.set_relative_velocity(speed).unwrap();
    world.set_body_linear_velocity(platform, speed).unwrap();
    let mut before = Vec::new();
    player.capture_state(&mut before);
    assert_eq!(
        player.update_ground_velocity(&world.sync_queries().unwrap()),
        Err(PhysicsError::NonFinite)
    );
    let mut after = Vec::new();
    player.capture_state(&mut after);
    assert_eq!(before, after);
}

#[test]
fn walking_against_carrier_preserves_relative_progress_without_stairs() {
    let mut world = World3d::new();
    let platform = moving_platform(&mut world, Vec3::new(5., 0.25, 5.));
    world
        .set_body_linear_velocity(platform, -Vec3::X * 4.)
        .unwrap();
    world.sync_queries().unwrap();
    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::Y * 0.8).unwrap();
    walk(
        &mut player,
        &world,
        DT,
        Vec3::X * 2.,
        &mut CommandBuffer3d::default(),
    );
    assert_eq!(player.ground_body(), Some(platform));
    assert!(
        (player.position().x + 2. * DT).abs() < 1e-5,
        "{:?}",
        player.position()
    );
}

#[test]
fn incoming_wall_pushes_stationary_character() {
    for gap in [0., 0.06] {
        let mut world = World3d::new();
        let start = -Vec3::X * (0.5 + gap);
        let wall = world.create_body(BodyDesc3d::kinematic_at(start)).unwrap();
        world
            .attach_shape(wall, ShapeDesc3d::new(cuboid(Vec3::new(0.25, 2., 2.))))
            .unwrap();
        world
            .set_kinematic_target(wall, start + Vec3::X * 0.1, Quat::IDENTITY)
            .unwrap();
        world.sync_queries().unwrap();
        let mut player = CharacterVirtual3d::new(
            CharacterSettings3d::new(cuboid(Vec3::splat(0.25))),
            Vec3::ZERO,
        )
        .unwrap();
        player
            .update(
                DT,
                Vec3::ZERO,
                &world.query_view().unwrap(),
                &mut CommandBuffer3d::default(),
            )
            .unwrap();
        let x = player.position().x;
        assert!(x >= 0.1 - gap - 1e-5 && x <= 0.121 - gap, "{gap} {x}");
    }
}
