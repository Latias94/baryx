use super::*;

#[test]
fn stair_step_preserves_the_push_on_an_approaching_crate() {
    let mut world = World2d::new();
    floor(&mut world);
    let tread = slab(&mut world, Vec2::new(0.5, 0.125), Vec2::new(0.5, 0.125)).0;
    let body = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-1.35, 0.55)))
        .unwrap();
    let mut shape = ShapeDesc2d::new(cuboid(Vec2::splat(0.25)));
    shape.density = 200.;
    world.attach_shape(body, shape).unwrap();
    world.set_body_velocity(body, Vec2::X * 10., 0.).unwrap();
    world.sync_queries().unwrap();

    let settings = CharacterSettings2d {
        knockback: baryx_character::KnockbackSettings {
            enable_dynamic_knockback: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut controller = CharacterVirtual2d::new(settings, Vec2::new(-0.45, 0.82)).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    walk(&mut controller, &world, 0.125, Vec2::X * 2., &mut commands);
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
use baryx_2d::foundation::error::PhysicsError;

fn platform(world: &mut World2d, half: Vec2) -> (BodyId, ShapeId) {
    let body = world
        .create_body(BodyDesc2d::kinematic_at(-Vec2::Y * half.y))
        .unwrap();
    let shape = world
        .attach_shape(body, ShapeDesc2d::new(cuboid(half)))
        .unwrap();
    (body, shape)
}

fn one_way(world: &mut World2d, shape: ShapeId) -> OneWaySurfaces2d {
    let mut surfaces = OneWaySurfaces2d::default();
    let rule = OneWaySurface2d {
        normal: Vec2::Y,
        tolerance: 0.02,
    };
    world.set_one_way_surface(shape, Some(rule)).unwrap();
    surfaces.insert(shape, rule, Rot2::IDENTITY).unwrap();
    surfaces
}

fn digest(world: &World2d, player: &CharacterVirtual2d) -> ([u8; 32], [u8; 32]) {
    let mut hasher = CanonicalHasher::new("character.2d.platform.replay");
    player.encode_deterministic(&mut hasher);
    (
        world.canonical_digest(DigestMode::ExactInternal).unwrap(),
        hasher.finalize(),
    )
}

fn near(actual: Vec2, expected: Vec2, tolerance: f32) {
    assert!(
        (actual - expected).length() <= tolerance,
        "actual {actual:?}, expected {expected:?}"
    );
}

#[test]
fn descending_platform_jump_continues_relative_motion_after_rollback() {
    let mut world = World2d::new();
    let (body, _) = platform(&mut world, Vec2::new(3., 0.25));
    world.set_body_velocity(body, -Vec2::Y * 4., 0.).unwrap();
    world.sync_queries().unwrap();
    let mut player =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::Y * 0.8).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    walk(&mut player, &world, DT, Vec2::ZERO, &mut commands);
    world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    let before = player.position();
    walk(&mut player, &world, DT, Vec2::Y * 2., &mut commands);
    near(
        player.position(),
        before + (-Vec2::Y * 2. + G * DT) * DT,
        1e-6,
    );
    world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    let mut checkpoint = Vec::new();
    let mut snapshot = World2dSnapshot::default();
    player.capture_state(&mut checkpoint);
    world.capture_snapshot(&mut snapshot);
    let run = |world: &mut World2d, player: &mut CharacterVirtual2d| {
        let mut commands = baryx_2d::CommandBuffer2d::default();
        let mut expected = player.position();
        let mut velocity = -Vec2::Y * 2. + G * DT;
        (0..8)
            .map(|tick| {
                let platform_speed = if tick == 0 { -5. } else { -4. };
                world
                    .set_body_velocity(body, Vec2::Y * platform_speed, 0.)
                    .unwrap();
                world.sync_queries().unwrap();
                player
                    .update(DT, G, &world.query_view().unwrap(), &mut commands)
                    .unwrap();
                velocity += G * DT;
                expected += velocity * DT;
                near(player.position(), expected, 2e-6);
                near(player.linear_velocity(), velocity, 2e-6);
                assert_eq!(player.ground_state(), GroundState2d::InAir, "tick {tick}");
                world.step_with_scheduler(DT, &InlineScheduler).unwrap();
                digest(world, player)
            })
            .collect::<Vec<_>>()
    };
    let expected = run(&mut world, &mut player);
    world.restore_snapshot(&snapshot).unwrap();
    let mut restored = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::ZERO).unwrap();
    restored.restore_state(&checkpoint).unwrap();
    assert_eq!(run(&mut world, &mut restored), expected);
}

#[test]
fn glancing_wall_preserves_tangential_displacement() {
    let mut world = World2d::new();
    slab(&mut world, Vec2::X * 1.25, Vec2::new(0.25, 5.));
    world.sync_queries().unwrap();
    let settings = CharacterSettings2d::new(cuboid(Vec2::splat(0.25)))
        .with_up(Vec2::ZERO)
        .unwrap();
    let mut player = CharacterVirtual2d::new(settings, Vec2::X * 0.728).unwrap();
    player.set_relative_velocity(Vec2::new(0.023, 1.)).unwrap();
    player
        .update(
            1.,
            Vec2::ZERO,
            &world.query_view().unwrap(),
            &mut baryx_2d::CommandBuffer2d::default(),
        )
        .unwrap();
    near(player.position(), Vec2::new(0.73, 1.), 2e-5);
    near(player.relative_velocity(), Vec2::Y, 2e-5);
}

#[test]
fn rotating_platform_preserves_radius_local_position_and_heading_for_ten_seconds() {
    let mut world = World2d::new();
    let (body, _) = platform(&mut world, Vec2::new(5., 0.25));
    world.sync_queries().unwrap();
    let start = Vec2::new(2., 0.82);
    let local = start + Vec2::Y * 0.25;
    let mut player = CharacterVirtual2d::new(
        CharacterSettings2d {
            follow_platform_rotation: true,
            ..Default::default()
        },
        start,
    )
    .unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    for tick in 0..600 {
        let omega = if tick / 16 % 2 == 0 { 1.2 } else { -1.2 };
        world.set_body_velocity(body, Vec2::ZERO, omega).unwrap();
        world.sync_queries().unwrap();
        player
            .update(DT, G, &world.query_view().unwrap(), &mut commands)
            .unwrap();
        assert_eq!(player.ground_body(), Some(body), "tick {tick}");
        world.step_with_scheduler(DT, &InlineScheduler).unwrap();
        let pose = world.body_transform(body).unwrap();
        let arm = player.position() - pose.p;
        assert!((arm.length() - local.length()).abs() < 0.001);
        near(pose.q.inv_rotate(arm), local, 0.001);
        near(
            player.rotation().rotate(Vec2::X),
            pose.q.rotate(Vec2::X),
            0.001,
        );
    }
}

#[test]
fn target_driven_platform_carries_translation_rotation_and_point_velocity() {
    let mut world = World2d::new();
    let (body, _) = platform(&mut world, Vec2::new(5., 0.25));
    world.sync_queries().unwrap();
    let start = Vec2::new(2., 0.82);
    let local = start + Vec2::Y * 0.25;
    let mut player = CharacterVirtual2d::new(
        CharacterSettings2d {
            follow_platform_rotation: true,
            ..Default::default()
        },
        start,
    )
    .unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    walk(&mut player, &world, DT, Vec2::ZERO, &mut commands);
    for tick in 1..=180 {
        let t = tick as f32 * DT;
        let target = Vec2::new(t * 1.5, t * 0.2 - 0.25);
        let rotation = Rot2::from_radians((16 - (tick % 32 - 16_i32).abs()) as f32 * 0.02);
        world.set_kinematic_target(body, target, rotation).unwrap();
        let query = world.query_view().unwrap();
        let expected_velocity = (target + rotation.rotate(local) - player.position()) * (1. / DT);

        player.update(DT, G, &query, &mut commands).unwrap();
        assert_eq!(player.ground_body(), Some(body));
        near(player.position(), target + rotation.rotate(local), 0.001);
        near(
            player.rotation().rotate(Vec2::X),
            rotation.rotate(Vec2::X),
            0.001,
        );
        near(player.ground_velocity(), expected_velocity, 0.001);
        world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
}

#[test]
fn jump_that_peaks_one_centimeter_below_a_one_way_top_falls_back_through() {
    let mut world = World2d::new();
    let (_, shape) = slab(&mut world, Vec2::ZERO, Vec2::new(3., 0.1));
    let surfaces = one_way(&mut world, shape);
    world.sync_queries().unwrap();
    let ascent_ticks = 36;
    let initial_velocity = -G.y * DT * (ascent_ticks as f32 + 0.5);
    let rise = -G.y * DT * DT * ascent_ticks as f32 * ascent_ticks as f32 * 0.5;
    let mut player =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::Y * (0.89 - rise))
            .unwrap()
            .with_one_way_surfaces(surfaces);
    player
        .set_relative_velocity(Vec2::Y * initial_velocity)
        .unwrap();
    let query = world.query_view().unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    let mut apex = f32::NEG_INFINITY;
    for _ in 0..90 {
        player
            .extended_update(DT, G, UpdateSettings::default(), &query, &mut commands)
            .unwrap();
        assert_eq!(player.ground_body(), None);
        apex = max_f32(apex, player.position().y);
    }
    assert!((apex - 0.89).abs() < 2e-5, "apex {apex}");
    assert!(player.position().y < -2.);
}

#[test]
fn one_way_passage_survives_an_in_overlap_reversal_and_rollback() {
    let mut world = World2d::new();
    let (_, shape) = slab(&mut world, Vec2::ZERO, Vec2::new(3., 0.1));
    let surfaces = one_way(&mut world, shape);
    world.sync_queries().unwrap();
    let query = world.query_view().unwrap();
    let mut player = CharacterVirtual2d::new(CharacterSettings2d::default(), -Vec2::Y)
        .unwrap()
        .with_one_way_surfaces(surfaces.clone());
    let mut commands = baryx_2d::CommandBuffer2d::default();
    player.set_relative_velocity(Vec2::Y * 4.).unwrap();
    player
        .update(0.4725, Vec2::ZERO, &query, &mut commands)
        .unwrap();
    near(player.position(), Vec2::Y * 0.89, 1e-5);
    let mut checkpoint = Vec::new();
    player.capture_state(&mut checkpoint);
    let run = |player: &mut CharacterVirtual2d| {
        player.set_relative_velocity(-Vec2::Y).unwrap();
        assert!(!player.stick_to_floor(&query).unwrap());
        let mut commands = baryx_2d::CommandBuffer2d::default();
        (0..48)
            .map(|_| {
                player
                    .extended_update(DT, G, UpdateSettings::default(), &query, &mut commands)
                    .unwrap();
                assert_eq!(player.ground_body(), None);
                digest(&world, player)
            })
            .collect::<Vec<_>>()
    };
    let expected = run(&mut player);
    assert!(player.position().y < -1.);
    let mut restored = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::ZERO)
        .unwrap()
        .with_one_way_surfaces(surfaces);
    restored.restore_state(&checkpoint).unwrap();
    assert_eq!(run(&mut restored), expected);
    let rise = 1.3 - restored.position().y;
    restored.set_relative_velocity(Vec2::Y * rise).unwrap();
    restored
        .update(1., Vec2::ZERO, &query, &mut commands)
        .unwrap();
    near(restored.position(), Vec2::Y * 1.3, 1e-5);
    restored.set_relative_velocity(-Vec2::Y).unwrap();
    assert!(restored.stick_to_floor(&query).unwrap());
    assert_eq!(restored.ground_shape(), Some(shape));
}

#[test]
fn drop_through_fast_ascending_one_way_uses_the_predicted_frame_and_replays() {
    let mut world = World2d::new();
    let (body, shape) = platform(&mut world, Vec2::new(3., 0.1));
    let surfaces = one_way(&mut world, shape);
    world.set_body_velocity(body, Vec2::Y * 10., 0.).unwrap();
    world.sync_queries().unwrap();
    let mut player = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::Y * 0.82)
        .unwrap()
        .with_one_way_surfaces(surfaces.clone());
    let mut commands = baryx_2d::CommandBuffer2d::default();
    walk(&mut player, &world, DT, Vec2::ZERO, &mut commands);
    world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert_eq!(player.ground_shape(), Some(shape));
    assert!(player.request_drop_through());
    player
        .update(DT, G, &world.query_view().unwrap(), &mut commands)
        .unwrap();
    world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    let mut checkpoint = Vec::new();
    let mut snapshot = World2dSnapshot::default();
    player.capture_state(&mut checkpoint);
    world.capture_snapshot(&mut snapshot);
    let run = |world: &mut World2d, player: &mut CharacterVirtual2d| {
        let mut commands = baryx_2d::CommandBuffer2d::default();
        let mut height = player.position().y - world.body_transform(body).unwrap().p.y;
        let mut speed = G.y * DT;
        (0..45)
            .map(|tick| {
                player
                    .extended_update(
                        DT,
                        G,
                        UpdateSettings::default(),
                        &world.query_view().unwrap(),
                        &mut commands,
                    )
                    .unwrap();
                assert_eq!(player.ground_body(), None, "tick {tick}");
                world.step_with_scheduler(DT, &InlineScheduler).unwrap();
                speed += G.y * DT;
                height += speed * DT;
                let actual = player.position().y - world.body_transform(body).unwrap().p.y;
                assert!(
                    (actual - height).abs() < 3e-5,
                    "tick {tick}: {actual} != {height}"
                );
                digest(world, player)
            })
            .collect::<Vec<_>>()
    };
    let expected = run(&mut world, &mut player);
    assert!(player.position().y - world.body_transform(body).unwrap().p.y < -1.);
    world.restore_snapshot(&snapshot).unwrap();
    let mut restored = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::ZERO)
        .unwrap()
        .with_one_way_surfaces(surfaces);
    restored.restore_state(&checkpoint).unwrap();
    assert_eq!(run(&mut world, &mut restored), expected);
}

#[test]
fn coplanar_targets_are_pushed_independently_of_contact_plane_merging() {
    for first_is_static in [false, true] {
        let mut world = World2d::new();
        let mut targets = Vec::new();
        for (index, y) in [-0.25, 0.25].into_iter().enumerate() {
            let position = Vec2::new(1.25, y);
            let desc = if first_is_static && index == 0 {
                BodyDesc2d::static_at(position)
            } else {
                BodyDesc2d::dynamic_at(position)
            };
            let target = world.create_body(desc).unwrap();
            world
                .attach_shape(target, ShapeDesc2d::new(cuboid(Vec2::splat(0.25))))
                .unwrap();
            if !first_is_static || index != 0 {
                targets.push(target);
            }
        }
        world.sync_queries().unwrap();
        let settings = CharacterSettings2d {
            max_strength: 1000.,
            ..CharacterSettings2d::new(cuboid(Vec2::new(0.25, 0.45)))
                .with_up(Vec2::ZERO)
                .unwrap()
        };
        let mut player = CharacterVirtual2d::new(settings, Vec2::X * 0.73).unwrap();
        player.set_relative_velocity(Vec2::X * 4.).unwrap();
        let mut commands = baryx_2d::CommandBuffer2d::default();
        player
            .update(0.1, Vec2::ZERO, &world.query_view().unwrap(), &mut commands)
            .unwrap();

        world
            .apply_batch_ordered(std::slice::from_mut(&mut commands))
            .unwrap();
        for target in targets {
            assert!(world.body_velocity(target).unwrap().0.x > 0.);
        }
    }
}

#[test]
fn shrinking_at_the_edge_clears_support_and_preserves_world_velocity() {
    let mut world = World2d::new();
    let (body, _) = platform(&mut world, Vec2::new(0.45, 0.25));
    world.set_body_velocity(body, -Vec2::X, 0.).unwrap();
    world.sync_queries().unwrap();
    let mut player = CharacterVirtual2d::new(
        CharacterSettings2d::new(cuboid(Vec2::new(0.4, 0.3))),
        Vec2::new(0.7, 0.32),
    )
    .unwrap();
    let narrow = player.register_shape(cuboid(Vec2::new(0.1, 0.3))).unwrap();
    walk(
        &mut player,
        &world,
        DT,
        Vec2::ZERO,
        &mut baryx_2d::CommandBuffer2d::default(),
    );
    world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert_eq!(player.ground_body(), Some(body));
    assert_eq!(player.ground_state(), GroundState2d::OnGround);
    assert!(!player.can_walk_stairs(Vec2::X));
    let velocity = player.linear_velocity();
    assert!(
        player
            .set_shape(narrow, &world.query_view().unwrap())
            .unwrap()
    );
    assert_eq!(player.ground_body(), None);
    assert_eq!(player.ground_velocity(), Vec2::ZERO);
    assert!(!player.can_walk_stairs(Vec2::X));
    assert_eq!(player.linear_velocity(), velocity);
    assert_eq!(player.relative_velocity(), velocity);
}

fn supported_one_way_character() -> (CharacterVirtual2d, Vec<u8>, BodyId, ShapeId) {
    let mut world = World2d::new();
    let (body, shape) = floor(&mut world);
    let surfaces = one_way(&mut world, shape);
    world.sync_queries().unwrap();
    let mut player = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::Y * 0.82)
        .unwrap()
        .with_one_way_surfaces(surfaces);
    walk(
        &mut player,
        &world,
        DT,
        Vec2::ZERO,
        &mut baryx_2d::CommandBuffer2d::default(),
    );
    assert_eq!(player.ground_shape(), Some(shape));
    let mut bytes = Vec::new();
    player.capture_state(&mut bytes);
    (player, bytes, body, shape)
}

#[test]
fn full_length_corrupt_support_payloads_are_rejected_atomically() {
    let (mut player, good, body, shape) = supported_one_way_character();
    // v2 2D f32 layout: header(76) + ignored(16) + params(56) + flags(4) + pos(8) + vel(8) + ground(4) + profile(4) + digest(32) = 208.
    let support = 208;
    let normal = support + 44;
    let surface_normal = support + 52;
    let separation = support + 68;
    let ignore_body = 4 + 32 + 32 + 8;
    let mut ignored = body.raw().to_le_bytes().to_vec();
    ignored.extend_from_slice(&shape.raw().to_le_bytes());
    let mut steep = (-0.866_025_4_f32).to_le_bytes().to_vec();
    steep.extend_from_slice(&0.5_f32.to_le_bytes());
    let cases = [
        (normal + 4, 0_f32.to_le_bytes().to_vec()),
        (surface_normal + 4, (-1_f32).to_le_bytes().to_vec()),
        (surface_normal, steep),
        (separation, 1_f32.to_le_bytes().to_vec()),
        (ignore_body, ignored),
    ];
    player.set_position(Vec2::new(2., 3.)).unwrap();
    let mut before = Vec::new();
    let mut after = Vec::new();
    player.capture_state(&mut before);
    for (offset, replacement) in cases {
        let mut corrupted = good.clone();
        corrupted[offset..offset + replacement.len()].copy_from_slice(&replacement);
        assert_eq!(
            player.restore_state(&corrupted),
            Err(PhysicsError::InvalidParameter),
            "offset {offset}"
        );
        player.capture_state(&mut after);
        assert_eq!(after, before);
    }
    player.restore_state(&good).unwrap();
    assert_eq!(player.ground_shape(), Some(shape));

    let mut latched_support = good.clone();
    let count = good.len() - 8;
    latched_support[count..].copy_from_slice(&1_u64.to_le_bytes());
    latched_support.extend_from_slice(&body.raw().to_le_bytes());
    latched_support.extend_from_slice(&shape.raw().to_le_bytes());
    assert_eq!(
        player.restore_state(&latched_support),
        Err(PhysicsError::InvalidParameter)
    );
    player.capture_state(&mut after);
    assert_eq!(after, good);
}

#[test]
fn controller_one_way_rules_and_snapshots_reject_impossible_handles() {
    let mut surfaces = OneWaySurfaces2d::default();
    let rule = OneWaySurface2d {
        normal: Vec2::Y,
        tolerance: 0.02,
    };
    for generation in [0, 2] {
        let body = BodyId::from_raw(1, generation);
        let shape = ShapeId::from_raw(1, generation);
        let mut settings = CharacterSettings2d {
            enable_inner_body: Some(body),
            ..Default::default()
        };
        assert!(matches!(
            CharacterVirtual2d::new(settings.clone(), Vec2::ZERO),
            Err(PhysicsError::InvalidHandle)
        ));
        settings.enable_inner_body = None;
        settings.filter.exclude_body = Some(body);
        assert!(matches!(
            CharacterVirtual2d::new(settings, Vec2::ZERO),
            Err(PhysicsError::InvalidHandle)
        ));
        assert_eq!(
            surfaces.insert(shape, rule, Rot2::IDENTITY),
            Err(PhysicsError::InvalidHandle)
        );

        let (mut player, good, _, _) = supported_one_way_character();
        let support = 208;
        let ignore_body = 4 + 32 + 32 + 8;
        for (offset, raw) in [
            (support, body.raw()),
            (support + 8, shape.raw()),
            (ignore_body, body.raw()),
            (ignore_body + 8, shape.raw()),
        ] {
            let mut corrupted = good.clone();
            corrupted[offset..offset + 8].copy_from_slice(&raw.to_le_bytes());
            assert_eq!(
                player.restore_state(&corrupted),
                Err(PhysicsError::InvalidHandle)
            );
            let mut after = Vec::new();
            player.capture_state(&mut after);
            assert_eq!(after, good);
        }
    }
}

#[test]
fn filters_and_world_precision_rebases_are_part_of_rollback() {
    filter_contract!(CharacterSettings2d, CharacterVirtual2d, Vec2::ZERO);
    let start = Vec2::X * f32::MAX;
    let mut player = CharacterVirtual2d::new(Default::default(), start).unwrap();
    assert_eq!(player.shift_origin(-start), Err(PhysicsError::NonFinite));
    assert_eq!(
        baryx_core::RollbackParticipant::shift_origin(&mut player, -start),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(player.position(), start);
    #[cfg(feature = "f64-world")]
    {
        use baryx_character::CharacterVirtual2dF64;
        use baryx_foundation::math::DVec2;
        filter_contract!(CharacterSettings2d, CharacterVirtual2dF64, DVec2::ZERO);
        let start = DVec2::new(50_000.125_001, 0.);
        let delta = DVec2::new(50_000.125, 0.);
        let mut player = CharacterVirtual2dF64::new(Default::default(), delta).unwrap();
        player.shift_origin(start).unwrap();
        assert_eq!(player.position().x, delta.x - start.x);
    }
}

#[test]
fn destroyed_one_way_platform_retires_passage_and_partial_drops_are_invalid() {
    let mut world = World2d::new();
    let (body, shape) = slab(&mut world, Vec2::ZERO, Vec2::new(3., 0.1));
    let surfaces = one_way(&mut world, shape);
    world.sync_queries().unwrap();
    let mut player = CharacterVirtual2d::new(Default::default(), -Vec2::Y)
        .unwrap()
        .with_one_way_surfaces(surfaces);
    let mut commands = baryx_2d::CommandBuffer2d::default();
    player.set_relative_velocity(Vec2::Y * 4.).unwrap();
    player
        .update(
            0.4725,
            Vec2::ZERO,
            &world.query_view().unwrap(),
            &mut commands,
        )
        .unwrap();
    let mut bytes = Vec::new();
    player.capture_state(&mut bytes);
    let overlapping = bytes.len();
    world.destroy_body(body).unwrap();
    world.sync_queries().unwrap();
    player
        .update(DT, Vec2::ZERO, &world.query_view().unwrap(), &mut commands)
        .unwrap();
    player.capture_state(&mut bytes);
    assert_eq!(bytes.len() + 16, overlapping);
    let shape_offset = 4 + 32 + 32 + 8 + 8;
    bytes[shape_offset..shape_offset + 8].copy_from_slice(&shape.raw().to_le_bytes());
    assert_eq!(
        player.restore_state(&bytes),
        Err(PhysicsError::InvalidHandle)
    );
}

#[test]
fn support_overflow_does_not_publish_a_snap_or_velocity_refresh() {
    let mut world = World2d::new();
    let (body, _) = platform(&mut world, Vec2::new(3., 0.25));
    world.sync_queries().unwrap();
    let mut player = CharacterVirtual2d::new(Default::default(), Vec2::Y).unwrap();
    assert!(player.stick_to_floor(&world.query_view().unwrap()).unwrap());
    let speed = Vec2::X * f32::MAX;
    player.set_relative_velocity(speed).unwrap();
    world.set_body_velocity(body, speed, 0.).unwrap();
    world.sync_queries().unwrap();
    let query = world.query_view().unwrap();
    let before = digest(&world, &player);
    assert_eq!(
        player.update_ground_velocity(&query),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(digest(&world, &player), before);
    player.set_position(Vec2::Y).unwrap();
    player.set_relative_velocity(-speed).unwrap();
    let before = digest(&world, &player);
    assert_eq!(player.stick_to_floor(&query), Err(PhysicsError::NonFinite));
    assert_eq!(digest(&world, &player), before);
}
