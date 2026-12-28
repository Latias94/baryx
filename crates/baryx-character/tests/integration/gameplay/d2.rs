#![forbid(unsafe_code)]
use baryx_2d::{
    BodyDesc2d, DigestMode, OneWaySurface2d, ShapeDesc2d, World2d, World2dSnapshot,
    core::{scheduler::InlineScheduler, solver_sets::SolverConfig},
    foundation::{
        hash::CanonicalHasher,
        id::{BodyId, ShapeId},
        math::{Rot2, Vec2, max_f32},
        simd::SimdMode,
    },
    geom::{Box2d, Shape2d},
};
use baryx_character::{
    CharacterSettings2d, CharacterVirtual2d, GroundState2d, OneWaySurfaces2d, UpdateSettings,
};

mod fuzz;
mod regressions;

const DT: f32 = 1. / 60.;
const G: Vec2 = Vec2::new(0., -9.81);

fn cuboid(half: Vec2) -> Shape2d {
    Shape2d::Box(Box2d::try_new(half).unwrap())
}

fn slab(world: &mut World2d, center: Vec2, half: Vec2) -> (BodyId, ShapeId) {
    let body = world.create_body(BodyDesc2d::static_at(center)).unwrap();
    (
        body,
        world
            .attach_shape(body, ShapeDesc2d::new(cuboid(half)))
            .unwrap(),
    )
}

fn floor(world: &mut World2d) -> (BodyId, ShapeId) {
    slab(world, Vec2::new(0., -0.25), Vec2::new(10., 0.25))
}

fn walk(
    controller: &mut CharacterVirtual2d,
    world: &World2d,
    dt: f32,
    velocity: Vec2,
    commands: &mut baryx_2d::CommandBuffer2d,
) {
    controller.set_relative_velocity(velocity).unwrap();
    controller
        .extended_update(
            dt,
            G,
            UpdateSettings::default(),
            &world.query_view().unwrap(),
            commands,
        )
        .unwrap();
}

#[test]
fn platformer_stairs_and_downhill_snap_do_not_cancel_jump() {
    let mut world = World2d::new();
    floor(&mut world);
    slab(&mut world, Vec2::new(0.75, 0.125), Vec2::new(0.75, 0.125));
    world.sync_queries().unwrap();
    let settings = CharacterSettings2d::new(cuboid(Vec2::new(0.25, 0.5)));
    let mut player = CharacterVirtual2d::new(settings, Vec2::new(-0.33, 0.52)).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    walk(&mut player, &world, DT, Vec2::ZERO, &mut commands);
    walk(&mut player, &world, 0.125, Vec2::X * 8., &mut commands);
    assert!(
        player.position().x > 0.6 && (player.position().y - 0.77).abs() < 0.003,
        "{:?}",
        player.position()
    );
    walk(&mut player, &world, 0.2, Vec2::X * 8., &mut commands);
    assert!(
        player.position().x > 2. && (player.position().y - 0.52).abs() < 0.005,
        "{:?}",
        player.position()
    );
    assert_eq!(player.ground_state(), GroundState2d::OnGround);
    player.set_relative_velocity(Vec2::Y * 3.).unwrap();
    assert!(!player.stick_to_floor(&world.query_view().unwrap()).unwrap());
    player
        .extended_update(
            DT,
            G,
            UpdateSettings::default(),
            &world.query_view().unwrap(),
            &mut commands,
        )
        .unwrap();
    assert!(player.position().y > 0.55);
    assert_eq!(player.ground_state(), GroundState2d::InAir);
}

#[test]
fn platformer_capsule_climbs_rounded_stair_edges_at_sixty_hz() {
    let mut world = World2d::new();
    floor(&mut world);
    for (center, height) in [(0.5, 0.25), (1.5, 0.5), (2.5, 0.75)] {
        slab(
            &mut world,
            Vec2::new(center, height * 0.5),
            Vec2::new(0.5, height * 0.5),
        );
    }
    world.sync_queries().unwrap();
    let start = Vec2::new(-0.75, 0.82);
    let mut player = CharacterVirtual2d::new(CharacterSettings2d::default(), start).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    for tick in 0..96 {
        let before = player.position();
        walk(&mut player, &world, DT, Vec2::X * 2., &mut commands);
        assert!(
            player.position().x > before.x,
            "tick {tick}: {:?}",
            player.position()
        );
        assert!(player.position().x <= before.x + 0.034);
        assert!(player.position().y <= before.y + 0.401);
    }
    assert!(player.position().x > 2.25, "{:?}", player.position());
    assert!(
        (1.549..=1.571).contains(&player.position().y),
        "{:?}",
        player.position()
    );
    assert_eq!(player.ground_state(), GroundState2d::OnGround);
}

#[test]
fn platformer_stays_planted_on_walkable_slope() {
    let mut world = World2d::new();
    let rotation = Rot2::from_radians(0.5);
    let normal = rotation.rotate(Vec2::Y);
    let mut desc = BodyDesc2d::static_at(normal * -0.25);
    desc.rotation = rotation;
    let body = world.create_body(desc).unwrap();
    world
        .attach_shape(body, ShapeDesc2d::new(cuboid(Vec2::new(6., 0.25))))
        .unwrap();
    world.sync_queries().unwrap();
    let start = Vec2::Y * (0.5 + 0.313 / normal.y);
    let mut player = CharacterVirtual2d::new(CharacterSettings2d::default(), start).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    for _ in 0..120 {
        walk(&mut player, &world, DT, Vec2::ZERO, &mut commands);
    }
    assert_eq!(player.ground_state(), GroundState2d::OnGround);
    assert_eq!(player.position(), start);
    walk(&mut player, &world, 0.1, Vec2::X, &mut commands);
    assert!(
        player.position().x > 0.095 && player.position().y > start.y,
        "{:?}",
        player.position()
    );
}

#[test]
fn one_way_platform_allows_jump_land_and_replayable_drop_through() {
    let mut world = World2d::new();
    let (_, platform) = slab(&mut world, Vec2::ZERO, Vec2::new(3., 0.1));
    let rule = OneWaySurface2d {
        normal: Vec2::Y,
        tolerance: 0.02,
    };
    world.set_one_way_surface(platform, Some(rule)).unwrap();
    let mut surfaces = OneWaySurfaces2d::default();
    surfaces.insert(platform, rule, Rot2::IDENTITY).unwrap();
    world.sync_queries().unwrap();
    let mut player = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::Y * -1.)
        .unwrap()
        .with_one_way_surfaces(surfaces);
    let mut commands = baryx_2d::CommandBuffer2d::default();
    player.set_relative_velocity(Vec2::Y * 8.).unwrap();
    let mut highest = f32::NEG_INFINITY;
    let view = world.query_view().unwrap();
    for _ in 0..110 {
        player
            .extended_update(DT, G, UpdateSettings::default(), &view, &mut commands)
            .unwrap();
        highest = max_f32(highest, player.position().y);
    }
    assert!(highest > 2.1, "{highest}");
    assert_eq!(player.ground_shape(), Some(platform));
    assert!(
        (player.position().y - 0.92).abs() < 0.004,
        "{:?}",
        player.position()
    );
    assert!(player.request_drop_through());
    let mut checkpoint = Vec::new();
    player.capture_state(&mut checkpoint);
    let mut first_run = Vec::new();
    for _ in 0..50 {
        player
            .extended_update(DT, G, UpdateSettings::default(), &view, &mut commands)
            .unwrap();
        first_run.push(player.position());
    }
    assert!(player.position().y < -1.5, "{:?}", player.position());
    player.restore_state(&checkpoint).unwrap();
    for position in first_run {
        player
            .extended_update(DT, G, UpdateSettings::default(), &view, &mut commands)
            .unwrap();
        assert_eq!(player.position(), position);
    }
    player.set_position(Vec2::Y * 1.2).unwrap();
    for _ in 0..45 {
        player
            .extended_update(DT, G, UpdateSettings::default(), &view, &mut commands)
            .unwrap();
    }
    assert_eq!(player.ground_shape(), Some(platform));
}

#[test]
fn exact_moving_platform_point_velocity_includes_angular_arm() {
    let mut world = World2d::new();
    let center = Vec2::new(0., -0.25);
    let platform = world.create_body(BodyDesc2d::kinematic_at(center)).unwrap();
    world
        .attach_shape(platform, ShapeDesc2d::new(cuboid(Vec2::new(5., 0.25))))
        .unwrap();
    world.sync_queries().unwrap();
    let start = Vec2::new(2., 0.82);
    let settings = CharacterSettings2d {
        follow_platform_rotation: true,
        ..Default::default()
    };
    let mut player = CharacterVirtual2d::new(settings.clone(), start).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    walk(&mut player, &world, DT, Vec2::ZERO, &mut commands);
    let linear = Vec2::new(1.4, 0.2);
    let angular = -0.8;
    world.set_body_velocity(platform, linear, angular).unwrap();
    world.sync_queries().unwrap();
    let arm = player.ground_position() - center;
    let expected = linear + Vec2::new(-arm.y, arm.x) * angular;
    let query = world.query_view().unwrap();
    player.update_ground_velocity(&query).unwrap();
    assert_eq!(player.ground_velocity(), expected);
    let mut bytes = Vec::new();
    player.capture_state(&mut bytes);
    let mut corrected = CharacterVirtual2d::new(settings, start).unwrap();
    corrected.restore_state(&bytes).unwrap();
    let target = corrected.position() + Vec2::X * 0.001;
    let velocity = expected + Vec2::X;
    let policy = baryx_core::ReconcilePolicy::default();
    assert_eq!(
        corrected.reconcile_state(target, velocity, policy),
        Ok(baryx_core::ReconcileOutcome::SoftReconciled)
    );
    assert_eq!(corrected.position(), target);
    assert_eq!(corrected.linear_velocity(), velocity);
    assert_eq!(corrected.ground_state(), GroundState2d::OnGround);
    assert_eq!(corrected.ground_body(), Some(platform));
    assert_eq!(corrected.ground_velocity(), expected);
    assert_eq!(
        corrected.reconcile_state(target + Vec2::X, velocity, policy),
        Ok(baryx_core::ReconcileOutcome::Teleported)
    );
    assert_eq!(corrected.ground_state(), GroundState2d::InAir);
    assert_eq!(corrected.ground_body(), None);
    let pose = query.predicted_step_pose(platform, DT).unwrap();
    walk(&mut player, &world, DT, Vec2::ZERO, &mut commands);
    assert!(
        (player.position() - (pose.p + pose.q.rotate(start - center))).length() < 1e-6,
        "{:?}",
        player.position()
    );
    assert_eq!(player.ground_body(), Some(platform));
    assert!((player.rotation().rotate(Vec2::X) - pose.q.rotate(Vec2::X)).length() < 1e-6);
}

#[test]
fn top_down_slides_along_a_wall_and_stops_at_a_crease() {
    let mut world = World2d::new();
    slab(&mut world, Vec2::new(1.1, 0.), Vec2::new(0.1, 5.));
    slab(&mut world, Vec2::new(0., 2.1), Vec2::new(5., 0.1));
    world.sync_queries().unwrap();
    let settings = CharacterSettings2d::new(cuboid(Vec2::splat(0.25)))
        .with_up(Vec2::ZERO)
        .unwrap();
    let mut player = CharacterVirtual2d::new(settings, Vec2::ZERO).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    let view = world.query_view().unwrap();
    for _ in 0..2 {
        player.set_relative_velocity(Vec2::new(8., 4.)).unwrap();
        player
            .update(0.2, Vec2::ZERO, &view, &mut commands)
            .unwrap();
    }
    assert!(
        (player.position().x - 0.73).abs() < 0.002 && player.position().y > 1.5,
        "{:?}",
        player.position()
    );
    for _ in 0..30 {
        player.set_relative_velocity(Vec2::new(8., 4.)).unwrap();
        player.update(DT, Vec2::ZERO, &view, &mut commands).unwrap();
    }
    assert!(
        (player.position().x - 0.73).abs() < 0.002
            && (player.position().y - (1.6 + 8. * DT)).abs() < 0.002,
        "{:?}",
        player.position()
    );
    assert_eq!(player.relative_velocity(), Vec2::ZERO);
    assert_eq!(player.ground_state(), GroundState2d::NotSupported);
}

#[test]
fn crouching_preserves_foot_height_and_blocks_uncrouch_under_ceiling() {
    let mut world = World2d::new();
    floor(&mut world);
    slab(&mut world, Vec2::new(1.5, 1.1), Vec2::new(0.7, 0.15));
    world.sync_queries().unwrap();
    let mut player =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::Y * 0.82).unwrap();
    let standing = player.shape_id();
    let crouched = player
        .register_shape(cuboid(Vec2::new(0.25, 0.32)))
        .unwrap();
    let view = world.query_view().unwrap();
    assert!(player.set_shape(crouched, &view).unwrap());
    assert!((player.position().y - 0.34).abs() < 1e-6);
    walk(
        &mut player,
        &world,
        0.15,
        Vec2::X * 10.,
        &mut baryx_2d::CommandBuffer2d::default(),
    );
    assert!(!player.set_shape(standing, &view).unwrap());
    assert_eq!(player.shape_id(), crouched);
    assert!(player.position().x > 1.4);
}

#[test]
fn pushes_are_capped_and_exact_internal_rollback_replays() {
    let scalar = replay_pushes(SimdMode::Scalar4);
    for mode in [
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        assert_eq!(replay_pushes(mode), scalar, "{mode:?}");
    }
}

fn replay_pushes(simd_mode: SimdMode) -> Vec<([u8; 32], [u8; 32])> {
    let mut world = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            simd_mode,
            ..Default::default()
        },
    )
    .unwrap();
    let target = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::X * 1.1))
        .unwrap();
    world
        .attach_shape(target, ShapeDesc2d::new(cuboid(Vec2::splat(0.25))))
        .unwrap();
    world.sync_queries().unwrap();
    let settings = CharacterSettings2d {
        max_strength: 2.,
        ..CharacterSettings2d::default().with_up(Vec2::ZERO).unwrap()
    };
    let mut player = CharacterVirtual2d::new(settings, Vec2::ZERO).unwrap();
    let view_mass_inverse = world
        .query_view()
        .unwrap()
        .inverse_mass_at_point(target, Vec2::X * 1.1, Vec2::X)
        .unwrap();
    let profile = player.register_shape(cuboid(Vec2::splat(0.25))).unwrap();

    let mut world_snapshot = World2dSnapshot::default();
    world.capture_snapshot(&mut world_snapshot);
    let mut player_snapshot = Vec::new();
    player.capture_state(&mut player_snapshot);
    let run = |world: &mut World2d, player: &mut CharacterVirtual2d| {
        let mut hashes = Vec::new();
        let mut commands = baryx_2d::CommandBuffer2d::default();
        for tick in 0..18 {
            let view = world.query_view().unwrap();
            if tick == 4 {
                assert!(player.set_shape(profile, &view).unwrap());
            }
            player.set_relative_velocity(Vec2::X * 10.).unwrap();
            player
                .update(0.1, Vec2::ZERO, &view, &mut commands)
                .unwrap();

            world
                .apply_batch_ordered(std::slice::from_mut(&mut commands))
                .unwrap();
            if tick == 0 {
                assert!(
                    world.body_velocity(target).unwrap().0.length() / view_mass_inverse
                        <= 0.200_001
                );
            }
            assert!(world.body_velocity(target).unwrap().0.x > 0.);
            world.step_with_scheduler(DT, &InlineScheduler).unwrap();
            let mut digest = CanonicalHasher::new("character.2d.replay");
            player.encode_deterministic(&mut digest);
            hashes.push((
                world.canonical_digest(DigestMode::ExactInternal).unwrap(),
                digest.finalize(),
            ));
        }
        hashes
    };
    let expected = run(&mut world, &mut player);
    world.restore_snapshot(&world_snapshot).unwrap();
    player.restore_state(&player_snapshot).unwrap();
    assert_eq!(run(&mut world, &mut player), expected);

    player.restore_state(&player_snapshot).unwrap();
    let delta = Vec2::new(5., -3.);
    player.shift_origin(delta).unwrap();
    assert_eq!(player.position(), -delta);
    player.restore_state(&player_snapshot).unwrap();
    assert_eq!(player.position(), Vec2::ZERO);
    expected
}

#[test]
fn invalid_inputs_and_malformed_state_are_rejected_without_mutation() {
    use baryx_2d::foundation::error::PhysicsError;
    let settings = CharacterSettings2d {
        up: Vec2::Y * 2.,
        ..Default::default()
    };
    assert!(matches!(
        CharacterVirtual2d::new(settings, Vec2::ZERO),
        Err(PhysicsError::InvalidParameter)
    ));
    let mut world = World2d::new();
    world.sync_queries().unwrap();
    let mut player = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::Y).unwrap();
    assert_eq!(
        player.set_relative_velocity(Vec2::new(f32::NAN, 0.)),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(
        player.update(
            0.,
            G,
            &world.query_view().unwrap(),
            &mut baryx_2d::CommandBuffer2d::default()
        ),
        Err(PhysicsError::InvalidParameter)
    );
    let mut bytes = Vec::new();
    player.capture_state(&mut bytes);
    for count in 0..bytes.len() {
        assert!(player.restore_state(&bytes[..count]).is_err());
    }
    let mut after = Vec::new();
    player.capture_state(&mut after);
    assert_eq!(bytes, after);
}

#[cfg(feature = "f64-world")]
#[test]
fn sub_ulp_motion_and_absolute_contacts_survive_f64_rebase() {
    use baryx_2d::{World2dF64, foundation::math::DVec2};
    use baryx_character::CharacterVirtual2dF64;
    let origin = DVec2::new(50_000., 50_000.);
    let mut world = World2dF64::new();
    let floor = world
        .create_body_f64(
            origin.offset(Vec2::new(0., -0.25)),
            BodyDesc2d::static_at(Vec2::ZERO),
        )
        .unwrap();
    world
        .attach_shape(floor, ShapeDesc2d::new(cuboid(Vec2::new(3., 0.25))))
        .unwrap();
    world.rebase_local_origin(origin).unwrap();
    world.sync_queries().unwrap();
    let start = origin.offset(Vec2::Y * 0.82);
    let mut player = CharacterVirtual2dF64::new(CharacterSettings2d::default(), start).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    player.set_relative_velocity(Vec2::X * 0.04).unwrap();
    player
        .update(0.01, G, &world.query_view().unwrap(), &mut commands)
        .unwrap();
    assert!((player.position().x - start.x - 0.0004).abs() < 1e-8);
    assert_eq!(player.position().y, start.y);
    assert_eq!(player.ground_body(), Some(floor));
    let support = player.ground_position();
    let next = origin.offset(Vec2::new(100., 25.));
    world.rebase_local_origin(next).unwrap();

    assert_eq!(player.ground_position(), support);
    world.sync_queries().unwrap();
    player
        .update(0.01, G, &world.query_view().unwrap(), &mut commands)
        .unwrap();
    assert!((player.position().x - start.x - 0.0008).abs() < 1e-8);
}

#[test]
fn participant_character2d_rollback_shift_and_binary_roundtrip() {
    let mut world = World2d::new();
    let (floor_id, _) = floor(&mut world);
    let (_, one_way_shape) = slab(&mut world, Vec2::new(2.0, 0.6), Vec2::new(1.5, 0.05));
    let mut surfaces = OneWaySurfaces2d::default();
    surfaces
        .insert(
            one_way_shape,
            OneWaySurface2d {
                normal: Vec2::Y,
                tolerance: 0.02,
            },
            Rot2::IDENTITY,
        )
        .unwrap();
    let target = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(1.4, 0.28)))
        .unwrap();
    world
        .attach_shape(target, ShapeDesc2d::new(cuboid(Vec2::splat(0.25))))
        .unwrap();
    let mut player = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::Y * 0.82)
        .and_then(|player| player.try_with_one_way_surfaces(surfaces.clone()))
        .unwrap();
    let crouch_shape = cuboid(Vec2::new(0.25, 0.32));
    let crouched = player.register_shape(crouch_shape.clone()).unwrap();
    let standing = player.shape_id();
    world.sync_queries().unwrap();

    let mut commands = baryx_2d::CommandBuffer2d::default();
    walk(&mut player, &world, DT, Vec2::ZERO, &mut commands);
    assert_eq!(player.ground_body(), Some(floor_id));

    let mut snapshot = World2dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    let mut checkpoint = Vec::new();
    player.capture_state(&mut checkpoint);
    let mut binary = Vec::new();
    world.encode_binary_state(&mut binary).unwrap();
    let saved_pos = player.position();
    let saved_support = player.ground_position();
    let saved_digest = world.canonical_digest(DigestMode::ExactInternal).unwrap();

    let run = |world: &mut World2d, player: &mut CharacterVirtual2d| {
        let mut hashes = Vec::new();
        let mut commands = baryx_2d::CommandBuffer2d::default();
        for tick in 0..20 {
            let view = world.query_view().unwrap();
            if tick == 5 {
                assert!(player.set_shape(crouched, &view).unwrap());
            }
            let vel = if tick == 12 {
                Vec2::new(1.5, 3.0)
            } else {
                Vec2::X * 2.5
            };
            player.set_relative_velocity(vel).unwrap();
            player
                .extended_update(DT, G, UpdateSettings::default(), &view, &mut commands)
                .unwrap();
            world
                .apply_batch_ordered(std::slice::from_mut(&mut commands))
                .unwrap();
            world.step_with_scheduler(DT, &InlineScheduler).unwrap();
            let mut digest = CanonicalHasher::new("character.2d.participant");
            player.encode_deterministic(&mut digest);
            hashes.push((
                world.canonical_digest(DigestMode::ExactInternal).unwrap(),
                digest.finalize(),
            ));
        }
        hashes
    };

    let expected = run(&mut world, &mut player);
    assert_ne!(player.position(), saved_pos);
    assert_eq!(player.shape_id(), crouched);

    world.restore_snapshot(&snapshot).unwrap();
    player.restore_state(&checkpoint).unwrap();
    assert_eq!(player.position(), saved_pos);
    assert_eq!(player.ground_position(), saved_support);
    assert_eq!(player.ground_body(), Some(floor_id));
    assert_eq!(player.shape_id(), standing);
    assert_eq!(
        world.canonical_digest(DigestMode::ExactInternal).unwrap(),
        saved_digest
    );
    assert_eq!(run(&mut world, &mut player), expected);

    world.restore_snapshot(&snapshot).unwrap();
    player.restore_state(&checkpoint).unwrap();
    let shift = Vec2::new(7.5, -2.25);
    world.shift_origin(shift).unwrap();
    player.shift_origin(shift).unwrap();
    assert_eq!(player.position(), saved_pos - shift);
    assert_eq!(player.ground_position(), saved_support - shift);
    world.sync_queries().unwrap();
    walk(&mut player, &world, DT, Vec2::X * 2.0, &mut commands);
    assert!(player.position().x > (saved_pos - shift).x);

    // 3. BARYXWLD binary state round-trip restores both in-place and fresh worlds + handles.
    world.decode_binary_state(&binary).unwrap();
    player.restore_state(&checkpoint).unwrap();
    assert_eq!(player.position(), saved_pos);
    assert_eq!(player.ground_body(), Some(floor_id));
    assert_eq!(
        world.canonical_digest(DigestMode::ExactInternal).unwrap(),
        saved_digest
    );
    assert_eq!(run(&mut world, &mut player), expected);

    let mut fresh_world = World2d::new();
    let mut fresh_player = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::ZERO)
        .unwrap()
        .with_one_way_surfaces(surfaces);
    let fresh_crouched = fresh_player.register_shape(crouch_shape).unwrap();
    assert_eq!(fresh_crouched, crouched);
    fresh_world.decode_binary_state(&binary).unwrap();
    fresh_player.restore_state(&checkpoint).unwrap();
    assert_eq!(fresh_player.position(), saved_pos);
    assert_eq!(fresh_player.ground_body(), Some(floor_id));
    assert_eq!(
        fresh_world
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap(),
        saved_digest
    );
    assert_eq!(run(&mut fresh_world, &mut fresh_player), expected);
}

#[cfg(feature = "f64-world")]
#[test]
fn participant_character2d_f64_rollback_shift_and_binary_roundtrip() {
    use baryx_2d::{World2dF64, World2dF64Snapshot, foundation::math::DVec2};
    use baryx_character::CharacterVirtual2dF64;

    let origin = DVec2::new(50_000., 50_000.);
    let mut world = World2dF64::new();
    let floor_id = world
        .create_body_f64(
            origin.offset(Vec2::new(0., -0.25)),
            BodyDesc2d::static_at(Vec2::ZERO),
        )
        .unwrap();
    world
        .attach_shape(floor_id, ShapeDesc2d::new(cuboid(Vec2::new(6., 0.25))))
        .unwrap();
    world.rebase_local_origin(origin).unwrap();
    world.sync_queries().unwrap();

    let start = origin.offset(Vec2::Y * 0.82);
    let mut player = CharacterVirtual2dF64::new(CharacterSettings2d::default(), start).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    player.set_relative_velocity(Vec2::X * 0.4).unwrap();
    player
        .extended_update(
            DT,
            G,
            UpdateSettings::default(),
            &world.query_view().unwrap(),
            &mut commands,
        )
        .unwrap();
    assert_eq!(player.ground_body(), Some(floor_id));

    let mut snap = World2dF64Snapshot::default();
    world.capture_snapshot(&mut snap);
    let mut checkpoint = Vec::new();
    player.capture_state(&mut checkpoint);
    let mut binary = Vec::new();
    world.encode_binary_state(&mut binary).unwrap();
    let saved_pos = player.position();
    let saved_support = player.ground_position();

    for _ in 0..8 {
        player.set_relative_velocity(Vec2::X * 1.5).unwrap();
        player
            .extended_update(
                DT,
                G,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut commands,
            )
            .unwrap();
        world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    let advanced_pos = player.position();
    assert!(advanced_pos.x > saved_pos.x + 0.1);

    world.restore_snapshot(&snap).unwrap();
    player.restore_state(&checkpoint).unwrap();
    assert_eq!(player.position(), saved_pos);
    assert_eq!(player.ground_position(), saved_support);

    // Hybrid local frame shift keeps absolute DVec2 character coordinates intact.
    let next = origin.offset(Vec2::new(100., 25.));
    world.rebase_local_origin(next).unwrap();
    assert_eq!(player.position(), saved_pos);
    assert_eq!(player.ground_position(), saved_support);

    world.decode_binary_state(&binary).unwrap();
    player.restore_state(&checkpoint).unwrap();
    assert_eq!(player.position(), saved_pos);
    assert_eq!(player.ground_body(), Some(floor_id));
    for _ in 0..8 {
        player.set_relative_velocity(Vec2::X * 1.5).unwrap();
        player
            .extended_update(
                DT,
                G,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut commands,
            )
            .unwrap();
        world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    assert_eq!(player.position(), advanced_pos);
}

#[test]
fn peer_identity_participates_in_rollback() {
    let mut actor = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::ZERO).unwrap();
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
