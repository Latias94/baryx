//! Allocation checks for warmed character updates and snapshots.

use crate::COUNTER;

fn assert_reuses_allocations(mut tick: impl FnMut(u64)) {
    for index in 0..8 {
        tick(index);
    }
    let before = COUNTER.counts();
    for index in 8..136 {
        tick(index);
    }
    assert_eq!(COUNTER.counts(), before);
}

#[test]
fn warmed_sweeps_pushes_and_rollback_do_not_allocate() {
    let _guard = crate::MEASURE.lock().unwrap();
    #[cfg(feature = "2d")]
    check_2d();
    #[cfg(feature = "3d")]
    check_3d();
    check_character_debug_draw_zero_alloc();
}

#[cfg(feature = "2d")]
fn check_2d() {
    use baryx_2d::{
        BodyDesc2d, ShapeDesc2d, World2d,
        foundation::math::Vec2,
        geom::{Box2d, Shape2d},
    };
    use baryx_character::{CharacterSettings2d, CharacterVirtual2d, UpdateSettings};
    let mut world = World2d::new();
    let floor = world
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.25))
        .unwrap();
    let target = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(1.4, 0.4)))
        .unwrap();
    for (body, half) in [(floor, Vec2::new(4., 0.25)), (target, Vec2::new(0.25, 0.4))] {
        world
            .attach_shape(
                body,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(half).unwrap())),
            )
            .unwrap();
    }
    world.sync_queries().unwrap();
    let query = world.query_view().unwrap();
    let mut character =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::Y * 0.82).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    let mut rollback = Vec::new();
    let mut end_of_tick = Vec::new();
    character.set_relative_velocity(Vec2::X * 4.).unwrap();
    character.capture_state(&mut rollback);
    assert_reuses_allocations(|_| {
        commands.clear(0);
        character.restore_state(&rollback).unwrap();
        character
            .extended_update(
                0.25,
                -Vec2::Y * 9.81,
                UpdateSettings::default(),
                &query,
                &mut commands,
            )
            .unwrap();
        assert_eq!(character.ground_body(), Some(floor));
        assert!(character.position().x > 0.5 && character.position().x < 0.9);

        character.capture_state(&mut end_of_tick);
    });
    world.apply_batch_ordered(&mut [commands]).unwrap();
    assert!(world.body_velocity(target).unwrap().0.x > 0.);
}

#[cfg(feature = "3d")]
fn check_3d() {
    use baryx_3d::{BodyDesc3d, Box3d, CommandBuffer3d, Shape3d, ShapeDesc3d, Vec3, World3d};
    use baryx_character::{CharacterSettings3d, CharacterVirtual3d, UpdateSettings};
    let mut world = World3d::new();
    let floor = world
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.25))
        .unwrap();
    let target = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.4, 0.4, 0.)))
        .unwrap();
    for (body, half) in [
        (floor, Vec3::new(4., 0.25, 4.)),
        (target, Vec3::new(0.25, 0.4, 0.4)),
    ] {
        world
            .attach_shape(
                body,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap())),
            )
            .unwrap();
    }
    world.sync_queries().unwrap();
    let mut character =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::Y * 0.82).unwrap();
    let mut commands = [CommandBuffer3d::default()];
    let mut rollback = Vec::new();
    let mut end_of_tick = Vec::new();
    character.set_relative_velocity(Vec3::X * 4.).unwrap();
    character.capture_state(&mut rollback);
    assert_reuses_allocations(|index| {
        commands[0].clear(index);
        character.restore_state(&rollback).unwrap();
        character
            .extended_update(
                0.25,
                -Vec3::Y * 9.81,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut commands[0],
            )
            .unwrap();
        assert_eq!(character.ground_body(), Some(floor));
        assert!(character.position().x > 0.5 && character.position().x < 0.9);
        character.capture_state(&mut end_of_tick);
    });
    world.apply_batch_ordered(&mut commands).unwrap();
    assert!(world.body_velocity(target).unwrap().0.x > 0.);
}

#[test]
fn participant_checkpoints_and_state_digests_do_not_allocate() {
    let _guard = crate::MEASURE.lock().unwrap();
    #[cfg(feature = "2d")]
    check_participant_2d();
    #[cfg(feature = "3d")]
    check_participant_3d();
}

#[cfg(feature = "2d")]
fn check_participant_2d() {
    use baryx_2d::{
        BodyDesc2d, ShapeDesc2d, World2d, World2dSnapshot,
        foundation::math::Vec2,
        geom::{Box2d, Shape2d},
    };
    use baryx_character::{CharacterSettings2d, CharacterVirtual2d, UpdateSettings};
    let mut world = World2d::new();
    let floor = world
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.25))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(4., 0.25)).unwrap())),
        )
        .unwrap();
    world.sync_queries().unwrap();
    let mut player =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::Y * 0.82).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    let mut snap = World2dSnapshot::default();
    let mut end_of_tick = World2dSnapshot::default();
    player.set_relative_velocity(Vec2::X * 2.).unwrap();
    world.capture_snapshot(&mut snap);
    world.capture_snapshot(&mut end_of_tick);
    let mut checkpoint = Vec::new();
    player.capture_state(&mut checkpoint);
    let digest = player.state_digest();
    let mut bytes = Vec::new();
    assert_reuses_allocations(|_| {
        commands.clear(0);
        world.restore_snapshot(&snap).unwrap();
        player.restore_state(&checkpoint).unwrap();
        assert_eq!(digest, player.state_digest());
        world.sync_queries().unwrap();
        player
            .extended_update(
                0.25,
                -Vec2::Y * 9.81,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut commands,
            )
            .unwrap();
        assert_eq!(player.ground_body(), Some(floor));
        world.capture_snapshot(&mut end_of_tick);
        world.restore_snapshot(&end_of_tick).unwrap();
        bytes.clear();
        baryx_core::RollbackParticipant::capture_state(&player, &mut bytes);
        baryx_core::RollbackParticipant::validate_state(&player, &bytes).unwrap();
        let end_digest = player.state_digest();
        baryx_core::RollbackParticipant::restore_state(&mut player, &bytes).unwrap();
        assert_eq!(end_digest, player.state_digest());
    });
}

#[cfg(feature = "3d")]
fn check_participant_3d() {
    use baryx_3d::{
        BodyDesc3d, Box3d, CommandBuffer3d, Shape3d, ShapeDesc3d, Vec3, World3d, World3dSnapshot,
    };
    use baryx_character::{CharacterSettings3d, CharacterVirtual3d, UpdateSettings};
    let mut world = World3d::new();
    world.reserve_rollback_capacity(8, 8, 16, 12).unwrap();
    let floor = world
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.25))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(4., 0.25, 4.)).unwrap(),
            )),
        )
        .unwrap();
    world.sync_queries().unwrap();
    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::Y * 0.82).unwrap();
    let mut commands = CommandBuffer3d::default();
    let mut snap = World3dSnapshot::default();
    let mut end_of_tick = World3dSnapshot::default();
    player.set_relative_velocity(Vec3::X * 2.).unwrap();
    world.capture_snapshot(&mut snap);
    world.capture_snapshot(&mut end_of_tick);
    let mut checkpoint = Vec::new();
    player.capture_state(&mut checkpoint);
    let digest = player.state_digest();
    let mut bytes = Vec::new();
    assert_reuses_allocations(|index| {
        commands.clear(index);
        world.restore_snapshot(&snap).unwrap();
        player.restore_state(&checkpoint).unwrap();
        assert_eq!(digest, player.state_digest());
        world.sync_queries().unwrap();
        player
            .extended_update(
                0.25,
                -Vec3::Y * 9.81,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut commands,
            )
            .unwrap();
        assert_eq!(player.ground_body(), Some(floor));
        world.capture_snapshot(&mut end_of_tick);
        world.restore_snapshot(&end_of_tick).unwrap();
        bytes.clear();
        baryx_core::RollbackParticipant::capture_state(&player, &mut bytes);
        baryx_core::RollbackParticipant::validate_state(&player, &bytes).unwrap();
        let end_digest = player.state_digest();
        baryx_core::RollbackParticipant::restore_state(&mut player, &bytes).unwrap();
        assert_eq!(end_digest, player.state_digest());
    });
}

#[test]
fn peers_sensors_and_active_contacts_do_not_allocate_in_steady_state() {
    let _guard = crate::MEASURE.lock().unwrap();
    #[cfg(feature = "2d")]
    check_peers_and_sensors_2d();
    #[cfg(feature = "3d")]
    check_peers_and_sensors_3d();
}

#[cfg(feature = "2d")]
fn check_peers_and_sensors_2d() {
    use baryx_2d::{
        BodyDesc2d, CommandBuffer2d, SensorMode, ShapeDesc2d, World2d,
        foundation::math::Vec2,
        geom::{Box2d, Shape2d},
    };
    use baryx_character::{
        CharacterSettings2d, CharacterVirtual2d, DefaultContactListener, UpdateSettings,
    };
    let mut world = World2d::new();
    let floor = world
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.25))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(4., 0.25)).unwrap())),
        )
        .unwrap();
    let sensor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.2, 0.8)))
        .unwrap();
    let mut sensor_desc =
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.4, 0.8)).unwrap()));
    sensor_desc.is_sensor = true;
    world.attach_shape(sensor, sensor_desc).unwrap();
    world.sync_queries().unwrap();
    let query = world.query_view().unwrap();
    let mut settings = CharacterSettings2d::default();
    settings.filter.sensor_mode = SensorMode::Include;
    let mut alice = CharacterVirtual2d::new(settings.clone(), Vec2::Y * 0.82).unwrap();
    let bob = CharacterVirtual2d::new(settings, Vec2::new(0.75, 0.82)).unwrap();
    let peers = [bob.as_peer(2)];
    let mut listener = DefaultContactListener;
    let mut commands = CommandBuffer2d::default();
    let mut checkpoint = Vec::new();
    let mut out = Vec::new();
    alice.set_relative_velocity(Vec2::X * 2.).unwrap();
    alice.capture_state(&mut checkpoint);
    assert_reuses_allocations(|index| {
        commands.clear(index);
        alice.restore_state(&checkpoint).unwrap();
        alice
            .extended_update_with(
                0.1,
                -Vec2::Y * 9.81,
                UpdateSettings::default(),
                &query,
                &peers,
                &mut listener,
                &mut commands,
            )
            .unwrap();
        assert!(alice.has_collided_with_peer(2));
        assert!(alice.active_contacts().iter().any(|c| c.is_sensor));
        alice.capture_state(&mut out);
    });
}

#[cfg(feature = "3d")]
fn check_peers_and_sensors_3d() {
    use baryx_3d::{
        BodyDesc3d, Box3d, CommandBuffer3d, SensorMode, Shape3d, ShapeDesc3d, Vec3, World3d,
    };
    use baryx_character::{
        CharacterSettings3d, CharacterVirtual3d, DefaultContactListener, UpdateSettings,
    };
    let mut world = World3d::new();
    let floor = world
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.25))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(4., 0.25, 4.)).unwrap(),
            )),
        )
        .unwrap();
    let sensor = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.2, 0.8, 0.)))
        .unwrap();
    let mut sensor_desc = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(0.4, 0.8, 1.)).unwrap(),
    ));
    sensor_desc.is_sensor = true;
    world.attach_shape(sensor, sensor_desc).unwrap();
    world.sync_queries().unwrap();
    let query = world.query_view().unwrap();
    let mut settings = CharacterSettings3d::default();
    settings.filter.sensor_mode = SensorMode::Include;
    let mut alice = CharacterVirtual3d::new(settings.clone(), Vec3::Y * 0.82).unwrap();
    let bob = CharacterVirtual3d::new(settings, Vec3::new(0.75, 0.82, 0.)).unwrap();
    let peers = [bob.as_peer(2)];
    let mut listener = DefaultContactListener;
    let mut commands = CommandBuffer3d::default();
    let mut checkpoint = Vec::new();
    let mut out = Vec::new();
    alice.set_relative_velocity(Vec3::X * 2.).unwrap();
    alice.capture_state(&mut checkpoint);
    assert_reuses_allocations(|index| {
        commands.clear(index);
        alice.restore_state(&checkpoint).unwrap();
        alice
            .extended_update_with(
                0.1,
                -Vec3::Y * 9.81,
                UpdateSettings::default(),
                &query,
                &peers,
                &mut listener,
                &mut commands,
            )
            .unwrap();
        assert!(alice.has_collided_with_peer(2));
        assert!(alice.active_contacts().iter().any(|c| c.is_sensor));
        alice.capture_state(&mut out);
    });
}

fn check_character_debug_draw_zero_alloc() {
    #[cfg(feature = "2d")]
    {
        use baryx_2d::{
            BodyDesc2d, Box2d, CommandBuffer2d, DebugDraw2d, Shape2d, ShapeDesc2d, Vec2, World2d,
        };
        use baryx_character::{CharacterSettings2d, CharacterVirtual2d, UpdateSettings};

        #[derive(Default)]
        struct Sink2d {
            lines: usize,
            points: usize,
        }
        impl DebugDraw2d for Sink2d {
            fn line(&mut self, a: Vec2, b: Vec2, _: u32) {
                assert!(a.is_finite() && b.is_finite());
                self.lines += 1;
            }
            fn point(&mut self, p: Vec2, size: f32, _: u32) {
                assert!(p.is_finite() && size.is_finite());
                self.points += 1;
            }
        }

        let mut world = World2d::new();
        let floor = world
            .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.25))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(6.0, 0.25)).unwrap())),
            )
            .unwrap();
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();
        let mut player =
            CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::Y * 0.82).unwrap();
        let mut cmds = CommandBuffer2d::default();
        player.set_relative_velocity(Vec2::new(1.5, 0.0)).unwrap();
        player
            .extended_update(
                1.0 / 60.0,
                -Vec2::Y * 9.81,
                UpdateSettings::default(),
                &query,
                &mut cmds,
            )
            .unwrap();

        let mut sink = Sink2d::default();
        let before = COUNTER.counts();
        for _ in 0..16 {
            player.debug_draw(&mut sink);
            player.debug_draw_relative_to(Vec2::new(1.0, 0.0), &mut sink);
        }
        assert_eq!(COUNTER.counts(), before);
        assert!(sink.lines > 0 && sink.points > 0);
    }

    #[cfg(feature = "3d")]
    {
        use baryx_3d::{
            BodyDesc3d, Box3d, CommandBuffer3d, DebugDraw3d, Shape3d, ShapeDesc3d, Vec3, World3d,
        };
        use baryx_character::{CharacterSettings3d, CharacterVirtual3d, UpdateSettings};

        #[derive(Default)]
        struct Sink3d {
            lines: usize,
            points: usize,
        }
        impl DebugDraw3d for Sink3d {
            fn line(&mut self, a: Vec3, b: Vec3, _: u32) {
                assert!(a.is_finite() && b.is_finite());
                self.lines += 1;
            }
            fn point(&mut self, p: Vec3, size: f32, _: u32) {
                assert!(p.is_finite() && size.is_finite());
                self.points += 1;
            }
        }

        let mut world = World3d::new();
        let floor = world
            .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.25))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(6.0, 0.25, 6.0)).unwrap(),
                )),
            )
            .unwrap();
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();
        let mut player =
            CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::Y * 0.82).unwrap();
        let mut cmds = CommandBuffer3d::default();
        player
            .set_relative_velocity(Vec3::new(1.5, 0.0, 0.0))
            .unwrap();
        player
            .extended_update(
                1.0 / 60.0,
                -Vec3::Y * 9.81,
                UpdateSettings::default(),
                &query,
                &mut cmds,
            )
            .unwrap();

        let mut sink = Sink3d::default();
        let before = COUNTER.counts();
        for _ in 0..16 {
            player.debug_draw_relative_to(Vec3::new(1.0, 0.0, 0.0), &mut sink);
        }
        assert_eq!(COUNTER.counts(), before);
        assert!(sink.lines > 0 && sink.points > 0);
    }
}

#[test]
fn character_parity_features_do_not_allocate_in_steady_state() {
    let _guard = crate::MEASURE.lock().unwrap();
    #[cfg(feature = "2d")]
    check_character_parity_2d();
    #[cfg(feature = "3d")]
    check_character_parity_3d();
}

#[cfg(feature = "2d")]
fn check_character_parity_2d() {
    use baryx_2d::{
        BodyDesc2d, BuoyancySurface2d, CommandBuffer2d, ShapeDesc2d, World2d,
        foundation::math::Vec2,
        geom::{Box2d, Capsule2d, Shape2d},
    };
    use baryx_character::{
        CharacterContact2d, CharacterContactListener, CharacterSettings2d, CharacterVirtual2d,
        KnockbackSettings, LedgeProbeSettings, SwimmingSettings, UpdateSettings,
    };

    struct Listener2d(baryx_2d::BodyId);
    impl CharacterContactListener<Vec2, Vec2> for Listener2d {
        fn on_adjust_body_velocity(
            &mut self,
            contact: &CharacterContact2d,
            linear_velocity: &mut Vec2,
            _angular_velocity: &mut f32,
        ) {
            if contact.body == self.0 {
                *linear_velocity = (*linear_velocity + Vec2::new(1.0, 0.0)).flush_subnormal();
            }
        }
        fn on_contact_solve(
            &mut self,
            _contact: &CharacterContact2d,
            _character_velocity: Vec2,
            new_character_velocity: &mut Vec2,
        ) {
            if new_character_velocity.y > 10.0 {
                new_character_velocity.y = 10.0;
            }
        }
    }

    let mut world = World2d::new();
    let floor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.25)))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.25)).unwrap())),
        )
        .unwrap();
    let ledge = world
        .create_body(BodyDesc2d::static_at(Vec2::new(2.0, 0.5)))
        .unwrap();
    world
        .attach_shape(
            ledge,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1.0, 0.5)).unwrap())),
        )
        .unwrap();
    let lip = world
        .create_body(BodyDesc2d::static_at(Vec2::new(-1.0, 1.5)))
        .unwrap();
    world
        .attach_shape(
            lip,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1.0, 0.25)).unwrap())),
        )
        .unwrap();
    let mut pusher_desc = BodyDesc2d::dynamic_at(Vec2::new(-3.0, 0.6));
    pusher_desc.gravity_scale = 0.0;
    let pusher = world.create_body(pusher_desc).unwrap();
    world
        .attach_shape(
            pusher,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.4, 0.4)).unwrap())),
        )
        .unwrap();
    world
        .set_body_velocity(pusher, Vec2::new(10.0, 0.0), 0.0)
        .unwrap();
    world.sync_queries().unwrap();
    let query = world.query_view().unwrap();

    let crouch = Shape2d::Capsule(Capsule2d {
        a: Vec2::new(0.0, -0.2),
        b: Vec2::new(0.0, 0.2),
        radius: 0.3,
    });
    let stand = Shape2d::Capsule(Capsule2d {
        a: Vec2::new(0.0, -0.5),
        b: Vec2::new(0.0, 0.5),
        radius: 0.3,
    });
    let mut settings = CharacterSettings2d::new(crouch);
    settings.enhanced_internal_edge_removal = true;
    settings.knockback = KnockbackSettings {
        enable_dynamic_knockback: true,
        ..Default::default()
    };
    let mut character = CharacterVirtual2d::new(settings, Vec2::new(-0.05, 0.52)).unwrap();
    let stand_id = character.register_shape(stand).unwrap();
    let mut commands = CommandBuffer2d::default();
    let mut listener = Listener2d(floor);
    let water = BuoyancySurface2d::try_new(Vec2::new(0.0, 1.0), Vec2::Y, 1000.0).unwrap();
    let swim_cfg = SwimmingSettings::default();
    let mut checkpoint = Vec::new();
    let mut out = Vec::new();
    character.capture_state(&mut checkpoint);

    assert_reuses_allocations(|index| {
        commands.clear(index);
        character.restore_state(&checkpoint).unwrap();
        let _ = character
            .try_switch_shape_with_offset(stand_id, 0.5, 0.005, &query)
            .unwrap();
        character.set_position(Vec2::new(0.55, 0.82)).unwrap();
        let hit = character
            .probe_ledge(Vec2::X, LedgeProbeSettings::default(), &query)
            .unwrap();
        assert!(hit.is_some());
        let _ = character
            .apply_buoyancy(1.0 / 60.0, -Vec2::Y * 9.81, &water, swim_cfg)
            .unwrap();
        character
            .extended_update_with(
                1.0 / 60.0,
                -Vec2::Y * 9.81,
                UpdateSettings::default(),
                &query,
                &[],
                &mut listener,
                &mut commands,
            )
            .unwrap();
        character.capture_state(&mut out);
    });
}

#[cfg(feature = "3d")]
fn check_character_parity_3d() {
    use baryx_3d::{
        BodyDesc3d, Box3d, BuoyancySurface3d, Capsule3d, CommandBuffer3d, Shape3d, ShapeDesc3d,
        Vec3, World3d,
    };
    use baryx_character::{
        CharacterContact3d, CharacterContactListener, CharacterSettings3d, CharacterVirtual3d,
        KnockbackSettings, LedgeProbeSettings, SwimmingSettings, UpdateSettings,
    };

    struct Listener3d(baryx_3d::BodyId);
    impl CharacterContactListener<Vec3, Vec3> for Listener3d {
        fn on_adjust_body_velocity(
            &mut self,
            contact: &CharacterContact3d,
            _linear_velocity: &mut Vec3,
            angular_velocity: &mut Vec3,
        ) {
            if contact.body == self.0 {
                *angular_velocity = Vec3::new(0.0, 1.0, 0.0);
            }
        }
        fn on_contact_solve(
            &mut self,
            _contact: &CharacterContact3d,
            _character_velocity: Vec3,
            new_character_velocity: &mut Vec3,
        ) {
            if new_character_velocity.y > 10.0 {
                new_character_velocity.y = 10.0;
            }
        }
    }

    let mut world = World3d::new();
    let floor = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.25, 0.0)))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(10.0, 0.25, 10.0)).unwrap(),
            )),
        )
        .unwrap();
    let ledge = world
        .create_body(BodyDesc3d::static_at(Vec3::new(2.0, 0.5, 0.0)))
        .unwrap();
    world
        .attach_shape(
            ledge,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(1.0, 0.5, 2.0)).unwrap(),
            )),
        )
        .unwrap();
    let lip = world
        .create_body(BodyDesc3d::static_at(Vec3::new(-1.0, 1.5, 0.0)))
        .unwrap();
    world
        .attach_shape(
            lip,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(1.0, 0.25, 2.0)).unwrap(),
            )),
        )
        .unwrap();
    world.sync_queries().unwrap();
    let query = world.query_view().unwrap();

    let crouch = Shape3d::Capsule(Capsule3d {
        a: Vec3::new(0.0, -0.2, 0.0),
        b: Vec3::new(0.0, 0.2, 0.0),
        radius: 0.3,
    });
    let stand = Shape3d::Capsule(Capsule3d {
        a: Vec3::new(0.0, -0.5, 0.0),
        b: Vec3::new(0.0, 0.5, 0.0),
        radius: 0.3,
    });
    let mut settings = CharacterSettings3d::new(crouch);
    settings.enhanced_internal_edge_removal = true;
    settings.knockback = KnockbackSettings {
        enable_dynamic_knockback: true,
        ..Default::default()
    };
    let mut character = CharacterVirtual3d::new(settings, Vec3::new(-0.05, 0.52, 0.0)).unwrap();
    let stand_id = character.register_shape(stand).unwrap();
    let mut commands = CommandBuffer3d::default();
    let mut listener = Listener3d(floor);
    let water = BuoyancySurface3d::try_new(Vec3::new(0.0, 1.0, 0.0), Vec3::Y, 1000.0).unwrap();
    let swim_cfg = SwimmingSettings::default();
    let mut checkpoint = Vec::new();
    let mut out = Vec::new();
    character.capture_state(&mut checkpoint);

    assert_reuses_allocations(|index| {
        commands.clear(index);
        character.restore_state(&checkpoint).unwrap();
        let _ = character
            .try_switch_shape_with_offset(stand_id, 0.5, 0.005, &query)
            .unwrap();
        character.set_position(Vec3::new(0.55, 0.82, 0.0)).unwrap();
        let hit = character
            .probe_ledge(Vec3::X, LedgeProbeSettings::default(), &query)
            .unwrap();
        assert!(hit.is_some());
        let _ = character
            .apply_buoyancy(1.0 / 60.0, -Vec3::Y * 9.81, &water, swim_cfg)
            .unwrap();
        character
            .extended_update_with(
                1.0 / 60.0,
                -Vec3::Y * 9.81,
                UpdateSettings::default(),
                &query,
                &[],
                &mut listener,
                &mut commands,
            )
            .unwrap();
        character.capture_state(&mut out);
    });
}

#[cfg(feature = "3d")]
#[test]
fn warmed_link_push_and_sparse_batch_do_not_allocate() {
    use baryx_3d::{
        ArticulationTree, Base, Box3d, CommandBuffer3d, LinkBody, Shape3d, ShapeDesc3d, Sphere3d,
        Transform3, Vec3, World3d,
    };
    use baryx_character::{
        CharacterPeerBatch3d, CharacterPushPeer3d, CharacterSettings3d, CharacterVirtual3d,
        apply_character_link_impulses_3d,
    };
    let _guard = crate::MEASURE.lock().unwrap();
    let mut world = World3d::new();
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(100., Vec3::ZERO, Vec3::splat(40.))),
        Transform3::IDENTITY,
    )
    .unwrap();
    let id = world.create_articulation(tree).unwrap();
    let link = world.articulation_link(id, 0).unwrap();
    world
        .attach_articulation_shape(
            link,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.1, 2., 2.)).unwrap(),
            )),
        )
        .unwrap();
    world.sync_queries().unwrap();
    let mut commands = CommandBuffer3d::default();
    let mut batch = CharacterPeerBatch3d::default();
    let mut players = [0, 1, 2].map(|id| {
        CharacterVirtual3d::new(
            CharacterSettings3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap())),
            Vec3::X * [-1., -1.6, 500.][id],
        )
        .unwrap()
        .with_peer_id(id as u64)
    });
    let mut before = Vec::new();
    let mut after = Vec::new();
    players[0].set_relative_velocity(Vec3::X * 120.).unwrap();
    players[0].capture_state(&mut before);
    assert_reuses_allocations(|_| {
        players[0].restore_state(&before).unwrap();
        let mut peers = players.each_mut().map(|controller| CharacterPushPeer3d {
            controller,
            resistance: 1.,
            locked: false,
        });
        assert_eq!(batch.resolve(&mut peers).unwrap().len(), 1);
        players[0]
            .update(
                1. / 60.,
                Vec3::ZERO,
                &world.query_view().unwrap(),
                &mut commands,
            )
            .unwrap();
        apply_character_link_impulses_3d(&mut players[0], &mut world).unwrap();
        players[0].capture_state(&mut after);
        players[0].restore_state(&after).unwrap();
    });
    assert!(world.articulation_link_velocity(link).unwrap().linear.x > 1.);
}
