//! Run one test per process: the allocator counter is global.
#![cfg(all(feature = "std", any(feature = "2d", feature = "3d")))]
#![forbid(unsafe_code)]

use baryx_core::disjoint::CountingSystem;

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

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
    use baryx_character::{
        CharacterCommandBuffer2d, CharacterSettings2d, CharacterVirtual2d, UpdateSettings,
    };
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
    world.sync_queries();
    let query = world.query_view().unwrap();
    let mut character =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::Y * 0.82).unwrap();
    let mut commands = CharacterCommandBuffer2d::new();
    let mut rollback = Vec::new();
    let mut end_of_tick = Vec::new();
    character.set_relative_velocity(Vec2::X * 4.).unwrap();
    character.capture_state(&mut rollback);
    assert_reuses_allocations(|_| {
        commands.clear();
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
        assert_eq!(commands.impulses().len(), 1);
        assert_eq!(commands.impulses()[0].body, target);
        character.capture_state(&mut end_of_tick);
    });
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
fn registered_character_world_snapshots_do_not_allocate() {
    #[cfg(feature = "2d")]
    check_registered_2d();
    #[cfg(feature = "3d")]
    check_registered_3d();
}

#[cfg(feature = "2d")]
fn check_registered_2d() {
    use baryx_2d::{
        BodyDesc2d, ShapeDesc2d, World2d, World2dSnapshot,
        foundation::math::Vec2,
        geom::{Box2d, Shape2d},
    };
    use baryx_character::{
        CharacterCommandBuffer2d, CharacterSettings2d, CharacterVirtual2d, UpdateSettings,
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
    world.sync_queries();
    let mut player = CharacterVirtual2d::register(
        &mut world,
        11,
        CharacterSettings2d::default(),
        Vec2::Y * 0.82,
    )
    .unwrap();
    let mut commands = CharacterCommandBuffer2d::new();
    let mut snap = World2dSnapshot::default();
    let mut end_of_tick = World2dSnapshot::default();
    player.set_relative_velocity(Vec2::X * 2.).unwrap();
    world.capture_snapshot(&mut snap);
    world.capture_snapshot(&mut end_of_tick);
    assert_reuses_allocations(|_| {
        commands.clear();
        world.restore_snapshot(&snap).unwrap();
        world.sync_queries();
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
    });
}

#[cfg(feature = "3d")]
fn check_registered_3d() {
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
    let mut player = CharacterVirtual3d::register(
        &mut world,
        11,
        CharacterSettings3d::default(),
        Vec3::Y * 0.82,
    )
    .unwrap();
    let mut commands = CommandBuffer3d::default();
    let mut snap = World3dSnapshot::default();
    let mut end_of_tick = World3dSnapshot::default();
    player.set_relative_velocity(Vec3::X * 2.).unwrap();
    world.capture_snapshot(&mut snap);
    world.capture_snapshot(&mut end_of_tick);
    assert_reuses_allocations(|index| {
        commands.clear(index);
        world.restore_snapshot(&snap).unwrap();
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
    });
}

#[test]
fn peers_sensors_and_active_contacts_do_not_allocate_in_steady_state() {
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
    world.sync_queries();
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
        world.sync_queries();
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
