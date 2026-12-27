//! Kinematic proxy synchronization and transactional command regressions.
#![cfg(feature = "2d")]
#![forbid(unsafe_code)]
use baryx_2d::{
    BodyDesc2d, BodyWrite2d, CommandBuffer2d, ShapeDesc2d, World2d,
    core::rollback::DigestMode,
    foundation::math::{Rot2, Transform2, Vec2},
    geom::{Circle2d, Shape2d},
};
use baryx_character::*;
fn circle(radius: f32) -> Shape2d {
    Shape2d::Circle(Circle2d::try_new(radius).unwrap())
}

#[test]
fn character_2d_inner_proxy_skips_unchanged_pose_and_matches_3d_parity() {
    let mut world = World2d::new();
    let proxy = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::ZERO))
        .unwrap();
    let mut player = CharacterVirtual2d::new(
        CharacterSettings2d {
            enable_inner_body: Some(proxy),
            ..Default::default()
        },
        Vec2::ZERO,
    )
    .unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    let mut ordered = CommandBuffer2d::default();
    world.sync_queries().unwrap();
    let view = world.query_view().unwrap();
    player.sync_inner_body(&view, &mut commands).unwrap();
    player.sync_inner_body(&view, &mut ordered).unwrap();

    player.set_position(Vec2::X).unwrap();
    player.sync_inner_body(&view, &mut commands).unwrap();

    world
        .apply_batch_ordered(std::slice::from_mut(&mut commands))
        .unwrap();
    // ExactInternal includes the teleport bit and the contact history.
    let mut reference = World2d::new();
    let id = reference
        .create_body(BodyDesc2d::kinematic_at(Vec2::ZERO))
        .unwrap();
    reference
        .set_body_transform(
            id,
            Transform2 {
                p: Vec2::X,
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
    assert_eq!(
        world.canonical_digest(DigestMode::ExactInternal).unwrap(),
        reference
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap()
    );
    world.apply_batch_ordered(&mut [ordered]).unwrap();
    assert_eq!(world.body_transform(proxy).unwrap().p, Vec2::X);
    assert_eq!(world.body_velocity(proxy), Some((Vec2::ZERO, 0.)));
    world.sync_queries().unwrap();
    commands.clear(1);
    player
        .update(
            1. / 60.,
            Vec2::ZERO,
            &world.query_view().unwrap(),
            &mut commands,
        )
        .unwrap();
    world.apply_batch_ordered(&mut [commands]).unwrap();
    assert_eq!(world.body_velocity(proxy), Some((Vec2::ZERO, 0.)));
}

#[cfg(feature = "f64-world")]
#[test]
fn wide_proxy_preserves_absolute_pose_and_rejects_local_overflow() {
    use baryx_2d::{World2dF64, foundation::math::DVec2};
    let mut world = World2dF64::new();
    let pos = DVec2::new(1e9, 0.);
    world.set_origin(pos).unwrap();
    let proxy = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::ZERO))
        .unwrap();
    let mut player = CharacterVirtual2dF64::new(
        CharacterSettings2d {
            enable_inner_body: Some(proxy),
            ..Default::default()
        },
        pos,
    )
    .unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    world.sync_queries().unwrap();
    let view = world.query_view().unwrap();
    player.sync_inner_body(&view, &mut commands).unwrap();

    let moved = pos.offset(Vec2::X * 0.25);
    player.set_position(moved).unwrap();
    player.sync_inner_body(&view, &mut commands).unwrap();
    commands.push(
        proxy,
        BodyWrite2d::Pose(DVec2::new(1e80, 0.), Rot2::IDENTITY),
    );
    assert!(
        world
            .apply_batch_ordered(std::slice::from_mut(&mut commands))
            .is_err()
    );
    assert_eq!(world.body_transform(proxy).unwrap().p, pos);
    commands.clear(0);
    world.sync_queries().unwrap();
    player
        .sync_inner_body(&world.query_view().unwrap(), &mut commands)
        .unwrap();
    world
        .apply_batch_ordered(std::slice::from_mut(&mut commands))
        .unwrap();
    assert_eq!(world.body_transform(proxy).unwrap().p, moved);
}

#[test]
fn character_2d_command_buffer_apply_is_atomic_on_bad_impulse_or_pose() {
    let mut world = World2d::new();
    let proxy = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::ZERO))
        .unwrap();
    let target = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::ZERO))
        .unwrap();
    let sid = world
        .attach_shape(proxy, ShapeDesc2d::new(circle(0.25)))
        .unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    let before = world.canonical_digest(DigestMode::ExactInternal).unwrap();
    for case in 0..6 {
        commands.clear(0);
        commands.push(
            proxy,
            BodyWrite2d::SetShape(sid, ShapeDesc2d::new(circle(0.5))),
        );
        commands.push(proxy, BodyWrite2d::Pose(Vec2::X, Rot2::IDENTITY));
        commands.push(
            target,
            BodyWrite2d::ImpulseAtPoint(Vec2::X * (f32::MAX * 0.75), Vec2::ZERO),
        );
        match case {
            0 => commands.push(
                target,
                BodyWrite2d::ImpulseAtPoint(Vec2::X, Vec2::new(f32::NAN, 0.)),
            ),
            1 => commands.push(proxy, BodyWrite2d::ImpulseAtPoint(Vec2::X, Vec2::ZERO)),
            2 => commands.push(proxy, BodyWrite2d::Pose(Vec2::Y, Rot2 { cos: 0., sin: 0. })),
            3 => commands.push(
                proxy,
                BodyWrite2d::Pose(Vec2::new(0., f32::INFINITY), Rot2::IDENTITY),
            ),
            4 => commands.push(
                target,
                BodyWrite2d::ImpulseAtPoint(Vec2::X * (f32::MAX * 0.75), Vec2::ZERO),
            ),
            _ => {
                let mut bad = ShapeDesc2d::new(circle(0.3));
                bad.density = -1.;
                commands.push(proxy, BodyWrite2d::SetShape(sid, bad));
            }
        }
        assert!(
            world
                .apply_batch_ordered(std::slice::from_mut(&mut commands))
                .is_err(),
            "case {case}"
        );
        assert_eq!(
            world.canonical_digest(DigestMode::ExactInternal).unwrap(),
            before
        );
        assert_eq!(world.body_transform(proxy).unwrap().p, Vec2::ZERO);
        assert!(matches!(world.shape(sid).unwrap().shape, Shape2d::Circle(c) if c.radius == 0.25));
        assert_eq!(world.body_velocity(target), Some((Vec2::ZERO, 0.)));
        assert!(
            world
                .apply_batch_ordered(std::slice::from_mut(&mut commands))
                .is_err()
        );
    }
}

#[cfg(feature = "3d")]
#[test]
fn character_2d_and_3d_set_shape_and_commit_motion_atomic_on_proxy_error() {
    use baryx_3d::{
        BodyDesc3d, BodyWrite3d, CommandBuffer3d, Quat, Shape3d, ShapeDesc3d, Sphere3d, Vec3,
        World3d,
    };
    // Both handles are live, but the fixture belongs to a different body.
    // Reject the pairing even before the proxy shape becomes dirty.
    let mut world = World2d::new();
    let proxy = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::ZERO))
        .unwrap();
    let other = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::X * 10.))
        .unwrap();
    let sid = world
        .attach_shape(other, ShapeDesc2d::new(circle(0.4)))
        .unwrap();
    let mut player = CharacterVirtual2d::new(
        CharacterSettings2d {
            enable_inner_body: Some(proxy),
            enable_inner_body_shape: Some(sid),
            ..Default::default()
        },
        Vec2::Y,
    )
    .unwrap();
    let stance = player.register_shape(circle(0.25)).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    commands.push(proxy, BodyWrite2d::Pose(Vec2::X, Rot2::IDENTITY));
    world.sync_queries().unwrap();
    let view = world.query_view().unwrap();
    player.set_relative_velocity(Vec2::X).unwrap();
    assert_eq!(view.shape_owner(sid), Some(other));
    for swap in [true, false] {
        let mut before = Vec::new();
        player.capture_state(&mut before);
        if swap {
            assert!(
                player
                    .set_shape_with_commands(stance, 0., None, &view, &mut commands)
                    .is_err()
            );
        } else {
            assert_eq!(
                player.set_shape(stance, &view),
                Err(baryx_2d::PhysicsError::InvalidHandle)
            );
            assert!(
                player
                    .update(0.1, Vec2::ZERO, &view, &mut commands)
                    .is_err()
            );
        }
        let mut after = Vec::new();
        player.capture_state(&mut after);
        assert_eq!(before, after);
    }
    world.apply_batch_ordered(&mut [commands]).unwrap();
    assert_eq!(world.body_transform(proxy).unwrap().p, Vec2::X);
    let mut world = World3d::new();
    let proxy = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::ZERO))
        .unwrap();
    let other = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::X * 10.))
        .unwrap();
    let sphere = |radius| {
        Shape3d::Sphere(Sphere3d {
            center: Vec3::ZERO,
            radius,
        })
    };
    let sid = world
        .attach_shape(other, ShapeDesc3d::new(sphere(0.4)))
        .unwrap();
    let mut player = CharacterVirtual3d::new(
        CharacterSettings3d {
            enable_inner_body: Some(proxy),
            enable_inner_body_shape: Some(sid),
            ..Default::default()
        },
        Vec3::Y,
    )
    .unwrap();
    let stance = player.register_shape(sphere(0.25)).unwrap();
    let mut commands = CommandBuffer3d::default();
    commands.push(proxy, BodyWrite3d::Pose(Vec3::X, Quat::IDENTITY));
    let view = world.sync_queries().unwrap();
    assert_eq!(view.shape_owner(sid), Some(other));
    player.set_relative_velocity(Vec3::X).unwrap();
    for swap in [true, false] {
        if !swap {
            assert_eq!(
                player.set_shape(stance, &view),
                Err(baryx_3d::PhysicsError::InvalidHandle)
            );
        }
        let mut before = Vec::new();
        player.capture_state(&mut before);
        if swap {
            assert!(
                player
                    .set_shape_with_commands(stance, 0., None, &view, &mut commands)
                    .is_err()
            );
        } else {
            assert!(
                player
                    .update(0.1, Vec3::ZERO, &view, &mut commands)
                    .is_err()
            );
        }
        let mut after = Vec::new();
        player.capture_state(&mut after);
        assert_eq!(before, after);
    }
    world.apply_batch_ordered(&mut [commands]).unwrap();
    assert_eq!(world.body_transform(proxy).unwrap().p, Vec3::X);
}

#[test]
fn ordered_poses_use_the_staged_fixture_and_local_coordinates() {
    macro_rules! check {
        ($world:expr, $point:expr) => {{
            let mut w = $world;
            let point = $point;
            let a = w.create_body(BodyDesc2d::kinematic_at(Vec2::ZERO)).unwrap();
            let b = w.create_body(BodyDesc2d::kinematic_at(Vec2::ZERO)).unwrap();
            let id = w.attach_shape(b, ShapeDesc2d::new(circle(4.))).unwrap();
            let mut commands = CommandBuffer2d::default();
            commands.push(b, BodyWrite2d::SetShape(id, ShapeDesc2d::new(circle(0.25))));
            commands.push(a, BodyWrite2d::Pose(point(1.), Rot2::IDENTITY));
            // This finite position collapses the staged circle but not the live one.
            commands.push(b, BodyWrite2d::Pose(point(1e16), Rot2::IDENTITY));
            assert_eq!(w.apply_batch_ordered(std::slice::from_mut(&mut commands)), Err(baryx_2d::PhysicsError::NonFinite));
            assert_eq!(w.body_transform(a).unwrap().p, point(0.));
            assert!(matches!(w.shape(id).unwrap().shape, Shape2d::Circle(c) if c.radius == 4.));
            commands.clear(1);
            commands.push(b, BodyWrite2d::SetShape(id, ShapeDesc2d::new(circle(8.))));
            commands.push(a, BodyWrite2d::Pose(point(1.), Rot2::IDENTITY));
            w.apply_batch_ordered(std::slice::from_mut(&mut commands)).unwrap();
            assert_eq!(w.body_transform(a).unwrap().p, point(1.));
            commands.clear(2);
            commands.push(a, BodyWrite2d::Pose(point(2.), Rot2::IDENTITY));
            commands.push(b, BodyWrite2d::Pose(point(1e30), Rot2::IDENTITY));
            assert_eq!(w.apply_batch_ordered(std::slice::from_mut(&mut commands)), Err(baryx_2d::PhysicsError::NonFinite));
            assert_eq!(w.body_transform(a).unwrap().p, point(1.));
        }};
    }
    check!(World2d::new(), |x| Vec2::new(x, 0.));
    #[cfg(feature = "f64-world")]
    {
        use baryx_2d::{World2dF64, foundation::math::DVec2};
        let mut w = World2dF64::new();
        let origin = DVec2::new(1e10, 0.);
        w.set_origin(origin).unwrap();
        check!(w, |x| origin.offset(Vec2::new(x, 0.)));
    }
}
