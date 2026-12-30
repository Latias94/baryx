//! Character motion, contact filtering, peer impulses and profile regressions.

#[cfg(feature = "2d")]
use baryx_2d::{
    BodyDesc2d, BodyId, PhysicsError, Rot2, ShapeDesc2d, Vec2, World2d,
    geom::{Box2d, ChainSegment2d, Circle2d, Shape2d},
};
#[cfg(any(feature = "2d", feature = "3d"))]
use baryx_character::*;

#[cfg(feature = "2d")]
fn circle(radius: f32) -> Shape2d {
    Shape2d::Circle(Circle2d::try_new(radius).unwrap())
}

#[cfg(feature = "2d")]
fn slab(x: f32, y: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(x, y)).unwrap()))
}

#[cfg(feature = "2d")]
#[test]
fn character_2d_inner_body_rejects_foreign_shape_owner() {
    let mut world = World2d::new();
    let proxy = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::ZERO))
        .unwrap();
    let other = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::X * 4.))
        .unwrap();
    let foreign = world
        .attach_shape(other, ShapeDesc2d::new(circle(0.3)))
        .unwrap();
    let mut player = CharacterVirtual2d::new(
        CharacterSettings2d {
            enable_inner_body: Some(proxy),
            enable_inner_body_shape: Some(foreign),
            ..Default::default()
        },
        Vec2::Y,
    )
    .unwrap();
    let mut before = Vec::new();
    player.capture_state(&mut before);
    let mut commands = baryx_2d::CommandBuffer2d::default();
    commands.push(other, baryx_2d::BodyWrite2d::Pose(Vec2::Y, Rot2::IDENTITY));
    world.sync_queries().unwrap();
    let view = world.query_view().unwrap();
    assert_eq!(
        player.sync_inner_body(&view, &mut commands),
        Err(PhysicsError::InvalidHandle)
    );
    let input = CharacterMotionInput2d {
        root_delta: Vec2::X,
        ..Default::default()
    };
    assert_eq!(
        player.update_with_root_motion(0.1, Vec2::ZERO, input, &view, &mut commands),
        Err(PhysicsError::InvalidHandle)
    );
    let mut after = Vec::new();
    player.capture_state(&mut after);
    assert_eq!(before, after);
    world.apply_batch_ordered(&mut [commands]).unwrap();
    assert_eq!(world.body_transform(other).unwrap().p, Vec2::Y);
}

#[cfg(feature = "2d")]
#[test]
fn character_2d_follow_rotation_uses_pivot_arc_listener_and_peers() {
    struct Filter {
        platform: BodyId,
        ignore: bool,
        seen: bool,
    }
    impl CharacterContactListener<Vec2> for Filter {
        fn validate(&mut self, hit: &CharacterContact2d) -> bool {
            if hit.body == self.platform {
                return true;
            }
            self.seen = true;
            !self.ignore
        }
    }
    let turn = Rot2::from_radians(1.2);
    let arm = Vec2::X * 2.;
    for peer in [false, true] {
        for (arc, ignore) in [(true, false), (true, true), (false, false)] {
            let mut world = World2d::new();
            // The character pivot stays at the platform origin throughout the turn.
            let platform = world
                .create_body(BodyDesc2d::kinematic_at(Vec2::ZERO))
                .unwrap();
            let mut deck = slab(3., 0.1);
            deck.local_transform.p = -Vec2::Y * 0.22;
            world.attach_shape(platform, deck).unwrap();
            let obstacle = if arc {
                Rot2::from_radians(0.6).rotate(arm)
            } else {
                (arm + turn.rotate(arm)) * 0.5
            };
            let other =
                CharacterVirtual2d::new(CharacterSettings2d::new(circle(0.1)), obstacle).unwrap();
            let mut peers = Vec::new();
            if peer {
                peers.push(other.as_peer(9));
            } else {
                let body = world.create_body(BodyDesc2d::static_at(obstacle)).unwrap();
                world
                    .attach_shape(body, ShapeDesc2d::new(circle(0.1)))
                    .unwrap();
            }
            let mut player = CharacterVirtual2d::new(
                CharacterSettings2d {
                    shape: circle(0.1),
                    shape_offset: arm,
                    follow_platform_rotation: true,
                    ..Default::default()
                },
                Vec2::ZERO,
            )
            .unwrap();
            world.sync_queries().unwrap();
            player
                .refresh_contacts(&world.query_view().unwrap())
                .unwrap();
            assert_eq!(player.ground_body(), Some(platform));
            world
                .set_kinematic_target(platform, Vec2::ZERO, turn)
                .unwrap();
            let mut filter = Filter {
                platform,
                ignore,
                seen: false,
            };
            player
                .update_with(
                    0.1,
                    Vec2::ZERO,
                    &world.query_view().unwrap(),
                    &peers,
                    &mut filter,
                    &mut baryx_2d::CommandBuffer2d::default(),
                )
                .unwrap();
            let q = player.rotation();
            assert_eq!(filter.seen, arc, "peer={peer}, ignore={ignore}, q={q:?}");
            if arc && !ignore {
                assert!((0.45..0.51).contains(&q.sin), "peer={peer}, q={q:?}");
            } else {
                assert!((q.sin - turn.sin).abs() < 1e-5, "peer={peer}, q={q:?}");
            }
        }
    }
}

#[cfg(feature = "2d")]
#[test]
fn character_2d_grazes_support_glides_over_coplanar_chain_seam_by_default() {
    let mut world = World2d::new();
    // Separate open chains expose the two end caps at the seam. Shared ghost
    // vertices would suppress the grazing contact before it reached the controller.
    let floors = [-2., 0.].map(|x| {
        let floor = world
            .create_body(BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        let p = Vec2::X * x;
        let end = p + Vec2::X * 2.;
        let edge = ChainSegment2d::try_new(p, p, end, end).unwrap();
        world
            .attach_shape(floor, ShapeDesc2d::new(Shape2d::ChainSegment(edge)))
            .unwrap();
        floor
    });
    world.sync_queries().unwrap();
    let view = world.query_view().unwrap();
    for (sign, from, to) in [(1., floors[0], floors[1]), (-1., floors[1], floors[0])] {
        let mut player =
            CharacterVirtual2d::new(Default::default(), Vec2::new(-0.002 * sign, 0.82)).unwrap();
        assert!(!player.enhanced_internal_edge_removal());
        player.refresh_contacts(&view).unwrap();
        assert_eq!(player.ground_body(), Some(from));
        player.set_relative_velocity(Vec2::X * (5. * sign)).unwrap();
        player
            .update(
                0.1,
                -Vec2::Y * 10.,
                &view,
                &mut baryx_2d::CommandBuffer2d::default(),
            )
            .unwrap();
        assert_eq!(player.ground_body(), Some(to));
        assert!(
            (player.position() - Vec2::new(0.498 * sign, 0.82)).length() < 1e-4,
            "{:?}",
            player.position()
        );
    }
}

#[cfg(feature = "2d")]
#[test]
fn character_2d_peer_batch_symmetric_crowd_and_f64_determinism() {
    macro_rules! crowd {
        ($controller:ident, $point:expr, $reverse:expr) => {{
            let mut players = [0u64, 1, 2].map(|id| {
                let side = id as f32 - 1.;
                let mut c =
                    $controller::new(CharacterSettings2d::new(circle(0.25)), ($point)(side * 0.5))
                        .unwrap()
                        .with_peer_id(id + 1);
                c.set_relative_velocity(-Vec2::X * side).unwrap();
                c
            });
            let mut peers = players.each_mut().map(|controller| CharacterPushPeer2d {
                controller,
                resistance: 1.,
                locked: false,
            });
            if $reverse {
                peers.reverse();
            }
            let mut batch = CharacterPeerBatch2d::default();
            let pairs = batch.resolve(&mut peers).unwrap();
            assert_eq!(
                pairs.iter().map(|p| (p.a, p.b)).collect::<Vec<_>>(),
                [(1, 2), (2, 3)]
            );
            assert!(pairs.iter().all(|p| p.impulse > 0. && p.normal.x > 0.99));
            let v = players.map(|c| c.relative_velocity());
            assert!((v[0] + v[1] + v[2]).length() < 1e-6);
            assert!(v.iter().all(|v| v.length() < 0.01), "{v:?}");
            (pairs.to_vec(), v.map(|v| [v.x.to_bits(), v.y.to_bits()]))
        }};
    }
    let local = |x| Vec2::new(x, 0.);
    let narrow = crowd!(CharacterVirtual2d, local, false);
    assert_eq!(narrow, crowd!(CharacterVirtual2d, local, true));
    #[cfg(feature = "f64-world")]
    {
        let wide = |x: f32| baryx_2d::DVec2::new(1e9 + f64::from(x), 0.);
        let result = crowd!(CharacterVirtual2dF64, wide, true);
        assert_eq!(result, crowd!(CharacterVirtual2dF64, wide, false));
        assert_eq!(result.1, narrow.1);
        assert_eq!(result.0[0].point.x, 1e9 - 0.25);
        assert_eq!(result.0[1].point.x, 1e9 + 0.25);
    }
}

#[cfg(feature = "2d")]
#[test]
fn character_2d_root_motion_wall_clip_rotation_and_error_atomicity() {
    struct FailOnWall(BodyId, bool);
    impl<P> CharacterContactListener<Vec2, P> for FailOnWall {
        fn adjust_body_velocity(&mut self, hit: &CharacterContact2d<P>, v: &mut Vec2) {
            if hit.body == self.0 {
                self.1 = true;
                v.x = f32::NAN;
            }
        }
    }
    macro_rules! check_motion {
        ($controller:ident, $world:expr, $point:expr) => {{
            let mut world = $world;
            let point = $point;
            let floor = world
                .create_body(BodyDesc2d::static_at(point(0.,-0.1)))
                .unwrap();
            let mut deck = slab(6., 0.1);
            deck.material_id = 17;
            world.attach_shape(floor, deck).unwrap();
            let wall = world
                .create_body(BodyDesc2d::static_at(point(1.5,0.)))
                .unwrap();
            world.attach_shape(wall, slab(0.1, 3.)).unwrap();
            let proxy = world
                .create_body(BodyDesc2d::kinematic_at(point(0.,0.)))
                .unwrap();
            let fixture = world
                .attach_shape(proxy, ShapeDesc2d::new(circle(0.3)))
                .unwrap();
            let mut player = $controller::new(
                CharacterSettings2d {
                    shape: circle(0.3),
                    enable_inner_body: Some(proxy),
                    enable_inner_body_shape: Some(fixture),
                    ..Default::default()
                },
                point(0., 0.32),
            )
            .unwrap();
            let standing = player.shape_id();
            let stance = player.register_shape(circle(0.25)).unwrap();
            world.sync_queries().unwrap();
            let view = world.query_view().unwrap();
            player.refresh_contacts(&view).unwrap();
            assert_eq!(player.ground_body(), Some(floor));
            let mut before = Vec::new();
            player.capture_state(&mut before);
            let input = CharacterMotionInput2d {
                tick: 42,
                wish_velocity: Vec2::X * 2.,
                root_delta: Vec2::X * 2.,
                root_rotation: Rot2::from_radians(-0.4),
                target_shape: Some(stance),
                flags: 0x51,
            };
            let mut commands = baryx_2d::CommandBuffer2d::default();
            commands.push(
                proxy,
                baryx_2d::BodyWrite2d::Pose(point(0., 1.), Rot2::IDENTITY),
            );
            let mut listener = FailOnWall(wall, false);
            let failed = player.update_with_root_motion_with(
                0.1,
                Vec2::ZERO,
                input,
                &view,
                &[],
                &mut listener,
                &mut commands,
            );
            assert!(listener.1);
            assert_eq!(failed, Err(PhysicsError::NonFinite));
            let mut after = Vec::new();
            player.capture_state(&mut after);
            assert_eq!(before, after);
            world.apply_batch_ordered(std::slice::from_mut(&mut commands)).unwrap();
            assert_eq!(world.body_transform(proxy).unwrap().p, point(0., 1.));
            assert!(matches!(world.shape(fixture).unwrap().shape, Shape2d::Circle(c) if c.radius == 0.3));
            world.sync_queries().unwrap();
            let view = world.query_view().unwrap();

            commands.clear(0);
            let result: CharacterMotionResult2d = player
                .update_with_root_motion(0.1, Vec2::ZERO, input, &view, &mut commands)
                .unwrap();
            assert!(result.shape_switched);
            assert_eq!(player.shape_id(), stance);
            assert_eq!((result.ground_material, result.flags), (17, input.flags));
            assert!((result.applied_rotation.sin - input.root_rotation.sin).abs() < 1e-5);
            assert!((player.rotation().sin - result.applied_rotation.sin).abs() < 1e-5);
            // Stop at x = 1.4 - radius - skin. Wish accounts for 0.2 m, and
            // neither the foot adjustment nor the wish belongs to the animation.
            assert!(
                (result.applied_delta - Vec2::X * 0.93).length() < 0.002,
                "{result:?}"
            );
            assert!((result.residual_delta - Vec2::X * 1.07).length() < 0.002);
            let emitted = commands.clone();

            // The wall now prevents widening. Wish motion alone is also clipped.
            let blocked = CharacterMotionInput2d {
                target_shape: Some(standing),
                root_rotation: Rot2::IDENTITY,
                ..input
            };
            let retry = player
                .update_with_root_motion(0.1, Vec2::ZERO, blocked, &view, &mut commands)
                .unwrap();
            assert!(!retry.shape_switched);
            assert_eq!(player.shape_id(), stance);

            assert!(retry.applied_delta.length() < 0.002);
            assert!((retry.residual_delta - input.root_delta).length() < 0.002);
            world.apply_batch_ordered(&mut [emitted]).unwrap();
            assert!(matches!(world.shape(fixture).unwrap().shape, Shape2d::Circle(c) if c.radius == 0.25));
            world.sync_queries().unwrap();
            let view = world.query_view().unwrap();

            // Only the arc intersects this peer. The chord and both endpoints are clear.
            let mut spinner = $controller::new(
                CharacterSettings2d {
                    shape: circle(0.1),
                    shape_offset: Vec2::X * 2.,
                    ..Default::default()
                },
                point(-4., 2.),
            )
            .unwrap();
            let peer = $controller::new(
                CharacterSettings2d::new(circle(0.1)),
                point(
                    -4. + core::f32::consts::SQRT_2,
                    2. + core::f32::consts::SQRT_2,
                ),
            )
            .unwrap();
            let turn = CharacterMotionInput2d {
                root_rotation: Rot2::from_radians(core::f32::consts::FRAC_PI_2),
                ..Default::default()
            };
            let rotated = spinner
                .update_with_root_motion_with(
                    0.1,
                    Vec2::ZERO,
                    turn,
                    &view,
                    &[peer.as_peer(7)],
                    &mut DefaultContactListener,
                    &mut commands,
                )
                .unwrap();
            assert!(
                (0.62..0.65).contains(&rotated.applied_rotation.sin),
                "{rotated:?}"
            );
            assert_eq!(rotated.applied_delta, Vec2::ZERO);
            assert_eq!(rotated.residual_delta, Vec2::ZERO);
        }};
    }
    check_motion!(CharacterVirtual2d, World2d::new(), Vec2::new);
    #[cfg(feature = "f64-world")]
    {
        use baryx_2d::{DVec2, World2dF64};
        let mut world = World2dF64::new();
        let origin = DVec2::new(1e9, -1e9);
        world.set_origin(origin).unwrap();
        check_motion!(CharacterVirtual2dF64, world, |x, y| origin
            .offset(Vec2::new(x, y)));
    }
}

#[cfg(feature = "3d")]
#[test]
fn character_3d_tapered_cylinder_profile_and_debug_wireframe() {
    use baryx_3d::{DebugDraw3d, Shape3d, TaperedCylinder3d, Vec3};
    #[derive(Default)]
    struct Wire(Vec<(Vec3, Vec3)>);
    impl DebugDraw3d for Wire {
        fn line(&mut self, a: Vec3, b: Vec3, _: u32) {
            self.0.push((a, b));
        }
        fn point(&mut self, _: Vec3, _: f32, _: u32) {}
    }
    let shape = |h, top, bottom, radius| {
        Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(h, top, bottom, radius).unwrap())
    };
    let original = shape(1., 0.25, 0.5, 0.);
    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::new(original.clone()), Vec3::ZERO).unwrap();
    assert_eq!(player.register_shape(original).unwrap(), player.shape_id());
    for variant in [
        shape(1.5, 0.25, 0.5, 0.),
        shape(1., 0.3, 0.5, 0.),
        shape(1., 0.25, 0.6, 0.),
        shape(1., 0.25, 0.5, 0.05),
    ] {
        assert_ne!(player.register_shape(variant).unwrap(), player.shape_id());
    }
    let mut wire = Wire::default();
    player.debug_draw(&mut wire);
    for (height, radius) in [(1., 0.25), (-1., 0.5)] {
        let on_rim =
            |p: Vec3| p.y == height && ((p - Vec3::Y * height).length() - radius).abs() < 1e-5;
        assert_eq!(
            wire.0
                .iter()
                .filter(|&&(a, b)| on_rim(a) && on_rim(b) && a != b)
                .count(),
            24
        );
    }
    for axis in [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z] {
        assert!(
            wire.0
                .contains(&(-Vec3::Y + axis * 0.5, Vec3::Y + axis * 0.25))
        );
    }
}

#[cfg(feature = "2d")]
#[test]
fn offset_rotation_hits_only_the_padded_peer_2d() {
    let mut world = World2d::new();
    world.sync_queries().unwrap();
    let point = Rot2::from_radians(0.6).rotate(Vec2::X * 2.32);
    let other = CharacterVirtual2d::new(CharacterSettings2d::new(circle(0.1)), point).unwrap();
    for padding in [0., 0.2] {
        let mut peer = other.as_peer(9);
        peer.padding = padding;
        let mut player = CharacterVirtual2d::new(
            CharacterSettings2d {
                shape: circle(0.1),
                shape_offset: Vec2::X * 2.,
                ..Default::default()
            },
            Vec2::ZERO,
        )
        .unwrap();
        let result = player
            .update_with_root_motion_with(
                0.1,
                Vec2::ZERO,
                CharacterMotionInput2d {
                    root_rotation: Rot2::from_radians(1.2),
                    ..Default::default()
                },
                &world.query_view().unwrap(),
                &[peer],
                &mut DefaultContactListener,
                &mut baryx_2d::CommandBuffer2d::default(),
            )
            .unwrap();
        assert_eq!(result.applied_rotation.sin < 0.7, padding > 0.);
        assert_eq!(result.residual_rotation.sin > 0.1, padding > 0.);
        let total = result.applied_rotation * result.residual_rotation;
        let requested = Rot2::from_radians(1.2);
        assert!((total.sin - requested.sin).abs() < 1e-5);
        assert!((total.cos - requested.cos).abs() < 1e-5);
    }
}

#[cfg(feature = "2d")]
#[test]
fn character_2d_rollback_rejects_noncanonical_rotation_components() {
    let mut p = CharacterVirtual2d::new(Default::default(), Vec2::ZERO).unwrap();
    let mut bytes = Vec::new();
    p.capture_state(&mut bytes);
    let sin = 4 + 32 + 32 + 4;
    for bad in [-0.0f32, f32::from_bits(1), 1e-25] {
        bytes[sin..sin + 4].copy_from_slice(&bad.to_le_bytes());
        assert_eq!(p.restore_state(&bytes), Err(PhysicsError::InvalidParameter));
    }
}
