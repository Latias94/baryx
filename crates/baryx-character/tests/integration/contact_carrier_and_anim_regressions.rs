//! Contact, carrier and animation regressions.
use baryx_3d::{
    BodyDesc3d, BodyId, Box3d, CommandBuffer3d, Quat, Shape3d, ShapeDesc3d, Sphere3d, Transform3,
    Vec3, World3d,
};
use baryx_character::*;
const DT: f32 = 1. / 60.;
fn slab(world: &mut World3d, desc: BodyDesc3d, half: Vec3) -> BodyId {
    let body = world.create_body(desc).unwrap();
    world
        .attach_shape(
            body,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap())),
        )
        .unwrap();
    body
}
fn sphere(radius: f32) -> Shape3d {
    Shape3d::Sphere(Sphere3d {
        center: Vec3::ZERO,
        radius,
    })
}
#[test]
fn opposing_shallow_contacts_on_one_owner_keep_both_slit_walls() {
    let mut world = World3d::new();
    let owner = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    for sign in [-1., 1.] {
        let mut wall = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.1, 2., 2.)).unwrap(),
        ));
        wall.local_transform.p = Vec3::X * (sign * 0.398);
        world.attach_shape(owner, wall).unwrap();
    }
    let view = world.sync_queries().unwrap();
    for sign in [-1., 1.] {
        let mut player = CharacterVirtual3d::new(
            CharacterSettings3d {
                shape: sphere(0.3),
                penetration_recovery_speed: 0.,
                ..Default::default()
            },
            Vec3::ZERO,
        )
        .unwrap();
        player
            .set_relative_velocity(Vec3::X * (sign * 4.) + Vec3::Z)
            .unwrap();
        player
            .update(DT, Vec3::ZERO, &view, &mut CommandBuffer3d::default())
            .unwrap();
        assert!(player.position().x.abs() < 0.001, "{:?}", player.position());
        assert!(player.position().z > 0.01);
    }
}
#[test]
fn descending_platform_snap_obeys_beam_and_distance_budget() {
    for beam in [false, true] {
        let mut world = World3d::new();
        slab(
            &mut world,
            BodyDesc3d::static_at(Vec3::new(-1., -0.25, 0.)),
            Vec3::new(1., 0.25, 2.),
        );
        let carrier = slab(
            &mut world,
            BodyDesc3d::kinematic_at(Vec3::new(1.5, -0.15, 0.)),
            Vec3::new(1.5, 0.05, 2.),
        );
        if beam {
            slab(
                &mut world,
                BodyDesc3d::static_at(Vec3::new(1.5, -0.32, 0.)),
                Vec3::new(1.5, 0.02, 2.),
            );
        }
        world
            .set_body_linear_velocity(carrier, -Vec3::Y * 20.)
            .unwrap();
        let view = world.sync_queries().unwrap();
        let mut player =
            CharacterVirtual3d::new(Default::default(), Vec3::new(-0.1, 0.82, 0.)).unwrap();
        player.refresh_contacts(&view).unwrap();
        player.set_relative_velocity(Vec3::X * 10.).unwrap();
        player
            .extended_update(
                0.1,
                Vec3::ZERO,
                UpdateSettings {
                    walk_stairs: false,
                    stick_to_floor: true,
                },
                &view,
                &mut CommandBuffer3d::default(),
            )
            .unwrap();
        let p = player.position();
        assert!(p.x > 0.6 && p.y >= 0.319, "{p:?}");
        if beam {
            assert!((p.y - 0.52).abs() < 0.002, "{p:?}");
        }
        assert_ne!(player.ground_body(), Some(carrier));
    }
}
#[test]
fn offset_rotation_hits_arc_but_clears_chord_for_world_and_peers() {
    for peer in [false, true] {
        for arc in [false, true] {
            let mut world = World3d::new();
            let point = Vec3::new(1., 0., -1.) * if arc { core::f32::consts::SQRT_2 } else { 1. };
            let settings = CharacterSettings3d {
                shape: sphere(0.12),
                ..Default::default()
            };
            let other = CharacterVirtual3d::new(settings.clone(), point).unwrap();
            let mut peers = Vec::new();
            if peer {
                peers.push(other.as_peer(7));
            } else {
                let wall = world.create_body(BodyDesc3d::static_at(point)).unwrap();
                world
                    .attach_shape(wall, ShapeDesc3d::new(sphere(0.12)))
                    .unwrap();
            }
            let mut player = CharacterVirtual3d::new(
                CharacterSettings3d {
                    shape_offset: Vec3::X * 2.,
                    ..settings
                },
                Vec3::ZERO,
            )
            .unwrap();
            let input = CharacterMotionInput3d {
                root_delta: Transform3 {
                    p: Vec3::ZERO,
                    q: Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2),
                },
                ..Default::default()
            };
            let result = player
                .update_with_root_motion_with(
                    DT,
                    Vec3::ZERO,
                    input,
                    &world.sync_queries().unwrap(),
                    &peers,
                    &mut DefaultContactListener,
                    &mut CommandBuffer3d::default(),
                )
                .unwrap();
            let yaw = result.applied_delta.q.twist_angle(Vec3::Y);
            if arc {
                assert!((0.5..0.8).contains(&yaw), "{peer} {yaw}");
            } else {
                assert!(yaw > 1.56);
            }
        }
    }
}
#[test]
fn root_translation_stops_on_peer_and_slides() {
    let mut world = World3d::new();
    let peer = CharacterVirtual3d::new(Default::default(), Vec3::X).unwrap();
    let mut player = CharacterVirtual3d::new(Default::default(), Vec3::ZERO).unwrap();
    let input = CharacterMotionInput3d {
        root_delta: Transform3 {
            p: Vec3::X * 2. + Vec3::Z * 0.2,
            q: Quat::IDENTITY,
        },
        ..Default::default()
    };
    let result = player
        .update_with_root_motion_with(
            DT,
            Vec3::ZERO,
            input,
            &world.sync_queries().unwrap(),
            &[peer.as_peer(5)],
            &mut DefaultContactListener,
            &mut CommandBuffer3d::default(),
        )
        .unwrap();
    assert!(
        result.residual_delta.p.x > 1. && player.position().z > 0.05,
        "{result:?}"
    );
}
#[test]
fn failed_solve_after_stance_restores_participant_state_and_contacts() {
    struct FailOnWall(BodyId, bool);
    impl CharacterContactListener<Vec3> for FailOnWall {
        fn adjust_body_velocity(&mut self, contact: &CharacterContact3d, v: &mut Vec3) {
            if contact.body == self.0 {
                self.1 = true;
                v.x = f32::NAN;
            }
        }
    }
    let mut world = World3d::new();
    slab(
        &mut world,
        BodyDesc3d::static_at(-Vec3::Y * 0.25),
        Vec3::new(5., 0.25, 5.),
    );
    let wall = slab(
        &mut world,
        BodyDesc3d::static_at(Vec3::X * 1.5),
        Vec3::new(0.1, 2., 2.),
    );
    let mut player = CharacterVirtual3d::new(Default::default(), Vec3::Y * 0.82).unwrap();
    let stance = player.register_shape(sphere(0.25)).unwrap();
    let view = world.sync_queries().unwrap();
    player.refresh_contacts(&view).unwrap();
    assert!(player.ground_body().is_some());
    let mut before = Vec::new();
    player.capture_state(&mut before);
    let input = CharacterMotionInput3d {
        target_shape: Some(stance),
        root_delta: Transform3 {
            p: Vec3::X * 2.,
            q: Quat::IDENTITY,
        },
        ..Default::default()
    };
    let mut listener = FailOnWall(wall, false);
    assert!(
        player
            .update_with_root_motion_with(
                DT,
                Vec3::ZERO,
                input,
                &view,
                &[],
                &mut listener,
                &mut CommandBuffer3d::default()
            )
            .is_err()
    );
    assert!(listener.1);
    let mut after = Vec::new();
    player.capture_state(&mut after);
    assert_eq!(before, after);
}
#[cfg(feature = "f64-world")]
#[test]
fn peer_batch_preserves_wide_midpoint() {
    use baryx_3d::DVec3;
    let mut players = [0, 1].map(|i| {
        CharacterVirtual3dF64::new(Default::default(), DVec3::new(1e9 + i as f64 * 0.5, 0., 0.))
            .unwrap()
            .with_peer_id(i + 1)
    });
    let mut peers = players.each_mut().map(|controller| CharacterPushPeer3dF64 {
        controller,
        resistance: 1.,
        locked: false,
    });
    let mut batch = CharacterPeerBatch3d::default();
    let result = batch.resolve(&mut peers).unwrap();
    assert!((result[0].point.x - (1e9 + 0.25)).abs() < 1e-4);
}

#[test]
fn stationary_inner_proxy_does_not_enqueue_a_stale_pose() {
    let mut world = World3d::new();
    let proxy = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::ZERO))
        .unwrap();
    let mut player = CharacterVirtual3d::new(
        CharacterSettings3d {
            enable_inner_body: Some(proxy),
            ..Default::default()
        },
        Vec3::ZERO,
    )
    .unwrap();
    let mut commands = CommandBuffer3d::default();
    player
        .sync_inner_body(&world.sync_queries().unwrap(), &mut commands)
        .unwrap();
    // Intervening movement makes a redundant queued write observable.
    world
        .set_body_transform(proxy, Vec3::Y, Quat::IDENTITY)
        .unwrap();
    world
        .apply_batch_ordered(std::slice::from_mut(&mut commands))
        .unwrap();
    assert_eq!(world.body_transform(proxy).unwrap().p, Vec3::Y);
    commands.clear(1);
    player
        .sync_inner_body(&world.sync_queries().unwrap(), &mut commands)
        .unwrap();
    world.apply_batch_ordered(&mut [commands]).unwrap();
    assert_eq!(world.body_transform(proxy).unwrap().p, Vec3::ZERO);
}

#[test]
fn foreign_proxy_shape_rejected_before_listener() {
    struct Listener(usize);
    impl CharacterContactListener<Vec3> for Listener {
        fn validate(&mut self, _: &CharacterContact3d) -> bool {
            self.0 += 1;
            true
        }
    }
    let mut world = World3d::new();
    let proxy = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::ZERO))
        .unwrap();
    let floor = world
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    let shape = world
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
    let view = world.sync_queries().unwrap();
    let mut listener = Listener(0);
    for sid in [Some(shape), None] {
        let mut player = CharacterVirtual3d::new(
            CharacterSettings3d {
                shape: sphere(0.5),
                enable_inner_body: Some(proxy),
                enable_inner_body_shape: sid,
                ..Default::default()
            },
            Vec3::Y * 0.49,
        )
        .unwrap();
        let result = player.update_with(
            DT,
            Vec3::ZERO,
            &view,
            &[],
            &mut listener,
            &mut CommandBuffer3d::default(),
        );
        if sid.is_some() {
            assert_eq!(result, Err(baryx_3d::PhysicsError::InvalidHandle));
            assert_eq!(listener.0, 0);
        } else {
            result.unwrap();
            assert!(listener.0 > 0);
        }
    }
}

#[test]
fn offset_rotation_hits_only_the_padded_peer_3d() {
    use baryx_geom3d::{ConvexHull3d, Cylinder3d, TaperedCylinder3d};
    let mut world = World3d::new();
    let view = world.sync_queries().unwrap();
    let half = Vec3::splat(0.1);
    let point = Vec3::new(1., 0., -1.).normalize_or_zero() * 2.32;
    for shape in [
        Shape3d::Box(Box3d::try_new(half).unwrap()),
        Shape3d::Cylinder(Cylinder3d::try_new(0.1, 0.1).unwrap()),
        Shape3d::TaperedCylinder(TaperedCylinder3d::try_sharp(0.1, 0.1, 0.09).unwrap()),
        Shape3d::ConvexHull(ConvexHull3d::from_box(half).unwrap().into()),
    ] {
        let other = CharacterVirtual3d::new(
            CharacterSettings3d {
                shape,
                ..Default::default()
            },
            point,
        )
        .unwrap();
        for padding in [0., 0.2] {
            let mut peer = other.as_peer(7);
            peer.padding = padding;
            let mut player = CharacterVirtual3d::new(
                CharacterSettings3d {
                    shape: Shape3d::Box(Box3d::try_new(half).unwrap()),
                    shape_offset: Vec3::X * 2.,
                    ..Default::default()
                },
                Vec3::ZERO,
            )
            .unwrap();
            let result = player
                .update_with_root_motion_with(
                    DT,
                    Vec3::ZERO,
                    CharacterMotionInput3d {
                        root_delta: Transform3 {
                            p: Vec3::ZERO,
                            q: Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2),
                        },
                        ..Default::default()
                    },
                    &view,
                    &[peer],
                    &mut DefaultContactListener,
                    &mut CommandBuffer3d::default(),
                )
                .unwrap();
            let angle = result.applied_delta.q.twist_angle(Vec3::Y);
            assert_eq!(angle < 1., padding > 0., "angle={angle}");
        }
    }
}

#[test]
fn character_rollback_rejects_noncanonical_targets() {
    let mut subject = CharacterVirtual3d::new(Default::default(), Vec3::X * 13.25).unwrap();
    let mut bytes = Vec::new();
    subject.capture_state(&mut bytes);
    let rotation = 4 + 32;
    let pos = bytes
        .windows(8)
        .position(|b| b == 13.25f64.to_le_bytes())
        .unwrap();
    // Squared length differs by about 4e-5, within the shared 1e-4 tolerance.
    let mut tolerated = bytes.clone();
    tolerated[rotation + 12..rotation + 16].copy_from_slice(&1.00002f32.to_le_bytes());
    subject.validate_state(&tolerated).unwrap();
    for (offset, bad) in [
        (0, -0.0f32),
        (4, f32::from_bits(1)),
        (12, -1.),
        (12, 2.),
        (12, 1.00006),
        (16, -0.),
        (20, 1e-25),
    ] {
        let mut corrupt = bytes.clone();
        let i = rotation + offset;
        corrupt[i..i + 4].copy_from_slice(&bad.to_le_bytes());
        assert_eq!(
            subject.validate_state(&corrupt),
            Err(baryx_3d::PhysicsError::InvalidParameter)
        );
    }
    for bad in [-0.0, f64::from_bits(1), 13.25000000001] {
        let mut corrupt = bytes.clone();
        corrupt[pos..pos + 8].copy_from_slice(&bad.to_le_bytes());
        assert_eq!(
            subject.restore_state(&corrupt),
            Err(baryx_3d::PhysicsError::InvalidParameter)
        );
    }
    subject.restore_state(&bytes).unwrap();
    let mut restored = Vec::new();
    subject.capture_state(&mut restored);
    assert_eq!(bytes, restored);
}

#[test]
fn changing_peer_identity_preserves_moving_platform_carry() {
    let mut world = World3d::new();
    let platform = slab(
        &mut world,
        BodyDesc3d::kinematic_at(-Vec3::Y * 0.25),
        Vec3::new(3., 0.25, 3.),
    );
    world
        .set_body_linear_velocity(platform, Vec3::X * 3.)
        .unwrap();
    let mut player = CharacterVirtual3d::new(Default::default(), Vec3::Y * 0.82).unwrap();
    player
        .refresh_contacts(&world.sync_queries().unwrap())
        .unwrap();
    player.set_relative_velocity(Vec3::Z).unwrap();
    let contacts = player.active_contacts().to_vec();
    for id in [7, 12, 12] {
        player = player.with_peer_id(id);
        assert_eq!(player.peer_id(), Some(id));
        assert_eq!(player.ground_body(), Some(platform));
        assert_eq!(player.active_contacts(), contacts);
        assert_eq!(player.linear_velocity(), Vec3::new(3., 0., 1.));
    }
}
