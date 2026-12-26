//! One test owns the process-wide allocation counter.
#![cfg(all(feature = "3d", feature = "std"))]
#![forbid(unsafe_code)]
use baryx_3d::{
    BodyDesc3d, Box3d, CommandBuffer3d, Quat, Shape3d, ShapeDesc3d, Transform3, Vec3, World3d,
};
use baryx_character::*;
use baryx_core::disjoint::CountingSystem;
#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

#[test]
fn root_and_peer_replay_without_allocations() {
    platform_and_wall();
    peer_permutations();
}
fn platform_and_wall() {
    let mut world = World3d::new();
    let origin = -Vec3::Y * 0.25;
    let platform = world.create_body(BodyDesc3d::kinematic_at(origin)).unwrap();
    let wall = world
        .create_body(BodyDesc3d::static_at(Vec3::new(3., 1., 0.)))
        .unwrap();
    for (body, half) in [
        (platform, Vec3::new(5., 0.25, 5.)),
        (wall, Vec3::new(0.1, 1., 5.)),
    ] {
        world
            .attach_shape(
                body,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap())),
            )
            .unwrap();
    }
    let start = Vec3::new(2., 0.82, 0.5);
    let mut player = CharacterVirtual3d::new(Default::default(), start).unwrap();
    player
        .refresh_contacts(&world.sync_queries().unwrap())
        .unwrap();
    assert_eq!(player.ground_body(), Some(platform));
    let stance = player.register_shape(player.shape().clone()).unwrap();
    world
        .set_body_velocity(platform, Vec3::X, Vec3::Y * 1.2)
        .unwrap();
    let view = world.sync_queries().unwrap();
    let dt = 1. / 60.;
    let next = view.predicted_step_pose(platform, dt).unwrap();
    let mut commands = CommandBuffer3d::default();
    let mut saved = Vec::new();
    player.capture_state(&mut saved);
    let mut tick = |meters| {
        player.restore_state(&saved).unwrap();
        commands.clear(91);
        let input = CharacterMotionInput3d {
            tick: 91,
            wish_velocity: Vec3::Z,
            root_delta: Transform3 {
                p: Vec3::X * meters,
                q: Quat::from_axis_angle(Vec3::Y, 0.1),
            },
            stance: Some(stance),
            flags: 17,
        };
        let result = player
            .update_with_root_motion(dt, Vec3::ZERO, input, &view, &mut commands)
            .unwrap();
        assert_eq!(player.shape_id(), stance);
        assert_eq!(result.flags, 17);
        assert_eq!(result.ground_material, player.ground_material());
        (player.position(), player.rotation(), result)
    };
    let (p, q, r) = tick(0.1);
    let expected = next.p + next.q.rotate(start - origin) + Vec3::Z * dt + Vec3::X * 0.1;
    assert!((p - expected).length() < 1e-5, "{p:?} vs {expected:?}");
    assert!(q.dot(next.q * Quat::from_axis_angle(Vec3::Y, 0.1)).abs() > 0.99999);
    assert!(r.residual_delta.p.length() < 1e-5);
    let blocked = tick(2.);
    assert!(blocked.0.x < 2.61 && blocked.2.applied_delta.p.x > 0.4);
    assert!(blocked.2.residual_delta.p.x > 1.3);
    let counts = COUNTER.counts();
    for _ in 0..32 {
        assert_eq!(tick(2.), blocked);
    }
    assert_eq!(counts, COUNTER.counts());
}
fn peer_permutations() {
    let mut players = [0, 1, 2].map(|i| {
        CharacterVirtual3d::new(Default::default(), Vec3::X * (i as f32 * 0.55))
            .unwrap()
            .with_peer_id(i + 1)
    });
    let mut batch = CharacterPeerBatch3d::default();
    let mut solve = |order: [usize; 3], locked: bool| {
        for (p, v) in players.iter_mut().zip([3., 0., -1.]) {
            p.set_relative_velocity(Vec3::X * v).unwrap();
        }
        let mut peers = players.each_mut().map(|controller| CharacterPushPeer3d {
            resistance: if controller.peer_id() == Some(2) {
                2.
            } else {
                1.
            },
            locked: locked && controller.peer_id() == Some(3),
            controller,
        });
        peers.sort_unstable_by_key(|p| order[p.controller.peer_id().unwrap() as usize - 1]);
        let pairs = batch.resolve(&mut peers).unwrap();
        assert_eq!(pairs.len(), 2);
        assert_eq!(
            (pairs[0].a, pairs[0].b, pairs[1].a, pairs[1].b),
            (1, 2, 2, 3)
        );
        assert!(pairs[0].impulse > 0. && pairs[1].impulse > 0.);
        let velocities = players.each_ref().map(|p| {
            let v = p.linear_velocity();
            [v.x, v.y, v.z].map(f32::to_bits)
        });
        (
            velocities,
            [pairs[0].impulse.to_bits(), pairs[1].impulse.to_bits()],
        )
    };
    let reference = solve([0, 1, 2], false);
    let [a, b, c] = reference.0.map(|v| f32::from_bits(v[0]));
    assert!((a + 2. * b + c - 2.).abs() < 1e-5 && b > 0.);
    assert_eq!(solve([1, 0, 2], true).0[2][0], (-1f32).to_bits());
    let counts = COUNTER.counts();
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        assert_eq!(solve(order, false), reference);
    }
    assert_eq!(counts, COUNTER.counts());
}
