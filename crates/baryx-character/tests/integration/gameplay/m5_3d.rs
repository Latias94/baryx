#![forbid(unsafe_code)]

use baryx_3d::{
    foundation::{
        hash::CanonicalHasher,
        math::{abs_f32, cos, sin, sin_cos},
    },
    *,
};
use baryx_character::{
    CharacterContact3d, CharacterContactListener, CharacterContactSettings, CharacterSettings3d,
    CharacterVirtual3d, DefaultContactListener, GroundState3d, SupportingPlane, UpdateSettings,
};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::slice;

const DT: f32 = 1.0 / 60.0;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);

fn cuboid(half: Vec3) -> Shape3d {
    Shape3d::Box(Box3d::try_new(half).unwrap())
}

fn static_rot(pos: Vec3, rotation: Quat) -> BodyDesc3d {
    let mut desc = BodyDesc3d::static_at(pos);
    desc.rotation = rotation;
    desc
}

fn shape_with_density(shape: Shape3d, density: f32) -> ShapeDesc3d {
    let mut desc = ShapeDesc3d::new(shape);
    desc.density = density;
    desc
}

fn shape_sensor(shape: Shape3d) -> ShapeDesc3d {
    let mut desc = ShapeDesc3d::new(shape);
    desc.is_sensor = true;
    desc
}

fn shape_local(shape: Shape3d, position: Vec3) -> ShapeDesc3d {
    let mut desc = ShapeDesc3d::new(shape);
    desc.local_transform = Transform3 {
        p: position,
        q: Quat::IDENTITY,
    };
    desc
}

fn shape_conveyor(shape: Shape3d, tangent_speed: f32) -> ShapeDesc3d {
    let mut desc = ShapeDesc3d::new(shape);
    desc.tangent_speed = tangent_speed;
    desc
}

fn slab(world: &mut World3d, position: Vec3, half: Vec3) -> BodyId {
    let body = world.create_body(BodyDesc3d::static_at(position)).unwrap();
    world
        .attach_shape(body, ShapeDesc3d::new(cuboid(half)))
        .unwrap();
    body
}

fn floor(world: &mut World3d) -> BodyId {
    slab(
        world,
        Vec3::new(0.0, -0.25, 0.0),
        Vec3::new(20.0, 0.25, 20.0),
    )
}

fn step_char(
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

// ---------------------------------------------------------------------------
// P0-1: One-sided support band keeps OnGround during deep elevator penetration
// ---------------------------------------------------------------------------

#[test]
fn p0_1_fast_rising_elevator_deep_penetration_keeps_on_ground() {
    let mut world = World3d::new();
    let elevator = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(0.0, -0.25, 0.0)))
        .unwrap();
    world
        .attach_shape(
            elevator,
            ShapeDesc3d::new(cuboid(Vec3::new(4.0, 0.25, 4.0))),
        )
        .unwrap();
    world.sync_queries().unwrap();

    // Start deeply penetrated by 0.06 m (well beyond the 0.021 m support band if two-sided)
    // with slow recovery so penetration persists across multiple ticks.
    let settings = CharacterSettings3d {
        penetration_recovery_speed: 0.25,
        ..Default::default()
    };
    let mut player = CharacterVirtual3d::new(settings, Vec3::new(0.0, 0.74, 0.0)).unwrap();
    let mut commands = CommandBuffer3d::default();
    let mut prev_y = player.position().y;

    for tick in 0..30 {
        let next_elev_y = -0.25 + (tick as f32 + 1.0) * 0.05;
        world
            .set_kinematic_target(elevator, Vec3::new(0.0, next_elev_y, 0.0), Quat::IDENTITY)
            .unwrap();
        world.sync_queries().unwrap();
        commands.clear(tick);
        step_char(&mut player, &world, DT, Vec3::ZERO, &mut commands);
        assert_eq!(
            player.ground_state(),
            GroundState3d::OnGround,
            "tick {tick}: dropped OnGround during deep penetration"
        );
        assert_eq!(player.ground_body(), Some(elevator));
        assert!(
            player.position().y > prev_y,
            "tick {tick}: failed to recover/rise monotonically: {} <= {prev_y}",
            player.position().y
        );
        prev_y = player.position().y;
        world.step(DT).unwrap();
    }
    let elev_top = world.body_transform(elevator).unwrap().p.y + 0.25;
    assert!(
        player.position().y >= elev_top + 0.78,
        "player fell through elevator: y={} vs top={elev_top}",
        player.position().y
    );
}

// ---------------------------------------------------------------------------
// P0-2: Corridor crush lateral escape, thin slab depenetration, 360-seg wall
// ---------------------------------------------------------------------------

#[test]
fn p0_2_corridor_crush_allows_lateral_escape() {
    let mut world = World3d::new();
    floor(&mut world);
    slab(
        &mut world,
        Vec3::new(-0.52, 1.0, 0.0),
        Vec3::new(0.2, 1.0, 6.0),
    );
    let piston = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(0.52, 1.0, 0.0)))
        .unwrap();
    world
        .attach_shape(piston, ShapeDesc3d::new(cuboid(Vec3::new(0.2, 1.0, 6.0))))
        .unwrap();
    world
        .set_body_linear_velocity(piston, Vec3::new(-1.5, 0.0, 0.0))
        .unwrap();
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.82, 0.0)).unwrap();
    let mut commands = CommandBuffer3d::default();
    for tick in 0..10 {
        commands.clear(tick);
        step_char(
            &mut player,
            &world,
            DT,
            Vec3::new(0.0, 0.0, 3.0),
            &mut commands,
        );
        world.step(DT).unwrap();
        world.sync_queries().unwrap();
    }
    assert!(
        player.position().z > 0.35,
        "corridor crush froze lateral escape: z={}",
        player.position().z
    );
    assert!(player.position().x.is_finite() && player.linear_velocity().is_finite());
}

#[test]
fn p0_2_thin_slab_depenetration_recovers_cleanly() {
    let mut world = World3d::new();
    floor(&mut world);
    slab(
        &mut world,
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.025, 1.0, 4.0),
    );
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.05, 0.82, 0.0))
            .unwrap();
    let mut commands = CommandBuffer3d::default();
    for tick in 0..20 {
        commands.clear(tick);
        step_char(&mut player, &world, DT, Vec3::ZERO, &mut commands);
    }
    assert!(
        abs_f32(player.position().x) > 0.30,
        "failed to depenetrate from thin slab: x={}",
        player.position().x
    );
}

#[test]
fn p0_2_curved_wall_360_segments_zero_deadstop() {
    let mut world = World3d::new();
    floor(&mut world);
    let radius = 12.0_f32;
    for i in 0..90 {
        let a0 = (i as f32) * (PI / 180.0);
        let a1 = ((i + 1) as f32) * (PI / 180.0);
        let mid = 0.5 * (a0 + a1);
        let (sm, cm) = sin_cos(mid);
        let chord = radius * (a1 - a0);
        let center = Vec3::new(radius * cm, 1.0, radius * sm);
        let rot = Quat::from_axis_angle(Vec3::Y, -mid);
        let wall = world.create_body(static_rot(center, rot)).unwrap();
        world
            .attach_shape(
                wall,
                ShapeDesc3d::new(cuboid(Vec3::new(0.15, 1.0, chord * 0.55))),
            )
            .unwrap();
    }
    world.sync_queries().unwrap();

    let r_char = radius - 0.15 - 0.32;
    let start_a = 3.0_f32 * (PI / 180.0);
    let (sa, ca) = sin_cos(start_a);
    let mut player = CharacterVirtual3d::new(
        CharacterSettings3d::default(),
        Vec3::new(r_char * ca, 0.82, r_char * sa),
    )
    .unwrap();
    let mut commands = CommandBuffer3d::default();
    let mut min_step_dist = f32::MAX;
    for tick in 0..60 {
        let p = player.position();
        let radial = Vec3::new(p.x, 0.0, p.z).normalize_or_zero();
        let tangent = Vec3::new(-radial.z, 0.0, radial.x);
        let wish = tangent * 5.0 + radial * 2.0;
        let before = player.position();
        commands.clear(tick);
        step_char(&mut player, &world, DT, wish, &mut commands);
        let step_dist = (player.position() - before).length();
        if step_dist < min_step_dist {
            min_step_dist = step_dist;
        }
    }
    assert!(
        min_step_dist > 0.04,
        "dead-stop on 360-segment curved wall: min_step_dist={min_step_dist}"
    );
}

// ---------------------------------------------------------------------------
// P0-3: Standing on an awake dynamic crate has zero sinking jitter & sleeps
// ---------------------------------------------------------------------------

#[test]
fn p0_3_standing_on_awake_dynamic_crate_zero_jitter_and_sleeps() {
    let mut world = World3d::new();
    floor(&mut world);
    let crate_body = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0)))
        .unwrap();
    world
        .attach_shape(
            crate_body,
            shape_with_density(cuboid(Vec3::new(0.8, 0.5, 0.8)), 50.0),
        )
        .unwrap();
    world.sync_queries().unwrap();

    for _ in 0..2 {
        world.step(DT).unwrap();
    }
    assert!(world.is_body_awake(crate_body).unwrap());

    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 1.82, 0.0)).unwrap();
    let mut commands = CommandBuffer3d::default();
    let mut min_y = f32::MAX;
    let mut max_y = f32::MIN;
    let mut slept = false;

    for tick in 0..180 {
        world.sync_queries().unwrap();
        commands.clear(tick);
        step_char(&mut player, &world, DT, Vec3::ZERO, &mut commands);
        world
            .apply_batch_ordered(slice::from_mut(&mut commands))
            .unwrap();
        world.step(DT).unwrap();

        assert_eq!(
            player.ground_state(),
            GroundState3d::OnGround,
            "tick {tick}: lost OnGround on dynamic crate"
        );
        assert_eq!(player.ground_body(), Some(crate_body));
        if tick >= 10 {
            let y = player.position().y;
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }
        if !world.is_body_awake(crate_body).unwrap() {
            slept = true;
        }
    }
    assert!(
        max_y - min_y < 0.025,
        "excessive vertical jitter on dynamic crate: min_y={min_y}, max_y={max_y}"
    );
    // ImpulseAtPoint wakes the receiving body. Allow sleep once the load is removed,
    // then ensure a stationary rider does not wake the sleeping support.
    for _ in 0..180 {
        if slept {
            break;
        }
        world.step(DT).unwrap();
        slept = world.is_body_awake(crate_body) == Some(false);
    }
    assert!(slept, "crate never slept after unloading");
    world.sync_queries().unwrap();
    commands.clear(999);
    step_char(&mut player, &world, DT, Vec3::ZERO, &mut commands);
    world
        .apply_batch_ordered(slice::from_mut(&mut commands))
        .unwrap();
    assert_eq!(player.ground_body(), Some(crate_body));
    assert_eq!(world.is_body_awake(crate_body), Some(false));
}

// ---------------------------------------------------------------------------
// P0-4: Two-stage steep-slope cancel slides immediately & avoids bevel snag
// ---------------------------------------------------------------------------

#[test]
fn p0_4_steep_ramp_air_drop_slides_downhill_immediately() {
    let mut world = World3d::new();
    let angle = 60.0_f32.to_radians();
    let ramp = world
        .create_body(static_rot(
            Vec3::ZERO,
            Quat::from_axis_angle(Vec3::Z, angle),
        ))
        .unwrap();
    world
        .attach_shape(ramp, ShapeDesc3d::new(cuboid(Vec3::new(6.0, 0.25, 4.0))))
        .unwrap();
    world.sync_queries().unwrap();

    let n = Vec3::new(-sin(angle), cos(angle), 0.0);
    let start = n * 1.16;
    let mut player = CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap();
    let mut commands = CommandBuffer3d::default();
    let mut slid_down = false;
    for tick in 0..10 {
        commands.clear(tick);
        player
            .set_relative_velocity(Vec3::new(5.0, -2.0, 0.0))
            .unwrap();
        player
            .update(DT, GRAVITY, &world.query_view().unwrap(), &mut commands)
            .unwrap();
        if player.ground_state() == GroundState3d::OnSteepGround {
            assert!(
                player.linear_velocity().y < -0.5,
                "tick {tick}: mid-air cliff cling on 60 deg slope: vel={:?}",
                player.linear_velocity()
            );
            slid_down = true;
        }
    }
    assert!(slid_down, "character never contacted 60 deg ramp");
}

// ---------------------------------------------------------------------------
// P0-5 & P1-8: WalkStairs (stairwell, 12 cm tread, rotating stairs, 240 Hz, flat reject)
// ---------------------------------------------------------------------------

#[test]
fn p0_5_enclosed_stairwell_diagonal_walk_climbs_cleanly() {
    let mut world = World3d::new();
    floor(&mut world);
    let step = slab(
        &mut world,
        Vec3::new(1.0, 0.1, 0.0),
        Vec3::new(1.0, 0.1, 1.0),
    );
    slab(
        &mut world,
        Vec3::new(0.0, 1.0, 0.54),
        Vec3::new(4.0, 1.0, 0.20),
    );
    slab(
        &mut world,
        Vec3::new(0.0, 1.0, -0.54),
        Vec3::new(4.0, 1.0, 0.20),
    );
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-0.6, 0.82, 0.0))
            .unwrap();
    let mut commands = CommandBuffer3d::default();
    for tick in 0..45 {
        commands.clear(tick);
        step_char(
            &mut player,
            &world,
            DT,
            Vec3::new(2.0, 0.0, 2.0),
            &mut commands,
        );
    }
    assert_eq!(player.ground_body(), Some(step));
    assert!(
        player.position().y > 1.00 && player.position().x > 0.3,
        "failed to climb enclosed stairwell diagonally: pos={:?}",
        player.position()
    );
}

#[test]
fn p0_5_narrow_tread_curb_next_to_wall_and_240hz_climb() {
    let mut world = World3d::new();
    floor(&mut world);
    let curb = slab(
        &mut world,
        Vec3::new(0.06, 0.09, 0.0),
        Vec3::new(0.06, 0.09, 2.0),
    );
    slab(
        &mut world,
        Vec3::new(0.50, 1.0, 0.0),
        Vec3::new(0.38, 1.0, 2.0),
    );
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-0.5, 0.82, 0.0))
            .unwrap();
    let mut commands = CommandBuffer3d::default();
    for tick in 0..40 {
        commands.clear(tick);
        step_char(&mut player, &world, DT, Vec3::X * 2.0, &mut commands);
    }
    assert_eq!(
        player.ground_body(),
        Some(curb),
        "failed to climb narrow 12 cm curb next to wall: pos={:?}",
        player.position()
    );

    let mut world2 = World3d::new();
    floor(&mut world2);
    let step2 = slab(
        &mut world2,
        Vec3::new(1.0, 0.1, 0.0),
        Vec3::new(1.0, 0.1, 2.0),
    );
    world2.sync_queries().unwrap();

    let dt_240 = 1.0 / 240.0;
    let mut fast_player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-0.6, 0.82, 0.0))
            .unwrap();
    for tick in 0..160 {
        commands.clear(tick);
        step_char(
            &mut fast_player,
            &world2,
            dt_240,
            Vec3::X * 2.0,
            &mut commands,
        );
    }
    assert_eq!(fast_player.ground_body(), Some(step2));
    assert!(
        fast_player.position().y > 1.00 && fast_player.position().x > 0.3,
        "240 Hz stair climb stalled: pos={:?}",
        fast_player.position()
    );
}

#[test]
fn p0_5_moving_rotating_platform_stairs_preserve_carrier_and_yaw() {
    let mut world = World3d::new();
    let deck = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(
            deck,
            shape_local(
                cuboid(Vec3::new(3.0, 0.25, 3.0)),
                Vec3::new(0.0, -0.25, 0.0),
            ),
        )
        .unwrap();
    world
        .attach_shape(
            deck,
            shape_local(cuboid(Vec3::new(1.5, 0.10, 3.0)), Vec3::new(1.5, 0.10, 0.0)),
        )
        .unwrap();
    let lin = Vec3::new(1.5, 0.0, -0.5);
    let ang = Vec3::new(0.0, 0.6, 0.0);
    world.set_body_linear_velocity(deck, lin).unwrap();
    world.set_body_angular_velocity(deck, ang).unwrap();
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-0.5, 0.82, 0.0))
            .unwrap();
    let mut commands = CommandBuffer3d::default();
    for tick in 0..45 {
        world.sync_queries().unwrap();
        let deck_rot = world.body_transform(deck).unwrap().q;
        let walk_dir = deck_rot.rotate(Vec3::X) * 2.0;
        commands.clear(tick);
        step_char(&mut player, &world, DT, walk_dir, &mut commands);
        world.step(DT).unwrap();
    }
    let deck_tf = world.body_transform(deck).unwrap();
    let (deck_pos, deck_rot) = (deck_tf.p, deck_tf.q);
    let local_p = deck_rot.conjugate().rotate(player.position() - deck_pos);
    assert_eq!(player.ground_body(), Some(deck));
    assert!(
        local_p.y > 0.99 && local_p.x > 0.2,
        "did not climb rotating platform stair: local_p={local_p:?}"
    );
    let expected_fwd = deck_rot.rotate(Vec3::X);
    let actual_fwd = player.rotation().rotate(Vec3::X);
    assert!(
        actual_fwd.dot(expected_fwd) > 0.98,
        "yaw lost during rotating stair climb: actual={actual_fwd:?}, expected={expected_fwd:?}"
    );
}

#[test]
fn p1_8_flat_floor_can_walk_stairs_is_false() {
    let mut world = World3d::new();
    floor(&mut world);
    world.sync_queries().unwrap();
    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.82, 0.0)).unwrap();
    let mut commands = CommandBuffer3d::default();
    step_char(&mut player, &world, DT, Vec3::X, &mut commands);
    assert_eq!(player.ground_state(), GroundState3d::OnGround);
    assert!(
        !player.can_walk_stairs(Vec3::X),
        "can_walk_stairs must be false on empty flat floor"
    );
    assert!(
        !player
            .walk_stairs(Vec3::X * 0.1, &world.query_view().unwrap())
            .unwrap(),
        "manual walk_stairs must return false with zero climb on flat floor"
    );
}

// ---------------------------------------------------------------------------
// P0-6: V-groove promotion & SupportingVolume upper-hemisphere rejection
// ---------------------------------------------------------------------------

#[test]
fn p0_6_v_groove_promotes_to_on_ground() {
    let mut world = World3d::new();
    let angle = 60.0_f32.to_radians();
    let n_l = Vec3::new(sin(angle), cos(angle), 0.0);
    let n_r = Vec3::new(-sin(angle), cos(angle), 0.0);
    let left_wall = world
        .create_body(static_rot(
            -n_l * 0.25,
            Quat::from_axis_angle(Vec3::Z, -angle),
        ))
        .unwrap();
    let right_wall = world
        .create_body(static_rot(
            -n_r * 0.25,
            Quat::from_axis_angle(Vec3::Z, angle),
        ))
        .unwrap();
    for b in [left_wall, right_wall] {
        world
            .attach_shape(b, ShapeDesc3d::new(cuboid(Vec3::new(4.0, 0.25, 4.0))))
            .unwrap();
    }
    world.sync_queries().unwrap();

    let settings = CharacterSettings3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap()));
    let mut player = CharacterVirtual3d::new(settings, Vec3::new(0.0, 0.72, 0.0)).unwrap();
    let mut commands = CommandBuffer3d::default();
    for tick in 0..40 {
        commands.clear(tick);
        player
            .extended_update(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut commands,
            )
            .unwrap();
    }
    assert_eq!(
        player.ground_state(),
        GroundState3d::OnGround,
        "wedged 60 deg V-groove did not promote OnSteepGround -> OnGround (got {:?})",
        player.ground_state()
    );
}

#[test]
fn p0_6_upper_hemisphere_overhang_rejected_by_supporting_volume() {
    let mut world = World3d::new();
    let shelf = world
        .create_body(static_rot(
            Vec3::new(0.32, 1.55, 0.0),
            Quat::from_axis_angle(Vec3::Z, 20.0_f32.to_radians()),
        ))
        .unwrap();
    world
        .attach_shape(shelf, ShapeDesc3d::new(cuboid(Vec3::new(0.12, 0.05, 1.0))))
        .unwrap();
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 1.0, 0.0)).unwrap();
    player
        .refresh_contacts(&world.query_view().unwrap())
        .unwrap();
    assert_ne!(
        player.ground_state(),
        GroundState3d::OnGround,
        "upper-hemisphere contact was wrongly accepted as OnGround"
    );

    let mut world2 = World3d::new();
    floor(&mut world2);
    world2.sync_queries().unwrap();
    let s2 = CharacterSettings3d {
        supporting_volume: Some(SupportingPlane::new(Vec3::Y, -0.4)),
        ..Default::default()
    };
    let mut p2 = CharacterVirtual3d::new(s2, Vec3::new(0.0, 0.82, 0.0)).unwrap();
    p2.refresh_contacts(&world2.query_view().unwrap()).unwrap();
    assert_eq!(p2.ground_state(), GroundState3d::OnGround);
    p2.set_supporting_volume(Some(SupportingPlane::new(-Vec3::Y, 0.0)))
        .unwrap();
    p2.refresh_contacts(&world2.query_view().unwrap()).unwrap();
    assert_ne!(p2.ground_state(), GroundState3d::OnGround);
}

// ---------------------------------------------------------------------------
// P0-7: Character-vs-character peers + InnerBody Pose/SetShape/max_strength=0
// ---------------------------------------------------------------------------

#[test]
fn p0_7_character_vs_character_peer_collision_and_sliding() {
    let mut world = World3d::new();
    floor(&mut world);
    world.sync_queries().unwrap();
    let view = world.query_view().unwrap();

    let mut alice =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-1.0, 0.82, 0.0))
            .unwrap()
            .with_peer_id(1);
    let bob = CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.82, 0.0))
        .unwrap()
        .with_peer_id(2);
    let mut commands = CommandBuffer3d::default();
    let mut listener = DefaultContactListener;
    let peers = [bob.as_peer(2)];

    for tick in 0..45 {
        commands.clear(tick);
        alice
            .set_relative_velocity(Vec3::new(3.0, 0.0, 0.0))
            .unwrap();
        alice
            .extended_update_with(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &view,
                &peers,
                &mut listener,
                &mut commands,
            )
            .unwrap();
    }
    assert!(alice.has_collided_with_peer(2));
    let dist = (alice.position() - bob.position()).length();
    assert!(
        dist >= 0.615,
        "peer collision overlapped combined padding: dist={dist}"
    );
}

#[test]
fn p0_7_inner_proxy_teleport_zero_blast_max_strength_zero_and_crouch_set_shape() {
    let mut world = World3d::new();
    floor(&mut world);
    let bystander = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.75, 0.3, 0.0)))
        .unwrap();
    world
        .attach_shape(bystander, ShapeDesc3d::new(cuboid(Vec3::splat(0.3))))
        .unwrap();

    let proxy = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(0.0, 0.82, 0.0)))
        .unwrap();
    let stand_shape = CharacterSettings3d::default().shape;
    let proxy_shape = world
        .attach_shape(proxy, ShapeDesc3d::new(stand_shape))
        .unwrap();
    world.sync_queries().unwrap();

    let settings = CharacterSettings3d {
        enable_inner_body: Some(proxy),
        enable_inner_body_shape: Some(proxy_shape),
        ..Default::default()
    };
    let mut player = CharacterVirtual3d::new(settings, Vec3::new(0.0, 0.82, 0.0)).unwrap();
    let crouch = player
        .register_shape(Shape3d::Capsule(Capsule3d::try_vertical(0.2, 0.3).unwrap()))
        .unwrap();
    let mut commands = CommandBuffer3d::default();

    player.set_position(Vec3::new(100.0, 0.82, 0.0)).unwrap();
    player
        .sync_inner_body(&world.query_view().unwrap(), &mut commands)
        .unwrap();
    world
        .apply_batch_ordered(slice::from_mut(&mut commands))
        .unwrap();
    world.step(DT).unwrap();
    let bystander_v = world.body_velocity(bystander).unwrap().0;
    assert!(
        abs_f32(bystander_v.x) < 1e-4,
        "inner proxy teleport blasted bystander via kinematic Target: vel={bystander_v:?}"
    );
    assert!(abs_f32(world.body_transform(proxy).unwrap().p.x - 100.0) < 1e-4);

    world.sync_queries().unwrap();
    commands.clear(1);
    assert!(
        player
            .set_shape_with_commands(
                crouch,
                0.0,
                None,
                &world.query_view().unwrap(),
                &mut commands
            )
            .unwrap()
    );
    world
        .apply_batch_ordered(slice::from_mut(&mut commands))
        .unwrap();
    world.sync_queries().unwrap();
    let view = world.query_view().unwrap();
    let updated_shape = view.shape(proxy_shape).unwrap();
    assert!(
        matches!(updated_shape.shape, Shape3d::Capsule(c) if abs_f32((c.b.y - c.a.y) * 0.5 - 0.2) < 1e-5),
        "crouch did not update proxy shape in world: got {updated_shape:?}"
    );

    // max_strength = 0 with same-sized inner proxy applies zero impulse to dynamic box.
    let mut world2 = World3d::new();
    floor(&mut world2);
    let crate_b = world2
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.9, 0.3, 0.0)))
        .unwrap();
    world2
        .attach_shape(crate_b, ShapeDesc3d::new(cuboid(Vec3::splat(0.3))))
        .unwrap();
    let proxy2 = world2
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(0.0, 0.82, 0.0)))
        .unwrap();
    world2
        .attach_shape(
            proxy2,
            ShapeDesc3d::new(CharacterSettings3d::default().shape),
        )
        .unwrap();
    world2.sync_queries().unwrap();

    let s2 = CharacterSettings3d {
        enable_inner_body: Some(proxy2),
        max_strength: 0.0,
        ..Default::default()
    };
    let mut weak = CharacterVirtual3d::new(s2, Vec3::new(0.0, 0.82, 0.0)).unwrap();
    for tick in 0..15 {
        world2.sync_queries().unwrap();
        commands.clear(tick);
        step_char(&mut weak, &world2, DT, Vec3::X * 3.0, &mut commands);
        world2
            .apply_batch_ordered(slice::from_mut(&mut commands))
            .unwrap();
        world2.step(DT).unwrap();
    }
    let crate_v = world2.body_velocity(crate_b).unwrap().0;
    assert!(
        abs_f32(crate_v.x) < 1e-3,
        "max_strength=0 still blasted dynamic box via inner proxy: vel={crate_v:?}"
    );
}

// ---------------------------------------------------------------------------
// P0-8: Seesaw weight impulse, hinged door ImpulseAtPoint, fair budget
// ---------------------------------------------------------------------------

#[test]
fn p0_8_seesaw_weight_hinged_door_and_fair_push_budget() {
    let mut world = World3d::new();
    let anchor = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 1.0, 0.0)))
        .unwrap();
    let plank = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.0, 0.0)))
        .unwrap();
    world
        .attach_shape(
            plank,
            shape_with_density(cuboid(Vec3::new(2.0, 0.1, 0.5)), 10.0),
        )
        .unwrap();
    let z_hinge = Quat::from_axis_angle(Vec3::Y, -FRAC_PI_2);
    world
        .create_joint(JointDesc3d::revolute(
            anchor,
            plank,
            JointFrame3d {
                local_anchor_a: Vec3::ZERO,
                local_anchor_b: Vec3::ZERO,
                local_rot_a: z_hinge,
                local_rot_b: z_hinge,
            },
            None,
            None,
        ))
        .unwrap();
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(1.4, 1.92, 0.0)).unwrap();
    let mut commands = CommandBuffer3d::default();
    for tick in 0..20 {
        world.sync_queries().unwrap();
        commands.clear(tick);
        step_char(&mut player, &world, DT, Vec3::ZERO, &mut commands);
        world
            .apply_batch_ordered(slice::from_mut(&mut commands))
            .unwrap();
        world.step(DT).unwrap();
    }
    let plank_ang = world.body_velocity(plank).unwrap().1;
    assert!(
        plank_ang.z < -0.1,
        "seesaw did not tip under character weight: ang_vel={plank_ang:?}"
    );

    let mut world2 = World3d::new();
    floor(&mut world2);
    let post = world2
        .create_body(BodyDesc3d::static_at(Vec3::new(0.6, 1.0, -0.8)))
        .unwrap();
    let door = world2
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.6, 1.0, 0.0)))
        .unwrap();
    world2
        .attach_shape(
            door,
            shape_with_density(cuboid(Vec3::new(0.08, 0.9, 0.8)), 5.0),
        )
        .unwrap();
    let y_hinge = Quat::from_axis_angle(Vec3::Z, FRAC_PI_2);
    world2
        .create_joint(JointDesc3d::revolute(
            post,
            door,
            JointFrame3d {
                local_anchor_a: Vec3::ZERO,
                local_anchor_b: Vec3::new(0.0, 0.0, -0.8),
                local_rot_a: y_hinge,
                local_rot_b: y_hinge,
            },
            None,
            None,
        ))
        .unwrap();
    world2.sync_queries().unwrap();

    let mut pusher =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.82, 0.55))
            .unwrap();
    for tick in 0..15 {
        world2.sync_queries().unwrap();
        commands.clear(tick);
        step_char(&mut pusher, &world2, DT, Vec3::X * 3.0, &mut commands);
        world2
            .apply_batch_ordered(slice::from_mut(&mut commands))
            .unwrap();
        world2.step(DT).unwrap();
    }
    let door_ang = world2.body_velocity(door).unwrap().1;
    assert!(
        abs_f32(door_ang.y) > 0.2,
        "hinged door did not swing from off-center ImpulseAtPoint: ang_vel={door_ang:?}"
    );

    let mut world3 = World3d::new();
    floor(&mut world3);
    let box_a = world3
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.56, 0.3, -0.26)))
        .unwrap();
    let box_b = world3
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.56, 0.3, 0.26)))
        .unwrap();
    for b in [box_a, box_b] {
        world3
            .attach_shape(b, ShapeDesc3d::new(cuboid(Vec3::new(0.25, 0.3, 0.25))))
            .unwrap();
    }
    world3.sync_queries().unwrap();

    let mut s3 = CharacterSettings3d::new(cuboid(Vec3::new(0.3, 0.5, 0.5)));
    s3.max_strength = 40.0;
    let mut wide = CharacterVirtual3d::new(s3, Vec3::new(0.0, 0.52, 0.0)).unwrap();
    commands.clear(0);
    step_char(&mut wide, &world3, DT, Vec3::X * 5.0, &mut commands);
    world3
        .apply_batch_ordered(slice::from_mut(&mut commands))
        .unwrap();
    let va = world3.body_velocity(box_a).unwrap().0.x;
    let vb = world3.body_velocity(box_b).unwrap().0.x;
    assert!(
        va > 0.01 && vb > 0.01 && abs_f32(va - vb) < 1e-4,
        "push budget starved one box instead of proportional split: va={va}, vb={vb}"
    );
}

// ---------------------------------------------------------------------------
// P0-9: Platform transition zero velocity spike + tiny hop lands OnGround
// ---------------------------------------------------------------------------

#[test]
fn p0_9_platform_transition_zero_spike_and_tiny_hop_lands() {
    let mut world = World3d::new();
    slab(
        &mut world,
        Vec3::new(-2.0, -0.25, 0.0),
        Vec3::new(2.0, 0.25, 4.0),
    );
    let belt = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(2.0, -0.25, 0.0)))
        .unwrap();
    world
        .attach_shape(belt, ShapeDesc3d::new(cuboid(Vec3::new(2.0, 0.25, 4.0))))
        .unwrap();
    world
        .set_body_linear_velocity(belt, Vec3::new(5.0, 0.0, 0.0))
        .unwrap();
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-0.02, 0.82, 0.0))
            .unwrap();
    let mut commands = CommandBuffer3d::default();
    // Establish initial ground on static floor, then step onto +5 X belt in one tick.
    player
        .refresh_contacts(&world.query_view().unwrap())
        .unwrap();
    step_char(&mut player, &world, DT, Vec3::X * 2.0, &mut commands);
    assert_eq!(player.ground_body(), Some(belt));
    // World linear_velocity() must NOT spike by +5 X on the platform transition tick!
    assert!(
        player.linear_velocity().x < 3.0,
        "phantom velocity spike on belt transition: vel={:?}",
        player.linear_velocity()
    );

    let mut world2 = World3d::new();
    let f2 = floor(&mut world2);
    world2.sync_queries().unwrap();
    let mut hopper =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.82, 0.0)).unwrap();
    step_char(&mut hopper, &world2, DT, Vec3::ZERO, &mut commands);
    assert_eq!(hopper.ground_body(), Some(f2));
    commands.clear(2);
    hopper
        .set_relative_velocity(Vec3::new(0.0, 0.05, 0.0))
        .unwrap();
    hopper
        .extended_update(
            DT,
            GRAVITY,
            UpdateSettings::default(),
            &world2.query_view().unwrap(),
            &mut commands,
        )
        .unwrap();
    assert_eq!(
        hopper.ground_state(),
        GroundState3d::OnGround,
        "tiny hop did not land OnGround at tick end"
    );
}

// ---------------------------------------------------------------------------
// P0-10: Sensors passthrough + ActiveContacts + CharacterContactListener
// ---------------------------------------------------------------------------

struct CustomListener3d {
    pass_body: BodyId,
    no_push_body: BodyId,
    conveyor_body: BodyId,
    solve_override_hits: u32,
}

impl CharacterContactListener<Vec3, Vec3> for CustomListener3d {
    fn validate(&mut self, contact: &CharacterContact3d) -> bool {
        contact.body != self.pass_body
    }

    fn adjust_body_velocity(&mut self, contact: &CharacterContact3d, velocity: &mut Vec3) {
        if contact.body == self.conveyor_body {
            *velocity += Vec3::new(0.0, 0.0, 3.0);
        }
    }

    fn contact_settings(&mut self, contact: &CharacterContact3d) -> CharacterContactSettings {
        CharacterContactSettings {
            can_push_character: true,
            can_receive_impulses: contact.body != self.no_push_body,
        }
    }

    fn on_contact_solve(
        &mut self,
        _contact: &CharacterContact3d,
        _character_velocity: Vec3,
        _new_velocity: &mut Vec3,
    ) {
        self.solve_override_hits += 1;
    }
}

#[test]
fn p0_10_sensors_passthrough_and_contact_listener_hooks() {
    let mut world = World3d::new();
    let ground = floor(&mut world);
    let sensor = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.5, 0.8, 0.0)))
        .unwrap();
    world
        .attach_shape(sensor, shape_sensor(cuboid(Vec3::new(0.3, 0.8, 1.0))))
        .unwrap();
    let door = slab(
        &mut world,
        Vec3::new(1.2, 0.8, 0.0),
        Vec3::new(0.15, 0.8, 1.0),
    );
    let heavy = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(2.2, 0.3, 1.5)))
        .unwrap();
    world
        .attach_shape(heavy, ShapeDesc3d::new(cuboid(Vec3::new(0.3, 0.8, 3.0))))
        .unwrap();
    world.sync_queries().unwrap();

    let mut settings = CharacterSettings3d::default();
    settings.filter.sensor_mode = SensorMode::Include;
    let mut player = CharacterVirtual3d::new(settings, Vec3::new(0.0, 0.82, 0.0)).unwrap();
    let mut commands = CommandBuffer3d::default();
    let mut listener = CustomListener3d {
        pass_body: door,
        no_push_body: heavy,
        conveyor_body: ground,
        solve_override_hits: 0,
    };

    let mut saw_sensor = false;
    for tick in 0..45 {
        commands.clear(tick);
        player.set_relative_velocity(Vec3::X * 3.0).unwrap();
        player
            .extended_update_with(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &[],
                &mut listener,
                &mut commands,
            )
            .unwrap();
        if player
            .active_contacts()
            .iter()
            .any(|c| c.body == sensor && c.is_sensor)
        {
            saw_sensor = true;
        }
        world
            .apply_batch_ordered(slice::from_mut(&mut commands))
            .unwrap();
    }
    assert!(
        saw_sensor,
        "sensor contact was not recorded in active_contacts()"
    );
    assert!(
        player.position().x > 1.5,
        "sensor or validated-out door blocked player: x={}",
        player.position().x
    );
    assert!(
        player.position().z > 1.0,
        "adjust_body_velocity conveyor did not carry player in +Z: z={}",
        player.position().z
    );
    assert_eq!(world.body_velocity(heavy).unwrap().0.x, 0.0);
    assert!(listener.solve_override_hits > 0);
}

// ---------------------------------------------------------------------------
// CPR-P1-11: Self-exclusion before internal-edge welding
// ---------------------------------------------------------------------------

#[test]
fn cpr_p1_11_excluded_platform_does_not_weld_adjacent_platform_edge() {
    let mut world = World3d::new();
    let platform_a = slab(
        &mut world,
        Vec3::new(-1.0, -0.25, 0.0),
        Vec3::new(1.0, 0.25, 2.0),
    );
    let platform_b = slab(
        &mut world,
        Vec3::new(1.0, -0.25, 0.0),
        Vec3::new(1.0, 0.25, 2.0),
    );
    let proxy = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(-0.10, 0.25, 0.0)))
        .unwrap();
    world
        .attach_shape(
            proxy,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.20).unwrap())),
        )
        .unwrap();
    world.sync_queries().unwrap();

    let mut settings = CharacterSettings3d::new(Shape3d::Sphere(Sphere3d::try_new(0.20).unwrap()));
    settings.enable_inner_body = Some(proxy);
    settings.filter.excluded_bodies[0] = Some(platform_a);

    let mut player = CharacterVirtual3d::new(settings, Vec3::new(-0.10, 0.15, 0.0)).unwrap();
    let big_sphere = player
        .register_shape(Shape3d::Sphere(Sphere3d::try_new(0.30).unwrap()))
        .unwrap();

    // Feet-anchored swap moves center from (-0.10, 0.15) -> (-0.10, 0.25), dist to seam (0, 0) = 0.2693 < 0.30.
    let view = world.query_view().unwrap();
    assert!(
        !player.set_shape(big_sphere, &view).unwrap(),
        "excluded platform_a welded away platform_b's real seam edge!"
    );

    player.set_position(Vec3::new(-0.05, 0.15, 0.0)).unwrap();
    player.refresh_contacts(&view).unwrap();
    assert!(
        player
            .active_contacts()
            .iter()
            .any(|c| c.body == platform_b),
        "platform_b seam contact missing when platform_a is excluded"
    );
    assert!(
        player
            .active_contacts()
            .iter()
            .all(|c| c.body != platform_a),
        "excluded platform_a leaked into active_contacts"
    );
}

// ---------------------------------------------------------------------------
// CPR-P1-12: Rollback-snapshotted ActiveContacts + BARYXWLD + SIMD parity
// ---------------------------------------------------------------------------

#[test]
fn cpr_p1_12_active_contacts_rollback_binary_and_simd_parity() {
    fn run_with_mode(simd_mode: SimdMode) -> ([u8; 32], [u8; 32], usize, bool) {
        let mut world = World3d::try_with_config(
            GRAVITY,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        floor(&mut world);
        let step = slab(
            &mut world,
            Vec3::new(1.0, 0.1, 0.0),
            Vec3::new(1.0, 0.1, 2.0),
        );
        let sensor = world
            .create_body(BodyDesc3d::static_at(Vec3::new(-0.32, 0.8, 0.0)))
            .unwrap();
        world
            .attach_shape(sensor, shape_sensor(cuboid(Vec3::new(0.2, 0.8, 1.0))))
            .unwrap();
        let dyn_box = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(-0.8, 0.3, 0.9)))
            .unwrap();
        world
            .attach_shape(dyn_box, ShapeDesc3d::new(cuboid(Vec3::splat(0.25))))
            .unwrap();

        let mut settings = CharacterSettings3d::default();
        settings.filter.sensor_mode = SensorMode::Include;
        let mut player =
            CharacterVirtual3d::new(settings.clone(), Vec3::new(-0.31, 0.82, 0.0)).unwrap();
        let peer = CharacterVirtual3d::new(settings, Vec3::new(-0.31, 0.82, -0.62)).unwrap();
        world.sync_queries().unwrap();

        let mut commands = CommandBuffer3d::default();
        let mut listener = DefaultContactListener;
        let peers = [peer.as_peer(7)];

        for tick in 0..3 {
            world.sync_queries().unwrap();
            commands.clear(tick);
            player.set_relative_velocity(Vec3::X * 2.0).unwrap();
            player
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings {
                        stick_to_floor: true,
                        walk_stairs: false,
                    },
                    &world.query_view().unwrap(),
                    &peers,
                    &mut listener,
                    &mut commands,
                )
                .unwrap();
            world
                .apply_batch_ordered(slice::from_mut(&mut commands))
                .unwrap();
            world.step(DT).unwrap();
        }

        assert!(
            player.can_walk_stairs(Vec3::X),
            "expected can_walk_stairs == true while pressed against riser"
        );
        assert!(player.active_contacts().iter().any(|c| c.body == step));
        assert!(
            player
                .active_contacts()
                .iter()
                .any(|c| c.body == sensor && c.is_sensor)
        );
        assert!(player.has_collided_with_peer(7));

        let saved_contacts: Vec<_> = player.active_contacts().to_vec();
        let mut snap = World3dSnapshot::default();
        world.capture_snapshot(&mut snap);
        let mut checkpoint = Vec::new();
        player.capture_state(&mut checkpoint);
        let mut binary = Vec::new();
        world.encode_binary_state(&mut binary).unwrap();
        let digest_a = world.state_digest(DigestMode::ExactInternal).unwrap();

        for tick in 1..20 {
            world.sync_queries().unwrap();
            commands.clear(tick);
            step_char(&mut player, &world, DT, -Vec3::X * 3.0, &mut commands);
            world.step(DT).unwrap();
        }
        assert!(
            !player.can_walk_stairs(Vec3::X),
            "expected can_walk_stairs == false away from riser"
        );

        world.restore_snapshot(&snap).unwrap();
        player.restore_state(&checkpoint).unwrap();
        assert!(player.can_walk_stairs(Vec3::X));
        assert_eq!(player.active_contacts(), saved_contacts.as_slice());
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            digest_a
        );

        let mut fresh = World3d::try_with_config(
            GRAVITY,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let mut fresh_settings = CharacterSettings3d::default();
        fresh_settings.filter.sensor_mode = SensorMode::Include;
        let mut fresh_player = CharacterVirtual3d::new(fresh_settings, Vec3::ZERO).unwrap();
        fresh.decode_binary_state(&binary).unwrap();
        fresh_player.restore_state(&checkpoint).unwrap();
        assert!(fresh_player.can_walk_stairs(Vec3::X));
        assert_eq!(fresh_player.active_contacts(), saved_contacts.as_slice());
        assert_eq!(
            fresh.state_digest(DigestMode::ExactInternal).unwrap(),
            digest_a
        );

        let mut char_hash = CanonicalHasher::new("m5.3d.simd");
        fresh_player.encode_deterministic(&mut char_hash);
        (
            digest_a,
            char_hash.finalize(),
            saved_contacts.len(),
            fresh_player.can_walk_stairs(Vec3::X),
        )
    }

    let scalar = run_with_mode(SimdMode::Scalar4);
    assert_eq!(run_with_mode(SimdMode::Wide4), scalar);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(run_with_mode(SimdMode::Avx2), scalar);
}

// ---------------------------------------------------------------------------
// P1-1 & P1-2: Approaching wall zero-pen, thin-wall recovery, 40 interleaved hits
// ---------------------------------------------------------------------------

#[test]
fn p1_1_head_on_approaching_kinematic_wall_zero_post_step_penetration() {
    let mut world = World3d::new();
    floor(&mut world);
    let wall = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(-0.55, 1.0, 0.0)))
        .unwrap();
    world
        .attach_shape(wall, ShapeDesc3d::new(cuboid(Vec3::new(0.2, 1.0, 4.0))))
        .unwrap();
    world.set_body_linear_velocity(wall, Vec3::X * 1.0).unwrap();
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.82, 0.0)).unwrap();
    let mut commands = CommandBuffer3d::default();
    step_char(&mut player, &world, DT, Vec3::X * -3.0, &mut commands);
    world.step(DT).unwrap();
    let wall_right = world.body_transform(wall).unwrap().p.x + 0.2;
    let char_left = player.position().x - 0.30;
    assert!(
        char_left >= wall_right - 0.002,
        "post-step penetration with approaching wall: char_left={char_left}, wall_right={wall_right}"
    );
}

#[test]
fn p1_2_deep_overlap_thin_wall_recovery_and_40_interleaved_hits() {
    let mut world = World3d::new();
    floor(&mut world);
    slab(
        &mut world,
        Vec3::new(-0.10, 1.0, 0.0),
        Vec3::new(0.10, 1.0, 4.0),
    );
    slab(
        &mut world,
        Vec3::new(0.66, 1.0, 0.0),
        Vec3::new(0.02, 1.0, 4.0),
    );
    world.sync_queries().unwrap();

    let settings = CharacterSettings3d {
        predictive_contact_distance: 0.0,
        penetration_recovery_speed: 1.0,
        ..Default::default()
    };
    let mut player = CharacterVirtual3d::new(settings, Vec3::new(0.10, 0.82, 0.0)).unwrap();
    let mut commands = CommandBuffer3d::default();
    for tick in 0..8 {
        commands.clear(tick);
        step_char(&mut player, &world, DT, Vec3::ZERO, &mut commands);
    }
    assert!(
        player.position().x > 0.28 && player.position().x < 0.36,
        "deep overlap recovery failed or tunneled through second thin wall: x={}",
        player.position().x
    );

    let mut world2 = World3d::new();
    for _ in 0..40 {
        floor(&mut world2);
    }
    slab(
        &mut world2,
        Vec3::new(0.6, 1.0, 0.0),
        Vec3::new(0.2, 1.0, 4.0),
    );
    world2.sync_queries().unwrap();
    let mut player2 =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.82, 0.0)).unwrap();
    for tick in 0..15 {
        commands.clear(tick);
        step_char(&mut player2, &world2, DT, Vec3::X * 4.0, &mut commands);
    }
    assert!(
        player2.position().x < 0.12,
        "40 overlapping floors pushed blocking wall out of constraints: x={}",
        player2.position().x
    );
}

// ---------------------------------------------------------------------------
// P1-3: Conveyor tangent_speed + update_ground_velocity_for_step
// ---------------------------------------------------------------------------

#[test]
fn p1_3_conveyor_tangent_speed_and_step_ground_velocity() {
    let mut world = World3d::new();
    let belt = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.25, 0.0)))
        .unwrap();
    world
        .attach_shape(
            belt,
            shape_conveyor(cuboid(Vec3::new(10.0, 0.25, 10.0)), 4.0),
        )
        .unwrap();
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.82, 0.0)).unwrap();
    let mut commands = CommandBuffer3d::default();
    for tick in 0..30 {
        commands.clear(tick);
        step_char(&mut player, &world, DT, Vec3::ZERO, &mut commands);
    }
    let moved = Vec3::new(player.position().x, 0.0, player.position().z).length();
    assert!(
        abs_f32(moved - 2.0) < 0.15,
        "static conveyor tangent_speed=4.0 did not carry character ~2m in 0.5s: moved={moved}"
    );

    let mut world2 = World3d::new();
    let table = world2
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(0.0, -0.25, 0.0)))
        .unwrap();
    world2
        .attach_shape(table, ShapeDesc3d::new(cuboid(Vec3::new(4.0, 0.25, 4.0))))
        .unwrap();
    world2.sync_queries().unwrap();

    let mut p2 =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(1.5, 0.82, 0.0)).unwrap();
    p2.refresh_contacts(&world2.query_view().unwrap()).unwrap();
    assert_eq!(p2.ground_body(), Some(table));

    let target_rot = Quat::from_axis_angle(Vec3::Y, 0.3);
    world2
        .set_kinematic_target(table, Vec3::new(0.1, -0.25, 0.0), target_rot)
        .unwrap();
    world2.sync_queries().unwrap();

    p2.update_ground_velocity_for_step(&world2.query_view().unwrap(), DT)
        .unwrap();
    let queried_vel = p2.ground_velocity();

    let before_pos = p2.position();
    step_char(&mut p2, &world2, DT, Vec3::ZERO, &mut commands);
    let actual_vel = (p2.position() - before_pos) * (1.0 / DT);
    assert!(
        (queried_vel - actual_vel).length() < 1e-3,
        "update_ground_velocity_for_step mismatch: queried={queried_vel:?}, actual={actual_vel:?}"
    );
}

// ---------------------------------------------------------------------------
// P1-4: BackFaceMode::IgnoreBackFaces exits single-sided TriMesh room
// ---------------------------------------------------------------------------

#[test]
fn p1_4_back_face_mode_ignore_exits_single_sided_trimesh() {
    let verts = vec![
        Vec3::new(0.5, 0.0, -2.0),
        Vec3::new(0.5, 0.0, 2.0),
        Vec3::new(0.5, 2.0, 2.0),
        Vec3::new(0.5, 2.0, -2.0),
    ];
    let tris = vec![[0, 2, 1], [0, 3, 2]];
    let mesh = TriMesh3d::try_new(verts, tris).unwrap();

    let mut world = World3d::new();
    floor(&mut world);
    let wall = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(wall, ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())))
        .unwrap();
    world.sync_queries().unwrap();

    let mut commands = CommandBuffer3d::default();
    let ignore_cfg = CharacterSettings3d {
        back_face_mode: BackFaceMode::IgnoreBackFaces,
        ..Default::default()
    };
    let mut escapee = CharacterVirtual3d::new(ignore_cfg, Vec3::new(0.0, 0.82, 0.0)).unwrap();

    let collide_cfg = CharacterSettings3d {
        back_face_mode: BackFaceMode::CollideWithBackFaces,
        ..Default::default()
    };
    let mut trapped = CharacterVirtual3d::new(collide_cfg, Vec3::new(0.0, 0.82, 0.0)).unwrap();

    for tick in 0..30 {
        commands.clear(tick);
        step_char(&mut escapee, &world, DT, Vec3::X * 3.0, &mut commands);
        commands.clear(tick + 100);
        step_char(&mut trapped, &world, DT, Vec3::X * 3.0, &mut commands);
    }
    assert!(
        escapee.position().x > 1.0,
        "IgnoreBackFaces failed to exit back face of single-sided TriMesh: x={}",
        escapee.position().x
    );
    assert!(
        trapped.position().x < 0.25,
        "CollideWithBackFaces failed to block at back face: x={}",
        trapped.position().x
    );
}

// ---------------------------------------------------------------------------
// P1-5, P1-6, P1-7, P2-1, P2-2: Setters, Escalator, Grazing Cylinder,
// TaperedCapsule, set_shape_with_tolerance, reconcile_state_with_rotation,
// refresh_contacts, max_hits_exceeded
// ---------------------------------------------------------------------------

#[test]
fn p1_5_runtime_setters_roundtrip_through_rollback() {
    let mut world = World3d::new();
    floor(&mut world);
    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.82, 0.0)).unwrap();
    world.sync_queries().unwrap();

    player.set_up(Vec3::new(0.0, 1.0, 0.0)).unwrap();
    player.set_max_slope_angle(FRAC_PI_4 * 1.2).unwrap();
    player.set_mass(95.0).unwrap();
    player.set_max_strength(250.0).unwrap();
    player.set_shape_offset(Vec3::new(0.0, 0.05, 0.0)).unwrap();
    let plane = SupportingPlane::new(Vec3::Y, -0.35);
    player.set_supporting_volume(Some(plane)).unwrap();
    let rot = Quat::from_axis_angle(Vec3::Y, 0.7);
    player.set_rotation(rot).unwrap();

    let mut snap = World3dSnapshot::default();
    world.capture_snapshot(&mut snap);
    let mut checkpoint = Vec::new();
    player.capture_state(&mut checkpoint);

    player.set_mass(40.0).unwrap();
    player.set_max_strength(10.0).unwrap();
    player.set_supporting_volume(None).unwrap();
    player.set_rotation(Quat::IDENTITY).unwrap();

    world.restore_snapshot(&snap).unwrap();
    player.restore_state(&checkpoint).unwrap();
    assert_eq!(player.mass(), 95.0);
    assert_eq!(player.max_strength(), 250.0);
    assert_eq!(player.shape_offset(), Vec3::new(0.0, 0.05, 0.0));
    assert_eq!(player.supporting_volume(), Some(plane));
    assert!((player.rotation().rotate(Vec3::X) - rot.rotate(Vec3::X)).length() < 1e-5);
}

#[test]
fn p1_6_descending_escalator_snap_and_glancing_cylinder() {
    let mut world = World3d::new();
    slab(
        &mut world,
        Vec3::new(-1.0, -0.25, 0.0),
        Vec3::new(1.0, 0.25, 4.0),
    );
    let escalator = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(1.5, -0.32, 0.0)))
        .unwrap();
    world
        .attach_shape(
            escalator,
            ShapeDesc3d::new(cuboid(Vec3::new(1.5, 0.25, 4.0))),
        )
        .unwrap();
    world
        .set_body_linear_velocity(escalator, Vec3::new(0.0, -4.0, 0.0))
        .unwrap();
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-0.01, 0.82, 0.0))
            .unwrap();
    let mut commands = CommandBuffer3d::default();
    for tick in 0..10 {
        commands.clear(tick);
        step_char(&mut player, &world, DT, Vec3::X * 3.0, &mut commands);
        world.step(DT).unwrap();
        world.sync_queries().unwrap();
    }
    assert_eq!(
        player.ground_state(),
        GroundState3d::OnGround,
        "failed to snap onto -4 Y descending escalator"
    );
    assert_eq!(player.ground_body(), Some(escalator));

    let mut world2 = World3d::new();
    floor(&mut world2);
    let pillar = world2
        .create_body(BodyDesc3d::static_at(Vec3::new(0.5, 1.0, 0.785)))
        .unwrap();
    world2
        .attach_shape(
            pillar,
            ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(1.0, 0.5).unwrap())),
        )
        .unwrap();
    world2.sync_queries().unwrap();

    let mut grazer = CharacterVirtual3d::new(
        CharacterSettings3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap())),
        Vec3::new(-0.4, 0.32, 0.0),
    )
    .unwrap();
    commands.clear(2);
    grazer.set_relative_velocity(Vec3::X * 12.0).unwrap();
    grazer
        .update(DT, GRAVITY, &world2.query_view().unwrap(), &mut commands)
        .unwrap();
    world2.step(DT).unwrap();
    world2.sync_queries().unwrap();
    assert!(
        grazer.position().x > -0.25,
        "glancing cylinder pullback created invisible force-field: x={}",
        grazer.position().x
    );
}

#[test]
fn p1_7_shape_tolerance_reconcile_rotation_and_refresh_contacts() {
    let mut world = World3d::new();
    floor(&mut world);
    slab(
        &mut world,
        Vec3::new(0.0, 1.70, 0.0),
        Vec3::new(4.0, 0.10, 4.0),
    );
    world.sync_queries().unwrap();
    let view = world.query_view().unwrap();

    let crouch_shape = Shape3d::Capsule(Capsule3d::try_vertical(0.2, 0.3).unwrap());
    let mut player = CharacterVirtual3d::new(
        CharacterSettings3d::new(crouch_shape),
        Vec3::new(0.0, 0.52, 0.0),
    )
    .unwrap();
    let stand = player
        .register_shape(Shape3d::Capsule(Capsule3d::try_vertical(0.5, 0.3).unwrap()))
        .unwrap();
    player.refresh_contacts(&view).unwrap();
    assert_eq!(player.ground_state(), GroundState3d::OnGround);

    assert!(
        !player
            .set_shape_with_tolerance(stand, 0.0, None, &view)
            .unwrap()
    );
    assert!(
        player
            .set_shape_with_tolerance(stand, 0.03, None, &view)
            .unwrap()
    );

    player.set_position(Vec3::new(5.0, 0.82, 0.0)).unwrap();
    assert_eq!(player.ground_state(), GroundState3d::InAir);
    player.refresh_contacts(&view).unwrap();
    assert_eq!(player.ground_state(), GroundState3d::OnGround);

    let policy = ReconcilePolicy {
        position_snap_threshold: 0.5,
        rotation_snap_threshold: 0.5,
        ..Default::default()
    };
    let target_yaw = Quat::from_axis_angle(Vec3::Y, 0.2);
    let outcome = player
        .reconcile_state_with_rotation(Vec3::new(5.05, 0.82, 0.0), target_yaw, Vec3::ZERO, policy)
        .unwrap();
    assert_eq!(outcome, ReconcileOutcome::SoftReconciled);
    assert_eq!(player.ground_state(), GroundState3d::OnGround);
    assert!((player.rotation().rotate(Vec3::X) - target_yaw.rotate(Vec3::X)).length() < 1e-4);

    let big_yaw = Quat::from_axis_angle(Vec3::Y, 2.5);
    let outcome2 = player
        .reconcile_state_with_rotation(Vec3::new(5.05, 0.82, 0.0), big_yaw, Vec3::ZERO, policy)
        .unwrap();
    assert_eq!(outcome2, ReconcileOutcome::Teleported);
    assert_eq!(player.ground_state(), GroundState3d::InAir);
    assert!((player.rotation().rotate(Vec3::X) - big_yaw.rotate(Vec3::X)).length() < 1e-4);
}

#[test]
fn p2_1_tapered_capsule_and_p2_2_max_hits_exceeded() {
    let mut world = World3d::new();
    let f = floor(&mut world);
    world.sync_queries().unwrap();

    let tapered = Shape3d::TaperedCapsule(
        TaperedCapsule3d::try_new(
            Vec3::new(0.0, -0.4, 0.0),
            Vec3::new(0.0, 0.4, 0.0),
            0.25,
            0.35,
        )
        .unwrap(),
    );
    let mut player =
        CharacterVirtual3d::new(CharacterSettings3d::new(tapered), Vec3::new(0.0, 0.67, 0.0))
            .unwrap();
    let mut commands = CommandBuffer3d::default();
    step_char(&mut player, &world, DT, Vec3::X * 2.0, &mut commands);
    assert_eq!(player.ground_body(), Some(f));
    assert!(!player.max_hits_exceeded());
    let mut bytes = Vec::new();
    player.capture_state(&mut bytes);
    player.restore_state(&bytes).unwrap();
    assert_eq!(player.ground_body(), Some(f));

    let mut world2 = World3d::new();
    for i in 0..12 {
        let a = (i as f32) * (2.0 * PI / 12.0);
        let (sa, ca) = sin_cos(a);
        let b = world2
            .create_body(static_rot(
                Vec3::new(ca * 0.45, 0.82, sa * 0.45),
                Quat::from_axis_angle(Vec3::Y, -a),
            ))
            .unwrap();
        world2
            .attach_shape(b, ShapeDesc3d::new(cuboid(Vec3::new(0.15, 0.5, 0.08))))
            .unwrap();
    }
    world2.sync_queries().unwrap();
    let s2 = CharacterSettings3d {
        max_num_hits: 4,
        ..Default::default()
    };
    let mut crowded = CharacterVirtual3d::new(s2, Vec3::new(0.0, 0.82, 0.0)).unwrap();
    crowded
        .refresh_contacts(&world2.query_view().unwrap())
        .unwrap();
    assert!(
        crowded.max_hits_exceeded(),
        "expected max_hits_exceeded() == true when 12 distinct normals exceed max_num_hits = 4"
    );
}

#[test]
fn manual_update_walk_stairs_stick_to_floor_climbs_four_steps() {
    let mut world = World3d::new();
    floor(&mut world);
    let mut stairs = Vec::new();
    for j in 0..4 {
        let h = 0.125 * (j + 1) as f32;
        let b = world
            .create_body(BodyDesc3d::static_at(Vec3::new(j as f32 + 0.5, h, 0.0)))
            .unwrap();
        world
            .attach_shape(b, ShapeDesc3d::new(cuboid(Vec3::new(0.5, h, 4.0))))
            .unwrap();
        stairs.push(b);
    }

    let start = Vec3::new(-0.75, 0.82, 0.0);
    let mut player = CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap();
    let mut commands = CommandBuffer3d::default();
    let mut max_climb = 0.0_f32;
    for _ in 0..90 {
        commands.clear(world.step_index());
        let query = world.sync_queries().unwrap();
        player.set_relative_velocity(Vec3::X * 2.0).unwrap();
        let x0 = player.position().x;
        player
            .update(DT, -Vec3::Y * 9.81, &query, &mut commands)
            .unwrap();
        let remaining = 2.0 * DT - (player.position().x - x0);
        if remaining > 1e-4 {
            player.walk_stairs(Vec3::X * remaining, &query).unwrap();
        }
        player.stick_to_floor(&query).unwrap();
        world
            .apply_batch_ordered(std::slice::from_mut(&mut commands))
            .unwrap();
        world.step(DT).unwrap();
        if player.ground_body().is_some_and(|id| stairs.contains(&id)) && player.position().x > 1.0
        {
            max_climb = baryx_foundation::math::max_f32(max_climb, player.position().y - start.y);
        }
    }
    assert!(
        max_climb > 0.45,
        "manual update + walk_stairs + stick_to_floor must climb past step 2 without false InAir lip drop: max_climb={max_climb}"
    );
}

#[test]
fn stick_to_floor_drops_off_sharp_box_ledge_dead_zone_3d() {
    // 3D sibling of the sharp-ledge dead-zone regression: walking a box character off a 0.24 m
    // step must snap down to the lower floor even when exit clearance falls inside
    // `[padding * sin(max_slope), padding]`.
    let mut world = World3d::new();
    let floor = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.25, 0.0)))
        .unwrap();
    world
        .attach_shape(floor, ShapeDesc3d::new(cuboid(Vec3::new(20.0, 0.25, 4.0))))
        .unwrap();
    let step = world
        .create_body(BodyDesc3d::static_at(Vec3::new(6.0, 0.12, 0.0)))
        .unwrap();
    world
        .attach_shape(step, ShapeDesc3d::new(cuboid(Vec3::new(1.0, 0.12, 4.0))))
        .unwrap();
    let query = world.sync_queries().unwrap();

    for speed in [1.1_f32, 1.4, 1.75, 2.3] {
        let mut player = CharacterVirtual3d::new(
            CharacterSettings3d::new(cuboid(Vec3::new(0.24, 0.45, 0.24))),
            Vec3::new(6.5, 0.71, 0.0),
        )
        .unwrap();
        let mut commands = CommandBuffer3d::default();
        for _ in 0..90 {
            commands.clear(0);
            player
                .set_relative_velocity(Vec3::new(speed, 0.0, 0.0))
                .unwrap();
            player
                .extended_update(
                    DT,
                    -Vec3::Y * 9.81,
                    UpdateSettings::default(),
                    &query,
                    &mut commands,
                )
                .unwrap();
        }
        assert_eq!(
            player.ground_state(),
            GroundState3d::OnGround,
            "3D box character at speed={speed} stayed airborne after walking off sharp ledge: pos={:?}",
            player.position()
        );
        assert!(
            abs_f32(player.position().y - 0.47) < 0.01,
            "3D box character at speed={speed} did not snap to lower floor: pos={:?}",
            player.position()
        );
    }
}
