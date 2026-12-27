#![forbid(unsafe_code)]

use baryx_2d::{
    foundation::{
        hash::CanonicalHasher,
        math::{Rot2, Vec2, abs_f32, cos, sin, sin_cos},
    },
    geom::{Box2d, Capsule2d, Circle2d, Shape2d},
    *,
};
use baryx_character::{
    CharacterContact2d, CharacterContactListener, CharacterContactSettings, CharacterSettings2d,
    CharacterVirtual2d, DefaultContactListener, GroundState2d, OneWaySurfaces2d, SupportingPlane,
    UpdateSettings,
};
use std::f32::consts::{FRAC_PI_4, PI};
use std::slice;

const DT: f32 = 1.0 / 60.0;
const GRAVITY: Vec2 = Vec2::new(0.0, -9.81);

fn rect(half: Vec2) -> Shape2d {
    Shape2d::Box(Box2d::try_new(half).unwrap())
}

fn static_rot(pos: Vec2, rotation: Rot2) -> BodyDesc2d {
    let mut desc = BodyDesc2d::static_at(pos);
    desc.rotation = rotation;
    desc
}

fn shape_with_density(shape: Shape2d, density: f32) -> ShapeDesc2d {
    let mut desc = ShapeDesc2d::new(shape);
    desc.density = density;
    desc
}

fn shape_sensor(shape: Shape2d) -> ShapeDesc2d {
    let mut desc = ShapeDesc2d::new(shape);
    desc.is_sensor = true;
    desc
}

fn shape_conveyor(shape: Shape2d, tangent_speed: f32) -> ShapeDesc2d {
    let mut desc = ShapeDesc2d::new(shape);
    desc.tangent_speed = tangent_speed;
    desc
}

fn slab(world: &mut World2d, pos: Vec2, half: Vec2) -> BodyId {
    let body = world.create_body(BodyDesc2d::static_at(pos)).unwrap();
    world
        .attach_shape(body, ShapeDesc2d::new(rect(half)))
        .unwrap();
    body
}

fn floor(world: &mut World2d) -> BodyId {
    slab(world, Vec2::new(0.0, -0.25), Vec2::new(20.0, 0.25))
}

fn step_char(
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
fn p0_1_fast_rising_elevator_deep_penetration_keeps_on_ground_2d() {
    let mut world = World2d::new();
    let elevator = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(0.0, -0.25)))
        .unwrap();
    world
        .attach_shape(elevator, ShapeDesc2d::new(rect(Vec2::new(4.0, 0.25))))
        .unwrap();
    world.sync_queries().unwrap();

    let settings = CharacterSettings2d {
        penetration_recovery_speed: 0.25,
        ..Default::default()
    };
    let mut player = CharacterVirtual2d::new(settings, Vec2::new(0.0, 0.74)).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    let mut prev_y = player.position().y;

    for tick in 0..30 {
        let next_elev_y = -0.25 + (tick as f32 + 1.0) * 0.05;
        world
            .set_kinematic_target(elevator, Vec2::new(0.0, next_elev_y), Rot2::IDENTITY)
            .unwrap();
        world.sync_queries().unwrap();
        commands.clear(0);
        step_char(&mut player, &world, DT, Vec2::ZERO, &mut commands);
        assert_eq!(
            player.ground_state(),
            GroundState2d::OnGround,
            "tick {tick}: dropped OnGround during deep penetration"
        );
        assert_eq!(player.ground_body(), Some(elevator));
        assert!(player.position().y > prev_y);
        prev_y = player.position().y;
        world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
}

// ---------------------------------------------------------------------------
// P0-2: Corridor crush lateral escape, thin slab depenetration, curved wall
// ---------------------------------------------------------------------------

#[test]
fn p0_2_corridor_crush_thin_slab_and_curved_wall_2d() {
    let mut world = World2d::new();
    slab(&mut world, Vec2::new(-0.52, 0.0), Vec2::new(0.2, 6.0));
    let piston = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(0.52, 0.0)))
        .unwrap();
    world
        .attach_shape(piston, ShapeDesc2d::new(rect(Vec2::new(0.2, 6.0))))
        .unwrap();
    world
        .set_body_velocity(piston, Vec2::new(-1.5, 0.0), 0.0)
        .unwrap();
    world.sync_queries().unwrap();

    let mut topdown = CharacterVirtual2d::new(
        CharacterSettings2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap()))
            .with_up(Vec2::ZERO)
            .unwrap(),
        Vec2::ZERO,
    )
    .unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    for _ in 0..10 {
        commands.clear(0);
        topdown.set_relative_velocity(Vec2::new(0.0, 3.0)).unwrap();
        topdown
            .update(DT, Vec2::ZERO, &world.query_view().unwrap(), &mut commands)
            .unwrap();
    }
    assert!(
        topdown.position().y > 0.35,
        "2D corridor crush froze lateral escape: y={}",
        topdown.position().y
    );

    let mut world2 = World2d::new();
    floor(&mut world2);
    slab(&mut world2, Vec2::new(0.0, 1.0), Vec2::new(0.025, 1.0));
    world2.sync_queries().unwrap();
    let mut player2 =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.05, 0.82)).unwrap();
    for _ in 0..20 {
        commands.clear(0);
        step_char(&mut player2, &world2, DT, Vec2::ZERO, &mut commands);
    }
    assert!(abs_f32(player2.position().x) > 0.30);

    let mut world3 = World2d::new();
    let radius = 12.0_f32;
    for i in 0..90 {
        let a0 = (i as f32) * (PI / 180.0);
        let a1 = ((i + 1) as f32) * (PI / 180.0);
        let mid = 0.5 * (a0 + a1);
        let (sm, cm) = sin_cos(mid);
        let chord = radius * (a1 - a0);
        let body = world3
            .create_body(static_rot(
                Vec2::new(radius * cm, radius * sm),
                Rot2::from_radians(mid),
            ))
            .unwrap();
        world3
            .attach_shape(body, ShapeDesc2d::new(rect(Vec2::new(0.15, chord * 0.55))))
            .unwrap();
    }
    world3.sync_queries().unwrap();
    let r_char = radius - 0.15 - 0.32;
    let start_a = 3.0_f32 * (PI / 180.0);
    let (sa, ca) = sin_cos(start_a);
    let mut slider = CharacterVirtual2d::new(
        CharacterSettings2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap()))
            .with_up(Vec2::ZERO)
            .unwrap(),
        Vec2::new(r_char * ca, r_char * sa),
    )
    .unwrap();
    let mut min_step = f32::MAX;
    for _ in 0..60 {
        let p = slider.position();
        let radial = p.normalize_or_zero();
        let tangent = Vec2::new(-radial.y, radial.x);
        let wish = tangent * 5.0 + radial * 2.0;
        let before = slider.position();
        commands.clear(0);
        slider.set_relative_velocity(wish).unwrap();
        slider
            .update(DT, Vec2::ZERO, &world3.query_view().unwrap(), &mut commands)
            .unwrap();
        let d = (slider.position() - before).length();
        if d < min_step {
            min_step = d;
        }
    }
    assert!(
        min_step > 0.04,
        "2D dead-stop on 360-segment curved wall: min_step={min_step}"
    );
}

// ---------------------------------------------------------------------------
// P0-3: Standing on an awake dynamic crate has zero sinking jitter & sleeps
// ---------------------------------------------------------------------------

#[test]
fn p0_3_standing_on_awake_dynamic_crate_zero_jitter_and_sleeps_2d() {
    let mut world = World2d::new();
    floor(&mut world);
    let crate_body = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
        .unwrap();
    world
        .attach_shape(
            crate_body,
            shape_with_density(rect(Vec2::new(0.8, 0.5)), 50.0),
        )
        .unwrap();
    world.sync_queries().unwrap();
    for _ in 0..2 {
        world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    assert!(world.is_body_awake(crate_body).unwrap());

    let mut player =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 1.82)).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    let mut min_y = f32::MAX;
    let mut max_y = f32::MIN;
    let mut slept = false;

    for tick in 0..180 {
        world.sync_queries().unwrap();
        commands.clear(0);
        step_char(&mut player, &world, DT, Vec2::ZERO, &mut commands);
        world
            .apply_batch_ordered(std::slice::from_mut(&mut commands))
            .unwrap();
        world.step_with_scheduler(DT, &InlineScheduler).unwrap();

        assert_eq!(player.ground_state(), GroundState2d::OnGround);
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
        "2D dynamic crate jitter: min_y={min_y}, max_y={max_y}"
    );
    // ImpulseAtPoint wakes the receiving body. Allow sleep once the load is removed,
    // then ensure a stationary rider does not wake the sleeping support.
    for _ in 0..180 {
        if slept {
            break;
        }
        world.step_with_scheduler(DT, &InlineScheduler).unwrap();
        slept = world.is_body_awake(crate_body) == Some(false);
    }
    assert!(slept, "crate never slept after unloading");
    world.sync_queries().unwrap();
    commands.clear(0);
    step_char(&mut player, &world, DT, Vec2::ZERO, &mut commands);
    world
        .apply_batch_ordered(std::slice::from_mut(&mut commands))
        .unwrap();
    assert_eq!(player.ground_body(), Some(crate_body));
    assert_eq!(world.is_body_awake(crate_body), Some(false));
}

// ---------------------------------------------------------------------------
// P0-4, P0-5, P0-6, P1-8: Steep slope, stairs (curb/240Hz/flat), V-groove,
// SupportingVolume
// ---------------------------------------------------------------------------

#[test]
fn p0_4_steep_slope_and_p0_6_v_groove_and_supporting_volume_2d() {
    let mut world = World2d::new();
    let angle = 60.0_f32.to_radians();
    let ramp = world
        .create_body(static_rot(Vec2::ZERO, Rot2::from_radians(angle)))
        .unwrap();
    world
        .attach_shape(ramp, ShapeDesc2d::new(rect(Vec2::new(6.0, 0.25))))
        .unwrap();
    world.sync_queries().unwrap();

    let n = Vec2::new(-sin(angle), cos(angle));
    let mut player = CharacterVirtual2d::new(CharacterSettings2d::default(), n * 1.16).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    let mut slid = false;
    for _ in 0..10 {
        commands.clear(0);
        player.set_relative_velocity(Vec2::new(5.0, -2.0)).unwrap();
        player
            .update(DT, GRAVITY, &world.query_view().unwrap(), &mut commands)
            .unwrap();
        if player.ground_state() == GroundState2d::OnSteepGround {
            assert!(player.linear_velocity().y < -0.5);
            slid = true;
        }
    }
    assert!(slid);

    let mut world2 = World2d::new();
    let n_l = Vec2::new(sin(angle), cos(angle));
    let n_r = Vec2::new(-sin(angle), cos(angle));
    for (pos, rot) in [
        (-n_l * 0.25, Rot2::from_radians(-angle)),
        (-n_r * 0.25, Rot2::from_radians(angle)),
    ] {
        let wall = world2.create_body(static_rot(pos, rot)).unwrap();
        world2
            .attach_shape(wall, ShapeDesc2d::new(rect(Vec2::new(4.0, 0.25))))
            .unwrap();
    }
    world2.sync_queries().unwrap();
    let mut ball = CharacterVirtual2d::new(
        CharacterSettings2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
        Vec2::new(0.0, 0.72),
    )
    .unwrap();
    for _ in 0..40 {
        commands.clear(0);
        ball.extended_update(
            DT,
            GRAVITY,
            UpdateSettings::default(),
            &world2.query_view().unwrap(),
            &mut commands,
        )
        .unwrap();
    }
    assert_eq!(ball.ground_state(), GroundState2d::OnGround);

    let mut world3 = World2d::new();
    let shelf = world3
        .create_body(static_rot(
            Vec2::new(0.32, 1.55),
            Rot2::from_radians(20.0_f32.to_radians()),
        ))
        .unwrap();
    world3
        .attach_shape(shelf, ShapeDesc2d::new(rect(Vec2::new(0.12, 0.05))))
        .unwrap();
    world3.sync_queries().unwrap();
    let mut jumper =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 1.0)).unwrap();
    jumper
        .refresh_contacts(&world3.query_view().unwrap())
        .unwrap();
    assert_ne!(jumper.ground_state(), GroundState2d::OnGround);
}

#[test]
fn p0_5_narrow_curb_240hz_and_p1_8_flat_floor_stairs_2d() {
    let mut world = World2d::new();
    floor(&mut world);
    let curb = slab(&mut world, Vec2::new(0.06, 0.09), Vec2::new(0.06, 0.09));
    slab(&mut world, Vec2::new(0.50, 1.0), Vec2::new(0.38, 1.0));
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(-0.5, 0.82)).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    for _ in 0..40 {
        commands.clear(0);
        step_char(&mut player, &world, DT, Vec2::X * 2.0, &mut commands);
    }
    assert_eq!(
        player.ground_body(),
        Some(curb),
        "pos={:?} ground={:?} contacts={:?}",
        player.position(),
        player.ground_state(),
        player.active_contacts()
    );

    let mut world2 = World2d::new();
    floor(&mut world2);
    let step2 = slab(&mut world2, Vec2::new(1.0, 0.1), Vec2::new(1.0, 0.1));
    world2.sync_queries().unwrap();
    let mut fast =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(-0.6, 0.82)).unwrap();
    for _ in 0..160 {
        commands.clear(0);
        step_char(
            &mut fast,
            &world2,
            1.0 / 240.0,
            Vec2::X * 2.0,
            &mut commands,
        );
    }
    assert_eq!(fast.ground_body(), Some(step2));
    assert!(fast.position().y > 1.00 && fast.position().x > 0.3);

    let mut world3 = World2d::new();
    floor(&mut world3);
    world3.sync_queries().unwrap();
    let mut flat =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.82)).unwrap();
    step_char(&mut flat, &world3, DT, Vec2::X, &mut commands);
    assert!(!flat.can_walk_stairs(Vec2::X));
    assert!(
        !flat
            .walk_stairs(Vec2::X * 0.1, &world3.query_view().unwrap())
            .unwrap()
    );
}

// ---------------------------------------------------------------------------
// P0-7: Peers + Full 2D InnerBody parity (CommandBuffer2d)
// ---------------------------------------------------------------------------

#[test]
fn p0_7_peers_and_inner_body_2d_parity() {
    let mut world = World2d::new();
    floor(&mut world);
    let bystander = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.75, 0.3)))
        .unwrap();
    world
        .attach_shape(bystander, ShapeDesc2d::new(rect(Vec2::splat(0.3))))
        .unwrap();
    let proxy = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(0.0, 0.82)))
        .unwrap();
    let stand = CharacterSettings2d::default().shape;
    let proxy_shape = world.attach_shape(proxy, ShapeDesc2d::new(stand)).unwrap();
    world.sync_queries().unwrap();

    let mut alice = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(-1.0, 0.82))
        .unwrap()
        .with_peer_id(1);
    let bob = CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.82))
        .unwrap()
        .with_peer_id(2);
    let mut cbuf = CommandBuffer2d::default();
    let mut listener = DefaultContactListener;
    let peers = [bob.as_peer(2)];
    for tick in 0..45 {
        cbuf.clear(tick);
        alice.set_relative_velocity(Vec2::X * 3.0).unwrap();
        alice
            .extended_update_with(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &peers,
                &mut listener,
                &mut cbuf,
            )
            .unwrap();
    }
    assert!(alice.has_collided_with_peer(2));
    assert!((alice.position() - bob.position()).length() >= 0.615);

    let s = CharacterSettings2d {
        enable_inner_body: Some(proxy),
        enable_inner_body_shape: Some(proxy_shape),
        ..Default::default()
    };
    let mut p = CharacterVirtual2d::new(s, Vec2::new(0.0, 0.82)).unwrap();
    let crouch = p
        .register_shape(Shape2d::Capsule(Capsule2d::try_vertical(0.2, 0.3).unwrap()))
        .unwrap();
    cbuf.clear(100);
    p.set_position(Vec2::new(100.0, 0.82)).unwrap();
    p.sync_inner_body(&world.query_view().unwrap(), &mut cbuf)
        .unwrap();
    world
        .apply_batch_ordered(slice::from_mut(&mut cbuf))
        .unwrap();
    world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert!(abs_f32(world.body_velocity(bystander).unwrap().0.x) < 1e-4);
    assert!(abs_f32(world.body_transform(proxy).unwrap().p.x - 100.0) < 1e-4);

    world.sync_queries().unwrap();
    let mut char_buf = baryx_2d::CommandBuffer2d::default();
    assert!(
        p.set_shape_with_commands(
            crouch,
            0.0,
            None,
            &world.query_view().unwrap(),
            &mut char_buf
        )
        .unwrap()
    );
    world
        .apply_batch_ordered(std::slice::from_mut(&mut char_buf))
        .unwrap();
    world.sync_queries().unwrap();
    let updated = world.query_view().unwrap().shape(proxy_shape).unwrap();
    assert!(
        matches!(updated.shape, Shape2d::Capsule(c) if abs_f32((c.b.y - c.a.y) * 0.5 - 0.2) < 1e-5)
    );
}

// ---------------------------------------------------------------------------
// P0-8: 2D seesaw weight impulse, hinged flap ImpulseAtPoint, fair budget
// ---------------------------------------------------------------------------

#[test]
fn p0_8_seesaw_weight_hinged_flap_and_fair_budget_2d() {
    let mut world = World2d::new();
    let anchor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 1.0)))
        .unwrap();
    let plank = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 1.0)))
        .unwrap();
    world
        .attach_shape(plank, shape_with_density(rect(Vec2::new(2.0, 0.1)), 10.0))
        .unwrap();
    world
        .create_joint(JointDesc2d::revolute(anchor, plank, Vec2::ZERO, Vec2::ZERO))
        .unwrap();
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(1.4, 1.92)).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    for _ in 0..20 {
        world.sync_queries().unwrap();
        commands.clear(0);
        step_char(&mut player, &world, DT, Vec2::ZERO, &mut commands);
        world
            .apply_batch_ordered(std::slice::from_mut(&mut commands))
            .unwrap();
        world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    assert!(
        world.body_velocity(plank).unwrap().1 < -0.1,
        "2D seesaw did not tip under character weight: w={}",
        world.body_velocity(plank).unwrap().1
    );

    let mut world2 = World2d::new();
    let post = world2
        .create_body(BodyDesc2d::static_at(Vec2::new(0.6, -0.8)))
        .unwrap();
    let door = world2
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.6, 0.0)))
        .unwrap();
    world2
        .attach_shape(door, shape_with_density(rect(Vec2::new(0.08, 0.8)), 5.0))
        .unwrap();
    world2
        .create_joint(JointDesc2d::revolute(
            post,
            door,
            Vec2::ZERO,
            Vec2::new(0.0, -0.8),
        ))
        .unwrap();
    world2.sync_queries().unwrap();

    let mut pusher = CharacterVirtual2d::new(
        CharacterSettings2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap()))
            .with_up(Vec2::ZERO)
            .unwrap(),
        Vec2::new(0.0, 0.55),
    )
    .unwrap();
    for _ in 0..15 {
        world2.sync_queries().unwrap();
        commands.clear(0);
        pusher.set_relative_velocity(Vec2::X * 3.0).unwrap();
        pusher
            .update(DT, Vec2::ZERO, &world2.query_view().unwrap(), &mut commands)
            .unwrap();
        world2
            .apply_batch_ordered(std::slice::from_mut(&mut commands))
            .unwrap();
        world2.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    assert!(abs_f32(world2.body_velocity(door).unwrap().1) > 0.2);

    let mut world3 = World2d::new();
    let box_a = world3
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.56, -0.26)))
        .unwrap();
    let box_b = world3
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.56, 0.26)))
        .unwrap();
    for b in [box_a, box_b] {
        world3
            .attach_shape(b, ShapeDesc2d::new(rect(Vec2::new(0.25, 0.25))))
            .unwrap();
    }
    world3.sync_queries().unwrap();
    let mut s3 = CharacterSettings2d::new(rect(Vec2::new(0.3, 0.5)))
        .with_up(Vec2::ZERO)
        .unwrap();
    s3.max_strength = 40.0;
    let mut wide = CharacterVirtual2d::new(s3, Vec2::ZERO).unwrap();
    commands.clear(0);
    wide.set_relative_velocity(Vec2::X * 5.0).unwrap();
    wide.update(DT, Vec2::ZERO, &world3.query_view().unwrap(), &mut commands)
        .unwrap();
    world3
        .apply_batch_ordered(std::slice::from_mut(&mut commands))
        .unwrap();
    let va = world3.body_velocity(box_a).unwrap().0.x;
    let vb = world3.body_velocity(box_b).unwrap().0.x;
    assert!(va > 0.01 && vb > 0.01 && abs_f32(va - vb) < 1e-4);
}

// ---------------------------------------------------------------------------
// P0-9, P0-10, CPR-P1-11, CPR-P1-12: Belt transition, Sensors + Listener,
// Self-exclusion before welding, Rollback ActiveContacts + BARYXWLD + SIMD
// ---------------------------------------------------------------------------

struct CustomListener2d {
    pass_body: BodyId,
    no_push_body: BodyId,
    conveyor_body: BodyId,
}

impl CharacterContactListener<Vec2, Vec2> for CustomListener2d {
    fn validate(&mut self, contact: &CharacterContact2d) -> bool {
        contact.body != self.pass_body
    }

    fn adjust_body_velocity(&mut self, contact: &CharacterContact2d, velocity: &mut Vec2) {
        if contact.body == self.conveyor_body {
            *velocity += Vec2::X * 2.0;
        }
    }

    fn contact_settings(&mut self, contact: &CharacterContact2d) -> CharacterContactSettings {
        CharacterContactSettings {
            can_push_character: true,
            can_receive_impulses: contact.body != self.no_push_body,
        }
    }
}

#[test]
fn p0_9_and_p0_10_belt_transition_tiny_hop_sensors_and_listener_2d() {
    let mut world = World2d::new();
    slab(&mut world, Vec2::new(-2.0, -0.25), Vec2::new(2.0, 0.25));
    let belt = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(2.0, -0.25)))
        .unwrap();
    world
        .attach_shape(belt, ShapeDesc2d::new(rect(Vec2::new(2.0, 0.25))))
        .unwrap();
    world.set_body_velocity(belt, Vec2::X * 5.0, 0.0).unwrap();
    world.sync_queries().unwrap();

    let mut player =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(-0.02, 0.82)).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    player
        .refresh_contacts(&world.query_view().unwrap())
        .unwrap();
    step_char(&mut player, &world, DT, Vec2::X * 2.0, &mut commands);
    assert_eq!(player.ground_body(), Some(belt));
    assert!(player.linear_velocity().x < 3.0);

    let mut world2 = World2d::new();
    floor(&mut world2);
    world2.sync_queries().unwrap();
    let mut hop =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.82)).unwrap();
    step_char(&mut hop, &world2, DT, Vec2::ZERO, &mut commands);
    hop.set_relative_velocity(Vec2::new(0.0, 0.05)).unwrap();
    hop.extended_update(
        DT,
        GRAVITY,
        UpdateSettings::default(),
        &world2.query_view().unwrap(),
        &mut commands,
    )
    .unwrap();
    assert_eq!(hop.ground_state(), GroundState2d::OnGround);

    let mut world3 = World2d::new();
    let ground = floor(&mut world3);
    let sensor = world3
        .create_body(BodyDesc2d::static_at(Vec2::new(0.5, 0.8)))
        .unwrap();
    world3
        .attach_shape(sensor, shape_sensor(rect(Vec2::new(0.3, 0.8))))
        .unwrap();
    let door = slab(&mut world3, Vec2::new(1.2, 0.8), Vec2::new(0.15, 0.8));
    let heavy = world3
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(2.2, 0.3)))
        .unwrap();
    world3
        .attach_shape(heavy, ShapeDesc2d::new(rect(Vec2::splat(0.3))))
        .unwrap();
    world3.sync_queries().unwrap();

    let mut s3 = CharacterSettings2d::default();
    s3.filter.sensor_mode = SensorMode::Include;
    let mut p3 = CharacterVirtual2d::new(s3, Vec2::new(0.0, 0.82)).unwrap();
    let mut listener = CustomListener2d {
        pass_body: door,
        no_push_body: heavy,
        conveyor_body: ground,
    };
    let mut saw_sensor = false;
    for _ in 0..40 {
        commands.clear(0);
        p3.set_relative_velocity(Vec2::X * 2.0).unwrap();
        p3.extended_update_with(
            DT,
            GRAVITY,
            UpdateSettings::default(),
            &world3.query_view().unwrap(),
            &[],
            &mut listener,
            &mut commands,
        )
        .unwrap();
        if p3
            .active_contacts()
            .iter()
            .any(|c| c.body == sensor && c.is_sensor)
        {
            saw_sensor = true;
        }
        world3
            .apply_batch_ordered(std::slice::from_mut(&mut commands))
            .unwrap();
    }
    assert!(saw_sensor);
    assert!(p3.position().x > 1.5);
    assert_eq!(world3.body_velocity(heavy).unwrap().0.x, 0.0);
}

#[test]
fn cpr_p1_11_excluded_platform_does_not_weld_adjacent_edge_2d() {
    let mut world = World2d::new();
    let platform_a = slab(&mut world, Vec2::new(-1.0, -0.25), Vec2::new(1.0, 0.25));
    let platform_b = slab(&mut world, Vec2::new(1.0, -0.25), Vec2::new(1.0, 0.25));
    let proxy = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(-0.10, 0.25)))
        .unwrap();
    world
        .attach_shape(
            proxy,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.20).unwrap())),
        )
        .unwrap();
    world.sync_queries().unwrap();

    let mut s = CharacterSettings2d::new(Shape2d::Circle(Circle2d::try_new(0.20).unwrap()));
    s.enable_inner_body = Some(proxy);
    s.filter.excluded_bodies[0] = Some(platform_a);
    let mut player = CharacterVirtual2d::new(s, Vec2::new(-0.10, 0.15)).unwrap();
    let big = player
        .register_shape(Shape2d::Circle(Circle2d::try_new(0.30).unwrap()))
        .unwrap();
    let view = world.query_view().unwrap();
    assert!(!player.set_shape(big, &view).unwrap());

    player.set_position(Vec2::new(-0.05, 0.15)).unwrap();
    player.refresh_contacts(&view).unwrap();
    assert!(
        player
            .active_contacts()
            .iter()
            .any(|c| c.body == platform_b)
    );
    assert!(
        player
            .active_contacts()
            .iter()
            .all(|c| c.body != platform_a)
    );
}

#[test]
fn cpr_p1_12_active_contacts_rollback_binary_and_simd_parity_2d() {
    fn run(simd_mode: SimdMode) -> ([u8; 32], [u8; 32]) {
        let mut world = World2d::try_with_config(
            GRAVITY,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        floor(&mut world);
        let step = slab(&mut world, Vec2::new(1.0, 0.1), Vec2::new(1.0, 0.1));
        let sensor = world
            .create_body(BodyDesc2d::static_at(Vec2::new(-0.32, 0.8)))
            .unwrap();
        world
            .attach_shape(sensor, shape_sensor(rect(Vec2::new(0.2, 0.8))))
            .unwrap();

        let mut s = CharacterSettings2d::default();
        s.filter.sensor_mode = SensorMode::Include;
        let mut player = CharacterVirtual2d::new(s, Vec2::new(-0.31, 0.82)).unwrap();
        world.sync_queries().unwrap();

        let mut commands = baryx_2d::CommandBuffer2d::default();
        for _ in 0..3 {
            world.sync_queries().unwrap();
            commands.clear(0);
            player.set_relative_velocity(Vec2::X * 2.0).unwrap();
            player
                .extended_update(
                    DT,
                    GRAVITY,
                    UpdateSettings {
                        stick_to_floor: true,
                        walk_stairs: false,
                    },
                    &world.query_view().unwrap(),
                    &mut commands,
                )
                .unwrap();
            world
                .apply_batch_ordered(std::slice::from_mut(&mut commands))
                .unwrap();
            world.step_with_scheduler(DT, &InlineScheduler).unwrap();
        }

        assert!(player.can_walk_stairs(Vec2::X));
        assert!(player.active_contacts().iter().any(|c| c.body == step));
        assert!(
            player
                .active_contacts()
                .iter()
                .any(|c| c.body == sensor && c.is_sensor)
        );
        let saved = player.active_contacts().to_vec();
        let mut snap = World2dSnapshot::default();
        world.capture_snapshot(&mut snap);
        let mut checkpoint = Vec::new();
        player.capture_state(&mut checkpoint);
        let mut binary = Vec::new();
        world.encode_binary_state(&mut binary).unwrap();
        let digest_a = world.canonical_digest(DigestMode::ExactInternal).unwrap();

        for _ in 0..20 {
            world.sync_queries().unwrap();
            commands.clear(0);
            step_char(&mut player, &world, DT, -Vec2::X * 3.0, &mut commands);
            world.step_with_scheduler(DT, &InlineScheduler).unwrap();
        }
        assert!(!player.can_walk_stairs(Vec2::X));

        world.restore_snapshot(&snap).unwrap();
        player.restore_state(&checkpoint).unwrap();
        assert!(player.can_walk_stairs(Vec2::X));
        assert_eq!(player.active_contacts(), saved.as_slice());
        assert_eq!(
            world.canonical_digest(DigestMode::ExactInternal).unwrap(),
            digest_a
        );

        let mut fresh = World2d::try_with_config(
            GRAVITY,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let mut fs = CharacterSettings2d::default();
        fs.filter.sensor_mode = SensorMode::Include;
        let mut fresh_player = CharacterVirtual2d::new(fs, Vec2::ZERO).unwrap();
        fresh.decode_binary_state(&binary).unwrap();
        fresh_player.restore_state(&checkpoint).unwrap();
        assert!(fresh_player.can_walk_stairs(Vec2::X));
        assert_eq!(fresh_player.active_contacts(), saved.as_slice());
        assert_eq!(
            fresh.canonical_digest(DigestMode::ExactInternal).unwrap(),
            digest_a
        );

        let mut h = CanonicalHasher::new("m5.2d.simd");
        fresh_player.encode_deterministic(&mut h);
        (digest_a, h.finalize())
    }

    let scalar = run(SimdMode::Scalar4);
    assert_eq!(run(SimdMode::Wide4), scalar);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(run(SimdMode::Avx2), scalar);
}

// ---------------------------------------------------------------------------
// P1-3..7 & P2-3: Conveyor, 20 welded boxes, 2D uprightness, descending
// escalator, setters, one-way post-register sync
// ---------------------------------------------------------------------------

#[test]
fn p1_3_conveyor_p1_4_welded_boxes_p1_5_upright_and_p2_3_one_way_2d() {
    let mut world = World2d::new();
    let belt = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.25)))
        .unwrap();
    world
        .attach_shape(belt, shape_conveyor(rect(Vec2::new(10.0, 0.25)), 4.0))
        .unwrap();
    world.sync_queries().unwrap();
    let mut player =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.82)).unwrap();
    let mut commands = baryx_2d::CommandBuffer2d::default();
    for _ in 0..30 {
        commands.clear(0);
        step_char(&mut player, &world, DT, Vec2::ZERO, &mut commands);
    }
    assert!(
        abs_f32(player.position().x - 2.0) < 0.15,
        "2D conveyor tangent_speed=4.0 carried x={}",
        player.position().x
    );

    let mut world2 = World2d::new();
    for i in 0..20 {
        slab(
            &mut world2,
            Vec2::new(i as f32 * 0.5, -0.25),
            Vec2::new(0.25, 0.25),
        );
    }
    world2.sync_queries().unwrap();
    let mut runner =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.82)).unwrap();
    for _ in 0..60 {
        commands.clear(0);
        step_char(&mut runner, &world2, DT, Vec2::X * 8.0, &mut commands);
        assert_eq!(runner.ground_state(), GroundState2d::OnGround);
        assert!(abs_f32(runner.position().y - 0.82) < 0.005);
    }
    assert!(runner.position().x > 7.5);

    let mut world3 = World2d::new();
    let seesaw = world3
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(0.0, -0.25)))
        .unwrap();
    world3
        .attach_shape(seesaw, ShapeDesc2d::new(rect(Vec2::new(4.0, 0.25))))
        .unwrap();
    world3.set_body_velocity(seesaw, Vec2::ZERO, 0.8).unwrap();
    world3.sync_queries().unwrap();
    let mut upright =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.5, 0.82)).unwrap();
    for _ in 0..20 {
        world3.sync_queries().unwrap();
        commands.clear(0);
        step_char(&mut upright, &world3, DT, Vec2::ZERO, &mut commands);
        world3.step_with_scheduler(DT, &InlineScheduler).unwrap();
        assert_eq!(
            upright.rotation(),
            Rot2::IDENTITY,
            "2D platformer tilted on rotating seesaw without follow_platform_rotation"
        );
    }

    let mut world4 = World2d::new();
    slab(&mut world4, Vec2::new(-1.0, -0.25), Vec2::new(1.0, 0.25));
    let esc = world4
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(1.5, -0.32)))
        .unwrap();
    world4
        .attach_shape(esc, ShapeDesc2d::new(rect(Vec2::new(1.5, 0.25))))
        .unwrap();
    world4
        .set_body_velocity(esc, Vec2::new(0.0, -4.0), 0.0)
        .unwrap();
    world4.sync_queries().unwrap();
    let mut rider =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(-0.01, 0.82)).unwrap();
    for _ in 0..10 {
        commands.clear(0);
        step_char(&mut rider, &world4, DT, Vec2::X * 3.0, &mut commands);
    }
    assert_eq!(rider.ground_state(), GroundState2d::OnGround);
    assert_eq!(rider.ground_body(), Some(esc));

    let mut world5 = World2d::new();
    let plat = world5
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.25)))
        .unwrap();
    let shape_id = world5
        .attach_shape(plat, ShapeDesc2d::new(rect(Vec2::new(20.0, 0.25))))
        .unwrap();
    let mut reg =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.82)).unwrap();
    reg.set_max_slope_angle(FRAC_PI_4 * 1.1).unwrap();
    reg.set_mass(85.0).unwrap();
    reg.set_supporting_volume(Some(SupportingPlane::new(Vec2::Y, -0.3)))
        .unwrap();
    let mut surfaces = OneWaySurfaces2d::default();
    surfaces
        .insert(
            shape_id,
            OneWaySurface2d {
                normal: Vec2::Y,
                tolerance: 0.0,
            },
            Rot2::IDENTITY,
        )
        .unwrap();
    let mut reg = reg.try_with_one_way_surfaces(surfaces).unwrap();
    let mut saved = Vec::new();
    reg.capture_state(&mut saved);
    reg.set_mass(50.).unwrap();
    reg.restore_state(&saved).unwrap();
    assert_eq!(reg.mass(), 85.0);
}

#[test]
fn stick_to_floor_drops_off_sharp_box_ledge_dead_zone_2d() {
    // Stepping off a sharp box ledge onto a lower ChainSegment2d floor must snap down cleanly
    // even when horizontal exit clearance lands inside `[padding * sin(max_slope), padding]`,
    // where the inflated down-sweep grazes the rounded ledge corner at a steep angle.
    let mut world = World2d::new();
    let terrain = world
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    let seg = baryx_2d::geom::ChainSegment2d::try_new(
        Vec2::new(-4.0, 0.0),
        Vec2::new(4.0, 0.0),
        Vec2::new(10.0, 0.0),
        Vec2::new(14.0, 1.5),
    )
    .unwrap();
    world
        .attach_shape(terrain, ShapeDesc2d::new(Shape2d::ChainSegment(seg)))
        .unwrap();
    slab(&mut world, Vec2::new(6.0, 0.12), Vec2::new(1.0, 0.12));
    world.sync_queries().unwrap();

    for speed in [1.1_f32, 1.4, 1.75, 2.3] {
        let mut player = CharacterVirtual2d::new(
            CharacterSettings2d::new(rect(Vec2::new(0.24, 0.45))),
            Vec2::new(6.5, 0.71),
        )
        .unwrap();
        let mut commands = baryx_2d::CommandBuffer2d::default();
        for _ in 0..90 {
            commands.clear(0);
            player.set_relative_velocity(Vec2::new(speed, 0.0)).unwrap();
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
            GroundState2d::OnGround,
            "2D box character at speed={speed} stayed airborne after walking off sharp ledge: pos={:?}",
            player.position()
        );
        assert!(
            abs_f32(player.position().y - 0.47) < 0.01,
            "2D box character at speed={speed} did not snap to lower floor: pos={:?}",
            player.position()
        );
    }
}
