//! Showcase 2D Box2D-style building blocks: seamless `ChainSegment2d` terrain,
//! a 6-plank `Revolute` suspension bridge with passive joint friction, a motorized rotor,
//! a `CharacterVirtual2d` climbing a step, and floating-origin `shift_origin`.

use baryx::character::{CharacterSettings2d, CharacterVirtual2d, GroundState2d, UpdateSettings};
use baryx::d2::geom::ChainSegment2d;
use baryx::d2::prelude::*;

fn main() -> Result<(), PhysicsError> {
    let mut world = World2d::try_with_config(
        Vec2::new(0.0, -9.81),
        SolverConfig {
            substeps: 8,
            ..Default::default()
        },
    )?;
    let dt = 1.0 / 60.0;

    // 1. Seamless ChainSegment2d hillside terrain (ghost vertices prevent seam snags).
    let terrain = world.create_body(BodyDesc2d::static_at(Vec2::ZERO))?;
    let ridge = [
        Vec2::new(-16.0, 2.0),
        Vec2::new(-12.0, 2.0),
        Vec2::new(-8.0, 0.5),
        Vec2::new(-4.0, 0.0),
        Vec2::new(4.0, 0.0),
        Vec2::new(10.0, 0.0),
        Vec2::new(14.0, 1.5),
    ];
    for w in ridge.windows(4) {
        let seg = ChainSegment2d::try_new(w[0], w[1], w[2], w[3])?;
        world.attach_shape(terrain, ShapeDesc2d::new(Shape2d::ChainSegment(seg)))?;
    }

    // Rolling wheel launched along the chained hillside.
    let mut wheel_desc = BodyDesc2d::dynamic_at(Vec2::new(-11.0, 2.2));
    wheel_desc.linear_velocity = Vec2::new(3.0, 0.0);
    let wheel = world.create_body(wheel_desc)?;
    world.attach_shape(
        wheel,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.35)?)),
    )?;

    // 2. Classic 6-plank 2D revolute suspension bridge with a crate landing on deck.
    let left_post = world.create_body(BodyDesc2d::static_at(Vec2::new(-3.0, 4.0)))?;
    let right_post = world.create_body(BodyDesc2d::static_at(Vec2::new(3.0, 4.0)))?;
    let mut prev = left_post;
    let mut planks = Vec::with_capacity(6);
    for i in 0..6 {
        let mut desc = BodyDesc2d::dynamic_at(Vec2::new(-2.5 + i as f32, 4.0));
        desc.linear_damping = 0.4;
        desc.angular_damping = 1.2;
        let plank = world.create_body(desc)?;
        world.attach_shape(
            plank,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.46, 0.08))?)),
        )?;
        let anchor_a = if i == 0 {
            Vec2::ZERO
        } else {
            Vec2::new(0.5, 0.0)
        };
        world.create_joint(
            JointDesc2d::revolute(prev, plank, anchor_a, Vec2::new(-0.5, 0.0))
                .with_max_friction_torque(0.15),
        )?;
        planks.push(plank);
        prev = plank;
    }
    world.create_joint(
        JointDesc2d::revolute(prev, right_post, Vec2::new(0.5, 0.0), Vec2::ZERO)
            .with_max_friction_torque(0.15),
    )?;

    let crate_id = world.create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 4.6)))?;
    world.attach_shape(
        crate_id,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.28))?)),
    )?;

    // 3. Motorized 2D revolute spinner.
    let hub = world.create_body(BodyDesc2d::static_at(Vec2::new(7.0, 4.0)))?;
    let rotor = world.create_body(BodyDesc2d::dynamic_at(Vec2::new(7.0, 4.0)))?;
    world.attach_shape(
        rotor,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.7, 0.12))?)),
    )?;
    let mut motor = JointDesc2d::revolute(hub, rotor, Vec2::ZERO, Vec2::ZERO);
    if let JointKind2d::Revolute {
        enable_motor,
        motor_speed,
        max_motor_torque,
        ..
    } = &mut motor.kind
    {
        *enable_motor = true;
        *motor_speed = 5.0;
        *max_motor_torque = 40.0;
    }
    world.create_joint(motor)?;

    // 4. 2D platformer step + CharacterVirtual2d walking right across the flat valley.
    let step_body = world.create_body(BodyDesc2d::static_at(Vec2::new(6.0, 0.12)))?;
    world.attach_shape(
        step_body,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1.0, 0.12))?)),
    )?;
    world.sync_queries().unwrap();

    let mut player = CharacterVirtual2d::new(
        CharacterSettings2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.24, 0.45))?)),
        Vec2::new(4.2, 0.5),
    )?;
    let mut commands = baryx::d2::CommandBuffer2d::default();

    for tick in 0..180u64 {
        commands.clear(tick);
        player.set_relative_velocity(Vec2::new(1.4, 0.0))?;
        player.extended_update(
            dt,
            Vec2::new(0.0, -9.81),
            UpdateSettings::default(),
            &world.query_view()?,
            &mut commands,
        )?;
        world.apply_batch_ordered(std::slice::from_mut(&mut commands))?;
        world.step(dt)?;
    }

    let wheel_x = world.body_transform(wheel).unwrap().p.x;
    let bridge_mid_y = world.body_transform(planks[2]).unwrap().p.y;
    let crate_y = world.body_transform(crate_id).unwrap().p.y;
    let rotor_w = world.body_velocity(rotor).unwrap().1;
    let player_pos = player.position();
    let player_ground = player.ground_state();

    // 5. Floating-origin shift keeps local coordinates tight on large 2D levels.
    world.shift_origin(Vec2::new(10.0, 0.0))?;
    let shifted_wheel_x = world.body_transform(wheel).unwrap().p.x;

    println!(
        "wheel_x={wheel_x:.2} (after shift={shifted_wheel_x:.2}) | bridge_y={bridge_mid_y:.2} crate_y={crate_y:.2} | rotor_w={rotor_w:.2} | player=({:.2}, {:.2}) {:?}",
        player_pos.x, player_pos.y, player_ground
    );

    assert!(
        wheel_x > -3.0,
        "wheel should roll down ChainSegment hillside"
    );
    assert!(
        bridge_mid_y > 3.2 && crate_y > 3.4,
        "crate should stay on 2D bridge"
    );
    assert!(
        rotor_w > 3.5,
        "motorized 2D rotor should reach target speed"
    );
    assert!(
        player_pos.x > 6.5 && player_ground == GroundState2d::OnGround,
        "2D character should walk up and across the step"
    );
    assert!((shifted_wheel_x - (wheel_x - 10.0)).abs() < 1.0e-3);
    Ok(())
}
