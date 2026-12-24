//! Combine a suspended revolute bridge, a motorized hinge, and a limited prismatic piston.

use baryx::d3::prelude::*;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let config = SolverConfig {
        substeps: 8,
        ..Default::default()
    };
    world.set_config(config)?;

    // 1. Five-plank revolute bridge spanning two static anchors, loaded by a falling sphere.
    let left_anchor = world.create_body(BodyDesc3d::static_at(Vec3::new(-3.0, 2.0, 0.0)))?;
    let right_anchor = world.create_body(BodyDesc3d::static_at(Vec3::new(3.0, 2.0, 0.0)))?;
    let hinge_rot = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2);
    let mut planks = Vec::with_capacity(5);
    let mut prev = left_anchor;
    for i in 0..5 {
        let x = -2.0 + i as f32;
        let plank = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(x, 2.0, 0.0)))?;
        world.attach_shape(
            plank,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.46, 0.08, 0.6))?)),
        )?;
        let frame = JointFrame3d {
            local_anchor_a: Vec3::new(0.5, 0.0, 0.0),
            local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
            local_rot_a: hinge_rot,
            local_rot_b: hinge_rot,
        };
        world.create_joint(JointDesc3d::revolute(prev, plank, frame, None, None))?;
        planks.push(plank);
        prev = plank;
    }
    world.create_joint(JointDesc3d::revolute(
        prev,
        right_anchor,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.5, 0.0, 0.0),
            local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
            local_rot_a: hinge_rot,
            local_rot_b: hinge_rot,
        },
        None,
        None,
    ))?;

    let weight = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 3.3, 0.0)))?;
    let mut ball = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.42)?));
    ball.density = 3.0;
    world.attach_shape(weight, ball)?;

    // 2. Motorized revolute rotor spinning around world +X.
    let motor_base = world.create_body(BodyDesc3d::static_at(Vec3::new(6.0, 2.0, 0.0)))?;
    let rotor = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(6.0, 2.0, 0.0)))?;
    world.attach_shape(
        rotor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.15, 0.6, 0.15))?)),
    )?;
    world.create_joint(JointDesc3d::revolute(
        motor_base,
        rotor,
        JointFrame3d::default(),
        None,
        Some(JointDrive3d {
            speed: 4.0,
            max_effort: 40.0,
        }),
    ))?;

    // 3. Limited prismatic piston driven along +X to its 1.5 m stop.
    let rail = world.create_body(BodyDesc3d::static_at(Vec3::new(-7.0, 2.0, 0.0)))?;
    let slider = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(-7.0, 2.0, 0.0)))?;
    world.attach_shape(
        slider,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25))?)),
    )?;
    world.create_joint(JointDesc3d::prismatic(
        rail,
        slider,
        JointFrame3d::default(),
        Some((0.0, 1.5)),
        Some(JointDrive3d {
            speed: 3.0,
            max_effort: 80.0,
        }),
    ))?;

    for _ in 0..120 {
        world.step(1.0 / 60.0)?;
    }

    let center_y = world.body_transform(planks[2]).unwrap().p.y;
    let rotor_spin = world.body_velocity(rotor).unwrap().1.x;
    let piston_travel = world.body_transform(slider).unwrap().p.x - (-7.0);
    println!(
        "bridge_center_y={center_y:.3} rotor_wx={rotor_spin:.2} piston_travel={piston_travel:.3}"
    );
    assert!(center_y > 1.2 && center_y < 2.0);
    assert!(rotor_spin > 2.5);
    assert!(piston_travel > 1.4 && piston_travel < 1.55);
    Ok(())
}
