//! Combine native 3D mechanical couplings (`Gear`, `RackAndPinion`, `Pulley`), a native
//! `SwingTwist` cone-limited joint, and a breakable revolute bridge snapping under impact.

use baryx::d3::prelude::*;

const DT: f32 = 1.0 / 60.0;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    world.set_config(SolverConfig {
        substeps: 8,
        ..Default::default()
    })?;

    let floor = world.create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.25, 0.0)))?;
    world.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(20.0, 0.25, 20.0))?)),
    )?;

    // Frame rotation aligning a joint's local X axis with world +Z.
    let z_axis_rot = Quat::from_axis_angle(Vec3::Y, -std::f32::consts::FRAC_PI_2);
    let z_hinge = JointFrame3d {
        local_rot_a: z_axis_rot,
        local_rot_b: z_axis_rot,
        ..Default::default()
    };

    // 1. Gear coupling (ratio = 0.5 -> omega_b = -2 * omega_a).
    let gear_mount = world.create_body(BodyDesc3d::static_at(Vec3::new(-8.0, 2.0, -4.0)))?;
    let gear_a = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(-8.0, 2.0, -4.0)))?;
    let gear_b = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(-6.2, 2.0, -4.0)))?;
    for (body, r) in [(gear_a, 0.6), (gear_b, 0.3)] {
        world.attach_shape(
            body,
            ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.12, r)?)),
        )?;
    }
    world.create_joint(JointDesc3d::revolute(
        gear_mount,
        gear_a,
        z_hinge,
        None,
        Some(JointDrive3d {
            speed: 4.0,
            max_effort: 60.0,
        }),
    ))?;
    world.create_joint(JointDesc3d::revolute(
        gear_mount,
        gear_b,
        JointFrame3d {
            local_anchor_a: Vec3::new(1.8, 0.0, 0.0),
            ..z_hinge
        },
        None,
        None,
    ))?;
    world.create_joint(JointDesc3d::gear(gear_a, gear_b, Vec3::Z, Vec3::Z, 0.5))?;

    // 2. Rack-and-pinion coupling linear +X travel to pinion +Z rotation (pitch radius 0.4 m).
    let rack_frame = world.create_body(BodyDesc3d::static_at(Vec3::new(6.0, 2.0, -4.0)))?;
    let pinion = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(6.0, 2.0, -4.0)))?;
    let rack = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(6.0, 2.6, -4.0)))?;
    world.attach_shape(
        pinion,
        ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.12, 0.35)?)),
    )?;
    world.attach_shape(
        rack,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.8, 0.12, 0.15))?)),
    )?;
    world.create_joint(JointDesc3d::revolute(
        rack_frame,
        pinion,
        z_hinge,
        None,
        Some(JointDrive3d {
            speed: 3.0,
            max_effort: 60.0,
        }),
    ))?;
    world.create_joint(JointDesc3d::prismatic(
        rack_frame,
        rack,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.0, 0.6, 0.0),
            ..Default::default()
        },
        Some((-2.5, 2.5)),
        None,
    ))?;
    world.create_joint(JointDesc3d::rack_and_pinion(
        rack,
        pinion,
        Vec3::X,
        Vec3::Z,
        0.4,
    ))?;

    // 3. Pulley counterweight: heavy weight A pulls lighter weight B upward.
    let weight_a = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(-7.0, 3.0, 4.0)))?;
    let weight_b = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(-5.0, 3.0, 4.0)))?;
    let mut heavy_box = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.3))?));
    heavy_box.density = 3.0;
    let mut light_box = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.3))?));
    light_box.density = 1.0;
    world.attach_shape(weight_a, heavy_box)?;
    world.attach_shape(weight_b, light_box)?;
    world.create_joint(JointDesc3d::pulley(
        weight_a,
        weight_b,
        Vec3::new(-7.0, 5.0, 4.0),
        Vec3::new(-5.0, 5.0, 4.0),
        Vec3::ZERO,
        Vec3::ZERO,
        1.0,
        4.0,
        false,
    ))?;

    // 4. Native SwingTwist cone-and-twist limited shoulder joint.
    let shoulder = world.create_body(BodyDesc3d::static_at(Vec3::new(7.0, 3.2, 4.0)))?;
    let mut arm_desc = BodyDesc3d::dynamic_at(Vec3::new(7.0, 2.5, 4.0));
    arm_desc.angular_velocity = Vec3::new(2.0, 3.5, 2.5);
    let arm = world.create_body(arm_desc)?;
    world.attach_shape(
        arm,
        ShapeDesc3d::new(Shape3d::Capsule(Capsule3d::try_vertical(0.45, 0.14)?)),
    )?;
    let st_settings = SwingTwistJoint3d::new(0.45, 0.30, -0.35, 0.35);
    world.create_joint(JointDesc3d::swing_twist_from_axes(
        shoulder,
        arm,
        Vec3::ZERO,
        Vec3::new(0.0, 0.7, 0.0),
        -Vec3::Y,
        Vec3::X,
        -Vec3::Y,
        Vec3::X,
        st_settings,
    ))?;

    // 5. Five-plank breakable bridge at the origin; center pin snaps under heavy impact.
    let pillar_l = world.create_body(BodyDesc3d::static_at(Vec3::new(-3.0, 1.3, 0.0)))?;
    let pillar_r = world.create_body(BodyDesc3d::static_at(Vec3::new(3.0, 1.3, 0.0)))?;
    for p in [pillar_l, pillar_r] {
        world.attach_shape(
            p,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 1.3, 0.9))?)),
        )?;
    }
    let mut planks = Vec::with_capacity(5);
    let mut prev = pillar_l;
    for i in 0..5 {
        let x = -2.0 + i as f32;
        let mut desc = BodyDesc3d::dynamic_at(Vec3::new(x, 2.4, 0.0));
        desc.linear_damping = 0.35;
        desc.angular_damping = 1.2;
        let plank = world.create_body(desc)?;
        let mut s = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.46, 0.08, 0.75))?));
        s.density = 1.6;
        world.attach_shape(plank, s)?;
        let anchor_a = if i == 0 {
            Vec3::new(0.5, 1.1, 0.0)
        } else {
            Vec3::new(0.5, 0.0, 0.0)
        };
        let mut joint = JointDesc3d::revolute(
            prev,
            plank,
            JointFrame3d {
                local_anchor_a: anchor_a,
                local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
                ..z_hinge
            },
            None,
            None,
        );
        if i > 0 {
            joint = joint.with_break_force(if i == 2 { 190.0 } else { 320.0 });
        }
        world.create_joint(joint)?;
        planks.push(plank);
        prev = plank;
    }
    world.create_joint(JointDesc3d::revolute(
        prev,
        pillar_r,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.5, 0.0, 0.0),
            local_anchor_b: Vec3::new(-0.5, 1.1, 0.0),
            ..z_hinge
        },
        None,
        None,
    ))?;

    // Settle bridge gently before dropping a heavy anvil onto the center plank.
    let mut broken_events: Vec<JointBrokenEvent> = Vec::new();
    for tick in 0..160u32 {
        if tick == 45 {
            let mut anvil_desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 5.2, 0.0));
            anvil_desc.linear_velocity = Vec3::new(0.0, -3.5, 0.0);
            let anvil = world.create_body(anvil_desc)?;
            let mut anvil_shape =
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.55, 0.42, 0.50))?));
            anvil_shape.density = 28.0;
            world.attach_shape(anvil, anvil_shape)?;
        }
        world.step(DT)?;
        broken_events.extend_from_slice(world.broken_joints());
    }

    let wa_z = world.body_velocity(gear_a).unwrap().1.z;
    let wb_z = world.body_velocity(gear_b).unwrap().1.z;
    let rack_travel = world.body_transform(rack).unwrap().p.x - 6.0;
    let pulley_delta_y =
        world.body_transform(weight_b).unwrap().p.y - world.body_transform(weight_a).unwrap().p.y;
    let center_plank_y = world.body_transform(planks[2]).unwrap().p.y;

    assert!(
        wa_z > 2.0 && wb_z < -4.0,
        "gear ratio mismatch: {wa_z} vs {wb_z}"
    );
    assert!(
        rack_travel.abs() > 0.3,
        "rack should translate: {rack_travel}"
    );
    assert!(
        pulley_delta_y > 0.4,
        "pulley counterweight should rise: {pulley_delta_y}"
    );
    assert!(
        !broken_events.is_empty(),
        "bridge joint should fracture on anvil impact"
    );
    assert!(
        center_plank_y < 1.8,
        "fractured center plank should drop: {center_plank_y}"
    );

    println!(
        "gear_w=({wa_z:.2},{wb_z:.2}) rack_dx={rack_travel:.3} pulley_dy={pulley_delta_y:.3} broken_joints={} peak_force={:.1}N",
        broken_events.len(),
        broken_events[0].force
    );
    Ok(())
}
