//! 2D suspension car driving over ghost-free `ChainDesc2d` hills alongside concave-to-convex
//! polygon decomposition (`decompose_polygon_2d`), a spring-loaded antenna (`JointSpring2d`),
//! aerodynamic wind drag & lift (`apply_wind`), `ContactEventKind::Hit` thresholds, a radial
//! explosion (`explode`), and 0-bit BLAKE3 rollback verification.

use baryx::d2::prelude::*;
use baryx::math::{atan2, sin};

const DT: f32 = 1.0 / 60.0;

fn main() -> Result<(), PhysicsError> {
    let mut world = World2d::try_with_config(
        Vec2::new(0.0, -9.81),
        SolverConfig {
            substeps: 6,
            hit_event_speed_threshold: 2.0,
            ..Default::default()
        },
    )?;

    // 1. Ghost-free rolling hillside built in one atomic `ChainDesc2d` call.
    let terrain = world.create_body(BodyDesc2d::static_at(Vec2::ZERO))?;
    let mut hill_points = Vec::with_capacity(25);
    for i in 0..25 {
        let x = -4.0 + i as f32 * 1.4;
        let y = if i <= 4 {
            0.0
        } else {
            0.55 * sin((i - 4) as f32 * 0.45)
        };
        hill_points.push(Vec2::new(x, y));
    }
    let chain = world.attach_chain(
        terrain,
        &ChainDesc2d::open(hill_points)
            .with_material(ChainMaterial2d {
                friction: 0.9,
                ..Default::default()
            })
            .with_hit_events(true),
    )?;

    // 2. Concave L-shaped bumper / obstacle decomposed into convex hulls with `decompose_polygon_2d`.
    let concave_l = [
        Vec2::new(-0.5, -0.4),
        Vec2::new(0.5, -0.4),
        Vec2::new(0.5, -0.05),
        Vec2::new(-0.1, -0.05),
        Vec2::new(-0.1, 0.5),
        Vec2::new(-0.5, 0.5),
    ];
    let hulls = decompose_polygon_2d(&concave_l)?;
    assert!(
        hulls.len() >= 2,
        "concave L-shape must decompose into >= 2 convex polygons"
    );
    let debris_body = world.create_body(BodyDesc2d::dynamic_at(Vec2::new(14.0, 2.6)))?;
    for poly in &hulls {
        let mut sd = ShapeDesc2d::new(Shape2d::Polygon(*poly));
        sd.density = 1.5;
        sd.enable_hit_events = true;
        world.attach_shape(debris_body, sd)?;
    }

    // 3. 2D suspension car using `JointKind2d::Wheel` + a spring-mounted roof antenna (`JointSpring2d`).
    let chassis = world.create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 1.1)))?;
    let mut chassis_shape = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1.1, 0.28))?));
    chassis_shape.density = 2.2;
    chassis_shape.filter = CollisionFilter::new(0x02, 0xFD);
    world.attach_shape(chassis, chassis_shape)?;

    let mut wheels = [BodyId::NULL; 2];
    for (idx, wx) in [-0.75_f32, 0.75_f32].into_iter().enumerate() {
        let wheel = world.create_body(BodyDesc2d::dynamic_at(Vec2::new(wx, 0.55)))?;
        let mut ws = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.36)?));
        ws.density = 2.0;
        ws.friction = 1.1;
        ws.filter = CollisionFilter::new(0x02, 0xFD);
        world.attach_shape(wheel, ws)?;
        wheels[idx] = wheel;

        let mut wj = JointDesc2d::wheel(
            chassis,
            wheel,
            Vec2::new(wx, -0.35),
            Vec2::ZERO,
            Vec2::new(0.0, 1.0),
        );
        if let JointKind2d::Wheel {
            enable_limit,
            lower_translation,
            upper_translation,
            enable_motor,
            motor_speed,
            max_motor_torque,
            spring_hertz,
            spring_damping_ratio,
            ..
        } = &mut wj.kind
        {
            *enable_limit = true;
            *lower_translation = -0.30;
            *upper_translation = 0.20;
            *enable_motor = idx == 0; // rear-wheel drive
            *motor_speed = -16.0;
            *max_motor_torque = 45.0;
            *spring_hertz = 5.5;
            *spring_damping_ratio = 0.75;
        }
        world.create_joint(wj)?;
    }

    // Spring-loaded antenna hinged to the chassis roof using `JointSpring2d`.
    let antenna = world.create_body(BodyDesc2d::dynamic_at(Vec2::new(-0.8, 1.75)))?;
    let mut ant_shape = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.04, 0.35))?));
    ant_shape.density = 0.4;
    ant_shape.filter = CollisionFilter::new(0x02, 0xFD);
    world.attach_shape(antenna, ant_shape)?;
    let ant_joint = world.create_joint(JointDesc2d::revolute(
        chassis,
        antenna,
        Vec2::new(-0.8, 0.28),
        Vec2::new(0.0, -0.35),
    ))?;
    world.set_joint_spring(
        ant_joint,
        Some(JointSpring2d::new(4.5, 0.45, 0.0).with_max_effort(15.0)),
    )?;

    // 4. Tilted glider plate (negative radians = positive angle of attack into +X wind)
    //    pushed by 2D aerodynamic drag & lift (`apply_wind`).
    let mut plate_desc = BodyDesc2d::dynamic_at(Vec2::new(2.0, 4.5));
    plate_desc.rotation = Rot2::from_radians(-0.35);
    plate_desc.gravity_scale = 0.25;
    plate_desc.angular_damping = 4.0;
    let plate = world.create_body(plate_desc)?;
    let mut plate_sd = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.9, 0.06))?));
    plate_sd.density = 0.6;
    let plate_shape = world.attach_shape(plate, plate_sd)?;

    // Capture a rollback checkpoint before stepping to prove 0-bit exact replay.
    let mut checkpoint = World2dSnapshot::default();
    world.capture_snapshot(&mut checkpoint);

    struct RunMetrics {
        digest: [u8; 32],
        car_x: f32,
        plate_x: f32,
        peak_plate_y: f32,
        hit_count: usize,
        max_hit_speed: f32,
        blast_affected: usize,
    }

    let run = |world: &mut World2d| -> Result<RunMetrics, PhysicsError> {
        let mut hit_count = 0usize;
        let mut max_hit_speed = 0.0_f32;
        let mut blast_affected = 0usize;
        let mut peak_plate_y = 4.5_f32;
        let wind = WindDesc2d::new(Vec2::new(14.0, 0.0), 1.2, 1.6);

        for tick in 0..180u32 {
            world.apply_wind(plate_shape, wind)?;
            if tick == 135 {
                let debris_pos = world.body_transform(debris_body).unwrap().p;
                let blast =
                    ExplosionDesc2d::new(debris_pos + Vec2::new(-0.8, -0.4), 2.5, 3.0, 18.0);
                blast_affected = world.explode(blast)?;
            }
            world.step_default(DT)?;

            let py = world.body_transform(plate).unwrap().p.y;
            if py > peak_plate_y {
                peak_plate_y = py;
            }
            for ev in &world.events().contacts {
                if let ContactEventKind::Hit { approach_speed, .. } = ev.kind {
                    hit_count += 1;
                    if approach_speed > max_hit_speed {
                        max_hit_speed = approach_speed;
                    }
                }
            }
        }

        let car_x = world.body_transform(chassis).unwrap().p.x;
        let plate_x = world.body_transform(plate).unwrap().p.x;
        Ok(RunMetrics {
            digest: world.canonical_digest(DigestMode::ExactInternal)?,
            car_x,
            plate_x,
            peak_plate_y,
            hit_count,
            max_hit_speed,
            blast_affected,
        })
    };

    let m_a = run(&mut world)?;
    let debris_v = world.body_velocity(debris_body).unwrap().0.length();
    let ant_q = world.body_transform(antenna).unwrap().q;
    let antenna_angle = atan2(ant_q.sin, ant_q.cos);

    world.restore_snapshot(&checkpoint)?;
    let m_b = run(&mut world)?;

    assert_eq!(m_a.digest, m_b.digest);
    assert!(
        m_a.car_x > 4.0,
        "car should drive across ChainDesc2d hills: x={}",
        m_a.car_x
    );
    assert!(
        m_a.peak_plate_y > 4.7 && m_a.plate_x > 10.0,
        "aerodynamic drag & lift should carry and lift tilted plate: x={}, peak_y={}",
        m_a.plate_x,
        m_a.peak_plate_y
    );
    assert!(
        m_a.hit_count >= 1 && m_a.max_hit_speed >= 2.0,
        "dropping L-shape should emit ContactEventKind::Hit above threshold"
    );
    assert!(
        m_a.blast_affected >= 1 && debris_v > 1.0,
        "radial explosion should launch decomposed debris"
    );

    println!(
        "chain_segments={} decomp_hulls={} car_x={:.2}m antenna_rad={antenna_angle:.3} plate_x={:.2}m peak_plate_y={:.2}m hit_events={} (peak={:.2}m/s) blast_affected={} exact_replay=true",
        chain.segment_count(),
        hulls.len(),
        m_a.car_x,
        m_a.plate_x,
        m_a.peak_plate_y,
        m_a.hit_count,
        m_a.max_hit_speed,
        m_a.blast_affected,
    );
    Ok(())
}
