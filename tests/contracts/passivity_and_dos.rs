//! Mechanical passivity and bounded-work contracts for the public 2D and 3D APIs.

use crate::DT;
use baryx::d2;
use baryx::d3;
use baryx::foundation::math::{Quat, Rot2, Vec2, Vec3, sin_cos};
use d2::{DigestMode, PhysicsError, ScopedThreadScheduler, SimdMode};
use std::time::{Duration, Instant};

const GRAVITY: f32 = 9.81;
const WORK_LIMIT: Duration = Duration::from_secs(15);

fn passive_config() -> d2::SolverConfig {
    d2::SolverConfig {
        enable_sleeping: false,
        restitution_threshold: 0.0,
        ..Default::default()
    }
}

fn box2(half_extents: Vec2) -> d2::Shape2d {
    d2::Shape2d::Box(d2::Box2d::try_new(half_extents).unwrap())
}

fn box3(half_extents: Vec3) -> d3::Shape3d {
    d3::Shape3d::Box(d3::Box3d::try_new(half_extents).unwrap())
}

fn ball2(radius: f32) -> d2::Shape2d {
    d2::Shape2d::Circle(d2::Circle2d::try_new(radius).unwrap())
}

fn ball3(radius: f32) -> d3::Shape3d {
    d3::Shape3d::Sphere(d3::Sphere3d::try_new(radius).unwrap())
}

struct Energy {
    kinetic: f32,
    potential: f32,
}

impl Energy {
    fn total(&self) -> f32 {
        self.kinetic + self.potential
    }
}

fn energy2(
    world: &d2::World2d,
    bodies: &[(d2::BodyId, d2::geom::MassProperties2d)],
    gravity: f32,
) -> Energy {
    let mut energy = Energy {
        kinetic: 0.0,
        potential: 0.0,
    };
    for &(body, mass) in bodies {
        let pose = world.body_transform(body).unwrap();
        let (velocity, spin) = world.body_velocity(body).unwrap();
        assert!(pose.p.is_finite() && pose.q.is_finite());
        assert!(velocity.is_finite() && spin.is_finite());
        let center = pose.p + pose.q.rotate(mass.center);
        energy.kinetic +=
            0.5 * (mass.mass * velocity.length_squared() + mass.inertia * spin * spin);
        energy.potential += mass.mass * gravity * center.y;
    }
    energy
}

fn energy3(
    world: &d3::World3d,
    bodies: &[(d3::BodyId, d3::geom::MassProperties3d)],
    gravity: f32,
) -> Energy {
    let mut energy = Energy {
        kinetic: 0.0,
        potential: 0.0,
    };
    for &(body, mass) in bodies {
        let pose = world.body_transform(body).unwrap();
        let (velocity, spin) = world.body_velocity(body).unwrap();
        assert!(pose.p.is_finite() && pose.q.is_finite());
        assert!(velocity.is_finite() && spin.is_finite());
        let center = pose.p + pose.q.rotate(mass.center);
        let local_spin = pose.q.conjugate().rotate(spin);
        energy.kinetic += 0.5
            * (mass.mass * velocity.length_squared()
                + local_spin.dot(mass.inertia.mul_vec3(local_spin)));
        energy.potential += mass.mass * gravity * center.y;
    }
    energy
}

#[track_caller]
fn assert_energy_bound(energy: f32, ceiling: f32, case: &str, tick: usize) {
    assert!(
        energy.is_finite() && energy <= ceiling,
        "{case}, tick {tick}: energy {energy} > {ceiling}"
    );
}

fn step2(world: &mut d2::World2d) {
    world.step(DT).unwrap();
    world.validate_invariants().unwrap();
    assert!(
        world.events().quarantined.is_empty(),
        "{:?}",
        world.events().quarantined
    );
}

fn step3(world: &mut d3::World3d) {
    world.step(DT).unwrap();
    world.validate_invariants().unwrap();
    assert!(
        world.events().quarantined.is_empty(),
        "{:?}",
        world.events().quarantined
    );
}

fn floor2(world: &mut d2::World2d, angle: f32, friction: f32, restitution: f32) {
    let rotation = Rot2::from_radians(-angle);
    let mut desc = d2::BodyDesc2d::static_at(rotation.rotate(-Vec2::Y * 0.25));
    desc.rotation = rotation;
    let floor = world.create_body(desc).unwrap();
    let mut shape = d2::ShapeDesc2d::new(box2(Vec2::new(16.0, 0.25)));
    shape.friction = friction;
    shape.restitution = restitution;
    world.attach_shape(floor, shape).unwrap();
}

fn floor3(world: &mut d3::World3d, angle: f32, friction: f32, restitution: f32) {
    let rotation = Quat::from_axis_angle(Vec3::Z, -angle);
    let mut desc = d3::BodyDesc3d::static_at(rotation.rotate(-Vec3::Y * 0.25));
    desc.rotation = rotation;
    let floor = world.create_body(desc).unwrap();
    let mut shape = d3::ShapeDesc3d::new(box3(Vec3::new(16.0, 0.25, 8.0)));
    shape.friction = friction;
    shape.restitution = restitution;
    world.attach_shape(floor, shape).unwrap();
}

#[test]
fn passivity_high_mass_ratio_stacks_and_impacts_2d_and_3d() {
    let mut violations = Vec::new();
    for ratio in [100.0, 1000.0] {
        for gap in [0.0, 1.0] {
            let config = passive_config();
            let mut world2 = d2::World2d::try_with_config(-Vec2::Y * GRAVITY, config).unwrap();
            let mut world3 = d3::World3d::try_with_config(-Vec3::Y * GRAVITY, config).unwrap();
            floor2(&mut world2, 0.0, 0.6, 0.0);
            floor3(&mut world3, 0.0, 0.6, 0.0);
            let mut bodies2 = Vec::new();
            let mut bodies3 = Vec::new();
            for (height, density) in [(0.5, 1.0), (1.5 + gap, ratio)] {
                let body2 = world2
                    .create_body(d2::BodyDesc2d::dynamic_at(Vec2::Y * height))
                    .unwrap();
                let body3 = world3
                    .create_body(d3::BodyDesc3d::dynamic_at(Vec3::Y * height))
                    .unwrap();
                let mut shape2 = d2::ShapeDesc2d::new(box2(Vec2::splat(0.5)));
                let mut shape3 = d3::ShapeDesc3d::new(box3(Vec3::splat(0.5)));
                shape2.density = density;
                shape3.density = density;
                bodies2.push((body2, shape2.shape.mass_properties(density)));
                bodies3.push((body3, shape3.shape.mass_properties(density)));
                world2.attach_shape(body2, shape2).unwrap();
                world3.attach_shape(body3, shape3).unwrap();
            }
            let initial2 = energy2(&world2, &bodies2, GRAVITY).total();
            let initial3 = energy3(&world3, &bodies3, GRAVITY).total();
            let slop_work = 2.0 * config.linear_slop * GRAVITY * (1.0 + ratio);
            let case2 = format!("2D stack, ratio {ratio}, drop gap {gap}");
            let case3 = format!("3D stack, ratio {ratio}, drop gap {gap}");
            let (mut touched2, mut touched3) = (false, false);
            let mut peaks = [(initial2, 0), (initial3, 0)];
            for tick in 1..=240 {
                step2(&mut world2);
                step3(&mut world3);
                touched2 |= world2.events().contacts.iter().any(|event| {
                    [event.body_a, event.body_b].contains(&bodies2[0].0)
                        && [event.body_a, event.body_b].contains(&bodies2[1].0)
                });
                touched3 |= world3.events().contacts.iter().any(|event| {
                    [event.body_a, event.body_b].contains(&bodies3[0].0)
                        && [event.body_a, event.body_b].contains(&bodies3[1].0)
                });
                for (peak, total) in peaks.iter_mut().zip([
                    energy2(&world2, &bodies2, GRAVITY).total(),
                    energy3(&world3, &bodies3, GRAVITY).total(),
                ]) {
                    assert!(
                        total.is_finite(),
                        "ratio {ratio}, gap {gap}, tick {tick}: {total}"
                    );
                    if total > peak.0 {
                        *peak = (total, tick);
                    }
                }
            }
            assert!(
                touched2 && touched3,
                "ratio {ratio}, gap {gap}: heavy body missed light body"
            );
            let y20 = world2.body_transform(bodies2[0].0).unwrap().p.y;
            let y21 = world2.body_transform(bodies2[1].0).unwrap().p.y;
            let y30 = world3.body_transform(bodies3[0].0).unwrap().p.y;
            let y31 = world3.body_transform(bodies3[1].0).unwrap().p.y;
            assert!(
                y20 > 0.30 && y21 > 1.05 && y30 > 0.30 && y31 > 1.05,
                "ratio {ratio}, gap {gap}: stack lost floor support: 2D=({y20}, {y21}) 3D=({y30}, {y31})"
            );
            for ((peak, tick), (case, initial)) in peaks
                .into_iter()
                .zip([(case2, initial2), (case3, initial3)])
            {
                let ceiling = initial + slop_work;
                if peak > ceiling {
                    violations.push(format!("{case}, tick {tick}: energy {peak} > {ceiling}"));
                }
            }
        }
    }
    // Also exercise 3D unpaired 4-point (ConvexHull on TriMesh floor, both free and
    // rotation-locked), paired 2x2 (offset Box stack), and a normal-translation-locked
    // cantilever hinge so balanced, paired, unpaired, and locked-axis modes all stay passive.
    {
        let config = passive_config();
        let floor_verts = [
            Vec3::new(-16.0, 0.0, -8.0),
            Vec3::new(16.0, 0.0, -8.0),
            Vec3::new(16.0, 0.0, 8.0),
            Vec3::new(-16.0, 0.0, 8.0),
        ];
        let floor_mesh = std::sync::Arc::new(
            d3::TriMesh3d::try_new(floor_verts.to_vec(), vec![[0, 2, 1], [0, 3, 2]]).unwrap(),
        );
        let cube_pts = [
            Vec3::new(-0.5, -0.5, -0.5),
            Vec3::new(0.5, -0.5, -0.5),
            Vec3::new(0.5, 0.5, -0.5),
            Vec3::new(-0.5, 0.5, -0.5),
            Vec3::new(-0.5, -0.5, 0.5),
            Vec3::new(0.5, -0.5, 0.5),
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::new(-0.5, 0.5, 0.5),
        ];
        let hull = std::sync::Arc::new(d3::ConvexHull3d::try_from_points(&cube_pts, 0.0).unwrap());

        for (lock_rot, ratio, substeps, contact_hertz, require_stack) in [
            (false, 100.0, 4, 30.0, true),
            (false, 1000.0, 4, 30.0, false),
            (false, 1000.0, 16, 120.0, true),
            (true, 100.0, 4, 30.0, true),
            (true, 1000.0, 4, 30.0, true),
        ] {
            let mut case_cfg = config;
            case_cfg.substeps = substeps;
            case_cfg.contact_hertz = contact_hertz;
            let mut world_mesh =
                d3::World3d::try_with_config(-Vec3::Y * GRAVITY, case_cfg).unwrap();
            let floor = world_mesh
                .create_body(d3::BodyDesc3d::static_at(Vec3::ZERO))
                .unwrap();
            let mut floor_desc = d3::ShapeDesc3d::new(d3::Shape3d::TriMesh(floor_mesh.clone()));
            floor_desc.friction = 0.6;
            floor_desc.restitution = 0.0;
            world_mesh.attach_shape(floor, floor_desc).unwrap();
            let mut bodies_mesh = Vec::new();
            for (height, density) in [(0.5, 1.0), (1.5, ratio)] {
                let mut desc = d3::BodyDesc3d::dynamic_at(Vec3::Y * height);
                if lock_rot {
                    desc.locked_axes = d3::LockedAxes3d::ROTATION_LOCKED;
                }
                let body = world_mesh.create_body(desc).unwrap();
                let mut shape = d3::ShapeDesc3d::new(d3::Shape3d::ConvexHull(hull.clone()));
                shape.density = density;
                bodies_mesh.push((body, shape.shape.compute_mass_properties(density)));
                world_mesh.attach_shape(body, shape).unwrap();
            }
            let initial_mesh = energy3(&world_mesh, &bodies_mesh, GRAVITY).total();
            let ceiling_mesh = initial_mesh + 2.0 * case_cfg.linear_slop * GRAVITY * (1.0 + ratio);
            let mut touched = false;
            for tick in 1..=240 {
                step3(&mut world_mesh);
                touched |= world_mesh.events().contacts.iter().any(|event| {
                    [event.body_a, event.body_b].contains(&bodies_mesh[0].0)
                        && [event.body_a, event.body_b].contains(&bodies_mesh[1].0)
                });
                let e_mesh = energy3(&world_mesh, &bodies_mesh, GRAVITY).total();
                assert!(
                    e_mesh.is_finite(),
                    "3D ConvexHull/TriMesh (lock_rot={lock_rot}, ratio={ratio}, substeps={substeps}) tick {tick}: non-finite {e_mesh}"
                );
                if e_mesh > ceiling_mesh {
                    violations.push(format!(
                        "3D ConvexHull/TriMesh stack (lock_rot={lock_rot}, ratio={ratio}, substeps={substeps}), tick {tick}: energy {e_mesh} > {ceiling_mesh}"
                    ));
                    break;
                }
            }
            let p0 = world_mesh.body_transform(bodies_mesh[0].0).unwrap().p;
            let p1 = world_mesh.body_transform(bodies_mesh[1].0).unwrap().p;
            let min_y1 = if require_stack { 1.05 } else { 0.30 };
            assert!(
                touched && p0.y > 0.30 && p1.y > min_y1,
                "3D ConvexHull/TriMesh (lock_rot={lock_rot}, ratio={ratio}, substeps={substeps}) lost support: touched={touched} p0={p0:?} p1={p1:?}"
            );
        }

        for (ratio, substeps, contact_hertz, require_stack) in [
            (100.0, 4, 30.0, true),
            (1000.0, 4, 30.0, false),
            (1000.0, 16, 120.0, true),
        ] {
            let mut case_cfg = config;
            case_cfg.substeps = substeps;
            case_cfg.contact_hertz = contact_hertz;
            let mut world_paired =
                d3::World3d::try_with_config(-Vec3::Y * GRAVITY, case_cfg).unwrap();
            floor3(&mut world_paired, 0.0, 0.6, 0.0);
            let mut bodies_paired = Vec::new();
            for (pos, density) in [
                (Vec3::new(0.0, 0.5, 0.0), 1.0),
                (Vec3::new(0.04, 1.5, 0.02), ratio),
            ] {
                let body = world_paired
                    .create_body(d3::BodyDesc3d::dynamic_at(pos))
                    .unwrap();
                let mut shape = d3::ShapeDesc3d::new(box3(Vec3::splat(0.5)));
                shape.density = density;
                bodies_paired.push((body, shape.shape.compute_mass_properties(density)));
                world_paired.attach_shape(body, shape).unwrap();
            }
            let initial_paired = energy3(&world_paired, &bodies_paired, GRAVITY).total();
            let ceiling_paired =
                initial_paired + 2.0 * case_cfg.linear_slop * GRAVITY * (1.0 + ratio);
            let mut touched_paired = false;
            for tick in 1..=240 {
                step3(&mut world_paired);
                touched_paired |= world_paired.events().contacts.iter().any(|event| {
                    [event.body_a, event.body_b].contains(&bodies_paired[0].0)
                        && [event.body_a, event.body_b].contains(&bodies_paired[1].0)
                });
                let e_paired = energy3(&world_paired, &bodies_paired, GRAVITY).total();
                assert!(
                    e_paired.is_finite(),
                    "3D offset paired Box stack (ratio={ratio}, substeps={substeps}) tick {tick}: non-finite {e_paired}"
                );
                if e_paired > ceiling_paired {
                    violations.push(format!(
                        "3D offset paired Box stack, ratio {ratio}, substeps {substeps}, tick {tick}: energy {e_paired} > {ceiling_paired}"
                    ));
                    break;
                }
            }
            let yp0 = world_paired.body_transform(bodies_paired[0].0).unwrap().p.y;
            let yp1 = world_paired.body_transform(bodies_paired[1].0).unwrap().p.y;
            let min_y1 = if require_stack { 1.05 } else { 0.30 };
            assert!(
                touched_paired && yp0 > 0.30 && yp1 > min_y1,
                "3D offset paired Box stack (ratio={ratio}, substeps={substeps}) lost support: touched={touched_paired} y=({yp0}, {yp1})"
            );
        }

        // Normal-translation-locked hinge (`LOCK_LIN_Y`, only Z-rotation free): an offset slab
        // resting on a static support drives all contact points along the same angular mode.
        let mut hinge_world = d3::World3d::try_with_config(Vec3::ZERO, config).unwrap();
        let support = hinge_world
            .create_body(d3::BodyDesc3d::static_at(Vec3::new(1.0, -0.25, 0.0)))
            .unwrap();
        let mut sup_shape = d3::ShapeDesc3d::new(box3(Vec3::new(0.25, 0.25, 1.0)));
        sup_shape.restitution = 0.0;
        sup_shape.friction = 0.0;
        hinge_world.attach_shape(support, sup_shape).unwrap();
        let mut arm_desc = d3::BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.25, 0.0));
        arm_desc.locked_axes = d3::LockedAxes3d::TRANSLATION_LOCKED
            | d3::LockedAxes3d::LOCK_ANG_X
            | d3::LockedAxes3d::LOCK_ANG_Y;
        arm_desc.angular_velocity = Vec3::new(0.0, 0.0, -2.0);
        let arm = hinge_world.create_body(arm_desc).unwrap();
        let mut arm_shape = d3::ShapeDesc3d::new(box3(Vec3::new(1.25, 0.25, 0.75)));
        arm_shape.restitution = 0.0;
        arm_shape.friction = 0.0;
        let arm_mass = arm_shape.shape.compute_mass_properties(1.0);
        hinge_world.attach_shape(arm, arm_shape).unwrap();
        let arm_bodies = [(arm, arm_mass)];
        let arm_e0 = energy3(&hinge_world, &arm_bodies, 0.0).total();
        let mut arm_hit = false;
        for tick in 1..=120 {
            step3(&mut hinge_world);
            arm_hit |= !hinge_world.events().contacts.is_empty();
            let e = energy3(&hinge_world, &arm_bodies, 0.0).total();
            assert_energy_bound(e, arm_e0 + 1e-3, "3D locked-Y hinge contact", tick);
        }
        assert!(arm_hit, "locked-Y hinge never contacted support");
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn passivity_oblique_friction_and_rolling_resistance_2d_and_3d() {
    for angle in [0.0, 0.12] {
        let (sin, cos) = sin_cos(angle);
        let normal2 = Vec2::new(sin, cos);
        let normal3 = Vec3::new(sin, cos, 0.0);
        let tangent2 = Vec2::new(cos, -sin);
        let tangent3 = Vec3::new(cos, -sin, 0.0);
        for (name, geometry) in [
            ("box", box2(Vec2::splat(0.4))),
            ("circle", ball2(0.4)),
            (
                "capsule",
                d2::Shape2d::Capsule(d2::Capsule2d::try_vertical(0.2, 0.25).unwrap()),
            ),
        ] {
            let case = format!("2D {name}, slope {angle}");
            let mut world =
                d2::World2d::try_with_config(-Vec2::Y * GRAVITY, passive_config()).unwrap();
            floor2(&mut world, angle, 0.9, 0.0);
            let mut desc = d2::BodyDesc2d::dynamic_at(normal2 * 0.8);
            desc.linear_velocity = tangent2 * 4.0 - normal2;
            desc.angular_velocity = 3.0;
            let body = world.create_body(desc).unwrap();
            let mass = geometry.mass_properties(1.0);
            let mut shape = d2::ShapeDesc2d::new(geometry);
            shape.friction = 0.9;
            shape.rolling_resistance = 0.2;
            world.attach_shape(body, shape).unwrap();
            let bodies = [(body, mass)];
            let initial = energy2(&world, &bodies, GRAVITY);
            let mut contacted = false;
            for tick in 1..=180 {
                step2(&mut world);
                contacted |= !world.events().contacts.is_empty();
                assert_energy_bound(
                    energy2(&world, &bodies, GRAVITY).total(),
                    initial.total(),
                    &case,
                    tick,
                );
            }
            assert!(contacted, "{case} missed the floor");
            assert_energy_bound(
                energy2(&world, &bodies, GRAVITY).kinetic,
                initial.kinetic * 0.25,
                &case,
                180,
            );
        }
        for (name, geometry) in [
            ("box", box3(Vec3::splat(0.4))),
            ("sphere", ball3(0.4)),
            (
                "capsule",
                d3::Shape3d::Capsule(d3::Capsule3d::try_vertical(0.2, 0.25).unwrap()),
            ),
            (
                "cylinder",
                d3::Shape3d::Cylinder(d3::Cylinder3d::try_new(0.35, 0.35).unwrap()),
            ),
        ] {
            let case = format!("3D {name}, slope {angle}");
            let mut world =
                d3::World3d::try_with_config(-Vec3::Y * GRAVITY, passive_config()).unwrap();
            floor3(&mut world, angle, 0.9, 0.0);
            let mut desc = d3::BodyDesc3d::dynamic_at(normal3 * 0.8);
            desc.linear_velocity = tangent3 * 4.0 - normal3;
            desc.angular_velocity = normal3 * 4.0 + Vec3::Z * 3.0;
            let body = world.create_body(desc).unwrap();
            let mass = geometry.mass_properties(1.0);
            let mut shape = d3::ShapeDesc3d::new(geometry);
            shape.friction = 0.9;
            shape.rolling_resistance = 0.2;
            shape.twist_resistance = 0.2;
            world.attach_shape(body, shape).unwrap();
            let bodies = [(body, mass)];
            let initial = energy3(&world, &bodies, GRAVITY);
            let mut contacted = false;
            for tick in 1..=180 {
                step3(&mut world);
                contacted |= !world.events().contacts.is_empty();
                assert_energy_bound(
                    energy3(&world, &bodies, GRAVITY).total(),
                    initial.total(),
                    &case,
                    tick,
                );
            }
            assert!(contacted, "{case} missed the floor");
            assert_energy_bound(
                energy3(&world, &bodies, GRAVITY).kinetic,
                initial.kinetic * 0.25,
                &case,
                180,
            );
        }
    }
}

#[test]
fn passivity_all_unpowered_joint_kinds_2d_and_3d() {
    use d2::{JointDesc2d, JointKind2d};
    use d3::{JointAxis3d, JointDesc3d, JointFrame3d, SwingTwistJoint3d};

    let run2 = |name, joint: fn(d2::BodyId, d2::BodyId) -> JointDesc2d| {
        let mut world = d2::World2d::try_with_config(Vec2::ZERO, passive_config()).unwrap();
        let geometry = box2(Vec2::splat(0.2));
        let mass = geometry.mass_properties(1.0);
        let bodies = [-1.0, 1.0].map(|side| {
            let mut desc = d2::BodyDesc2d::dynamic_at(Vec2::X * (side * 0.5));
            desc.linear_velocity = Vec2::new(0.7, 0.4) * side;
            desc.angular_velocity = 0.2 * side;
            let body = world.create_body(desc).unwrap();
            world
                .attach_shape(body, d2::ShapeDesc2d::new(geometry.clone()))
                .unwrap();
            (body, mass)
        });
        world.create_joint(joint(bodies[0].0, bodies[1].0)).unwrap();
        let initial = energy2(&world, &bodies, 0.0).total();
        let before = world.body_velocity(bodies[0].0).unwrap();
        for tick in 1..=120 {
            step2(&mut world);
            assert_energy_bound(
                energy2(&world, &bodies, 0.0).total(),
                initial * 1.02,
                name,
                tick,
            );
        }
        let after = world.body_velocity(bodies[0].0).unwrap();
        assert!(
            (after.0 - before.0).length() > 0.01,
            "{name} did not constrain the initial motion"
        );
    };
    run2("2D Revolute", |first, second| {
        JointDesc2d::revolute(first, second, Vec2::X * 0.5, -Vec2::X * 0.5)
    });
    run2("2D Distance", |first, second| {
        JointDesc2d::distance(first, second, Vec2::ZERO, Vec2::ZERO, 1.0)
    });
    run2("2D Prismatic", |first, second| {
        JointDesc2d::prismatic(first, second, Vec2::X * 0.5, -Vec2::X * 0.5, Vec2::X)
    });
    run2("2D Weld", |first, second| {
        JointDesc2d::weld(first, second, Vec2::X * 0.5, -Vec2::X * 0.5)
    });
    run2("2D Pogo", |first, second| {
        JointDesc2d::pogo(first, second, Vec2::ZERO, Vec2::ZERO, Vec2::X, 1., 5., 0.8)
    });
    run2("2D Wheel", |first, second| {
        let mut desc = JointDesc2d::wheel(first, second, Vec2::X * 0.5, -Vec2::X * 0.5, Vec2::X);
        if let JointKind2d::Wheel { spring_hertz, .. } = &mut desc.kind {
            *spring_hertz = 0.0;
        }
        desc
    });

    let run3 = |name, joint: fn(d3::BodyId, d3::BodyId, JointFrame3d) -> JointDesc3d| {
        let mut world = d3::World3d::try_with_config(Vec3::ZERO, passive_config()).unwrap();
        let geometry = box3(Vec3::splat(0.2));
        let mass = geometry.mass_properties(1.0);
        let bodies = [-1.0, 1.0].map(|side| {
            let mut desc = d3::BodyDesc3d::dynamic_at(Vec3::X * (side * 0.5));
            desc.linear_velocity = Vec3::new(0.7 * side, 0.4, 0.3 * side);
            desc.angular_velocity = Vec3::new(0.2, 0.0, 0.15 * side);
            let body = world.create_body(desc).unwrap();
            world
                .attach_shape(body, d3::ShapeDesc3d::new(geometry.clone()))
                .unwrap();
            (body, mass)
        });
        let frame = JointFrame3d {
            local_anchor_a: Vec3::X * 0.5,
            local_anchor_b: -Vec3::X * 0.5,
            ..Default::default()
        };
        world
            .create_joint(joint(bodies[0].0, bodies[1].0, frame))
            .unwrap();
        let initial = energy3(&world, &bodies, 0.0).total();
        let before = world.body_velocity(bodies[0].0).unwrap();
        for tick in 1..=120 {
            step3(&mut world);
            assert_energy_bound(
                energy3(&world, &bodies, 0.0).total(),
                initial * 1.02,
                name,
                tick,
            );
        }
        let after = world.body_velocity(bodies[0].0).unwrap();
        assert!(
            (after.0 - before.0).length() + (after.1 - before.1).length() > 0.01,
            "{name} did not constrain the initial motion"
        );
    };
    run3("3D Revolute", |first, second, frame| {
        JointDesc3d::revolute(first, second, frame, None, None)
    });
    run3("3D Spherical", JointDesc3d::spherical);
    run3("3D Prismatic", |first, second, frame| {
        JointDesc3d::prismatic(first, second, frame, None, None)
    });
    run3("3D Distance", |first, second, _| {
        JointDesc3d::distance(first, second, JointFrame3d::default(), 1.0, 1.0)
    });
    run3("3D Fixed", JointDesc3d::fixed);
    run3("3D SwingTwist", |first, second, frame| {
        JointDesc3d::swing_twist(
            first,
            second,
            frame,
            SwingTwistJoint3d::new(0.3, 0.3, -0.2, 0.2),
        )
    });
    run3("3D Generic6Dof", |first, second, frame| {
        let mut axes = [JointAxis3d::Locked; 6];
        axes[0] = JointAxis3d::Free;
        JointDesc3d::generic_6dof(first, second, frame, axes)
    });
    run3("3D Gear", |first, second, _| {
        JointDesc3d::gear(first, second, Vec3::X, Vec3::X, 2.0)
    });
    run3("3D Pulley", |first, second, _| {
        JointDesc3d::pulley(
            first,
            second,
            Vec3::new(-0.5, 2.0, 0.0),
            Vec3::new(0.5, 2.0, 0.0),
            Vec3::ZERO,
            Vec3::ZERO,
            1.5,
            5.0,
            false,
        )
    });
    run3("3D RackAndPinion", |first, second, _| {
        JointDesc3d::rack_and_pinion(first, second, Vec3::X, Vec3::X, 0.5)
    });
}

#[test]
fn passivity_planar_hard_and_soft_stops() {
    for soft in [false, true] {
        for slider in [false, true] {
            let mut w = d2::World2d::try_with_config(Vec2::ZERO, passive_config()).unwrap();
            let base = w
                .create_body(d2::BodyDesc2d::static_at(Vec2::ZERO))
                .unwrap();
            let id = w
                .create_body(d2::BodyDesc2d::dynamic_at(Vec2::ZERO))
                .unwrap();
            w.attach_shape(id, d2::ShapeDesc2d::new(ball2(0.2)))
                .unwrap();
            w.set_body_mass_properties(id, 1., Vec2::ZERO, 1.).unwrap();
            let mut joint = if slider {
                d2::JointDesc2d::prismatic(base, id, Vec2::ZERO, Vec2::ZERO, Vec2::X)
            } else {
                d2::JointDesc2d::revolute(base, id, Vec2::ZERO, Vec2::ZERO)
            };
            match &mut joint.kind {
                d2::JointKind2d::Prismatic {
                    enable_limit,
                    lower_translation: lo,
                    upper_translation: hi,
                    ..
                }
                | d2::JointKind2d::Revolute {
                    enable_limit,
                    lower_angle: lo,
                    upper_angle: hi,
                    ..
                } => {
                    *enable_limit = true;
                    *lo = -0.2;
                    *hi = 0.2;
                }
                _ => unreachable!(),
            }
            if soft {
                joint = joint.with_limit_spring(d2::LimitSpring2d::new(8., 0.8));
            }
            w.create_joint(joint).unwrap();
            let (v, spin) = if slider {
                (Vec2::X, 0.)
            } else {
                (Vec2::ZERO, 1.)
            };
            w.set_body_velocity(id, v, spin).unwrap();
            let mut peak = 0f32;
            for tick in 1..=60 {
                step2(&mut w);
                let (v, spin) = w.body_velocity(id).unwrap();
                assert_energy_bound(
                    0.5 * (v.length_squared() + spin * spin),
                    0.505,
                    "planar stop",
                    tick,
                );
                let pose = w.body_transform(id).unwrap();
                let x = if slider {
                    pose.p.x
                } else {
                    pose.q.to_radians()
                };
                peak = baryx::math::max_f32(peak, x);
                assert!(x.abs() < 0.25, "slider={slider} soft={soft}: {x}");
            }
            assert!(
                peak > 0.19,
                "slider={slider} soft={soft} did not reach stop: {peak}"
            );
            let (v, spin) = w.body_velocity(id).unwrap();
            assert!(v.x + spin < 0.1);
        }
    }
}

#[test]
fn passivity_unpowered_path_and_hard_and_soft_stops() {
    use d3::{JointDesc3d, JointFrame3d, PathConstraintPathHermite3d, PathHermitePoint3d};
    // Start on the rail. Transverse motion must be rejected while the cart coasts.
    let mut w = d3::World3d::try_with_config(Vec3::ZERO, passive_config()).unwrap();
    let rail = w
        .create_body(d3::BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let cart = w.create_body(d3::BodyDesc3d::dynamic_at(Vec3::X)).unwrap();
    let shape = ball3(0.2);
    let mass = shape.mass_properties(1.);
    w.attach_shape(cart, d3::ShapeDesc3d::new(shape)).unwrap();
    let path = PathConstraintPathHermite3d::try_new(
        [0., 4.]
            .map(|x| PathHermitePoint3d::new(Vec3::X * x, Vec3::X * 4., Vec3::Y))
            .to_vec(),
        false,
    )
    .unwrap();
    let path = w.register_path(path.into()).unwrap();
    w.create_joint(JointDesc3d::path(
        rail,
        cart,
        JointFrame3d::default(),
        d3::PathConstraint3d::new(path),
    ))
    .unwrap();
    w.set_body_velocity(cart, Vec3::X + Vec3::Y, Vec3::ZERO)
        .unwrap();
    let initial = energy3(&w, &[(cart, mass)], 0.).total();
    for tick in 1..=60 {
        step3(&mut w);
        assert_energy_bound(
            energy3(&w, &[(cart, mass)], 0.).total(),
            initial * 1.01,
            "Path",
            tick,
        );
        assert!(w.body_transform(cart).unwrap().p.y.abs() < 0.01);
    }
    assert!(w.body_transform(cart).unwrap().p.x > 1.9);

    for soft in [false, true] {
        for name in ["Revolute", "Slider", "SwingTwist"] {
            let mut w = d3::World3d::try_with_config(Vec3::ZERO, passive_config()).unwrap();
            let base = w
                .create_body(d3::BodyDesc3d::static_at(Vec3::ZERO))
                .unwrap();
            let id = w
                .create_body(d3::BodyDesc3d::dynamic_at(Vec3::ZERO))
                .unwrap();
            w.attach_shape(id, d3::ShapeDesc3d::new(ball3(0.2)))
                .unwrap();
            w.set_body_mass_properties(id, 1., Vec3::ZERO, d3::SymMat3::from_diagonal(Vec3::ONE))
                .unwrap();
            let frame = JointFrame3d::default();
            let limits = Some((-0.2, 0.2));
            let mut joint = match name {
                "Revolute" => JointDesc3d::revolute(base, id, frame, limits, None),
                "Slider" => JointDesc3d::prismatic(base, id, frame, limits, None),
                _ => JointDesc3d::swing_twist(
                    base,
                    id,
                    frame,
                    d3::SwingTwistJoint3d::new(0.3, 0.3, -0.2, 0.2),
                ),
            };
            if soft {
                joint = joint.with_limit_spring(d3::LimitSpring3d::new(8., 0.8));
            }
            w.create_joint(joint).unwrap();
            let (v, omega) = if name == "Slider" {
                (Vec3::X, Vec3::ZERO)
            } else {
                (Vec3::ZERO, Vec3::X)
            };
            w.set_body_velocity(id, v, omega).unwrap();
            let mut peak = 0f32;
            for tick in 1..=60 {
                step3(&mut w);
                let (v, omega) = w.body_velocity(id).unwrap();
                assert_energy_bound(
                    0.5 * (v.length_squared() + omega.length_squared()),
                    0.505,
                    name,
                    tick,
                );
                let pose = w.body_transform(id).unwrap();
                let x = if name == "Slider" {
                    pose.p.x
                } else {
                    2. * baryx::foundation::math::atan2(pose.q.x, pose.q.w)
                };
                peak = baryx::math::max_f32(peak, x);
                assert!(x.abs() < 0.25, "{name} soft={soft}: {x}");
            }
            assert!(
                peak > 0.19,
                "{name} soft={soft} did not reach the stop: {peak}"
            );
            let (v, omega) = w.body_velocity(id).unwrap();
            assert!(v.x + omega.x < 0.1, "{name} did not arrest motion");
        }
    }
}

#[test]
fn passivity_eccentric_ccd_wall_impact() {
    let mut w = d3::World3d::try_with_config(Vec3::ZERO, passive_config()).unwrap();
    // At impact the +X support point is (1,1,0) relative to the mass center.
    let mut desc = d3::BodyDesc3d::dynamic_at(Vec3::ZERO);
    desc.is_bullet = true;
    desc.linear_velocity = Vec3::new(10., -5., 0.);
    desc.angular_damping = 0.;
    let initial = 0.5 * desc.linear_velocity.length_squared();
    let body = w.create_body(desc).unwrap();
    let mut sphere = d3::ShapeDesc3d::new(ball3(0.05));
    sphere.local_transform.p = Vec3::new(0.95, 1., 0.);
    sphere.restitution = 1.;
    sphere.friction = 1.;
    sphere.enable_hit_events = true;
    w.attach_shape(body, sphere).unwrap();
    w.set_body_mass_properties(body, 1., Vec3::ZERO, d3::SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    let wall = w
        .create_body(d3::BodyDesc3d::static_at(Vec3::X * 1.15))
        .unwrap();
    let mut slab = d3::ShapeDesc3d::new(box3(Vec3::new(0.05, 3., 3.)));
    slab.restitution = 1.;
    slab.friction = 1.;
    w.attach_shape(wall, slab).unwrap();
    #[derive(Default)]
    struct Impact(std::cell::Cell<bool>);
    impl d3::PhysicsHooks3d for Impact {
        fn hook_scope(&self) -> d3::ContactHookScope {
            d3::ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut d3::SolverContact3d) {
            c.report_solved = true;
        }
        fn on_contact_solved(&self, pair: d3::ContactContext3d, impulse: d3::ContactImpulse3d) {
            if pair.continuous && impulse.load > 0. {
                assert!((pair.normal - Vec3::X).length() < 1e-4);
                self.0.set(true);
            }
        }
    }
    let impact = Impact::default();
    w.step_with_hooks(DT, &d3::InlineScheduler, &impact)
        .unwrap();
    assert!(impact.0.get(), "no continuous impact");
    assert!(w.events().quarantined.is_empty());
    w.validate_invariants().unwrap();
    let (v, omega) = w.body_velocity(body).unwrap();
    assert!(
        v.x < 9. && omega.z.abs() > 0.1,
        "missed eccentric impact: {v:?} {omega:?}"
    );
    assert_energy_bound(
        0.5 * (v.length_squared() + omega.length_squared()),
        initial + 1e-4,
        "eccentric CCD",
        1,
    );
}

#[test]
fn passivity_restitution_and_diverse_shapes_2d_and_3d() {
    let polygon = d2::Shape2d::Polygon(
        d2::ConvexPolygon2d::try_from_points(
            &[
                Vec2::new(-0.4, -0.3),
                Vec2::new(0.3, -0.3),
                Vec2::new(0.15, 0.4),
                Vec2::new(-0.2, 0.3),
            ],
            0.0,
        )
        .unwrap(),
    );
    let mirrored2 = d2::Shape2d::Scaled(
        d2::ScaledShape2d::try_new(polygon.clone(), Vec2::new(-1.25, 0.8))
            .unwrap()
            .into(),
    );
    let hull = d3::Shape3d::ConvexHull(
        d3::ConvexHull3d::try_from_points(
            &[
                Vec3::new(-0.4, -0.3, -0.3),
                Vec3::new(0.3, -0.3, -0.3),
                Vec3::new(0.0, -0.3, 0.4),
                Vec3::new(0.15, 0.4, 0.0),
            ],
            0.0,
        )
        .unwrap()
        .into(),
    );
    let mirrored3 = d3::Shape3d::Scaled(
        d3::ScaledShape3d::try_new(hull.clone(), Vec3::new(-1.25, 0.8, 1.1))
            .unwrap()
            .into(),
    );
    let tapered_capsule =
        d3::Shape3d::TaperedCapsule(d3::TaperedCapsule3d::try_vertical(0.25, 0.35, 0.25).unwrap());
    let tapered_cylinder =
        d3::Shape3d::TaperedCylinder(d3::TaperedCylinder3d::try_new(0.3, 0.3, 0.4, 0.0).unwrap());

    for restitution in [0.0, 0.5, 1.0] {
        for (name, geometry) in [
            ("circle", ball2(0.4)),
            ("polygon", polygon.clone()),
            ("mirrored polygon", mirrored2.clone()),
        ] {
            let case = format!("2D {name}, restitution {restitution}");
            let mut world = d2::World2d::try_with_config(Vec2::ZERO, passive_config()).unwrap();
            floor2(&mut world, 0.0, 0.0, restitution);
            let mut desc = d2::BodyDesc2d::dynamic_at(Vec2::Y * 0.9);
            desc.linear_velocity = -Vec2::Y * 3.0;
            let body = world.create_body(desc).unwrap();
            let bodies = [(body, geometry.mass_properties(1.0))];
            let mut shape = d2::ShapeDesc2d::new(geometry);
            shape.friction = 0.0;
            shape.restitution = restitution;
            world.attach_shape(body, shape).unwrap();
            let initial = energy2(&world, &bodies, 0.0).total();
            let mut contacted = false;
            for tick in 1..=60 {
                step2(&mut world);
                contacted |= !world.events().contacts.is_empty();
                let current = energy2(&world, &bodies, 0.0).total();
                assert_energy_bound(
                    current,
                    initial * if restitution == 1.0 { 1.02 } else { 1.0 },
                    &case,
                    tick,
                );
            }
            assert!(contacted, "{case} missed the floor");
            if restitution < 1.0 {
                assert!(
                    energy2(&world, &bodies, 0.0).total() < initial,
                    "{case} did not dissipate energy"
                );
            } else {
                assert!(
                    world.body_velocity(body).unwrap().0.y > 0.0,
                    "{case} did not rebound"
                );
            }
        }
        for (name, geometry) in [
            ("sphere", ball3(0.4)),
            ("hull", hull.clone()),
            ("mirrored hull", mirrored3.clone()),
            ("tapered capsule", tapered_capsule.clone()),
            ("tapered cylinder", tapered_cylinder.clone()),
        ] {
            let case = format!("3D {name}, restitution {restitution}");
            let mut world = d3::World3d::try_with_config(Vec3::ZERO, passive_config()).unwrap();
            floor3(&mut world, 0.0, 0.0, restitution);
            let mut desc = d3::BodyDesc3d::dynamic_at(Vec3::Y * 0.9);
            desc.linear_velocity = -Vec3::Y * 3.0;
            let body = world.create_body(desc).unwrap();
            let bodies = [(body, geometry.mass_properties(1.0))];
            let mut shape = d3::ShapeDesc3d::new(geometry);
            shape.friction = 0.0;
            shape.restitution = restitution;
            world.attach_shape(body, shape).unwrap();
            let initial = energy3(&world, &bodies, 0.0).total();
            let mut contacted = false;
            for tick in 1..=60 {
                step3(&mut world);
                contacted |= !world.events().contacts.is_empty();
                let current = energy3(&world, &bodies, 0.0).total();
                assert_energy_bound(
                    current,
                    initial * if restitution == 1.0 { 1.02 } else { 1.0 },
                    &case,
                    tick,
                );
            }
            assert!(contacted, "{case} missed the floor");
            if restitution < 1.0 {
                assert!(
                    energy3(&world, &bodies, 0.0).total() < initial,
                    "{case} did not dissipate energy"
                );
            } else {
                assert!(
                    world.body_velocity(body).unwrap().0.y > 0.0,
                    "{case} did not rebound"
                );
            }
        }
    }
}

#[cfg(feature = "articulation")]
#[test]
fn passivity_unpowered_articulation_soft_limits_and_floor_3d() {
    use baryx::foundation::math::{atan2, clamp_f32, max_f32};
    use d3::{
        ArticulationJoint, ArticulationSoftLimit, ArticulationTree, Base, JointState, LinkBody,
        Transform3,
    };

    let mut world = d3::World3d::try_with_config(-Vec3::Y * GRAVITY, passive_config()).unwrap();
    floor3(&mut world, 0.0, 0.6, 0.0);
    let root = Transform3 {
        p: Vec3::Y * 1.38,
        ..Transform3::IDENTITY
    };
    let mut tree = ArticulationTree::new(Base::Fixed, root).unwrap();
    let upper = LinkBody::from_diagonal(1.0, -Vec3::Y * 0.45, Vec3::splat(0.06));
    let lower = LinkBody::from_diagonal(0.8, -Vec3::Y * 0.5, Vec3::splat(0.04));
    let hinge_min = 0.48;
    let hinge_max = 1.4;
    let swing_limit = 0.65;
    let spring = ArticulationSoftLimit::new(3.0, 0.35);
    let hinge = tree
        .add_link(
            0,
            Transform3::IDENTITY,
            upper,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: Some((hinge_min, hinge_max)),
                drive: None,
            },
            JointState {
                position: 1.05,
                ..Default::default()
            },
        )
        .unwrap();
    let ball = tree
        .add_link(
            hinge,
            Transform3 {
                p: -Vec3::Y * 0.85,
                ..Transform3::IDENTITY
            },
            lower,
            ArticulationJoint::Spherical {
                swing_limit: Some(swing_limit),
                twist_limit: None,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    tree.set_joint_soft_limit(hinge, spring).unwrap();
    tree.set_joint_soft_limit(ball, spring).unwrap();
    let tree_id = world.create_articulation(tree).unwrap();
    let hinge = world.articulation_link(tree_id, hinge).unwrap();
    let ball = world.articulation_link(tree_id, ball).unwrap();
    let radius = 0.12;
    let mut collider = d3::ShapeDesc3d::new(ball3(radius));
    collider.local_transform.p = lower.com;
    world.attach_articulation_shape(ball, collider).unwrap();

    let measure = |world: &d3::World3d| {
        let angle = world.articulation_joint_state(hinge).unwrap().position;
        let axis = world
            .articulation_joint_state(ball)
            .unwrap()
            .orientation
            .rotate(Vec3::X);
        let swing = atan2(axis.cross(Vec3::X).length(), axis.x);
        let hinge_error = angle - clamp_f32(angle, hinge_min, hinge_max);
        let swing_error = max_f32(swing - swing_limit, 0.0);
        let elastic =
            0.5 * spring.stiffness * (hinge_error * hinge_error + swing_error * swing_error);
        let mechanical: f32 = [(hinge, upper), (ball, lower)]
            .into_iter()
            .map(|(link, mass)| {
                let pose = world.articulation_link_pose(link).unwrap();
                let twist = world.articulation_link_velocity(link).unwrap();
                assert!(pose.p.is_finite() && pose.q.is_finite());
                assert!(twist.linear.is_finite() && twist.angular.is_finite());
                let offset = pose.q.rotate(mass.com);
                let velocity = twist.linear + twist.angular.cross(offset);
                let spin = pose.q.conjugate().rotate(twist.angular);
                mass.mass * GRAVITY * (pose.p.y + offset.y)
                    + 0.5
                        * (mass.mass * velocity.length_squared()
                            + spin.dot(mass.inertia.mul_vec3(spin)))
            })
            .sum();
        (mechanical + elastic, elastic)
    };
    let (initial, _) = measure(&world);
    let mut loaded_stop = false;
    let mut impacted = false;
    let mut downward_near_floor = false;
    for tick in 1..=180 {
        step3(&mut world);
        let (total, elastic) = measure(&world);
        assert_energy_bound(total, initial * 1.02, "3D articulation", tick);
        loaded_stop |= elastic > 1e-4;
        let pose = world.articulation_link_pose(ball).unwrap();
        let offset = pose.q.rotate(lower.com);
        let bottom = (pose.p + offset).y - radius;
        let twist = world.articulation_link_velocity(ball).unwrap();
        let vertical_speed = (twist.linear + twist.angular.cross(offset)).y;
        downward_near_floor |= bottom < 0.07 && vertical_speed < -0.2;
        impacted |= downward_near_floor && bottom.abs() < 0.02 && vertical_speed > -0.05;
    }
    assert!(loaded_stop, "articulation never exercised a compliant stop");
    assert!(
        impacted,
        "distal collider never decelerated against the floor"
    );
}

#[cfg(feature = "softbody")]
#[test]
fn passivity_unpowered_cloth_floor_impact_3d() {
    use baryx::softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};

    let mut world = d3::World3d::try_with_config(-Vec3::Y * GRAVITY, passive_config()).unwrap();
    floor3(&mut world, 0.0, 0.8, 0.0);
    let mass = 0.15;
    let asset = SoftBodyAsset3d::cloth_grid_with_options(4, 4, 0.2, mass, 0.0, 0.0, 0.0, Some(&[]))
        .unwrap();
    let mut cloth = SoftBodyController3d::new(
        asset,
        d3::BodyPose3d::new(
            Vec3::Y * 1.3,
            Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2 - 0.2),
        ),
        SoftBodyConfig3d {
            damping: 0.0,
            aerodynamic_drag: 0.0,
            aerodynamic_lift: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    let measure = |cloth: &SoftBodyController3d| {
        let mut energy = Energy {
            kinetic: 0.0,
            potential: 0.0,
        };
        for particle in 0..cloth.particle_count() {
            let position = cloth.particle_position(particle).unwrap();
            let velocity = cloth.particle_velocity(particle).unwrap();
            assert!(position.is_finite() && velocity.is_finite());
            energy.potential += mass * GRAVITY * position.y;
            energy.kinetic += 0.5 * mass * velocity.length_squared();
        }
        energy
    };
    let initial = measure(&cloth).total();
    let mut impact = None;
    for tick in 1..=180 {
        cloth.step(&mut world, DT).unwrap();
        world.validate_invariants().unwrap();
        assert!(world.events().quarantined.is_empty());
        let total = measure(&cloth).total();
        assert_energy_bound(total, initial + 1e-3, "cloth drop", tick);
        if cloth
            .manifold()
            .particle_contacts()
            .iter()
            .any(|contact| !contact.is_sensor && contact.impulse.y > 0.0)
        {
            impact.get_or_insert(tick);
        }
        if impact.is_some() {
            assert!(
                total < initial,
                "cloth impact, tick {tick}: energy {total} >= {initial}"
            );
        }
    }
    assert!(
        impact.is_some_and(|tick| tick < 60),
        "cloth never hit the floor: {impact:?}"
    );
    assert_energy_bound(
        measure(&cloth).total(),
        initial * 0.1,
        "3D cloth after impact",
        180,
    );
}

#[track_caller]
fn assert_elapsed(started: Instant, budget: Duration, case: &str) {
    let elapsed = started.elapsed();
    assert!(
        elapsed < budget,
        "{case} took {elapsed:?}, budget {budget:?}"
    );
}

#[test]
fn anti_dos_all_coincident_broadphase_bomb_2d_and_3d() {
    const COUNT: usize = 192;
    const PAIRS: usize = COUNT * (COUNT - 1) / 2;
    let started = Instant::now();
    let build = || {
        let mut world2 = d2::World2d::try_with_config(Vec2::ZERO, passive_config()).unwrap();
        let mut world3 = d3::World3d::try_with_config(Vec3::ZERO, passive_config()).unwrap();
        let mut shapes2 = Vec::with_capacity(COUNT);
        let mut shapes3 = Vec::with_capacity(COUNT);
        for _ in 0..COUNT {
            let body2 = world2
                .create_body(d2::BodyDesc2d::dynamic_at(Vec2::ZERO))
                .unwrap();
            let body3 = world3
                .create_body(d3::BodyDesc3d::dynamic_at(Vec3::ZERO))
                .unwrap();
            shapes2.push(
                world2
                    .attach_shape(body2, d2::ShapeDesc2d::new(ball2(0.5)))
                    .unwrap(),
            );
            shapes3.push(
                world3
                    .attach_shape(body3, d3::ShapeDesc3d::new(ball3(0.5)))
                    .unwrap(),
            );
        }
        world2.sync_queries().unwrap();
        world3.sync_queries().unwrap();
        (world2, world3, shapes2, shapes3)
    };
    let (mut world2, mut world3, mut shapes2, mut shapes3) = build();
    let hit2 = world2
        .cast_ray(
            d2::Ray2d {
                origin: -Vec2::X * 2.0,
                dir: Vec2::X,
                max_t: 4.0,
            },
            d2::CollisionFilter::ALL,
        )
        .unwrap()
        .unwrap();
    let hit3 = world3
        .cast_ray(
            d3::Ray3d {
                origin: -Vec3::X * 2.0,
                dir: Vec3::X,
                max_t: 4.0,
            },
            d3::CollisionFilter::ALL,
        )
        .unwrap()
        .unwrap();
    assert!(shapes2.contains(&hit2.shape_id) && (hit2.t - 1.5).abs() < 1e-5);
    assert!(shapes3.contains(&hit3.shape_id) && (hit3.t - 1.5).abs() < 1e-5);
    let mut overlaps = Vec::new();
    world2
        .overlap_shape(
            &ball2(0.25),
            d2::Transform2::IDENTITY,
            d2::CollisionFilter::ALL,
            &mut overlaps,
        )
        .unwrap();
    overlaps.sort_unstable();
    shapes2.sort_unstable();
    assert_eq!(overlaps, shapes2);
    overlaps.clear();
    world3
        .overlap_shape(
            &ball3(0.25),
            d3::BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            d3::CollisionFilter::ALL,
            &mut overlaps,
        )
        .unwrap();
    overlaps.sort_unstable();
    shapes3.sort_unstable();
    assert_eq!(overlaps, shapes3);
    world2.validate_invariants().unwrap();
    world3.validate_invariants().unwrap();

    assert_eq!(world2.count_awake_candidate_pairs_up_to(PAIRS), Ok(PAIRS));
    assert_eq!(world3.count_awake_candidate_pairs_up_to(PAIRS), Ok(PAIRS));
    for _ in 0..2 {
        step2(&mut world2);
        step3(&mut world3);
    }
    assert_eq!((world2.step_index(), world3.step_index()), (2, 2));

    let (mut world2, mut world3, _, _) = build();
    let before2 = world2.state_digest(DigestMode::ExactInternal).unwrap();
    let before3 = world3.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        world2.validate_rollback_capacity(COUNT, COUNT, 64, 1),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        world3.validate_rollback_capacity(COUNT, COUNT, 64, 1),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        world2.state_digest(DigestMode::ExactInternal).unwrap(),
        before2
    );
    assert_eq!(
        world3.state_digest(DigestMode::ExactInternal).unwrap(),
        before3
    );
    world2
        .reserve_rollback_capacity(COUNT, COUNT, 64, 1)
        .unwrap();
    world3
        .reserve_rollback_capacity(COUNT, COUNT, 64, 1)
        .unwrap();
    let reserved2_digest = world2.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        world2.step(DT),
        Err(PhysicsError::CapacityExceeded),
        "2D step must reject the 18,336-pair broadphase bomb under a 64-pair rollback cap"
    );
    assert_eq!(
        world2.state_digest(DigestMode::ExactInternal).unwrap(),
        reserved2_digest,
        "2D failed broadphase-bomb step must atomically preserve exact internal state"
    );
    let reserved3_digest = world3.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        world3.step(DT),
        Err(PhysicsError::CapacityExceeded),
        "3D step must reject the 18,336-pair broadphase bomb under a 64-pair rollback cap"
    );
    assert_eq!(
        world3.state_digest(DigestMode::ExactInternal).unwrap(),
        reserved3_digest,
        "3D failed broadphase-bomb step must atomically preserve exact internal state"
    );
    world2.validate_invariants().unwrap();
    world3.validate_invariants().unwrap();
    assert_elapsed(started, WORK_LIMIT, "coincident 2D/3D broadphases");
}

#[test]
fn anti_dos_degenerate_hull_point_clouds_2d_and_3d() {
    let started = Instant::now();
    for (case, expected) in [
        ("duplicates", Some(false)),
        ("collinear", Some(false)),
        ("coplanar", Some(true)),
        ("nearly coplanar", None),
    ] {
        let points3: Vec<_> = (0..2000)
            .map(|index| {
                let column = (index % 50) as f32;
                let row = (index / 50) as f32;
                match case {
                    "duplicates" => Vec3::ONE,
                    "collinear" => Vec3::new(1.0, 2.0, -1.0) * (index as f32 / 64.0),
                    "coplanar" => Vec3::new(column, row, 0.0),
                    _ => Vec3::new(column, row, ((index * 97) % 29) as f32 * 1e-6),
                }
            })
            .collect();
        let points2: Vec<_> = points3
            .iter()
            .map(|pos| Vec2::new(pos.x, if expected.is_none() { pos.z } else { pos.y }))
            .collect();
        match d2::ConvexPolygon2d::try_from_points(&points2, 0.0) {
            Ok(polygon) => {
                assert_ne!(expected, Some(false), "unexpected 2D polygon from {case}");
                polygon.validate().unwrap();
                assert!(polygon.vertices().len() >= 3);
            }
            Err(err) => {
                assert_eq!(err, PhysicsError::DegenerateShape, "2D {case}");
                assert_ne!(
                    expected,
                    Some(true),
                    "2D plane-filling points should form a polygon"
                );
            }
        }
        match d3::ConvexHull3d::try_from_points(&points3, 0.0) {
            Ok(hull) => {
                assert!(expected.is_none(), "unexpected 3D solid from {case}");
                assert!(hull.vertices().len() >= 4 && hull.faces().len() >= 4);
                d3::Shape3d::ConvexHull(hull.into()).validate().unwrap();
            }
            Err(err) => assert_eq!(err, PhysicsError::DegenerateShape, "3D {case}"),
        }
    }
    assert_elapsed(started, WORK_LIMIT, "degenerate convex point clouds");
}

#[test]
fn anti_dos_coincident_trimesh_bvh_and_vhacd() {
    let started = Instant::now();
    let triangle = [
        Vec3::new(-2.0, 0.0, -2.0),
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, -2.0),
    ];
    let degenerate = vec![[0, 0, 0]; 4000];
    assert!(matches!(
        d3::TriMesh3d::try_new(triangle.to_vec(), degenerate.clone()),
        Err(PhysicsError::DegenerateShape)
    ));
    let coincident = d3::TriMesh3d::try_new(triangle.to_vec(), vec![[0, 1, 2]; 4000]).unwrap();
    assert_eq!(coincident.indices().len(), 4000);
    assert_eq!(coincident.original_subshape_id(3999), Some(3999));

    let modes: &[SimdMode] = {
        #[cfg(target_arch = "x86_64")]
        {
            &[SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Avx2]
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            &[SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto]
        }
    };
    let build_mesh_worlds = |target: &d3::TriMesh3d| -> Vec<d3::World3d> {
        modes
            .iter()
            .map(|&simd_mode| {
                let config = d3::SolverConfig {
                    simd_mode,
                    ..passive_config()
                };
                let mut world = d3::World3d::try_with_config(Vec3::ZERO, config).unwrap();
                let body = world
                    .create_body(d3::BodyDesc3d::static_at(Vec3::ZERO))
                    .unwrap();
                world
                    .attach_shape(
                        body,
                        d3::ShapeDesc3d::new(d3::Shape3d::TriMesh(target.clone().into())),
                    )
                    .unwrap();
                world.sync_queries().unwrap();
                world.validate_invariants().unwrap();
                world
            })
            .collect()
    };

    // Exercise all-hits collection directly on the 4,000 coincident triangles across all SIMD modes.
    let coincident_worlds = build_mesh_worlds(&coincident);
    let coincident_ray = d3::Ray3d {
        origin: Vec3::new(0.0, 2.0, 0.0),
        dir: -Vec3::Y,
        max_t: 4.0,
    };
    let coincident_samples: Vec<_> = coincident_worlds
        .iter()
        .map(|world| {
            let mut ids = Vec::with_capacity(4000);
            let nearest = world
                .cast_ray_with_collector(coincident_ray, d3::CollisionFilter::ALL, |hit| {
                    ids.push((hit.subshape_id, hit.t.to_bits(), hit.back_face));
                    true
                })
                .unwrap()
                .unwrap();
            assert_eq!(nearest.subshape_id, 0);
            ids.sort_unstable_by_key(|h| h.0);
            assert_eq!(ids.len(), 4000);
            for (expected_id, &(id, time, back_face)) in ids.iter().enumerate() {
                assert_eq!(id as usize, expected_id);
                assert!((f64::from_bits(time) - 2.0).abs() < 1e-5 && !back_face);
            }
            ids
        })
        .collect();
    for (mode, sample) in modes.iter().zip(&coincident_samples).skip(1) {
        assert_eq!(
            sample, &coincident_samples[0],
            "4000-coincident all-hits mismatch: Scalar4 vs {mode:?}"
        );
    }

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for sheet in 0..1000 {
        let first = sheet * 3;
        vertices.extend(triangle.map(|vertex| vertex + Vec3::Y * (sheet as f32 / 32.0)));
        indices.push([first, first + 1, first + 2]);
    }
    let mut with_degenerate = indices.clone();
    with_degenerate.extend_from_slice(&degenerate[..3000]);
    let mesh = d3::TriMesh3d::try_new(vertices.clone(), with_degenerate).unwrap();
    assert_eq!(mesh.indices().len(), 1000);

    let worlds = build_mesh_worlds(&mesh);
    for index in 0..256 {
        let ray = d3::Ray3d {
            origin: Vec3::new(
                ((index % 16) as f32 - 7.5) / 32.0,
                32.0,
                ((index / 16) as f32 - 7.5) / 32.0,
            ),
            dir: -Vec3::Y,
            max_t: 33.0,
        };
        let samples: Vec<_> = worlds
            .iter()
            .map(|world| {
                let mut hits = Vec::with_capacity(1000);
                let nearest = world
                    .cast_ray_with_collector(ray, d3::CollisionFilter::ALL, |hit| {
                        hits.push((
                            hit.subshape_id,
                            hit.t.to_bits(),
                            [
                                hit.point.x,
                                hit.point.y,
                                hit.point.z,
                                hit.normal.x,
                                hit.normal.y,
                                hit.normal.z,
                            ]
                            .map(f32::to_bits),
                            hit.back_face,
                        ));
                        true
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(nearest.subshape_id, 999, "ray {index}");
                hits.sort_unstable_by_key(|hit| hit.0);
                assert_eq!(hits.len(), 1000, "ray {index}");
                for (sheet, &(id, time, _, back_face)) in hits.iter().enumerate() {
                    assert_eq!(id as usize, sheet, "ray {index}");
                    assert!(
                        (f64::from_bits(time) - (32.0 - sheet as f64 / 32.0)).abs() < 1e-5
                            && !back_face,
                        "ray {index}, sheet {sheet}"
                    );
                }
                hits
            })
            .collect();
        for (mode, sample) in modes.iter().zip(&samples).skip(1) {
            assert_eq!(sample, &samples[0], "ray {index}: Scalar4 vs {mode:?}");
        }
    }
    #[cfg(feature = "vhacd")]
    {
        use baryx::vhacd::{FillMode, VhacdParams, decompose_mesh};
        let params = VhacdParams {
            resolution: 16,
            max_voxels: 4096,
            max_convex_hulls: 2,
            fill_mode: FillMode::SurfaceOnly,
            ..Default::default()
        };
        assert!(matches!(
            decompose_mesh(&triangle, &degenerate, &params),
            Err(PhysicsError::DegenerateShape)
        ));
        let output = decompose_mesh(&vertices, &indices, &params).unwrap();
        assert!(!output.hulls.is_empty() && output.hulls.len() <= params.max_convex_hulls);
        let grid_size: usize = output
            .grid_dims
            .into_iter()
            .map(|dim| dim as usize)
            .product();
        assert!(
            output.voxel_count > 0
                && output.voxel_count <= grid_size
                && grid_size <= params.max_voxels
        );
    }
    assert_elapsed(
        started,
        WORK_LIMIT,
        "coincident and stacked triangle workloads",
    );
}

#[test]
fn anti_dos_book_spine_sphere_contact() {
    let mut vertices = vec![Vec3::ZERO, Vec3::X];
    let mut indices = Vec::new();
    for i in 0..10_000 {
        vertices.push(Vec3::new(0., 1., i as f32 * 0.0001));
        indices.push([0, 1, i + 2]);
    }
    let mesh = d3::TriMesh3d::try_new(vertices, indices).unwrap();
    assert_eq!(mesh.indices().len(), 10_000);
    let mut world = d3::World3d::try_with_config(Vec3::ZERO, passive_config()).unwrap();
    let hub = world
        .create_body(d3::BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(hub, d3::ShapeDesc3d::new(d3::Shape3d::TriMesh(mesh.into())))
        .unwrap();
    let sphere = world
        .create_body(d3::BodyDesc3d::dynamic_at(Vec3::new(-0.1, -0.1, 0.1)))
        .unwrap();
    world
        .attach_shape(sphere, d3::ShapeDesc3d::new(ball3(0.25)))
        .unwrap();
    let start = Instant::now();
    world.step(DT).unwrap();
    assert_elapsed(start, Duration::from_millis(100), "book spine contact");
    assert!(world.stats().contact_point_count > 0);
    assert!(world.events().quarantined.is_empty());
    world.validate_invariants().unwrap();
}

#[test]
fn anti_dos_distinct_radii_halo_index_cook_and_load() {
    const N: usize = 4000;
    let mut vertices = Vec::with_capacity(3 * N);
    let mut indices = Vec::with_capacity(N);
    for i in 0..N {
        let j = vertices.len() as u32;
        vertices.extend([Vec3::ZERO, Vec3::X, Vec3::Y * (0.01 + i as f32 * 1e-6)]);
        indices.push([j, j + 1, j + 2]);
    }
    let ghosts = vec![[Vec3::X, Vec3::ZERO, -Vec3::Y]; N];
    let start = Instant::now();
    let mesh = d3::TriMesh3d::try_new_with_ghost_halo(vertices, indices, ghosts).unwrap();
    let blob = d3::CookedMeshBlob::cook(&mesh);
    let loaded = blob.verify_and_load().unwrap();
    assert_elapsed(start, Duration::from_secs(2), "distinct radii halo index");
    assert_eq!(loaded.indices().len(), N);
    assert_eq!(d3::CookedMeshBlob::cook(&loaded), blob);
}

#[test]
fn anti_dos_ccd_corner_trap_oscillation_2d_and_3d() {
    let started = Instant::now();
    let mut world2 = d2::World2d::try_with_config(Vec2::ZERO, passive_config()).unwrap();
    let mut world3 = d3::World3d::try_with_config(Vec3::ZERO, passive_config()).unwrap();
    for sign in [-1.0, 1.0] {
        for axis in [Vec2::X, Vec2::Y] {
            let body = world2
                .create_body(d2::BodyDesc2d::static_at(axis * (sign * 0.75)))
                .unwrap();
            let mut wall = d2::ShapeDesc2d::new(box2(Vec2::splat(0.9) - axis * 0.75));
            wall.friction = 0.0;
            wall.restitution = 1.0;
            world2.attach_shape(body, wall).unwrap();
        }
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            let body = world3
                .create_body(d3::BodyDesc3d::static_at(axis * (sign * 0.75)))
                .unwrap();
            let mut wall = d3::ShapeDesc3d::new(box3(Vec3::splat(0.9) - axis * 0.75));
            wall.friction = 0.0;
            wall.restitution = 1.0;
            world3.attach_shape(body, wall).unwrap();
        }
    }
    let mut desc2 = d2::BodyDesc2d::dynamic_at(Vec2::ZERO);
    desc2.is_bullet = true;
    desc2.linear_velocity = Vec2::splat(500.0 / Vec2::splat(1.0).length());
    let mut desc3 = d3::BodyDesc3d::dynamic_at(Vec3::ZERO);
    desc3.is_bullet = true;
    desc3.linear_velocity = Vec3::splat(500.0 / Vec3::ONE.length());
    let bullet2 = world2.create_body(desc2).unwrap();
    let bullet3 = world3.create_body(desc3).unwrap();
    let mut round2 = d2::ShapeDesc2d::new(ball2(0.125));
    let mut round3 = d3::ShapeDesc3d::new(ball3(0.125));
    round2.restitution = 1.0;
    round3.restitution = 1.0;
    round2.friction = 0.0;
    round3.friction = 0.0;
    world2.attach_shape(bullet2, round2).unwrap();
    world3.attach_shape(bullet3, round3).unwrap();
    let start2 = world2.body_velocity(bullet2).unwrap().0;
    let start3 = world3.body_velocity(bullet3).unwrap().0;
    let mut prev2 = start2;
    let mut prev3 = start3;
    let (mut flips2, mut flips3) = (0usize, 0usize);
    let (mut active_ticks2, mut active_ticks3) = (0usize, 0usize);
    for tick in 1..=30 {
        step2(&mut world2);
        step3(&mut world3);
        let pose2 = world2.body_transform(bullet2).unwrap();
        let pose3 = world3.body_transform(bullet3).unwrap();
        let (velocity2, spin2) = world2.body_velocity(bullet2).unwrap();
        let (velocity3, spin3) = world3.body_velocity(bullet3).unwrap();
        assert!(
            pose2.p.is_finite()
                && pose2.q.is_finite()
                && velocity2.is_finite()
                && spin2.is_finite()
        );
        assert!(
            pose3.p.is_finite()
                && pose3.q.is_finite()
                && velocity3.is_finite()
                && spin3.is_finite()
        );
        assert!(
            [pose2.p.x, pose2.p.y]
                .into_iter()
                .all(|coord| coord.abs() < 0.6),
            "2D bullet escaped at tick {tick}: {pose2:?}"
        );
        assert!(
            [pose3.p.x, pose3.p.y, pose3.p.z]
                .into_iter()
                .all(|coord| coord.abs() < 0.6),
            "3D bullet escaped at tick {tick}: {pose3:?}"
        );
        flips2 +=
            usize::from(prev2.x * velocity2.x < 0.0) + usize::from(prev2.y * velocity2.y < 0.0);
        flips3 += usize::from(prev3.x * velocity3.x < 0.0)
            + usize::from(prev3.y * velocity3.y < 0.0)
            + usize::from(prev3.z * velocity3.z < 0.0);
        active_ticks2 +=
            usize::from(!world2.events().contacts.is_empty() || (velocity2 - prev2).length() > 1.0);
        active_ticks3 +=
            usize::from(!world3.events().contacts.is_empty() || (velocity3 - prev3).length() > 1.0);
        prev2 = velocity2;
        prev3 = velocity3;
        if tick == 1 {
            assert!(
                (velocity2 - start2).length() > 1.0,
                "2D bullet never reached its corner"
            );
            assert!(
                (velocity3 - start3).length() > 1.0,
                "3D bullet never reached its corner"
            );
        }
    }
    assert!(
        flips2 >= 4 && active_ticks2 >= 4,
        "2D corner trap stopped oscillating: flips={flips2} active_ticks={active_ticks2}"
    );
    assert!(
        flips3 >= 4 && active_ticks3 >= 4,
        "3D corner trap stopped oscillating: flips={flips3} active_ticks={active_ticks3}"
    );
    assert_eq!((world2.step_index(), world3.step_index()), (30, 30));
    assert_elapsed(started, WORK_LIMIT, "2D/3D CCD corner traps");
}

#[test]
fn anti_dos_high_degree_hub_coloring_2d_and_3d() {
    const SPOKES: usize = 64;
    let started = Instant::now();
    let run = |simd_mode, workers| {
        let config = d2::SolverConfig {
            simd_mode,
            ..passive_config()
        };
        let mut world2 = d2::World2d::try_with_config(Vec2::ZERO, config).unwrap();
        let mut world3 = d3::World3d::try_with_config(Vec3::ZERO, config).unwrap();
        let hub2 = world2
            .create_body(d2::BodyDesc2d::dynamic_at(Vec2::ZERO))
            .unwrap();
        let hub3 = world3
            .create_body(d3::BodyDesc3d::dynamic_at(Vec3::ZERO))
            .unwrap();
        let mut hub_shape2 = d2::ShapeDesc2d::new(ball2(0.1));
        let mut hub_shape3 = d3::ShapeDesc3d::new(ball3(0.1));
        hub_shape2.density = SPOKES as f32;
        hub_shape3.density = SPOKES as f32;
        world2.attach_shape(hub2, hub_shape2).unwrap();
        world3.attach_shape(hub3, hub_shape3).unwrap();
        let mut spokes = Vec::new();
        let radius = 4.0;
        for index in 0..SPOKES {
            let (sin, cos) = sin_cos(std::f32::consts::TAU * index as f32 / SPOKES as f32);
            let radial2 = Vec2::new(cos, sin);
            let radial3 = Vec3::new(cos, sin, 0.0);
            let speed = 0.4 + index as f32 / SPOKES as f32;
            let mut desc2 = d2::BodyDesc2d::dynamic_at(radial2 * radius);
            desc2.linear_velocity = radial2 * speed;
            let mut desc3 = d3::BodyDesc3d::dynamic_at(radial3 * radius);
            desc3.linear_velocity = radial3 * speed;
            let spoke2 = world2.create_body(desc2).unwrap();
            let spoke3 = world3.create_body(desc3).unwrap();
            world2
                .attach_shape(spoke2, d2::ShapeDesc2d::new(ball2(0.1)))
                .unwrap();
            world3
                .attach_shape(spoke3, d3::ShapeDesc3d::new(ball3(0.1)))
                .unwrap();
            world2
                .create_joint(d2::JointDesc2d::distance(
                    hub2,
                    spoke2,
                    Vec2::ZERO,
                    Vec2::ZERO,
                    radius,
                ))
                .unwrap();
            world3
                .create_joint(d3::JointDesc3d::distance(
                    hub3,
                    spoke3,
                    d3::JointFrame3d::default(),
                    radius,
                    radius,
                ))
                .unwrap();
            spokes.push((spoke2, spoke3));
        }
        let (mut degree2, mut degree3) = (0, 0);
        world2.visit_joints(|_, joint| {
            assert_eq!(joint.body_a, hub2);
            degree2 += 1;
        });
        world3.visit_joints(|_, joint| {
            assert_eq!(joint.body_a, hub3);
            degree3 += 1;
        });
        assert_eq!((degree2, degree3), (SPOKES, SPOKES));
        let scheduler = ScopedThreadScheduler::new(workers);
        let mut trace = Vec::new();
        for _ in 0..30 {
            world2.step_with_scheduler(DT, &scheduler).unwrap();
            world3.step_with_scheduler(DT, &scheduler).unwrap();
            world2.validate_invariants().unwrap();
            world3.validate_invariants().unwrap();
            assert!(
                world2.events().quarantined.is_empty() && world3.events().quarantined.is_empty()
            );
            trace.push([
                world2.state_digest(DigestMode::ExactInternal).unwrap(),
                world3.state_digest(DigestMode::ExactInternal).unwrap(),
            ]);
        }
        let center2 = world2.body_transform(hub2).unwrap().p;
        let center3 = world3.body_transform(hub3).unwrap().p;
        for (spoke2, spoke3) in spokes {
            let length2 = (world2.body_transform(spoke2).unwrap().p - center2).length();
            let length3 = (world3.body_transform(spoke3).unwrap().p - center3).length();
            assert!(
                (length2 - radius).abs() < 0.05 && (length3 - radius).abs() < 0.05,
                "unconstrained spoke: 2D {length2}, 3D {length3}"
            );
        }
        trace
    };
    let reference = run(SimdMode::Scalar4, 1);
    let checks: &[(SimdMode, usize)] = {
        #[cfg(target_arch = "x86_64")]
        {
            &[
                (SimdMode::Scalar4, 4),
                (SimdMode::Scalar4, 8),
                (SimdMode::Wide4, 1),
                (SimdMode::Wide4, 4),
                (SimdMode::Avx2, 1),
                (SimdMode::Avx2, 8),
            ]
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            &[
                (SimdMode::Scalar4, 4),
                (SimdMode::Scalar4, 8),
                (SimdMode::Wide4, 1),
                (SimdMode::Wide4, 4),
            ]
        }
    };
    for &(mode, workers) in checks {
        let actual = run(mode, workers);
        assert_eq!(actual.len(), reference.len());
        for (tick, (actual, expected)) in actual.iter().zip(&reference).enumerate() {
            assert_eq!(
                actual,
                expected,
                "tick {}, {mode:?}, {workers} workers (2D, 3D)",
                tick + 1
            );
        }
    }
    assert_elapsed(started, WORK_LIMIT, "2D/3D overflow-color hub solves");
}

mod archive_limits {
    use super::*;
    use baryx::delta::{
        DELTA_HEADER_LEN, DeltaDecoder3d, DeltaFrame3d, DeltaLimits, encode_delta_3d,
    };
    use baryx::foundation::binary::{
        BinaryLimits, BinaryReader, WorldKind, decode_frame, encode_frame,
    };
    use baryx::foundation::error::BinaryLimitKind;
    use baryx::foundation::hash::CanonicalHasher;
    use baryx::recording::{
        RecordingArchive, RecordingFrame, RecordingLimits, decode_recording, encode_recording,
    };

    const ARCHIVE_LIMIT: Duration = Duration::from_millis(250);
    const OVERSIZED: [u64; 2] = [u64::MAX, 10_000_000];
    const DELTA_CHECKSUMS: [[u8; 32]; 2] = [
        [
            0xc4, 0xcd, 0x40, 0xe0, 0x45, 0x81, 0xb4, 0xb4, 0xc2, 0xb9, 0x43, 0xb4, 0x18, 0xbf,
            0x5d, 0x3f, 0x34, 0x9b, 0x4e, 0x6d, 0x7e, 0xb7, 0xa7, 0x7d, 0x4b, 0x86, 0xd7, 0x00,
            0x10, 0x7e, 0xc6, 0x42,
        ],
        [
            0x7c, 0x27, 0x7e, 0x67, 0x3a, 0x59, 0xff, 0x64, 0x67, 0xb7, 0xde, 0xda, 0x32, 0x0a,
            0x72, 0xe5, 0x15, 0x22, 0xe6, 0x08, 0x60, 0xb0, 0xc7, 0x34, 0x2c, 0x35, 0xed, 0x57,
            0x15, 0x9b, 0x9a, 0xe4,
        ],
    ];

    fn world_fixture(bytes: &[u8], kind: WorldKind, count: u64) -> Vec<u8> {
        let frame = decode_frame(bytes, kind, BinaryLimits::default()).unwrap();
        let mut reader = BinaryReader::new(frame.payload);
        let mut payload = frame.payload.to_vec();
        let mut patched = false;
        while reader.remaining() != 0 {
            let tag = reader.bytes(4).unwrap();
            reader.bytes(4).unwrap();
            let len = usize::try_from(reader.u64().unwrap()).unwrap();
            let start = payload.len() - reader.remaining();
            let section = reader.bytes(len).unwrap();
            let offset = match (kind, tag) {
                (WorldKind::World2d, b"BODY") => 0,
                (WorldKind::World3d, b"STAT") => {
                    let config_len = u64::from_le_bytes(section[20..28].try_into().unwrap());
                    28 + usize::try_from(config_len).unwrap() + 4 + 8
                }
                _ => continue,
            };
            assert_eq!(
                u64::from_le_bytes(section[offset..offset + 8].try_into().unwrap()),
                1
            );
            payload[start + offset..start + offset + 8].copy_from_slice(&count.to_le_bytes());
            patched = true;
            break;
        }
        assert!(patched, "missing {kind:?} body count");
        let mut out = Vec::new();
        encode_frame(&mut out, kind, frame.required_capabilities, &payload).unwrap();
        out
    }

    #[track_caller]
    fn reject<T>(
        case: &str,
        error: PhysicsError,
        decode: impl FnOnce() -> Result<T, PhysicsError>,
    ) {
        let started = Instant::now();
        let result = decode();
        assert_elapsed(started, ARCHIVE_LIMIT, case);
        assert_eq!(result.err(), Some(error), "{case}");
    }

    fn count_error(kind: BinaryLimitKind, limit: usize, count: u64) -> PhysicsError {
        match usize::try_from(count) {
            Ok(requested) => PhysicsError::BinaryLimitExceeded {
                kind,
                limit,
                requested,
            },
            Err(_) => PhysicsError::CapacityExceeded,
        }
    }

    fn reject_mesh_count(valid_bytes: &[u8], count: u64, limits: BinaryLimits) {
        const DIRECTORY_START: usize = 52;
        const ENTRY_BYTES: usize = 16;
        let mut bytes = valid_bytes.to_vec();
        let directory_count = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) as usize;
        let directory_end = DIRECTORY_START + ENTRY_BYTES * directory_count;
        let leaf_entry = bytes[DIRECTORY_START..directory_end]
            .as_chunks::<ENTRY_BYTES>()
            .0
            .iter()
            .find(|entry| &entry[..4] == b"LEAF")
            .unwrap();
        let leaf_start = u32::from_le_bytes(leaf_entry[4..8].try_into().unwrap()) as usize;
        assert_eq!(&bytes[leaf_start..leaf_start + 4], &1_u32.to_le_bytes());
        let wire_count = u32::try_from(count).unwrap_or(u32::MAX);
        bytes[leaf_start..leaf_start + 4].copy_from_slice(&wire_count.to_le_bytes());
        let mut hash = CanonicalHasher::new("BARYXMSH.v1");
        let domain = b"BARYXMSH.v1\0";
        assert_eq!(&bytes[directory_end..directory_end + domain.len()], domain);
        for chunk in bytes[directory_end + domain.len()..].as_chunks::<4>().0 {
            hash.push_u32(u32::from_le_bytes(*chunk));
        }
        bytes[16..48].copy_from_slice(&hash.finalize());
        let expected = if wire_count == u32::MAX {
            PhysicsError::BinaryMalformed
        } else {
            count_error(BinaryLimitKind::Triangles, limits.max_triangles, count)
        };
        reject("BARYXMSH original triangle count", expected, || {
            d3::CookedMeshBlob::load_bytes_with_limits(&bytes, limits)
        });
    }

    #[test]
    fn anti_dos_binary_archive_length_bombs() {
        let binary_limits = BinaryLimits {
            max_total_bytes: 4096,
            max_bodies: 4,
            max_shapes: 4,
            max_vertices: 16,
            max_triangles: 8,
            ..BinaryLimits::default()
        };
        let recording_limits = RecordingLimits {
            max_total_bytes: 4096,
            max_frames: 4,
            ..RecordingLimits::default()
        };
        let delta_limits = DeltaLimits {
            max_total_bytes: 4096,
            max_bodies: 4,
            max_removed: 4,
        };
        let mut world2 = d2::World2d::new();
        let mut world3 = d3::World3d::new();
        world2
            .create_body(d2::BodyDesc2d::dynamic_at(Vec2::Y))
            .unwrap();
        world3
            .create_body(d3::BodyDesc3d::dynamic_at(Vec3::Y))
            .unwrap();
        step2(&mut world2);
        step3(&mut world3);
        let original2 = world2.state_digest(DigestMode::ExactInternal).unwrap();
        let original3 = world3.state_digest(DigestMode::ExactInternal).unwrap();
        let mut bytes2 = Vec::new();
        let mut bytes3 = Vec::new();
        world2.encode_binary_state(&mut bytes2).unwrap();
        world3.encode_binary_state(&mut bytes3).unwrap();
        d2::World2d::new()
            .decode_binary_state_with_limits(&bytes2, binary_limits)
            .unwrap();
        d3::World3d::new()
            .decode_binary_state_with_limits(&bytes3, binary_limits)
            .unwrap();

        let mesh =
            d3::TriMesh3d::try_new(vec![Vec3::ZERO, Vec3::X, Vec3::Z], vec![[0, 1, 2]]).unwrap();
        let mesh = d3::CookedMeshBlob::cook(&mesh);
        mesh.verify_and_load_with_limits(binary_limits).unwrap();
        let mut recording = Vec::new();
        encode_recording(
            &RecordingArchive {
                world_kind: WorldKind::World3d,
                fixed_dt: DT,
                label: String::new(),
                frames: vec![RecordingFrame::new(world3.step_index(), original3)],
            },
            &mut recording,
        )
        .unwrap();
        decode_recording(&recording, recording_limits).unwrap();
        let mut delta = Vec::new();
        encode_delta_3d(&DeltaFrame3d::default(), &mut delta).unwrap();
        let decoder = DeltaDecoder3d::default().with_limits(delta_limits);
        assert!(
            baryx::delta::decode_delta_3d(&delta, delta_limits)
                .unwrap()
                .bodies
                .is_empty()
        );

        for (count, checksum) in OVERSIZED.into_iter().zip(DELTA_CHECKSUMS) {
            let bad2 = world_fixture(&bytes2, WorldKind::World2d, count);
            let bad3 = world_fixture(&bytes3, WorldKind::World3d, count);
            let body_error = count_error(BinaryLimitKind::Bodies, binary_limits.max_bodies, count);
            reject("BARYXWLD 2D body count", body_error, || {
                world2.decode_binary_state_with_limits(&bad2, binary_limits)
            });
            assert_eq!(
                world2.state_digest(DigestMode::ExactInternal).unwrap(),
                original2
            );
            reject("BARYXWLD 3D body count", body_error, || {
                world3.decode_binary_state_with_limits(&bad3, binary_limits)
            });
            assert_eq!(
                world3.state_digest(DigestMode::ExactInternal).unwrap(),
                original3
            );

            reject_mesh_count(mesh.to_bytes(), count, binary_limits);

            let mut bad_rec = recording.clone();
            bad_rec[21..29].copy_from_slice(&count.to_le_bytes());
            reject(
                "BARYXREC frame count",
                count_error(BinaryLimitKind::Frames, recording_limits.max_frames, count),
                || decode_recording(&bad_rec, recording_limits),
            );

            let mut bad_delta = delta.clone();
            bad_delta[36..44].copy_from_slice(&count.to_le_bytes());
            bad_delta[60..DELTA_HEADER_LEN].copy_from_slice(&checksum);
            reject(
                "BARYXDLT body count",
                count_error(BinaryLimitKind::Bodies, delta_limits.max_bodies, count),
                || decoder.apply_delta(&mut world3, &bad_delta),
            );
            assert_eq!(
                world3.state_digest(DigestMode::ExactInternal).unwrap(),
                original3
            );

            #[cfg(feature = "vhacd")]
            reject_vhacd_count(count, binary_limits);
        }
        world2.validate_invariants().unwrap();
        world3.validate_invariants().unwrap();
    }

    #[cfg(feature = "vhacd")]
    fn reject_vhacd_count(count: u64, limits: BinaryLimits) {
        use baryx::vhacd::{VhacdOutput, decode_cooked_hulls_with_limits, encode_cooked_hulls};

        let hull = d3::ConvexHull3d::try_from_points(&[Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z], 0.0)
            .unwrap();
        let mut bytes = encode_cooked_hulls(&VhacdOutput {
            hulls: vec![hull],
            voxel_count: 0,
            grid_dims: [0; 3],
            voxel_size: 0.0,
            total_volume: 1.0 / 6.0,
            total_concavity: 0.0,
        })
        .unwrap();
        decode_cooked_hulls_with_limits(&bytes, limits).unwrap();
        let wire_count = u32::try_from(count).unwrap_or(u32::MAX);
        bytes[16..20].copy_from_slice(&wire_count.to_le_bytes());
        let end = bytes.len() - 32;
        let mut hash = CanonicalHasher::new("BARYXVHC.v1");
        let (chunks, tail) = bytes[..end].as_chunks::<4>();
        for chunk in chunks {
            hash.push_u32(u32::from_le_bytes(*chunk));
        }
        if !tail.is_empty() {
            let mut padded = [0; 4];
            padded[..tail.len()].copy_from_slice(tail);
            hash.push_u32(u32::from_le_bytes(padded));
        }
        hash.push_u64(end as u64);
        bytes[end..].copy_from_slice(&hash.finalize());
        reject(
            "BARYXVHC hull count",
            count_error(
                BinaryLimitKind::Shapes,
                limits.max_shapes,
                u64::from(wire_count),
            ),
            || decode_cooked_hulls_with_limits(&bytes, limits),
        );
    }
}
