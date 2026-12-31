//! Standalone immune lock-in regressions guarding invariants across 2D & 3D.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
use std::sync::atomic::{AtomicBool, Ordering};

use baryx::core::solver_sets::{BodyType, SolverConfig};
use baryx::d2::{
    BodyDesc2d, Box2d, Capsule2d, Circle2d, CollisionFilter, ContactContext2d, JointDesc2d,
    PhysicsHooks2d, QueryFilter2d, Ray2d, Shape2d, ShapeDesc2d, SolverContact2d, Vec2, World2d,
};
use baryx::d3::{
    BodyDesc3d, Box3d, Capsule3d, ConvexHull3d, Cylinder3d, JointDesc3d, JointFrame3d,
    PhysicsError, PhysicsHooks3d, Quat, Shape3d, ShapeDesc3d, SolverContact3d, Sphere3d,
    TaperedCapsule3d, Transform3, Vec3, World3d,
};
use baryx::foundation::simd::SimdMode;
use baryx::geom3d::collide_shapes_3d;
use baryx::math::{abs_f32, max_f32, min_f32, sqrt_f32};

use super::{DT, GRAVITY_2D, GRAVITY_3D};

// 34. Upstream: Box2D #1005 (NP-07)
#[test]
fn box2d_1005_zero_length_capsule_and_replace_shape_2d() {
    let mut world = World2d::try_with_config(
        GRAVITY_2D,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap())),
        )
        .unwrap();

    let body = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 1.0)))
        .unwrap();
    let sid = world
        .attach_shape(
            body,
            ShapeDesc2d::new(Shape2d::Capsule(
                Capsule2d::try_vertical(0.5, 0.25).unwrap(),
            )),
        )
        .unwrap();

    for _ in 0..10 {
        world.step(DT).unwrap();
    }

    // Collapse capsule to zero length (a == b) via replace_shape.
    let zero_cap = Shape2d::Capsule(Capsule2d::try_vertical(0.0, 0.25).unwrap());
    let circle_ref = Shape2d::Circle(Circle2d::try_new(0.25).unwrap());
    let mp_cap = zero_cap.compute_mass_properties(1.0);
    let mp_cir = circle_ref.compute_mass_properties(1.0);
    assert!(abs_f32(mp_cap.mass - mp_cir.mass) < 1e-5);
    assert!(abs_f32(mp_cap.inertia - mp_cir.inertia) < 1e-5);

    world.replace_shape(sid, zero_cap).unwrap();
    for _ in 0..60 {
        world.step(DT).unwrap();
    }
    world.sync_queries().unwrap();
    let tf = world.body_transform(body).unwrap();
    let (v, w) = world.body_velocity(body).unwrap();
    assert!(tf.p.is_finite() && v.is_finite() && w.is_finite());
    assert!(
        abs_f32(tf.p.y - 0.25) < 0.02,
        "zero-length capsule y={}",
        tf.p.y
    );

    // Raycast, shape cast, and point projection onto the zero-length capsule must be finite.
    let ray_hit = world
        .cast_ray(
            Ray2d {
                origin: Vec2::new(tf.p.x - 2.0, tf.p.y),
                dir: Vec2::X,
                max_t: 4.0,
            },
            QueryFilter2d::ALL,
        )
        .unwrap()
        .expect("raycast missed zero-length capsule");
    assert!(ray_hit.t.is_finite() && ray_hit.normal.is_finite());
    let proj = world
        .project_point(
            Vec2::new(tf.p.x + 1.0, tf.p.y),
            f32::INFINITY,
            QueryFilter2d::ALL,
        )
        .unwrap()
        .expect("project_point missed zero-length capsule");
    assert!(proj.point.is_finite());
}

// 35. Upstream: Rapier #1089 (SL-09)
#[test]
fn rapier_1089_symmetric_head_on_elastic_boxes_zero_torque_2d_3d() {
    // 2D symmetric head-on elastic boxes.
    {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                enable_sleeping: false,
                restitution_threshold: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut da = BodyDesc2d::dynamic_at(Vec2::new(-1.05, 0.0));
        da.linear_velocity = Vec2::new(2.0, 0.0);
        let a = w.create_body(da).unwrap();
        let mut db = BodyDesc2d::dynamic_at(Vec2::new(1.05, 0.0));
        db.linear_velocity = Vec2::new(-2.0, 0.0);
        let b = w.create_body(db).unwrap();
        let mut sd = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap()));
        sd.friction = 0.0;
        sd.restitution = 1.0;
        w.attach_shape(a, sd.clone()).unwrap();
        w.attach_shape(b, sd).unwrap();

        for _ in 0..30 {
            w.step(DT).unwrap();
        }
        let (va, wa) = w.body_velocity(a).unwrap();
        let (vb, wb) = w.body_velocity(b).unwrap();
        assert!(
            va.x <= -1.95 && vb.x >= 1.95,
            "Rapier #1089 2D rebound lost energy: va={va:?} vb={vb:?}"
        );
        assert!(
            abs_f32(wa) < 1e-4 && abs_f32(wb) < 1e-4,
            "Rapier #1089 2D symmetric impact induced torque: wa={wa} wb={wb}"
        );
    }

    // 3D symmetric head-on elastic boxes.
    {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                restitution_threshold: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut da = BodyDesc3d::dynamic_at(Vec3::new(-1.05, 0.0, 0.0));
        da.linear_velocity = Vec3::new(2.0, 0.0, 0.0);
        let a = w.create_body(da).unwrap();
        let mut db = BodyDesc3d::dynamic_at(Vec3::new(1.05, 0.0, 0.0));
        db.linear_velocity = Vec3::new(-2.0, 0.0, 0.0);
        let b = w.create_body(db).unwrap();
        let mut sd = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        sd.friction = 0.0;
        sd.restitution = 1.0;
        w.attach_shape(a, sd.clone()).unwrap();
        w.attach_shape(b, sd).unwrap();

        for _ in 0..30 {
            w.step(DT).unwrap();
        }
        let (va, wa) = w.body_velocity(a).unwrap();
        let (vb, wb) = w.body_velocity(b).unwrap();
        assert!(
            va.x <= -1.90 && vb.x >= 1.90,
            "Rapier #1089 3D rebound lost energy: va={va:?} vb={vb:?}"
        );
        assert!(
            wa.length() < 1e-3 && wb.length() < 1e-3,
            "Rapier #1089 3D symmetric impact induced torque: wa={wa:?} wb={wb:?}"
        );
    }
}

// 36. Upstream: Box3D #175 (LC-05)
#[test]
fn box3d_175_pre_solve_reject_then_accept_contact_recycle_2d_3d() {
    struct ToggleHook2d(AtomicBool);
    impl PhysicsHooks2d for ToggleHook2d {
        fn modify_solver_contacts(&self, _pair: ContactContext2d, out: &mut SolverContact2d) {
            if self.0.load(Ordering::Relaxed) {
                out.enabled = false;
            }
        }
    }

    struct ToggleHook3d(AtomicBool);
    impl PhysicsHooks3d for ToggleHook3d {
        fn modify_solver_contacts(&self, contact: &mut SolverContact3d) {
            if self.0.load(Ordering::Relaxed) {
                contact.enabled = false;
            }
        }
    }

    // 2D reject tick 1 -> accept ticks 2..30.
    {
        let mut w = World2d::try_with_config(
            GRAVITY_2D,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        w.attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap())),
        )
        .unwrap();
        let ball = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.25)))
            .unwrap();
        let mut ball_sd = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.25).unwrap()));
        ball_sd.enable_contact_hooks = true;
        w.attach_shape(ball, ball_sd).unwrap();

        let hook = ToggleHook2d(AtomicBool::new(true));
        w.step_with_hooks(DT, &baryx::d2::InlineScheduler, &hook)
            .unwrap();
        hook.0.store(false, Ordering::Relaxed);
        for _ in 0..30 {
            w.step_with_hooks(DT, &baryx::d2::InlineScheduler, &hook)
                .unwrap();
        }
        let y = w.body_transform(ball).unwrap().p.y;
        assert!(
            y >= 0.23,
            "Box3D #175 2D: ball tunneled after pre_solve re-enable: y={y}"
        );
    }

    // 3D reject tick 1 -> accept ticks 2..30.
    {
        let mut w = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(10.0, 0.5, 10.0)).unwrap(),
            )),
        )
        .unwrap();
        let ball = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.25, 0.0)))
            .unwrap();
        let mut ball_sd = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
        ball_sd.enable_contact_hooks = true;
        w.attach_shape(ball, ball_sd).unwrap();

        let hook = ToggleHook3d(AtomicBool::new(true));
        w.step_with_hooks(DT, &baryx::d3::InlineScheduler, &hook)
            .unwrap();
        hook.0.store(false, Ordering::Relaxed);
        for _ in 0..30 {
            w.step_with_hooks(DT, &baryx::d3::InlineScheduler, &hook)
                .unwrap();
        }
        let y = w.body_transform(ball).unwrap().p.y;
        assert!(
            y >= 0.23,
            "Box3D #175 3D: sphere tunneled after pre_solve re-enable: y={y}"
        );
    }
}

// 37. Upstream: Rapier #1092, Box2D #962, Box3D #164 (LC-07)
#[test]
fn rapier_1092_box2d_962_disabled_jointed_body_not_solved_at_origin_2d_3d() {
    // 2D: disabling jointed body A at (10, 10) must NOT yank B at (12, 10) toward origin.
    {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let a = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(10.0, 10.0)))
            .unwrap();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(12.0, 10.0)))
            .unwrap();
        let sd = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap()));
        w.attach_shape(a, sd.clone()).unwrap();
        w.attach_shape(b, sd).unwrap();
        w.create_joint(JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 2.0))
            .unwrap();

        for _ in 0..5 {
            w.step(DT).unwrap();
        }
        w.set_body_enabled(a, false).unwrap();
        for _ in 0..20 {
            w.step(DT).unwrap();
        }
        let pb = w.body_transform(b).unwrap().p;
        assert!(
            (pb - Vec2::new(12.0, 10.0)).length() < 1e-4,
            "Rapier #1092 2D: disabled peer yanked B toward origin: {pb:?}"
        );

        // Static-Kinematic joint disable/enable/Dynamic churn.
        let s = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let k = w
            .create_body(BodyDesc2d::kinematic_at(Vec2::new(2.0, 0.0)))
            .unwrap();
        w.attach_shape(
            k,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
        )
        .unwrap();
        w.create_joint(JointDesc2d::weld(s, k, Vec2::new(2.0, 0.0), Vec2::ZERO))
            .unwrap();
        w.set_body_enabled(k, false).unwrap();
        w.step(DT).unwrap();
        w.set_body_enabled(k, true).unwrap();
        w.step(DT).unwrap();
        w.set_body_type(k, BodyType::Dynamic).unwrap();
        w.step(DT).unwrap();
        assert!(w.body_transform(k).unwrap().p.is_finite());
    }

    // 3D: identical contract.
    {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let a = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(10.0, 10.0, 0.0)))
            .unwrap();
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(12.0, 10.0, 0.0)))
            .unwrap();
        let sd = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap()));
        w.attach_shape(a, sd.clone()).unwrap();
        w.attach_shape(b, sd).unwrap();
        w.create_joint(JointDesc3d::distance(
            a,
            b,
            JointFrame3d::default(),
            2.0,
            2.0,
        ))
        .unwrap();

        for _ in 0..5 {
            w.step(DT).unwrap();
        }
        w.set_body_enabled(a, false).unwrap();
        for _ in 0..20 {
            w.step(DT).unwrap();
        }
        let pb = w.body_transform(b).unwrap().p;
        assert!(
            (pb - Vec3::new(12.0, 10.0, 0.0)).length() < 1e-4,
            "Rapier #1092 3D: disabled peer yanked B toward origin: {pb:?}"
        );
    }
}

// 38. Upstream: Rapier #754, Box2D #967 (CQ-05, C5)
#[test]
fn rapier_754_ccd_respects_ignore_pair_and_filters_2d_3d() {
    // 2D CCD filter + ignore_body_pair + Dynamic->Static wall conversion.
    {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let mut bdesc = BodyDesc2d::dynamic_at(Vec2::ZERO);
        bdesc.is_bullet = true;
        bdesc.linear_velocity = Vec2::new(200.0, 0.0);
        let bullet = w.create_body(bdesc).unwrap();
        let mut bsd = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.2).unwrap()));
        bsd.filter = CollisionFilter::new(1, 1);
        w.attach_shape(bullet, bsd).unwrap();

        // Wall 1 at x=2: mismatched layer mask (2, 2).
        let w1 = w
            .create_body(BodyDesc2d::static_at(Vec2::new(2.0, 0.0)))
            .unwrap();
        let mut sd1 = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.1, 2.0)).unwrap()));
        sd1.filter = CollisionFilter::new(2, 2);
        w.attach_shape(w1, sd1).unwrap();

        // Wall 2 at x=4: excluded via ignore_body_pair.
        let w2 = w
            .create_body(BodyDesc2d::static_at(Vec2::new(4.0, 0.0)))
            .unwrap();
        w.attach_shape(
            w2,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.1, 2.0)).unwrap())),
        )
        .unwrap();
        w.ignore_body_pair(bullet, w2).unwrap();

        // Wall 3 at x=6: created Dynamic then converted to Static before firing (Box2D #967).
        let w3 = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(6.0, 0.0)))
            .unwrap();
        w.attach_shape(
            w3,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.1, 2.0)).unwrap())),
        )
        .unwrap();
        w.set_body_type(w3, BodyType::Static).unwrap();

        for _ in 0..8 {
            w.step(DT).unwrap();
        }
        let x = w.body_transform(bullet).unwrap().p.x;
        assert!(
            x > 4.2 && x < 6.0,
            "Rapier #754 / Box2D #967 2D: bullet stopped on filtered wall or tunneled converted static wall: x={x}"
        );
    }

    // 3D CCD filter + ignore_body_pair + solid target wall.
    {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let mut bdesc = BodyDesc3d::dynamic_at(Vec3::ZERO);
        bdesc.is_bullet = true;
        bdesc.linear_velocity = Vec3::new(250.0, 0.0, 0.0);
        let bullet = w.create_body(bdesc).unwrap();
        let mut bsd = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.15).unwrap()));
        bsd.filter = CollisionFilter::new(1, 1);
        w.attach_shape(bullet, bsd).unwrap();

        let w1 = w
            .create_body(BodyDesc3d::static_at(Vec3::new(2.0, 0.0, 0.0)))
            .unwrap();
        let mut sd1 = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.1, 2.0, 2.0)).unwrap(),
        ));
        sd1.filter = CollisionFilter::new(2, 2);
        w.attach_shape(w1, sd1).unwrap();

        let w2 = w
            .create_body(BodyDesc3d::static_at(Vec3::new(4.0, 0.0, 0.0)))
            .unwrap();
        w.attach_shape(
            w2,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.1, 2.0, 2.0)).unwrap(),
            )),
        )
        .unwrap();
        w.ignore_body_pair(bullet, w2).unwrap();

        let w3 = w
            .create_body(BodyDesc3d::static_at(Vec3::new(6.0, 0.0, 0.0)))
            .unwrap();
        w.attach_shape(
            w3,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.1, 2.0, 2.0)).unwrap(),
            )),
        )
        .unwrap();

        for _ in 0..6 {
            w.step(DT).unwrap();
        }
        let x = w.body_transform(bullet).unwrap().p.x;
        assert!(
            x > 4.2 && x < 6.0,
            "Rapier #754 3D: bullet stopped on filtered wall or tunneled solid wall: x={x}"
        );
    }
}

// 39. Upstream: Box3D #215 (S8)
#[test]
fn box3d_215_turning_platform_heavy_boxes_3d() {
    let mut world = World3d::try_with_config(
        GRAVITY_3D,
        SolverConfig {
            enable_sleeping: false,
            substeps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let plat = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::ZERO))
        .unwrap();
    let mut psd = ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.25, 5.0).unwrap()));
    psd.friction = 0.8;
    world.attach_shape(plat, psd).unwrap();

    let mut boxes = Vec::new();
    for sx in [-2.0_f32, 2.0] {
        let b = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(sx, 0.75, 0.0)))
            .unwrap();
        let mut bsd = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        bsd.density = 25.0;
        bsd.friction = 0.8;
        world.attach_shape(b, bsd).unwrap();
        boxes.push(b);
    }

    let omega = 1.0_f32;
    for tick in 1..=240 {
        let angle = (tick as f32) * DT * omega;
        world
            .set_kinematic_target(plat, Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, angle))
            .unwrap();
        world.step(DT).unwrap();
    }

    for (idx, &b) in boxes.iter().enumerate() {
        let p = world.body_transform(b).unwrap().p;
        let radial = sqrt_f32(p.x * p.x + p.z * p.z);
        assert!(
            abs_f32(radial - 2.0) < 0.08,
            "Box3D #215: heavy box {idx} slipped radially on turntable: r={radial} p={p:?}"
        );
        assert!(
            abs_f32(p.y - 0.75) < 0.02,
            "Box3D #215: vertical drift on turntable: y={}",
            p.y
        );
    }
}

// 40. Upstream: Box3D #225 (N8)
#[test]
fn box3d_225_thin_slab_and_extreme_coord_hull_cooking() {
    let mut state = 12345_u64;
    let mut next_unit = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((state >> 40) as f32) / 16_777_216.0) * 2.0 - 1.0
    };

    let base_pts: Vec<Vec3> = (0..128)
        .map(|_| Vec3::new(next_unit() * 5.0, next_unit(), next_unit() * 5.0))
        .collect();

    for &(thickness, scale, must_succeed) in &[
        (0.05_f32, 1.0_f32, true),
        (0.01, 1.0, true),
        (0.05, 500.0, true),
        (1e-6, 1.0, false),
    ] {
        let pts: Vec<Vec3> = base_pts
            .iter()
            .map(|p| Vec3::new(p.x * scale, p.y * (thickness * 0.5) * scale, p.z * scale))
            .collect();
        let res = ConvexHull3d::try_from_points(&pts, 0.0);
        if must_succeed {
            let hull = res.unwrap_or_else(|e| {
                panic!("Box3D #225: thin slab thickness={thickness} scale={scale} failed: {e:?}")
            });
            assert!(hull.vertices().len() >= 4 && hull.faces().len() >= 4);
            let max_violation = hull
                .planes()
                .iter()
                .map(|pl| pts.iter().map(|&p| pl.separation(p)).fold(0.0_f32, max_f32))
                .fold(0.0_f32, max_f32);
            assert!(
                max_violation <= 0.05 * scale,
                "Box3D #225: hull plane violation {max_violation} at scale={scale}"
            );
        } else {
            assert!(
                matches!(res, Err(PhysicsError::DegenerateShape) | Ok(_)),
                "Box3D #225: extreme sliver produced unexpected error: {res:?}"
            );
        }
    }
}

// 41. Upstream: Jolt #2262, Jolt #2261, Jolt #2276 (N2)
#[test]
fn jolt_2262_short_capsule_and_cylinder_on_huge_floor_3d() {
    let huge_floor = Shape3d::Box(Box3d::try_new(Vec3::new(100.0, 1.0, 100.0)).unwrap());
    let floor_tf = Transform3 {
        p: Vec3::new(0.0, -1.0, 0.0),
        q: Quat::IDENTITY,
    };
    let cases = [
        (
            "short_capsule",
            Shape3d::Capsule(Capsule3d::try_vertical(0.0031, 0.0088).unwrap()),
            Transform3::IDENTITY,
        ),
        (
            "tilted_short_capsule",
            Shape3d::Capsule(Capsule3d::try_vertical(0.0031, 0.0088).unwrap()),
            Transform3 {
                p: Vec3::ZERO,
                q: Quat::from_axis_angle(Vec3::new(1.0, 0.0, -1.0).normalize_or_zero(), 1e-4),
            },
        ),
        (
            "short_tapered_capsule",
            Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(0.0031, 0.0088, 0.007).unwrap()),
            Transform3::IDENTITY,
        ),
        (
            "flat_short_cylinder",
            Shape3d::Cylinder(Cylinder3d::try_new(0.0031, 0.0088).unwrap()),
            Transform3 {
                p: Vec3::ZERO,
                q: Quat::from_axis_angle(Vec3::Z, 0.98 * FRAC_PI_2),
            },
        ),
        (
            "tilted_cylinder",
            Shape3d::Cylinder(Cylinder3d::try_new(0.02, 0.02).unwrap()),
            Transform3 {
                p: Vec3::ZERO,
                q: Quat::from_axis_angle(Vec3::Z, FRAC_PI_4),
            },
        ),
    ];

    for (name, shape, tf) in cases {
        let m = collide_shapes_3d(&huge_floor, floor_tf, &shape, tf, 0.02, SimdMode::Scalar4);
        assert!(
            m.point_count >= 1,
            "Jolt #2262: {name} missed huge static floor"
        );
        let max_r = 0.05_f32;
        for pt in m.points.iter().take(m.point_count as usize) {
            let p_floor = floor_tf.transform_point(pt.local_anchor_a);
            let p_shape = tf.transform_point(pt.local_anchor_b);
            let horiz = max_f32(abs_f32(p_floor.x), abs_f32(p_floor.z));
            assert!(
                horiz <= max_r && abs_f32(p_floor.y) <= 0.02 && p_shape.length() <= max_r,
                "Jolt #2262: {name} emitted far-out contact point! p_floor={p_floor:?} p_shape={p_shape:?}"
            );
        }
    }
    let _ = min_f32(0.0, 1.0);
}
