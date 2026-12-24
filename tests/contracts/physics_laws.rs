//! Analytical physics conservation laws across 2D, 3D, and optional `f64-world`.

use baryx::d2::{BodyDesc2d, Box2d, Circle2d, Shape2d, ShapeDesc2d, SolverConfig, World2d};
use baryx::d3::{BodyDesc3d, Box3d, Shape3d, ShapeDesc3d, Sphere3d, World3d};
use baryx::foundation::math::{Vec2, Vec3};

use crate::DT;

#[test]
fn elastic_collision_conserves_momentum_and_respects_energy_bound_2d_and_3d() {
    // 2D head-on equal-mass elastic impact in zero gravity.
    let cfg = SolverConfig {
        enable_sleeping: false,
        restitution_threshold: 0.0,
        ..Default::default()
    };
    let mut w2 = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
    let mut da = BodyDesc2d::dynamic_at(Vec2::new(-1.5, 0.0));
    da.linear_velocity = Vec2::new(6.0, 0.0);
    let mut db = BodyDesc2d::dynamic_at(Vec2::new(1.5, 0.0));
    db.linear_velocity = Vec2::new(-2.0, 0.0);
    let a = w2.create_body(da).unwrap();
    let b = w2.create_body(db).unwrap();
    let mut sd = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
    sd.restitution = 1.0;
    sd.friction = 0.0;
    w2.attach_shape(a, sd.clone()).unwrap();
    w2.attach_shape(b, sd).unwrap();

    let p_init = 6.0_f32 + (-2.0_f32);
    let ke_init = 0.5 * (36.0_f32 + 4.0_f32);
    for _ in 0..45 {
        w2.step_default(DT).unwrap();
    }
    let (va, _) = w2.body_velocity(a).unwrap();
    let (vb, _) = w2.body_velocity(b).unwrap();
    assert!(
        (va.x + vb.x - p_init).abs() < 1e-3,
        "2D momentum drift: {} vs {p_init}",
        va.x + vb.x
    );
    let ke_final = 0.5 * (va.length_squared() + vb.length_squared());
    assert!(
        ke_final <= ke_init * 1.005,
        "2D passive energy gain: {ke_final} > {ke_init}"
    );
    assert!(
        va.x < vb.x,
        "2D spheres should have exchanged velocities: va={} vb={}",
        va.x,
        vb.x
    );

    // 3D head-on equal-mass elastic impact in zero gravity.
    let mut w3 = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
    let mut da3 = BodyDesc3d::dynamic_at(Vec3::new(-1.5, 0.0, 0.0));
    da3.linear_velocity = Vec3::new(6.0, 0.0, 0.0);
    let mut db3 = BodyDesc3d::dynamic_at(Vec3::new(1.5, 0.0, 0.0));
    db3.linear_velocity = Vec3::new(-2.0, 0.0, 0.0);
    let a3 = w3.create_body(da3).unwrap();
    let b3 = w3.create_body(db3).unwrap();
    let mut sd3 = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    sd3.restitution = 1.0;
    sd3.friction = 0.0;
    w3.attach_shape(a3, sd3.clone()).unwrap();
    w3.attach_shape(b3, sd3).unwrap();

    for _ in 0..45 {
        w3.step(DT).unwrap();
    }
    let (va3, _) = w3.body_velocity(a3).unwrap();
    let (vb3, _) = w3.body_velocity(b3).unwrap();
    assert!(
        (va3.x + vb3.x - p_init).abs() < 1e-3,
        "3D momentum drift: {} vs {p_init}",
        va3.x + vb3.x
    );
    let ke3_final = 0.5 * (va3.length_squared() + vb3.length_squared());
    assert!(
        ke3_final <= ke_init * 1.005,
        "3D passive energy gain: {ke3_final} > {ke_init}"
    );
    assert!(
        va3.x < vb3.x,
        "3D spheres should have exchanged velocities: va={} vb={}",
        va3.x,
        vb3.x
    );
}

#[test]
fn coulomb_friction_stops_sliding_box_2d_and_3d() {
    let cfg = SolverConfig {
        enable_sleeping: false,
        ..Default::default()
    };

    // 2D sliding box with mu = 0.5, g = 9.81, v0 = 4.0 -> stops around t = v0/(mu*g) ~= 0.82s (~50 ticks).
    let mut w2 = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();
    let f2 = w2
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    let mut fsd2 = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(50.0, 0.5)).unwrap()));
    fsd2.friction = 0.5;
    w2.attach_shape(f2, fsd2).unwrap();
    let mut b2d = BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5));
    b2d.linear_velocity = Vec2::new(4.0, 0.0);
    let b2 = w2.create_body(b2d).unwrap();
    let mut bsd2 = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap()));
    bsd2.friction = 0.5;
    w2.attach_shape(b2, bsd2).unwrap();
    for _ in 0..90 {
        w2.step_default(DT).unwrap();
    }
    let (v2, _) = w2.body_velocity(b2).unwrap();
    let p2 = w2.body_transform(b2).unwrap().p;
    assert!(
        v2.length() < 0.05,
        "2D box should have stopped under friction: v={v2:?}"
    );
    // Analytical stopping distance d = v0^2 / (2*mu*g) = 16 / 9.81 ~= 1.63 m.
    assert!(
        (p2.x - 1.63).abs() < 0.25,
        "2D friction stopping distance drift: x={}",
        p2.x
    );

    // 3D sliding box with identical parameters.
    let mut w3 = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), cfg).unwrap();
    let f3 = w3
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    let mut fsd3 = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(50.0, 0.5, 10.0)).unwrap(),
    ));
    fsd3.friction = 0.5;
    w3.attach_shape(f3, fsd3).unwrap();
    let mut b3d = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
    b3d.linear_velocity = Vec3::new(4.0, 0.0, 0.0);
    let b3 = w3.create_body(b3d).unwrap();
    let mut bsd3 = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    bsd3.friction = 0.5;
    w3.attach_shape(b3, bsd3).unwrap();
    for _ in 0..90 {
        w3.step(DT).unwrap();
    }
    let (v3, _) = w3.body_velocity(b3).unwrap();
    let p3 = w3.body_transform(b3).unwrap().p;
    assert!(
        v3.length() < 0.05,
        "3D box should have stopped under friction: v={v3:?}"
    );
    assert!(
        (p3.x - 1.63).abs() < 0.25,
        "3D friction stopping distance drift: x={}",
        p3.x
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn large_world_f64_50km_matches_origin_drop_precision() {
    use baryx::d3::World3dF64;
    use baryx::foundation::math::DVec3;

    let run = |offset: DVec3| {
        let mut w = World3dF64::new();
        let floor = w
            .create_body(BodyDesc3d::static_at(DVec3::new(
                offset.x,
                offset.y - 0.5,
                offset.z,
            )))
            .unwrap();
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(10.0, 0.5, 10.0)).unwrap(),
            )),
        )
        .unwrap();
        let b = w
            .create_body(BodyDesc3d::dynamic_at(DVec3::new(
                offset.x,
                offset.y + 2.0,
                offset.z,
            )))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
        for _ in 0..90 {
            w.step(DT).unwrap();
        }
        let p = w.body_transform(b).unwrap().p;
        Vec3::new(
            (p.x - offset.x) as f32,
            (p.y - offset.y) as f32,
            (p.z - offset.z) as f32,
        )
    };

    let origin_rel = run(DVec3::ZERO);
    let far_rel = run(DVec3::new(50_000.0, 0.0, -50_000.0));
    let delta = (far_rel - origin_rel).length();
    assert!(
        delta < 1e-4,
        "50 km f64 world drop diverged from origin by {delta} m"
    );
}
