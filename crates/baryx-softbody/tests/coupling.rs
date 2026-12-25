//! Dynamic, kinematic and pinned coupling checks.
#![forbid(unsafe_code)]
use baryx_3d::*;
use baryx_foundation::math::{max_f32, min_f32};
use baryx_softbody::*;

const DT: f32 = 1. / 120.;

fn body(w: &mut World3d, desc: BodyDesc3d, half: f32, density: f32) -> BodyId {
    let id = w.create_body(desc).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(half)).unwrap()));
    shape.density = density;
    w.attach_shape(id, shape).unwrap();
    id
}

fn point(w: &mut World3d, p: Vec3) -> SoftBodyController3d {
    let a = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO],
        vec![1.],
        vec![0.1],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    SoftBodyController3d::register(
        w,
        1,
        a,
        BodyPose3d::new(p, Quat::IDENTITY),
        SoftBodyConfig3d {
            damping: 0.,
            friction: 0.,
            collision_margin: 0.,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn off_center_contact_conserves_linear_and_angular_momentum() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let mut b = BodyDesc3d::dynamic_at(Vec3::ZERO);
    b.linear_velocity = Vec3::X;
    let id = body(&mut w, b, 0.5, 1.);
    let mut s = point(&mut w, Vec3::new(0.6, 0.25, 0.));
    s.step(&mut w, DT).unwrap();
    let (v, omega) = w.body_velocity(id).unwrap();
    let u = s.particle_velocities()[0];
    let linear = (v + u - Vec3::X).length();
    let angular = (omega.z / 6. - 0.25 * u.x).abs();
    println!("linear error={linear}, angular error={angular}, particle={u:?}");
    assert!(u.x > 0.1 && v.x < 0.9 && omega.z > 0.1);
    assert!(linear < 2e-5 && angular < 2e-5);
}

#[test]
fn pending_kinematic_target_pushes_particle() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let id = body(&mut w, BodyDesc3d::kinematic_at(Vec3::ZERO), 0.5, 1.);
    let mut s = point(&mut w, Vec3::X * 0.62);
    w.set_kinematic_target(id, Vec3::X * 0.05, Quat::IDENTITY)
        .unwrap();
    s.step(&mut w, DT).unwrap();
    assert!((s.particle_positions()[0].x - 0.65).abs() < 1e-4);
}

#[test]
fn pinned_trampoline_catches_and_returns_load() {
    for sphere in [false, true] {
        let mut w = World3d::new();
        let desc = BodyDesc3d::dynamic_at(Vec3::Y * 0.75);
        let id = if sphere {
            let id = w.create_body(desc).unwrap();
            let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.21).unwrap()));
            shape.density = 5.;
            w.attach_shape(id, shape).unwrap();
            id
        } else {
            body(&mut w, desc, 0.16, 6.)
        };
        // Signed dihedral bend compliance has SI units rad^2/(N*m) ~= isometric_m_per_N / spacing^2.
        let a = SoftBodyAsset3d::cloth_grid(11, 11, 0.14, 0.012, 0.00001, 0.05).unwrap();
        let pose = BodyPose3d::new(
            Vec3::new(-0.7, 0., 0.7),
            Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2),
        );
        let mut s = SoftBodyController3d::register(
            &mut w,
            1,
            a,
            pose,
            SoftBodyConfig3d {
                gravity_scale: 0.,
                iterations: 4,
                restitution: 0.15,
                ..Default::default()
            },
        )
        .unwrap();
        let start = s.particle_positions().to_vec();
        for (i, &p) in start.iter().enumerate() {
            if i % 11 == 0 || i % 11 == 10 || i >= 110 {
                s.set_particle_pin(i, p).unwrap();
            }
        }
        let (mut low, mut down, mut up, mut deflect, mut rebound) = (1f32, 0f32, 0f32, 0f32, 0f32);
        for _ in 0..100 {
            s.step(&mut w, DT).unwrap();
            low = min_f32(low, w.body_transform(id).unwrap().p.y);
            let v = w.body_velocity(id).unwrap().0.y;
            down = min_f32(down, v);
            up = max_f32(up, v);
            deflect = min_f32(deflect, s.particle_positions()[60].y);
            rebound = max_f32(rebound, s.particle_velocities()[60].y);
        }
        println!(
            "sphere={sphere}, min y={low}, vy={down}..{up}, deflection={deflect}, cloth rebound={rebound}"
        );
        assert!(down < -2. && up > 0.1 && low > -0.2 && deflect < -0.02 && rebound > 0.1);
    }
}

#[test]
fn cloth_corner_supports_a_swinging_box() {
    let mut w = World3d::new();
    let p = Vec3::new(0.1, -0.6, 0.);
    let mut desc = BodyDesc3d::dynamic_at(p);
    desc.linear_velocity = Vec3::Z * 1.5;
    let id = body(&mut w, desc, 0.035, 300.);
    let a = SoftBodyAsset3d::cloth_grid(2, 7, 0.1, 0.01, 0., 0.005).unwrap();
    let mut s = SoftBodyController3d::register(
        &mut w,
        1,
        a,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            iterations: 5,
            ..Default::default()
        },
    )
    .unwrap();
    s.attach_particle_to_body(13, id, Vec3::ZERO).unwrap();
    let (mut forward, mut back, mut gap) = (0f32, 0f32, 0f32);
    for _ in 0..140 {
        s.step(&mut w, DT).unwrap();
        let pos = w.body_transform(id).unwrap().p;
        let x = s.particle_positions()[13];
        forward = max_f32(forward, x.z);
        back = min_f32(back, x.z);
        gap = max_f32(gap, (x - pos).length());
        assert!(pos.y > -0.8);
    }
    println!("swing={back}..{forward}, gap={gap}");
    assert!(forward > 0.05 && back < -0.01 && gap < 0.01);
}

#[test]
fn rotating_kinematic_pin_reaches_the_prescribed_anchor() {
    let mut w = World3d::new();
    let id = body(&mut w, BodyDesc3d::kinematic_at(Vec3::ZERO), 0.1, 1.);
    let mut s = point(&mut w, Vec3::X);
    s.attach_particle_to_body(0, id, Vec3::X).unwrap();
    let q = Quat::from_axis_angle(Vec3::Z, 1.3);
    w.set_kinematic_target(id, Vec3::Y, q).unwrap();
    s.step(&mut w, DT).unwrap();
    assert!((s.particle_positions()[0] - Vec3::Y - q.rotate(Vec3::X)).length() < 1e-5);
}

#[test]
fn moving_box_pushes_a_hanging_sheet() {
    for dynamic in [false, true] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let start = Vec3::new(0.3, -0.35, -0.25);
        let mut desc = if dynamic {
            BodyDesc3d::dynamic_at(start)
        } else {
            BodyDesc3d::kinematic_at(start)
        };
        if dynamic {
            desc.linear_velocity = Vec3::Z * 1.2;
        }
        let id = body(&mut w, desc, 0.1, 500.);
        let asset = SoftBodyAsset3d::cloth_grid(7, 8, 0.1, 0.015, 1e-5, 0.004).unwrap();
        let mut s = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            Default::default(),
        )
        .unwrap();
        for tick in 1..=22 {
            if !dynamic {
                w.set_kinematic_target(id, start + Vec3::Z * (0.01 * tick as f32), Quat::IDENTITY)
                    .unwrap();
            }
            s.step(&mut w, DT).unwrap();
            let front = w.body_transform(id).unwrap().p.z + 0.1;
            let center = s.particle_positions()[31];
            assert!(
                center.z >= front + 0.035,
                "{dynamic}, {tick}, {center:?}, {front}"
            );
        }
        assert!(s.particle_positions()[31].z > 0.07);
        if dynamic {
            assert!(w.body_velocity(id).unwrap().0.z < 1.19);
        }
    }
}

#[test]
fn shared_free_fall_has_no_lateral_spurious_impulse() {
    let mut w = World3d::new();
    w.set_gravity(-Vec3::Y * 10.).unwrap();
    let body_id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    shape.density = 1.;
    w.attach_shape(body_id, shape).unwrap();
    let mut s = point(&mut w, Vec3::Y * 0.6);
    s.step_with_scheduler(&mut w, DT, &InlineScheduler).unwrap();
    let body_velocity = w.body_velocity(body_id).unwrap().0;
    assert!(body_velocity.x.abs() < 1e-4);
    assert!(s.particle_positions()[0].x.abs() < 1e-6);
}

#[test]
fn rotating_kinematic_bar_is_included_in_coupling_reach() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let body_id = w.create_body(BodyDesc3d::kinematic_at(Vec3::ZERO)).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(2., 0.1, 0.5)).unwrap(),
    ));
    shape.density = 1.;
    w.attach_shape(body_id, shape).unwrap();
    let mut s = point(&mut w, Vec3::new(1., 0.2, 0.));
    w.set_kinematic_target(body_id, Vec3::ZERO, Quat::from_axis_angle(Vec3::Z, 0.1))
        .unwrap();
    s.step(&mut w, DT).unwrap();
    assert!(s.particle_positions()[0].y > 0.2);
}
