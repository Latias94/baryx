//! Host-driven buoyancy, passivity and deterministic replay.
use baryx_3d::*;

fn water() -> BuoyancySurface3d {
    let mut f = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.).unwrap();
    f.linear_drag = 4.;
    f.angular_drag = 4.;
    f
}
fn cube() -> Shape3d {
    Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())
}
fn solid(s: Shape3d, density: f32) -> ShapeDesc3d {
    let mut desc = ShapeDesc3d::new(s);
    desc.density = density;
    desc
}
fn setup(shape: Shape3d, density: f32, y: f32, tilt: f32) -> (World3d, BodyId) {
    let mut w = World3d::new();
    let mut config = *w.config();
    // Sample the fluid once per gravity integration interval.
    config.substeps = 1;
    w.set_config(config).unwrap();
    let mut desc = BodyDesc3d::dynamic_at(Vec3::Y * y);
    desc.rotation = Quat::from_axis_angle(Vec3::Z, tilt);
    let id = w.create_body(desc).unwrap();
    w.attach_shape(id, solid(shape, density)).unwrap();
    (w, id)
}
fn tick(w: &mut World3d, id: BodyId, fluid: &BuoyancySurface3d) {
    const DT: f32 = 1. / 120.;
    w.apply_buoyancy_impulse(id, fluid, DT).unwrap();
    w.step(DT).unwrap();
}

#[test]
fn archimedes_equilibrium_and_sinking() {
    #[cfg(feature = "std")]
    crate::measure();
    let (mut w, id) = setup(cube(), 500., 0.35, 0.);
    let (mut sphere, ball) = setup(
        Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()),
        156.25,
        0.8,
        0.,
    );
    let (mut heavy, sinker) = setup(cube(), 2000., 0., 0.);
    for _ in 0..1200 {
        tick(&mut w, id, &water());
        tick(&mut sphere, ball, &water());
        tick(&mut heavy, sinker, &water());
    }
    let y = w.body_transform(id).unwrap().p.y;
    let fraction = w.query_buoyancy(id, &water()).unwrap().submerged_fraction;
    // With R=1, h=1/2 displaces exactly 5/32 of the sphere.
    let h = 1. - sphere.body_transform(ball).unwrap().p.y;
    eprintln!("box y={y:.10} m, fraction={fraction:.9}, sphere draft={h:.9} m");
    assert!(y.abs() < 0.002 && (fraction - 0.5).abs() < 0.002);
    assert!((h - 0.5).abs() < 0.002);
    assert!(w.body_velocity(id).unwrap().0.length() < 1e-4);
    assert!(heavy.body_transform(sinker).unwrap().p.y < -5.);
    assert!(heavy.body_velocity(sinker).unwrap().0.y < 0.);
}

#[test]
fn equilibrium_with_default_solver_substeps() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let id = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.25))
        .unwrap();
    w.attach_shape(id, solid(cube(), 500.)).unwrap();
    let mut fluid = water();
    fluid.linear_drag = 1.;
    for _ in 0..3600 {
        tick(&mut w, id, &fluid);
    }
    let y = w.body_transform(id).unwrap().p.y;
    eprintln!("default substeps, box y={y:.10} m");
    assert!(y.abs() < 0.002);
}

#[cfg(feature = "std")]
#[test]
fn warmed_compound_impulses_need_no_heap() {
    crate::measure();
    let (mut w, id) = setup(cube(), 500., 0.1, 0.3);
    for shape in [
        Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()),
        Shape3d::Capsule(Capsule3d::try_vertical(0.4, 0.3).unwrap()),
        Shape3d::Cylinder(Cylinder3d::try_new(0.6, 0.4).unwrap()),
        Shape3d::ConvexHull(ConvexHull3d::from_box(Vec3::splat(0.5)).unwrap().into()),
        Shape3d::Scaled(
            ScaledShape3d::try_new(cube(), Vec3::splat(1.5))
                .unwrap()
                .into(),
        ),
    ] {
        w.attach_shape(id, solid(shape, 500.)).unwrap();
    }
    let mut apply = || {
        w.apply_buoyancy_impulse(id, &water(), 1. / 120.)
            .unwrap()
            .applied
    };
    assert!(apply());
    let before = crate::ALLOC.counts();
    for _ in 0..64 {
        assert!(apply());
    }
    let after = crate::ALLOC.counts();
    assert_eq!(after, before);
}

#[test]
fn tilted_raft_rights_itself() {
    #[cfg(feature = "std")]
    crate::measure();
    let raft = Shape3d::Box(Box3d::try_new(Vec3::new(2., 0.25, 1.)).unwrap());
    let (mut w, id) = setup(raft, 500., 0., 0.22);
    for i in 0..1200 {
        tick(&mut w, id, &water());
        let (v, spin) = w.body_velocity(id).unwrap();
        if i == 0 {
            assert!(spin.z < 0.);
        }
        assert!(v.length_squared() + spin.length_squared() < 10.);
    }
    let pose = w.body_transform(id).unwrap();
    assert!(
        (pose.q.rotate(Vec3::Y) - Vec3::Y).length() < 1e-3,
        "{pose:?}"
    );
    assert!(pose.p.y.abs() < 0.002);
}

#[test]
fn extreme_drag_dissipates_in_the_current_frame() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut f = water();
    f.linear_drag = 100.;
    f.angular_drag = 100.;
    f.fluid_velocity = Vec3::X;
    for (depth, dt) in [(-1., 0.01), (0., 0.2), (0.45, 1000.)] {
        let (mut w, id) = setup(cube(), 1000., depth, 0.);
        w.set_gravity(Vec3::ZERO).unwrap();
        w.set_body_linear_velocity(id, Vec3::X * 6.).unwrap();
        w.set_body_angular_velocity(id, Vec3::Z * 2.).unwrap();
        let state = |w: &World3d| {
            let (v, omega) = w.body_velocity(id).unwrap();
            (v - f.fluid_velocity).length_squared() + omega.length_squared() / 6.
        };
        for _ in 0..12 {
            let old = state(&w);
            w.apply_buoyancy_impulse(id, &f, dt).unwrap();
            let new = state(&w);
            assert!(
                new <= old && (old < 1e-10 || new < old),
                "{depth} {old} -> {new}"
            );
        }
    }
}

#[test]
fn compound_shapes_are_volume_weighted_and_sensors_are_ignored() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    for (p, sensor) in [
        (-Vec3::X, false),
        (Vec3::X - Vec3::Y * 0.5, false),
        (-Vec3::Y, true),
    ] {
        let mut shape = solid(cube(), 500.);
        shape.local_transform.p = p;
        shape.is_sensor = sensor;
        w.attach_shape(id, shape).unwrap();
    }
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let q = w.query_buoyancy(id, &water()).unwrap();
    assert!(!q.applied);
    assert_eq!(before, w.state_digest(DigestMode::ExactInternal).unwrap());
    assert_eq!(q.total_volume, 2.);
    assert_eq!(q.submerged_volume, 1.5);
    assert_eq!(q.center_of_buoyancy, Vec3::new(1. / 3., -5. / 12., 0.));
    let r = w.apply_buoyancy_impulse(id, &water(), 0.125).unwrap();
    assert!(r.applied);
    assert_eq!(r.buoyancy_impulse, -w.gravity() * 187.5);
    assert_eq!(w.body_velocity(id).unwrap().1, Vec3::ZERO);
    w.step(0.125).unwrap();
    assert!(w.body_velocity(id).unwrap().1.z > 0.);
}

#[test]
fn inactive_dry_and_invalid_calls_do_not_wake_or_mutate() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let p = Vec3::ZERO;
    let mut asleep = BodyDesc3d::dynamic_at(Vec3::Y * 2.);
    asleep.start_asleep = true;
    for d in [
        BodyDesc3d::static_at(p),
        BodyDesc3d::kinematic_at(p),
        BodyDesc3d::dynamic_at(p),
        asleep,
    ] {
        let id = w.create_body(d).unwrap();
        w.attach_shape(id, solid(cube(), 500.)).unwrap();
        if d.start_asleep {
            w.set_body_sleeping(id, true).unwrap();
        } else if d.body_type == BodyType::Dynamic {
            w.set_body_enabled(id, false).unwrap();
        }
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert!(!w.apply_buoyancy_impulse(id, &water(), 0.1).unwrap().applied);
        for x in [-1., f32::NAN, f32::INFINITY] {
            let mut f = water();
            f.angular_drag = x;
            assert!(w.query_buoyancy(id, &f).is_err());
            assert!(w.apply_buoyancy_impulse(id, &water(), x).is_err());
            assert!(BuoyancySurface3d::try_new(p, Vec3::Y, x).is_err());
        }
        assert_eq!(before, w.state_digest(DigestMode::ExactInternal).unwrap());
        if d.start_asleep {
            assert_eq!(w.is_body_awake(id), Some(false));
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn fifty_km_rebase_preserves_draft_and_digest() {
    #[cfg(feature = "std")]
    crate::measure();
    fn run(delta: DVec3) -> (f64, [u8; 32]) {
        let mut w = World3dF64::new();
        let mut f = BuoyancySurface3dF64::try_new(delta, Vec3::Y, 1000.).unwrap();
        f.linear_drag = 3.;
        let id = w
            .create_body(BodyDesc3d::dynamic_at(delta + DVec3::Y / 1024.))
            .unwrap();
        w.attach_shape(id, solid(cube(), 500.)).unwrap();
        // A remote point on an oblique plane must not erase a sub-mm draft.
        let mut oblique = f;
        oblique.surface_normal = (Vec3::X + Vec3::Y).normalize_or_zero();
        oblique.surface_point += (DVec3::X - DVec3::Y) * 50_000.;
        let volume = w.query_buoyancy(id, &oblique).unwrap().submerged_volume;
        let extent = 1. - 1. / 1024.;
        assert!((volume - 0.5 * extent * extent).abs() < 1e-9);
        let r = w.apply_buoyancy_impulse(id, &f, 1. / 120.).unwrap();
        assert_eq!(r.submerged_volume, 0.5 - 1. / 1024.);
        assert_eq!(
            r.center_of_buoyancy - delta,
            DVec3::Y * (-0.25 + 1. / 2048.)
        );
        w.shift_origin(delta).unwrap();
        f.shift_origin(delta).unwrap();
        assert_eq!(
            w.query_buoyancy(id, &f).unwrap().submerged_volume,
            r.submerged_volume
        );
        for _ in 0..120 {
            w.apply_buoyancy_impulse(id, &f, 1. / 120.).unwrap();
            w.step(1. / 120.).unwrap();
        }
        (
            w.query_buoyancy(id, &f).unwrap().submerged_volume,
            w.state_digest(DigestMode::ExactInternal).unwrap(),
        )
    }
    assert_eq!(run(DVec3::ZERO), run(DVec3::new(0., 50_000., 0.)));
}

#[test]
fn scalar_wide_and_auto_replay_identically() {
    #[cfg(feature = "std")]
    crate::measure();
    let run = |mode| {
        let (mut w, id) = setup(
            Shape3d::Capsule(Capsule3d::try_vertical(0.4, 0.6).unwrap()),
            700.,
            0.1,
            0.3,
        );
        let mut config = *w.config();
        config.simd_mode = mode;
        w.set_config(config).unwrap();
        for _ in 0..120 {
            tick(&mut w, id, &water());
        }
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let oracle = run(SimdMode::Scalar4);
    assert_eq!(oracle, run(SimdMode::Wide4));
    assert_eq!(oracle, run(SimdMode::Auto));
}

#[test]
fn standalone_and_mixed_planes_displace_no_water() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.attach_shape(
        b,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
        )),
    )
    .unwrap();
    let dry = w.apply_buoyancy_impulse(b, &water(), 1. / 60.).unwrap();
    assert_eq!((dry.submerged_volume, dry.total_volume), (0., 0.));
    w.attach_shape(b, ShapeDesc3d::new(cube())).unwrap();
    let mixed = w.query_buoyancy(b, &water()).unwrap();
    assert_eq!((mixed.submerged_volume, mixed.total_volume), (0.5, 1.));
}

#[test]
fn heavy_seabed_stays_asleep() {
    #[cfg(feature = "std")]
    crate::measure();
    let (mut w, id) = setup(cube(), 2000., -1., 0.);
    let floor = w.create_body(BodyDesc3d::static_at(-Vec3::Y * 2.)).unwrap();
    w.attach_shape(floor, solid(cube(), 1.)).unwrap();
    let f = water();
    for i in 0..360 {
        let result = w.query_buoyancy(id, &f).unwrap();
        w.apply_buoyancy_with_options(id, result, &f, 1. / 60., BuoyancyWakePolicy::Wake, 0.)
            .unwrap();
        w.step(1. / 60.).unwrap();
        if i >= 200 {
            assert_eq!(w.is_body_awake(id), Some(false));
        }
    }
}
