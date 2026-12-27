//! World integration for infinite ground, tapered solids and editable limbs.
use baryx_3d::prelude::*;
const DT: f32 = 1. / 60.;
const ALL: CollisionFilter = CollisionFilter::ALL;
fn floor() -> Shape3d {
    Shape3d::HalfSpace(HalfSpace3d::try_new(Vec3::Y, 0.).unwrap())
}
fn ball() -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())
}
fn cube() -> Shape3d {
    Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())
}
fn taper() -> Shape3d {
    Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(0.35, 0.4, 0.2).unwrap())
}
fn at(p: Vec3) -> Transform3 {
    Transform3 {
        p,
        q: Quat::IDENTITY,
    }
}
fn add(w: &mut World3d, d: BodyDesc3d, s: Shape3d) -> (BodyId, ShapeId) {
    let owner = w.create_body(d).unwrap();
    (owner, w.attach_shape(owner, ShapeDesc3d::new(s)).unwrap())
}
fn digest(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}
fn ray(p: Vec3) -> Ray3d {
    Ray3d {
        origin: p,
        dir: -Vec3::Y,
        max_t: 10.,
    }
}
#[test]
fn infinite_ground_stacks_sleep_and_wake() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let (ground, id) = add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), floor());
    w.sync_queries().unwrap();
    let mut nodes = 0;
    w.visit_bvh_nodes(|_| nodes += 1);
    assert_eq!(nodes, 0);
    let mut stack = vec![];
    for x in [0., 10000.] {
        for (dx, y, s) in [
            (0., 0.5, cube()),
            (0., 1.5, cube()),
            (2., 0.5, ball()),
            (4., 0.75, taper()),
        ] {
            let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::new(x + dx, y, 0.)), s);
            stack.push((b, y));
        }
    }
    for _ in 0..240 {
        w.step(DT).unwrap()
    }
    for &(b, y) in &stack {
        let p = w.body_transform(b).unwrap().p;
        assert!((p.y - y).abs() < 0.04, "{p:?}");
        assert_eq!(w.is_body_awake(b), Some(false), "{p:?}");
    }
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = digest(&w);
    w.detach_shape(id).unwrap();
    for &(b, _) in &stack {
        assert_eq!(w.is_body_awake(b), Some(true))
    }
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(before, digest(&w));
    w.replace_shape(
        id,
        Shape3d::HalfSpace(HalfSpace3d::try_new(Vec3::Y, 1.).unwrap()),
    )
    .unwrap();
    for &(b, _) in &stack {
        assert_eq!(w.is_body_awake(b), Some(true))
    }
    w.destroy_body(ground).unwrap();
    assert!(
        w.cast_ray(ray(Vec3::new(-10., 2., 0.)), ALL)
            .unwrap()
            .is_none()
    );
}
#[test]
fn plane_lifecycle_and_canonical_ties() {
    #[cfg(feature = "std")]
    crate::measure();
    for reverse in [false, true] {
        let mut w = World3d::new();
        let mut ids = vec![];
        for is_plane in [reverse, !reverse] {
            let (b, s) = if is_plane {
                add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), floor())
            } else {
                add(&mut w, BodyDesc3d::static_at(-Vec3::Y * 0.5), cube())
            };
            ids.push((b, s));
        }
        let (body, plane) = ids[usize::from(!reverse)];
        for ty in [BodyType::Dynamic, BodyType::Kinematic] {
            assert_eq!(
                w.set_body_type(body, ty),
                Err(PhysicsError::InvalidParameter)
            );
            let mut d = BodyDesc3d::default();
            d.body_type = ty;
            let other = w.create_body(d).unwrap();
            assert_eq!(
                w.attach_shape(other, ShapeDesc3d::new(floor())),
                Err(PhysicsError::InvalidParameter)
            );
        }
        for sync in [false, true] {
            if sync {
                w.sync_queries().unwrap();
            }
            let p = Vec3::Y * 2.;
            assert_eq!(w.cast_ray(ray(p), ALL).unwrap().unwrap().shape_id, ids[0].1);
            assert_eq!(
                w.cast_shape(&ball(), at(p), -Vec3::Y * 3., ALL)
                    .unwrap()
                    .unwrap()
                    .shape,
                ids[0].1
            );
            assert_eq!(
                w.project_point(p, 3., ALL).unwrap().unwrap().shape,
                ids[0].1
            );
            let mut out = vec![];
            w.overlap_shape(&ball(), at(Vec3::ZERO), ALL, &mut out)
                .unwrap();
            assert_eq!(out, [ids[0].1, ids[1].1]);
        }
        let far = Vec3::X * 50000.;
        let mut out = vec![];
        w.overlap_point(far, ALL, &mut out).unwrap();
        assert_eq!(out, [plane]);
        w.set_body_enabled(body, false).unwrap();
        assert!(w.cast_ray(ray(far), ALL).unwrap().is_none());
        w.set_body_enabled(body, true).unwrap();
        w.shift_origin(far + Vec3::Y).unwrap();
        assert_eq!(w.cast_ray(ray(Vec3::ZERO), ALL).unwrap().unwrap().t, 1.);
        w.replace_shape(plane, ball()).unwrap();
        assert!(w.cast_ray(ray(Vec3::ZERO), ALL).unwrap().is_none());
    }
}
#[cfg(feature = "f64-world")]
#[test]
fn precise_plane_shift() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3dF64::new();
    let origin = DVec3::new(50000., 50000., 0.);
    let b = w.create_body(BodyDesc3d::static_at(origin)).unwrap();
    let id = w.attach_shape(b, ShapeDesc3d::new(floor())).unwrap();
    for p in [origin, DVec3::ZERO] {
        let h = w
            .cast_ray_f64(p + DVec3::Y * 0.0001, -Vec3::Y, 1., ALL)
            .unwrap()
            .unwrap();
        assert_eq!(h.shape_id, id);
        assert!((h.t - 0.0001).abs() < 1e-10);
        assert_eq!(h.point, p);
        if p == origin {
            w.shift_origin(origin).unwrap();
        }
    }
}
#[test]
fn limb_detach_mass_contacts_and_replay() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let (_, ground) = add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), floor());
    let pos = Vec3::Y * 0.5;
    let b = w.create_body(BodyDesc3d::dynamic_at(pos)).unwrap();
    let mut c = MutableCompoundShape3d::new();
    let l = c.add_child(cube(), at(-Vec3::X), 1.).unwrap();
    let r = c.add_child(cube(), at(Vec3::X), 1.).unwrap();
    let h = w.attach_mutable_compound(b, &c).unwrap();
    let left = w.compound_child_shape_id(h, l).unwrap();
    let right = w.compound_child_shape_id(h, r).unwrap();
    assert_eq!(
        w.replace_shape(left, floor()),
        Err(PhysicsError::InvalidParameter)
    );
    assert!(w.shape(left).is_some());
    w.step(DT).unwrap();
    assert_eq!(w.manifold_count(left, ground), 1);
    assert_eq!(w.manifold_count(right, ground), 1);
    let pose = w.body_transform(b).unwrap();
    let n = pose.q.rotate(Vec3::Y);
    let p = pose.p + pose.q.rotate(Vec3::X);
    let inverse = |w: &World3d, x| w.inverse_mass_at_point(b, x, n).unwrap();
    assert!((inverse(&w, pose.p) - 0.5).abs() < 1e-5);
    assert!((inverse(&w, p) - 0.5 - 3. / 7.).abs() < 1e-5);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = digest(&w);
    w.remove_compound_child(h, l).unwrap();
    assert_eq!(w.manifold_count(left, ground), 0);
    assert_eq!(w.manifold_count(right, ground), 1);
    assert!((inverse(&w, p) - 1.).abs() < 1e-5);
    assert!((inverse(&w, pose.p) - 7.).abs() < 1e-4);
    assert!(w.shape(left).is_none());
    assert!(w.compound_child_shape_id(h, l).is_err());
    w.step(DT).unwrap();
    assert_eq!(w.manifold_count(right, ground), 1);
    let fresh = w.add_compound_child(h, ShapeDesc3d::new(ball())).unwrap();
    assert_ne!(fresh, l);
    assert_eq!(fresh.index, l.index);
    w.update_compound_child_transform(h, fresh, at(Vec3::Z))
        .unwrap();
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), before);
    assert_eq!(w.compound_child_shape_id(h, l).unwrap(), left);
    assert!(w.compound_child_shape_id(h, fresh).is_err());
    let mut bad = at(Vec3::ZERO);
    bad.p.x = f32::NAN;
    assert!(w.update_compound_child_transform(h, l, bad).is_err());
    assert_eq!(digest(&w), before);
}
#[test]
fn tapered_ccd_and_rolling() {
    #[cfg(feature = "std")]
    crate::measure();
    for target in [
        floor(),
        Shape3d::Box(Box3d::try_new(Vec3::new(8., 0.005, 8.)).unwrap()),
    ] {
        let mut w = World3d::new();
        add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), target);
        let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 4.);
        d.is_bullet = true;
        d.linear_velocity = -Vec3::Y * 900.;
        let (b, _) = add(&mut w, d, taper());
        w.step(DT).unwrap();
        let p = w.body_transform(b).unwrap().p;
        assert!(p.y > 0.7 && p.y < 0.8, "{p:?}");
    }
    let mut w = World3d::new();
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), floor());
    let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 2.);
    d.angular_velocity = Vec3::Z * 4.;
    d.linear_velocity = Vec3::X;
    d.angular_damping = 0.8;
    let (b, _) = add(&mut w, d, taper());
    for _ in 0..480 {
        w.step(DT).unwrap()
    }
    let p = w.body_transform(b).unwrap().p;
    assert!(p.x.abs() > 0.1 && (0.19..0.8).contains(&p.y), "{p:?}");
    assert!(w.body_velocity(b).unwrap().0.length() < 0.1);
}
#[test]
fn displaced_water_balances_weight() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), taper());
    let mut surface = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1.).unwrap();
    let q = w.query_buoyancy(b, &surface).unwrap();
    surface.fluid_density = 1. / q.submerged_fraction;
    for _ in 0..60 {
        w.apply_buoyancy_impulse(b, &surface, DT).unwrap();
        w.step(DT).unwrap()
    }
    assert!(w.body_transform(b).unwrap().p.length() < 0.01);
}
#[cfg(feature = "std")]
#[test]
fn simd_and_workers() {
    crate::measure();
    let run = |mode, scheduler: &dyn TaskScheduler| {
        let mut w = World3d::new();
        let mut cfg = *w.config();
        cfg.simd_mode = mode;
        cfg.min_parallel_color_constraints = 2;
        w.set_config(cfg).unwrap();
        add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), floor());
        let mut c = MutableCompoundShape3d::new();
        c.add_child(taper(), at(Vec3::ZERO), 1.).unwrap();
        let limb = c
            .add_child(ball(), at(Vec3::new(1., -0.25, 0.)), 1.)
            .unwrap();
        let mut handles = vec![];
        for i in 0..36 {
            let b = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(3. * i as f32, 0.75, 0.)))
                .unwrap();
            handles.push(w.attach_mutable_compound(b, &c).unwrap())
        }
        w.step_with_scheduler(DT, scheduler).unwrap();
        w.remove_compound_child(handles[3], limb).unwrap();
        w.step_with_scheduler(DT, scheduler).unwrap();
        digest(&w)
    };
    let reference = run(SimdMode::Scalar4, &InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            SimdMode::Auto,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(reference, run(mode, &pool), "{workers} {mode:?}")
        }
    }
}

#[test]
fn failed_attachment_preserves_existing_handles_and_proxies() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let (body, existing) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), ball());
    w.reserve_rollback_capacity(2, 2, 8, 8).unwrap();
    w.sync_queries().unwrap();
    let before = digest(&w);
    let mut c = MutableCompoundShape3d::new();
    c.add_child(ball(), at(Vec3::X), 1.).unwrap();
    c.add_child(cube(), at(Vec3::Z), 1.).unwrap();
    assert_eq!(
        w.attach_mutable_compound(body, &c),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(digest(&w), before);
    let mut hits = vec![];
    w.query_aabb(
        Aabb3::new(-Vec3::splat(2.), Vec3::splat(2.)),
        ALL,
        &mut hits,
    )
    .unwrap();
    assert_eq!(hits, [existing]);
}
#[test]
fn plane_addition_wakes_only_intersecting_sleepers() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 0.5);
    d.start_asleep = true;
    let (touching, _) = add(&mut w, d, ball());
    d.position = Vec3::Y * 5.;
    let (far, _) = add(&mut w, d, ball());
    assert_eq!(w.is_body_awake(touching), Some(false));
    let (_, id) = add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), floor());
    assert_eq!(w.is_body_awake(touching), Some(true));
    assert_eq!(w.is_body_awake(far), Some(false));
    let mut out = vec![];
    for (y, expected) in [(-10., true), (0., true), (1., false)] {
        let p = Vec3::new(1e6, y, 0.);
        w.query_aabb(Aabb3::new(p, p), ALL, &mut out).unwrap();
        assert_eq!(out.contains(&id), expected);
    }
}
#[cfg(feature = "std")]
#[test]
fn warmed_step_ray_and_rollback() {
    crate::measure();
    let mut w = World3d::new();
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), floor());
    let body = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.75))
        .unwrap();
    let mut c = MutableCompoundShape3d::new();
    c.add_child(taper(), at(Vec3::ZERO), 1.).unwrap();
    c.add_child(ball(), at(Vec3::new(1., -0.25, 0.)), 1.)
        .unwrap();
    w.attach_mutable_compound(body, &c).unwrap();
    let mut snapshot = World3dSnapshot::default();
    let mut run = || {
        w.capture_snapshot(&mut snapshot);
        w.step(DT).unwrap();
        assert!(w.cast_ray(ray(Vec3::Y * 3.), ALL).unwrap().is_some());
        w.restore_snapshot(&snapshot).unwrap()
    };
    for _ in 0..8 {
        run()
    }
    let before = crate::ALLOC.counts();
    for _ in 0..16 {
        run()
    }
    let after = crate::ALLOC.counts();
    assert_eq!(before, after)
}

#[test]
fn finite_debug_geometry() {
    #[cfg(feature = "std")]
    crate::measure();
    #[derive(Default)]
    struct Lines(Vec<(Vec3, Vec3, u32)>);
    impl DebugDraw3d for Lines {
        fn line(&mut self, a: Vec3, b: Vec3, color: u32) {
            assert!(a.is_finite() && b.is_finite());
            self.0.push((a, b, color))
        }
        fn point(&mut self, p: Vec3, _: f32, _: u32) {
            assert!(p.is_finite())
        }
    }
    let mut w = World3d::new();
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), floor());
    add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.75), taper());
    let mut lines = Lines::default();
    w.debug_draw(DebugDrawFlags::ALL, &mut lines);
    assert!(lines.0.len() > 100);
    assert!(
        lines
            .0
            .iter()
            .all(|(a, b, _)| a.length() < 2. && b.length() < 2.)
    );
}

#[test]
fn static_compound_cannot_replace_child_with_plane() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut desc = MutableCompoundShape3d::new();
    let child = desc.add_child(ball(), Transform3::IDENTITY, 1.).unwrap();
    let binding = w.attach_mutable_compound(b, &desc).unwrap();
    let id = w.compound_child_shape_id(binding, child).unwrap();
    let before = digest(&w);
    assert_eq!(
        w.replace_shape(id, floor()),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(digest(&w), before);
    assert_eq!(w.compound_child_shape_id(binding, child), Ok(id));
}
