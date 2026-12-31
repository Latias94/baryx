//! Contact geometry, material identity and solved-load regressions.
use baryx_3d::*;
use std::cell::RefCell;
const DT: f32 = 1. / 60.;
const ALL: QueryFilter3d = QueryFilter3d::ALL;
fn cube(h: Vec3) -> Shape3d {
    Shape3d::Box(Box3d::try_new(h).unwrap())
}
fn sphere() -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap())
}
fn attach(w: &mut World3d, id: BodyId, shape: Shape3d, offset: Vec3, material: u16) -> ShapeId {
    let mut d = ShapeDesc3d::new(shape);
    d.local_transform.p = offset;
    d.friction = 0.;
    d.material_id = material;
    w.attach_shape(id, d).unwrap()
}
fn slider(w: &mut World3d, p: Vec3, q: Quat, shape: Shape3d, bullet: bool) -> (BodyId, ShapeId) {
    let mut d = BodyDesc3d::dynamic_at(p);
    d.rotation = q;
    d.linear_velocity = q.rotate(Vec3::X * 2.);
    d.enable_sleep = false;
    d.enhanced_internal_edge_removal = true;
    d.is_bullet = bullet;
    let id = w.create_body(d).unwrap();
    (id, attach(w, id, shape, Vec3::ZERO, 0))
}
fn glide(hull: bool) {
    for angle in [0.0_f32, 17.] {
        let q = Quat::from_axis_angle(Vec3::Y, angle.to_radians());
        for (i, shape) in [
            cube(Vec3::splat(0.25)),
            sphere(),
            Shape3d::Capsule(Capsule3d::try_vertical(0.2, 0.25).unwrap()),
        ]
        .into_iter()
        .enumerate()
        {
            let mut w = World3d::new();
            let h = Vec3::new(0.5, 0.2, 1.);
            let mut floor = BodyDesc3d::static_at(Vec3::ZERO);
            floor.rotation = q;
            let base = w.create_body(floor).unwrap();
            for k in 0..10 {
                let tile = if hull {
                    Shape3d::ConvexHull(ConvexHull3d::from_box(h).unwrap().into())
                } else {
                    cube(h)
                };
                let body = if hull {
                    base
                } else {
                    w.create_body(floor).unwrap()
                };
                attach(&mut w, body, tile, Vec3::new(k as f32 + 0.5, -h.y, 0.), 0);
            }
            let height = if i == 2 { 0.45 } else { 0.25 };
            let (id, _) = slider(
                &mut w,
                q.rotate(Vec3::new(0.45, height, 0.)),
                q,
                shape,
                i == 1,
            );
            let mut bump = 0f32;
            for tick in 0..270 {
                w.step(DT).unwrap();
                let p = q.inv_rotate(w.body_transform(id).unwrap().p);
                let v = q.inv_rotate(w.body_velocity(id).unwrap().0);
                bump = foundation::math::max_f32(bump, (p.y - height).abs());
                assert!(
                    bump < 0.002 && (v.x - 2.).abs() < 0.01 && v.z.abs() < 0.01,
                    "hull={hull} mover={i} yaw={angle} tick={tick} p={p:?} v={v:?} bump={bump}"
                );
            }
            assert!(q.inv_rotate(w.body_transform(id).unwrap().p).x > 9.4);
        }
    }
}
#[test]
fn flush_box_tiles() {
    crate::measure();
    glide(false)
}
#[test]
fn compound_hull_tiles() {
    crate::measure();
    glide(true)
}
fn digest(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}
#[test]
fn original_triangle_ids_materials_and_moving_warm_anchors() {
    crate::measure();
    let mut w = World3d::new();
    let (id, ball) = slider(
        &mut w,
        Vec3::new(0.23, 0.25, 0.37),
        Quat::IDENTITY,
        sphere(),
        false,
    );
    let vertices = (0..=5)
        .flat_map(|i| [Vec3::new(i as f32, 0., 0.), Vec3::new(i as f32, 0., 1.)])
        .collect();
    let mut faces = vec![[0, 0, 0]];
    for i in (0..10).step_by(2) {
        faces.extend([[i, i + 1, i + 3], [i, i + 3, i + 2]]);
    }
    let mesh = TriMesh3d::try_new(vertices, faces)
        .unwrap()
        .with_triangle_materials(vec![99, 41, 42, 0, 44, 45, 46, 47, 48, 49, 50])
        .unwrap();
    let base = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let ground = attach(&mut w, base, Shape3d::TriMesh(mesh.into()), Vec3::ZERO, 43);
    let mut f = ALL;
    f.exclude_body = Some(id);
    let view = w.sync_queries().unwrap();
    for (x, index) in [(0.23, 1), (0.7, 2), (1.2, 3)] {
        let p = Vec3::new(x, 1., 0.37);
        let key = (index, 40 + index as u16);
        let ray = view
            .cast_ray(
                Ray3d {
                    origin: p,
                    dir: -Vec3::Y,
                    max_t: 2.,
                },
                f,
            )
            .unwrap()
            .unwrap();
        assert_eq!((ray.subshape_id, ray.material), key);
        assert_eq!(ray.material(&view), Some(key.1));
        let cast = view
            .cast_shape(&sphere(), BodyPose3d::new(p, Quat::IDENTITY), -Vec3::Y, f)
            .unwrap()
            .unwrap();
        assert_eq!((cast.subshape, cast.material), key);
        let proj = view.project_point(p, 2., f).unwrap().unwrap();
        assert_eq!((proj.subshape, proj.material), key);
        let mut out = vec![];
        view.collide_shape(
            &sphere(),
            BodyPose3d::new(p - Vec3::Y * 0.751, Quat::IDENTITY),
            0.,
            f,
            &mut out,
        )
        .unwrap();
        assert!(!out.is_empty());
        assert!(out.iter().all(|h| (h.subshape, h.material) == key));
    }
    let mut last = 0;
    let mut crossed = 0;
    for tick in 0..132 {
        w.step(DT).unwrap();
        let p = w.body_transform(id).unwrap().p;
        assert!(
            (p.y - 0.25).abs() < 0.002 && (w.body_velocity(id).unwrap().0.x - 2.).abs() < 0.01,
            "{tick} {p:?}"
        );
        let mut tri = 0;
        w.visit_contact_manifolds(|a, b, m| {
            assert_eq!((a, b), (ball, ground));
            tri = m.points()[0].subshape_b;
            assert_eq!(m.subshape_materials, [0, 40 + tri as u16]);
        });
        assert_ne!(tri, 0);
        if last != 0 && last != tri {
            crossed += 1;
            assert!(
                w.step_profile().warm_transfers > 0,
                "lost warm start {last}->{tri} at {tick}"
            );
        }
        last = tri;
    }
    assert!(crossed >= 8);
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let before = digest(&w);
    let mut bytes = vec![];
    w.encode_binary_state(&mut bytes).unwrap();
    let mut peer = World3d::new();
    peer.decode_binary_state(&bytes).unwrap();
    assert_eq!(digest(&peer), before);
    w.set_body_enhanced_internal_edge_removal(id, false)
        .unwrap();
    assert_ne!(digest(&w), before);
    w.restore_snapshot(&snapshot).unwrap();
    assert_eq!(digest(&w), before);
    assert_eq!(peer.body_enhanced_internal_edge_removal(id), Some(true));
    peer.step(DT).unwrap();
    w.step(DT).unwrap();
    assert_eq!(digest(&peer), digest(&w));
}
#[test]
fn heightfield_seams_end_at_a_real_hole() {
    crate::measure();
    let mut w = World3d::new();
    let grid = HeightField3d::try_new(2, 8, Vec3::ONE, vec![0.; 16], Some(vec![0b0011_1000]), None)
        .unwrap();
    let base = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    attach(
        &mut w,
        base,
        Shape3d::HeightField(grid.into()),
        Vec3::ZERO,
        0,
    );
    let mut rim = vec![];
    w.collide_shape(
        &sphere(),
        BodyPose3d::new(Vec3::new(3.1, 0.21, 0.5), Quat::IDENTITY),
        0.,
        ALL,
        &mut rim,
    )
    .unwrap();
    assert!(rim.iter().any(|h| h.contact_normal.x > 0.3), "{rim:?}");
    let (id, _) = slider(
        &mut w,
        Vec3::new(0.4, 0.25, 0.5),
        Quat::IDENTITY,
        sphere(),
        true,
    );
    let mut prior = 0.25;
    for _ in 0..100 {
        w.step(DT).unwrap();
        let p = w.body_transform(id).unwrap().p;
        if p.x < 3. {
            assert!((p.y - 0.25).abs() < 0.002);
        }
        assert!(
            p.y - prior < 0.002 && prior - p.y < 0.1 && w.body_velocity(id).unwrap().0.x > 1.99,
            "{p:?}"
        );
        prior = p.y;
    }
    assert!(prior < -0.25);
}
#[test]
fn saddle_ridge_keeps_its_support() {
    crate::measure();
    let mut w = World3d::new();
    let mesh = TriMesh3d::try_new(
        vec![
            Vec3::ZERO,
            Vec3::Z,
            Vec3::X - Vec3::Y * 0.5,
            -Vec3::X - Vec3::Y * 0.5,
            Vec3::Y - Vec3::Z,
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 2, 4], [0, 4, 3]],
    )
    .unwrap();
    let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let ridge = attach(&mut w, b, Shape3d::TriMesh(mesh.into()), Vec3::ZERO, 0);
    let (_, ball) = slider(&mut w, Vec3::Y * 0.249, Quat::IDENTITY, sphere(), false);
    w.step(DT).unwrap();
    let mut kept = false;
    w.visit_contact_manifolds(|a, b, m| {
        kept |= (a, b) == (ridge, ball) && m.normal.y > 0.9999;
    });
    assert!(kept);
}

#[derive(Default)]
struct Report(RefCell<Vec<(ContactContext3d, ContactImpulse3d)>>);
impl PhysicsHooks3d for Report {
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::All
    }
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        c.report_solved = true;
        for i in 0..c.point_count as usize {
            assert!(c.positions[i].is_finite() && c.separations[i].is_finite());
        }
    }
    fn on_contact_solved(&self, p: ContactContext3d, j: ContactImpulse3d) {
        self.0.borrow_mut().push((p, j));
    }
}
fn impulse_bits(j: ContactImpulse3d) -> [u32; 15] {
    [
        j.normal.x,
        j.normal.y,
        j.normal.z,
        j.point_loads[0],
        j.point_loads[1],
        j.point_loads[2],
        j.point_loads[3],
        j.load,
        j.friction.x,
        j.friction.y,
        j.friction.z,
        j.rolling.x,
        j.rolling.y,
        j.rolling.z,
        j.twist,
    ]
    .map(f32::to_bits)
}
#[test]
fn solved_order_loads_and_zero_allocations() {
    crate::measure();
    let run = |mode, workers| {
        let pool = ResidentThreadPool::new(workers);
        let mut w = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode: mode,
                enable_sleeping: false,
                min_parallel_color_constraints: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let base = w
            .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
            .unwrap();
        attach(&mut w, base, cube(Vec3::new(100., 0.5, 2.)), Vec3::ZERO, 0);
        for i in 0..96 {
            let p = Vec3::new(i as f32 - 48., 0.25, 0.);
            let id = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
            let mut d = ShapeDesc3d::new(if i % 2 == 0 {
                sphere()
            } else {
                cube(Vec3::splat(0.25))
            });
            d.density = 1. + (i % 7) as f32;
            w.attach_shape(id, d).unwrap();
        }
        let log = Report::default();
        let mut step = || {
            log.0.borrow_mut().clear();
            w.step_with_options(DT, &pool, &AllowAllContactFilter, Some(&log))
                .unwrap();
        };
        for _ in 0..8 {
            step();
        }
        let before = crate::ALLOC.counts();
        for _ in 0..4 {
            step();
        }
        let after = crate::ALLOC.counts();
        assert_eq!(before, after);
        let entries = log.0.into_inner();
        assert_eq!(entries.len(), 96);
        let mut previous = None;
        let mut bits = vec![];
        for (c, j) in entries {
            let key = (c.a.0, c.b.0, c.patch);
            assert!(previous.is_none_or(|k| k < key));
            previous = Some(key);
            assert!(!c.continuous && j.load > 0.);
            let actual = impulse_bits(j);
            assert_eq!(
                actual,
                impulse_bits(w.contact_impulse(c.a.0, c.b.0, c.patch).unwrap())
            );
            bits.push((key, actual));
        }
        (bits, digest(&w))
    };
    let reference = run(SimdMode::Scalar4, 1);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        for n in [1, 8] {
            assert_eq!(run(mode, n), reference);
        }
    }
}
struct Edit(Vec3, f32);
impl PhysicsHooks3d for Edit {
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::All
    }
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        assert_eq!(c.point_count, 1);
        assert!((c.positions[0].x - 3.).abs() < 1e-5 && c.positions[0].y.abs() < 1e-5);
        assert!(c.separations[0].abs() < 1e-5);
        c.normal = self.0;
    }
    fn ordered_pre_solve(&self, c: &mut SolverContact3d) {
        c.separations[0] = self.1;
    }
}
#[test]
fn geometry_edits_change_response_and_reject_invalid_inputs_atomically() {
    crate::measure();
    let mut w = World3d::new();
    let floor = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    attach(&mut w, floor, cube(Vec3::new(5., 0.5, 5.)), Vec3::ZERO, 0);
    let mut d = BodyDesc3d::dynamic_at(Vec3::new(3., 0.25, 0.));
    d.linear_velocity = -Vec3::Y;
    let id = w.create_body(d).unwrap();
    attach(&mut w, id, sphere(), Vec3::ZERO, 0);
    let before = digest(&w);
    for (edit, error) in [
        (Edit(Vec3::ZERO, 0.), PhysicsError::InvalidParameter),
        (Edit(Vec3::splat(f32::NAN), 0.), PhysicsError::NonFinite),
        (Edit(Vec3::Y, f32::NAN), PhysicsError::NonFinite),
    ] {
        assert_eq!(
            w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &edit),
            Err(error)
        );
        assert_eq!(digest(&w), before);
    }
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut run = |normal, gap| {
        w.restore_snapshot(&snap).unwrap();
        w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &Edit(normal, gap))
            .unwrap();
        w.body_velocity(id).unwrap().0
    };
    assert!(run(Vec3::Y, 0.).y > -0.2);
    assert!(run(Vec3::Y, 0.1).y < -1.);
    assert!(run(Vec3::new(1., 2., 0.), 0.).x > 0.1);
}
#[test]
fn thin_rotated_one_way_uses_child_support_in_discrete_and_ccd() {
    crate::measure();
    let q = Quat::from_axis_angle(Vec3::Z, 0.37);
    let n = q.rotate(Vec3::Y);
    for bullet in [false, true] {
        for from_below in [false, true] {
            for tall_box in [false, true] {
                let mut w = World3d::new();
                w.set_gravity(Vec3::ZERO).unwrap();
                let mut floor = BodyDesc3d::static_at(n * 0.7);
                floor.rotation = q;
                let platform = w.create_body(floor).unwrap();
                let surface = attach(
                    &mut w,
                    platform,
                    cube(Vec3::new(3., 0.01, 2.)),
                    -Vec3::Y * 0.7,
                    0,
                );
                w.set_one_way_surface(surface, Some(OneWaySurface3d { normal: Vec3::Y }))
                    .unwrap();
                let shape = if tall_box {
                    cube(Vec3::new(0.1, 1., 0.1))
                } else {
                    Shape3d::Capsule(Capsule3d::try_vertical(0.8, 0.2).unwrap())
                };
                // Starting partly through from behind puts the center on the solid side.
                let center = match (from_below, bullet) {
                    (true, false) => 0.65,
                    (true, true) => -1.3,
                    (false, false) => 1.011,
                    (false, true) => 1.6,
                };
                let mut d = BodyDesc3d::dynamic_at(n * (center - 2.));
                d.is_bullet = bullet;
                d.rotation = q;
                d.fixed_rotation = true;
                d.linear_velocity =
                    n * if from_below { 1. } else { -1. } * if bullet { 210. } else { 2. };
                let id = w.create_body(d).unwrap();
                attach(&mut w, id, shape, Vec3::Y * 2., 0);
                attach(&mut w, id, sphere(), Vec3::new(5., 2., 0.), 0);
                for _ in 0..if bullet { 1 } else { 18 } {
                    w.step(DT).unwrap();
                }
                let height = n.dot(w.body_transform(id).unwrap().p) + 2.;
                let speed = n.dot(w.body_velocity(id).unwrap().0);
                if from_below {
                    assert!(height > 1.2 && speed > 1.9, "{height} {speed}");
                } else {
                    assert!(height > 1.0 && speed > -0.2, "{height} {speed}");
                }
            }
        }
    }
}
#[test]
fn swept_impulse_matches_momentum_change() {
    crate::measure();
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let ground = attach(&mut w, b, cube(Vec3::new(2., 0.01, 2.)), Vec3::ZERO, 0);
    let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 2.);
    d.is_bullet = true;
    d.linear_velocity = -Vec3::Y * 240.;
    let id = w.create_body(d).unwrap();
    let ball = attach(&mut w, id, sphere(), Vec3::ZERO, 0);
    let log = Report::default();
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &log)
        .unwrap();
    let entries = log.0.into_inner();
    assert_eq!(entries.len(), 1);
    let (pair, j) = entries[0];
    assert!(pair.continuous);
    assert_eq!((pair.a.0, pair.b.0), (ground, ball));
    assert_eq!(j.normal, Vec3::Y);
    let change = w.body_velocity(id).unwrap().0.y + 240.;
    assert!((j.load - change * std::f32::consts::PI / 48.).abs() < 1e-4);
}

#[test]
fn side_contact_needs_a_coplanar_neighbor() {
    crate::measure();
    for rise in [0., 0.08] {
        let mut w = World3d::new();
        let base = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let slab = cube(Vec3::new(0.5, 0.2, 1.));
        let support = attach(&mut w, base, slab.clone(), Vec3::new(0.5, -0.2, 0.), 0);
        let next = attach(&mut w, base, slab, Vec3::new(1.5, -0.2 + rise, 0.), 0);
        let shape = cube(Vec3::splat(0.25));
        let p = Vec3::new(0.748, 0.249, 0.);
        let mut contacts = vec![];
        for exclude in [Some(support), None] {
            let mut filter = ALL;
            filter.exclude_shape = exclude;
            w.collide_shape(
                &shape,
                BodyPose3d::new(p, Quat::IDENTITY),
                0.01,
                filter,
                &mut contacts,
            )
            .unwrap();
            let side = contacts
                .iter()
                .any(|h| h.shape == next && h.contact_normal.x < -0.99);
            assert_eq!(
                side,
                rise > 0. || exclude.is_some(),
                "{rise} {exclude:?} {contacts:?}"
            );
        }
        let (id, _) = slider(&mut w, p, Quat::IDENTITY, shape, true);
        w.step(DT).unwrap();
        let v = w.body_velocity(id).unwrap().0;
        if rise == 0. {
            assert!(v.x > 1.99, "{v:?}");
        } else {
            assert!(v.x < 1.5, "{v:?}");
        }
    }
}
#[cfg(feature = "articulation")]
#[test]
fn floating_link_reports_support_impulse() {
    crate::measure();
    let mut w = World3d::new();
    let ground = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    let floor = attach(&mut w, ground, cube(Vec3::new(2., 0.5, 2.)), Vec3::ZERO, 0);
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::splat(0.2))),
        Transform3 {
            p: Vec3::Y * 0.25,
            ..Transform3::IDENTITY
        },
    )
    .unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(link, ShapeDesc3d::new(sphere()))
        .unwrap();
    let report = Report::default();
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &report)
        .unwrap();
    let entries = report.0.into_inner();
    assert_eq!(entries.len(), 1);
    let (pair, impulse) = entries[0];
    assert!(pair.a.0 == floor || pair.b.0 == floor);
    assert!(impulse.load > 0.);
}

#[test]
fn sparse_opt_in_is_allocation_free_and_bit_exact() {
    crate::measure();
    #[derive(Default)]
    struct Sparse(RefCell<Vec<[u32; 15]>>);
    impl PhysicsHooks3d for Sparse {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            c.report_solved = true;
            c.friction = 0.75;
            c.surface_motion.linear = Vec3::X * 0.25;
        }
        fn on_contact_solved(&self, _: ContactContext3d, j: ContactImpulse3d) {
            self.0.borrow_mut().push(impulse_bits(j));
        }
    }
    let run = |mode, workers| {
        let pool = ResidentThreadPool::new(workers);
        let mut w = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode: mode,
                enable_sleeping: false,
                min_parallel_color_constraints: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w
            .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
            .unwrap();
        w.attach_shape(floor, ShapeDesc3d::new(cube(Vec3::new(100., 0.5, 2.))))
            .unwrap();
        for i in 0..99 {
            let body = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(i as f32 - 49., 0.25, 0.)))
                .unwrap();
            let mut shape = ShapeDesc3d::new(sphere());
            shape.enable_contact_hooks = i == 53;
            w.attach_shape(body, shape).unwrap();
        }
        let log = Sparse::default();
        let mut step = || {
            log.0.borrow_mut().clear();
            w.step_with_hooks(DT, &pool, &log).unwrap();
            assert_eq!(log.0.borrow().len(), 1);
        };
        for _ in 0..8 {
            step();
        }
        let before = crate::ALLOC.counts();
        for _ in 0..4 {
            step();
        }
        assert_eq!(before, crate::ALLOC.counts());
        (digest(&w), log.0.into_inner())
    };
    let reference = run(SimdMode::Scalar4, 1);
    for workers in 1..=8 {
        for mode in [SimdMode::Scalar4, SimdMode::Auto] {
            assert_eq!(run(mode, workers), reference, "{mode:?}, {workers}");
        }
    }
}
