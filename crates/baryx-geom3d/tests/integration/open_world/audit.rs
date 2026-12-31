use super::*;
use core::f32::consts::TAU;

fn round(center: V, radius: f32) -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new_at(center, radius).unwrap())
}

#[test]
fn fast_thin_target() {
    let small = round(V::ZERO, 1. / 256.);
    let mut first = None;
    for mode in [
        MODE,
        M::Wide4,
        #[cfg(target_arch = "x86_64")]
        M::Avx2,
    ] {
        let h = cast_shape_3d(
            &small,
            T::default(),
            V::X * 851968.,
            &small,
            at(V::X * 458752.),
            1.,
            mode,
        )
        .unwrap();
        assert_eq!(h.status, ShapeCastStatus::Hit);
        assert!(h.fraction as f64 <= (458752.0 - 2. / 256.) / 851968.0);
        assert_eq!(h.contact_normal, -V::X);
        near(h.separation, 0.);
        assert_eq!(*first.get_or_insert(h), h);
    }
}
#[test]
fn rotating_stack_closing_witness() {
    for w in [-1., 1.] {
        let h = cast_shape_nonlinear_3d(
            &cube(),
            at(V::Y),
            V::ZERO,
            V::Z * w,
            &cube(),
            T::default(),
            1.,
            64,
            MODE,
        )
        .unwrap();
        assert_eq!(h.status, ShapeCastStatus::Hit);
        assert!(h.witness_query.x * w < 0.);
    }
}
#[test]
fn shallow_outward_overlap() {
    let s = round(V::ZERO, 1.);
    for d in [V::X, V::ZERO] {
        let h = cast_shape_3d(
            &s,
            at(V::X * (2. - 1. / 1048576.)),
            d,
            &s,
            T::default(),
            1.,
            MODE,
        )
        .unwrap();
        assert!(h.separation < 0.);
        assert_eq!(h.status, ShapeCastStatus::InitialOverlap);
    }
}
#[test]
fn sliding_plane_residual() {
    let n = V::X * 5. + V::Y;
    let v = solve_planes_3d(&[ConstraintPlane3d::fixed(n)], -V::X * 20., V::splat(100.));
    assert!((v - (-V::X * 10. + V::Y * 50.) * (1. / 13.)).length() < 1e-6);
    assert!(n.dot(v) >= 0.);
}
#[test]
fn near_parallel_planes() {
    let planes = [
        ConstraintPlane3d::fixed(V::X),
        ConstraintPlane3d {
            normal: -V::X + V::Y * (1. / 2097152.),
            offset: 1. / 262144.,
        },
    ];
    assert_eq!(solve_planes_3d(&planes, V::ZERO, V::splat(16.)), V::Y * 8.);
    let corner = [
        planes[0],
        ConstraintPlane3d::fixed(V::Y),
        ConstraintPlane3d {
            normal: -V::X - V::Y + V::Z * (1. / 2097152.),
            offset: 1. / 262144.,
        },
    ];
    assert_eq!(solve_planes_3d(&corner, V::ZERO, V::splat(16.)), V::Z * 8.);
}
#[test]
fn large_finite_plane() {
    let n = V::X * ((1_u128 << 65) as f32);
    assert_eq!(
        solve_planes_3d(&[ConstraintPlane3d::fixed(n)], -V::X, V::splat(2.)),
        V::ZERO
    );
}
#[test]
fn rotating_platforms_keep_later_edge() {
    // The eccentric ball leaves the first platform and sweeps into the second corner
    // without orbiting back into the first platform.
    let cast = |x| {
        cast_shape_nonlinear_3d(
            &round(V::X * 0.15, 0.5),
            at(V::Y - V::X * 0.15),
            V::ZERO,
            V::Z * (TAU * 0.55),
            &cube(),
            at(V::X * x),
            1.,
            128,
            MODE,
        )
        .unwrap()
    };
    let face = cast(0.45);
    let edge = cast(-0.9);
    assert_eq!(face.status, ShapeCastStatus::Separating);
    assert_eq!(edge.status, ShapeCastStatus::Hit);
    assert!(edge.fraction > 0.5 && edge.contact_normal.x > 0.);
    let mut c = InternalEdgeRemovingCollector3d::new();
    let mut out = vec![];
    c.add_face(face, 1, 1);
    c.add_edge(edge, 1, 1);
    c.flush(0.5, &mut out);
    assert_eq!(out, [face, edge]);
    let mut earlier = face;
    earlier.status = ShapeCastStatus::Hit;
    c.add_face(earlier, 1, 1);
    c.add_edge(edge, 1, 1);
    c.flush(0.5, &mut out);
    assert_eq!(out, [earlier, edge]);
}
#[test]
fn collector_stable_target_order() {
    let mut first = direct(-3., 0., V::X * 4.).unwrap();
    first.target_id = 9;
    first.subshape = 1;
    let mut second = first;
    second.target_id = 10;
    second.subshape = 0;
    second.witness_target += V::Y;
    for order in [[first, second], [second, first]] {
        let mut c = InternalEdgeRemovingCollector3d::new();
        for h in order {
            c.add_face(h, 1, 1);
        }
        let mut out = vec![];
        c.flush(0.5, &mut out);
        assert_eq!(out, [first, second]);
    }
}
#[test]
fn reject_unrepresentable_unit_inertia() {
    for s in [ball(), cube()] {
        assert!(ScaledShape3d::try_new(s, V::splat(1e10)).is_err());
    }
}

fn triangle(v: [V; 3]) -> Shape3d {
    Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(v.to_vec(), vec![[0, 1, 2]]).unwrap(),
    ))
}
#[test]
fn shallow_ridge_contacts_and_cast() {
    let h = HeightField3d::try_new(
        2,
        3,
        V::splat(1.),
        vec![0., 0.01, 0., 0., 0.01, 0.],
        None,
        None,
    )
    .unwrap();
    let mut out = vec![];
    let p = V::new(1., 0.5, 0.5);
    collide_shape_heightfield_3d(&ball(), at(p), &h, T::default(), 0., MODE, &mut out);
    assert!(!out.is_empty());
    let hit = cast_shape_heightfield_3d(&ball(), at(p + V::Y), -V::Y, &h, T::default(), 1., MODE)
        .unwrap();
    assert_eq!(hit.status, ShapeCastStatus::Hit);
    near(hit.fraction, 0.99);
}
#[test]
fn terrain_vertex_endpoint() {
    let h = HeightField3d::try_new(
        2,
        2,
        V::new(0.1, 1., 0.1),
        vec![0., 0., 0.1, 0.1],
        None,
        None,
    )
    .unwrap();
    let origin = V::new(0.1, 1., 0.3);
    let hit = raycast_heightfield_3d(
        &h,
        T::default(),
        Ray3d {
            origin,
            dir: -origin,
            max_t: 1.,
        },
        1.,
    )
    .unwrap();
    assert_eq!(hit.t, 1.);
    assert_eq!(hit.subshape_id, 0);
}
#[test]
fn terrain_relative_origin() {
    let ray = Ray3d {
        origin: V::new(100000., 1., 0.5),
        dir: V::new(-100000., -1., 0.),
        max_t: 1.,
    };
    let h = flat();
    assert!(raycast_heightfield_3d(&h, at(V::X * 0.003), ray, 1.).is_none());
    assert_eq!(
        raycast_heightfield_3d(&h, at(-V::X * 0.003), ray, 1.)
            .unwrap()
            .t,
        1.
    );
}
#[test]
fn terrain_tiny_direction() {
    let ray = Ray3d {
        origin: V::new(0.5, 1., 0.5),
        dir: -V::Y * 1e-20,
        max_t: 1e20,
    };
    // The rounded f32 reciprocal falls just short of reaching the plane.
    let grid = flat();
    assert!(-f64::from(ray.dir.y) * f64::from(ray.max_t) < 1.);
    assert!(raycast_heightfield_3d(&grid, T::default(), ray, ray.max_t).is_none());
    let longer = Ray3d {
        max_t: ray.max_t.next_up(),
        ..ray
    };
    let hit = raycast_heightfield_3d(&grid, T::default(), longer, longer.max_t).unwrap();
    assert_eq!(hit.t, ray.max_t);
    assert_eq!(hit.subshape_id, 0);

    // A power-of-two direction has an exactly representable inclusive endpoint.
    let max_t = (1u128 << 66) as f32;
    let exact = Ray3d {
        dir: -V::Y * (1. / max_t),
        max_t,
        ..ray
    };
    assert_eq!(
        raycast_heightfield_3d(&grid, T::default(), exact, max_t)
            .unwrap()
            .t,
        max_t
    );
}
#[test]
fn swept_relative_endpoint_bounds() {
    let p = V::X * (1. + 1. / 32768.);
    let m = triangle([p - V::Y - V::Z, p + V::Y - V::Z, p + V::Z]);
    let h = cast_shape_3d(
        &round(V::ZERO, 1.),
        at(-V::X * 4096.),
        V::X * 4096.,
        &m,
        at(-V::X * (1. / 16384.)),
        1.,
        MODE,
    )
    .unwrap();
    assert_eq!(h.status, ShapeCastStatus::Hit);
    near(h.fraction, 1.);
}
#[test]
fn gjk_scale_is_not_penetration() {
    let b = Shape3d::Box(Box3d::try_new(V::new((1u64 << 50) as f32, 1., 1.)).unwrap());
    let s = round(V::ZERO, 1.);
    let start = at(V::new(1., 4., 0.));
    for d in [V::ZERO, V::Y, -V::Y] {
        assert!(cast_shape_3d(&s, start, d, &b, T::default(), 1., MODE).is_none());
    }
    let hit = cast_shape_3d(&s, start, -V::Y * 4., &b, T::default(), 1., MODE).unwrap();
    near(hit.fraction, 0.5);
    assert_eq!(hit.status, ShapeCastStatus::Hit);
}
#[test]
fn scaled_triangle_altitude() {
    let a = V::X * 200000.;
    let m = triangle([
        a,
        a + V::new(0.03125, 0.0625, 0.),
        a + V::new(0.015625, 0.018, 0.),
    ]);
    assert!(ScaledShape3d::try_new(m, V::splat(1.)).is_ok());
    // Valid non-degenerate sub-5mm bevel triangles remain supported (no artificial 5mm rejection).
    let thin = triangle([
        a,
        a + V::new(0.03125, 0.0625, 0.),
        a + V::new(0.015625, 0.022, 0.),
    ]);
    assert!(ScaledShape3d::try_new(thin, V::splat(1.)).is_ok());
    let a = V::new(200000., 65536., 0.);
    let thin = triangle([a, a + V::new(0.109375, 0.0078125, 0.), a + V::X * 0.0625]);
    assert!(ScaledShape3d::try_new(thin, V::splat(1.)).is_ok());
    // Truly collapsed zero-area scaled triangles are still rejected.
    let tiny = triangle([V::ZERO, V::new(1e-17, 0., 0.), V::new(0., 1e-17, 0.)]);
    assert!(matches!(
        ScaledShape3d::try_new(tiny, V::splat(1e-4)),
        Err(baryx_foundation::error::PhysicsError::DegenerateShape)
    ));
}
#[test]
fn scaled_mesh_encloses_vertices() {
    let x = 100000_f32.next_up();
    let v = [V::X * 100000., V::X * 100000. + V::Z, V::X * x];
    let m = ScaledShape3d::try_new(triangle(v), V::splat(1.)).unwrap();
    assert_eq!(m.world_aabb(T::default()).max.x, x);
    let q = baryx_foundation::math::Quat::from_axis_angle(V::Y, 0.81);
    let tf = T {
        p: -V::X * 69000.,
        q,
    };
    let b = m.world_aabb(tf);
    for p in v {
        let w = tf.p + q.rotate(p);
        assert_eq!(w.min(b.max).max(b.min), w);
    }
}
#[test]
fn triangle_voronoi_projection() {
    let m = triangle([V::ZERO, V::Z * 1e6, V::X * 1e6]);
    let p = project_point_3d(&m, T::default(), V::new(-0.5, 0., 1.), MODE);
    assert_eq!(p.point, V::Z);
    assert_eq!(p.distance, 0.5);
    assert_eq!(p.normal, -V::X);
}
#[test]
fn cyclic_extreme_ghost_normals() {
    let mut v = [(V::Z - V::X) * ((1u64 << 55) as f32), V::Z, V::ZERO];
    for _ in 0..3 {
        let real = TriMesh3d::try_new(v.to_vec(), vec![[0, 1, 2]]).unwrap();
        assert_eq!(real.normals(), &[V::Y]);
        let mesh =
            TriMesh3d::try_new_with_ghost_halo(vec![V::ZERO, V::Z, V::X], vec![[0, 1, 2]], vec![v])
                .unwrap();
        assert_eq!(mesh.edge_angles()[0][0], -1);
        let loaded = CookedMeshBlob::cook(&mesh).verify_and_load().unwrap();
        assert_eq!(loaded.edge_angles(), mesh.edge_angles());
        v.rotate_left(1);
    }
}

#[test]
fn rotated_tall_grid_bounds_enclose_ray() {
    let hf =
        HeightField3d::try_new(2, 2, V::new(0.1, 1., 0.1), vec![1000.; 4], None, None).unwrap();
    let t = T {
        p: V::ZERO,
        q: baryx_foundation::math::Quat {
            x: 0.5,
            y: 0.5,
            z: 0.5,
            w: 0.5,
        },
    };
    let bounds = hf.world_aabb(t);
    assert!(bounds.max.x >= 0.1 && bounds.max.y >= 0.1);
    let ray = Ray3d {
        origin: V::new(0.099999, 0.05, 1001.),
        dir: -V::Z,
        max_t: 1.,
    };
    let h = raycast_heightfield_3d(&hf, t, ray, 1.).unwrap();
    assert!(bounds.max.x >= h.point.x);
}
#[test]
fn zero_spin_pivot_keeps_linear_mesh_bounds() {
    let mesh = Shape3d::TriMesh(
        TriMesh3d::try_new(vec![V::ZERO, V::Z * 3., V::X * 3.], vec![[0, 1, 2]])
            .unwrap()
            .into(),
    );
    let hit = cast_shape_about_pivot_3d(
        &ball(),
        at(V::new(0.5, 2., 0.5)),
        -V::Y * 3.,
        V::ZERO,
        V::X * 100.,
        &mesh,
        T::default(),
        1.,
        MODE,
    )
    .unwrap();
    near(hit.fraction, 0.5);
}
#[test]
fn scaled_mass_rejects_unrepresentable_inverse() {
    let scaled = ScaledShape3d::try_new(cube(), V::splat(0.1)).unwrap();
    assert!(scaled.try_mass_properties(1e-36).is_err());
    let shape = Shape3d::Scaled(scaled.into());
    assert!(shape.try_mass_properties(1e-36).is_err());
    let m = shape.try_mass_properties(1e-12).unwrap();
    near(m.inertia.xx * m.inv_inertia.xx, 1.);
}
