//! Open-world geometry contracts.
use baryx_foundation::{
    bvh::Ray3d,
    error::PhysicsError,
    math::{Transform3 as T, Vec3 as V},
    simd::SimdMode as M,
};
use baryx_geom3d::*;
const MODE: M = M::Scalar4;
fn at(p: V) -> T {
    T { p, ..T::default() }
}
fn ball() -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())
}
fn cube() -> Shape3d {
    Shape3d::Box(Box3d::try_new(V::splat(0.5)).unwrap())
}
fn near(a: f32, b: f32) {
    assert!((a - b).abs() < 0.00005, "{a} != {b}")
}
fn direct(x: f32, y: f32, d: V) -> Option<ShapeCastHit3d> {
    cast_shape_3d(
        &ball(),
        at(V::X * x + V::Y * y),
        d,
        &cube(),
        T::default(),
        1.,
        MODE,
    )
}
#[test]
fn cast_status_and_witnesses() {
    let h = direct(-3., 0., V::X * 4.).unwrap();
    assert_eq!(h.status, ShapeCastStatus::Hit);
    near(h.fraction, 0.5);
    assert_eq!(h.contact_normal, -V::X);
    near(h.witness_target.x, -0.5);
    near(h.witness_query.x, -0.5);
    assert!(direct(-3., 1.002, V::X * 6.).is_none());
    assert!(direct(-3., 0., -V::X).is_none());
    assert!(direct(-3., 0., V::ZERO).is_none());
    let deep = direct(-0.6, 0., V::X).unwrap();
    let light = direct(-0.9, 0., V::X).unwrap();
    assert_eq!(deep.status, ShapeCastStatus::InitialOverlap);
    assert!(cmp_cast_hit_3d(&deep, &light).is_lt());
    near(deep.separation, -0.4);
    assert_eq!(
        direct(-1., 0., -V::X).unwrap().status,
        ShapeCastStatus::Separating
    );
    assert_eq!(
        direct(-1., 0., V::ZERO).unwrap().status,
        ShapeCastStatus::ZeroMotion
    );
    assert!(overlap_shape_3d(
        &cube(),
        T::default(),
        &ball(),
        at(V::Y * 0.9),
        MODE
    ));
    let m = collide_shape_3d(&cube(), T::default(), &ball(), at(V::Y * 1.01), 0.02, MODE);
    near(m.points()[0].separation, 0.01);
    assert!(
        cast_shape_3d(
            &ball(),
            at(-V::X * 3.),
            V::X * 4.,
            &cube(),
            T::default(),
            0.49,
            MODE
        )
        .is_none()
    );
    assert!(direct(0., 0., V::splat(f32::NAN)).is_none());
}
#[test]
fn rotation_corner_and_simd_agreement() {
    let rod = Shape3d::Box(Box3d::try_new(V::splat(0.08) + V::X * 1.92).unwrap());
    let target = at(V::Y * 1.4 + V::X * 1.4);
    let run = |mode, iterations| {
        cast_shape_nonlinear_3d(
            &rod,
            T::default(),
            V::ZERO,
            V::Z * core::f32::consts::FRAC_PI_2,
            &cube(),
            target,
            1.,
            iterations,
            mode,
        )
        .unwrap()
    };
    let h = run(MODE, 80);
    assert_eq!(h.status, ShapeCastStatus::Hit, "{h:?}");
    assert!(h.fraction > 0.2 && h.fraction < 0.5);
    assert_eq!(run(MODE, 1).status, ShapeCastStatus::IterationCap);
    let linear = |mode| {
        cast_shape_3d(
            &ball(),
            at(V::X * 3.),
            -V::X * 4.,
            &rod,
            T::default(),
            1.,
            mode,
        )
        .unwrap()
    };
    let check = |mode| {
        assert_eq!(run(mode, 80), h);
        assert_eq!(linear(mode), linear(MODE));
        assert_eq!(run(mode, 80).fraction.to_bits(), h.fraction.to_bits());
    };
    check(M::Wide4);
    #[cfg(target_arch = "x86_64")]
    check(M::Avx2);
}
#[test]
fn projections_and_signed_scaling() {
    let p = project_point_3d(&cube(), T::default(), V::X * 0.3, MODE);
    assert!(p.inside);
    near(p.distance, 0.2);
    assert_eq!(p.normal, V::X);
    assert_eq!(p.point, V::X * 0.5);
    let s = ScaledShape3d::try_new(cube(), -V::X * 3. + V::splat(1.)).unwrap();
    assert!(s.is_mirrored());
    assert!(!s.is_uniform());
    near(s.mass_properties(1.).mass, 2.);
    near(s.world_aabb(T::default()).max.x, 1.);
    let ray = Ray3d {
        origin: V::X * 3.,
        dir: -V::X,
        max_t: 5.,
    };
    let r = s.raycast(T::default(), ray, MODE).unwrap();
    near(r.t, 2.);
    assert_eq!(r.normal, V::X);
    let h = cast_against_scaled_3d(
        &ball(),
        at(ray.origin),
        ray.dir * 3.,
        &s,
        T::default(),
        1.,
        MODE,
    )
    .unwrap();
    near(h.fraction, 0.5);
    assert_eq!(h.contact_normal, V::X);
    let m = collide_scaled_3d(&ball(), at(V::X * 1.4), &s, T::default(), 0., MODE);
    assert_eq!(m.normal, -V::X);
    assert!(
        !ScaledShape3d::try_new(cube(), V::splat(1.) - V::X * 2. - V::Y * 2.)
            .unwrap()
            .is_mirrored()
    );
    assert!(
        ScaledShape3d::try_new(ball(), -V::splat(2.))
            .unwrap()
            .is_uniform()
    );
    for (s, e) in [
        (V::ZERO, PhysicsError::InvalidParameter),
        (V::splat(1e-5), PhysicsError::InvalidParameter),
        (V::splat(0.001), PhysicsError::DegenerateShape),
        (V::splat(f32::NAN), PhysicsError::NonFinite),
        (V::splat(1.) + V::X, PhysicsError::InvalidParameter),
    ] {
        assert_eq!(ScaledShape3d::try_new(ball(), s).unwrap_err(), e)
    }
}
#[test]
fn plane_active_sets() {
    let wall = ConstraintPlane3d::fixed;
    let cap = V::splat(10.);
    let v = -V::X - V::Y + V::Z;
    assert_eq!(solve_planes_3d(&[wall(V::Y)], v, cap), v + V::Y);
    assert_eq!(solve_planes_3d(&[wall(V::X), wall(V::Y)], v, cap), V::Z);
    assert_eq!(
        solve_planes_3d(&[wall(V::X), wall(-V::X)], v, cap),
        v + V::X
    );
    assert_eq!(
        solve_planes_3d(&[wall(V::X), wall(V::Y), wall(-V::Z)], v, cap),
        V::ZERO
    );
    let floor = ConstraintPlane3d {
        normal: V::Y,
        offset: 0.75,
    };
    assert_eq!(
        solve_planes_3d(&[floor, wall(V::Y - V::X)], V::X, V::splat(0.8)),
        V::Y * 0.75 + V::X * 0.75
    );
}
#[test]
fn moving_collector_retains_steps_and_distinct_layers() {
    let cast = |x: f32, y: f32| {
        cast_shape_3d(
            &ball(),
            at(V::Y * 2.),
            -V::Y * 3.,
            &cube(),
            at(V::X * x + V::Y * y),
            1.,
            MODE,
        )
        .unwrap()
    };
    let face = cast(-0.4, 0.);
    let edge = cast(0.6, 0.);
    let step = cast(0.6, 0.2);
    let mut c = InternalEdgeRemovingCollector3d::new();
    c.add_edge(edge, 1, 1);
    c.add_edge(step, 1, 1);
    c.add_face(face, 1, 1);
    let mut out = vec![];
    c.flush(0.5, &mut out);
    assert_eq!(out, [step, face]);
    c.add_face(face, 1, 1);
    c.add_edge(edge, 2, 1);
    c.add_edge(edge, 1, 2);
    c.flush(0.5, &mut out);
    assert_eq!(out.len(), 3);
    c.flush(0.5, &mut out);
    assert!(out.is_empty());
}
use std::sync::Arc;
fn flat() -> HeightField3d {
    HeightField3d::try_new(10, 11, V::splat(1.), vec![0.; 110], None, None).unwrap()
}
fn ray(x: f32, z: f32) -> Ray3d {
    Ray3d {
        origin: V::new(x, 4., z),
        dir: -V::Y * 2.,
        max_t: 5.,
    }
}
#[test]
fn grid_layout_holes_materials_and_ties() {
    let hf = HeightField3d::try_new(
        3,
        4,
        V::new(2., 3., 4.),
        vec![1.; 12],
        Some(vec![2]),
        Some(vec![7, 8, 9, 10, 11, 12]),
    )
    .unwrap();
    assert_eq!(hf.local_aabb().max, V::new(6., 3., 8.));
    assert_eq!(hf.cell_material(1, 1), 11);
    assert!(hf.is_hole(1, 0));
    assert!(hf.triangle(1, 0, 0).is_none());
    assert_eq!(hf.edge_angles(0, 0, 1).unwrap()[1], 0);
    for i in 0..12 {
        let (x, z, t) = hf.decode_subshape_id(i).unwrap();
        assert_eq!(hf.subshape_id(x, z, t), Some(i))
    }
    assert!(hf.decode_subshape_id(12).is_none());
    assert!(hf.subshape_id(u32::MAX, 0, 0).is_none());
    assert!(hf.subshape_id(0, 0, 2).is_none());
    let test = |x, z| raycast_heightfield_3d(&hf, T::default(), ray(x, z), 1.);
    assert!(test(3., 2.).is_none());
    let h = test(1., 2.).unwrap();
    assert_eq!(h.subshape_id, 0);
    assert_eq!(h.t, 0.5);
    assert_eq!(h.normal, V::Y);
    assert_eq!(test(1.5, 1.).unwrap().subshape_id, 1);
    assert!(
        cast_shape_heightfield_3d(
            &ball(),
            at(V::new(3., 5., 2.)),
            -V::Y * 4.,
            &hf,
            T::default(),
            1.,
            MODE
        )
        .is_none()
    );
    let h = raycast_heightfield_3d(&flat(), T::default(), ray(4., 4.), 3.).unwrap();
    assert_eq!(h.subshape_id, 66);
}
#[test]
fn invalid_grids_fail_before_allocation() {
    let s = V::splat(1.);
    for (r, c, v, data) in [
        (1, 2, s, vec![]),
        (u32::MAX, u32::MAX, s, vec![]),
        (2, 2, s, vec![0.; 3]),
        (2, 2, V::ZERO, vec![0.; 4]),
        (2, 2, s, vec![f32::NAN; 4]),
        (2, 2, s * 2., vec![f32::MAX; 4]),
    ] {
        assert!(HeightField3d::try_new(r, c, v, data, None, None).is_err())
    }
    assert!(HeightField3d::try_new(2, 2, s, vec![0.; 4], Some(vec![]), None).is_err());
    assert!(HeightField3d::try_new(2, 2, s, vec![0.; 4], None, Some(vec![])).is_err());
}
#[test]
fn ridge_and_valley_match_signed_dihedrals() {
    for y in [1., -1.] {
        let grid =
            HeightField3d::try_new(2, 3, V::splat(1.), vec![0., y, 0., 0., y, 0.], None, None)
                .unwrap();
        let code = grid.edge_angles(0, 0, 1).unwrap()[1];
        assert_eq!(code, grid.edge_angles(1, 0, 0).unwrap()[0]);
        assert_eq!(code > 0, y > 0.);
        assert_eq!(grid.edge_angles(0, 0, 0).unwrap()[2], -1);
    }
}
#[test]
fn diagonal_and_block_seams_have_vertical_contacts() {
    let hf = flat();
    let mut patches = Vec::new();
    for a in [
        ball(),
        cube(),
        Shape3d::Capsule(Capsule3d::try_vertical(0.2, 0.3).unwrap()),
    ] {
        for k in -10..=10 {
            let x = 4. + k as f32 * 0.08;
            let p = V::new(x, 0.48, 4.);
            collide_shape_heightfield_3d(&a, at(p), &hf, T::default(), 0.03, MODE, &mut patches);
            assert!(!patches.is_empty(), "{a:?} {p:?}");
            for (_, m) in &patches {
                assert_eq!(m.normal, -V::Y, "{a:?} {p:?} {m:?}");
            }
            let h = cast_shape_heightfield_3d(
                &a,
                at(V::new(x - 1., 2., 3.)),
                V::new(2., -3., 2.),
                &hf,
                T::default(),
                1.,
                MODE,
            )
            .unwrap();
            assert_eq!(h.status, ShapeCastStatus::Hit, "{a:?} {x} {h:?}");
            near(h.fraction, 0.5);
            assert_eq!(h.contact_normal, V::Y, "{a:?} {x} {h:?}");
            assert_eq!(h.surface_normal, V::Y);
        }
    }
}
fn chunk() -> TriMesh3d {
    TriMesh3d::try_new_with_ghost_halo(
        vec![V::ZERO, V::Z, V::X],
        vec![[0, 0, 1], [0, 1, 2]],
        vec![[V::X, V::Z, V::X + V::Z]],
    )
    .unwrap()
}
#[test]
fn halo_and_cooked_roundtrip() {
    let m = chunk();
    assert_eq!(m.original_subshape_id(0), Some(1));
    assert_eq!(m.edge_angles()[0], [0, -1, 0]);
    assert_eq!(m.indices().len(), 1);
    let blob = CookedMeshBlob::cook(&m);
    let bytes = blob.to_bytes();
    assert_eq!(&bytes[..8], b"BARYXMSH");
    let copy = CookedMeshBlob::from_bytes(bytes.to_vec())
        .unwrap()
        .verify_and_load()
        .unwrap();
    assert_eq!(CookedMeshBlob::cook(&copy), blob);
    let shape = Shape3d::TriMesh(Arc::new(copy));
    assert!(raycast_shape_3d(&shape, T::default(), ray(0.8, 0.8), MODE).is_none());
    let h = raycast_shape_3d(&shape, T::default(), ray(0.2, 0.2), MODE).unwrap();
    assert_eq!(h.subshape_id, 1);
    assert_eq!(h.triangle_index, Some(0));
    let other = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new_with_ghost_halo(
            vec![V::X, V::Z, V::X + V::Z],
            vec![[0, 1, 2]],
            vec![[V::ZERO, V::Z, V::X]],
        )
        .unwrap(),
    ));
    for i in -5..=5 {
        let p = V::new(0.5 + i as f32 * 0.02, 0.48, 0.5);
        let mut touched = false;
        for target in [&shape, &other] {
            let m = collide_shape_3d(&ball(), at(p), target, T::default(), 0., MODE);
            if m.point_count > 0 {
                touched = true;
                assert_eq!(m.normal, -V::Y);
            }
        }
        assert!(touched)
    }
    for i in 0..bytes.len() {
        assert!(CookedMeshBlob::from_bytes(bytes[..i].to_vec()).is_err());
        let mut corrupt = bytes.to_vec();
        corrupt[i] ^= 0x80;
        assert!(CookedMeshBlob::from_bytes(corrupt).is_err(), "byte {i}");
    }
}
#[test]
fn mirrored_surfaces_rebake_edges_and_normals() {
    for s in [V::new(-2., 3., 1.), V::new(-1., -1., 1.), V::splat(-1.)] {
        let mirrored = s.x * s.y * s.z < 0.;
        let n = if s.y < 0. { -V::Y } else { V::Y };
        let scaled = ScaledShape3d::try_new(Shape3d::TriMesh(Arc::new(chunk())), s).unwrap();
        let Shape3d::TriMesh(m) = scaled.shape() else {
            panic!()
        };
        assert_eq!(scaled.is_mirrored(), mirrored);
        assert_eq!(m.normals()[0], n);
        assert_eq!(m.edge_angles()[0][1], -1);
        assert_eq!(m.original_subshape_id(0), Some(1));
        let hf = flat().scaled(s).unwrap();
        let v = hf.triangle(0, 0, 0).unwrap();
        assert!((v[1] - v[0]).cross(v[2] - v[0]).dot(n) > 0.);
        let p = V::new(0.2 * s.x, 0., 0.2 * s.z);
        let r = Ray3d {
            origin: p + n * 2.,
            dir: -n,
            max_t: 5.,
        };
        assert_eq!(scaled.raycast(T::default(), r, MODE).unwrap().normal, n);
        assert_eq!(
            raycast_heightfield_3d(&hf, T::default(), r, r.max_t)
                .unwrap()
                .normal,
            n
        );
        let h = cast_against_scaled_3d(
            &ball(),
            at(r.origin),
            -n * 3.,
            &scaled,
            T::default(),
            1.,
            MODE,
        )
        .unwrap();
        assert_eq!(h.subshape, 1);
        assert!(!h.back_face);
        assert_eq!(h.contact_normal, n);
    }
}
#[test]
fn all_convex_families_sweep_and_project() {
    let hull = ScaledShape3d::try_new(
        Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_box(V::splat(0.5)).unwrap())),
        V::new(-1., 2., 1.),
    )
    .unwrap();
    for a in [
        cube(),
        ball(),
        hull.shape().clone(),
        Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.5).unwrap()),
        Shape3d::Capsule(Capsule3d::try_vertical(0.5, 0.5).unwrap()),
    ] {
        let p = project_point_3d(&a, T::default(), V::X * 2., MODE);
        near(p.distance, 1.5);
        assert_eq!(p.normal, V::X);
        let h = cast_shape_3d(
            &a,
            at(V::X * 3.),
            -V::X * 4.,
            &cube(),
            T::default(),
            1.,
            MODE,
        )
        .unwrap();
        assert_eq!(h.status, ShapeCastStatus::Hit, "{a:?} {h:?}");
        near(h.fraction, 0.5);
        assert!(h.contact_normal.x > 0.999);
    }
}
#[test]
fn oblique_sphere_box_matches_rounded_boundary() {
    for i in 0..100 {
        let y = 0.5 + i as f32 * 0.005;
        let h = direct(-3., y, V::X * 6.).unwrap();
        assert_eq!(h.status, ShapeCastStatus::Hit, "{i} {h:?}");
        let dx = baryx_foundation::math::sqrt_f32(0.25 - (y - 0.5) * (y - 0.5));
        near(h.fraction, (2.5 - dx) / 6.);
    }
}
#[test]
fn convex_impacts_on_large_mesh() {
    let mesh = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                V::new(-20., 0., -20.),
                V::new(0., 0., 20.),
                V::new(20., 0., -20.),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap(),
    ));
    for a in [
        ball(),
        cube(),
        Shape3d::Capsule(Capsule3d::try_vertical(0.2, 0.3).unwrap()),
        Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.5).unwrap()),
    ] {
        for i in 0..30 {
            let p = V::new(-2.1 + i as f32 * 0.17, 3., -0.71);
            let h = cast_shape_3d(
                &a,
                at(p),
                V::new(0.47, -4., 0.31),
                &mesh,
                T::default(),
                1.,
                MODE,
            )
            .unwrap();
            assert_eq!(h.status, ShapeCastStatus::Hit, "{i} {a:?} {h:?}");
            near(h.fraction, 0.625);
            assert!(h.contact_normal.y > 0.999, "{i} {a:?} {h:?}");
        }
    }
}

#[test]
fn far_origin_preserves_fraction_and_manifold_witnesses() {
    let cast = |origin: V| {
        cast_shape_3d(
            &ball(),
            at(origin + V::X * 3.),
            -V::X * 3.,
            &cube(),
            at(origin),
            1.,
            MODE,
        )
        .unwrap()
    };
    let far = V::splat(100_000.);
    let h = cast(far);
    assert_eq!(cast(V::ZERO).fraction.to_bits(), h.fraction.to_bits());
    let ta = at(V::Y * 0.95);
    let tb = T::default();
    let m = collide_shape_3d(&ball(), ta, &cube(), tb, 0., MODE);
    let sample = ShapeCastHit3d::from_manifold(&m, 0, ta, tb, 9).unwrap();
    assert_eq!(sample.contact_normal, V::Y);
    near(sample.witness_query.y, 0.45);
    near(sample.witness_target.y, 0.5);
    near(sample.separation, -0.05);
    assert_eq!(sample.subshape, 9);
    assert!(ShapeCastHit3d::from_manifold(&m, usize::MAX, ta, tb, 9).is_none());
}
#[test]
fn nonuniform_reflection_recomputes_dihedral_and_inverse_transpose() {
    let mesh = TriMesh3d::try_new(
        vec![V::ZERO, V::Z, V::X, -V::X - V::Y * 0.05],
        vec![[0, 1, 2], [1, 0, 3]],
    )
    .unwrap();
    // A 2.86 degree convex fold is below the 5 degree active-edge threshold and starts smooth.
    assert_eq!(mesh.edge_angles()[0][0], -1);
    let scaled =
        ScaledShape3d::try_new(Shape3d::TriMesh(Arc::new(mesh)), V::new(-1., 20., 1.)).unwrap();
    let Shape3d::TriMesh(m) = scaled.shape() else {
        panic!()
    };
    assert!(m.edge_angles()[0][2] > 0);
    assert_eq!(m.edge_angles()[0][0], 0);
    let expected = (V::X + V::Y).normalize_or_zero();
    assert!(m.normals()[1].dot(expected) > 0.99999);
    let h = scaled
        .cast(
            &ball(),
            at(V::new(-0.25, -2., 0.25)),
            V::Y * 3.,
            T::default(),
            1.,
            MODE,
        )
        .unwrap();
    assert!(h.back_face);
    assert_eq!(h.surface_normal, -V::Y);
    assert_eq!(h.contact_normal, -V::Y);
}
#[test]
fn valley_retains_both_slopes_and_no_internal_normal() {
    let hf = HeightField3d::try_new(2, 3, V::splat(1.), vec![1., 0., 1., 1., 0., 1.], None, None)
        .unwrap();
    let mut patches = vec![];
    collide_shape_heightfield_3d(
        &ball(),
        at(V::new(1., 0.69, 0.5)),
        &hf,
        T::default(),
        0.,
        MODE,
        &mut patches,
    );
    let mut left = false;
    let mut right = false;
    for (_, m) in patches {
        near(m.normal.y, -core::f32::consts::FRAC_1_SQRT_2);
        near(m.normal.z, 0.);
        left |= m.normal.x < 0.;
        right |= m.normal.x > 0.;
    }
    assert!(left && right);
}

mod audit;

#[test]
fn velocity_projection_handles_slanted_walls_large_sets_and_conflicts() {
    let wall = ConstraintPlane3d::fixed;
    let cap = V::splat(f32::MAX);
    let solve = |walls: &[ConstraintPlane3d]| solve_planes_3d(walls, -V::X - V::Y + V::Z, cap);
    assert_eq!(solve(&[wall(V::X)]), -V::Y + V::Z);
    for n in [V::Y + V::X * 0.5, V::Y - V::X * 2.] {
        assert_eq!(solve(&[wall(V::X), wall(n), wall(n)]), V::Z);
    }
    assert_eq!(solve(&[wall(V::X), wall(V::Y), wall(-V::Z)]), V::ZERO);
    let mut many = [wall(V::X); 128];
    many[127] = wall(V::Y);
    assert_eq!(solve(&many), V::Z);
    let must = |normal| ConstraintPlane3d { normal, offset: 1. };
    assert_eq!(solve(&[must(V::X), must(-V::X)]), V::ZERO);
    assert_eq!(
        solve(&[must(V::X), must(V::Y), must(-V::X - V::Y)]),
        V::ZERO
    );
    assert_eq!(solve(&[must(V::ZERO)]), V::ZERO);
    assert_eq!(solve(&[wall(V::splat(f32::NAN))]), V::ZERO);
    assert_eq!(solve_planes_3d(&[], V::X, V::splat(f32::INFINITY)), V::ZERO);
    assert_eq!(solve_planes_3d(&[must(V::X)], V::Y, V::splat(0.5)), V::ZERO);
}
#[test]
fn compound_slabs_preserve_live_ids_and_ties() {
    let mut c = MutableCompoundShape3d::new();
    let first = c.add_child(ball(), T::IDENTITY, 1.).unwrap();
    for i in 1..9 {
        c.add_child(ball(), at(V::X * (i as f32 * 2.)), 1.).unwrap();
    }
    let last = c.add_child(ball(), T::IDENTITY, 1.).unwrap();
    c.remove_child(first).unwrap();
    let r = Ray3d {
        origin: V::Y * 2.,
        dir: -V::Y,
        max_t: 4.,
    };
    assert_eq!(c.raycast(T::IDENTITY, r, MODE).unwrap().0, last);
    let reused = c.add_child(ball(), T::IDENTITY, 1.).unwrap();
    assert_eq!(reused.index, first.index);
    assert_ne!(reused, first);
    for mode in [M::Auto, M::Scalar4, M::Wide4] {
        let mut ids = Vec::new();
        c.query_aabb(ball().compute_aabb(T::IDENTITY), mode, |id, _| ids.push(id));
        assert_eq!(ids, [reused, last]);
        assert_eq!(c.raycast(T::IDENTITY, r, mode).unwrap().0, reused);
        assert_eq!(
            project_point_compound_3d(&c, T::IDENTITY, r.origin, mode)
                .unwrap()
                .subshape_id,
            reused.index
        );
    }
    c.replace_child_transform(reused, at(V::Z * 3.)).unwrap();
    assert_eq!(c.raycast(T::IDENTITY, r, MODE).unwrap().0, last);
}
