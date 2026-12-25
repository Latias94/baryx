//! Wave R1-2D regression tests for `baryx-geom2d` (M1, M4, M5 2D P0 & P1 fixes).
#![forbid(unsafe_code)]

use baryx_foundation::math::{Rot2, Transform2, Vec2};
use baryx_geom2d::{
    Box2d, Capsule2d, ChainSegment2d, Circle2d, ConstraintPlane2d, ConvexPolygon2d, FeatureId,
    Shape2d, ShapeCastHit2d, ShapeCastStatus2d, collide_shapes_2d, query::RayDirection2d,
    solve_planes_2d,
};

fn at(p: Vec2) -> Transform2 {
    Transform2 {
        p,
        q: Rot2::IDENTITY,
    }
}

#[test]
fn m1_06_chain_segment_normalized_sat_micro_macro_crest_and_concave() {
    // 1. Micro (0.02 m) and Macro (100 m) horizontal chains: sliding box & capsule get pure +Y normal.
    for seg_len in [0.02f32, 100.0] {
        let seg_left = ChainSegment2d {
            ghost1: Vec2::new(-2.0 * seg_len, 0.0),
            a: Vec2::new(-seg_len, 0.0),
            b: Vec2::new(0.0, 0.0),
            ghost2: Vec2::new(seg_len, 0.0),
        };
        let seg_right = ChainSegment2d {
            ghost1: Vec2::new(-seg_len, 0.0),
            a: Vec2::new(0.0, 0.0),
            b: Vec2::new(seg_len, 0.0),
            ghost2: Vec2::new(2.0 * seg_len, 0.0),
        };
        let box_s = Shape2d::Box(Box2d::try_new(Vec2::new(0.25, 0.25)).unwrap());
        let cap_s = Shape2d::Capsule(
            Capsule2d::try_from_segment(Vec2::new(-0.1, 0.0), Vec2::new(0.1, 0.0), 0.2).unwrap(),
        );
        for (shape, h) in [(&box_s, 0.25f32), (&cap_s, 0.2)] {
            for &x in &[-0.005f32, -0.001, 0.0, 0.001, 0.005] {
                let tf_b = at(Vec2::new(x, h - 0.002));
                for seg in [seg_left, seg_right] {
                    let m = collide_shapes_2d(
                        &Shape2d::ChainSegment(seg),
                        Transform2::default(),
                        shape,
                        tf_b,
                        0.02,
                    );
                    if m.point_count > 0 {
                        assert!(
                            m.normal.y > 0.999 && m.normal.x.abs() < 1.0e-3,
                            "ghost normal on seg_len={seg_len} x={x}: {:?}",
                            m.normal
                        );
                    }
                }
            }
        }
    }

    // 2. 45-degree convex crest: ghost2 slopes downward at -45 deg; box straddling crest gets smooth upward normal.
    let crest_left = ChainSegment2d {
        ghost1: Vec2::new(-2.0, 0.0),
        a: Vec2::new(-1.0, 0.0),
        b: Vec2::new(0.0, 0.0),
        ghost2: Vec2::new(1.0, -1.0),
    };
    let box_s = Shape2d::Box(Box2d::try_new(Vec2::new(0.2, 0.2)).unwrap());
    let m = collide_shapes_2d(
        &Shape2d::ChainSegment(crest_left),
        Transform2::default(),
        &box_s,
        at(Vec2::new(0.05, 0.195)),
        0.02,
    );
    assert!(m.point_count > 0);
    assert!(
        m.normal.y > 0.7,
        "convex crest normal should point upward: {:?}",
        m.normal
    );

    // 3. 90-degree concave corner: ghost1 is a vertical wall rising at x = 0, a..b is flat floor [0, 2].
    let floor = ChainSegment2d {
        ghost1: Vec2::new(0.0, 2.0),
        a: Vec2::new(0.0, 0.0),
        b: Vec2::new(2.0, 0.0),
        ghost2: Vec2::new(3.0, 0.0),
    };
    let m_corner = collide_shapes_2d(
        &Shape2d::ChainSegment(floor),
        Transform2::default(),
        &box_s,
        at(Vec2::new(0.25, 0.195)),
        0.02,
    );
    assert!(m_corner.point_count > 0);
    assert!(
        m_corner.normal.y > 0.99,
        "concave floor hit must stay vertical: {:?}",
        m_corner.normal
    );
}

#[test]
fn m1_08_large_coordinate_narrowphase_matches_origin() {
    // Use dyadic offsets that are exact after adding `100_000.0` in f32 (1 ULP = 1/128 at 1e5)
    // so input coordinates match bit-for-bit and narrowphase rebasing precision is isolated cleanly.
    let shift = Vec2::new(100_000.0, 100_000.0);
    let box_a = Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap());
    let box_b = Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap());
    let qa = Rot2::from_radians(0.17);
    let qb = Rot2::from_radians(-0.11);
    let ta0 = Transform2 {
        p: Vec2::ZERO,
        q: qa,
    };
    let tb0 = Transform2 {
        p: Vec2::new(0.125, 0.984_375),
        q: qb,
    };
    let ta1 = Transform2 { p: shift, q: qa };
    let tb1 = Transform2 {
        p: shift + tb0.p,
        q: qb,
    };
    let m0 = collide_shapes_2d(&box_a, ta0, &box_b, tb0, 0.04);
    let m1 = collide_shapes_2d(&box_a, ta1, &box_b, tb1, 0.04);
    assert_eq!(m0.point_count, m1.point_count);
    assert!(m0.point_count >= 1);
    assert!((m0.normal - m1.normal).length() < 1.0e-5);
    for (p0, p1) in m0.points().iter().zip(m1.points().iter()) {
        assert!((p0.separation - p1.separation).abs() < 1.0e-4);
        assert!((p0.local_anchor_a - p1.local_anchor_a).length() < 1.0e-4);
        assert!((p0.local_anchor_b - p1.local_anchor_b).length() < 1.0e-4);
    }
}

#[test]
fn m1_15_and_m1_10_speculative_corner_crease_and_constant_id_warm_start() {
    // 1. Speculative vertex-vertex diagonal normal override (M1-15).
    let box_s = Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap());
    let m_diag = collide_shapes_2d(
        &box_s,
        Transform2::default(),
        &box_s,
        at(Vec2::new(1.01, 1.01)),
        0.05,
    );
    assert_eq!(m_diag.point_count, 1);
    let expected_n = Vec2::new(1.0, 1.0).normalize_or_zero();
    assert!(
        (m_diag.normal - expected_n).length() < 1.0e-3,
        "expected 45 deg diagonal normal, got {:?}",
        m_diag.normal
    );
    assert!((m_diag.points[0].separation - 0.01 * core::f32::consts::SQRT_2).abs() < 1.0e-4);

    // 2. Convex chain crease circle <= 0 Voronoi (M1-15).
    let seg = ChainSegment2d {
        ghost1: Vec2::new(-1.0, -1.0),
        a: Vec2::new(0.0, 0.0),
        b: Vec2::new(1.0, 0.0),
        ghost2: Vec2::new(2.0, 0.0),
    };
    let circle = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
    let m_crease = collide_shapes_2d(
        &Shape2d::ChainSegment(seg),
        Transform2::default(),
        &circle,
        at(Vec2::new(0.0, 0.49)),
        0.02,
    );
    assert_eq!(m_crease.point_count, 1);
    assert!(m_crease.normal.y > 0.99);

    // 3. Constant-ID warm-start normal-dot & anchor-proximity guard (M1-10).
    let c = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
    let mut prev = collide_shapes_2d(
        &c,
        Transform2::default(),
        &c,
        at(Vec2::new(0.99, 0.0)),
        0.02,
    );
    assert_eq!(prev.points[0].feature_id, FeatureId::CONSTANT);
    prev.points[0].normal_impulse = 12.5;
    prev.points[0].tangent_impulse = 3.25;

    // Close normal and anchors (< 20 mm): must preserve warm-start impulse.
    let mut near = collide_shapes_2d(
        &c,
        Transform2::default(),
        &c,
        at(Vec2::new(0.99, 0.005)),
        0.02,
    );
    near.match_warm_start(&prev);
    assert_eq!(near.points[0].normal_impulse, 12.5);
    assert_eq!(near.points[0].tangent_impulse, 3.25);

    // Orbit > 30 deg (dot < 0.9 and anchor shift > 20 mm): must reject stale warm-start impulse.
    let mut far = collide_shapes_2d(
        &c,
        Transform2::default(),
        &c,
        at(Vec2::new(0.0, 0.99)),
        0.02,
    );
    far.match_warm_start(&prev);
    assert_eq!(far.points[0].normal_impulse, 0.0);
    assert_eq!(far.points[0].tangent_impulse, 0.0);
}

#[test]
fn m5_p1_1_and_p2_4_solve_planes_2d_skips_f32_max_caps_and_stays_feasible() {
    let planes = [
        ConstraintPlane2d {
            normal: Vec2::Y,
            offset: 0.0,
        },
        ConstraintPlane2d {
            normal: Vec2::new(-0.866_025_4, 0.5),
            offset: 0.0,
        },
        ConstraintPlane2d {
            normal: Vec2::new(0.5, 0.866_025_4),
            offset: -0.25,
        },
    ];
    let v = solve_planes_2d(&planes, Vec2::new(5.0, -3.0), Vec2::splat(f32::MAX));
    assert!(v.is_finite());
    for p in &planes {
        assert!(
            p.normal.dot(v) >= p.offset - 1.0e-6,
            "infeasible solution {:?} against {:?}",
            v,
            p
        );
    }

    // Acute near-tangent wedge feasibility under f32 rounding.
    let acute = [
        ConstraintPlane2d {
            normal: Vec2::new(1.0, 0.0),
            offset: 0.3,
        },
        ConstraintPlane2d {
            normal: Vec2::new(-0.999, 0.044_710_18),
            offset: -0.299,
        },
    ];
    let w = solve_planes_2d(&acute, Vec2::new(0.0, -10.0), Vec2::splat(100.0));
    assert!(w.is_finite());
    for p in &acute {
        let dot = f64::from(p.normal.x) * f64::from(w.x) + f64::from(p.normal.y) * f64::from(w.y);
        assert!(
            dot >= f64::from(p.offset) - 1.0e-6,
            "acute wedge returned infeasible {:?}: dot={dot} offset={}",
            w,
            p.offset
        );
    }
}

#[test]
fn m4_p1_7_and_p2_2_scale_invariant_ray_and_initial_overlap_status() {
    let bx = Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap());
    let tf = at(Vec2::new(10.0, 0.0));

    // Tiny non-zero direction vector (|dir| = 1e-12 < 1e-10) must NOT collapse to zero-ray.
    let tiny = RayDirection2d::new(Vec2::new(1.0e-12, 0.0));
    let hit = tiny
        .cast(&bx, tf, Vec2::ZERO, 1.0e14)
        .expect("tiny-direction ray must still hit");
    assert!((hit.t - 9.5e12).abs() / 9.5e12 < 1.0e-4);

    // Near-parallel tiny y component (1e-21) with large max_t must NOT be pruned as parallel.
    let near_par = RayDirection2d::new(Vec2::new(1.0, 1.0e-21));
    let far_box_tf = at(Vec2::new(1.0e22, 10.0));
    let hit_far = near_par
        .cast(&bx, far_box_tf, Vec2::ZERO, 1.1e22)
        .expect("tiny y-component ray must reach y=10 at x=1e22");
    assert!(hit_far.t > 0.9e22 && hit_far.t < 1.1e22);

    // Negative zero component matches positive zero.
    let pos_z = RayDirection2d::new(Vec2::new(1.0, 0.0)).cast(&bx, tf, Vec2::ZERO, 20.0);
    let neg_z = RayDirection2d::new(Vec2::new(1.0, -0.0)).cast(&bx, tf, Vec2::ZERO, 20.0);
    assert_eq!(pos_z, neg_z);

    // M4-P2-2: ShapeCastHit2d::from_manifold reports InitialOverlap when separation < 0.0.
    let m = collide_shapes_2d(
        &bx,
        Transform2::default(),
        &bx,
        at(Vec2::new(0.9, 0.0)),
        0.02,
    );
    let cast_hit =
        ShapeCastHit2d::from_manifold(&m, 0, Transform2::default(), at(Vec2::new(0.9, 0.0)), 0)
            .unwrap();
    assert_eq!(cast_hit.status, ShapeCastStatus2d::InitialOverlap);
}

#[test]
fn cpr_p1_3_shallow_angle_intersecting_capsules_detected() {
    // Exact Codex CPR-P1-3 repro: segments cross at (0, 0) with sin(angle) ~= 9.54e-7,
    // while endpoints are 0.0078125m apart (> sum of radii 0.006m).
    let cap_a = Shape2d::Capsule(
        Capsule2d::try_from_segment(Vec2::new(-8192.0, 0.0), Vec2::new(8192.0, 0.0), 0.003)
            .unwrap(),
    );
    let cap_b = Shape2d::Capsule(
        Capsule2d::try_from_segment(
            Vec2::new(-8192.0, -0.007_812_5),
            Vec2::new(8192.0, 0.007_812_5),
            0.003,
        )
        .unwrap(),
    );
    let m = collide_shapes_2d(
        &cap_a,
        Transform2::default(),
        &cap_b,
        Transform2::default(),
        0.0,
    );
    assert!(
        m.point_count >= 1,
        "shallow intersecting capsules must produce non-empty manifold"
    );
    assert!(
        m.points[0].separation < 0.0,
        "intersecting capsules must have negative separation, got {}",
        m.points[0].separation
    );
    assert!(m.normal.is_finite() && (m.normal.length() - 1.0).abs() < 1.0e-4);

    // Parallel non-crossing capsules still emit 2 symmetric resting points.
    let par_b = Shape2d::Capsule(
        Capsule2d::try_from_segment(Vec2::new(-10.0, 0.005), Vec2::new(10.0, 0.005), 0.003)
            .unwrap(),
    );
    let par_a = Shape2d::Capsule(
        Capsule2d::try_from_segment(Vec2::new(-10.0, 0.0), Vec2::new(10.0, 0.0), 0.003).unwrap(),
    );
    let m_par = collide_shapes_2d(
        &par_a,
        Transform2::default(),
        &par_b,
        Transform2::default(),
        0.02,
    );
    assert_eq!(m_par.point_count, 2);
}

#[test]
fn np_02_degenerate_chain_ghosts_behave_as_convex_end_caps() {
    // Box2D DegenerateGhostTest (#1016/#1058): test both try_new and raw struct literal.
    let raw = ChainSegment2d {
        ghost1: Vec2::new(0.0, 0.0),
        a: Vec2::new(0.0, 0.0),
        b: Vec2::new(4.0, 0.0),
        ghost2: Vec2::new(4.0, 0.0),
    };
    let created = ChainSegment2d::try_new(raw.ghost1, raw.a, raw.b, raw.ghost2).unwrap();
    assert!((created.ghost1 - created.a).length() > 0.005);
    assert!((created.ghost2 - created.b).length() > 0.005);

    let circle = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
    let bx = Shape2d::Box(Box2d::try_new(Vec2::new(0.25, 0.25)).unwrap());

    for seg in [raw, created] {
        let chain = Shape2d::ChainSegment(seg);

        // Circle probes at both ends return 1 point with outward diagonal normals.
        let c_left = collide_shapes_2d(
            &chain,
            Transform2::default(),
            &circle,
            at(Vec2::new(-0.3, 0.2)),
            0.02,
        );
        assert_eq!(c_left.point_count, 1);
        assert!(c_left.normal.x < -0.5 && c_left.normal.y > 0.3);

        let c_right = collide_shapes_2d(
            &chain,
            Transform2::default(),
            &circle,
            at(Vec2::new(4.3, 0.2)),
            0.02,
        );
        assert_eq!(c_right.point_count, 1);
        assert!(c_right.normal.x > 0.5 && c_right.normal.y > 0.3);

        // Box probes at both ends deflect off diagonal corner normals (not dropped or snapped to +Y).
        let b_left = collide_shapes_2d(
            &chain,
            Transform2::default(),
            &bx,
            at(Vec2::new(-0.26, 0.26)),
            0.02,
        );
        assert!(b_left.point_count >= 1);
        assert!(
            b_left.normal.x < -0.5,
            "expected outward left corner normal, got {:?}",
            b_left.normal
        );

        let b_right = collide_shapes_2d(
            &chain,
            Transform2::default(),
            &bx,
            at(Vec2::new(4.26, 0.26)),
            0.02,
        );
        assert!(b_right.point_count >= 1);
        assert!(
            b_right.normal.x > 0.5,
            "expected outward right corner normal, got {:?}",
            b_right.normal
        );

        // Underside remains strictly one-sided.
        let under = collide_shapes_2d(
            &chain,
            Transform2::default(),
            &circle,
            at(Vec2::new(2.0, -0.3)),
            0.02,
        );
        assert_eq!(under.point_count, 0);
    }
}

#[test]
fn np_04_aligned_boxes_retain_two_contact_points_under_tiny_offset() {
    let bx = Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap());
    for dx in [0.0f32, 1.0e-7, -1.0e-7, 1.0e-5, -1.0e-5] {
        for y in [1.0f32, 1.015] {
            let m = collide_shapes_2d(&bx, Transform2::default(), &bx, at(Vec2::new(dx, y)), 0.02);
            assert_eq!(
                m.point_count, 2,
                "aligned boxes at dx={dx}, y={y} collapsed to {} points",
                m.point_count
            );
            assert!(m.normal.y > 0.9999 && m.normal.x.abs() < 1.0e-5);
        }
    }
}

#[test]
fn np_06_convex_polygon_f64_inertia_resists_slender_and_far_offset_cancellation() {
    // 1. Box2D #756 slender offset triangle: length 50m, thickness 0.008m, offset (-71.27, 36.0).
    let tri_pts = [
        Vec2::new(-71.27, 36.0),
        Vec2::new(-71.27 + 50.0, 36.0),
        Vec2::new(-71.27 + 25.0, 36.008),
    ];
    let tri = ConvexPolygon2d::try_from_points(&tri_pts, 0.0).unwrap();
    let mp_tri = Shape2d::Polygon(tri).compute_mass_properties(1.0);
    // Exact analytical f64 inertia of isosceles triangle (b=50, h=0.008, m=0.2):
    // I_com = m * (b^2 / 24 + h^2 / 18) = 0.2 * (2500/24 + 6.4e-5/18) ~= 20.83333404.
    let expected_tri_mass = 0.2f64;
    let expected_tri_i = expected_tri_mass * ((50.0f64 * 50.0) / 24.0 + (0.008f64 * 0.008) / 18.0);
    assert!((f64::from(mp_tri.mass) - expected_tri_mass).abs() / expected_tri_mass < 1.0e-3);
    assert!(
        (f64::from(mp_tri.inertia) - expected_tri_i).abs() / expected_tri_i < 1.0e-3,
        "slender offset triangle inertia cancelled: got {}, expected {}",
        mp_tri.inertia,
        expected_tri_i
    );

    // 2. Box2D #1006 far-offset unit square at (1000, 1000): exact I = 1/6.
    let sq_pts = [
        Vec2::new(999.5, 999.5),
        Vec2::new(1000.5, 999.5),
        Vec2::new(1000.5, 1000.5),
        Vec2::new(999.5, 1000.5),
    ];
    let sq = ConvexPolygon2d::try_from_points(&sq_pts, 0.0).unwrap();
    let mp_sq = Shape2d::Polygon(sq).compute_mass_properties(1.0);
    let expected_sq_i = 1.0f64 / 6.0;
    assert!((mp_sq.mass - 1.0).abs() < 1.0e-5);
    assert!((mp_sq.center - Vec2::new(1000.0, 1000.0)).length() < 1.0e-4);
    assert!(
        (f64::from(mp_sq.inertia) - expected_sq_i).abs() / expected_sq_i < 1.0e-3,
        "far-offset square inertia cancelled: got {}, expected {}",
        mp_sq.inertia,
        expected_sq_i
    );
}
