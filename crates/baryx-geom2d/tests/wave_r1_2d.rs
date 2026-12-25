//! Wave R1-2D regression tests for `baryx-geom2d` (M1, M4, M5 2D P0 & P1 fixes).
#![forbid(unsafe_code)]

use baryx_foundation::math::{Rot2, Transform2, Vec2};
use baryx_geom2d::{
    Box2d, Capsule2d, ChainSegment2d, Circle2d, ConstraintPlane2d, FeatureId, Shape2d,
    ShapeCastHit2d, ShapeCastStatus2d, collide_shapes_2d, query::RayDirection2d, solve_planes_2d,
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
