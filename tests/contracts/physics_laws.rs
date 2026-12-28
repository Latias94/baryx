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

#[test]
fn se3_convex_hull_euler_and_outward_winding_law() {
    use super::stateful_fuzz::SplitMix64;
    use baryx::d3::ConvexHull3d;
    use baryx::foundation::math::Quat;
    use std::collections::BTreeSet;

    let trials = std::env::var("BARYX_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(120);
    let mut rng = SplitMix64(0x5E3C_0B7E_CAFE_1234);

    for trial in 0..trials {
        let axis = Vec3::new(
            rng.f32_signed(1.0),
            rng.f32_signed(1.0),
            rng.f32_signed(1.0),
        );
        let q = if axis.length_squared() > 1e-6 {
            Quat::from_axis_angle(
                axis.normalize_or_zero(),
                rng.f32_signed(core::f32::consts::PI),
            )
        } else {
            Quat::IDENTITY
        };
        let shift = Vec3::new(
            rng.f32_signed(25.0),
            rng.f32_signed(25.0),
            rng.f32_signed(25.0),
        );
        let mut pts = Vec::with_capacity(38);
        for sx in [-0.5_f32, 0.5] {
            for sy in [-0.5_f32, 0.5] {
                for sz in [-0.5_f32, 0.5] {
                    let local = Vec3::new(sx, sy, sz);
                    pts.push(q.rotate(local) + shift);
                }
            }
        }
        for _ in 0..30 {
            let local = Vec3::new(
                rng.f32_signed(0.5),
                0.5 + rng.f32_signed(3e-5),
                rng.f32_signed(0.5),
            );
            pts.push(q.rotate(local) + shift);
        }

        let hull = ConvexHull3d::try_from_points(&pts, 0.0)
            .unwrap_or_else(|e| panic!("SE(3) trial {trial} failed try_from_points: {e:?}"));
        let verts = hull.vertices();
        let faces = hull.faces();
        let mut edges = BTreeSet::new();
        let mut used_verts = BTreeSet::new();
        let centroid =
            verts.iter().copied().fold(Vec3::ZERO, |a, b| a + b) * (1.0 / verts.len() as f32);

        for face_idx in 0..faces.len() {
            let loop_idx: Vec<u16> = hull.face_vertex_indices(face_idx).collect();
            assert!(loop_idx.len() >= 3);
            let p0 = verts[loop_idx[0] as usize];
            let p1 = verts[loop_idx[1] as usize];
            let p2 = verts[loop_idx[2] as usize];
            let n = (p1 - p0).cross(p2 - p0);
            assert!(
                n.dot(p0 - centroid) > 0.0,
                "SE(3) trial {trial}: inverted face normal!"
            );
            for k in 0..loop_idx.len() {
                let a = loop_idx[k];
                let b = loop_idx[(k + 1) % loop_idx.len()];
                used_verts.insert(a);
                let edge = if a < b { (a, b) } else { (b, a) };
                edges.insert(edge);
            }
        }
        let v = used_verts.len() as isize;
        let e = edges.len() as isize;
        let f = faces.len() as isize;
        assert_eq!(
            v - e + f,
            2,
            "SE(3) trial {trial}: Euler characteristic V({v}) - E({e}) + F({f}) != 2"
        );
    }
}

#[test]
fn bvh4_zero_false_negative_against_exact_f64_oracle() {
    use super::stateful_fuzz::SplitMix64;
    use baryx::foundation::bvh::{
        Bvh4Leaf2d, Bvh4Leaf3d, Bvh4Tree2d, Bvh4Tree3d, CollisionFilter, Ray2d, Ray3d, VisitControl,
    };
    use baryx::foundation::math::{Aabb2, Aabb3, clamp_f64};
    use baryx::foundation::simd::SimdMode;
    use std::collections::BTreeSet;

    // 1. Exact 1-ULP boundary witnesses for 2D & 3D nearest-point & AABB ray queries.
    let mut leaves2 = vec![Bvh4Leaf2d {
        bounds: Aabb2::new(Vec2::new(1.6_f32, 2.3_f32), Vec2::new(2.6_f32, 3.3_f32)),
        leaf_id: 1,
        tie_key: 1,
        filter: CollisionFilter::ALL,
    }];
    let mut leaves3 = vec![
        Bvh4Leaf3d {
            bounds: Aabb3::new(
                Vec3::new(1.6_f32, 2.3_f32, 0.0),
                Vec3::new(2.6_f32, 3.3_f32, 1.0),
            ),
            leaf_id: 1,
            tie_key: 1,
            filter: CollisionFilter::ALL,
        },
        Bvh4Leaf3d {
            bounds: Aabb3::new(
                Vec3::new(5.25_f32, -1.0, -1.0),
                Vec3::new(6.25_f32, 1.0, 1.0),
            ),
            leaf_id: 2,
            tie_key: 2,
            filter: CollisionFilter::ALL,
        },
    ];
    let mut rng = SplitMix64(0xB414_0000_F640_9999);
    for id in 3..=66u32 {
        let p2 = Vec2::new(rng.f32_signed(20.0), rng.f32_signed(20.0));
        let h2 = Vec2::new(
            0.2 + rng.f32_signed(0.8).abs(),
            0.2 + rng.f32_signed(0.8).abs(),
        );
        leaves2.push(Bvh4Leaf2d {
            bounds: Aabb2::new(p2 - h2, p2 + h2),
            leaf_id: id,
            tie_key: u64::from(id),
            filter: CollisionFilter::ALL,
        });
        let p3 = Vec3::new(
            rng.f32_signed(20.0),
            rng.f32_signed(20.0),
            rng.f32_signed(20.0),
        );
        let h3 = Vec3::new(
            0.2 + rng.f32_signed(0.8).abs(),
            0.2 + rng.f32_signed(0.8).abs(),
            0.2 + rng.f32_signed(0.8).abs(),
        );
        leaves3.push(Bvh4Leaf3d {
            bounds: Aabb3::new(p3 - h3, p3 + h3),
            leaf_id: id,
            tie_key: u64::from(id),
            filter: CollisionFilter::ALL,
        });
    }

    let tree2 = Bvh4Tree2d::try_build_sah(leaves2.clone()).unwrap();
    let tree3 = Bvh4Tree3d::try_build_sah(leaves3.clone()).unwrap();

    // Exact 1-ULP nearest-point boundary witness (dist^2 = 7.849999857 < 7.85).
    let mut seen2 = BTreeSet::new();
    tree2.visit_closest_point(Vec2::ZERO, 7.85_f32, CollisionFilter::ALL, |leaf, _, _| {
        seen2.insert(leaf.leaf_id);
        VisitControl::Continue
    });
    assert!(seen2.contains(&1), "2D BVH4 dropped 1-ULP boundary leaf 1");

    let mut seen3 = BTreeSet::new();
    tree3.visit_closest_point(Vec3::ZERO, 7.85_f32, CollisionFilter::ALL, |leaf, _, _| {
        seen3.insert(leaf.leaf_id);
        VisitControl::Continue
    });
    assert!(seen3.contains(&1), "3D BVH4 dropped 1-ULP boundary leaf 1");

    // Exact max_t endpoint hit witness: ray dir (7,0,0), min.x = 5.25, max_t = 0.75.
    let hit = tree3.cast_ray(
        Ray3d {
            origin: Vec3::ZERO,
            dir: Vec3::new(7.0, 0.0, 0.0),
            max_t: 0.75,
        },
        CollisionFilter::ALL,
        SimdMode::Auto,
        |_, entry, _| Some(entry),
    );
    assert_eq!(hit.map(|h| h.leaf_id), Some(2));

    // Randomized brute-force f64 nearest-point zero-false-negative sweep (2D & 3D).
    for _ in 0..32 {
        let q2 = Vec2::new(rng.f32_signed(15.0), rng.f32_signed(15.0));
        let max_d2 = 0.5 + rng.f32_signed(12.0).abs();
        let mut visited2 = BTreeSet::new();
        tree2.visit_closest_point(q2, max_d2, CollisionFilter::ALL, |leaf, _, _| {
            visited2.insert(leaf.leaf_id);
            VisitControl::Continue
        });
        for leaf in &leaves2 {
            let cx = clamp_f64(
                q2.x as f64,
                leaf.bounds.min.x as f64,
                leaf.bounds.max.x as f64,
            );
            let cy = clamp_f64(
                q2.y as f64,
                leaf.bounds.min.y as f64,
                leaf.bounds.max.y as f64,
            );
            let dx = cx - q2.x as f64;
            let dy = cy - q2.y as f64;
            if dx * dx + dy * dy <= max_d2 as f64 {
                assert!(
                    visited2.contains(&leaf.leaf_id),
                    "2D BVH4 false-negative pruned leaf {} (exact f64 dist^2 <= {max_d2})",
                    leaf.leaf_id
                );
            }
        }

        let q3 = Vec3::new(
            rng.f32_signed(15.0),
            rng.f32_signed(15.0),
            rng.f32_signed(15.0),
        );
        let max_d3 = 0.5 + rng.f32_signed(12.0).abs();
        let mut visited3 = BTreeSet::new();
        tree3.visit_closest_point(q3, max_d3, CollisionFilter::ALL, |leaf, _, _| {
            visited3.insert(leaf.leaf_id);
            VisitControl::Continue
        });
        for leaf in &leaves3 {
            let cx = clamp_f64(
                q3.x as f64,
                leaf.bounds.min.x as f64,
                leaf.bounds.max.x as f64,
            );
            let cy = clamp_f64(
                q3.y as f64,
                leaf.bounds.min.y as f64,
                leaf.bounds.max.y as f64,
            );
            let cz = clamp_f64(
                q3.z as f64,
                leaf.bounds.min.z as f64,
                leaf.bounds.max.z as f64,
            );
            let dx = cx - q3.x as f64;
            let dy = cy - q3.y as f64;
            let dz = cz - q3.z as f64;
            if dx * dx + dy * dy + dz * dz <= max_d3 as f64 {
                assert!(
                    visited3.contains(&leaf.leaf_id),
                    "3D BVH4 false-negative pruned leaf {} (exact f64 dist^2 <= {max_d3})",
                    leaf.leaf_id
                );
            }
        }
    }

    // 2D ray endpoint hit check as well.
    let tree2_ray = Bvh4Tree2d::try_build_sah(vec![Bvh4Leaf2d {
        bounds: Aabb2::new(Vec2::new(5.25_f32, -1.0), Vec2::new(6.25_f32, 1.0)),
        leaf_id: 9,
        tie_key: 9,
        filter: CollisionFilter::ALL,
    }])
    .unwrap();
    let hit2 = tree2_ray.cast_ray(
        Ray2d {
            origin: Vec2::ZERO,
            dir: Vec2::new(7.0, 0.0),
            max_t: 0.75,
        },
        CollisionFilter::ALL,
        SimdMode::Auto,
        |_, entry, _| Some(entry),
    );
    assert_eq!(hit2.map(|h| h.leaf_id), Some(9));
}
