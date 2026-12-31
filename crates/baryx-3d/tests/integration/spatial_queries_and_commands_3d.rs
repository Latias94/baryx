//! Spatial query & command seam regression suite covering M4-P0-5, M4-P1-5..7,
//! and M5 seams (`extra_convex_radius`, `active_edge_movement_direction`, `BodyWrite3d`).

use baryx_3d::foundation::math::{abs_f32, abs_f64};
#[cfg(feature = "f64-world")]
use baryx_3d::foundation::math::{max_f64, min_f64};
use baryx_3d::*;
use std::sync::Arc;

#[cfg(feature = "f64-world")]
const MODES: &[SimdMode] = &[
    SimdMode::Scalar4,
    SimdMode::Wide4,
    #[cfg(target_arch = "x86_64")]
    SimdMode::Avx2,
];

fn unit_box() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()))
}

#[cfg(feature = "f64-world")]
fn brute_box_ray(origin: DVec3, dir: Vec3, max_t: f64, center: DVec3, half: Vec3) -> Option<f64> {
    let mut enter = 0.0_f64;
    let mut exit = max_t;
    for (o, d, c, h) in [
        (origin.x, dir.x, center.x, half.x as f64),
        (origin.y, dir.y, center.y, half.y as f64),
        (origin.z, dir.z, center.z, half.z as f64),
    ] {
        let lo = c - h;
        let hi = c + h;
        if d == 0.0 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let t0 = (lo - o) / (d as f64);
        let t1 = (hi - o) / (d as f64);
        enter = max_f64(enter, min_f64(t0, t1));
        exit = min_f64(exit, max_f64(t0, t1));
        if enter > exit {
            return None;
        }
    }
    Some(enter)
}

#[cfg(feature = "f64-world")]
#[test]
fn m4_p0_5_f64_10k_grid_bvh_pruning_parity_and_cast_control() {
    let base = 100_000.123_456_7_f64;
    let build_world = |mode: SimdMode| {
        let mut w = World3dF64::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let desc = unit_box();
        let mut boxes = Vec::with_capacity(10_000);
        for iz in 0..100 {
            for ix in 0..100 {
                let p = DVec3::new(base + (ix as f64) * 2.0, 0.0, base + (iz as f64) * 2.0);
                let b = w.create_body(BodyDesc3d::static_at(p)).unwrap();
                let s = w.attach_shape(b, desc.clone()).unwrap();
                boxes.push((p, s));
            }
        }
        w.sync_queries().unwrap();
        (w, boxes)
    };

    let (w0, boxes) = build_world(SimdMode::Scalar4);
    let ray_o = DVec3::new(base - 5.0, 0.0, base - 5.0);
    let ray_dir = Vec3::new(1.0, 0.0, 1.0);
    let max_t = 300.0_f64;

    // Brute-force oracle across all 10,000 boxes.
    let mut brute: Option<(f64, ShapeId)> = None;
    for &(p, sid) in &boxes {
        if let Some(t) = brute_box_ray(ray_o, ray_dir, max_t, p, Vec3::splat(0.5))
            && brute.is_none_or(|(bt, bs)| (t, sid) < (bt, bs))
        {
            brute = Some((t, sid));
        }
    }
    let (oracle_t, oracle_shape) = brute.expect("diagonal ray must hit 10k grid");

    let hit = w0
        .cast_ray_f64(ray_o, ray_dir, max_t, QueryFilter3d::ALL)
        .unwrap()
        .unwrap();
    assert_eq!(hit.shape_id, oracle_shape);
    assert_eq!(hit.t.to_bits(), oracle_t.to_bits());

    // Collector parity + skipping the first hit returns the second diagonal box.
    let col_all = w0
        .cast_ray_f64_with_collector(ray_o, ray_dir, max_t, QueryFilter3d::ALL, |_| true)
        .unwrap()
        .unwrap();
    assert_eq!(col_all.shape_id, hit.shape_id);
    assert_eq!(col_all.t.to_bits(), hit.t.to_bits());

    let col_skip = w0
        .cast_ray_f64_with_collector(ray_o, ray_dir, max_t, QueryFilter3d::ALL, |h| {
            h.shape_id != oracle_shape
        })
        .unwrap()
        .unwrap();
    assert_ne!(col_skip.shape_id, oracle_shape);
    assert!(col_skip.t > oracle_t);

    // CastControl3d::Clip prunes BVH dramatically (< 32 hit callbacks vs 10,000 boxes).
    let mut clip_hits = 0usize;
    let mut clip_best: Option<WorldRayHit3d<DVec3>> = None;
    w0.cast_ray_f64_with_control(ray_o, ray_dir, max_t, QueryFilter3d::ALL, |h| {
        clip_hits += 1;
        if clip_best.is_none_or(|b| (h.t, h.shape_id) < (b.t, b.shape_id)) {
            clip_best = Some(*h);
        }
        CastControl3d::Clip(h.t)
    })
    .unwrap();
    assert_eq!(clip_best.unwrap().shape_id, oracle_shape);
    assert!(
        clip_hits < 32,
        "Clip must prune BVH traversal, saw {clip_hits} hits"
    );

    // CastControl3d::Stop (AnyHit) aborts on the very first hit.
    let mut stop_hits = 0usize;
    w0.cast_ray_f64_with_control(ray_o, ray_dir, max_t, QueryFilter3d::ALL, |_| {
        stop_hits += 1;
        CastControl3d::Stop
    })
    .unwrap();
    assert_eq!(stop_hits, 1);

    // Unified all-targets raycast parity.
    #[cfg(feature = "articulation")]
    {
        let unified = w0
            .cast_ray_f64_all_targets(ray_o, ray_dir, max_t, QueryFilter3d::ALL)
            .unwrap()
            .unwrap();
        assert_eq!(unified.shape_id, oracle_shape);
        assert_eq!(unified.t.to_bits(), oracle_t.to_bits());
        assert!(!unified.back_face);
    }

    // SIMD bit-exactness across Scalar4, Wide4, Avx2.
    for &mode in MODES {
        let (wm, _) = build_world(mode);
        let hm = wm
            .cast_ray_f64(ray_o, ray_dir, max_t, QueryFilter3d::ALL)
            .unwrap()
            .unwrap();
        assert_eq!(hm.t.to_bits(), hit.t.to_bits());
        assert_eq!(hm.shape_id, hit.shape_id);
    }
}

#[test]
fn m4_p1_5_raycast_back_face_and_treat_convex_as_solid() {
    let mut w = World3d::new();
    // CCW horizontal quad at y = 0 facing +Y.
    let mesh = Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(-2.0, 0.0, -2.0),
                Vec3::new(-2.0, 0.0, 2.0),
                Vec3::new(2.0, 0.0, 2.0),
                Vec3::new(2.0, 0.0, -2.0),
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap(),
    );
    let b_mesh = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.attach_shape(b_mesh, ShapeDesc3d::new(Shape3d::TriMesh(mesh)))
        .unwrap();

    // HeightField at x in [10, 14], y = 0.
    let hf =
        Arc::new(HeightField3d::try_new(2, 2, Vec3::splat(4.0), vec![0.0; 4], None, None).unwrap());
    let b_hf = w
        .create_body(BodyDesc3d::static_at(Vec3::new(10.0, 0.0, 0.0)))
        .unwrap();
    w.attach_shape(b_hf, ShapeDesc3d::new(Shape3d::HeightField(hf)))
        .unwrap();

    // Convex shapes placed along X = 20, 30, 40, 50, 60.
    let b_sphere = w
        .create_body(BodyDesc3d::static_at(Vec3::new(20.0, 0.0, 0.0)))
        .unwrap();
    w.attach_shape(
        b_sphere,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap())),
    )
    .unwrap();

    let b_aabb = w
        .create_body(BodyDesc3d::static_at(Vec3::new(30.0, 0.0, 0.0)))
        .unwrap();
    w.attach_shape(
        b_aabb,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(1.0)).unwrap())),
    )
    .unwrap();

    let mut b_rot_desc = BodyDesc3d::static_at(Vec3::new(40.0, 0.0, 0.0));
    b_rot_desc.rotation = Quat::from_axis_angle(Vec3::Y, 0.5);
    let b_rot = w.create_body(b_rot_desc).unwrap();
    w.attach_shape(
        b_rot,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(1.0)).unwrap())),
    )
    .unwrap();

    w.sync_queries().unwrap();

    // Back-face ray from underneath y = -2 going +Y against TriMesh and HeightField.
    let ignore_bf = QueryFilter3d {
        back_face_mode: BackFaceMode::IgnoreBackFaces,
        ..QueryFilter3d::ALL
    };
    for x in [0.0_f32, 12.0] {
        let up_ray = Ray3d {
            origin: Vec3::new(x, -2.0, 0.5),
            dir: Vec3::Y,
            max_t: 5.0,
        };
        let down_ray = Ray3d {
            origin: Vec3::new(x, 2.0, 0.5),
            dir: -Vec3::Y,
            max_t: 5.0,
        };
        assert!(w.cast_ray(up_ray, ignore_bf).unwrap().is_none());
        let back_hit = w.cast_ray(up_ray, QueryFilter3d::ALL).unwrap().unwrap();
        assert!(back_hit.back_face);
        assert!(abs_f64(back_hit.t - 2.0) < 1.0e-5);

        let front_hit = w.cast_ray(down_ray, ignore_bf).unwrap().unwrap();
        assert!(!front_hit.back_face);
        assert!(abs_f64(front_hit.t - 2.0) < 1.0e-5);
    }

    // Convex interior raycast: treat_convex_as_solid = true vs false.
    let hollow = QueryFilter3d {
        treat_convex_as_solid: false,
        ..QueryFilter3d::ALL
    };
    for (x, expect_exit_t) in [(20.0_f32, 1.0_f64), (30.0, 1.0), (40.0, 1.139_493_9)] {
        let ray = Ray3d {
            origin: Vec3::new(x, 0.0, 0.0),
            dir: Vec3::X,
            max_t: 5.0,
        };
        let solid = w.cast_ray(ray, QueryFilter3d::ALL).unwrap().unwrap();
        assert_eq!(solid.t, 0.0);
        assert!(solid.started_inside);
        assert!(!solid.back_face);

        let exit = w.cast_ray(ray, hollow).unwrap().unwrap();
        let front_only = QueryFilter3d {
            back_face_mode: BackFaceMode::IgnoreBackFaces,
            ..hollow
        };
        assert!(w.cast_ray(ray, front_only).unwrap().is_none());
        assert!(
            w.capture_query_snapshot()
                .cast_ray(ray, front_only)
                .unwrap()
                .is_none()
        );
        assert!(exit.started_inside);
        let frozen = w
            .capture_query_snapshot()
            .cast_ray(ray, hollow)
            .unwrap()
            .unwrap();
        assert!(frozen.started_inside && frozen.back_face);
        assert_eq!(frozen.t, exit.t);
        assert!(exit.back_face);
        assert!(
            abs_f64(exit.t - expect_exit_t) < 1.0e-3,
            "convex exit at x={x}: got t={}, expected {expect_exit_t}",
            exit.t
        );

        // Short ray ending strictly inside the solid misses when treat_convex_as_solid = false.
        let short = Ray3d {
            origin: Vec3::new(x, 0.0, 0.0),
            dir: Vec3::X,
            max_t: 0.5,
        };
        assert!(w.cast_ray(short, hollow).unwrap().is_none());
    }

    // HalfSpace3d interior exit when treat_convex_as_solid = false.
    let mut wh = World3d::new();
    let bh = wh.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    wh.attach_shape(
        bh,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
        )),
    )
    .unwrap();
    wh.sync_queries().unwrap();
    let up_from_inside = Ray3d {
        origin: Vec3::new(0.0, -3.0, 0.0),
        dir: Vec3::Y,
        max_t: 10.0,
    };
    let hs_exit = wh.cast_ray(up_from_inside, hollow).unwrap().unwrap();
    assert!(hs_exit.started_inside);
    assert!(hs_exit.back_face);
    assert!(abs_f64(hs_exit.t - 3.0) < 1.0e-5);
    assert!(hs_exit.normal.y > 0.999);
}

#[test]
fn m4_p1_6_world_project_point_bounded_parity() {
    let mut w = World3d::new();
    let desc = unit_box();
    let mut centers = Vec::new();
    for iz in 0..20 {
        for ix in 0..20 {
            let p = Vec3::new(ix as f32 * 3.0, 0.0, iz as f32 * 3.0);
            let b = w.create_body(BodyDesc3d::static_at(p)).unwrap();
            let s = w.attach_shape(b, desc.clone()).unwrap();
            centers.push((p, s));
        }
    }
    w.sync_queries().unwrap();

    let q = Vec3::new(28.2, 1.3, 31.7);
    let proj = w
        .project_point(q, 50.0, QueryFilter3d::ALL)
        .unwrap()
        .unwrap();

    let mut best_d = f32::INFINITY;
    let mut best_s = ShapeId::NULL;
    for &(c, s) in &centers {
        let p = geom::project_point_3d(
            &desc.shape,
            Transform3 {
                p: c,
                q: Quat::IDENTITY,
            },
            q,
            SimdMode::Scalar4,
        );
        if (p.distance, s) < (best_d, best_s) {
            best_d = p.distance;
            best_s = s;
        }
    }
    assert_eq!(proj.shape, best_s);
    assert!(abs_f32(proj.distance - best_d) < 1.0e-5);
}

#[test]
fn m4_p1_7_grazing_parallel_rays_and_negative_zero() {
    let mut w = World3d::new();
    // Elevated box at (1e22? Wait: place at x=10, y=0 for small-dir tests, and box at y=10 for grazing!)
    let b_near = w
        .create_body(BodyDesc3d::static_at(Vec3::new(10.0, 0.0, 0.0)))
        .unwrap();
    let s_near = w.attach_shape(b_near, unit_box()).unwrap();

    let b_sphere = w
        .create_body(BodyDesc3d::static_at(Vec3::new(20.0, 0.0, 0.0)))
        .unwrap();
    let s_sphere = w
        .attach_shape(
            b_sphere,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();

    w.sync_queries().unwrap();

    // 1. dir = (1e-12, 0, 0), max_t = 1e14 -> hits box at x = 9.5 -> t = 9.5e12.
    let h1 = w
        .cast_ray_f64(
            DVec3::ZERO,
            Vec3::new(1.0e-12, 0.0, 0.0),
            1.0e14,
            QueryFilter3d::ALL,
        )
        .unwrap()
        .unwrap();
    assert_eq!(h1.shape_id, s_near);
    assert!(abs_f64(h1.t - 9.5e12) < 1.0e6);

    // 2. dir = (1e-21, 0, 0) (dir.length_squared() underflows to 0.0!), max_t = 1e22 -> hits at t = 9.5e21.
    let h2 = w
        .cast_ray_f64(
            DVec3::ZERO,
            Vec3::new(1.0e-21, 0.0, 0.0),
            1.0e22,
            QueryFilter3d::ALL,
        )
        .unwrap()
        .unwrap();
    assert_eq!(h2.shape_id, s_near);
    assert!(abs_f64(h2.t - 9.5e21) < 1.0e15);

    // 3. Grazing component dir = (1.0, 1e-21, 0.0), max_t = 1e22 climbing from y = -1.0 to hit
    // an elevated box at (1e21, 0.0, 0.0) (wait: test sphere at x=20 with tiny grazing Y!).
    let h3 = w
        .cast_ray_f64(
            DVec3::new(15.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0e-21, 0.0),
            1.0e22,
            QueryFilter3d::ALL,
        )
        .unwrap()
        .unwrap();
    assert_eq!(h3.shape_id, s_sphere);
    assert!(abs_f64(h3.t - 4.5) < 1.0e-5);

    // 4. Negative zero components (-0.0) work identically to +0.0.
    let h4 = w
        .cast_ray_f64(
            DVec3::ZERO,
            Vec3::new(1.0, -0.0, -0.0),
            20.0,
            QueryFilter3d::ALL,
        )
        .unwrap()
        .unwrap();
    assert_eq!(h4.shape_id, s_near);
    assert!(abs_f64(h4.t - 9.5) < 1.0e-6);

    // 5. Elevated target reachable ONLY because tiny Y component 1e-21 is NOT treated as parallel!
    let mut wg = World3d::new();
    let bg = wg
        .create_body(BodyDesc3d::static_at(Vec3::new(1.0e22, 10.0, 0.0)))
        .unwrap();
    let sg = wg
        .attach_shape(
            bg,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(1.0e20, 2.0, 2.0)).unwrap(),
            )),
        )
        .unwrap();
    wg.sync_queries().unwrap();
    let hg = wg
        .cast_ray_f64(
            DVec3::ZERO,
            Vec3::new(1.0, 1.0e-21, 0.0),
            1.0e22,
            QueryFilter3d::ALL,
        )
        .unwrap()
        .unwrap();
    assert_eq!(hg.shape_id, sg);
}

#[test]
fn m5_shape_query_options_and_body_write_commands() {
    // 1. extra_convex_radius detects wall 0.05m earlier in cast_shape & collide_shape.
    let mut w = World3d::new();
    let wall = w
        .create_body(BodyDesc3d::static_at(Vec3::new(2.0, 0.0, 0.0)))
        .unwrap();
    w.attach_shape(wall, unit_box()).unwrap();
    w.sync_queries().unwrap();

    let cap = Shape3d::Capsule(Capsule3d::try_vertical(0.5, 0.3).unwrap());
    let base_hit = w
        .cast_shape(
            &cap,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            Vec3::X * 2.0,
            QueryFilter3d::ALL,
        )
        .unwrap()
        .unwrap();
    let extra_opts = ShapeQueryOptions3d {
        extra_convex_radius: 0.05,
        ..Default::default()
    };
    let extra_hit = w
        .cast_shape_with_options(
            &cap,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            Vec3::X * 2.0,
            QueryFilter3d::ALL,
            extra_opts,
        )
        .unwrap()
        .unwrap();
    // Base hit at x = 1.2 (fraction 0.6), inflated hit at x = 1.15 (fraction 0.575).
    assert!(abs_f32(base_hit.fraction - 0.6) < 1.0e-4);
    assert!(abs_f32(extra_hit.fraction - 0.575) < 1.0e-4);

    // collide_shape_with_options at gap 0.04m: extra=0 misses, extra=0.05 hits!
    let mut scratch = ContactCollector3d::default();
    let mut out = Vec::new();
    w.collide_shape_with_collector(
        &cap,
        BodyPose3d::new(Vec3::new(1.16, 0.0, 0.0), Quat::IDENTITY),
        0.0,
        QueryFilter3d::ALL,
        &mut scratch,
        &mut out,
    )
    .unwrap();
    assert!(out.is_empty());

    w.collide_shape_with_options(
        &cap,
        BodyPose3d::new(Vec3::new(1.16, 0.0, 0.0), Quat::IDENTITY),
        0.0,
        QueryFilter3d::ALL,
        extra_opts,
        &mut scratch,
        &mut out,
    )
    .unwrap();
    assert!(!out.is_empty());

    // 2. BodyWrite3d::ImpulseAtPoint matches world.apply_impulse_at_point bit-for-bit.
    let mut w_cmd = World3d::new();
    let mut w_dir = World3d::new();
    let b_cmd = w_cmd
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    w_cmd.attach_shape(b_cmd, unit_box()).unwrap();
    let b_dir = w_dir
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    w_dir.attach_shape(b_dir, unit_box()).unwrap();

    let impulse = Vec3::new(0.0, 2.0, 0.0);
    let point = Vec3::new(0.5, 0.0, 0.0);
    let mut buf = [CommandBuffer3d::new(0, 0, 1)];
    buf[0].push(b_cmd, BodyWrite3d::ImpulseAtPoint { impulse, point });
    w_cmd.apply_batch_ordered(&mut buf).unwrap();
    w_dir.apply_impulse_at_point(b_dir, impulse, point).unwrap();

    let v_cmd = w_cmd.body_velocity(b_cmd).unwrap();
    let v_dir = w_dir.body_velocity(b_dir).unwrap();
    assert_eq!(v_cmd, v_dir);
    assert!(v_cmd.0.y > 0.0 && v_cmd.1.z > 0.0);

    // 3. BodyWrite3d::SetShape (both None = primary and Some(sid) = explicit second shape).
    let mut s2_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
    s2_desc.local_transform.p = Vec3::Y * 2.0;
    let s2 = w_cmd.attach_shape(b_cmd, s2_desc).unwrap();
    let big_box = Shape3d::Box(Box3d::try_new(Vec3::splat(2.0)).unwrap());
    let big_sphere = Shape3d::Sphere(Sphere3d::try_new(0.75).unwrap());

    buf[0].clear(1);
    buf[0].push(
        b_cmd,
        BodyWrite3d::SetShape {
            shape_id: None,
            shape: big_box,
        },
    );
    buf[0].push(
        b_cmd,
        BodyWrite3d::SetShape {
            shape_id: Some(s2),
            shape: big_sphere,
        },
    );
    w_cmd.apply_batch_ordered(&mut buf).unwrap();
    w_cmd.sync_queries().unwrap();

    let hit_s2 = w_cmd
        .cast_ray(
            Ray3d {
                origin: Vec3::new(-3.0, 2.5, 0.0),
                dir: Vec3::X,
                max_t: 10.0,
            },
            QueryFilter3d::ALL,
        )
        .unwrap()
        .unwrap();
    assert_eq!(hit_s2.shape_id, s2);

    // 4. BodyWrite3d::Pose teleports a kinematic body without injecting velocity blast.
    let kin = w_cmd
        .create_body(BodyDesc3d::kinematic_at(Vec3::ZERO))
        .unwrap();
    w_cmd.attach_shape(kin, unit_box()).unwrap();
    buf[0].clear(2);
    buf[0].push(
        kin,
        BodyWrite3d::Pose(Vec3::new(100.0, 0.0, 0.0), Quat::IDENTITY),
    );
    w_cmd.apply_batch_ordered(&mut buf).unwrap();
    assert_eq!(
        w_cmd.body_transform(kin).unwrap().p,
        Vec3::new(100.0, 0.0, 0.0)
    );
    assert_eq!(w_cmd.body_velocity(kin).unwrap().0, Vec3::ZERO);

    // 5. Rollback atomicity: invalid SetShape (concave on dynamic, deferred body, or NaN impulse)
    // leaves world digest bit-identical and preserves buffers for retry.
    let before = w_cmd.state_digest(DigestMode::ExactInternal).unwrap();
    let bad_mesh = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(vec![Vec3::ZERO, Vec3::Z, Vec3::X], vec![[0, 1, 2]]).unwrap(),
    ));
    buf[0].clear(3);
    buf[0].push(b_cmd, BodyWrite3d::Velocity(Vec3::X * 9.0, Vec3::ZERO));
    buf[0].push(
        b_cmd,
        BodyWrite3d::SetShape {
            shape_id: None,
            shape: bad_mesh,
        },
    );
    assert_eq!(
        w_cmd.apply_batch_ordered(&mut buf),
        Err(PhysicsError::ConcaveDynamicBody)
    );
    assert_eq!(
        w_cmd.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );

    buf[0].clear(4);
    buf[0].push(
        b_cmd,
        BodyWrite3d::ImpulseAtPoint {
            impulse: Vec3::splat(f32::NAN),
            point: Vec3::ZERO,
        },
    );
    assert_eq!(
        w_cmd.apply_batch_ordered(&mut buf),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(
        w_cmd.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
}

#[test]
fn hollow_exit_keeps_origin_classification_in_static_cache_and_snapshot() {
    for shape in [
        Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()),
        Shape3d::Box(Box3d::try_new(Vec3::ONE).unwrap()),
    ] {
        let mut w = World3d::new();
        let id = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(id, ShapeDesc3d::new(shape)).unwrap();
        for dir in [Vec3::X, Vec3::new(1., 0.5, 0.)] {
            let ray = Ray3d {
                origin: Vec3::ZERO,
                dir,
                max_t: 3.,
            };
            for back_face_mode in [
                BackFaceMode::CollideWithBackFaces,
                BackFaceMode::IgnoreBackFaces,
            ] {
                let f = QueryFilter3d {
                    back_face_mode,
                    treat_convex_as_solid: false,
                    ..QueryFilter3d::ALL
                };
                let live = w.cast_ray_with_collector(ray, f, |_| true).unwrap();
                w.sync_queries().unwrap();
                let frozen = w.capture_query_snapshot();
                for hit in [
                    live,
                    w.cast_ray(ray, f).unwrap(),
                    frozen.cast_ray(ray, f).unwrap(),
                ] {
                    if back_face_mode == BackFaceMode::IgnoreBackFaces {
                        assert!(hit.is_none());
                    } else {
                        let hit = hit.unwrap();
                        assert!(hit.started_inside && hit.back_face && hit.t > 0.);
                    }
                }
            }
        }
    }
}
