use super::*;
pub(super) fn islands(mode: SimdMode) {
    let mut log = parity::Transcript::new("baryx.bench.d9.v1");
    let mut drift = 0.;
    for sign in [-1., 1.] {
        let mut w = World3dF64::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let mut bodies = vec![];
        for x in [0., sign * 1e8, sign * (1e8 + 50000.)] {
            let base = w
                .create_body(BodyDesc3d::static_at(DVec3::new(x, -0.5, 0.)))
                .unwrap();
            let ground = w.attach_shape(base, cube(Vec3::new(5., 0.5, 5.))).unwrap();
            let mut d = BodyDesc3d::dynamic_at(DVec3::new(x, 0.5, 0.));
            d.linear_velocity = Vec3::X * 0.06;
            d.enable_sleep = false;
            let b = w.create_body(d).unwrap();
            let mut sh = unit();
            sh.friction = 0.;
            let shape = w.attach_shape(b, sh).unwrap();
            bodies.push((x, b, ground, shape));
        }
        for _ in 0..600 {
            w.step(DT).unwrap();
            assert!(w.events().quarantined.is_empty());
            if matches!(w.step_index(), 1 | 300 | 600) {
                log.record(&w, "d9", sign, w.step_index() as usize);
            }
            let origin = w.body_transform(bodies[0].1).unwrap().p;
            let impulse = |a, b| {
                assert_eq!(w.manifold_count(a, b), 1);
                let c = w.contact_impulse(a, b, 0).unwrap();
                assert!(c.load.is_finite() && c.load > 0.);
                (c.normal, c.load, c.friction, c.rolling, c.twist)
            };
            let local = impulse(bodies[0].2, bodies[0].3);
            for &(x, id, ground, shape) in &bodies {
                assert_eq!(impulse(ground, shape), local);
                let p = w.body_transform(id).unwrap().p;
                assert_eq!(p.y, origin.y);
                assert_eq!(p.z, origin.z);
                assert_eq!(w.body_velocity(id), w.body_velocity(bodies[0].1));
                drift = max_f64(drift, (p.x - x - w.step_index() as f64 * 0.001).abs());
                assert!((p.x - x - w.step_index() as f64 * 0.001).abs() <= 0.0001);
            }
        }
        let y = w.body_transform(bodies[0].1).unwrap().p.y;
        for (x, id, _, _) in bodies {
            let p = w.body_transform(id).unwrap().p;
            assert!((p.x - x - 0.6).abs() <= 0.0001 && p.y == y, "{p:?} {y}");
        }
    }
    log.finish("d9", 600);
    println!("ticks=600 peak_drift_m={drift}");
}
pub(super) fn ray(mode: SimdMode) {
    let mut log = parity::Transcript::new("baryx.bench.d10.v1");
    let mut error = 0.;
    for sign in [-1., 1.] {
        let x = sign * 1e8;
        let mut w = World3dF64::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let mut ids = Vec::new();
        for i in (0..200).rev().chain([0]) {
            ids.push(
                w.mount_static_chunk(chunk(
                    DVec3::new(x + i as f64 * 0.001, 0., 0.),
                    Vec3::splat(0.5),
                ))
                .unwrap(),
            );
        }
        for i in 0..200 {
            let o = DVec3::new(x - 50000., 0., 0.);
            let h = w
                .cast_ray_f64(o, Vec3::X, 50001., QueryFilter3d::ALL)
                .unwrap()
                .unwrap();
            log.hit(&h);
            if matches!(i, 0 | 99 | 199) {
                log.record(&w, "d10", sign, i + 1);
            }
            error = max_f64(error, (h.t - (49999.5 + i as f64 * 0.001)).abs());
            assert!((h.t - (49999.5 + i as f64 * 0.001)).abs() <= 0.00025 && h.subshape_id == 7);
            assert_eq!(h.shape_id.index, 199 - i as u32);
            if i == 0 {
                let tie = w
                    .cast_ray_f64(o, Vec3::X, 50001., {
                        let mut f = QueryFilter3d::ALL;
                        f.exclude_body = Some(h.body_id);
                        f
                    })
                    .unwrap()
                    .unwrap();
                log.hit(&tie);
                assert_eq!(h.t, tie.t);
                assert!(tie.shape_id > h.shape_id);
            }
            if i == 0 {
                w.unmount_static_chunk(ids.pop().unwrap()).unwrap();
            }
            w.unmount_static_chunk(ids.pop().unwrap()).unwrap();
        }
    }
    log.finish("d10", 200);
    println!("chunks=201 peak_error_m={error}");
}
