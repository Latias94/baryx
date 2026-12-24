//! Differential gates for the committed nearest-hit traversal.
#![forbid(unsafe_code)]
#[cfg(feature = "f64-world")]
use baryx_3d::foundation::bvh::Bvh4Leaf3d;
use baryx_3d::*;

fn compare<P: WorldPos3>(
    w: &World3dCore<P>,
    o: DVec3,
    dir: Vec3,
    limit: f64,
    f: QueryFilter3d,
) -> Option<WorldRayHit3d<P>> {
    let fast = w.cast_ray_f64(o, dir, limit, f).unwrap();
    let reference = w
        .cast_ray_f64_with_collector(o, dir, limit, f, |_| true)
        .unwrap();
    let bits = |h: WorldRayHit3d<P>| {
        let p = h.point.to_dvec3();
        let n = h.normal;
        (
            h.t.to_bits(),
            [p.x, p.y, p.z].map(f64::to_bits),
            [n.x, n.y, n.z].map(f32::to_bits),
            h.shape_id,
            h.subshape_id,
            h.body_id,
            h.user_data,
        )
    };
    assert_eq!(fast.map(bits), reference.map(bits), "{o:?} {dir:?} {limit}");
    fast
}
fn cube() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()))
}
#[test]
fn closest_matches_ordered_collector_before_and_after_publication() {
    for simd_mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let first = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let first_shape = w.attach_shape(first, cube()).unwrap();
        let second = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        let second_shape = w.attach_shape(second, cube()).unwrap();
        for i in 1..65 {
            let mut b = BodyDesc3d::static_at(Vec3::new(i as f32 * 2., (i % 3) as f32, 0.));
            if i % 4 == 0 {
                b.rotation = Quat::from_axis_angle(Vec3::Z, 0.37);
            }
            let id = w.create_body(b).unwrap();
            let mut d = if i % 5 == 0 {
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap()))
            } else {
                cube()
            };
            d.filter = CollisionFilter::new(1 << (i % 3), 3);
            d.is_sensor = i % 7 == 0;
            d.user_data = i;
            w.attach_shape(id, d).unwrap();
        }
        let all = QueryFilter3d::ALL;
        let o = DVec3::new(-2., 0., 0.);
        for publish in [false, true] {
            if publish {
                w.sync_queries().unwrap();
            }
            assert_eq!(
                compare(&w, o, Vec3::X, 1.5, all).unwrap().shape_id,
                first_shape
            );
            assert!(compare(&w, o, Vec3::X, 1.5f64.next_down(), all).is_none());
            assert_eq!(
                compare(
                    &w,
                    o,
                    Vec3::X,
                    5.,
                    QueryFilter3d {
                        exclude_body: Some(first),
                        ..all
                    }
                )
                .unwrap()
                .shape_id,
                second_shape
            );
            for (origin, dir) in [
                (DVec3::ZERO, Vec3::Y),
                (DVec3::new(-2., -2., -2.), Vec3::splat(3.)),
                (DVec3::new(140., 0.5, 0.), Vec3::new(-7., -0., 0.)),
                (DVec3::new(-2., 0.5, 0.), Vec3::new(1., 1.0e-22, 0.)),
                (DVec3::new(16., 1., 5.), -Vec3::Z),
                (DVec3::new(-1., 9., 0.), Vec3::X),
            ] {
                compare(&w, origin, dir, 200., all);
            }
            for i in 0..128 {
                let origin = DVec3::new(i as f64, 4., 0.25);
                for collision in [
                    CollisionFilter::ALL,
                    CollisionFilter::new(2, 4),
                    CollisionFilter::new(4, 1),
                ] {
                    compare(
                        &w,
                        origin,
                        Vec3::new(0.75, -2., -0.125),
                        10.,
                        QueryFilter3d {
                            collision,
                            exclude_sensors: true,
                            ..all
                        },
                    );
                }
            }
            let ray = Ray3d {
                origin: Vec3::new(-2., 0., 0.),
                dir: Vec3::X,
                max_t: 4.,
            };
            let hit = w
                .cast_ray_with_collector(ray, all, |h| h.shape_id != first_shape)
                .unwrap()
                .unwrap();
            assert_eq!(hit.shape_id, second_shape);
            assert_eq!(w.cast_ray(ray, all).unwrap().unwrap().shape_id, first_shape);
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn far_boxes_and_rebased_chunks_keep_sub_ulp_distances() {
    let mut w = World3dF64::new();
    let x = 100_000_000.;
    let mut nearest = None;
    for offset in [0.002, 0.001] {
        let b = w
            .create_body(BodyDesc3d::static_at(DVec3::new(x + offset, 0., 0.)))
            .unwrap();
        nearest = Some(w.attach_shape(b, cube()).unwrap());
    }
    let h = Vec3::splat(0.5);
    w.mount_static_chunk(StaticChunkBvh4_3d::prepare(
        DVec3::new(x, 3., 0.),
        vec![Bvh4Leaf3d {
            bounds: Aabb3::new(-h, h),
            leaf_id: 17,
            tie_key: 0,
            filter: CollisionFilter::ALL,
        }],
    ))
    .unwrap();
    w.sync_queries().unwrap();
    for start in [x - 50_000., x - 1.001, x - 8.] {
        for y in [0., 3.] {
            let hit = compare(
                &w,
                DVec3::new(start, y, 0.),
                Vec3::X,
                51000.,
                QueryFilter3d::ALL,
            )
            .unwrap();
            if y == 0. {
                assert_eq!(Some(hit.shape_id), nearest);
            } else {
                assert_eq!(hit.subshape_id, 17);
            }
        }
    }
}
