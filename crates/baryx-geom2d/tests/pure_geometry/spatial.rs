use super::*;
fn bits(h: QueryHit2d) -> ([u32; 5], u32, u32, u64) {
    (
        [h.t, h.point.x, h.point.y, h.normal.x, h.normal.y].map(f32::to_bits),
        h.item_index,
        h.subshape_id,
        h.user_data,
    )
}
#[test]
fn rounded_down_polyline_hit_keeps_lower_index_tie() {
    let vertices = [
        V::new(1., -1.),
        V::new(1., 1.),
        V::new(0., -1.),
        V::new(2., 1.),
    ];
    let line = PolylineBvh2d::try_new(&vertices, &[[0, 1], [2, 3]]).unwrap();
    let ray = Ray2d {
        origin: V::ZERO,
        dir: V::X * 25.,
        max_t: 1.,
    };
    for mode in MODES {
        let hit = line.raycast(ray, mode).unwrap();
        assert_eq!((hit.t, hit.item_index), (1. / 25., 0));
        let mut collector = ClosestHitCollector2d {
            hit: Some(QueryHit2d {
                item_index: 1,
                ..hit
            }),
        };
        line.raycast_with_collector(ray, mode, &mut collector);
        assert_eq!(collector.hit, Some(hit));
        assert!(
            line.raycast(
                Ray2d {
                    max_t: hit.t,
                    ..ray
                },
                mode
            )
            .is_none()
        );
    }
}
#[test]
fn polyline_respects_query_limit_immediately_below_one_third() {
    let line = PolylineBvh2d::try_new(&[V::new(1., -1.), V::new(1., 1.)], &[[0, 1]]).unwrap();
    let ray = Ray2d {
        origin: V::ZERO,
        dir: V::X * 3.,
        max_t: f32::from_bits(0x3eaa_aaaa),
    };
    for mode in MODES {
        assert!(line.raycast(ray, mode).is_none());
        assert!(
            line.raycast(
                Ray2d {
                    max_t: ray.max_t.next_up(),
                    ..ray
                },
                mode
            )
            .is_some()
        );
    }
}
#[test]
fn large_world_quarter_meter_edges_and_interior_diagonal() {
    let o = V::new(50_000., -37_500.);
    let v = tile(0., 0., 0.25).map(|p| o + p);
    let line = PolylineBvh2d::try_new(&v, &[[1, 2], [3, 0]]).unwrap();
    let mesh = TriangleMesh2d::try_new(&v, &[[0, 1, 2], [3, 2, 0]]).unwrap();
    let scene = StaticScene2d::try_new(vec![item(rect(0.125, 0.125), at(o + V::splat(0.125)), 75)])
        .unwrap();
    let target = o + V::Y * 0.125;
    let ray = Ray2d {
        origin: target - V::X * 2.,
        dir: V::X * 4.,
        max_t: 0.5,
    };
    for m in MODES {
        let hits = [
            line.raycast(ray, m).unwrap(),
            mesh.raycast(ray, m).unwrap(),
            scene.raycast_closest(ray, F::ALL, m).unwrap(),
        ];
        for h in hits {
            assert_eq!(h.t, 0.5);
            assert_eq!(h.point, target);
            assert_eq!(h.normal, -V::X)
        }
        assert_eq!(hits[0].subshape_id, 1);
        assert_eq!(hits[1].subshape_id, 1);
        for h in [
            line.project_point(ray.origin, m).unwrap(),
            mesh.project_point(ray.origin, m).unwrap(),
            scene.project_point(ray.origin, F::ALL, m).unwrap().hit,
        ] {
            assert_eq!(h.point, target);
            assert_eq!(h.distance, 2.);
            assert_eq!(h.normal, -V::X)
        }
        let p = mesh.project_point(o + V::splat(0.125), m).unwrap();
        assert_eq!(p.signed_distance(), -0.125);
        assert!(p.is_inside);
        assert_eq!((p.point - o - V::splat(0.125)).length(), 0.125);
        let mut out = vec![];
        line.query_aabb(Aabb2::new(target, target), m, &mut out);
        assert_eq!(out, [1]);
        let mut clipped = vec![];
        line.get_segments_in_aabb(
            Aabb2::new(target - V::splat(0.0625), target + V::splat(0.0625)),
            &mut clipped,
        );
        assert_eq!(clipped, [[target + V::Y * 0.0625, target - V::Y * 0.0625]]);
    }
    for p in v {
        assert!(mesh.contains_point(p))
    }
    assert!(!mesh.contains_point(o + V::splat(0.26)));
}
#[test]
fn scene_rays_sweeps_and_nearest_commute_with_frame_changes() {
    for t in [ID, frame()] {
        let mut builder = StaticScene2d::builder();
        builder.add(item(rect(0.75, 1.25), t, 9));
        for i in 2..40 {
            builder.add(item(
                disk(0.5),
                at(t.transform_point(V::Y * (i as f32 * 2.))),
                i,
            ));
        }
        let scene = builder.build().unwrap();
        let start = t.transform_point(-V::X * 4.);
        let d = t.q.rotate(V::X * 6.);
        let r = Ray2d {
            origin: start,
            dir: d,
            max_t: 1.,
        };
        let n = t.q.rotate(-V::X);
        let p = t.transform_point(-V::X * 0.75);
        for m in MODES {
            let hit = scene.raycast_closest(r, F::ALL, m).unwrap();
            near(hit.t, 3.25 / 6.);
            close(hit.normal, n);
            close(hit.point, p);
            assert_eq!(hit.user_data, 9);
            let hit = scene
                .cast_shape(&disk(0.25), at(start), d, 1., F::ALL, m)
                .unwrap();
            near(hit.hit.fraction, 0.5);
            close(hit.hit.contact_normal, n);
            close(hit.hit.witness_target, p);
            assert_eq!(hit.user_data, 9);
            let hit = scene.project_point(start, F::ALL, m).unwrap();
            near(hit.hit.distance, 3.25);
            close(hit.hit.normal, n);
            close(hit.hit.point, p);
            let mut out = vec![];
            scene.overlap_shape(&disk(0.5), at(p), F::ALL, m, &mut out);
            assert_eq!(out, [0]);
            scene.overlap_aabb(Aabb2::new(p, p), F::NONE, m, &mut out);
            assert!(out.is_empty());
        }
    }
}
#[test]
fn collector_bits_match_brute_force_with_coincident_leaves_masks_and_ties() {
    let mut items = vec![];
    for i in 0..96 {
        let mut it = item(
            if i % 3 == 0 {
                disk(0.5)
            } else {
                rect(0.5, 0.75)
            },
            at(V::new(((i * 17) % 13) as f32, (i % 4) as f32 * 0.25)),
            900 - i,
        );
        it.filter = F::new(1 << (i % 3), 1 << (i % 2));
        items.push(it)
    }
    let mut scene = StaticScene2d::try_new(items).unwrap();
    let mut out = Vec::with_capacity(96);
    let ptr = out.as_ptr();
    for filter in [F::ALL, F::new(1, 2), F::new(2, 5), F::NONE] {
        for y in [-0.125, 0.25, 0.75, 1.5] {
            let r = Ray2d {
                origin: V::new(-3., y),
                dir: V::X * 1.5,
                max_t: 12.,
            };
            let mut oracle: Vec<_> = scene
                .items()
                .iter()
                .enumerate()
                .filter(|(_, it)| it.filter.matches(filter))
                .filter_map(|(i, it)| {
                    let h = raycast_shape_2d(&it.shape, it.transform, r)?;
                    Some(QueryHit2d {
                        t: h.t,
                        point: h.point,
                        normal: h.normal,
                        item_index: i as u32,
                        subshape_id: 0,
                        user_data: it.user_data,
                    })
                })
                .collect();
            oracle
                .sort_unstable_by(|a, b| a.t.total_cmp(&b.t).then(a.item_index.cmp(&b.item_index)));
            let first_hit = |mode| {
                let mut c = AnyHitCollector2d::default();
                scene.raycast_with_collector(r, filter, mode, &mut c);
                c.hit.map(bits)
            };
            let first = first_hit(M::Scalar4);
            for m in MODES {
                scene.raycast_all(r, filter, m, &mut out);
                assert_eq!(out.as_ptr(), ptr);
                assert!(
                    out.iter()
                        .copied()
                        .map(bits)
                        .eq(oracle.iter().copied().map(bits))
                );
                let mut c = ClosestHitCollector2d::default();
                scene.raycast_with_collector(r, filter, m, &mut c);
                assert_eq!(c.hit.map(bits), oracle.first().copied().map(bits));
                assert_eq!(c.max_t(), oracle.first().map_or(f32::INFINITY, |h| h.t));
                assert_eq!(scene.raycast_any(r, filter, m), !oracle.is_empty());
                let any = first_hit(m);
                assert_eq!(any, first);
                assert_eq!(any.is_none(), oracle.is_empty());
                if let Some(h) = any {
                    assert!(oracle.iter().copied().map(bits).any(|x| x == h))
                }
                let mut batch = vec![];
                scene.raycast_batch(&[r, r], filter, m, &mut batch);
                assert_eq!(batch, [c.hit, c.hit]);
                let p = scene.project_point(r.origin, filter, m);
                let expected = scene
                    .items()
                    .iter()
                    .enumerate()
                    .filter(|(_, it)| it.filter.matches(filter))
                    .map(|(i, it)| {
                        (
                            i as u32,
                            project_point_2d(&it.shape, it.transform, r.origin, M::Scalar4),
                        )
                    })
                    .min_by(|a, b| a.1.distance.total_cmp(&b.1.distance));
                assert_eq!(p.map(|h| (h.item_index, h.hit)), expected);
            }
        }
    }
    assert!(
        scene
            .rebuild(vec![item(disk(0.5), at(V::splat(f32::NAN)), 0)])
            .is_err()
    );
    assert_eq!(scene.items().len(), 96);
    scene.rebuild(vec![]).unwrap();
    assert!(scene.project_point(V::ZERO, F::ALL, M::Auto).is_none());
}
#[test]
fn indexed_collectors_preserve_input_ordinals_and_stop_immediately() {
    let mut vertices = vec![];
    let mut edges = vec![];
    let mut faces = vec![];
    for i in 0..64 {
        let x = ((i * 7) % 16) as f32;
        let p = V::X * x;
        vertices.extend([p - V::Y, p + V::Y, p + V::X * 0.5]);
        edges.push([3 * i, 3 * i + 1]);
        faces.push([3 * i, 3 * i + 1, 3 * i + 2]);
    }
    let line = PolylineBvh2d::try_new(&vertices, &edges).unwrap();
    let mesh = TriangleMesh2d::try_new(&vertices, &faces).unwrap();
    let ray = Ray2d {
        origin: -V::X,
        dir: V::X,
        max_t: 20.,
    };
    struct Stop(usize);
    impl QueryCollector2d for Stop {
        fn finished(&self) -> bool {
            self.0 == 1
        }
        fn add_hit(&mut self, _: QueryHit2d) {
            self.0 += 1
        }
    }
    let mut expected: Vec<_> = (0..64)
        .map(|i| {
            let x = ((i * 7) % 16) as f32;
            QueryHit2d {
                t: 1. + x,
                point: V::X * x,
                normal: V::new(-1., 0.),
                item_index: i,
                user_data: 0,
                subshape_id: i,
            }
        })
        .collect();
    expected.sort_unstable_by_key(|h| (h.t as u32, h.item_index));
    for m in MODES {
        for is_line in [true, false] {
            let mut all = vec![];
            let mut stop = Stop(0);
            let mut closest = ClosestHitCollector2d::default();
            let mut any = AnyHitCollector2d::default();
            macro_rules! check {
                ($s:expr) => {{
                    $s.raycast_with_collector(ray, m, &mut AllHitsCollector2d::new(&mut all));
                    $s.raycast_with_collector(ray, m, &mut stop);
                    $s.raycast_with_collector(ray, m, &mut closest);
                    $s.raycast_with_collector(ray, m, &mut any);
                }};
            }
            if is_line {
                check!(line)
            } else {
                check!(mesh)
            }
            assert_eq!(stop.0, 1);
            assert!(
                all.iter()
                    .copied()
                    .map(bits)
                    .eq(expected.iter().copied().map(bits))
            );
            assert_eq!(closest.hit.map(bits), Some(bits(expected[0])));
            assert!(
                expected
                    .iter()
                    .copied()
                    .map(bits)
                    .any(|h| Some(h) == any.hit.map(bits))
            );
        }
    }
    let mut c = ClosestHitCollector2d::default();
    raycast_shape_2d_with_collector(&disk(0.5), ID, ray, &mut c);
    assert_eq!(c.max_t(), 0.5);
}
