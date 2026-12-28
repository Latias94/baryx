//! Independent geometry oracles across scale, frame, topology and SIMD modes.
use alloc::{sync::Arc, vec, vec::Vec};
use baryx_foundation::{
    bvh::{CollisionFilter as F, Ray2d},
    math::{Aabb2, Rot2, Transform2 as T, Vec2 as V, sqrt_f32},
    simd::SimdMode as M,
};
use baryx_geom2d::*;
extern crate alloc;
#[path = "pure_geometry/numeric.rs"]
mod numeric;
#[path = "pure_geometry/spatial.rs"]
mod spatial;
#[path = "pure_geometry/terrain.rs"]
mod terrain;
const MODES: [M; 3] = [M::Scalar4, M::Wide4, M::Auto];
const ID: T = T::IDENTITY;

fn at(p: V) -> T {
    T { p, ..ID }
}
fn disk(r: f32) -> Shape2d {
    Shape2d::Circle(Circle2d::try_new(r).unwrap())
}
fn rect(x: f32, y: f32) -> Shape2d {
    Shape2d::Box(Box2d::try_new(V::new(x, y)).unwrap())
}
fn frame() -> T {
    T {
        p: V::new(13.7, -4.2),
        q: Rot2::from_radians(137_f32.to_radians()),
    }
}
fn item(shape: Shape2d, transform: T, user_data: u64) -> StaticSceneItem2d {
    StaticSceneItem2d {
        shape,
        transform,
        user_data,
        filter: F::ALL,
    }
}
#[track_caller]
fn near(a: f32, b: f32) {
    assert!((a - b).abs() < 0.00002, "{a} != {b}")
}
#[track_caller]
fn close(a: V, b: V) {
    near(a.x, b.x);
    near(a.y, b.y)
}
fn area(p: &[V]) -> f32 {
    p.iter()
        .enumerate()
        .map(|(i, &a)| a.perp_dot(p[(i + 1) % p.len()]))
        .sum::<f32>()
        * 0.5
}
fn tile(x: f32, y: f32, s: f32) -> [V; 4] {
    [V::ZERO, V::X, V::splat(1.), V::Y].map(|v| (V::new(x, y) + v) * s)
}

#[test]
fn sparse_compounds_prune_pairs_and_follow_refits() {
    use core::cell::Cell;
    struct Counted<'a>(&'a MutableCompoundShape2d, Cell<usize>);
    impl ShapeParts2d for Counted<'_> {
        fn parts_bounds(&self, t: T) -> Option<Aabb2> {
            self.0.parts_bounds(t)
        }
        fn visit_parts(&self, t: T, mut f: impl FnMut(u32, &Shape2d, T) -> bool) -> bool {
            self.0.visit_parts(t, |i, s, t| {
                self.1.set(self.1.get() + 1);
                f(i, s, t)
            })
        }
        fn visit_region(
            &self,
            t: T,
            b: Aabb2,
            mut f: impl FnMut(u32, &Shape2d, T) -> bool,
        ) -> bool {
            self.0.visit_region(t, b, |i, s, t| {
                self.1.set(self.1.get() + 1);
                f(i, s, t)
            })
        }
    }
    const N: usize = 128;
    let mut a = MutableCompoundShape2d::new();
    let mut b = MutableCompoundShape2d::new();
    for i in 0..N {
        let t = at(V::X * (4 * i) as f32);
        a.add_child(disk(0.5), t, 1.).unwrap();
        b.add_child(disk(0.5), t, 1.).unwrap();
    }
    // A removed outlier must no longer inflate the hierarchy's rounding pad.
    let outlier = b.add_child(disk(0.5), at(V::X * 1e12), 1.).unwrap();
    b.remove_child(outlier).unwrap();
    for delta in [V::X * 2., V::Y * 1024., V::X * 1024.] {
        let t = at(delta);
        let counted = Counted(&b, Cell::new(0));
        assert!(!intersection_test_2d(&a, ID, &counted, t));
        assert_eq!(counted.1.get(), 0);
        let h = closest_points_2d(&a, ID, &counted, t).unwrap();
        let gap = if delta.x == 1024. {
            1024. - 4. * (N - 1) as f32
        } else {
            delta.length()
        };
        assert_eq!(h.distance, gap - 1.);
        assert!(counted.1.get() <= 4 * N, "{} leaf visits", counted.1.get());
        assert_eq!(closest_points_2d(&a, ID, &b, t), Some(h));
    }
    let last = b.children().last().unwrap().0;
    b.replace_child_transform(last, at(-V::X * 2.)).unwrap();
    assert!(intersection_test_2d(&a, ID, &b, at(V::X * 2.)));
    assert_eq!(shape_distance_2d(&a, ID, &b, at(V::X * 2.)), Some(0.));
}

#[test]
fn pruned_compound_witnesses_match_slot_order_exhaustive_search() {
    struct Exhaustive<'a>(&'a MutableCompoundShape2d);
    impl ShapeParts2d for Exhaustive<'_> {
        fn visit_parts(&self, t: T, f: impl FnMut(u32, &Shape2d, T) -> bool) -> bool {
            self.0.visit_parts(t, f)
        }
    }
    let mut a = MutableCompoundShape2d::new();
    let mut b = MutableCompoundShape2d::new();
    for i in 0..16 {
        let pos = V::new((i % 4) as f32, (i / 4) as f32) * 3.;
        a.add_child(rect(0.55, 0.3), at(pos), 1.).unwrap();
        b.add_child(disk(0.375), at(pos), 1.).unwrap();
    }
    for t in [
        ID,
        frame(),
        T {
            p: V::new(50_000., -10.),
            ..frame()
        },
    ] {
        for offset in [V::X * 0.5, V::X * 1.5, V::Y * 22., V::new(13., 17.)] {
            let u = T {
                p: t.transform_point(offset),
                ..t
            };
            let expected = closest_points_2d(&Exhaustive(&a), t, &Exhaustive(&b), u).unwrap();
            assert_eq!(closest_points_2d(&a, t, &b, u), Some(expected));
            assert_eq!(intersection_test_2d(&a, t, &b, u), expected.distance == 0.);
        }
    }
}

#[test]
fn scene_preserves_sub_ulp_contacts_at_large_translations() {
    let t = at(V::X * 50_000.);
    let scene = StaticScene2d::try_new(vec![item(disk(0.1265), t, 42)]).unwrap();
    let ray = Ray2d {
        origin: V::X * 50_001.,
        dir: -V::X,
        max_t: 0.874,
    };
    for m in MODES {
        let h = scene.raycast_closest(ray, F::ALL, m).unwrap();
        near(h.t, 0.8735);
        assert_eq!(scene.raycast_any(ray, F::ALL, m), Some(h));
        let mut all = vec![];
        scene.raycast_all(ray, F::ALL, m, &mut all);
        assert_eq!(all, [h]);
        let mut batch = vec![];
        scene.raycast_batch(&[ray], F::ALL, m, &mut batch);
        assert_eq!(batch, [Some(h)]);
        let mut ids = vec![];
        scene.overlap_shape(&disk(0.0065), at(V::X * 50_000.133), F::ALL, m, &mut ids);
        assert_eq!(ids, [0]);
        let hit = scene
            .cast_shape(&disk(0.005), at(ray.origin), -V::X * 0.869, F::ALL, m)
            .unwrap();
        near(hit.hit.fraction, 0.8685 / 0.869);
    }
}

#[test]
fn collinear_overlap_uses_an_exact_shared_endpoint() {
    for axis in [V::X, V::Y] {
        let [a, b, c, d] = [V::ZERO, axis * 49., axis, axis * 2.];
        let h = segment_distance_2d(a, b, c, d);
        assert_eq!((h.point_a, h.point_b, h.distance_sq), (c, c, 0.));
        assert_eq!((h.s, h.t), (1. / 49., 0.));
        let point = segment_distance_2d(c, c, b, a);
        assert_eq!((point.s, point.t, point.distance_sq), (0., 48. / 49., 0.));
        let segment = |x, y| Shape2d::Segment(Segment2d::try_new(x, y).unwrap());
        let (long, short) = (segment(a, b), segment(c, d));
        for (x, y) in [(&long, &short), (&short, &long)] {
            assert!(intersection_test_2d(x, ID, y, ID));
            assert_eq!(shape_distance_2d(x, ID, y, ID), Some(0.));
        }
        assert!(segment_distance_2d(a, b, -axis, -axis).distance_sq > 0.);
    }
}

#[test]
fn projection_cancels_the_local_center_before_narrowing() {
    let center = V::X * 50_000.;
    let circle = Shape2d::Circle(Circle2d::try_new_at(center, 0.005).unwrap());
    for m in MODES {
        let h = project_point_2d(&circle, at(-center), V::X * 0.0055, m);
        assert!(!h.inside && !h.is_inside);
        assert!(!point_in_shape_2d(&circle, at(-center), V::X * 0.0055));
        assert!((h.signed_distance() - 0.0005).abs() < 1e-9);
        assert_eq!(h.point, V::X * 0.005);
        assert_eq!(h.normal, V::X);
    }
}

#[test]
fn inverse_query_bounds_retain_rounded_world_boundary() {
    let line = PolylineBvh2d::from_arrays(&[[0., 0.1], [1., 0.1]], &[[0, 1]]).unwrap();
    let b = Aabb2::new(V::new(0., 1.1), V::new(1., 1.2));
    let mut out = vec![];
    get_segments_in_aabb_2d(&line, at(V::Y), b, Default::default(), &mut out);
    assert_eq!(out, [[b.min, V::new(1., 1.1)]]);
    out.clear();
    let above = Aabb2::new(V::new(0., 1.1_f32.next_up()), b.max);
    get_segments_in_aabb_2d(&line, at(V::Y), above, Default::default(), &mut out);
    assert!(out.is_empty());
}

#[test]
fn triangle_projection_preserves_vertex_slots_in_both_windings() {
    let vertices = [V::ZERO, V::X * 2., V::Y * 2.];
    for face in [[0, 1, 2], [0, 2, 1]] {
        let mesh = TriangleMesh2d::try_new(&vertices, &[face]).unwrap();
        for m in MODES {
            for (slot, i) in face.into_iter().enumerate() {
                let p = [-V::ONE, V::new(3., -1.), V::new(-1., 3.)][i as usize];
                let h = mesh.project_point(p, m).unwrap();
                assert_eq!(h.feature_id, FeatureId::new(slot as u8, 0, false));
                assert_eq!(h.point, vertices[i as usize]);
            }
            assert_eq!(
                mesh.project_point(V::splat(1.5), m).unwrap().feature_id,
                FeatureId::new(1, 1, false)
            );
        }
    }
}

#[test]
fn thin_triangle_cannot_split_its_own_opposite_edge() {
    let tri = [V::ZERO, V::X * 2., V::new(1., 0.01)];
    let loops = compute_chains_2d(&[&tri], 0.02).unwrap();
    assert_eq!(loops.len(), 1);
    assert_eq!(loops[0].segments.len(), 3);
    near(area(&loops[0].vertices), -0.01);
    assert!(matches!(
        compute_chains_2d(&[&tri], 1.1),
        Err(baryx_foundation::error::PhysicsError::DegenerateShape)
    ));
}

#[test]
fn heightfield_includes_the_last_ray_parameter() {
    let h = HeightField2d::try_new([0., 0.], 1., V::new(0.4, 0.)).unwrap();
    let ray = Ray2d {
        origin: V::new(-1., 7.),
        dir: V::new(0.2, -1.),
        max_t: 7.,
    };
    assert_eq!(h.raycast(ID, ray).unwrap().t, 7.);
}

#[test]
fn heightfield_keeps_nearly_parallel_front_faces() {
    let h = HeightField2d::try_new([0., 5000.], 5001., V::ZERO).unwrap();
    let ray = Ray2d {
        origin: V::splat(0.5),
        dir: V::new(5000., 4999.),
        max_t: 1.,
    };
    assert_eq!(h.raycast(ID, ray).unwrap().t, 0.5);
    assert!(
        h.raycast(
            ID,
            Ray2d {
                origin: ray.origin + ray.dir,
                dir: -ray.dir,
                ..ray
            }
        )
        .is_none()
    );
}

#[test]
fn scale_contracts_use_analytic_distances_areas_and_supports() {
    for s in [0.01, 1., 100.] {
        let a = rect(2. * s, s);
        let b = disk(0.5 * s);
        for m in MODES {
            let h = project_point_2d(&a, ID, V::Y * (0.25 * s), m);
            assert!(h.is_inside);
            near(h.signed_distance() / s, -0.75);
            close(h.point, V::Y * s);
            assert_eq!(h.normal, V::Y);
            let h = project_point_2d(&a, ID, V::Y * s, m);
            assert!(h.inside && h.is_inside);
            assert!(point_in_shape_2d(&a, ID, V::Y * s));
            assert_eq!(h.signed_distance().to_bits(), 0);
        }
        let t = at(V::new(5., 5.) * s);
        let h = closest_points_2d(&a, ID, &b, t).unwrap();
        near(h.distance / s, 4.5);
        close(h.point_a * (1. / s), V::new(2., 1.));
        close(h.point_b * (1. / s), V::new(4.7, 4.6));
        near(shape_distance_2d(&b, t, &a, ID).unwrap() / s, 4.5);
        for (x, expected) in [(0., true), (2.49, true), (2.51, false)] {
            let t = at(V::X * (x * s));
            assert_eq!(intersection_test_2d(&a, ID, &b, t), expected);
            assert_eq!(shape_distance_2d(&b, t, &a, ID) == Some(0.), expected)
        }
        let ring = [
            V::new(-2., -1.),
            V::new(2., -1.),
            V::new(2., 1.),
            V::new(-2., 1.),
        ]
        .map(|p| p * s);
        let (pos, neg) = split_polygon_by_line_2d(&ring, V::X * 2., s);
        near(area(&pos) / (s * s), 3.);
        near(area(&neg) / (s * s), 5.);
        let q = frame().q;
        let mut cloud = ring.map(|p| q.rotate(p)).to_vec();
        cloud.extend([V::ZERO, cloud[1]]);
        let hull = convex_hull_2d(&cloud);
        assert_eq!(hull.len(), 4);
        near(area(&hull) / (s * s), 8.);
        let obb = oriented_bounding_box_2d(&cloud).unwrap();
        let h = obb.half_extents * (1. / s);
        near(h.x * h.y, 2.);
        near(obb.axis_x.perp_dot(obb.axis_y), 1.);
        let c = bounding_circle_2d(&cloud).unwrap();
        near(c.radius / s, sqrt_f32(5.));
        near(c.center.length() / s, 0.);
        let a = tile(0., 0., s);
        let b = tile(1., 0., s);
        let loops = compute_chains_2d(&[&a, &b], s * 0.0001).unwrap();
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].segments.len(), 4);
        near(area(&loops[0].vertices) / (s * s), -2.);
    }
}
#[test]
fn reflected_outline_and_queries_commute_with_rigid_frames() {
    let p = ConvexPolygon2d::try_from_points(&[V::ZERO, V::X * 2., V::Y], 0.25).unwrap();
    let s = Shape2d::Scaled(Arc::new(
        ScaledShape2d::try_new(Shape2d::Polygon(p), V::new(-1.5, 1.5)).unwrap(),
    ));
    let f = frame();
    let cfg = TessellationConfig2d { arc_segments: 31 };
    let a = outline_segments_2d(&s, ID, cfg);
    let b = outline_segments_2d(&s, f, cfg);
    assert_eq!(a.len(), b.len());
    assert!(a.len() > 30);
    assert!(a.iter().map(|[u, v]| u.perp_dot(*v)).sum::<f32>() > 0.);
    for (i, [x, y]) in a.iter().enumerate() {
        assert_eq!(*y, a[(i + 1) % a.len()][0]);
        close(f.transform_point(*x), b[i][0]);
        close(f.transform_point(*y), b[i][1])
    }
    let p = V::new(-1., -2.);
    let h = project_point_2d(&s, ID, p, M::Auto);
    near(h.distance, 1.625);
    assert_eq!(h.normal, -V::Y);
    let q = project_point_2d(&s, f, f.transform_point(p), M::Auto);
    close(q.point, f.transform_point(h.point));
    close(q.normal, f.q.rotate(h.normal));
    near(q.distance, h.distance);
    for t in [ID, f] {
        near(
            shape_distance_2d(&s, t, &disk(0.5), at(t.transform_point(p))).unwrap(),
            1.125,
        )
    }
    let mut cropped = vec![];
    get_segments_in_aabb_2d(
        &rect(3., 1.),
        ID,
        Aabb2::new(V::new(-0.3, 0.), V::new(0.7, 2.)),
        cfg,
        &mut cropped,
    );
    assert_eq!(cropped, [[V::new(0.7, 1.), V::new(-0.3, 1.)]]);
}
#[test]
fn segment_crossings_containment_and_all_primitive_pairs() {
    let x = segment_distance_2d(-V::X, V::X, -V::Y, V::Y * 3.);
    assert_eq!((x.s, x.t, x.distance_sq), (0.5, 0.25, 0.));
    let x = segment_distance_2d(V::Y, V::Y, -V::X, V::X);
    assert_eq!((x.s, x.t, x.distance_sq), (0., 0.5, 1.));
    let x = segment_distance_2d(V::ZERO, V::X * 3., V::X, V::X * 4.);
    assert_eq!(x.distance_sq, 0.);
    let shapes = [
        disk(0.5),
        rect(0.5, 0.75),
        Shape2d::Capsule(Capsule2d::try_vertical(0.5, 0.5).unwrap()),
        Shape2d::Segment(Segment2d::try_new(-V::X * 0.5, V::X * 0.5).unwrap()),
        Shape2d::ChainSegment(
            build_chain_segments_2d(&[-V::X * 0.5, V::X * 0.5], false, None, None).unwrap()[0],
        ),
        Shape2d::Polygon(Box2d::try_new(V::splat(0.5)).unwrap().to_polygon()),
        Shape2d::Scaled(Arc::new(
            ScaledShape2d::try_new(rect(1., 1.), V::new(-0.5, 1.)).unwrap(),
        )),
    ];
    let mut compound = MutableCompoundShape2d::new_static();
    compound.add_child(disk(0.5), at(-V::X * 9.), 1.).unwrap();
    compound.add_child(rect(0.5, 1.), ID, 1.).unwrap();
    for a in &shapes {
        near(distance_to_point_2d(a, ID, V::X * 3.).unwrap(), 2.5);
        near(
            shape_distance_2d(&compound, ID, a, at(V::X * 3.)).unwrap(),
            2.,
        );
        for b in &shapes {
            assert!(intersection_test_2d(a, ID, b, ID));
            assert_eq!(shape_distance_2d(a, ID, b, ID), Some(0.));
            let h = closest_points_2d(a, ID, b, at(V::X * 3.)).unwrap();
            near(h.distance, 2.);
            near((h.point_a - h.point_b).length(), 2.);
            assert!(!intersection_test_2d(a, ID, b, at(V::X * 3.)))
        }
    }
    assert_eq!(
        project_point_2d(&compound, ID, V::X, M::Auto).subshape_id,
        1
    );
    let mut lines = Vec::new();
    get_segments_in_aabb_2d(
        &compound,
        ID,
        Aabb2::new(V::splat(-2.), V::splat(2.)),
        Default::default(),
        &mut lines,
    );
    assert_eq!(lines.len(), 4);
}
#[test]
fn invalid_and_degenerate_queries_fail_cleanly() {
    let bad = T {
        q: Rot2 { sin: 0., cos: 0. },
        ..ID
    };
    let s = disk(0.5);
    assert!(try_project_point_2d(&s, bad, V::ZERO, M::Auto).is_none());
    assert!(distance_to_point_2d(&s, ID, V::splat(f32::NAN)).is_none());
    assert!(!intersection_test_2d(&s, ID, &s, bad));
    assert!(shape_distance_2d(&s, bad, &s, ID).is_none());
    assert!(TriangleMesh2d::try_new(&[V::ZERO, V::X, V::X * 2.], &[[0, 1, 2]]).is_err());
    assert!(PolylineBvh2d::try_new(&[V::ZERO], &[[0, 1]]).is_err());
    assert!(bounding_circle_2d(&[]).is_none());
    assert!(oriented_bounding_box_2d(&[V::splat(f32::INFINITY)]).is_none());
    let line = [-V::X, V::ZERO, V::X];
    assert_eq!(convex_hull_points_2d(&line), [-V::X, V::X]);
    assert_eq!(bounding_circle_2d(&line).unwrap().radius, 1.);
    assert_eq!(oriented_bounding_box_2d(&line).unwrap().half_extents, V::X);
}
#[cfg(all(feature = "glam", feature = "bytemuck"))]
#[test]
fn glam_roundtrip_and_zero_copy_vertex_ingestion() {
    // Infer the glam pair through the foundation conversion boundary.
    let (position, rotation): (_, _) = frame().into();
    let p: V = position.into();
    let axis: V = rotation.into();
    assert_eq!(p, frame().p);
    assert_eq!(core::mem::size_of::<V>(), core::mem::size_of::<[f32; 2]>());
    assert_eq!(
        core::mem::align_of::<V>(),
        core::mem::align_of::<[f32; 2]>()
    );
    let v = vec![p, axis, V::ZERO];
    let borrowed = PolylineBvh2d::from_slice(&v, &[[0, 1]]).unwrap();
    let mesh = TriangleMesh2d::from_slice(&v, &[[0, 1, 2]]).unwrap();
    assert!(core::ptr::eq(v.as_slice(), borrowed.vertices()));
    assert!(core::ptr::eq(v.as_slice(), mesh.vertices()));
    let ptr = v.as_ptr();
    let line = PolylineBvh2d::from_vecs(v, vec![[0, 1]]).unwrap();
    assert_eq!(ptr, line.vertices().as_ptr());
    let raw = [[p.x, p.y], [axis.x, axis.y], [0., 0.]];
    assert_eq!(
        PolylineBvh2d::from_arrays(&raw, &[[0, 1]])
            .unwrap()
            .vertices(),
        line.vertices()
    );
}

#[test]
fn compound_edits_preserve_slot_ties_and_prune_distant_children() {
    let mut shape = MutableCompoundShape2d::new();
    let first = shape.add_child(disk(0.5), at(V::X * 2.), 1.).unwrap();
    for i in 1..257 {
        shape
            .add_child(disk(0.5), at(V::Y * (i as f32 + 3.)), 1.)
            .unwrap();
    }
    let last = shape.add_child(disk(0.5), at(-V::X * 2.), 1.).unwrap();
    let snapshot = shape.clone();
    shape.remove_child(first).unwrap();
    assert_eq!(
        project_point_2d(&shape, ID, V::ZERO, M::Auto).subshape_id,
        last.index
    );
    let replacement = shape.add_child(disk(0.5), at(V::X * 50.), 1.).unwrap();
    assert_eq!(replacement.index, first.index);
    assert_ne!(replacement.generation, first.generation);
    shape
        .replace_child_transform(replacement, at(V::X * 2.))
        .unwrap();
    for compound in [&snapshot, &shape] {
        for mode in MODES {
            let mut count = 0;
            compound.visit_near(ID, Aabb2::new(V::ZERO, V::ZERO), mode, |_, _, _| {
                count += 1;
                1.5
            });
            assert!(count <= 4);
            let hit = project_point_2d(compound, ID, V::ZERO, mode);
            assert_eq!((hit.distance, hit.subshape_id), (1.5, first.index));
        }
        let ray = Ray2d {
            origin: -V::X * 4.,
            dir: V::X,
            max_t: 8.,
        };
        let mut hits = Vec::with_capacity(2);
        raycast_shape_2d_with_collector(compound, ID, ray, &mut AllHitsCollector2d::new(&mut hits));
        assert_eq!(hits.len(), 2);
        assert_eq!(
            (hits[0].item_index, hits[1].item_index),
            (last.index, first.index)
        );
    }
}

#[test]
fn solid_boundaries_are_inside_and_open_edges_are_not() {
    let edge = Shape2d::Segment(Segment2d::try_new(-V::X, V::X).unwrap());
    let mesh = TriangleMesh2d::try_new(&[V::ZERO, V::X, V::Y], &[[0, 1, 2]]).unwrap();
    for m in MODES {
        for (s, inside) in [
            (disk(1.), true),
            (rect(1., 1.), true),
            (edge.clone(), false),
        ] {
            let h = project_point_2d(&s, ID, V::X, m);
            assert_eq!((h.inside, h.is_inside), (inside, inside));
            assert_eq!(point_in_shape_2d(&s, ID, V::X), inside);
            assert_eq!(h.signed_distance().to_bits(), 0);
        }
        let h = mesh.project_point(V::X, m).unwrap();
        assert!(h.inside && h.is_inside);
        assert_eq!(h.signed_distance().to_bits(), 0);
    }
}

#[test]
fn circular_skins_use_the_mean_absolute_scale_on_either_axis() {
    let polygon =
        Shape2d::Polygon(ConvexPolygon2d::try_from_points(&tile(0., 0., 2.), 0.5).unwrap());
    let capsule = Shape2d::Capsule(Capsule2d::try_vertical(1., 0.5).unwrap());
    for shape in [disk(0.5), polygon, capsule] {
        assert!(ScaledShape2d::try_new(shape.clone(), V::new(1., 1.01)).is_err());
        for scale in [V::new(1., -1.00008), V::new(-1.00008, 1.)] {
            let scaled = ScaledShape2d::try_new(shape.clone(), scale).unwrap();
            let r = match scaled.shape() {
                Shape2d::Circle(c) => c.radius,
                Shape2d::Capsule(c) => c.radius,
                Shape2d::Polygon(p) => p.radius,
                _ => unreachable!(),
            };
            assert_eq!(r, 0.5 * 1.00004);
        }
    }
}

#[test]
fn transform_tolerance_matches_across_geometry_entry_points() {
    let s = disk(0.5);
    for (cos, valid) in [(1.0004, true), (1.0006, false), (f32::NAN, false)] {
        let t = T {
            q: Rot2 { cos, sin: 0. },
            ..ID
        };
        assert_eq!(
            try_project_point_2d(&s, t, V::ZERO, M::Auto).is_some(),
            valid
        );
        assert_eq!(can_scale_be_rotated(t.q, V::ONE), valid);
        assert_eq!(
            MutableCompoundShape2d::new()
                .add_child(s.clone(), t, 1.)
                .is_ok(),
            valid
        );
        assert_eq!(
            StaticScene2d::try_new(vec![item(s.clone(), t, 1)]).is_ok(),
            valid
        );
    }
}
