use super::*;
#[test]
fn minimum_area_and_circle_supports_on_asymmetric_clouds() {
    let mut seed = 19u32;
    let mut coord = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 16) as f32 / 65536. - 0.5) * 4.
    };
    for _ in 0..96 {
        let mut v = [V::ZERO; 12];
        for p in &mut v {
            *p = V::new(coord(), coord())
        }
        let c = bounding_circle_2d(&v).unwrap();
        let b = oriented_bounding_box_2d(&v).unwrap();
        let mut support = Vec::new();
        for p in v {
            let d = (p - c.center).length();
            assert!(d <= c.radius + 0.000001);
            if (d - c.radius).abs() < 0.000003 {
                support.push(p - c.center)
            }
            let q = p - b.center;
            assert!(q.dot(b.axis_x).abs() <= b.half_extents.x + 0.000001);
            assert!(q.dot(b.axis_y).abs() <= b.half_extents.y + 0.000001);
        }
        // A minimal disk has a diameter pair or three active points surrounding the center.
        assert!(support.len() >= 2);
        for &p in &support {
            assert!(
                support
                    .iter()
                    .any(|&q| p.perp_dot(q) > 0.000001 || (p + q).length() < 0.00001)
            );
        }
        // Exhaustively project onto every point-pair axis, independent of caliper order.
        let mut min = f32::INFINITY;
        for (i, &a) in v.iter().enumerate() {
            for &p in &v[..i] {
                let u = (p - a).normalize_or_zero();
                let mut lo = V::splat(f32::INFINITY);
                let mut hi = -lo;
                for q in v {
                    let local = V::new(q.dot(u), q.perp_dot(u));
                    lo = lo.min(local);
                    hi = hi.max(local)
                }
                let d = hi - lo;
                if d.x * d.y < min {
                    min = d.x * d.y
                }
            }
        }
        near(b.half_extents.x * b.half_extents.y * 4., min);
        v.reverse();
        assert_eq!(bounding_circle_2d(&v).unwrap(), c);
        assert_eq!(oriented_bounding_box_2d(&v).unwrap(), b);
    }
}
#[test]
fn narrow_gap_survives_large_relative_offsets_in_both_orders() {
    let a = Shape2d::Circle(Circle2d::try_new_at(V::X * 50_000., 0.125).unwrap());
    let b = Shape2d::Circle(Circle2d::try_new_at(V::X * 0.251, 0.125).unwrap());
    let t = at(V::X * 50_000.);
    for (s, x, r, y) in [(&a, ID, &b, t), (&b, t, &a, ID)] {
        assert_eq!(shape_distance_2d(s, x, r, y), Some(0.251_f32 - 0.25));
        assert!(!intersection_test_2d(s, x, r, y));
    }
    let s = Shape2d::Polygon(ConvexPolygon2d::try_from_points(&tile(0., 0., 2.), 0.5).unwrap());
    let n = V::new(0.6, 0.8);
    let p = V::splat(2.) + n * 0.25;
    let h = try_project_point_2d(&s, ID, p, M::Auto).unwrap();
    assert!(h.is_inside);
    near(h.signed_distance(), -0.25);
    close(h.normal, n);
    close(h.point, V::splat(2.) + n * 0.5);
    let c = Shape2d::Capsule(Capsule2d::try_from_segment(-V::X, V::X, 0.5).unwrap());
    let h = project_point_2d(&c, ID, V::X * 0.3, M::Auto);
    assert_eq!(h.point, V::new(0.3, 0.5));
    near(h.signed_distance(), -0.5);
    for count in [0, 7, u32::MAX] {
        let cfg = TessellationConfig2d {
            arc_segments: count,
        };
        let ring = outline_segments_2d(&disk(0.5), ID, cfg);
        assert_eq!(ring.len(), count.clamp(4, 4096) as usize);
        assert_eq!(ring[0][0], ring[ring.len() - 1][1]);
        let cap = outline_segments_2d(&c, ID, cfg);
        assert!(cap.iter().map(|[a, b]| a.perp_dot(*b)).sum::<f32>() > 0.)
    }
}
#[test]
fn exact_region_tests_reject_empty_corners_and_include_contained_regions() {
    let v = [[0., 0.], [2., 0.], [0., 2.]];
    let line = PolylineBvh2d::from_arrays(&v, &[[1, 2]]).unwrap();
    let mesh = TriangleMesh2d::from_arrays(&v, &[[0, 1, 2]]).unwrap();
    for m in MODES {
        let mut ids = vec![1];
        for (x, edge, filled) in [(1.5, false, false), (0.2, false, true), (1., true, true)] {
            let b = Aabb2::new(V::splat(x), V::splat(x + 0.1));
            line.query_aabb(b, m, &mut ids);
            assert_eq!(!ids.is_empty(), edge);
            mesh.query_aabb(b, m, &mut ids);
            assert_eq!(!ids.is_empty(), filled);
        }
    }
    let mut compound = MutableCompoundShape2d::new();
    let mut handles = vec![];
    for i in 0..28 {
        handles.push(
            compound
                .add_child(rect(0.5, 0.5), at(V::X * (i as f32 * 2.)), 1.)
                .unwrap(),
        )
    }
    compound.remove_child(handles[9]).unwrap();
    compound
        .replace_child_transform(handles[24], at(V::X * 18.))
        .unwrap();
    let t = frame();
    let p = t.transform_point(V::X * 18.);
    let mut out = Vec::new();
    get_segments_in_aabb_2d(
        &compound,
        t,
        Aabb2::new(p - V::ONE, p + V::ONE),
        Default::default(),
        &mut out,
    );
    assert_eq!(out.len(), 4);
    let h = project_point_2d(&compound, t, p, M::Auto);
    assert_eq!(h.subshape_id, 24);
}
