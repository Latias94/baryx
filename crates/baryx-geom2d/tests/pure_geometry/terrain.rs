use super::*;
#[test]
fn stair_perimeter_has_no_tile_or_ghost_seams() {
    // Three bottom tiles, two on the next row. The horizontal exposed
    // edge spans two adjacent tiles, with no contact feature at x=1.
    let tiles = [(0., 0.), (1., 0.), (2., 0.), (0., 1.), (1., 1.)].map(|(x, y)| tile(x, y, 1.));
    let rings: Vec<_> = tiles.iter().map(|p| p.as_slice()).collect();
    let loops = compute_chains_2d(&rings, 0.0001).unwrap();
    assert_eq!(loops.len(), 1);
    let l = &loops[0];
    assert_eq!(l.segments.len(), 6);
    near(area(&l.vertices), -5.);
    near(l.segments.iter().map(|s| (s.b - s.a).length()).sum(), 10.);
    for (i, e) in l.segments.iter().enumerate() {
        assert_eq!(e.ghost1, l.segments[(i + 5) % 6].a);
        assert_eq!(e.ghost2, l.segments[(i + 1) % 6].b);
        assert!(!(e.a.x == 1. && e.b.x == 1.));
    }
    for i in 0..33 {
        let p = V::new(0.5 + i as f32 / 32., 2.19);
        let mut hits = 0;
        for &e in &l.segments {
            let m = collide_shape_2d(
                &disk(0.2),
                at(p),
                &Shape2d::ChainSegment(e),
                ID,
                0.,
                M::Auto,
            );
            if m.point_count > 0 {
                hits += 1;
                close(m.normal, -V::Y);
                assert_eq!((e.a, e.b), (V::new(0., 2.), V::new(2., 2.)))
            }
        }
        assert_eq!(hits, 1);
    }
}
#[test]
fn welding_splits_long_edges_preserves_holes_and_corner_islands() {
    let a = tile(0., 0., 1.).map(|p| V::new(p.x * 2., p.y));
    let b = tile(0., 1., 1.).map(|p| p + V::Y * 0.00001);
    let c = tile(1., 1., 1.);
    let loops = compute_chains_2d(&[&a, &b, &c], 0.0001).unwrap();
    assert_eq!(loops.len(), 1);
    near(area(&loops[0].vertices), -4.);
    let a = tile(0., 0., 1.);
    let b = tile(1., 1., 1.);
    assert_eq!(compute_chains_2d(&[&a, &b], 0.).unwrap().len(), 2);
    let tiles: Vec<_> = (0..9)
        .filter(|&i| i != 4)
        .map(|i| tile((i % 3) as f32, (i / 3) as f32, 1.))
        .collect();
    let refs: Vec<_> = tiles.iter().map(|p| p.as_slice()).collect();
    let loops = compute_chains_2d(&refs, 0.).unwrap();
    assert_eq!(loops.len(), 2);
    assert_eq!(loops.iter().map(|l| area(&l.vertices)).sum::<f32>(), -8.);
    assert!(compute_chains_2d(&refs, -0.01).is_err());
}
#[test]
fn terrain_columns_interpolation_clipping_and_one_sided_contacts() {
    let h = HeightField2d::try_new([0., 1., 1., 0., -0.5], 0.75, V::new(-1., 0.5)).unwrap();
    h.validate().unwrap();
    assert_eq!(h.height_at_x(-0.625), Some(1.));
    assert_eq!(h.height_at_x(2.), Some(0.));
    assert_eq!(h.height_at_x(2.01), None);
    assert_eq!(h.aabb(ID), Aabb2::new(V::new(-1., 0.), V::new(2., 1.5)));
    let mut out = vec![];
    let b = Aabb2::new(V::new(-0.125, 1.), V::new(0.25, 2.));
    h.get_segments_in_aabb(ID, b, &mut out);
    assert_eq!(out, [[V::new(-0.125, 1.5), V::new(0.25, 1.5)]]);
    for t in [ID, frame()] {
        let p = t.transform_point(V::new(0., 1.5));
        let up = t.q.rotate(V::Y);
        let ray = Ray2d {
            origin: p + up,
            dir: -up,
            max_t: 2.,
        };
        let hit = h.raycast(t, ray).unwrap();
        near(hit.t, 1.);
        close(hit.point, p);
        close(hit.normal, up);
        assert_eq!(hit.item_index, 1);
        assert!(
            h.raycast(
                t,
                Ray2d {
                    origin: p - up,
                    dir: up,
                    ..ray
                }
            )
            .is_none()
        );
        let proj = h.project_point(t, p + up).unwrap();
        close(proj.point, p);
        near(proj.distance, 1.);
        assert!(!proj.is_inside);
        let mut contacts = vec![];
        collide_shape_heightfield_2d(
            &disk(0.2),
            at(p + up * 0.19),
            &h,
            t,
            0.,
            M::Auto,
            &mut contacts,
        );
        assert_eq!(contacts.len(), 1);
        assert_eq!(contacts[0].0, 1);
        close(contacts[0].1.normal, -up);
    }
    assert!(HeightField2d::try_new([1.], 0.2, V::ZERO).is_err());
    assert!(HeightField2d::try_new([1., f32::NAN], 1., V::ZERO).is_err());
}

#[test]
fn terrain_clips_in_both_directions_and_breaks_knot_ties_by_column() {
    let h = HeightField2d::try_new([0.; 4097], 1., V::ZERO).unwrap();
    assert_eq!(h.aabb(at(V::ONE)), Aabb2::new(V::ONE, V::new(4097., 1.)));
    for sign in [-1., 1.] {
        let dir = V::new(sign, -1.);
        let ray = Ray2d {
            origin: V::X * 2048. - dir,
            dir,
            max_t: 4096.,
        };
        let hit = h.raycast(ID, ray).unwrap();
        assert_eq!((hit.t, hit.item_index), (1., 2047));
        assert!(
            h.raycast(
                ID,
                Ray2d {
                    dir: V::X * sign,
                    ..ray
                }
            )
            .is_none()
        );
    }
    let hills = HeightField2d::try_new([0., 2., 0., 2., 0.], 1., V::ZERO).unwrap();
    for (x, dx, index) in [(0., 1., 0), (4., -1., 3)] {
        let ray = Ray2d {
            origin: V::new(x, 1.),
            dir: V::X * dx,
            max_t: 4.,
        };
        let hit = hills.raycast(ID, ray).unwrap();
        assert_eq!((hit.t, hit.item_index), (0.5, index));
    }
}
