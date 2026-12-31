use super::{
    clip::{bridge_hole, clip_and_split_indexed, ear_clip_indexed, poly_signed_area},
    eval::{ConcavityScratch, F64Hull, closed_manifold_volume_indexed, compute_pair_concavity},
    mesh::{
        IndexedMesh, cbrt_f64, dedup_exact_dvec3_points, extract_indexed_components,
        merge_two_indexed, tri_area_sq,
    },
    planes::MeshPart,
    *,
};
use baryx_foundation::math::sin_cos;
use baryx_foundation::math::{abs_f64, sqrt_f64};
use core::f64::consts::FRAC_1_SQRT_2;

fn unit_cube_indexed() -> IndexedMesh {
    let verts = vec![
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(1.0, 0.0, 0.0),
        DVec3::new(0.0, 1.0, 0.0),
        DVec3::new(1.0, 1.0, 0.0),
        DVec3::new(0.0, 0.0, 1.0),
        DVec3::new(1.0, 0.0, 1.0),
        DVec3::new(0.0, 1.0, 1.0),
        DVec3::new(1.0, 1.0, 1.0),
    ];
    let mut tris = Vec::new();
    for [a, b, c, d] in [
        [0u32, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ] {
        tris.push([a, b, c]);
        tris.push([a, c, d]);
    }
    IndexedMesh::compact(&verts, &tris)
}

#[test]
fn capping_requires_every_open_loop_to_be_a_pinhole() {
    let mut mesh = unit_cube_indexed();
    assert!(can_cap_boundaries(&mesh, 1.0));
    // Each removed tip leaves a triangular loop of perimeter ~0.034.
    // The combined perimeter exceeds the threshold, but each loop passes.
    for x in [0.25, 0.75] {
        let i = mesh.verts.len() as u32;
        let p = DVec3::new(x, 0.25, 0.25);
        mesh.verts.extend([
            p,
            p + DVec3::X * 0.01,
            p + DVec3::Y * 0.01,
            p + DVec3::Z * 0.01,
        ]);
        mesh.tris
            .extend([[i, i + 1, i + 3], [i, i + 2, i + 3], [i + 1, i + 2, i + 3]]);
        mesh.is_cap.extend([false; 3]);
    }
    assert!(can_cap_boundaries(&mesh, 1.0));
    mesh.tris.remove(0);
    mesh.is_cap.remove(0);
    assert!(!can_cap_boundaries(&mesh, 1.0));
}

fn assert_watertight_manifold(mesh: &IndexedMesh) {
    let mut edges: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for &[a, b, c] in &mesh.tris {
        assert!(a != b && b != c && c != a);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edges.entry(key).or_insert(0) += 1;
        }
    }
    assert!(!edges.is_empty());
    for (&edge, &uses) in &edges {
        assert_eq!(uses, 2, "edge {edge:?} used {uses} times (expected 2)");
    }
    // Also verify no duplicate vertex coordinates exist in `mesh.verts`.
    for w in mesh.verts.windows(2) {
        assert!(
            compare_dvec3(&w[0], &w[1]).is_lt(),
            "duplicate or unsorted vertex: {:?} vs {:?}",
            w[0],
            w[1]
        );
    }
}

#[test]
fn cbrt_f64_matches_exact_cubes() {
    for &r in &[0.0_f64, 0.25, 1.0, 2.0, 3.5, 10.0, 123.456] {
        let y = cbrt_f64(r * r * r);
        assert!(abs_f64(y - r) <= 1.0e-12 * max_f64(r, 1.0));
    }
}

#[test]
fn finding2_clip_preserves_1mm_bridge_triangles() {
    // Two 1 m boxes connected by a 1 mm x 1 mm x 20 mm bridge spanning x in [0.49, 0.51].
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let mut add_box = |lo: DVec3, hi: DVec3| {
        let base = verts.len() as u32;
        for i in 0..8 {
            verts.push(DVec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            ));
        }
        for [a, b, c, d] in [
            [0u32, 4, 6, 2],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 2, 3, 1],
            [4, 5, 7, 6],
        ] {
            tris.push([base + a, base + b, base + c]);
            tris.push([base + a, base + c, base + d]);
        }
    };
    add_box(DVec3::new(0.0, 0.0, 0.0), DVec3::new(0.49, 1.0, 1.0));
    add_box(DVec3::new(0.51, 0.0, 0.0), DVec3::new(1.0, 1.0, 1.0));
    // 1 mm x 1 mm cross-section bridge with 1 mm x 1 mm cap triangles on x = 0.4995..0.5005.
    add_box(DVec3::new(0.499, 0.5, 0.5), DVec3::new(0.501, 0.501, 0.501));

    let (dedup, remap) = dedup_exact_dvec3_points(&verts);
    let mapped: Vec<[u32; 3]> = tris
        .iter()
        .map(|&[a, b, c]| [remap[a as usize], remap[b as usize], remap[c as usize]])
        .collect();
    let mesh = IndexedMesh::compact(&dedup, &mapped);

    // Cut right across the 1 mm x 1 mm bridge at x = 0.500 (so clipped bridge triangles have
    // area 0.5 * 0.001 * 0.001 = 5e-7 m^2, tri_area_sq = 2.5e-13 << 1e-12!).
    let (neg, pos) = clip_and_split_indexed(&mesh, DVec3::X, 0.5, 1.0, true)
        .expect("cut through 1mm bridge must succeed");
    let neg_bridge = neg.iter().any(|m| {
        let (lo, hi) = m.aabb();
        lo.x >= 0.498 && hi.x <= 0.5001
    });
    let pos_bridge = pos.iter().any(|m| {
        let (lo, hi) = m.aabb();
        lo.x >= 0.4999 && hi.x <= 0.502
    });
    assert!(
        neg_bridge && pos_bridge,
        "1 mm x 1 mm bridge triangles must survive clipping on both sides"
    );
}

#[test]
fn finding5_cut_through_existing_vertices_and_edges_stays_watertight() {
    let cube = unit_cube_indexed();
    assert_watertight_manifold(&cube);
    let orig_vol = closed_manifold_volume_indexed(&cube).expect("cube is closed");
    assert!(abs_f64(orig_vol - 1.0) <= 1.0e-12);

    // Diagonal plane `x - y = 0` passes directly through 4 existing cube corners and 2 edges!
    let normal = DVec3::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2, 0.0);
    let (neg, pos) = clip_and_split_indexed(&cube, normal, 0.0, 1.0, true)
        .expect("diagonal cut through existing edges must succeed");
    assert_eq!(neg.len(), 1);
    assert_eq!(pos.len(), 1);
    assert_watertight_manifold(&neg[0]);
    assert_watertight_manifold(&pos[0]);

    let vn = closed_manifold_volume_indexed(&neg[0]).expect("neg half closed");
    let vp = closed_manifold_volume_indexed(&pos[0]).expect("pos half closed");
    assert!(abs_f64(vn - 0.5) <= 1.0e-12, "neg vol={vn}");
    assert!(abs_f64(vp - 0.5) <= 1.0e-12, "pos vol={vp}");
}

#[test]
fn finding6_ear_clip_high_tessellation_convex_and_annular_loops() {
    // 1. Smooth convex 360-gon (M = 360): O(M) clipping and exact area.
    let m_convex = 360usize;
    let mut pts2 = Vec::with_capacity(m_convex);
    let mut verts = Vec::with_capacity(m_convex);
    let mut gids = Vec::with_capacity(m_convex);
    for i in 0..m_convex {
        let ang = (core::f32::consts::TAU * i as f32) / m_convex as f32;
        let (s, c) = sin_cos(ang);
        let x = f64::from(c);
        let y = f64::from(s);
        pts2.push([x, y]);
        verts.push(DVec3::new(x, y, 0.0));
        gids.push(i as u32);
    }
    let ring: Vec<usize> = (0..m_convex).collect();
    let expected_area = poly_signed_area(&ring, &pts2);
    let mut out_tris = Vec::new();
    ear_clip_indexed(ring, &pts2, &gids, &verts, 2.0, &mut out_tris);
    assert_eq!(out_tris.len(), m_convex - 2);
    let tri_area: f64 = out_tris
        .iter()
        .map(|&[a, b, c]| {
            sqrt_f64(tri_area_sq(
                verts[a as usize],
                verts[b as usize],
                verts[c as usize],
            ))
        })
        .sum();
    assert!(
        abs_f64(tri_area - expected_area) <= 1.0e-9,
        "convex 360-gon area mismatch: {tri_area} vs {expected_area}"
    );

    // 2. Smooth annular ring with hole (outer 320-gon + inner 120-gon -> 442 bridged verts).
    let m_out = 320usize;
    let m_in = 120usize;
    let mut a_pts2 = Vec::with_capacity(m_out + m_in);
    let mut a_verts = Vec::with_capacity(m_out + m_in);
    let mut a_gids = Vec::with_capacity(m_out + m_in);
    for i in 0..m_out {
        let ang = (core::f32::consts::TAU * i as f32) / m_out as f32;
        let (s, c) = sin_cos(ang);
        let (x, y) = (2.0 * f64::from(c), 2.0 * f64::from(s));
        a_pts2.push([x, y]);
        a_verts.push(DVec3::new(x, y, 0.0));
        a_gids.push(i as u32);
    }
    for i in 0..m_in {
        let ang = (core::f32::consts::TAU * i as f32) / m_in as f32;
        let (s, c) = sin_cos(ang);
        let (x, y) = (1.0 * f64::from(c), 1.0 * f64::from(s));
        a_pts2.push([x, y]);
        a_verts.push(DVec3::new(x, y, 0.0));
        a_gids.push((m_out + i) as u32);
    }
    let mut outer: Vec<usize> = (0..m_out).collect();
    let mut hole: Vec<usize> = (m_out..m_out + m_in).collect();
    let expected_annulus = poly_signed_area(&outer, &a_pts2) - poly_signed_area(&hole, &a_pts2);
    hole.reverse(); // CW hole for bridging
    assert!(bridge_hole(&mut outer, &hole, &a_pts2, 4.0));
    let mut ann_tris = Vec::new();
    ear_clip_indexed(outer, &a_pts2, &a_gids, &a_verts, 4.0, &mut ann_tris);
    assert_eq!(ann_tris.len(), m_out + m_in);
    let ann_area: f64 = ann_tris
        .iter()
        .map(|&[a, b, c]| {
            sqrt_f64(tri_area_sq(
                a_verts[a as usize],
                a_verts[b as usize],
                a_verts[c as usize],
            ))
        })
        .sum();
    assert!(
        abs_f64(ann_area - expected_annulus) <= 1.0e-8,
        "annulus 440-gon area mismatch: {ann_area} vs {expected_annulus}"
    );
}

#[test]
fn finding7_f64_hull_remains_closed_manifold_on_dense_sphere() {
    let mut pts = Vec::new();
    for i in 0..16 {
        let theta = (core::f32::consts::PI * (i as f32 + 0.5)) / 16.0;
        let (st, ct) = sin_cos(theta);
        for j in 0..24 {
            let phi = (core::f32::consts::TAU * j as f32) / 24.0;
            let (sp, cp) = sin_cos(phi);
            pts.push(canonical_dvec3(DVec3::new(
                f64::from(st * cp),
                f64::from(st * sp),
                f64::from(ct),
            )));
        }
    }
    pts.sort_unstable_by(compare_dvec3);
    pts.dedup();
    let hull = F64Hull::from_unique_sorted(&pts, 128).expect("sphere hull must build");
    assert!(hull.volume > 3.5 && hull.volume < 4.3);

    // Verify closed manifold topology: every undirected edge belongs to exactly 2 faces.
    let mut edge_counts: BTreeMap<([u64; 3], [u64; 3]), u32> = BTreeMap::new();
    let key_pt = |p: DVec3| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
    for &[a, b, c] in &hull.faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let ku = key_pt(u);
            let kv = key_pt(v);
            let edge = if ku < kv { (ku, kv) } else { (kv, ku) };
            *edge_counts.entry(edge).or_insert(0) += 1;
        }
    }
    for &cnt in edge_counts.values() {
        assert_eq!(cnt, 2, "F64Hull must be a closed manifold");
    }
}

#[test]
fn finding8_cut_then_merge_cancels_internal_caps_and_stays_watertight() {
    let cube = unit_cube_indexed();
    // Test both an axis-aligned cut and a diagonal cut through existing vertices.
    for (normal, offset) in [
        (DVec3::X, 0.5),
        (DVec3::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2, 0.0), 0.0),
    ] {
        let (neg, pos) =
            clip_and_split_indexed(&cube, normal, offset, 1.0, true).expect("cut must succeed");
        assert_eq!(neg.len(), 1);
        assert_eq!(pos.len(), 1);
        assert!(neg[0].is_cap.iter().any(|&c| c));
        assert!(pos[0].is_cap.iter().any(|&c| c));
        assert_watertight_manifold(&neg[0]);
        assert_watertight_manifold(&pos[0]);

        let remerged = merge_two_indexed(&neg[0], &pos[0]);
        assert!(
            remerged.is_cap.iter().all(|&c| !c),
            "re-merged children must not retain internal cap faces"
        );
        assert_watertight_manifold(&remerged);
        let vol = closed_manifold_volume_indexed(&remerged)
            .expect("re-merged cube must remain a closed orientable manifold");
        assert!(
            abs_f64(vol - 1.0) <= 1.0e-12,
            "re-merged cube volume {vol} != 1.0"
        );
    }
}

#[test]
fn finding9_multi_island_compaction_scales_linearly() {
    // 1,500 disconnected tetrahedra (6,000 vertices) compacted via reusable CompactScratch.
    let k = 1500usize;
    let mut verts = Vec::with_capacity(k * 4);
    let mut tris = Vec::with_capacity(k * 4);
    for i in 0..k {
        let base = verts.len() as u32;
        let o = DVec3::new((i % 50) as f64 * 3.0, (i / 50) as f64 * 3.0, 0.0);
        verts.push(o);
        verts.push(o + DVec3::X);
        verts.push(o + DVec3::Y);
        verts.push(o + DVec3::Z);
        for t in [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3]] {
            tris.push(([base + t[0], base + t[1], base + t[2]], false));
        }
    }
    let comps = extract_indexed_components(&verts, &tris);
    assert_eq!(comps.len(), k);
    assert!(
        comps
            .iter()
            .all(|c| c.verts.len() == 4 && c.tris.len() == 4)
    );
}

#[test]
fn finding12_pair_concavity_reuses_scratch_buffers() {
    let cube_a = unit_cube_indexed();
    let cube_b = IndexedMesh {
        verts: cube_a
            .verts
            .iter()
            .map(|&v| v + DVec3::new(2.0, 0.0, 0.0))
            .collect(),
        tris: cube_a.tris.clone(),
        is_cap: cube_a.is_cap.clone(),
    };
    let mut scratch = ConcavityScratch::default();
    let evaluation = PartEvaluation {
        sample_budget: 24,
        hull_vert_cap: 64,
        compute_rv: false,
    };
    let pa = MeshPart::build(cube_a, 0, 4.0, evaluation, false, &mut scratch).expect("part a");
    let pb = MeshPart::build(cube_b, 0, 4.0, evaluation, false, &mut scratch).expect("part b");
    scratch.combined_pts.extend_from_slice(&pa.hull_verts);
    scratch.combined_pts.extend_from_slice(&pb.hull_verts);
    scratch.combined_pts.sort_unstable_by(compare_dvec3);
    scratch.combined_pts.dedup();
    let hull = F64Hull::from_unique_sorted(&scratch.combined_pts, 64).expect("pair hull");

    let c1 = compute_pair_concavity(&pa, &pb, &hull, 4.0, 48, &mut scratch);
    let cap_areas = scratch.areas.capacity();
    let cap_samples = scratch.samples.capacity();
    let cap_stack = scratch.bvh_stack.capacity();
    assert!(cap_areas > 0 && cap_samples >= 48 && cap_stack > 0);

    let c2 = compute_pair_concavity(&pa, &pb, &hull, 4.0, 48, &mut scratch);
    assert_eq!(c1.to_bits(), c2.to_bits());
    assert_eq!(scratch.areas.capacity(), cap_areas);
    assert_eq!(scratch.samples.capacity(), cap_samples);
    assert_eq!(scratch.bvh_stack.capacity(), cap_stack);
}

#[test]
fn split_tiers_share_surfaces_and_memoize_scores() {
    use alloc::sync::Arc;
    let mut scratch = ConcavityScratch::default();
    let ctx = CutContext {
        global_diag: 2.,
        extent: 1.,
        cap_boundaries: true,
    };
    let root = MeshPart::build(
        unit_cube_indexed(),
        0,
        ctx.global_diag,
        PartEvaluation::EXACT,
        false,
        &mut scratch,
    )
    .unwrap();
    let plane = planes::CutPlane {
        normal: DVec3::X,
        offset: 0.5,
        priority: 1,
    };
    let mut cache = search::SplitCache::new(&root, ctx);
    let expansion = PartEvaluation {
        sample_budget: 24,
        hull_vert_cap: 48,
        compute_rv: false,
    };
    let first = cache
        .evaluate(&root, plane, expansion, &mut scratch)
        .unwrap()
        .to_vec();
    assert_eq!(first.len(), 2);
    for tier in [
        PartEvaluation {
            hull_vert_cap: 36,
            ..expansion
        },
        PartEvaluation::EXACT,
        expansion,
    ] {
        let same_plane = planes::CutPlane {
            normal: DVec3::new(1., -0., 0.),
            priority: 0,
            ..plane
        };
        let next = cache
            .evaluate(&root, same_plane, tier, &mut scratch)
            .unwrap()
            .to_vec();
        let again = cache.evaluate(&root, plane, tier, &mut scratch).unwrap();
        for i in 0..2 {
            assert!(Arc::ptr_eq(&first[i].surface, &next[i].surface));
            assert_eq!(
                Arc::ptr_eq(&first[i].geometry, &next[i].geometry),
                tier == expansion
            );
            assert!(Arc::ptr_eq(&next[i].geometry, &again[i].geometry));
        }
    }
}

#[test]
fn overlapping_offset_intervals_match_the_first_linear_hit() {
    let mut index = planes::FaceBuckets::default();
    let mut reference: Vec<(f64, f64)> = Vec::new();
    let offsets = [1.5, 0., 0.5, 0.75, -1.5, -0.75, -0., 2.5, -2.5];
    for (i, d) in offsets
        .into_iter()
        .chain((0..4096).map(|i| ((i * 7919) % 4096) as f64 * 0.1 - 200.))
        .enumerate()
    {
        let area = 1. / (i + 1) as f64;
        index.add(d, area, 1.);
        if let Some(bucket) = reference.iter_mut().find(|(x, _)| abs_f64(*x - d) <= 1.) {
            bucket.1 += area;
        } else {
            reference.push((d, area));
        }
    }
    assert_eq!(index.buckets, reference);
}

#[test]
fn dense_parallel_stairs_keep_the_earliest_equal_area_planes() {
    // 8,193 distinct levels, two triangles each, all within one PCA direction.
    let mut mesh = IndexedMesh {
        verts: Vec::new(),
        tris: Vec::new(),
        is_cap: Vec::new(),
    };
    for i in 0..=8192 {
        let base = mesh.verts.len() as u32;
        let z = i as f64 / 8192.;
        mesh.verts.extend([
            DVec3::new(0., 0., z),
            DVec3::new(1., 0., z),
            DVec3::new(1., 1., z),
            DVec3::new(0., 1., z),
        ]);
        mesh.tris
            .extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
        mesh.is_cap.extend([false; 2]);
    }
    let planes = planes::candidate_planes_for_part(&mesh, 1.);
    let offsets: Vec<_> = planes
        .iter()
        .filter(|p| p.normal == DVec3::Z && p.priority == 0)
        .map(|p| p.offset)
        .collect();
    // The second face is inside the 1e-3 candidate deduplication radius.
    assert_eq!(offsets, [164. / 8192.]);
}
