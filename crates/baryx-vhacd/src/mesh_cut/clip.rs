use super::{
    CUT_EPS,
    mesh::{
        Dsu, IndexedMesh, canonical_dvec3, extract_indexed_components, sort_tri_ids, tri_area_sq,
    },
};
use alloc::{
    collections::{BTreeMap, BTreeSet},
    vec,
    vec::Vec,
};
use baryx_foundation::math::{DVec3, abs_f64, clamp_f64, max_f64, min_f64, sqrt_f64};

// --- Hole-Aware 2D Boundary Loop Extraction & Ear-Clipping Capper (Indexed!) ---

pub(super) fn plane_basis(normal: DVec3) -> (DVec3, DVec3) {
    let ax = abs_f64(normal.x);
    let ay = abs_f64(normal.y);
    let az = abs_f64(normal.z);
    let ref_axis = if ax <= ay && ax <= az {
        DVec3::X
    } else if ay <= az {
        DVec3::Y
    } else {
        DVec3::Z
    };
    let u = normal.cross(ref_axis).normalize_or_zero();
    let v = normal.cross(u).normalize_or_zero();
    (u, v)
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

pub(super) fn poly_signed_area(ring: &[usize], pts: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[ring[i]];
        let b = pts[ring[(i + 1) % n]];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn point_in_poly_2d(p: [f64; 2], ring: &[usize], pts: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = ring.len();
    let mut j = n - 1;
    for i in 0..n {
        let pi = pts[ring[i]];
        let pj = pts[ring[j]];
        let cond = (pi[1] > p[1]) != (pj[1] > p[1]);
        if cond {
            let x_int = (pj[0] - pi[0]) * (p[1] - pi[1]) / (pj[1] - pi[1]) + pi[0];
            if p[0] < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2], eps: f64) -> bool {
    let c1 = cross2(a, b, p);
    let c2 = cross2(b, c, p);
    let c3 = cross2(c, a, p);
    c1 >= -eps && c2 >= -eps && c3 >= -eps
}

/// Bridges a CW hole ring into a CCW outer ring using Eberly's rightmost-vertex ray method.
pub(super) fn bridge_hole(
    outer: &mut Vec<usize>,
    hole: &[usize],
    pts: &[[f64; 2]],
    scale: f64,
) -> bool {
    if outer.len() < 3 || hole.len() < 3 {
        return false;
    }
    let Some((h_idx, &m_vid)) = hole.iter().enumerate().max_by(|(_, a), (_, b)| {
        pts[**a][0]
            .total_cmp(&pts[**b][0])
            .then_with(|| pts[**a][1].total_cmp(&pts[**b][1]))
    }) else {
        return false;
    };
    let m = pts[m_vid];
    let eps = 1.0e-9 * scale;
    let area_eps = eps * eps;
    const T_EPS: f64 = 1.0e-9;

    let n = outer.len();
    let mut best_x = f64::MAX;
    let mut hit_edge: Option<(usize, usize)> = None;
    for i in 0..n {
        let j = (i + 1) % n;
        let a = pts[outer[i]];
        let b = pts[outer[j]];
        let min_y = min_f64(a[1], b[1]);
        let max_y = max_f64(a[1], b[1]);
        if m[1] < min_y - eps || m[1] > max_y + eps {
            continue;
        }
        let dy = b[1] - a[1];
        if abs_f64(dy) <= eps {
            let rx = max_f64(a[0], b[0]);
            let lx = min_f64(a[0], b[0]);
            if rx >= m[0] - eps {
                let x = max_f64(lx, m[0]);
                if x < best_x {
                    best_x = x;
                    hit_edge = Some((i, j));
                }
            }
            continue;
        }
        let t = (m[1] - a[1]) / dy;
        if !(-T_EPS..=1.0 + T_EPS).contains(&t) {
            continue;
        }
        let ix = a[0] + (b[0] - a[0]) * clamp_f64(t, 0.0, 1.0);
        if ix >= m[0] - eps && ix < best_x {
            best_x = ix;
            hit_edge = Some((i, j));
        }
    }

    let Some((ei, ej)) = hit_edge else {
        return false;
    };

    let i_pt = [best_x, m[1]];
    let mut p_pos = if pts[outer[ei]][0] >= pts[outer[ej]][0] {
        ei
    } else {
        ej
    };
    let p_pt = pts[outer[p_pos]];

    let mut best_cos = -2.0;
    let mut best_dist = f64::MAX;
    let mut override_pos: Option<usize> = None;

    let area_mip = cross2(m, i_pt, p_pt);
    if abs_f64(area_mip) > area_eps {
        let (ta, tb, tc) = if area_mip > 0.0 {
            (m, i_pt, p_pt)
        } else {
            (m, p_pt, i_pt)
        };
        for idx in 0..n {
            if idx == p_pos {
                continue;
            }
            let prev = pts[outer[(idx + n - 1) % n]];
            let curr = pts[outer[idx]];
            let next = pts[outer[(idx + 1) % n]];
            if cross2(prev, curr, next) >= area_eps {
                continue;
            }
            if !point_in_tri_2d(curr, ta, tb, tc, area_eps) {
                continue;
            }
            let dx = curr[0] - m[0];
            let dy = curr[1] - m[1];
            let d2 = dx * dx + dy * dy;
            if d2 <= area_eps {
                continue;
            }
            let cos_ang = dx / sqrt_f64(d2);
            if cos_ang > best_cos + 1.0e-12
                || (abs_f64(cos_ang - best_cos) <= 1.0e-12 && d2 < best_dist)
            {
                best_cos = cos_ang;
                best_dist = d2;
                override_pos = Some(idx);
            }
        }
    }
    if let Some(ov) = override_pos {
        p_pos = ov;
    }

    let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
    merged.extend_from_slice(&outer[..=p_pos]);
    for k in 0..=hole.len() {
        merged.push(hole[(h_idx + k) % hole.len()]);
    }
    merged.extend_from_slice(&outer[p_pos..]);
    *outer = merged;
    true
}

/// Reflex-aware ear-clipping triangulator (`O(M)` on convex loops, `O(M * R)` on general loops).
pub(super) fn ear_clip_indexed(
    ring: Vec<usize>,
    pts2: &[[f64; 2]],
    global_ids: &[u32],
    verts: &[DVec3],
    scale: f64,
    out_tris: &mut Vec<[u32; 3]>,
) {
    let n0 = ring.len();
    if n0 < 3 {
        return;
    }
    let area_eps = 1.0e-12 * scale * scale;
    let area_eps_sq = area_eps * area_eps;
    let dist_eps_sq = (1.0e-9 * scale) * (1.0e-9 * scale);
    let denom_floor = 1.0e-30 * scale * scale;

    // Doubly-linked circular list over `0..n0` for O(1) ear removal and reflex maintenance.
    let mut prev_of: Vec<usize> = (0..n0)
        .map(|i| if i == 0 { n0 - 1 } else { i - 1 })
        .collect();
    let mut next_of: Vec<usize> = (0..n0)
        .map(|i| if i + 1 == n0 { 0 } else { i + 1 })
        .collect();

    // Dense reflex-slot set (`cross2 <= area_eps`) with O(1) insert/remove.
    let mut reflex_slots: Vec<usize> = Vec::new();
    let mut reflex_pos: Vec<usize> = vec![usize::MAX; n0];

    let is_slot_reflex = |slot: usize, prev_of: &[usize], next_of: &[usize]| -> bool {
        let p = ring[prev_of[slot]];
        let c = ring[slot];
        let n = ring[next_of[slot]];
        p == c || c == n || p == n || cross2(pts2[p], pts2[c], pts2[n]) <= area_eps
    };

    let set_reflex =
        |slot: usize, now_reflex: bool, reflex_slots: &mut Vec<usize>, reflex_pos: &mut [usize]| {
            let cur_pos = reflex_pos[slot];
            if now_reflex {
                if cur_pos == usize::MAX {
                    reflex_pos[slot] = reflex_slots.len();
                    reflex_slots.push(slot);
                }
            } else if cur_pos != usize::MAX {
                if let Some(last_slot) = reflex_slots.pop()
                    && cur_pos < reflex_slots.len()
                {
                    reflex_slots[cur_pos] = last_slot;
                    reflex_pos[last_slot] = cur_pos;
                }
                reflex_pos[slot] = usize::MAX;
            }
        };

    for slot in 0..n0 {
        if is_slot_reflex(slot, &prev_of, &next_of) {
            set_reflex(slot, true, &mut reflex_slots, &mut reflex_pos);
        }
    }

    let remove_slot = |slot: usize,
                       prev_of: &mut [usize],
                       next_of: &mut [usize],
                       reflex_slots: &mut Vec<usize>,
                       reflex_pos: &mut [usize]|
     -> (usize, usize) {
        let p = prev_of[slot];
        let n = next_of[slot];
        next_of[p] = n;
        prev_of[n] = p;
        set_reflex(slot, false, reflex_slots, reflex_pos);
        let p_ref = is_slot_reflex(p, prev_of, next_of);
        set_reflex(p, p_ref, reflex_slots, reflex_pos);
        let n_ref = is_slot_reflex(n, prev_of, next_of);
        set_reflex(n, n_ref, reflex_slots, reflex_pos);
        (p, n)
    };

    let mut remaining = n0;
    let mut cursor = 0usize;
    let max_iters = n0.saturating_mul(2).saturating_add(16);
    let mut iters = 0usize;
    const HIGH_QUALITY_EAR: f64 = 0.05;
    const WINDOW_AFTER_FOUND: usize = 8;

    while remaining > 3 && iters < max_iters {
        iters += 1;

        let mut best_ear: Option<(f64, usize)> = None;
        let mut degenerated = false;
        let mut cur = cursor;
        let mut steps_after_found = 0usize;
        let scan_limit = remaining;

        for _ in 0..scan_limit {
            let p_slot = prev_of[cur];
            let n_slot = next_of[cur];
            let prev = ring[p_slot];
            let curr = ring[cur];
            let next = ring[n_slot];

            if prev == curr || curr == next || prev == next {
                let (_, next_after) = remove_slot(
                    cur,
                    &mut prev_of,
                    &mut next_of,
                    &mut reflex_slots,
                    &mut reflex_pos,
                );
                remaining -= 1;
                cursor = next_after;
                degenerated = true;
                break;
            }

            if reflex_pos[cur] == usize::MAX {
                let a = pts2[prev];
                let b = pts2[curr];
                let c = pts2[next];
                let area2 = cross2(a, b, c);
                if area2 > area_eps {
                    let mut contains_reflex = false;
                    for &r_slot in &reflex_slots {
                        if r_slot == p_slot || r_slot == cur || r_slot == n_slot {
                            continue;
                        }
                        let r_vid = ring[r_slot];
                        if r_vid == prev || r_vid == curr || r_vid == next {
                            continue;
                        }
                        let p = pts2[r_vid];
                        if (p[0] - a[0]) * (p[0] - a[0]) + (p[1] - a[1]) * (p[1] - a[1])
                            <= dist_eps_sq
                            || (p[0] - b[0]) * (p[0] - b[0]) + (p[1] - b[1]) * (p[1] - b[1])
                                <= dist_eps_sq
                            || (p[0] - c[0]) * (p[0] - c[0]) + (p[1] - c[1]) * (p[1] - c[1])
                                <= dist_eps_sq
                        {
                            continue;
                        }
                        if point_in_tri_2d(p, a, b, c, area_eps) {
                            contains_reflex = true;
                            break;
                        }
                    }

                    if !contains_reflex {
                        let ab2 = (b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]);
                        let bc2 = (c[0] - b[0]) * (c[0] - b[0]) + (c[1] - b[1]) * (c[1] - b[1]);
                        let ca2 = (a[0] - c[0]) * (a[0] - c[0]) + (a[1] - c[1]) * (a[1] - c[1]);
                        let quality = area2 / max_f64(ab2 + bc2 + ca2, denom_floor);
                        if best_ear.is_none_or(|(bq, _)| quality > bq) {
                            best_ear = Some((quality, cur));
                        }
                        if reflex_slots.is_empty() || quality >= HIGH_QUALITY_EAR {
                            break;
                        }
                    }
                }
            }

            if best_ear.is_some() {
                steps_after_found += 1;
                if steps_after_found >= WINDOW_AFTER_FOUND {
                    break;
                }
            }
            cur = n_slot;
        }

        if degenerated {
            continue;
        }

        if let Some((_, ear_slot)) = best_ear {
            let p_slot = prev_of[ear_slot];
            let n_slot = next_of[ear_slot];
            let g0 = global_ids[ring[p_slot]];
            let g1 = global_ids[ring[ear_slot]];
            let g2 = global_ids[ring[n_slot]];
            if g0 != g1
                && g1 != g2
                && g2 != g0
                && tri_area_sq(verts[g0 as usize], verts[g1 as usize], verts[g2 as usize])
                    > area_eps_sq
            {
                out_tris.push(sort_tri_ids([g0, g1, g2]));
            }
            let (_, next_after) = remove_slot(
                ear_slot,
                &mut prev_of,
                &mut next_of,
                &mut reflex_slots,
                &mut reflex_pos,
            );
            remaining -= 1;
            // Advance by two slots to clip alternating ears around smooth curves.
            cursor = next_of[next_after];
        } else {
            let mut drop_slot = cursor;
            let mut best_abs = f64::MAX;
            let mut s = cursor;
            for _ in 0..remaining {
                let p = pts2[ring[prev_of[s]]];
                let c = pts2[ring[s]];
                let n = pts2[ring[next_of[s]]];
                let a2 = abs_f64(cross2(p, c, n));
                if a2 < best_abs {
                    best_abs = a2;
                    drop_slot = s;
                }
                s = next_of[s];
            }
            let (_, next_after) = remove_slot(
                drop_slot,
                &mut prev_of,
                &mut next_of,
                &mut reflex_slots,
                &mut reflex_pos,
            );
            remaining -= 1;
            cursor = next_after;
        }
    }

    if remaining == 3 {
        let s0 = cursor;
        let s1 = next_of[s0];
        let s2 = next_of[s1];
        let g0 = global_ids[ring[s0]];
        let g1 = global_ids[ring[s1]];
        let g2 = global_ids[ring[s2]];
        if g0 != g1
            && g1 != g2
            && g2 != g0
            && tri_area_sq(verts[g0 as usize], verts[g1 as usize], verts[g2 as usize]) > area_eps_sq
        {
            out_tris.push(sort_tri_ids([g0, g1, g2]));
        }
    }
}

/// Fast indexed cross-section capper: scans ONLY edges with both endpoints on the cut plane!
pub(super) fn cap_open_plane_boundary_indexed(
    side_tris: &[([u32; 3], bool)],
    verts: &[DVec3],
    on_plane: &[bool],
    normal: DVec3,
    extent: f64,
) -> Vec<[u32; 3]> {
    if side_tris.is_empty() {
        return Vec::new();
    }
    let mut plane_edge_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for &([a, b, c], _) in side_tris {
        let pa = on_plane[a as usize];
        let pb = on_plane[b as usize];
        let pc = on_plane[c as usize];
        if pa && pb && a != b {
            let key = if a < b { (a, b) } else { (b, a) };
            *plane_edge_counts.entry(key).or_insert(0) += 1;
        }
        if pb && pc && b != c {
            let key = if b < c { (b, c) } else { (c, b) };
            *plane_edge_counts.entry(key).or_insert(0) += 1;
        }
        if pc && pa && c != a {
            let key = if c < a { (c, a) } else { (a, c) };
            *plane_edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (&(u, v), &cnt) in &plane_edge_counts {
        if cnt == 1 {
            adj.entry(u).or_default().push(v);
            adj.entry(v).or_default().push(u);
        }
    }
    if adj.len() < 3 {
        return Vec::new();
    }

    let global_ids: Vec<u32> = adj.keys().copied().collect();
    let mut global_to_local: BTreeMap<u32, usize> = BTreeMap::new();
    for (li, &gid) in global_ids.iter().enumerate() {
        global_to_local.insert(gid, li);
    }

    let (u_axis, v_axis) = plane_basis(normal);
    let pts2: Vec<[f64; 2]> = global_ids
        .iter()
        .map(|&gid| {
            let p = verts[gid as usize];
            [p.dot(u_axis), p.dot(v_axis)]
        })
        .collect();

    let mut visited = vec![false; global_ids.len()];
    let mut loops: Vec<(Vec<usize>, f64)> = Vec::new();
    let min_area = 1.0e-10 * extent * extent;

    for (start_local, &start_gid) in global_ids.iter().enumerate() {
        if visited[start_local] {
            continue;
        }
        if adj.get(&start_gid).is_none_or(|nbs| nbs.len() != 2) {
            continue;
        }
        let mut ring = Vec::new();
        let mut prev_gid = u32::MAX;
        let mut cur_gid = start_gid;
        let mut closed = false;
        let max_steps = global_ids.len() + 2;
        for _ in 0..max_steps {
            let Some(nbs) = adj.get(&cur_gid) else {
                break;
            };
            if nbs.len() != 2 {
                break;
            }
            let cur_local = global_to_local[&cur_gid];
            ring.push(cur_local);
            visited[cur_local] = true;
            let next_gid = if nbs[0] == prev_gid { nbs[1] } else { nbs[0] };
            if next_gid == start_gid {
                closed = true;
                break;
            }
            let next_local = global_to_local[&next_gid];
            if visited[next_local] {
                break;
            }
            prev_gid = cur_gid;
            cur_gid = next_gid;
        }
        if !closed || ring.len() < 3 {
            continue;
        }
        let area = poly_signed_area(&ring, &pts2);
        if abs_f64(area) <= min_area {
            continue;
        }
        if area < 0.0 {
            ring.reverse();
        }
        loops.push((ring, abs_f64(area)));
    }

    if loops.is_empty() {
        return Vec::new();
    }

    let m = loops.len();
    let mut parents: Vec<Vec<usize>> = vec![Vec::new(); m];
    for i in 0..m {
        let probe = pts2[loops[i].0[0]];
        for j in 0..m {
            if i != j && loops[j].1 > loops[i].1 && point_in_poly_2d(probe, &loops[j].0, &pts2) {
                parents[i].push(j);
            }
        }
    }

    let mut outer_holes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..m {
        let depth = parents[i].len();
        if depth.is_multiple_of(2) {
            outer_holes.entry(i).or_default();
        } else if let Some(&parent) = parents[i]
            .iter()
            .filter(|&&p| parents[p].len() + 1 == depth)
            .min_by(|&&a, &&b| loops[a].1.total_cmp(&loops[b].1).then(a.cmp(&b)))
        {
            outer_holes.entry(parent).or_default().push(i);
        }
    }

    let mut cap_tris = Vec::new();
    for (outer_idx, mut hole_indices) in outer_holes {
        let mut poly = loops[outer_idx].0.clone();
        hole_indices.sort_unstable_by(|&a, &b| {
            let max_u = |li: usize| {
                loops[li]
                    .0
                    .iter()
                    .map(|&v| pts2[v][0])
                    .fold(f64::NEG_INFINITY, max_f64)
            };
            max_u(b).total_cmp(&max_u(a)).then(a.cmp(&b))
        });

        let mut bridge_ok = true;
        for h_idx in hole_indices {
            let mut hole = loops[h_idx].0.clone();
            hole.reverse();
            if !bridge_hole(&mut poly, &hole, &pts2, extent) {
                bridge_ok = false;
                break;
            }
        }
        if bridge_ok {
            ear_clip_indexed(poly, &pts2, &global_ids, verts, extent, &mut cap_tris);
        }
    }

    cap_tris
}

// --- Exact Indexed 3D Triangle-Plane Clipping & Coplanar Patch Routing ---

fn route_coplanar_indexed(
    coplanar: &[([u32; 3], bool)],
    neg_tris: &mut Vec<([u32; 3], bool)>,
    pos_tris: &mut Vec<([u32; 3], bool)>,
    on_plane: &[bool],
) {
    if coplanar.is_empty() {
        return;
    }

    let collect_plane_edges = |tris: &[([u32; 3], bool)]| -> (BTreeSet<(u32, u32)>, BTreeSet<u32>) {
        let mut edges = BTreeSet::new();
        let mut vset = BTreeSet::new();
        for &([a, b, c], _) in tris {
            let pa = on_plane[a as usize];
            let pb = on_plane[b as usize];
            let pc = on_plane[c as usize];
            if pa {
                vset.insert(a);
            }
            if pb {
                vset.insert(b);
            }
            if pc {
                vset.insert(c);
            }
            if pa && pb && a != b {
                edges.insert(if a < b { (a, b) } else { (b, a) });
            }
            if pb && pc && b != c {
                edges.insert(if b < c { (b, c) } else { (c, b) });
            }
            if pc && pa && c != a {
                edges.insert(if c < a { (c, a) } else { (a, c) });
            }
        }
        (edges, vset)
    };

    let (neg_edges, neg_verts) = collect_plane_edges(neg_tris);
    let (pos_edges, pos_verts) = collect_plane_edges(pos_tris);

    let mut edge_to_cop: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (t, &([a, b, c], _)) in coplanar.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u != v {
                let key = if u < v { (u, v) } else { (v, u) };
                edge_to_cop.entry(key).or_default().push(t);
            }
        }
    }

    let mut dsu = Dsu::new(coplanar.len());
    for ts in edge_to_cop.values() {
        for w in ts.windows(2) {
            dsu.union(w[0] as u32, w[1] as u32);
        }
    }
    let mut patches: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for t in 0..coplanar.len() {
        patches.entry(dsu.find(t as u32)).or_default().push(t);
    }

    for patch_tris in patches.into_values() {
        let mut edge_cnt: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut patch_verts = BTreeSet::new();
        for &t in &patch_tris {
            let [a, b, c] = coplanar[t].0;
            patch_verts.insert(a);
            patch_verts.insert(b);
            patch_verts.insert(c);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if u != v {
                    let key = if u < v { (u, v) } else { (v, u) };
                    *edge_cnt.entry(key).or_insert(0) += 1;
                }
            }
        }

        let mut neg_hits = 0usize;
        let mut pos_hits = 0usize;
        let mut neg_only = 0usize;
        let mut pos_only = 0usize;
        for (&e, &cnt) in &edge_cnt {
            if cnt != 1 {
                continue;
            }
            let in_n = neg_edges.contains(&e);
            let in_p = pos_edges.contains(&e);
            if in_n {
                neg_hits += 1;
                if !in_p {
                    neg_only += 1;
                }
            }
            if in_p {
                pos_hits += 1;
                if !in_n {
                    pos_only += 1;
                }
            }
        }

        let (to_neg, to_pos) = if neg_hits > 0 && pos_hits == 0 {
            (true, false)
        } else if pos_hits > 0 && neg_hits == 0 {
            (false, true)
        } else if neg_hits > 0 && pos_hits > 0 {
            if neg_only > 0 && pos_only == 0 {
                (true, false)
            } else if pos_only > 0 && neg_only == 0 {
                (false, true)
            } else if neg_hits > pos_hits {
                (true, false)
            } else if pos_hits > neg_hits {
                (false, true)
            } else {
                (true, true)
            }
        } else {
            let all_in_neg = patch_verts.iter().all(|v| neg_verts.contains(v));
            let all_in_pos = patch_verts.iter().all(|v| pos_verts.contains(v));
            (all_in_neg, all_in_pos)
        };

        for &t in &patch_tris {
            if to_neg {
                neg_tris.push(coplanar[t]);
            }
            if to_pos {
                pos_tris.push(coplanar[t]);
            }
        }
    }
}

/// Zero-welding indexed 3D triangle-plane clipper + coplanar router + hole-aware capper + component splitter.
pub(super) fn clip_and_split_indexed(
    mesh: &IndexedMesh,
    normal: DVec3,
    offset: f64,
    extent: f64,
    cap_boundaries: bool,
) -> Option<(Vec<IndexedMesh>, Vec<IndexedMesh>)> {
    let eps = CUT_EPS * extent;
    let mut dists = Vec::with_capacity(mesh.verts.len());
    let mut any_neg = false;
    let mut any_pos = false;
    for &v in &mesh.verts {
        let d = normal.dot(v) - offset;
        if d < -eps {
            any_neg = true;
        } else if d > eps {
            any_pos = true;
        }
        dists.push(d);
    }
    if !any_neg || !any_pos {
        return None;
    }

    let mut cut_verts = mesh.verts.clone();
    let mut on_plane: Vec<bool> = dists.iter().map(|&d| abs_f64(d) <= eps).collect();
    let mut edge_cuts: BTreeMap<(u32, u32), u32> = BTreeMap::new();

    let mut neg_tris: Vec<([u32; 3], bool)> = Vec::with_capacity(mesh.tris.len() / 2 + 8);
    let mut pos_tris: Vec<([u32; 3], bool)> = Vec::with_capacity(mesh.tris.len() / 2 + 8);
    let mut coplanar: Vec<([u32; 3], bool)> = Vec::new();
    // `tri_area_sq` has dimension length^4 (area^2), so compare against `area_eps^2`.
    let area_eps = eps * eps;
    let area_eps_sq = area_eps * area_eps;

    let mut get_cut =
        |u: u32, v: u32, cut_verts: &mut Vec<DVec3>, on_plane: &mut Vec<bool>| -> u32 {
            let key = if u < v { (u, v) } else { (v, u) };
            let du = dists[key.0 as usize];
            let dv = dists[key.1 as usize];
            // Short-circuit endpoints already on the cut plane so indexed topology never cracks.
            if abs_f64(du) <= eps {
                return key.0;
            }
            if abs_f64(dv) <= eps {
                return key.1;
            }
            if let Some(&id) = edge_cuts.get(&key) {
                return id;
            }
            let t = clamp_f64(du / (du - dv), 0.0, 1.0);
            let p = canonical_dvec3(
                cut_verts[key.0 as usize]
                    + (cut_verts[key.1 as usize] - cut_verts[key.0 as usize]) * t,
            );
            let id = cut_verts.len() as u32;
            cut_verts.push(p);
            on_plane.push(true);
            edge_cuts.insert(key, id);
            id
        };

    for (&[i0, i1, i2], &tri_is_cap) in mesh.tris.iter().zip(&mesh.is_cap) {
        let d0 = dists[i0 as usize];
        let d1 = dists[i1 as usize];
        let d2 = dists[i2 as usize];
        let min_d = min_f64(d0, min_f64(d1, d2));
        let max_d = max_f64(d0, max_f64(d1, d2));

        if max_d <= eps && min_d >= -eps {
            coplanar.push(([i0, i1, i2], tri_is_cap));
        } else if max_d <= eps {
            neg_tris.push(([i0, i1, i2], tri_is_cap));
        } else if min_d >= -eps {
            pos_tris.push(([i0, i1, i2], tri_is_cap));
        } else {
            let tri = [i0, i1, i2];
            let td = [d0, d1, d2];
            for keep_neg in [true, false] {
                let mut poly = [0u32; 4];
                let mut len = 0usize;
                let mut push_id = |vid: u32| {
                    if len < 4 && (len == 0 || poly[len - 1] != vid) {
                        poly[len] = vid;
                        len += 1;
                    }
                };
                for k in 0..3 {
                    let nk = (k + 1) % 3;
                    let u = tri[k];
                    let v = tri[nk];
                    let du = if keep_neg { td[k] } else { -td[k] };
                    let dv = if keep_neg { td[nk] } else { -td[nk] };
                    let u_in = du <= eps;
                    let v_in = dv <= eps;
                    if u_in {
                        push_id(u);
                        if !v_in {
                            let mid = get_cut(u, v, &mut cut_verts, &mut on_plane);
                            push_id(mid);
                        }
                    } else if v_in {
                        let mid = get_cut(u, v, &mut cut_verts, &mut on_plane);
                        push_id(mid);
                    }
                }
                if len >= 2 && poly[0] == poly[len - 1] {
                    len -= 1;
                }
                let dst = if keep_neg {
                    &mut neg_tris
                } else {
                    &mut pos_tris
                };
                if len == 3 {
                    if poly[0] != poly[1]
                        && poly[1] != poly[2]
                        && poly[2] != poly[0]
                        && tri_area_sq(
                            cut_verts[poly[0] as usize],
                            cut_verts[poly[1] as usize],
                            cut_verts[poly[2] as usize],
                        ) > area_eps_sq
                    {
                        dst.push((sort_tri_ids([poly[0], poly[1], poly[2]]), tri_is_cap));
                    }
                } else if len == 4 {
                    let d02 = (cut_verts[poly[2] as usize] - cut_verts[poly[0] as usize])
                        .length_squared();
                    let d13 = (cut_verts[poly[3] as usize] - cut_verts[poly[1] as usize])
                        .length_squared();
                    let pair = if d02 <= d13 {
                        [[poly[0], poly[1], poly[2]], [poly[0], poly[2], poly[3]]]
                    } else {
                        [[poly[0], poly[1], poly[3]], [poly[1], poly[2], poly[3]]]
                    };
                    for [a, b, c] in pair {
                        if a != b
                            && b != c
                            && c != a
                            && tri_area_sq(
                                cut_verts[a as usize],
                                cut_verts[b as usize],
                                cut_verts[c as usize],
                            ) > area_eps_sq
                        {
                            dst.push((sort_tri_ids([a, b, c]), tri_is_cap));
                        }
                    }
                }
            }
        }
    }

    if neg_tris.is_empty() || pos_tris.is_empty() {
        return None;
    }

    route_coplanar_indexed(&coplanar, &mut neg_tris, &mut pos_tris, &on_plane);

    if cap_boundaries {
        let neg_caps =
            cap_open_plane_boundary_indexed(&neg_tris, &cut_verts, &on_plane, normal, extent);
        let pos_caps =
            cap_open_plane_boundary_indexed(&pos_tris, &cut_verts, &on_plane, normal, extent);
        neg_tris.extend(neg_caps.into_iter().map(|t| (t, true)));
        pos_tris.extend(pos_caps.into_iter().map(|t| (t, true)));
    }

    let neg_comps = extract_indexed_components(&cut_verts, &neg_tris);
    let pos_comps = extract_indexed_components(&cut_verts, &pos_tris);
    if neg_comps.is_empty() || pos_comps.is_empty() {
        return None;
    }
    Some((neg_comps, pos_comps))
}
