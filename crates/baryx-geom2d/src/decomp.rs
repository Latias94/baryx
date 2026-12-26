//! Deterministic 2D concave polygon convex decomposition via ear-clipping and Hertel-Mehlhorn
//! diagonal merging.
//!
//! Output is strictly invariant to input cyclic start vertex and CW/CCW input winding.

use alloc::vec;
use alloc::vec::Vec;

use baryx_foundation::error::PhysicsError;
use baryx_foundation::math::{
    DVec2, Vec2, abs_f64, canonicalize_zero_f32, max_f64, min_f64, sqrt_f64,
};

use crate::precision::wide;
use crate::shape::{ConvexPolygon2d, MAX_POLYGON_VERTICES_2D};

/// Decomposes a simple (convex or concave) 2D polygon into validated CCW [`ConvexPolygon2d`]
/// pieces with zero skin radius (`radius = 0.0`).
///
/// The result is deterministic and bit-identical regardless of input winding (CW or CCW) or
/// cyclic starting vertex. Every output polygon has `3..=MAX_POLYGON_VERTICES_2D` vertices and
/// passes [`ConvexPolygon2d::validate`].
///
/// # Errors
///
/// - [`PhysicsError::NonFinite`] if any vertex contains NaN or infinity.
/// - [`PhysicsError::DegenerateShape`] if fewer than 3 distinct non-collinear vertices exist, the
///   polygon has zero/near-zero area, contains self-intersections or pinched vertices, or yields
///   pieces thinner than [`crate::MIN_SHAPE_THICKNESS_2D`].
pub fn decompose_polygon_2d(vertices: &[Vec2]) -> Result<Vec<ConvexPolygon2d>, PhysicsError> {
    decompose_polygon_2d_with_radius(vertices, 0.0)
}

/// Decomposes a simple (convex or concave) 2D polygon into validated CCW [`ConvexPolygon2d`]
/// pieces with uniform rounded skin `radius >= 0.0`.
///
/// See [`decompose_polygon_2d`] for invariants and error conditions.
pub fn decompose_polygon_2d_with_radius(
    vertices: &[Vec2],
    radius: f32,
) -> Result<Vec<ConvexPolygon2d>, PhysicsError> {
    if !radius.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if radius < 0.0 {
        return Err(PhysicsError::DegenerateShape);
    }
    let pts = canonicalize_simple_polygon(vertices)?;
    let n = pts.len();
    let pts64: Vec<DVec2> = pts.iter().copied().map(wide).collect();

    // Fast path: already strictly convex.
    if is_strictly_convex_ring(&pts64) {
        if n <= MAX_POLYGON_VERTICES_2D {
            let poly = build_validated_polygon(&pts, radius)?;
            return Ok(vec![poly]);
        }
        // Split convex n-gon into minimum count of <= MAX_POLYGON_VERTICES_2D pieces via evenly
        // balanced fan chords so regular 15/21/33-gons never end with a thin 3-vertex sliver.
        let total_tris = n - 2;
        let max_tris = MAX_POLYGON_VERTICES_2D - 2;
        let piece_count = total_tris.div_ceil(max_tris);
        let base_tris = total_tris / piece_count;
        let rem_tris = total_tris % piece_count;
        let mut out = Vec::with_capacity(piece_count);
        let mut idx = 1usize;
        for p in 0..piece_count {
            let tris = base_tris + usize::from(p < rem_tris);
            let end = idx + tris;
            let mut piece = Vec::with_capacity(tris + 2);
            piece.push(pts[0]);
            for &v in &pts[idx..=end] {
                piece.push(v);
            }
            rotate_to_lex_min(&mut piece);
            out.push(build_validated_polygon(&piece, radius)?);
            idx = end;
        }
        out.sort_unstable_by(cmp_polygon_canonical);
        return Ok(out);
    }

    // Step 1: Deterministic quality-ordered ear-clipping triangulation.
    let triangles = ear_clip_triangulate(&pts64)?;

    // Step 2: Deterministic Hertel-Mehlhorn convex diagonal merging (capped at 8 vertices).
    let merged = hertel_mehlhorn_merge(&pts64, triangles);

    // Step 3: Build, canonicalize, validate, and sort output ConvexPolygon2d pieces.
    let mut out = Vec::with_capacity(merged.len());
    for ring in merged {
        let mut piece_verts: Vec<Vec2> = ring.into_iter().map(|i| pts[i]).collect();
        rotate_to_lex_min(&mut piece_verts);
        out.push(build_validated_polygon(&piece_verts, radius)?);
    }
    out.sort_unstable_by(cmp_polygon_canonical);
    Ok(out)
}

#[inline]
fn canonical_vec2(v: Vec2) -> Vec2 {
    Vec2::new(canonicalize_zero_f32(v.x), canonicalize_zero_f32(v.y))
}

#[inline]
fn cmp_vec2_lex(a: Vec2, b: Vec2) -> core::cmp::Ordering {
    a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y))
}

#[inline]
fn cross3(a: DVec2, b: DVec2, c: DVec2) -> f64 {
    (b - a).perp_dot(c - a)
}

#[inline]
fn dist_sq_64(a: DVec2, b: DVec2) -> f64 {
    (b - a).length_squared()
}

fn rotate_to_lex_min(pts: &mut [Vec2]) {
    if pts.len() <= 1 {
        return;
    }
    let mut min_idx = 0usize;
    for i in 1..pts.len() {
        if cmp_vec2_lex(pts[i], pts[min_idx]).is_lt() {
            min_idx = i;
        }
    }
    pts.rotate_left(min_idx);
}

fn signed_area2_f64(pts: &[Vec2]) -> f64 {
    let ref_p = wide(pts[0]);
    let mut area2 = 0.0f64;
    for i in 1..(pts.len() - 1) {
        let e1 = wide(pts[i]) - ref_p;
        let e2 = wide(pts[i + 1]) - ref_p;
        area2 += e1.perp_dot(e2);
    }
    area2
}

/// Validates and reduces `vertices` into a canonical CCW simple polygon starting at its
/// lexicographically smallest vertex, invariant to input winding and cyclic rotation.
fn canonicalize_simple_polygon(vertices: &[Vec2]) -> Result<Vec<Vec2>, PhysicsError> {
    const DUPLICATE_TOL_SQ: f64 = 1.0e-12;
    const COLLINEAR_SIN_TOL: f64 = 1.0e-7;
    const COLLINEAR_PERP_TOL: f64 = 1.0e-5;
    const COLLINEAR_AREA_TOL: f64 = 1.0e-6;

    if vertices.len() < 3 {
        return Err(PhysicsError::DegenerateShape);
    }
    let mut raw_pts: Vec<Vec2> = Vec::with_capacity(vertices.len());
    for &v in vertices {
        if !v.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        raw_pts.push(canonical_vec2(v));
    }

    // Deterministically cluster consecutive near-duplicate vertices (including wrap-around) and
    // pick the lexicographically smallest vertex per cluster. Because adjacency is symmetric,
    // cluster boundaries and representatives are 100% invariant to winding and cyclic start.
    let m = raw_pts.len();
    let mut break_idx: Option<usize> = None;
    for i in 0..m {
        if dist_sq_64(wide(raw_pts[i]), wide(raw_pts[(i + 1) % m])) > DUPLICATE_TOL_SQ {
            break_idx = Some(i);
            break;
        }
    }
    let Some(break_idx) = break_idx else {
        return Err(PhysicsError::DegenerateShape);
    };
    let start = (break_idx + 1) % m;
    let mut pts: Vec<Vec2> = Vec::with_capacity(m);
    let mut cluster_min = raw_pts[start];
    let mut prev_raw = raw_pts[start];
    for step in 1..m {
        let cur = raw_pts[(start + step) % m];
        if dist_sq_64(wide(prev_raw), wide(cur)) <= DUPLICATE_TOL_SQ {
            if cmp_vec2_lex(cur, cluster_min).is_lt() {
                cluster_min = cur;
            }
        } else {
            pts.push(cluster_min);
            cluster_min = cur;
        }
        prev_raw = cur;
    }
    pts.push(cluster_min);
    if pts.len() < 3 {
        return Err(PhysicsError::DegenerateShape);
    }

    // Rotate to the lexicographically smallest vertex FIRST so subsequent orientation and
    // simplification steps see the exact same ring regardless of cyclic start index.
    rotate_to_lex_min(&mut pts);

    // Ensure CCW winding while keeping index 0 anchored at the lex-min vertex.
    let area2 = signed_area2_f64(&pts);
    if !area2.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if abs_f64(area2) <= 2.0e-7 {
        return Err(PhysicsError::DegenerateShape);
    }
    if area2 < 0.0 {
        pts[1..].reverse();
    }

    // Reject pinched/repeated vertices before any simplification.
    for (i, &p) in pts.iter().enumerate() {
        let pi = wide(p);
        for &q in &pts[(i + 1)..] {
            if dist_sq_64(pi, wide(q)) <= DUPLICATE_TOL_SQ {
                return Err(PhysicsError::DegenerateShape);
            }
        }
    }

    // Reject 180-degree fold-back spikes and validate strict simplicity on the original valid
    // edges BEFORE simplifying collinear vertices so self-intersections are never erased.
    validate_ring_simplicity(&pts, DUPLICATE_TOL_SQ, COLLINEAR_SIN_TOL)?;

    // Remove strictly collinear vertices bounded by angle, perpendicular distance, and area error
    // so genuine small concave notches on large polygons are preserved.
    let mut simplified_any = false;
    loop {
        let cur_len = pts.len();
        if cur_len < 3 {
            return Err(PhysicsError::DegenerateShape);
        }
        let mut next_pts = Vec::with_capacity(cur_len);
        let mut changed = false;
        for i in 0..cur_len {
            let prev = wide(pts[(i + cur_len - 1) % cur_len]);
            let cur = wide(pts[i]);
            let next = wide(pts[(i + 1) % cur_len]);
            let e1 = cur - prev;
            let e2 = next - cur;
            let len1_sq = e1.length_squared();
            let len2_sq = e2.length_squared();
            if len1_sq <= DUPLICATE_TOL_SQ || len2_sq <= DUPLICATE_TOL_SQ {
                return Err(PhysicsError::DegenerateShape);
            }
            let cross = e1.perp_dot(e2);
            let scale = sqrt_f64(len1_sq * len2_sq);
            if abs_f64(cross) <= COLLINEAR_SIN_TOL * scale {
                if e1.dot(e2) <= 0.0 {
                    // 180-degree fold-back spike: self-overlapping boundary.
                    return Err(PhysicsError::DegenerateShape);
                }
                let chord_len = sqrt_f64((next - prev).length_squared());
                let perp_dist = if chord_len > 0.0 {
                    abs_f64(cross) / chord_len
                } else {
                    f64::INFINITY
                };
                if perp_dist <= COLLINEAR_PERP_TOL && 0.5 * abs_f64(cross) <= COLLINEAR_AREA_TOL {
                    changed = true;
                    simplified_any = true;
                    continue;
                }
            }
            next_pts.push(pts[i]);
        }
        pts = next_pts;
        if !changed {
            break;
        }
    }

    if pts.len() < 3 {
        return Err(PhysicsError::DegenerateShape);
    }
    // Re-anchor at lex-min after collinear pruning.
    rotate_to_lex_min(&mut pts);

    let final_area2 = signed_area2_f64(&pts);
    if !final_area2.is_finite() || final_area2 <= 2.0e-7 {
        return Err(PhysicsError::DegenerateShape);
    }

    if simplified_any {
        validate_ring_simplicity(&pts, DUPLICATE_TOL_SQ, COLLINEAR_SIN_TOL)?;
    }

    Ok(pts)
}

fn validate_ring_simplicity(
    pts: &[Vec2],
    duplicate_tol_sq: f64,
    collinear_sin_tol: f64,
) -> Result<(), PhysicsError> {
    let pts64: Vec<DVec2> = pts.iter().copied().map(wide).collect();
    let n = pts64.len();
    for i in 0..n {
        let prev = pts64[(i + n - 1) % n];
        let cur = pts64[i];
        let next = pts64[(i + 1) % n];
        let e1 = cur - prev;
        let e2 = next - cur;
        let len1_sq = e1.length_squared();
        let len2_sq = e2.length_squared();
        if len1_sq <= duplicate_tol_sq || len2_sq <= duplicate_tol_sq {
            return Err(PhysicsError::DegenerateShape);
        }
        let cross = e1.perp_dot(e2);
        let scale = sqrt_f64(len1_sq * len2_sq);
        if abs_f64(cross) <= collinear_sin_tol * scale && e1.dot(e2) <= 0.0 {
            return Err(PhysicsError::DegenerateShape);
        }
    }
    for i in 0..n {
        let a0 = pts64[i];
        let a1 = pts64[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue; // Adjacent across wrap-around.
            }
            let b0 = pts64[j];
            let b1 = pts64[(j + 1) % n];
            if segments_intersect_or_touch(a0, a1, b0, b1) {
                return Err(PhysicsError::DegenerateShape);
            }
        }
    }
    Ok(())
}

fn segments_intersect_or_touch(a0: DVec2, a1: DVec2, b0: DVec2, b1: DVec2) -> bool {
    const EPS: f64 = 1.0e-12;
    let a_min_x = min_f64(a0.x, a1.x);
    let a_max_x = max_f64(a0.x, a1.x);
    let a_min_y = min_f64(a0.y, a1.y);
    let a_max_y = max_f64(a0.y, a1.y);
    let b_min_x = min_f64(b0.x, b1.x);
    let b_max_x = max_f64(b0.x, b1.x);
    let b_min_y = min_f64(b0.y, b1.y);
    let b_max_y = max_f64(b0.y, b1.y);
    if a_max_x + EPS < b_min_x
        || b_max_x + EPS < a_min_x
        || a_max_y + EPS < b_min_y
        || b_max_y + EPS < a_min_y
    {
        return false;
    }

    let o1 = cross3(a0, a1, b0);
    let o2 = cross3(a0, a1, b1);
    let o3 = cross3(b0, b1, a0);
    let o4 = cross3(b0, b1, a1);

    let scale_a = max_f64(1.0, dist_sq_64(a0, a1));
    let scale_b = max_f64(1.0, dist_sq_64(b0, b1));
    let tol_a = EPS * scale_a;
    let tol_b = EPS * scale_b;

    let s1 = sign_with_tol(o1, tol_a);
    let s2 = sign_with_tol(o2, tol_a);
    let s3 = sign_with_tol(o3, tol_b);
    let s4 = sign_with_tol(o4, tol_b);

    if s1 != s2 && s3 != s4 {
        return true;
    }
    (s1 == 0 && on_segment(a0, a1, b0, EPS))
        || (s2 == 0 && on_segment(a0, a1, b1, EPS))
        || (s3 == 0 && on_segment(b0, b1, a0, EPS))
        || (s4 == 0 && on_segment(b0, b1, a1, EPS))
}

#[inline]
fn sign_with_tol(v: f64, tol: f64) -> i8 {
    if v > tol {
        1
    } else if v < -tol {
        -1
    } else {
        0
    }
}

#[inline]
fn on_segment(a: DVec2, b: DVec2, p: DVec2, eps: f64) -> bool {
    p.x >= min_f64(a.x, b.x) - eps
        && p.x <= max_f64(a.x, b.x) + eps
        && p.y >= min_f64(a.y, b.y) - eps
        && p.y <= max_f64(a.y, b.y) + eps
}

fn is_strictly_convex_ring(pts: &[DVec2]) -> bool {
    let n = pts.len();
    for i in 0..n {
        let a = pts[(i + n - 1) % n];
        let b = pts[i];
        let c = pts[(i + 1) % n];
        if cross3(a, b, c) <= 1.0e-12 {
            return false;
        }
    }
    true
}

fn point_in_triangle_inclusive(a: DVec2, b: DVec2, c: DVec2, p: DVec2) -> bool {
    let scale = max_f64(
        1.0,
        max_f64(
            dist_sq_64(a, b),
            max_f64(dist_sq_64(b, c), dist_sq_64(c, a)),
        ),
    );
    let tol = 1.0e-12 * scale;
    cross3(a, b, p) >= -tol && cross3(b, c, p) >= -tol && cross3(c, a, p) >= -tol
}

fn ear_clip_triangulate(pts: &[DVec2]) -> Result<Vec<Vec<usize>>, PhysicsError> {
    let n = pts.len();
    let mut ring: Vec<usize> = (0..n).collect();
    let mut tris: Vec<Vec<usize>> = Vec::with_capacity(n.saturating_sub(2));

    while ring.len() > 3 {
        let m = ring.len();
        let mut best: Option<(usize, f64, usize)> = None; // (ring_pos, quality, vertex_id)

        for k in 0..m {
            let i_prev = ring[(k + m - 1) % m];
            let i_curr = ring[k];
            let i_next = ring[(k + 1) % m];
            let a = pts[i_prev];
            let b = pts[i_curr];
            let c = pts[i_next];
            let area2 = cross3(a, b, c);
            if area2 <= 1.0e-12 {
                continue;
            }
            let mut has_interior = false;
            for &idx in &ring {
                if idx == i_prev || idx == i_curr || idx == i_next {
                    continue;
                }
                if point_in_triangle_inclusive(a, b, c, pts[idx]) {
                    has_interior = true;
                    break;
                }
            }
            if has_interior {
                continue;
            }
            let max_edge_sq = max_f64(
                dist_sq_64(a, b),
                max_f64(dist_sq_64(b, c), dist_sq_64(c, a)),
            );
            let quality = if max_edge_sq > 0.0 {
                area2 / max_edge_sq
            } else {
                0.0
            };
            let take = match best {
                None => true,
                Some((_, best_q, best_v)) => {
                    quality > best_q + 1.0e-12
                        || (abs_f64(quality - best_q) <= 1.0e-12 && i_curr < best_v)
                }
            };
            if take {
                best = Some((k, quality, i_curr));
            }
        }

        let Some((pos, _, _)) = best else {
            return Err(PhysicsError::DegenerateShape);
        };
        let i_prev = ring[(pos + m - 1) % m];
        let i_curr = ring[pos];
        let i_next = ring[(pos + 1) % m];
        tris.push(vec![i_prev, i_curr, i_next]);
        ring.remove(pos);
    }

    if ring.len() == 3 {
        if cross3(pts[ring[0]], pts[ring[1]], pts[ring[2]]) <= 1.0e-12 {
            return Err(PhysicsError::DegenerateShape);
        }
        tris.push(ring);
    }
    Ok(tris)
}

fn try_merge_rings(
    pts: &[DVec2],
    a: &[usize],
    b: &[usize],
    edge_a: usize,
    edge_b: usize,
) -> Option<Vec<usize>> {
    // Shared diagonal: a[edge_a] -> a[edge_a + 1] equals b[edge_b + 1] -> b[edge_b].
    let na = a.len();
    let nb = b.len();
    let mut raw = Vec::with_capacity(na + nb - 2);
    // Walk `a` starting at `edge_a + 1` around to `edge_a` (inclusive).
    for step in 0..na {
        raw.push(a[(edge_a + 1 + step) % na]);
    }
    // Walk `b` strictly between `b[edge_b + 1]` (= a[edge_a]) and `b[edge_b]` (= a[edge_a + 1]).
    for step in 2..nb {
        raw.push(b[(edge_b + step) % nb]);
    }

    // Prune any strictly collinear boundary vertices created by merging aligned edges while
    // guarding against deleting genuine small notches on large polygons.
    const MERGE_SIN_TOL: f64 = 1.0e-7;
    const MERGE_PERP_TOL: f64 = 1.0e-5;
    const MERGE_AREA_TOL: f64 = 1.0e-6;
    let mut merged = Vec::with_capacity(raw.len());
    let m = raw.len();
    for i in 0..m {
        let p_prev = pts[raw[(i + m - 1) % m]];
        let p_cur = pts[raw[i]];
        let p_next = pts[raw[(i + 1) % m]];
        let e1 = p_cur - p_prev;
        let e2 = p_next - p_cur;
        let scale = sqrt_f64(e1.length_squared() * e2.length_squared());
        let cross = e1.perp_dot(e2);
        let chord_len = sqrt_f64((p_next - p_prev).length_squared());
        let perp_dist = if chord_len > 0.0 {
            abs_f64(cross) / chord_len
        } else {
            f64::INFINITY
        };
        if cross < -MERGE_SIN_TOL * scale || (cross < 0.0 && perp_dist > MERGE_PERP_TOL) {
            return None; // Concave corner: cannot merge.
        }
        if abs_f64(cross) <= MERGE_SIN_TOL * scale
            && perp_dist <= MERGE_PERP_TOL
            && 0.5 * abs_f64(cross) <= MERGE_AREA_TOL
        {
            if e1.dot(e2) <= 0.0 {
                return None;
            }
            // Collinear continuation along the merged edge: drop intermediate vertex.
            continue;
        }
        if cross <= 1.0e-12 {
            return None;
        }
        merged.push(raw[i]);
    }

    if !(3..=MAX_POLYGON_VERTICES_2D).contains(&merged.len()) {
        return None;
    }
    // Re-check strict convexity after collinear pruning.
    let k = merged.len();
    for i in 0..k {
        let p0 = pts[merged[(i + k - 1) % k]];
        let p1 = pts[merged[i]];
        let p2 = pts[merged[(i + 1) % k]];
        if cross3(p0, p1, p2) <= 1.0e-12 {
            return None;
        }
    }
    Some(merged)
}

fn hertel_mehlhorn_merge(pts: &[DVec2], mut polys: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    loop {
        let mut best: Option<(usize, usize, f64, Vec<usize>)> = None;
        let count = polys.len();
        for (i, pa) in polys.iter().enumerate().take(count) {
            let na = pa.len();
            for (j, pb) in polys.iter().enumerate().take(count).skip(i + 1) {
                let nb = pb.len();
                'edges: for ea in 0..na {
                    let u = pa[ea];
                    let v = pa[(ea + 1) % na];
                    for eb in 0..nb {
                        if pb[eb] == v && pb[(eb + 1) % nb] == u {
                            if let Some(merged) = try_merge_rings(pts, pa, pb, ea, eb) {
                                let diag_sq = dist_sq_64(pts[u], pts[v]);
                                let take = match &best {
                                    None => true,
                                    Some((bi, bj, b_diag, _)) => {
                                        diag_sq > *b_diag + 1.0e-12
                                            || (abs_f64(diag_sq - *b_diag) <= 1.0e-12
                                                && (i, j) < (*bi, *bj))
                                    }
                                };
                                if take {
                                    best = Some((i, j, diag_sq, merged));
                                }
                            }
                            break 'edges;
                        }
                    }
                }
            }
        }
        let Some((i, j, _, merged)) = best else {
            break;
        };
        polys[i] = merged;
        polys.remove(j);
    }
    polys
}

fn build_validated_polygon(verts: &[Vec2], radius: f32) -> Result<ConvexPolygon2d, PhysicsError> {
    let k = verts.len();
    if !(3..=MAX_POLYGON_VERTICES_2D).contains(&k) {
        return Err(PhysicsError::DegenerateShape);
    }
    let mut vertices = [Vec2::ZERO; MAX_POLYGON_VERTICES_2D];
    let mut normals = [Vec2::ZERO; MAX_POLYGON_VERTICES_2D];
    for i in 0..k {
        vertices[i] = canonical_vec2(verts[i]);
        let next = canonical_vec2(verts[(i + 1) % k]);
        let edge = next - vertices[i];
        let nrm = Vec2::new(edge.y, -edge.x).normalize_or_zero();
        if nrm.length_squared() < 0.5 {
            return Err(PhysicsError::DegenerateShape);
        }
        normals[i] = Vec2::new(canonicalize_zero_f32(nrm.x), canonicalize_zero_f32(nrm.y));
    }
    let poly = ConvexPolygon2d {
        count: k as u8,
        vertices,
        normals,
        radius,
    };
    poly.validate()?;
    Ok(poly)
}

fn cmp_polygon_canonical(a: &ConvexPolygon2d, b: &ConvexPolygon2d) -> core::cmp::Ordering {
    let min_k = (a.count as usize).min(b.count as usize);
    for i in 0..min_k {
        let ord = cmp_vec2_lex(a.vertices[i], b.vertices[i]);
        if ord.is_ne() {
            return ord;
        }
    }
    a.count.cmp(&b.count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Shape2d, point_in_shape_2d};
    use baryx_foundation::math::{Transform2, abs_f32, sin_cos};

    fn polygon_area(verts: &[Vec2]) -> f64 {
        abs_f64(signed_area2_f64(verts)) * 0.5
    }

    fn pieces_area(pieces: &[ConvexPolygon2d]) -> f64 {
        pieces.iter().map(|p| polygon_area(p.vertices())).sum()
    }

    fn assert_invariance_and_area(shape: &[Vec2], expected_min_pieces: usize) {
        let base = decompose_polygon_2d(shape).expect("decomposition must succeed");
        assert!(base.len() >= expected_min_pieces);
        for p in &base {
            p.validate().unwrap();
            assert!((3..=MAX_POLYGON_VERTICES_2D).contains(&(p.count as usize)));
        }
        let expected_area = polygon_area(shape);
        let got_area = pieces_area(&base);
        assert!(
            abs_f64(got_area - expected_area) < 1.0e-5,
            "area mismatch: got {got_area}, expected {expected_area}"
        );

        // Winding invariance (reversed input) and cyclic start-vertex invariance.
        let mut rev = shape.to_vec();
        rev.reverse();
        for variant in [shape.to_vec(), rev] {
            for shift in 0..variant.len() {
                let mut rotated = variant.clone();
                rotated.rotate_left(shift);
                let out = decompose_polygon_2d(&rotated).unwrap();
                assert_eq!(out, base, "not invariant at shift={shift}");
            }
        }
    }

    #[test]
    fn concave_l_c_u_and_star_shapes_decompose_cleanly_and_invariantly() {
        // L-shape (area = 3.0)
        let l_shape = [
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(2.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 2.0),
            Vec2::new(0.0, 2.0),
        ];
        assert_invariance_and_area(&l_shape, 2);
        assert_eq!(decompose_polygon_2d(&l_shape).unwrap().len(), 2);

        // U-shape (area = 5.0)
        let u_shape = [
            Vec2::new(0.0, 0.0),
            Vec2::new(3.0, 0.0),
            Vec2::new(3.0, 2.0),
            Vec2::new(2.0, 2.0),
            Vec2::new(2.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 2.0),
            Vec2::new(0.0, 2.0),
        ];
        assert_invariance_and_area(&u_shape, 3);
        assert_eq!(decompose_polygon_2d(&u_shape).unwrap().len(), 3);

        // C-shape (rotated U-shape, area = 5.0)
        let c_shape = [
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(2.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 2.0),
            Vec2::new(2.0, 2.0),
            Vec2::new(2.0, 3.0),
            Vec2::new(0.0, 3.0),
        ];
        assert_invariance_and_area(&c_shape, 3);
        assert_eq!(decompose_polygon_2d(&c_shape).unwrap().len(), 3);

        // 5-pointed concave star
        let mut star = Vec::with_capacity(10);
        for i in 0..10 {
            let angle = (i as f32) * (core::f32::consts::TAU / 10.0);
            let r = if i % 2 == 0 { 2.0 } else { 0.8 };
            let (s, c) = sin_cos(angle);
            star.push(Vec2::new(c * r, s * r));
        }
        assert_invariance_and_area(&star, 4);

        // Interior point coverage check on the star: center is inside, concave notch exterior is outside.
        let pieces = decompose_polygon_2d(&star).unwrap();
        assert!(pieces.iter().any(|p| point_in_shape_2d(
            &Shape2d::Polygon(*p),
            Transform2::IDENTITY,
            Vec2::ZERO
        )));
        let notch_out = {
            let (s, c) = sin_cos(core::f32::consts::TAU / 10.0);
            Vec2::new(c * 1.3, s * 1.3)
        };
        assert!(!pieces.iter().any(|p| point_in_shape_2d(
            &Shape2d::Polygon(*p),
            Transform2::IDENTITY,
            notch_out
        )));
    }

    #[test]
    fn convex_12gon_splits_into_valid_max_8_vertex_pieces() {
        let mut dodecagon = Vec::with_capacity(12);
        for i in 0..12 {
            let (s, c) = sin_cos((i as f32) * (core::f32::consts::TAU / 12.0));
            dodecagon.push(Vec2::new(c * 2.0, s * 2.0));
        }
        assert_invariance_and_area(&dodecagon, 2);
        let pieces = decompose_polygon_2d_with_radius(&dodecagon, 0.02).unwrap();
        assert_eq!(pieces.len(), 2);
        for p in &pieces {
            assert!(abs_f32(p.radius - 0.02) < 1.0e-7);
        }
    }

    #[test]
    fn rejects_invalid_and_self_intersecting_inputs() {
        // Fewer than 3 vertices.
        assert_eq!(
            decompose_polygon_2d(&[Vec2::ZERO, Vec2::X]),
            Err(PhysicsError::DegenerateShape)
        );
        // Non-finite coordinates / radius.
        assert_eq!(
            decompose_polygon_2d(&[Vec2::ZERO, Vec2::new(f32::NAN, 0.0), Vec2::Y]),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(
            decompose_polygon_2d_with_radius(&[Vec2::ZERO, Vec2::X, Vec2::Y], f32::INFINITY,),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(
            decompose_polygon_2d_with_radius(&[Vec2::ZERO, Vec2::X, Vec2::Y], -0.1),
            Err(PhysicsError::DegenerateShape)
        );
        // Zero-area collinear points.
        assert_eq!(
            decompose_polygon_2d(&[Vec2::ZERO, Vec2::X, Vec2::X * 2.0]),
            Err(PhysicsError::DegenerateShape)
        );
        // Self-intersecting bowtie.
        assert_eq!(
            decompose_polygon_2d(&[
                Vec2::new(0.0, 0.0),
                Vec2::new(2.0, 2.0),
                Vec2::new(2.0, 0.0),
                Vec2::new(0.0, 2.0),
            ]),
            Err(PhysicsError::DegenerateShape)
        );
        // 180-degree fold-back spike.
        assert_eq!(
            decompose_polygon_2d(&[
                Vec2::new(0.0, 0.0),
                Vec2::new(2.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(2.0, 2.0),
                Vec2::new(0.0, 2.0),
            ]),
            Err(PhysicsError::DegenerateShape)
        );
    }

    #[test]
    fn w2_08_near_duplicate_wrap_around_clusters_are_winding_and_shift_invariant() {
        // Cluster straddling the wrap-around boundary (`last -> 0`) plus an interior 3-point chain
        // cluster (each adjacent pair <= 1e-6).
        let square_with_clusters = [
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(2.0 + 4.0e-7, 3.0e-7),
            Vec2::new(2.0 + 8.0e-7, 6.0e-7),
            Vec2::new(2.0, 2.0),
            Vec2::new(0.0, 2.0),
            Vec2::new(-4.0e-7, 3.0e-7),
        ];
        assert_invariance_and_area(&square_with_clusters, 1);

        let l_with_wrap_cluster = [
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(2.0, 1.0),
            Vec2::new(1.0 + 4.0e-7, 1.0),
            Vec2::new(1.0, 1.0 + 3.0e-7),
            Vec2::new(1.0, 2.0),
            Vec2::new(0.0, 2.0),
            Vec2::new(3.0e-7, -4.0e-7),
        ];
        assert_invariance_and_area(&l_with_wrap_cluster, 2);
    }

    #[test]
    fn w2_08_large_polygon_preserves_8mm_concave_notch() {
        // 10m x 10m square with an 8 mm deep concave V-notch on the top edge.
        let poly = [
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(5.5, 10.0),
            Vec2::new(5.0, 9.992),
            Vec2::new(4.5, 10.0),
            Vec2::new(0.0, 10.0),
        ];
        let pieces = decompose_polygon_2d(&poly).expect("8mm notch polygon must decompose");
        assert!(
            pieces.len() >= 2,
            "8mm concave notch must not be simplified away into 1 convex piece"
        );
        assert_invariance_and_area(&poly, 2);
        // Point inside the 8 mm exterior notch must remain outside every convex piece.
        let outside_notch = Vec2::new(5.0, 9.998);
        assert!(
            !pieces.iter().any(|p| point_in_shape_2d(
                &Shape2d::Polygon(*p),
                Transform2::IDENTITY,
                outside_notch,
            )),
            "8mm concave notch was flattened and falsely filled"
        );
    }

    #[test]
    fn w2_08_self_intersecting_tiny_crossing_rejected_before_simplification() {
        // Tiny crossing created by a nearly-collinear edge dipping across an existing edge.
        let crossed = [
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(5.0, 10.0),
            Vec2::new(5.0, -1.0e-5),
            Vec2::new(5.001, -1.0e-5),
            Vec2::new(5.001, 10.0),
            Vec2::new(0.0, 10.0),
        ];
        assert_eq!(
            decompose_polygon_2d(&crossed),
            Err(PhysicsError::DegenerateShape)
        );
    }

    #[test]
    fn w2_08_regular_15_21_33_gons_decompose_without_slivers() {
        for n in [15usize, 21, 33] {
            let mut ring = Vec::with_capacity(n);
            for i in 0..n {
                let angle = (i as f32) * (core::f32::consts::TAU / n as f32);
                let (s, c) = sin_cos(angle);
                ring.push(Vec2::new(c * 2.0, s * 2.0));
            }
            let expected_pieces = (n - 2).div_ceil(MAX_POLYGON_VERTICES_2D - 2);
            let pieces = decompose_polygon_2d(&ring).unwrap_or_else(|e| {
                panic!("regular {n}-gon failed to decompose: {e:?}");
            });
            assert_eq!(
                pieces.len(),
                expected_pieces,
                "unexpected piece count for {n}-gon"
            );
            for p in &pieces {
                assert!(
                    p.count >= 4,
                    "regular {n}-gon emitted thin 3-vertex sliver: count={}",
                    p.count
                );
            }
            assert_invariance_and_area(&ring, expected_pieces);
        }
    }
}
