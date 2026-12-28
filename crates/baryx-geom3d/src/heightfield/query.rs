use super::*;
/// Best-first squared-distance traversal over raw `Bvh4Node3d` / `Bvh4Leaf3d` slices.
pub(crate) fn visit_bvh4_nodes_closest_point(
    nodes: &[Bvh4Node3d],
    leaves: &[Bvh4Leaf3d],
    p: DVec3,
    best_d2: &mut f64,
    visit_leaf: impl FnMut(u32, &mut f64),
) {
    visit_nearest(nodes, leaves, [p, p], best_d2, SimdMode::Auto, visit_leaf);
}
/// A negative bound from the visitor terminates the search immediately.
pub(crate) fn visit_nearest(
    nodes: &[Bvh4Node3d],
    leaves: &[Bvh4Leaf3d],
    area: [DVec3; 2],
    best_d2: &mut f64,
    mode: SimdMode,
    visit_leaf: impl FnMut(u32, &mut f64),
) {
    struct Search<'a, F> {
        nodes: &'a [Bvh4Node3d],
        leaves: &'a [Bvh4Leaf3d],
        area: [DVec3; 2],
        best_d2: &'a mut f64,
        visit_leaf: F,
    }
    impl<F: FnMut(u32, &mut f64)> Simd4Dispatch for Search<'_, F> {
        type Output = ();
        fn call<S: Simd4>(self, simd: S) {
            let Search {
                nodes,
                leaves,
                area: [lo, hi],
                best_d2,
                mut visit_leaf,
            } = self;
            if nodes.is_empty() {
                return;
            }
            let mut stack = [(0.0_f64, 0u32); 128];
            stack[0] = (0.0, 0);
            let mut sp = 1usize;
            while sp != 0 {
                sp -= 1;
                let (node_d2, child) = stack[sp];
                if node_d2 > *best_d2 {
                    continue;
                }
                let idx = (child & CHILD_INDEX_MASK) as usize;
                if child & IS_LEAF_BIT != 0 {
                    visit_leaf(leaves[idx].leaf_id, best_d2);
                    if *best_d2 < 0. {
                        return;
                    }
                    continue;
                }
                let node = &nodes[idx];
                let base = sp;
                // Cull four lanes against a conservatively rounded search window, then
                // order survivors by the precise squared lower bound.
                let r = crate::precision::sqrt(*best_d2).next_up();
                let axis = |lo: &[f32; 4], hi: &[f32; 4], a: f64, b: f64| {
                    simd.mask_and(
                        simd.cmp_le(
                            simd.load_f32s(lo),
                            simd.splat_f32(((b + r).next_up() as f32).next_up()),
                        ),
                        simd.cmp_ge(
                            simd.load_f32s(hi),
                            simd.splat_f32(((a - r).next_down() as f32).next_down()),
                        ),
                    )
                };
                let active = simd.bitmask(simd.mask_and(
                    axis(&node.min_x, &node.max_x, lo.x, hi.x),
                    simd.mask_and(
                        axis(&node.min_y, &node.max_y, lo.y, hi.y),
                        axis(&node.min_z, &node.max_z, lo.z, hi.z),
                    ),
                ));
                for l in 0..4 {
                    let cid = node.child_id[l];
                    if cid == EMPTY_SLOT || active & (1 << l) == 0 {
                        continue;
                    }
                    let dx = max_f64(
                        0.0,
                        max_f64(node.min_x[l] as f64 - hi.x, lo.x - node.max_x[l] as f64),
                    );
                    let dy = max_f64(
                        0.0,
                        max_f64(node.min_y[l] as f64 - hi.y, lo.y - node.max_y[l] as f64),
                    );
                    let dz = max_f64(
                        0.0,
                        max_f64(node.min_z[l] as f64 - hi.z, lo.z - node.max_z[l] as f64),
                    );
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= *best_d2 && sp < stack.len() {
                        let mut pos = sp;
                        while pos > base && stack[pos - 1].0 < d2 {
                            stack[pos] = stack[pos - 1];
                            pos -= 1;
                        }
                        stack[pos] = (d2, cid);
                        sp += 1;
                    }
                }
            }
        }
    }
    dispatch_simd4(
        mode,
        Search {
            nodes,
            leaves,
            area,
            best_d2,
            visit_leaf,
        },
    )
}
pub(crate) fn project_triangle_into(
    p: DVec3,
    f: SurfaceTriangle,
    best_d2: &mut f64,
    best: &mut Option<(DVec3, Vec3, u32)>,
) {
    let [a, b, c] = f.vertices.map(wide);
    let dx = max_f64(
        0.0,
        max_f64(
            min_f64(a.x, min_f64(b.x, c.x)) - p.x,
            p.x - max_f64(a.x, max_f64(b.x, c.x)),
        ),
    );
    let dy = max_f64(
        0.0,
        max_f64(
            min_f64(a.y, min_f64(b.y, c.y)) - p.y,
            p.y - max_f64(a.y, max_f64(b.y, c.y)),
        ),
    );
    let dz = max_f64(
        0.0,
        max_f64(
            min_f64(a.z, min_f64(b.z, c.z)) - p.z,
            p.z - max_f64(a.z, max_f64(b.z, c.z)),
        ),
    );
    if dx * dx + dy * dy + dz * dz > *best_d2 {
        return;
    }
    let edges = [(a, b), (b, c), (c, a)];
    let n = crate::trimesh::area_vector(f.vertices);
    let mut test = |q: DVec3| {
        let delta = p - q;
        let d = delta.length_squared();
        if d <= *best_d2 && best.is_none_or(|(_, _, old_id)| (d, f.id) < (*best_d2, old_id)) {
            *best_d2 = d;
            *best = Some((q, if d == 0.0 { f.normal } else { unit(delta) }, f.id));
        }
    };
    if n.length_squared() > 0.0
        && edges
            .iter()
            .all(|&(u, v)| (v - u).cross(p - u).dot(n) >= 0.0)
    {
        test(p - (n * ((p - a).dot(n) / n.length_squared())));
    } else {
        for (u, v) in edges {
            test(closest_segment(u, v, p));
        }
    }
}
pub(crate) fn grid_world_aabb(b: Aabb3, tf: Transform3) -> Aabb3 {
    if !valid_tf(tf) {
        return Aabb3::EMPTY;
    }
    let mut out = Aabb3::EMPTY;
    // Rotate the corners explicitly to avoid cancellation on thin axes.
    for x in [b.min.x, b.max.x] {
        for y in [b.min.y, b.max.y] {
            for z in [b.min.z, b.max.z] {
                let v = rotate(tf.q, wide(Vec3::new(x, y, z)));
                out = out.union(crate::precision::outward(v, v));
            }
        }
    }
    if tf.q.x != 0. || tf.q.y != 0. || tf.q.z != 0. {
        let e = out.min.abs().max(out.max.abs());
        let pad = Vec3::splat(12. * f32::EPSILON * max_f32(e.x, max_f32(e.y, e.z)));
        out.min -= pad;
        out.max += pad;
    }
    Aabb3::from_f64_offset(out, wide(tf.p))
}
