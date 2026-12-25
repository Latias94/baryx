//! Runtime-only acceleration. V1 keeps the original SAH tree and compact IDs.
use super::{SurfaceTriangle, TriMesh3d};
use crate::precision::{Vector64, closest_segment, wide};
use alloc::{
    sync::{Arc, Weak},
    vec,
    vec::Vec,
};
use baryx_foundation::{
    bvh::{Bvh4Tree3d, CollisionFilter},
    math::{Aabb3, DVec3, Vec3, max_f64},
    simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4},
};

pub(super) const LEAF: u32 = 1 << 31;
pub(super) const EMPTY: u32 = u32::MAX;
// The V1 size guard permits fewer than 2^24 faces. This balanced tree
// has at most three pending siblings per level, including the leaf level.
pub(super) const STACK: usize = 40;
#[derive(Debug)]
#[repr(C, align(64))]
pub(super) struct Node {
    lo: [[u16; 4]; 3],
    hi: [[u16; 4]; 3],
    pub child: [u32; 4],
}
const _: () = assert!(size_of::<Node>() == 64);
#[derive(Debug, Default)]
#[repr(C, align(16))]
pub(super) struct Packet {
    pub v: [[[f32; 4]; 3]; 3],
    normal: [[f32; 4]; 3],
    pub ids: [u32; 4],
    angles: [[i8; 3]; 4],
    pub valid: u32,
}
const _: () = assert!(size_of::<Packet>() == 224);
pub(super) fn xyz(v: Vec3) -> [f32; 3] {
    [v.x, v.y, v.z]
}
impl Packet {
    pub fn vertices(&self, l: usize) -> [Vec3; 3] {
        self.v
            .each_ref()
            .map(|p| Vec3::new(p[0][l], p[1][l], p[2][l]))
    }
    pub(super) fn normal(&self, l: usize) -> Vec3 {
        Vec3::new(self.normal[0][l], self.normal[1][l], self.normal[2][l])
    }
    fn overlaps<S: Simd4>(&self, s: S, b: Aabb3, plane: bool) -> u32 {
        let mut keep = self.valid;
        let mut near = s.splat_f32(0.);
        let mut far = near;
        let mut scale = near;
        for k in 0..3 {
            let [a, v, c] = self.v.each_ref().map(|v| s.load_f32s(&v[k]));
            let low = s.splat_f32(xyz(b.min)[k]);
            let high = s.splat_f32(xyz(b.max)[k]);
            keep &= s.bitmask(s.mask_and(
                s.cmp_le(s.min(a, s.min(v, c)), high),
                s.cmp_ge(s.max(a, s.max(v, c)), low),
            ));
            if plane {
                // Project the padded query interval relative to vertex zero.
                let n = s.load_f32s(&self.normal[k]);
                let x = s.mul(n, s.sub(low, a));
                let y = s.mul(n, s.sub(high, a));
                near = s.add(near, s.min(x, y));
                far = s.add(far, s.max(x, y));
                scale = s.add(scale, s.max(s.abs(x), s.abs(y)));
            }
        }
        if plane {
            let eps = s.add(
                s.splat_f32(1e-20),
                s.mul(scale, s.splat_f32(32. * f32::EPSILON)),
            );
            keep &= !s.bitmask(s.mask_or(s.cmp_gt(near, eps), s.cmp_lt(far, s.neg(eps))));
        }
        keep
    }
}
#[derive(Debug)]
pub(super) struct Accel {
    pub nodes: Vec<Node>,
    pub packets: Vec<Packet>,
    base: [f32; 3],
    step: [f32; 3],
    // Runtime CSR vertex-fan index keyed by canonical spatial vertex ID for vertex Voronoi cones.
    canon: Vec<u32>,
    fan_offset: Vec<u32>,
    fan_tris: Vec<u32>,
}
impl Accel {
    pub fn build(
        tree: &Bvh4Tree3d,
        vertices: &[Vec3],
        indices: &[[u32; 3]],
        normals: &[Vec3],
        angles: &[[i8; 3]],
        canon: &[u32],
    ) -> Self {
        let root = tree.root_bounds();
        let base = xyz(root.min);
        let step = core::array::from_fn(|k| {
            let span = xyz(root.max)[k] as f64 - base[k] as f64;
            if span == 0. {
                0.
            } else {
                ((span / 65534.) as f32).next_up()
            }
        });
        let n = indices.len().div_ceil(4);
        let mut counts = vec![0u32; vertices.len()];
        for &tri in indices {
            for &v in &tri {
                counts[canon[v as usize] as usize] += 1;
            }
        }
        let mut fan_offset = Vec::with_capacity(vertices.len() + 1);
        let mut total = 0u32;
        for &c in &counts {
            fan_offset.push(total);
            total += c;
        }
        fan_offset.push(total);
        let mut cursor = fan_offset.clone();
        let mut fan_tris = vec![0u32; total as usize];
        for (tri_idx, &tri) in indices.iter().enumerate() {
            for &v in &tri {
                let cv = canon[v as usize] as usize;
                fan_tris[cursor[cv] as usize] = tri_idx as u32;
                cursor[cv] += 1;
            }
        }
        let mut out = Self {
            base,
            step,
            nodes: Vec::with_capacity(n / 3 + 12),
            packets: Vec::with_capacity(n),
            canon: canon.to_vec(),
            fan_offset,
            fan_tris,
        };
        // Both cached and uncached visits are subsequences of this legacy order.
        let mut level = Vec::with_capacity(n);
        let mut count = 0;
        tree.query_aabb_with(root, CollisionFilter::ALL, SimdMode::Scalar4, |id| {
            let l = count % 4;
            let i = id as usize;
            if l == 0 {
                level.push((LEAF | (count / 4) as u32, Aabb3::EMPTY));
                out.packets.push(Packet::default());
            }
            let packet = &mut out.packets[count / 4];
            let bounds = &mut level[count / 4].1;
            for (v, index) in packet.v.iter_mut().zip(indices[i]) {
                let p = vertices[index as usize];
                *bounds = bounds.union(Aabb3::new(p, p));
                for (dst, x) in v.iter_mut().zip(xyz(p)) {
                    dst[l] = x;
                }
            }
            for (dst, x) in packet.normal.iter_mut().zip(xyz(normals[i])) {
                dst[l] = x;
            }
            packet.ids[l] = id;
            packet.angles[l] = angles[i];
            packet.valid |= 1 << l;
            count += 1;
        });
        loop {
            let mut next = Vec::with_capacity(level.len().div_ceil(4));
            for children in level.chunks(4) {
                let mut node = Node {
                    lo: [[0; 4]; 3],
                    hi: [[0; 4]; 3],
                    child: [EMPTY; 4],
                };
                let mut bounds = Aabb3::EMPTY;
                for (l, &(id, b)) in children.iter().enumerate() {
                    bounds = bounds.union(b);
                    node.child[l] = id;
                    for k in 0..3 {
                        node.lo[k][l] = out.encode(k, xyz(b.min)[k], false);
                        node.hi[k][l] = out.encode(k, xyz(b.max)[k], true);
                    }
                }
                next.push((out.nodes.len() as u32, bounds));
                out.nodes.push(node);
            }
            if next.len() <= 1 {
                break;
            }
            level = next;
        }
        out
    }
    fn encode(&self, k: usize, x: f32, upper: bool) -> u16 {
        let (base, step) = (self.base[k], self.step[k]);
        if step == 0. {
            return 0;
        }
        let mut q = ((x as f64 - base as f64) / step as f64) as u16;
        // Check the actual two rounded operations used by the SIMD decoder,
        // including cancellation near zero and axes with large offsets.
        let decode = |q: u16| base + step * f32::from(q);
        if upper {
            while q < u16::MAX && decode(q) < x {
                q += 1;
            }
        } else {
            while q > 0 && decode(q) > x {
                q -= 1;
            }
        }
        q
    }
    #[inline]
    pub fn slab<S: Simd4>(&self, s: S, node: &Node, k: usize) -> (S::F32s, S::F32s) {
        let decode = |q: [u16; 4]| {
            let v = s.load_f32s(&q.map(f32::from));
            s.add(
                s.splat_f32(self.base[k]),
                s.mul(s.splat_f32(self.step[k]), v),
            )
        };
        (decode(node.lo[k]), decode(node.hi[k]))
    }
    pub fn is_in_vertex_cone(
        &self,
        mesh: &TriMesh3d,
        compacted_tri: u32,
        corner: usize,
        outward_normal: Vec3,
        backside: bool,
    ) -> bool {
        const TOL: f32 = 0.0175;
        const TOL_SQ: f32 = TOL * TOL;
        let Some(tri_ids) = mesh.indices.get(compacted_tri as usize) else {
            return true;
        };
        let cv = self.canon[tri_ids[corner] as usize] as usize;
        let start = self.fan_offset[cv] as usize;
        let end = self.fan_offset[cv + 1] as usize;
        for &fan_tri in &self.fan_tris[start..end] {
            let fan_idx = fan_tri as usize;
            let f_ids = mesh.indices[fan_idx];
            let Some(k) = (0..3).find(|&c| self.canon[f_ids[c] as usize] as usize == cv) else {
                continue;
            };
            let v_center = mesh.vertices[f_ids[k] as usize];
            let v_next = mesh.vertices[f_ids[(k + 1) % 3] as usize];
            let v_prev = mesh.vertices[f_ids[(k + 2) % 3] as usize];
            for e_vec in [v_next - v_center, v_prev - v_center] {
                let lean = outward_normal.dot(e_vec);
                if lean > 0.0 && lean * lean > TOL_SQ * e_vec.length_squared() {
                    return false;
                }
            }
            let fan_n = if backside {
                -mesh.normals[fan_idx]
            } else {
                mesh.normals[fan_idx]
            };
            let prev_edge = (k + 2) % 3;
            if (mesh.edge_angles[fan_idx][k] == 0 || mesh.edge_angles[fan_idx][prev_edge] == 0)
                && outward_normal.dot(fan_n) < -TOL
            {
                return false;
            }
        }
        true
    }
    fn visit<S: Simd4>(&self, s: S, b: Aabb3, mut visit: impl FnMut(u32)) {
        let mut stack = [0; STACK];
        stack[0] = (self.nodes.len() - 1) as u32;
        let mut len = 1;
        while len != 0 {
            len -= 1;
            let id = stack[len];
            if id & LEAF != 0 {
                visit(id & !LEAF);
                continue;
            }
            let node = &self.nodes[id as usize];
            let mut mask = 15;
            for k in 0..3 {
                let (lo, hi) = self.slab(s, node, k);
                mask &= s.bitmask(s.mask_and(
                    s.cmp_le(lo, s.splat_f32(xyz(b.max)[k])),
                    s.cmp_ge(hi, s.splat_f32(xyz(b.min)[k])),
                ));
            }
            for l in (0..4).rev() {
                if mask & (1 << l) != 0 && node.child[l] != EMPTY {
                    stack[len] = node.child[l];
                    len += 1;
                }
            }
        }
    }
}

/// Fixed-size packet hints for one moving shape against a mesh.
/// Replacing the mesh or exceeding capacity always triggers a fresh traversal.
#[derive(Default)]
pub struct MeshCandidateCache3d {
    asset: Weak<Accel>,
    bounds: Aabb3,
    packets: [u32; 16],
    len: usize,
}
struct Query<'a, F> {
    mesh: &'a TriMesh3d,
    b: Aabb3,
    plane: bool,
    cache: Option<&'a mut MeshCandidateCache3d>,
    emit: F,
}
impl<F: FnMut(SurfaceTriangle)> Simd4Dispatch for Query<'_, F> {
    type Output = ();
    fn call<S: Simd4>(self, s: S) {
        let Self {
            mesh,
            b,
            plane,
            cache,
            mut emit,
        } = self;
        let tree = &mesh.accel;
        let mut packet = |id: u32| {
            let p = &tree.packets[id as usize];
            let mut mask = p.overlaps(s, b, plane);
            while mask != 0 {
                let l = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                emit(SurfaceTriangle {
                    vertices: p.vertices(l),
                    normal: p.normal(l),
                    angles: p.angles[l],
                    id: mesh.originals[p.ids[l] as usize],
                    tri_idx: p.ids[l],
                });
            }
        };
        let Some(cache) = cache else {
            return tree.visit(s, b, packet);
        };
        // Weak keeps the allocation identity unique without pinning mesh data.
        if cache.asset.as_ptr() == Arc::as_ptr(tree) && cache.bounds.union(b) == cache.bounds {
            for &id in &cache.packets[..cache.len] {
                packet(id);
            }
            return;
        }
        let pad = Vec3::splat(0.05);
        cache.bounds = Aabb3::new(b.min - pad, b.max + pad);
        cache.len = 0;
        tree.visit(s, cache.bounds, |id| {
            if let Some(slot) = cache.packets.get_mut(cache.len) {
                *slot = id;
            }
            cache.len += 1;
            packet(id);
        });
        cache.asset = if cache.len <= cache.packets.len() {
            Arc::downgrade(tree)
        } else {
            Weak::new()
        };
    }
}
struct ProjectQuery<'a> {
    mesh: &'a TriMesh3d,
    p: DVec3,
    max_dist_sq: f64,
}
impl Simd4Dispatch for ProjectQuery<'_> {
    type Output = Option<(f64, DVec3, Vec3, u32)>;
    fn call<S: Simd4>(self, s: S) -> Self::Output {
        let tree = &self.mesh.accel;
        if tree.nodes.is_empty() {
            return None;
        }
        let p = self.p;
        let p_arr = [p.x, p.y, p.z];
        let mut best_d2 = self.max_dist_sq;
        let mut best_q = p;
        let mut best_n = Vec3::Y;
        let mut best_id = u32::MAX;
        let mut found = false;

        let mut stack = [(0.0_f64, 0u32); STACK];
        stack[0] = (0.0, (tree.nodes.len() - 1) as u32);
        let mut len = 1usize;

        while len != 0 {
            len -= 1;
            let (node_d2, id) = stack[len];
            if node_d2 > best_d2 {
                continue;
            }
            if id & LEAF != 0 {
                let packet = &tree.packets[(id & !LEAF) as usize];
                let mut mask = packet.valid;
                while mask != 0 {
                    let l = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let verts = packet.vertices(l);
                    let [a, b, c] = verts.map(wide);
                    // Tight per-triangle AABB lower bound before exact Voronoi projection.
                    let bmin = [
                        baryx_foundation::math::min_f64(
                            a.x,
                            baryx_foundation::math::min_f64(b.x, c.x),
                        ),
                        baryx_foundation::math::min_f64(
                            a.y,
                            baryx_foundation::math::min_f64(b.y, c.y),
                        ),
                        baryx_foundation::math::min_f64(
                            a.z,
                            baryx_foundation::math::min_f64(b.z, c.z),
                        ),
                    ];
                    let bmax = [
                        max_f64(a.x, max_f64(b.x, c.x)),
                        max_f64(a.y, max_f64(b.y, c.y)),
                        max_f64(a.z, max_f64(b.z, c.z)),
                    ];
                    let mut box_d2 = 0.0;
                    for k in 0..3 {
                        let d = max_f64(0.0, max_f64(bmin[k] - p_arr[k], p_arr[k] - bmax[k]));
                        box_d2 += d * d;
                    }
                    if box_d2 > best_d2 {
                        continue;
                    }
                    let orig_id = self.mesh.originals[packet.ids[l] as usize];
                    let face_n = packet.normal(l);
                    let edges = [(a, b), (b, c), (c, a)];
                    let area_n = crate::trimesh::area_vector(verts);
                    let mut test = |q: DVec3| {
                        let delta = p.sub(q);
                        let d = delta.norm2();
                        if d <= best_d2 && (!found || (d, orig_id) < (best_d2, best_id)) {
                            best_d2 = d;
                            best_q = q;
                            best_n = if d == 0.0 { face_n } else { delta.unit() };
                            best_id = orig_id;
                            found = true;
                        }
                    };
                    if area_n.norm2() > 0.0
                        && edges
                            .iter()
                            .all(|&(u, v)| v.sub(u).cross(p.sub(u)).dot(area_n) >= 0.0)
                    {
                        test(p.sub(area_n.scale(p.sub(a).dot(area_n) / area_n.norm2())));
                    } else {
                        for (u, v) in edges {
                            test(closest_segment(u, v, p));
                        }
                    }
                }
            } else {
                let node = &tree.nodes[id as usize];
                let mut child_d2 = [0.0_f64; 4];
                let mut lo_arr = [[0.0_f32; 4]; 3];
                let mut hi_arr = [[0.0_f32; 4]; 3];
                for k in 0..3 {
                    let (lo, hi) = tree.slab(s, node, k);
                    s.store_f32s(lo, &mut lo_arr[k]);
                    s.store_f32s(hi, &mut hi_arr[k]);
                }
                let base = len;
                for l in 0..4 {
                    if node.child[l] == EMPTY {
                        continue;
                    }
                    let mut d2 = 0.0;
                    for k in 0..3 {
                        let d = max_f64(
                            0.0,
                            max_f64(
                                lo_arr[k][l] as f64 - p_arr[k],
                                p_arr[k] - hi_arr[k][l] as f64,
                            ),
                        );
                        d2 += d * d;
                    }
                    child_d2[l] = d2;
                    if d2 <= best_d2 {
                        // Insertion sort farthest-first so nearest child sits on top of the stack.
                        let mut pos = len;
                        while pos > base && stack[pos - 1].0 < d2 {
                            stack[pos] = stack[pos - 1];
                            pos -= 1;
                        }
                        stack[pos] = (d2, node.child[l]);
                        len += 1;
                    }
                }
                let _ = child_d2;
            }
        }
        found.then_some((best_d2, best_q, best_n, best_id))
    }
}
struct SoftBodyVertexQuery<'a> {
    mesh: &'a TriMesh3d,
    p: DVec3,
    vertex_radius: f32,
    triangle_thickness: f32,
    visited_leaves: &'a mut usize,
}
impl Simd4Dispatch for SoftBodyVertexQuery<'_> {
    type Output = Option<crate::SoftBodyVertexHit3d>;
    fn call<S: Simd4>(self, s: S) -> Self::Output {
        let tree = &self.mesh.accel;
        if tree.nodes.is_empty() {
            return None;
        }
        let p = self.p;
        let p_arr = [p.x, p.y, p.z];
        let mut acc = crate::softbody::SoftBodyTriAccumulator::new(
            self.vertex_radius,
            self.triangle_thickness,
            self.mesh.back_face_mode(),
        );
        let mut stack = [(0.0_f64, 0u32); 64];
        stack[0] = (0.0, (tree.nodes.len() - 1) as u32);
        let mut len = 1usize;

        while len != 0 {
            len -= 1;
            let (node_d2, id) = stack[len];
            if node_d2 > acc.best_d2 {
                continue;
            }
            if id & LEAF != 0 {
                *self.visited_leaves += 1;
                let packet = &tree.packets[(id & !LEAF) as usize];
                let mut mask = packet.valid;
                while mask != 0 {
                    let l = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let face = SurfaceTriangle {
                        vertices: packet.vertices(l),
                        normal: packet.normal(l),
                        angles: packet.angles[l],
                        id: self.mesh.originals[packet.ids[l] as usize],
                        tri_idx: packet.ids[l],
                    };
                    acc.test_triangle(p, face);
                }
            } else {
                let node = &tree.nodes[id as usize];
                let mut lo_arr = [[0.0_f32; 4]; 3];
                let mut hi_arr = [[0.0_f32; 4]; 3];
                for k in 0..3 {
                    let (lo, hi) = tree.slab(s, node, k);
                    s.store_f32s(lo, &mut lo_arr[k]);
                    s.store_f32s(hi, &mut hi_arr[k]);
                }
                let base = len;
                for l in 0..4 {
                    if node.child[l] == EMPTY {
                        continue;
                    }
                    let mut d2 = 0.0;
                    for k in 0..3 {
                        let d = max_f64(
                            0.0,
                            max_f64(
                                lo_arr[k][l] as f64 - p_arr[k],
                                p_arr[k] - hi_arr[k][l] as f64,
                            ),
                        );
                        d2 += d * d;
                    }
                    if d2 <= acc.best_d2 && len < stack.len() {
                        let mut pos = len;
                        while pos > base && stack[pos - 1].0 < d2 {
                            stack[pos] = stack[pos - 1];
                            pos -= 1;
                        }
                        stack[pos] = (d2, node.child[l]);
                        len += 1;
                    }
                }
            }
        }
        acc.finish(p)
    }
}
impl TriMesh3d {
    pub(crate) fn visit_packets(
        &self,
        b: Aabb3,
        mode: SimdMode,
        plane: bool,
        cache: Option<&mut MeshCandidateCache3d>,
        emit: impl FnMut(SurfaceTriangle),
    ) {
        dispatch_simd4(
            mode,
            Query {
                mesh: self,
                b,
                plane,
                cache,
                emit,
            },
        );
    }
    /// Best-first QBVH point projection bounded by `max_dist_sq`, zero allocations.
    pub(crate) fn project_point_bounded(
        &self,
        p: DVec3,
        max_dist_sq: f64,
        mode: SimdMode,
    ) -> Option<(f64, DVec3, Vec3, u32)> {
        dispatch_simd4(
            mode,
            ProjectQuery {
                mesh: self,
                p,
                max_dist_sq,
            },
        )
    }
    /// Distance-pruned best-first QBVH soft-body vertex collision with single-sided triangle
    /// thickness, zero allocations, and leaf-visit counter for pruning verification.
    pub(crate) fn collide_softbody_vertex_counted(
        &self,
        p: DVec3,
        vertex_radius: f32,
        triangle_thickness: f32,
        mode: SimdMode,
        visited_leaves: &mut usize,
    ) -> Option<crate::SoftBodyVertexHit3d> {
        dispatch_simd4(
            mode,
            SoftBodyVertexQuery {
                mesh: self,
                p,
                vertex_radius,
                triangle_thickness,
                visited_leaves,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    #[test]
    fn packed_visits_are_legacy_subsequences_even_on_flat_and_extreme_axes() {
        for scale in [1e-14, 1., 1e16, 1e32] {
            let mut vertices = vec![];
            let mut indices = vec![];
            for i in 0..77 {
                let p = Vec3::new((i % 11) as f32 - 5., 0., (i / 11) as f32) * scale;
                let j = vertices.len() as u32;
                vertices.extend([p, p + Vec3::X * scale, p + Vec3::Z * scale]);
                indices.push([j, j + 2, j + 1]);
            }
            let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
            let mut cache = MeshCandidateCache3d::default();
            for i in 0..129 {
                let p = Vec3::new((i % 13) as f32 - 6., 0., (i / 13) as f32) * scale;
                let r = Vec3::splat((i % 3) as f32 * scale);
                let bounds = Aabb3::new(p - r, p + r);
                let mut expected = vec![];
                mesh.bvh()
                    .query_aabb_with(bounds, CollisionFilter::ALL, SimdMode::Scalar4, |id| {
                        expected.push(id)
                    });
                for mode in [SimdMode::Auto, SimdMode::Scalar4, SimdMode::Wide4] {
                    let mut actual = vec![];
                    mesh.visit_packets(bounds, mode, false, Some(&mut cache), |f| {
                        actual.push(f.id)
                    });
                    assert_eq!(expected, actual, "{bounds:?} {mode:?}");
                }
            }
        }
    }
}
