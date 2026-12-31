//! Four-lane triangle packets and a single postorder, quantized SAH BVH4.
use super::{SurfaceTriangle, TriMesh3d};
use alloc::{
    sync::{Arc, Weak},
    vec::Vec,
};
use baryx_foundation::{
    math::{Aabb3, DVec3, Vec3, max_f64},
    simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4},
};

pub(crate) const LEAF: u32 = 1 << 31;
pub(crate) const EMPTY: u32 = u32::MAX;
// After twelve SAH levels the splitter switches to balanced quarters.
pub(crate) const MAX_DEPTH: usize = 32;
pub(super) const STACK: usize = 1 + MAX_DEPTH * 3;
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C, align(64))]
pub(crate) struct Node {
    // Low XYZ followed by high XYZ, in cooked wire order.
    pub(crate) planes: [[[u16; 4]; 3]; 2],
    pub child: [u32; 4],
}
const _: () = assert!(size_of::<Node>() == 64);
#[derive(Debug, Default)]
#[repr(C, align(16))]
pub(crate) struct Packet {
    pub v: [[[f32; 4]; 3]; 3],
    pub ids: [u32; 4],
    pub valid: u32,
    angles: [[i8; 3]; 4],
    pub(crate) normal: [[f32; 4]; 3],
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
    #[inline(always)]
    fn overlaps<S: Simd4>(&self, s: S, b: Aabb3, plane: bool) -> u32 {
        let mut keep = self.valid;
        let mut near = s.splat_f32(0.);
        let mut far = near;
        let mut scale = near;
        let mut edge1 = near;
        let mut edge2 = near;
        // Reject disjoint packet lanes before any plane projections.
        for k in 0..3 {
            let [a, v, c] = self.v.each_ref().map(|v| s.load_f32s(&v[k]));
            let low = s.splat_f32(xyz(b.min)[k]);
            let high = s.splat_f32(xyz(b.max)[k]);
            keep &= s.bitmask(s.mask_and(
                s.cmp_le(s.min(a, s.min(v, c)), high),
                s.cmp_ge(s.max(a, s.max(v, c)), low),
            ));
            if keep == 0 {
                return 0;
            }
        }
        if plane {
            for k in 0..3 {
                let [a, v, c] = self.v.each_ref().map(|v| s.load_f32s(&v[k]));
                let low = s.splat_f32(xyz(b.min)[k]);
                let high = s.splat_f32(xyz(b.max)[k]);
                // Project the padded query interval relative to vertex zero.
                let n = s.load_f32s(&self.normal[k]);
                let x = s.mul(n, s.sub(low, a));
                let y = s.mul(n, s.sub(high, a));
                near = s.add(near, s.min(x, y));
                far = s.add(far, s.max(x, y));
                // Rounded normals need not make both edge projections exactly zero.
                // Enclose all three vertices, even on long, thin triangles.
                let u = s.mul(n, s.sub(v, a));
                let w = s.mul(n, s.sub(c, a));
                edge1 = s.add(edge1, u);
                edge2 = s.add(edge2, w);
                scale = s.add(
                    scale,
                    s.max(s.max(s.abs(x), s.abs(y)), s.max(s.abs(u), s.abs(w))),
                );
            }
            let eps = s.add(
                s.splat_f32(1e-20),
                s.mul(scale, s.splat_f32(32. * f32::EPSILON)),
            );
            let zero = s.splat_f32(0.);
            let lo = s.sub(s.min(zero, s.min(edge1, edge2)), eps);
            let hi = s.add(s.max(zero, s.max(edge1, edge2)), eps);
            keep &= !s.bitmask(s.mask_or(s.cmp_gt(near, hi), s.cmp_lt(far, lo)));
        }
        keep
    }
}
mod axial;

#[derive(Debug)]
pub(crate) struct Accel {
    pub nodes: Vec<Node>,
    pub packets: Vec<Packet>,
    base: [f32; 3],
    step: [f64; 3],
    pub(super) inverse: [f32; 3],
    axial: Option<axial::Table>,
    restored_edges: usize,
    pub(crate) bounds: Aabb3,
    pub(crate) fans: VertexFans,
}

/// Real and halo corners share one CSR index. Face numbers after the real
/// prefix refer to non-colliding ghosts and never enter the BVH.
#[derive(Debug)]
pub(crate) struct VertexFans {
    pub(crate) canon: Vec<u32>,
    pub(crate) offsets: Vec<u32>,
    pub(crate) corners: Vec<u32>,
    pub(crate) adjacent: Vec<[u32; 3]>,
    pub(crate) ghost_normals: Vec<Vec3>,
}
impl VertexFans {
    pub fn build(
        indices: &[[u32; 3]],
        canon: Vec<u32>,
        ghosts: &[[Option<u32>; 3]],
        adjacent: Vec<[u32; 3]>,
        ghost_normals: Vec<Vec3>,
    ) -> Result<Self, baryx_foundation::PhysicsError> {
        let mut offsets = super::reserved(canon.len() + 1)?;
        offsets.resize(canon.len() + 1, 0u32);
        let faces = || {
            indices
                .iter()
                .map(|tri| tri.map(|v| Some(canon[v as usize])))
                .chain(ghosts.iter().copied())
        };
        for v in faces().flatten().flatten() {
            offsets[v as usize + 1] += 1;
        }
        for i in 0..canon.len() {
            offsets[i + 1] += offsets[i];
        }
        let mut cursor = super::reserved(offsets.len())?;
        cursor.extend_from_slice(&offsets);
        let mut corners = super::reserved(offsets[canon.len()] as usize)?;
        corners.resize(offsets[canon.len()] as usize, 0);
        for (i, v) in faces().flatten().enumerate() {
            if let Some(cv) = v {
                let slot = &mut cursor[cv as usize];
                corners[*slot as usize] = i as u32;
                *slot += 1;
            }
        }
        Ok(Self {
            canon,
            offsets,
            corners,
            adjacent,
            ghost_normals,
        })
    }
}
type Face = (u32, Aabb3);
fn union(faces: &[Face]) -> Aabb3 {
    faces.iter().fold(Aabb3::EMPTY, |b, f| b.union(f.1))
}

// Split in place. Strict comparisons give axis/bin ties a stable order.
fn split(faces: &mut [Face], depth: usize) -> usize {
    let half = faces.len() / 2;
    if depth >= 12 || faces.len() <= 4 {
        return half;
    }
    let bounds = union(faces);
    let area = |b: Aabb3| {
        let d = crate::precision::wide(b.max) - crate::precision::wide(b.min);
        d.x * d.y + d.y * d.z + d.z * d.x
    };
    let bin = |f: &Face, k: usize| {
        let min = xyz(bounds.min)[k] as f64;
        let span = xyz(bounds.max)[k] as f64 - min;
        let center = (xyz(f.1.min)[k] as f64 + xyz(f.1.max)[k] as f64) * 0.5;
        (((center - min) * 8. / span) as usize).min(7)
    };
    let mut best = (f64::INFINITY, 0, 0);
    for k in 0..3 {
        if xyz(bounds.min)[k] == xyz(bounds.max)[k] {
            continue;
        }
        let mut bins = [(0usize, Aabb3::EMPTY); 8];
        for f in faces.iter() {
            let b = &mut bins[bin(f, k)];
            b.0 += 1;
            b.1 = b.1.union(f.1);
        }
        let mut right = [Aabb3::EMPTY; 8];
        for i in (1..8).rev() {
            right[i] = bins[i]
                .1
                .union(if i == 7 { Aabb3::EMPTY } else { right[i + 1] });
        }
        let (mut n, mut left) = (0, Aabb3::EMPTY);
        for i in 0..7 {
            n += bins[i].0;
            left = left.union(bins[i].1);
            if n == 0 || n == faces.len() {
                continue;
            }
            let cost = area(left) * n as f64 + area(right[i + 1]) * (faces.len() - n) as f64;
            if cost < best.0 {
                best = (cost, k, i);
            }
        }
    }
    if !best.0.is_finite() {
        return half;
    }
    let mut mid = 0;
    for i in 0..faces.len() {
        if bin(&faces[i], best.1) <= best.2 {
            faces.swap(i, mid);
            mid += 1;
        }
    }
    mid
}

pub(crate) struct Geometry<'a> {
    pub vertices: &'a [Vec3],
    pub indices: &'a [[u32; 3]],
    pub normals: &'a [Vec3],
    pub angles: &'a [[i8; 3]],
}
impl Packet {
    pub(crate) fn insert(&mut self, l: usize, id: u32, g: &Geometry<'_>) -> Aabb3 {
        let i = id as usize;
        let mut bounds = Aabb3::EMPTY;
        for (v, index) in self.v.iter_mut().zip(g.indices[i]) {
            let p = g.vertices[index as usize];
            bounds = bounds.union(Aabb3::new(p, p));
            for (dst, x) in v.iter_mut().zip(xyz(p)) {
                dst[l] = x;
            }
        }
        for (dst, x) in self.normal.iter_mut().zip(xyz(g.normals[i])) {
            dst[l] = x;
        }
        self.ids[l] = id;
        self.angles[l] = g.angles[i];
        self.valid |= 1 << l;
        bounds
    }
}
impl Node {
    pub(crate) const EMPTY_NODE: Self = Self {
        planes: [[[0; 4]; 3]; 2],
        child: [EMPTY; 4],
    };
}
const WIDE_STEP: f64 = f32::MAX as f64 / 65536.;

/// Inverse of the monotone two-rounding `u16` decoder `base + step * f32::from(q)`,
/// handling quantization plateaus cleanly.
///
/// For any quantized interval `[lo, hi]`, `decode(lo) <= x <= decode(hi)` iff
/// `lo <= last_le && hi >= first_ge`.
#[derive(Clone, Copy)]
pub(super) struct Threshold {
    pub(super) last_le: u16,
    pub(super) first_ge: u16,
}

// The reciprocal only seeds a guess. Validate it against both decoded
// neighbors, falling back to exact monotone search even for plateaus.
impl Threshold {
    #[inline]
    pub(super) fn new(base: f32, step: f32, inverse: f32, x: f32) -> Option<Self> {
        let decode = |q: u16| base + step * f32::from(q);
        if !(x >= base && x <= decode(u16::MAX)) {
            return None;
        }
        if step == 0. {
            return Some(Self {
                last_le: u16::MAX,
                first_ge: 0,
            });
        }
        let q = ((x - base) * inverse) as u16;
        if q < u16::MAX && decode(q) < x && x < decode(q + 1) {
            return Some(Self {
                last_le: q,
                first_ge: q + 1,
            });
        }
        let mut first = 0u16;
        let mut last = 0u16;
        for bit in (0..16).rev() {
            let inc = 1 << bit;
            if decode((first | inc) - 1) < x {
                first |= inc;
            }
            if decode(last | inc) <= x {
                last |= inc;
            }
        }
        Some(Self {
            last_le: last,
            first_ge: first,
        })
    }

    #[inline]
    pub(super) fn first_ge(base: f32, step: f32, inverse: f32, x: f32) -> u16 {
        debug_assert!(step > 0.0);
        let decode = |q: u16| base + step * f32::from(q);
        let q = ((x - base) * inverse) as u16;
        if q < u16::MAX && decode(q) < x && x <= decode(q + 1) {
            return q + 1;
        }
        if q > 0 && decode(q - 1) < x && x <= decode(q) {
            return q;
        }
        let mut first = 0u16;
        for bit in (0..16).rev() {
            let inc = 1 << bit;
            if decode((first | inc) - 1) < x {
                first |= inc;
            }
        }
        first
    }

    #[inline]
    pub(super) fn last_le(base: f32, step: f32, inverse: f32, x: f32) -> u16 {
        debug_assert!(step > 0.0);
        let decode = |q: u16| base + step * f32::from(q);
        let q = ((x - base) * inverse) as u16;
        if q < u16::MAX && decode(q) <= x && x < decode(q + 1) {
            return q;
        }
        if q > 0 && decode(q - 1) <= x && x < decode(q) {
            return q - 1;
        }
        let mut last = 0u16;
        for bit in (0..16).rev() {
            let inc = 1 << bit;
            if decode(last | inc) <= x {
                last |= inc;
            }
        }
        last
    }
}

/// Converts a closed `f32` interval `[x_lo, x_hi]` into `(min_q, max_q)` such that a quantized
/// box `[lo, hi]` overlaps `[x_lo, x_hi]` iff `lo <= max_q && hi >= min_q`.
/// Returns `None` iff `[x_lo, x_hi]` is empty, non-finite/NaN, or outside `[base, decode(u16::MAX)]`.
#[inline]
pub(super) fn quantize_interval(
    base: f32,
    step: f32,
    inverse: f32,
    x_lo: f32,
    x_hi: f32,
) -> Option<(u16, u16)> {
    let top = base + step * f32::from(u16::MAX);
    if !(x_lo <= x_hi && x_hi >= base && x_lo <= top) {
        return None;
    }
    if step == 0. {
        return Some((0, u16::MAX));
    }
    if x_lo == x_hi {
        let t = Threshold::new(base, step, inverse, x_lo)?;
        return Some((t.first_ge, t.last_le));
    }
    let min_q = if x_lo <= base {
        0
    } else {
        Threshold::first_ge(base, step, inverse, x_lo)
    };
    let max_q = if x_hi >= top {
        u16::MAX
    } else {
        Threshold::last_le(base, step, inverse, x_hi)
    };
    Some((min_q, max_q))
}

#[inline]
fn quantize_aabb(
    base: [f32; 3],
    step: [f32; 3],
    inverse: [f32; 3],
    b: Aabb3,
) -> Option<([u16; 3], [u16; 3])> {
    let lo = xyz(b.min);
    let hi = xyz(b.max);
    let (min0, max0) = quantize_interval(base[0], step[0], inverse[0], lo[0], hi[0])?;
    let (min1, max1) = quantize_interval(base[1], step[1], inverse[1], lo[1], hi[1])?;
    let (min2, max2) = quantize_interval(base[2], step[2], inverse[2], lo[2], hi[2])?;
    Some(([min0, min1, min2], [max0, max1, max2]))
}

impl Accel {
    pub fn build(
        faces: &mut [Face],
        vertices: &[Vec3],
        indices: &[[u32; 3]],
        normals: &[Vec3],
        angles: &[[i8; 3]],
        fans: VertexFans,
    ) -> Self {
        let mut tree = Self::new(union(faces), fans);
        tree.build_node(
            faces,
            0,
            &Geometry {
                vertices,
                indices,
                normals,
                angles,
            },
        );
        tree.pack_top_levels();
        if let Some(root) = tree.nodes.last() {
            tree.axial = axial::Table::build(&tree, root);
        }
        tree
    }
    /// Packs the top 5 levels (`0..=4`, up to 341 nodes = ~21.8 KB) contiguously at the tail
    /// of `self.nodes` in reverse-BFS order, preserving strict postorder (`child < parent`),
    /// root at `nodes.len() - 1`, and untouched `Node::EMPTY_NODE` lanes.
    fn pack_top_levels(&mut self) {
        const TOP_MAX_DEPTH: usize = 4;
        let n = self.nodes.len();
        if n <= 2 {
            return;
        }
        let root = (n - 1) as u32;
        let mut top_bfs: Vec<u32> = Vec::with_capacity(n.min(341));
        let mut is_top = alloc::vec![false; n];
        top_bfs.push(root);
        is_top[root as usize] = true;
        let mut level_start = 0usize;
        for _ in 0..TOP_MAX_DEPTH {
            let level_end = top_bfs.len();
            if level_start == level_end {
                break;
            }
            for cursor in level_start..level_end {
                let node = &self.nodes[top_bfs[cursor] as usize];
                for child in node.child {
                    if child != EMPTY && (child & LEAF) == 0 {
                        debug_assert!(!is_top[child as usize]);
                        is_top[child as usize] = true;
                        top_bfs.push(child);
                    }
                }
            }
            level_start = level_end;
        }
        let mut remap = alloc::vec![0u32; n];
        let mut new_nodes: Vec<Node> = Vec::with_capacity(n);
        for (old_idx, &top) in is_top.iter().enumerate() {
            if !top {
                remap[old_idx] = new_nodes.len() as u32;
                new_nodes.push(self.nodes[old_idx]);
            }
        }
        for &old_id in top_bfs.iter().rev() {
            let old_idx = old_id as usize;
            remap[old_idx] = new_nodes.len() as u32;
            new_nodes.push(self.nodes[old_idx]);
        }
        debug_assert_eq!(new_nodes.len(), n);
        debug_assert_eq!(remap[root as usize] as usize, n - 1);
        for (parent_idx, node) in new_nodes.iter_mut().enumerate() {
            for child in &mut node.child {
                if *child != EMPTY && (*child & LEAF) == 0 {
                    let mapped = remap[*child as usize];
                    debug_assert!((mapped as usize) < parent_idx);
                    *child = mapped;
                }
            }
        }
        self.nodes = new_nodes;
    }
    pub(crate) fn new(root: Aabb3, fans: VertexFans) -> Self {
        let base = xyz(root.min);
        let step = core::array::from_fn(|k| {
            let span = xyz(root.max)[k] as f64 - base[k] as f64;
            if span == 0. {
                0.
            } else {
                let step = span / 65534.;
                // Keep the two SIMD operations for ordinary spans. Near the
                // f32 limit the product can overflow before adding the base.
                if step > WIDE_STEP {
                    step
                } else {
                    f64::from((step as f32).next_up())
                }
            }
        });
        Self {
            bounds: root,
            inverse: step.map(|x| if x == 0. { 0. } else { 1. / x as f32 }),
            axial: None,
            restored_edges: 0,
            base,
            step,
            nodes: Vec::new(),
            packets: Vec::new(),
            fans,
        }
    }
    fn build_node(&mut self, faces: &mut [Face], depth: usize, g: &Geometry<'_>) -> u32 {
        let mut node = Node::EMPTY_NODE;
        let mut ends = [faces.len(); 4];
        if faces.len() > 4 {
            let mid = split(faces, depth);
            ends[1] = mid;
            ends[0] = if mid > 4 {
                split(&mut faces[..mid], depth)
            } else {
                mid
            };
            if faces.len() - mid > 4 {
                ends[2] = mid + split(&mut faces[mid..], depth);
            }
        }
        let mut start = 0;
        let mut lane = 0;
        for end in ends {
            if end == start {
                continue;
            }
            let group = &mut faces[start..end];
            let child = if group.len() <= 4 {
                let mut p = Packet::default();
                for (l, f) in group.iter().enumerate() {
                    p.insert(l, f.0, g);
                }
                let id = LEAF | self.packets.len() as u32;
                self.packets.push(p);
                id
            } else {
                self.build_node(group, depth + 1, g)
            };
            self.encode_lane(&mut node, lane, child, union(group));
            start = end;
            lane += 1;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(node);
        id
    }
    // Cooked validation reconstructs each lane in postorder, with all packets
    // already present. Every child is consumed exactly once, so the last
    // lane of the root consumes the last outstanding subtree. Build from the
    // reconstructed root before the decoder appends it to the node array.
    pub(crate) fn set_lane(&mut self, node: &mut Node, l: usize, id: u32, b: Aabb3) {
        self.encode_lane(node, l, id, b);
        self.restored_edges += 1;
        if self.restored_edges == self.packets.len() + self.nodes.len() {
            self.axial = axial::Table::build(self, node);
        }
    }
    fn encode_lane(&self, node: &mut Node, l: usize, id: u32, b: Aabb3) {
        node.child[l] = id;
        for k in 0..3 {
            node.planes[0][k][l] = self.encode(k, xyz(b.min)[k], false);
            node.planes[1][k][l] = self.encode(k, xyz(b.max)[k], true);
        }
    }
    fn encode(&self, k: usize, x: f32, upper: bool) -> u16 {
        let (base, step) = (self.base[k], self.step[k]);
        if step == 0. {
            return 0;
        }
        let mut q = ((x as f64 - base as f64) / step) as u16;
        // Check the actual two rounded operations used by the SIMD decoder,
        // including cancellation near zero and axes with large offsets.
        let decode = |q: u16| {
            if step > WIDE_STEP {
                self.decode_wide(k, q)
            } else {
                base + step as f32 * f32::from(q)
            }
        };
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
    fn decode_wide(&self, k: usize, q: u16) -> f32 {
        (f64::from(self.base[k]) + self.step[k] * f64::from(q)) as f32
    }
    #[inline]
    pub(super) fn fast_quant_params(&self) -> Option<([f32; 3], [f32; 3])> {
        if self.step[0] <= WIDE_STEP && self.step[1] <= WIDE_STEP && self.step[2] <= WIDE_STEP {
            Some((self.base, self.step.map(|v| v as f32)))
        } else {
            None
        }
    }
    #[inline(always)]
    pub fn slab<S: Simd4>(&self, s: S, node: &Node, k: usize) -> (S::F32s, S::F32s) {
        let decode = |q: &[u16; 4]| {
            if self.step[k] > WIDE_STEP {
                return s.load_f32s(&q.map(|v| self.decode_wide(k, v)));
            }
            let v = s.load_u16x4_f32(q);
            s.add(
                s.splat_f32(self.base[k]),
                s.mul(s.splat_f32(self.step[k] as f32), v),
            )
        };
        (decode(&node.planes[0][k]), decode(&node.planes[1][k]))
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
        const MAX_VERTEX_CONE_FAN: usize = 64;
        let Some(tri_ids) = mesh.indices.get(compacted_tri as usize) else {
            return true;
        };
        let fans = &self.fans;
        let i = compacted_tri as usize;
        let real = mesh.indices.len();
        // At a saddle the whole fan need not have a supporting plane. A
        // convex incident ridge still supports its own arc of normals. Test
        // the actual two normals, not a quantized dihedral or a fan average.
        for e in [corner, (corner + 2) % 3] {
            let code = mesh.edge_angles[i][e];
            let convex = if backside { code < -1 } else { code > 0 };
            if !convex {
                continue;
            }
            let j = fans.adjacent[i][e] as usize;
            let a = mesh.normals[i];
            let b = if j < real {
                mesh.normals[j]
            } else {
                fans.ghost_normals[j - real]
            };
            let axis = a.cross(b).normalize_or_zero();
            let n = if backside {
                -outward_normal
            } else {
                outward_normal
            };
            if axis != Vec3::ZERO
                && n.dot(axis).abs() <= TOL
                && n.dot(axis.cross(a)) >= -TOL
                && n.dot(b.cross(axis)) >= -TOL
            {
                return true;
            }
        }
        // Otherwise a true vertex witness must support every incident ray,
        // including rays contributed only by a neighboring chunk.
        let cv = fans.canon[tri_ids[corner] as usize] as usize;
        let start = fans.offsets[cv] as usize;
        let end = fans.offsets[cv + 1] as usize;
        // A high-degree hub can be visited once per incident face. Keep
        // the vertex active instead of rescanning the entire fan each time.
        if end - start > MAX_VERTEX_CONE_FAN {
            return true;
        }
        let outward = super::wide(outward_normal);
        let tol_sq = f64::from(TOL) * f64::from(TOL);
        for &index in &fans.corners[start..end] {
            let face = index as usize / 3;
            let k = index as usize % 3;
            let v = if face < real {
                let codes = mesh.edge_angles[face];
                let normal = if backside {
                    -mesh.normals[face]
                } else {
                    mesh.normals[face]
                };
                if (codes[k] == 0 || codes[(k + 2) % 3] == 0) && outward_normal.dot(normal) < -TOL {
                    return false;
                }
                mesh.triangle(face)
            } else {
                mesh.ghosts[face - real]
            };
            for other in [(k + 1) % 3, (k + 2) % 3] {
                let ray = super::wide(v[other]) - super::wide(v[k]);
                let lean = outward.dot(ray);
                if lean > 0.0 && lean * lean > tol_sq * ray.length_squared() {
                    return false;
                }
            }
        }
        true
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn visit<S: Simd4>(&self, s: S, b: Aabb3, mut visit: impl FnMut(u32)) {
        let _ = self.visit_while(s, b, |id| {
            visit(id);
            true
        });
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn visit_while<S: Simd4>(&self, s: S, b: Aabb3, visit: impl FnMut(u32) -> bool) -> bool {
        if let Some((base, step)) = self.fast_quant_params() {
            let Some((min_q, max_q)) = quantize_aabb(base, step, self.inverse, b) else {
                return true;
            };
            return self.visit_while_u16(s, min_q, max_q, visit);
        }
        self.visit_while_wide(s, b, visit)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn visit_while_u16<S: Simd4>(
        &self,
        s: S,
        min_q: [u16; 3],
        max_q: [u16; 3],
        mut visit: impl FnMut(u32) -> bool,
    ) -> bool {
        let mut stack = [0u32; STACK];
        stack[0] = (self.nodes.len() - 1) as u32;
        let mut len = 1usize;
        while len != 0 {
            len -= 1;
            let id = stack[len];
            if id & LEAF != 0 {
                if !visit(id & !LEAF) {
                    return false;
                }
                continue;
            }
            let node = &self.nodes[id as usize];
            let mask = s.aabb_overlap_u16x4(&node.planes[0], &node.planes[1], min_q, max_q);
            for l in (0..4).rev() {
                if mask & (1 << l) != 0 && node.child[l] != EMPTY {
                    stack[len] = node.child[l];
                    len += 1;
                }
            }
        }
        true
    }

    #[cold]
    fn visit_while_wide<S: Simd4>(
        &self,
        s: S,
        b: Aabb3,
        mut visit: impl FnMut(u32) -> bool,
    ) -> bool {
        let mut stack = [0u32; STACK];
        stack[0] = (self.nodes.len() - 1) as u32;
        let mut len = 1usize;
        while len != 0 {
            len -= 1;
            let id = stack[len];
            if id & LEAF != 0 {
                if !visit(id & !LEAF) {
                    return false;
                }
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
        true
    }

    pub(super) fn overlaps_aabb(&self, area: Aabb3, mode: SimdMode) -> bool {
        struct Overlap<'a> {
            tree: &'a Accel,
            area: Aabb3,
        }
        impl Simd4Dispatch for Overlap<'_> {
            type Output = bool;
            #[inline(always)]
            fn call<S: Simd4>(self, s: S) -> bool {
                !self.tree.visit_while(s, self.area, |id| {
                    self.tree.packets[id as usize].overlaps(s, self.area, true) == 0
                })
            }
        }
        dispatch_simd4(mode, Overlap { tree: self, area })
    }
}

/// Fixed-size packet hints for one moving shape against a mesh.
/// Replacing the mesh or exceeding capacity always triggers a fresh traversal.
#[derive(Default)]
pub struct MeshCandidateCache3d {
    asset: Weak<Accel>,
    pub(crate) patch_slot: Option<u8>,
    pub(crate) standalone: Option<alloc::boxed::Box<crate::MeshContactScratch3d>>,
    pub(crate) plane: crate::manifold::WeldPlane,
    bounds: Aabb3,
    packets: [u32; 16],
    // Replay exact masks only for an identical padded query. Movement inside
    // the fat bounds still requires a fresh test against every saved packet.
    last_query: Aabb3,
    last_plane: bool,
    masks: [u8; 16],
    active: u16,
    len: usize,
}
impl MeshCandidateCache3d {
    /// Binds this candidate cache to a caller-managed block slot (`0..32`) so
    /// migrating pairs across narrowphase blocks never collide in shared scratch.
    #[doc(hidden)]
    #[inline]
    pub fn bind_patch_slot(&mut self, slot: u8) {
        self.patch_slot = Some(slot);
    }

    #[cfg(test)]
    pub(crate) fn is_bound_to(&self, mesh: &TriMesh3d) -> bool {
        self.asset.as_ptr() == Arc::as_ptr(&mesh.accel) && self.len > 0
    }
}
// Shape-specific plane tests are applied after replaying cached masks. A
// matching AABB does not imply matching orientation, radius or sidedness.
#[derive(Clone, Copy)]
pub(crate) enum PacketFilter<'a> {
    Sphere {
        center: Vec3,
        radius: f32,
        limit: f32,
        one_sided: bool,
    },
    Capsule {
        line: [Vec3; 2],
        max_gap: f32,
        threshold: f32,
        one_sided: bool,
    },
    Hull {
        vertices: &'a [Vec3],
        planes: &'a [(Vec3, Vec3)],
        translation: Vec3,
        threshold: f32,
    },
}
impl PacketFilter<'_> {
    #[inline]
    fn survivors<S: Simd4>(self, s: S, p: &Packet, mask: u32) -> u32 {
        let n = p.normal.each_ref().map(|v| s.load_f32s(v));
        let a = p.v[0].each_ref().map(|v| s.load_f32s(v));
        let dot = |x: [S::F32s; 3], y: [S::F32s; 3]| {
            s.add(
                s.add(s.mul(x[0], y[0]), s.mul(x[1], y[1])),
                s.mul(x[2], y[2]),
            )
        };
        let gap = |v: Vec3| {
            dot(
                core::array::from_fn(|k| s.sub(s.splat_f32(xyz(v)[k]), a[k])),
                n,
            )
        };
        // Distance between the triangle AABB and the (possibly degenerate)
        // segment AABB. Keep the same component order as local_poly_sweep.
        let distance_sq = |lo: Vec3, hi: Vec3| {
            let d = core::array::from_fn(|k| {
                let [b, c] = [1, 2].map(|i| s.load_f32s(&p.v[i][k]));
                let min = s.min(a[k], s.min(b, c));
                let max = s.max(a[k], s.max(b, c));
                s.max(
                    s.splat_f32(0.),
                    s.max(
                        s.sub(min, s.splat_f32(xyz(hi)[k])),
                        s.sub(s.splat_f32(xyz(lo)[k]), max),
                    ),
                )
            });
            dot(d, d)
        };
        // Same left-associated dot products and rejection bounds as the first
        // face tests in sphere_triangle_patch, local_poly_sweep and face_axis.
        let reject = match self {
            Self::Sphere {
                center,
                radius,
                limit,
                one_sided,
            } => {
                if !center.is_finite() {
                    return mask;
                }
                let distance = gap(center);
                let max = s.splat_f32(radius + limit);
                let abs_n = n.map(|x| s.abs(x));
                let scale = s.add(
                    s.add(max, dot(xyz(center.abs()).map(|x| s.splat_f32(x)), abs_n)),
                    dot(a.map(|x| s.abs(x)), abs_n),
                );
                let bound = s.add(max, s.mul(s.splat_f32(4. * f32::EPSILON), scale));
                let plane = if one_sided {
                    s.bitmask(s.mask_or(
                        s.cmp_gt(distance, bound),
                        s.cmp_le(s.add(distance, s.splat_f32(radius)), s.splat_f32(0.)),
                    ))
                } else {
                    s.bitmask(s.cmp_gt(s.abs(distance), bound))
                };
                if mask & !plane == 0 {
                    return !plane;
                }
                // Outward allowance for narrowing the f64 witness and for
                // subtraction at a large mesh offset. Large/skinny triangles
                // get the same scale protection as the plane test.
                let mut extent = s.splat_f32(radius + limit);
                for v in &p.v {
                    for component in v {
                        extent = s.max(extent, s.abs(s.load_f32s(component)));
                    }
                }
                let pad = s.add(
                    s.splat_f32(1e-19),
                    s.mul(extent, s.splat_f32(32. * f32::EPSILON)),
                );
                let r = s.add(max, pad);
                let mut far =
                    mask & !plane & s.bitmask(s.cmp_gt(distance_sq(center, center), s.mul(r, r)));
                // Edge witnesses are clamped affine combinations of endpoints,
                // enclosed by the padded box. On ill-conditioned triangles the
                // open-face predicate may still accept a projection outside
                // that box. Preserve such lanes using the oracle's exact signs.
                let mut reject = plane;
                while far != 0 {
                    let lane = far.trailing_zeros() as usize;
                    far &= far - 1;
                    let [a, b, c] = p.vertices(lane).map(crate::precision::wide);
                    let point = crate::precision::wide(center);
                    let normal = (b - a).cross(c - a);
                    if (b - a).cross(point - a).dot(normal) <= 0.
                        || (c - b).cross(point - b).dot(normal) <= 0.
                        || (a - c).cross(point - c).dot(normal) <= 0.
                    {
                        reject |= 1 << lane;
                    }
                }
                reject
            }
            Self::Capsule {
                line,
                threshold,
                max_gap,
                one_sided,
            } => {
                // A non-finite inverse rotation allowance cannot bound a
                // retry. Leave extreme coordinates to the scalar path.
                if !threshold.is_finite() {
                    return mask;
                }
                let [x, y] = line.map(gap);
                let front = s.min(x, y);
                let bound = s.splat_f32(threshold);
                let mut reject = s.bitmask(s.mask_and(s.cmp_gt(x, bound), s.cmp_gt(y, bound)));
                if mask & !reject == 0 {
                    return !reject;
                }
                // The reverse face starts at vertex 2. A front face in the
                // refinement band would restart both tests with f64 endpoints.
                let mut best = front;
                let mut reverse = 0;
                let max = s.splat_f32(max_gap);
                if !one_sided {
                    let c = p.v[2].each_ref().map(|v| s.load_f32s(v));
                    let [x, y] = line.map(|v| {
                        dot(
                            core::array::from_fn(|k| s.sub(c[k], s.splat_f32(xyz(v)[k]))),
                            n,
                        )
                    });
                    let back = s.min(x, y);
                    reject |= s.bitmask(s.mask_and(s.cmp_le(front, max), s.cmp_gt(back, bound)));
                    reverse = s.bitmask(s.cmp_gt(back, front));
                    best = s.max(front, back);
                }
                let [u, v] = line;
                let r = max_gap + 4. * f32::EPSILON * max_gap;
                let far = s.cmp_gt(distance_sq(u.min(v), u.max(v)), s.splat_f32(r * r));
                let mut check = mask
                    & s.bitmask(s.cmp_le(front, max))
                    & s.bitmask(s.mask_and(
                        far,
                        s.mask_and(s.cmp_gt(best, s.splat_f32(0.)), s.cmp_le(best, max)),
                    ));
                while check != 0 {
                    let lane = check.trailing_zeros() as usize;
                    check &= check - 1;
                    let mut vertices = p.vertices(lane);
                    let mut normal = p.normal(lane);
                    if reverse & (1 << lane) != 0 {
                        vertices.reverse();
                        normal = -normal;
                    }
                    if Self::outside_clip(line, vertices, normal) {
                        reject |= 1 << lane;
                    }
                }
                reject
            }
            Self::Hull {
                vertices,
                planes,
                translation,
                threshold,
            } => {
                // In the rebased mesh frame the triangle has identity rotation.
                // Reject only if *every* possible support vertex separates.
                let plane = core::array::from_fn::<_, 3, _>(|k| {
                    s.add(s.splat_f32(xyz(translation)[k]), a[k])
                });
                let mut separated = mask;
                for &v in vertices {
                    let d = dot(
                        core::array::from_fn(|k| s.sub(s.splat_f32(xyz(v)[k]), plane[k])),
                        n,
                    );
                    separated &= s.bitmask(s.cmp_gt(d, s.splat_f32(threshold)));
                    if separated == 0 {
                        break;
                    }
                }
                if separated == mask {
                    return !separated;
                }
                let tri = p.v.each_ref().map(|v| {
                    core::array::from_fn::<_, 3, _>(|k| {
                        s.add(s.splat_f32(xyz(translation)[k]), s.load_f32s(&v[k]))
                    })
                });
                // A separating face cannot be ball-pruned: vertex zero is
                // also the triangle's zero-radius ball center in face_axis.
                for &(normal, origin) in planes {
                    let axis = xyz(normal).map(|x| s.splat_f32(x));
                    let mut outside = mask & !separated;
                    for v in tri {
                        let delta =
                            core::array::from_fn(|k| s.sub(v[k], s.splat_f32(xyz(origin)[k])));
                        outside &= s.bitmask(s.cmp_gt(dot(delta, axis), s.splat_f32(threshold)));
                    }
                    separated |= outside;
                    if separated == mask {
                        break;
                    }
                }
                separated
            }
        };
        !reject
    }
}
struct Query<'a, F> {
    mesh: &'a TriMesh3d,
    filter: Option<PacketFilter<'a>>,
    b: Aabb3,
    plane: bool,
    cache: Option<&'a mut MeshCandidateCache3d>,
    emit: F,
}
impl<F: FnMut(u32, u32)> Simd4Dispatch for Query<'_, F> {
    type Output = ();
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn call<S: Simd4>(self, s: S) {
        let Self {
            mesh,
            filter,
            b,
            plane,
            cache,
            mut emit,
        } = self;
        let tree = &mesh.accel;
        let mut packet = |id: u32, mut mask: u32| {
            if mask == 0 {
                return;
            }
            let p = &tree.packets[id as usize];
            if let Some(filter) = filter {
                mask &= filter.survivors(s, p, mask);
            }
            if mask != 0 {
                emit(id, mask);
            }
        };
        let Some(cache) = cache else {
            return tree.visit(s, b, |id| {
                packet(id, tree.packets[id as usize].overlaps(s, b, plane))
            });
        };
        // Weak keeps the allocation identity unique without pinning mesh data.
        if cache.asset.as_ptr() == Arc::as_ptr(tree) && cache.bounds.union(b) == cache.bounds {
            if cache.last_query == b && cache.last_plane == plane {
                let mut active = cache.active;
                while active != 0 {
                    let i = active.trailing_zeros() as usize;
                    active &= active - 1;
                    packet(cache.packets[i], u32::from(cache.masks[i]));
                }
                return;
            }
            // Packet order is fixed inside the fat bounds. Exact lane masks
            // identify the ordered, unfiltered weld group without a hash.
            let previous = cache.masks;
            cache.active = 0;
            for (i, &id) in cache.packets[..cache.len].iter().enumerate() {
                let mask = tree.packets[id as usize].overlaps(s, b, plane);
                cache.masks[i] = mask as u8;
                if mask != 0 {
                    cache.active |= 1 << i;
                    packet(id, mask);
                }
            }
            if previous != cache.masks {
                cache.plane = Default::default();
            }
            cache.last_query = b;
            cache.last_plane = plane;
            return;
        }
        cache.plane = Default::default();
        let pad = Vec3::splat(0.05);
        cache.bounds = Aabb3::new(b.min - pad, b.max + pad);
        cache.len = 0;
        cache.active = 0;
        cache.last_query = b;
        cache.last_plane = plane;
        tree.visit(s, cache.bounds, |id| {
            let mask = tree.packets[id as usize].overlaps(s, b, plane);
            if let Some(slot) = cache.packets.get_mut(cache.len) {
                *slot = id;
                cache.masks[cache.len] = mask as u8;
                if mask != 0 {
                    cache.active |= 1 << cache.len;
                }
            }
            cache.len += 1;
            packet(id, mask);
        });
        cache.asset = if cache.len <= cache.packets.len() {
            Arc::downgrade(tree)
        } else {
            Weak::new()
        };
    }
}
struct Nearest<'a, F> {
    tree: &'a Accel,
    area: [DVec3; 2],
    limit: &'a mut f64,
    visit: F,
}
impl<F: FnMut(&Packet, &mut f64)> Simd4Dispatch for Nearest<'_, F> {
    type Output = ();
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn call<S: Simd4>(mut self, s: S) {
        let tree = self.tree;
        let [lo, hi] = self.area;
        let low = [lo.x, lo.y, lo.z];
        let high = [hi.x, hi.y, hi.z];
        let mut stack = [(0.0_f64, 0u32); STACK];
        stack[0] = (0., (tree.nodes.len() - 1) as u32);
        let mut len = 1usize;
        while len != 0 {
            len -= 1;
            let (node_d2, id) = stack[len];
            if node_d2 > *self.limit {
                continue;
            }
            if id & LEAF != 0 {
                (self.visit)(&tree.packets[(id & !LEAF) as usize], self.limit);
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
                            max_f64(lo_arr[k][l] as f64 - high[k], low[k] - hi_arr[k][l] as f64),
                        );
                        d2 += d * d;
                    }
                    if d2 <= *self.limit && len < stack.len() {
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
    }
}
impl TriMesh3d {
    pub(crate) fn visit_nearest(
        &self,
        area: [DVec3; 2],
        limit: &mut f64,
        mode: SimdMode,
        mut emit: impl FnMut(u32, &mut f64),
    ) {
        dispatch_simd4(
            mode,
            Nearest {
                tree: &self.accel,
                area,
                limit,
                visit: |p: &Packet, l: &mut f64| {
                    for &id in &p.ids[..p.valid.count_ones() as usize] {
                        emit(id, l);
                        if *l < 0. {
                            break;
                        }
                    }
                },
            },
        );
    }
    pub(crate) fn visit_packets(
        &self,
        b: Aabb3,
        mode: SimdMode,
        plane: bool,
        cache: Option<&mut MeshCandidateCache3d>,
        emit: impl FnMut(SurfaceTriangle),
    ) {
        self.visit_filtered_packets(b, mode, plane, cache, None, emit)
    }
    pub(crate) fn visit_filtered_packets(
        &self,
        b: Aabb3,
        mode: SimdMode,
        plane: bool,
        cache: Option<&mut MeshCandidateCache3d>,
        filter: Option<PacketFilter<'_>>,
        mut emit: impl FnMut(SurfaceTriangle),
    ) {
        self.visit_packet_masks(b, mode, plane, cache, filter, |id, mask| {
            self.emit_packet(id, mask, &mut emit);
        });
    }
    pub(crate) fn emit_packet(
        &self,
        id: u32,
        mut mask: u32,
        mut emit: impl FnMut(SurfaceTriangle),
    ) {
        let p = &self.accel.packets[id as usize];
        while mask != 0 {
            let l = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            emit(SurfaceTriangle {
                vertices: p.vertices(l),
                normal: p.normal(l),
                angles: p.angles[l],
                id: self.originals[p.ids[l] as usize],
                tri_idx: p.ids[l],
            });
        }
    }
    pub(crate) fn visit_packet_masks(
        &self,
        b: Aabb3,
        mode: SimdMode,
        plane: bool,
        cache: Option<&mut MeshCandidateCache3d>,
        filter: Option<PacketFilter<'_>>,
        emit: impl FnMut(u32, u32),
    ) {
        dispatch_simd4(
            mode,
            Query {
                mesh: self,
                filter,
                b,
                plane,
                cache,
                emit,
            },
        );
    }
    /// Best-first projection on the quantized mesh hierarchy.
    pub(crate) fn project_point_bounded(
        &self,
        p: DVec3,
        mut limit: f64,
        mode: SimdMode,
    ) -> Option<(f64, DVec3, Vec3, u32)> {
        let mut best = None;
        self.visit_nearest([p, p], &mut limit, mode, |id, l| {
            crate::heightfield::project_triangle_into(p, self.surface_face(id), l, &mut best);
        });
        best.map(|(q, n, id)| (limit, q, n, id))
    }
    pub(crate) fn surface_face(&self, id: u32) -> SurfaceTriangle {
        let i = id as usize;
        SurfaceTriangle {
            vertices: self.triangle(i),
            id: self.originals[i],
            tri_idx: id,
            normal: self.normals()[i],
            angles: self.edge_angles()[i],
        }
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
        let mut acc = crate::softbody::SoftBodyTriAccumulator::new(
            vertex_radius,
            triangle_thickness,
            self.back_face_mode(),
        );
        let mut limit = acc.best_d2;
        dispatch_simd4(
            mode,
            Nearest {
                tree: &self.accel,
                area: [p, p],
                limit: &mut limit,
                visit: |packet: &Packet, l: &mut f64| {
                    *visited_leaves += 1;
                    for &id in &packet.ids[..packet.valid.count_ones() as usize] {
                        acc.test_triangle(p, self.surface_face(id));
                    }
                    *l = acc.best_d2;
                },
            },
        );
        acc.finish(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    #[test]
    fn extreme_span_decodes_finite_conservative_slabs() {
        use baryx_foundation::simd::Scalar4Token;
        for x in [1.7e38, f32::MAX * 0.5] {
            let mesh =
                TriMesh3d::try_new(vec![Vec3::X * -x, Vec3::X * x, Vec3::Y], vec![[0, 1, 2]])
                    .unwrap();
            let tree = &mesh.accel;
            let (lo, hi) = tree.slab(Scalar4Token, &tree.nodes[0], 0);
            assert!(lo.0[0].is_finite() && lo.0[0] <= -x);
            assert!(hi.0[0].is_finite() && hi.0[0] >= x);
            let restored = crate::CookedMeshBlob::cook(&mesh)
                .verify_and_load()
                .unwrap();
            assert_eq!(restored.accel.nodes, tree.nodes);
        }
    }
    #[test]
    fn swept_aabb_plane_filter_retains_boundary_and_rejects_separated_slabs() {
        let vertices = vec![Vec3::ZERO, Vec3::new(4., 4., 0.), Vec3::new(0., 0., 4.)];
        let mesh = TriMesh3d::try_new(vertices.clone(), vec![[0, 1, 2]]).unwrap();
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let count = |bounds| {
                let mut hits = 0;
                mesh.visit_packets(bounds, mode, true, None, |_| hits += 1);
                hits
            };
            for &p in &vertices {
                assert_eq!(count(Aabb3::new(p, p)), 1);
            }
            assert_eq!(
                count(Aabb3::new(Vec3::new(1., 2., 0.), Vec3::new(2., 3., 1.))),
                1
            );
            assert_eq!(
                count(Aabb3::new(Vec3::new(1., 2.01, 0.), Vec3::new(2., 3., 1.))),
                0
            );
        }
    }
    #[test]
    fn packed_visits_match_brute_force_even_on_flat_and_extreme_axes() {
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
                for id in 0..mesh.indices().len() {
                    let [a, b, c] = mesh.triangle(id);
                    if bounds.intersects(Aabb3::new(a.min(b).min(c), a.max(b).max(c))) {
                        expected.push(id as u32);
                    }
                }
                for mode in [SimdMode::Auto, SimdMode::Scalar4, SimdMode::Wide4] {
                    let mut actual = vec![];
                    mesh.visit_packets(bounds, mode, false, Some(&mut cache), |f| {
                        actual.push(f.id)
                    });
                    actual.sort_unstable();
                    assert_eq!(expected, actual, "{bounds:?} {mode:?}");
                }
            }
        }
    }
}
