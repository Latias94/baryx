//! Indexed triangle surfaces with baked active edges and a local-space BVH4.
use crate::BackFaceMode;
use crate::precision::{sqrt, unit, wide};
use alloc::{sync::Arc, vec, vec::Vec};
#[cfg(test)]
mod audit_tests;
pub(crate) mod qbvh;
mod ray;
use baryx_foundation::{
    bvh::CHILD_INDEX_MASK,
    error::PhysicsError,
    math::{Aabb3, DVec3, Vec3, acos, clamp_f32, max_f32, max_f64, min_f64, sin_cos},
};
pub use qbvh::MeshCandidateCache3d;

/// Immutable triangle soup with baked active edges, vertex-cone adjacency, and a local BVH4.
#[derive(Clone, Debug)]
pub struct TriMesh3d {
    pub(crate) vertices: Vec<Vec3>,
    pub(crate) indices: Vec<[u32; 3]>,
    pub(crate) normals: Vec<Vec3>,
    pub(crate) edge_angles: Vec<[i8; 3]>,
    pub(crate) accel: Arc<qbvh::Accel>,
    pub(crate) back_face_mode: BackFaceMode,
    pub(crate) originals: Vec<u32>,
    pub(crate) ghosts: Vec<[Vec3; 3]>,
    pub(crate) material_ids: Arc<Vec<u16>>,
    pub(crate) original_count: usize,
}
pub(crate) fn reserved<T>(len: usize) -> Result<Vec<T>, PhysicsError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    Ok(v)
}

// Use the shortest local edge to protect small features, with room for
// coordinate roundoff on translated meshes. Never bridge 1% of an edge.
fn weld_radii(points: [Vec3; 3]) -> [f64; 3] {
    let [a, b, c] = points.map(wide);
    let edge = sqrt(min_f64(
        (a - b).length_squared(),
        min_f64((b - c).length_squared(), (c - a).length_squared()),
    ));
    let base = min_f64(1e-5, 1e-4 * edge);
    points.map(|p| {
        let v = p.abs();
        let roundoff = 2. * f64::from(f32::EPSILON) * f64::from(max_f32(v.x, max_f32(v.y, v.z)));
        min_f64(0.01 * edge, max_f64(base, roundoff))
    })
}

pub(crate) fn accumulate_weld_radii(radii: &mut [f64], ids: [u32; 3], points: [Vec3; 3]) {
    for (id, radius) in ids.into_iter().zip(weld_radii(points)) {
        let r = &mut radii[id as usize];
        *r = min_f64(*r, radius);
    }
}

fn coincident((a, ra): (Vec3, f64), (b, rb): (Vec3, f64)) -> bool {
    let tol = min_f64(ra, rb);
    (wide(a) - wide(b)).length_squared() <= tol * tol
}

// Proximity is not transitive. Sharing a representative does not by itself
// prove that both endpoints of a reversed edge coincide.
pub(crate) struct WeldGeometry<'a> {
    pub vertices: &'a [Vec3],
    pub radii: &'a [f64],
    pub indices: &'a [[u32; 3]],
    pub ghosts: &'a [[Vec3; 3]],
}
// Preorder layout lets a failed symmetric point/radius test skip an entire subtree.
// Identical (position, radius) vertices share one leaf range to collapse coincident clouds.
struct Node {
    p_lo: DVec3,
    p_hi: DVec3,
    lo: DVec3,
    hi: DVec3,
    end: usize,
    start: u32,
    count: u32,
}
/// Median-split vertex boxes shared with the decomposition mesh sanitizer.
#[doc(hidden)]
pub struct VertexBvh {
    nodes: Vec<Node>,
    ids: Vec<u32>,
}
impl VertexBvh {
    /// Build one local box per finite radius. Infinite radii mark unused vertices.
    pub fn new(vertices: &[Vec3], radii: &[f64]) -> Result<Self, PhysicsError> {
        if vertices.len() != radii.len() {
            return Err(PhysicsError::InvalidParameter);
        }
        if vertices.len() > u32::MAX as usize {
            return Err(PhysicsError::CapacityExceeded);
        }
        let mut ids = reserved(vertices.len())?;
        for (id, &r) in radii.iter().enumerate() {
            if !vertices[id].is_finite() || r.is_nan() || r < 0. {
                return Err(PhysicsError::InvalidParameter);
            }
            if r.is_finite() {
                ids.push(id as u32);
            }
        }
        let key = |id: u32| {
            let p = vertices[id as usize];
            (
                [
                    (p.x + 0.).to_bits(),
                    (p.y + 0.).to_bits(),
                    (p.z + 0.).to_bits(),
                ],
                radii[id as usize].to_bits(),
            )
        };
        ids.sort_unstable_by(|&a, &b| key(a).cmp(&key(b)).then(a.cmp(&b)));
        let mut groups: Vec<(u32, u32)> = Vec::new();
        let mut start = 0usize;
        while start < ids.len() {
            let k = key(ids[start]);
            let mut end = start + 1;
            while end < ids.len() && key(ids[end]) == k {
                end += 1;
            }
            groups
                .try_reserve(1)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            groups.push((start as u32, (end - start) as u32));
            start = end;
        }
        let mut tree = Self {
            nodes: reserved(groups.len().saturating_mul(2))?,
            ids,
        };
        if !groups.is_empty() {
            tree.split(vertices, radii, &mut groups);
        }
        Ok(tree)
    }
    fn split(&mut self, vertices: &[Vec3], radii: &[f64], groups: &mut [(u32, u32)]) {
        let point = |g: (u32, u32)| wide(vertices[self.ids[g.0 as usize] as usize]);
        let mut p_lo = point(groups[0]);
        let mut p_hi = p_lo;
        for &g in &*groups {
            let p = point(g);
            p_lo = p_lo.min(p);
            p_hi = p_hi.max(p);
        }
        let root = self.nodes.len();
        let (start, count) = groups[0];
        let rep = self.ids[start as usize] as usize;
        let r = DVec3::splat(radii[rep]);
        self.nodes.push(Node {
            p_lo,
            p_hi,
            lo: p_lo - r,
            hi: p_hi + r,
            end: root + 1,
            start,
            count,
        });
        if groups.len() == 1 {
            return;
        }
        let span = p_hi - p_lo;
        let axis_key = |g: (u32, u32)| {
            let p = point(g);
            if span.x >= span.y && span.x >= span.z {
                p.x
            } else if span.y >= span.z {
                p.y
            } else {
                p.z
            }
        };
        let mid = groups.len() / 2;
        groups.select_nth_unstable_by(mid, |&a, &b| {
            axis_key(a)
                .total_cmp(&axis_key(b))
                .then(self.ids[a.0 as usize].cmp(&self.ids[b.0 as usize]))
        });
        let (left, right) = groups.split_at_mut(mid);
        self.split(vertices, radii, left);
        let second = self.nodes.len();
        self.split(vertices, radii, right);
        self.nodes[root] = Node {
            p_lo: self.nodes[root + 1].p_lo.min(self.nodes[second].p_lo),
            p_hi: self.nodes[root + 1].p_hi.max(self.nodes[second].p_hi),
            lo: self.nodes[root + 1].lo.min(self.nodes[second].lo),
            hi: self.nodes[root + 1].hi.max(self.nodes[second].hi),
            end: self.nodes.len(),
            start: 0,
            count: 0,
        };
    }
    /// Visit the boxes containing the query point, without allocating scratch.
    pub fn nearby(&self, p: Vec3) -> impl Iterator<Item = u32> + '_ {
        let p = wide(p);
        let mut cursor = 0;
        let mut leaf_pos = 0usize;
        let mut leaf_end = 0usize;
        core::iter::from_fn(move || {
            loop {
                if leaf_pos < leaf_end {
                    let id = self.ids[leaf_pos];
                    leaf_pos += 1;
                    return Some(id);
                }
                let node = self.nodes.get(cursor)?;
                if p.min(node.lo) != node.lo || p.max(node.hi) != node.hi {
                    cursor = node.end;
                    continue;
                }
                cursor += 1;
                if node.count > 0 {
                    leaf_pos = node.start as usize;
                    leaf_end = leaf_pos + node.count as usize;
                }
            }
        })
    }
    /// Visit vertices whose inflated box contains `p` AND whose point lies within
    /// `p ± r`, enforcing symmetry with `coincident((p, r), (q, r_q))`.
    pub fn nearby_within(&self, p: Vec3, r: f64) -> impl Iterator<Item = u32> + '_ {
        let p = wide(p);
        let q_lo = p - DVec3::splat(r);
        let q_hi = p + DVec3::splat(r);
        let mut cursor = 0;
        let mut leaf_pos = 0usize;
        let mut leaf_end = 0usize;
        core::iter::from_fn(move || {
            loop {
                if leaf_pos < leaf_end {
                    let id = self.ids[leaf_pos];
                    leaf_pos += 1;
                    return Some(id);
                }
                let node = self.nodes.get(cursor)?;
                if p.min(node.lo) != node.lo
                    || p.max(node.hi) != node.hi
                    || q_hi.min(node.p_lo) != node.p_lo
                    || q_lo.max(node.p_hi) != node.p_hi
                {
                    cursor = node.end;
                    continue;
                }
                #[cfg(test)]
                tests::VERTEX_BVH_VISITS.with(|n| n.set(n.get() + 1));
                cursor += 1;
                if node.count > 0 {
                    leaf_pos = node.start as usize;
                    leaf_end = leaf_pos + node.count as usize;
                }
            }
        })
    }
    fn init_remaining(&self, out: &mut Vec<u32>) -> Result<(), PhysicsError> {
        out.clear();
        out.try_reserve_exact(self.nodes.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        out.resize(self.nodes.len(), 0);
        for i in (0..self.nodes.len()).rev() {
            let n = &self.nodes[i];
            if n.count > 0 {
                out[i] = n.count;
            } else {
                let left = i + 1;
                let right = self.nodes[left].end;
                out[i] = out[left] + out[right];
            }
        }
        Ok(())
    }
}

struct HaloIndex {
    tree: VertexBvh,
    verts: Vec<Vec3>,
    radii: Vec<f64>,
    // Both ranges retain input IDs in tie-break order. The BVH only provides
    // an upper bound on the radius of any individual member.
    members: Vec<u32>,
    offsets: Vec<usize>,
    edges: Vec<(u32, u32, core::ops::Range<usize>)>,
    endpoints: Vec<(u32, u32)>,
}

impl HaloIndex {
    fn build(
        vertices: &[Vec3],
        radii: &[f64],
        canon: &[u32],
        raw_edges: &[(u32, u32, u32)],
    ) -> Result<Self, PhysicsError> {
        let mut active = reserved(vertices.len())?;
        for (i, &r) in radii.iter().enumerate() {
            if r.is_finite() {
                active.push(i as u32);
            }
        }
        let gkey = |u: u32| {
            let p = vertices[u as usize];
            (
                [
                    (p.x + 0.).to_bits(),
                    (p.y + 0.).to_bits(),
                    (p.z + 0.).to_bits(),
                ],
                canon[u as usize],
            )
        };
        active.sort_unstable_by(|&a, &b| gkey(a).cmp(&gkey(b)).then(a.cmp(&b)));
        let mut v_to_g = reserved(vertices.len())?;
        v_to_g.resize(vertices.len(), u32::MAX);
        let mut verts = Vec::new();
        let mut group_radii = Vec::new();
        let mut offsets = reserved(active.len() + 1)?;
        let mut i = 0;
        while i < active.len() {
            let rep = active[i];
            let k = gkey(rep);
            let gid = verts.len() as u32;
            verts
                .try_reserve(1)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            group_radii
                .try_reserve(1)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            offsets.push(i);
            verts.push(vertices[rep as usize]);
            let mut radius = 0.;
            while i < active.len() && gkey(active[i]) == k {
                let u = active[i] as usize;
                v_to_g[u] = gid;
                radius = max_f64(radius, radii[u]);
                i += 1;
            }
            group_radii.push(radius);
        }
        offsets.push(active.len());
        let tree = VertexBvh::new(&verts, &group_radii)?;
        let mut edges = reserved(raw_edges.len())?;
        for &(u, v, _) in raw_edges {
            if canon[u as usize] == canon[v as usize] {
                continue;
            }
            let (ga, gb) = (v_to_g[u as usize], v_to_g[v as usize]);
            if ga != u32::MAX && gb != u32::MAX {
                edges.push((ga, gb, u, v));
            }
        }
        edges.sort_unstable();
        let mut groups = reserved(edges.len())?;
        let mut endpoints = reserved(edges.len())?;
        for group in edges.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
            let start = endpoints.len();
            endpoints.extend(group.iter().map(|&(_, _, u, v)| (u, v)));
            groups.push((group[0].0, group[0].1, start..endpoints.len()));
        }
        Ok(Self {
            tree,
            verts,
            radii: group_radii,
            members: active,
            offsets,
            edges: groups,
            endpoints,
        })
    }
}

impl WeldGeometry<'_> {
    fn compare_vertices(&self, a: u32, b: u32) -> core::cmp::Ordering {
        let va = self.vertices[a as usize];
        let vb = self.vertices[b as usize];
        (va.x + 0.0)
            .total_cmp(&(vb.x + 0.0))
            .then((va.y + 0.0).total_cmp(&(vb.y + 0.0)))
            .then((va.z + 0.0).total_cmp(&(vb.z + 0.0)))
            .then(a.cmp(&b))
    }

    // Match actual endpoints before mapping to fans. Exact matches always
    // accept the first member, regardless of the distribution of weld radii.
    fn ghost_owners(
        &self,
        halo: &HaloIndex,
        canon: &[u32],
        points: [Vec3; 3],
        cands: &mut [Vec<u32>; 3],
    ) -> [Option<u32>; 3] {
        let radii = weld_radii(points);
        let accepts = |u: u32, error: f64| error <= self.radii[u as usize] * self.radii[u as usize];
        let mut nearest = [None; 3];
        for k in 0..3 {
            cands[k].clear();
            for g in halo.tree.nearby_within(points[k], radii[k]) {
                let gi = g as usize;
                if !coincident((points[k], radii[k]), (halo.verts[gi], halo.radii[gi])) {
                    continue;
                }
                cands[k].push(g);
                let error = (wide(halo.verts[gi]) - wide(points[k])).length_squared();
                let members = &halo.members[halo.offsets[gi]..halo.offsets[gi + 1]];
                let Some(&id) = members.iter().find(|&&u| error == 0. || accepts(u, error)) else {
                    continue;
                };
                let key = (error.to_bits(), id);
                if nearest[k].is_none_or(|old| key < old) {
                    nearest[k] = Some(key);
                }
            }
        }
        let mut matches = [None; 3];
        for k in 0..3 {
            let prev = (k + 2) % 3;
            if cands[k].is_empty() || cands[prev].is_empty() {
                continue;
            }
            for &ga in &cands[k] {
                let err_a = (wide(halo.verts[ga as usize]) - wide(points[k])).length_squared();
                let first = halo.edges.partition_point(|e| e.0 < ga);
                if first == halo.edges.len() || halo.edges[first].0 != ga {
                    continue;
                }
                let end = first + halo.edges[first..].partition_point(|e| e.0 == ga);
                let deg = end - first;
                let mut consider = |gb: u32, range: &core::ops::Range<usize>| {
                    let err_b =
                        (wide(halo.verts[gb as usize]) - wide(points[prev])).length_squared();
                    if err_b > radii[prev] * radii[prev] {
                        return;
                    }
                    // Both radii must belong to the same directed edge. The
                    // largest radii in the two groups may come from different faces.
                    let pairs = &halo.endpoints[range.clone()];
                    let hit = if err_a == 0. && err_b == 0. {
                        pairs.first()
                    } else {
                        pairs
                            .iter()
                            .find(|&&(u, v)| accepts(u, err_a) && accepts(v, err_b))
                    };
                    if let Some(&(u, v)) = hit {
                        let pair = ((err_a + err_b).to_bits(), u, v, k);
                        if matches[k].is_none_or(|old| pair < old) {
                            matches[k] = Some(pair);
                        }
                    }
                };
                let slice = &halo.edges[first..end];
                if deg <= cands[prev].len() {
                    for (_, gb, range) in slice {
                        consider(*gb, range);
                    }
                } else {
                    for &gb in &cands[prev] {
                        if let Ok(pos) = slice.binary_search_by_key(&gb, |e| e.1) {
                            consider(gb, &slice[pos].2);
                        }
                    }
                }
            }
        }
        // A corner belongs to one fan. Resolve competing edges in order of
        // endpoint error, then fill isolated corners by distance alone.
        matches.sort_unstable();
        let mut owners = [None; 3];
        for (_, u, v, k) in matches.into_iter().flatten() {
            let prev = (k + 2) % 3;
            let (a, b) = (canon[u as usize], canon[v as usize]);
            if owners[k].is_none_or(|c| c == a) && owners[prev].is_none_or(|c| c == b) {
                owners[k] = Some(a);
                owners[prev] = Some(b);
            }
        }
        core::array::from_fn(|k| owners[k].or_else(|| nearest[k].map(|(_, i)| canon[i as usize])))
    }

    fn corner(&self, face: usize, k: usize) -> (Vec3, f64) {
        if let Some(ids) = self.indices.get(face) {
            let i = ids[k] as usize;
            (self.vertices[i], self.radii[i])
        } else {
            let points = self.ghosts[face - self.indices.len()];
            (points[k], weld_radii(points)[k])
        }
    }
    fn reversed(&self, i: usize, e: usize, j: usize, k: usize) -> bool {
        #[cfg(test)]
        tests::REVERSE_COMPARISONS.with(|n| n.set(n.get() + 1));
        coincident(self.corner(i, e), self.corner(j, (k + 1) % 3))
            && coincident(self.corner(i, (e + 1) % 3), self.corner(j, k))
    }

    #[allow(clippy::too_many_arguments)]
    fn weld_visit(
        &self,
        tree: &VertexBvh,
        node_idx: usize,
        p: Vec3,
        r: f64,
        canon_id: u32,
        canon: &mut [u32],
        remaining: &mut [u32],
    ) -> u32 {
        if remaining[node_idx] == 0 {
            return 0;
        }
        let node = &tree.nodes[node_idx];
        let pw = wide(p);
        let q_lo = pw - DVec3::splat(r);
        let q_hi = pw + DVec3::splat(r);
        if pw.min(node.lo) != node.lo
            || pw.max(node.hi) != node.hi
            || q_hi.min(node.p_lo) != node.p_lo
            || q_lo.max(node.p_hi) != node.p_hi
        {
            return 0;
        }
        #[cfg(test)]
        tests::VERTEX_BVH_VISITS.with(|n| n.set(n.get() + 1));
        if node.count > 0 {
            let mut assigned = 0u32;
            let start = node.start as usize;
            let slice = &tree.ids[start..start + node.count as usize];
            let rep = slice[0] as usize;
            if coincident((p, r), (self.vertices[rep], self.radii[rep])) {
                for &other in slice {
                    let j = other as usize;
                    if canon[j] == u32::MAX {
                        canon[j] = canon_id;
                        assigned += 1;
                    }
                }
            }
            remaining[node_idx] -= assigned;
            return assigned;
        }
        let left = node_idx + 1;
        let right = tree.nodes[left].end;
        let assigned = self.weld_visit(tree, left, p, r, canon_id, canon, remaining)
            + self.weld_visit(tree, right, p, r, canon_id, canon, remaining);
        remaining[node_idx] -= assigned;
        assigned
    }

    fn weld_vertices(&self, tree: &VertexBvh) -> Result<Vec<u32>, PhysicsError> {
        let mut order = reserved(tree.ids.len())?;
        order.extend_from_slice(&tree.ids);
        order.sort_unstable_by(|&a, &b| self.compare_vertices(a, b));
        let mut canon = reserved(self.vertices.len())?;
        canon.resize(self.vertices.len(), u32::MAX);
        if tree.nodes.is_empty() {
            return Ok(canon);
        }
        let mut remaining = Vec::new();
        tree.init_remaining(&mut remaining)?;
        for id in order {
            let i = id as usize;
            if canon[i] != u32::MAX {
                continue;
            }
            self.weld_visit(
                tree,
                0,
                self.vertices[i],
                self.radii[i],
                id,
                &mut canon,
                &mut remaining,
            );
            debug_assert_eq!(canon[i], id);
        }
        Ok(canon)
    }

    pub(crate) fn restore_topology(
        &self,
        canon: Vec<u32>,
        normals: &[Vec3],
        ghost_normals: Vec<Vec3>,
    ) -> Result<(qbvh::VertexFans, Vec<[i8; 3]>), PhysicsError> {
        // Only the cook's ordered weld resolves non-transitive proximity uniquely.
        let tree = VertexBvh::new(self.vertices, self.radii)?;
        if canon != self.weld_vertices(&tree)? {
            return Err(PhysicsError::BinaryMalformed);
        }
        self.topology(canon, normals, ghost_normals)
    }

    fn collapse_repeated_edges(
        &self,
        edges: &mut Vec<(u32, u32, u32)>,
        normal_at: impl Fn(usize) -> Vec3,
    ) -> Result<Vec<(u32, u32)>, PhysicsError> {
        // Both the reverse test and the fold angle depend on the actual
        // endpoints, their weld radii and the normal, not just the fan IDs.
        let bits = |p: Vec3| [p.x, p.y, p.z].map(|x| (x + 0.).to_bits());
        let key = |id: u32| {
            let (i, e) = (id as usize / 3, id as usize % 3);
            let corner = |k| {
                let (p, radius) = self.corner(i, k);
                (bits(p), radius.to_bits())
            };
            (corner(e), corner((e + 1) % 3), bits(normal_at(i)))
        };
        // Collapse both search directions. A real face cannot contain its
        // own reverse: the weld radius is at most 1% of its shortest edge.
        let mut copies = Vec::new();
        for group in edges.chunk_by_mut(|a, b| (a.0, a.1) == (b.0, b.1)) {
            if group.len() <= 4 || group[0].0 == group[0].1 {
                continue;
            }
            group.sort_unstable_by_key(|&(_, _, id)| (key(id), id));
            for same in group.chunk_by_mut(|a, b| key(a.2) == key(b.2)) {
                let representative = same[0].2;
                copies
                    .try_reserve(same.len() - 1)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                for (_, _, id) in &mut same[1..] {
                    if (*id as usize / 3) < self.indices.len() {
                        copies.push((*id, representative));
                    }
                    *id = u32::MAX;
                }
            }
            // Restore input order for equal dots and the cos == 1 early exit.
            group.sort_unstable();
        }
        edges.retain(|&(_, _, id)| id != u32::MAX);
        Ok(copies)
    }

    fn topology(
        &self,
        canon: Vec<u32>,
        normals: &[Vec3],
        ghost_normals: Vec<Vec3>,
    ) -> Result<(qbvh::VertexFans, Vec<[i8; 3]>), PhysicsError> {
        let (vertices, indices) = (self.vertices, self.indices);
        // The third field encodes the original face and corner.
        let mut edges = reserved(3 * (indices.len() + self.ghosts.len()))?;
        for (i, ids) in indices.iter().enumerate() {
            for k in 0..3 {
                edges.push((ids[k], ids[(k + 1) % 3], (3 * i + k) as u32));
            }
        }
        let mut ghost_ids = reserved(self.ghosts.len())?;
        if !self.ghosts.is_empty() {
            let halo = HaloIndex::build(self.vertices, self.radii, &canon, &edges)?;
            let mut cands = [Vec::new(), Vec::new(), Vec::new()];
            for &points in self.ghosts {
                ghost_ids.push(self.ghost_owners(&halo, &canon, points, &mut cands));
            }
        }
        for (u, v, _) in &mut edges {
            *u = canon[*u as usize];
            *v = canon[*v as usize];
        }
        for (i, ids) in ghost_ids.iter().enumerate() {
            for k in 0..3 {
                if let (Some(u), Some(v)) = (ids[k], ids[(k + 1) % 3]) {
                    edges.push((u, v, (3 * (indices.len() + i) + k) as u32));
                }
            }
        }
        edges.sort_unstable();
        let normal_at = |face: usize| {
            if face < indices.len() {
                normals[face]
            } else {
                ghost_normals[face - indices.len()]
            }
        };
        let copies = self.collapse_repeated_edges(&mut edges, normal_at)?;
        let mut adjacent = reserved(indices.len())?;
        adjacent.resize(indices.len(), [u32::MAX; 3]);
        let mut angles = reserved(indices.len())?;
        angles.resize(indices.len(), [0; 3]);
        // Bound pathological non-manifold "book-spine" fans (many distinct-normal
        // triangles sharing one undirected edge) to O(1) active-edge fallback,
        // matching Jolt MeshShape / Box3D while keeping small T-junction seams exact.
        const MAX_NON_MANIFOLD_PAIR_WORK: usize = 64;
        for fwd in edges.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
            let (u, v, _) = fwd[0];
            if u == v {
                continue;
            }
            let first = edges.partition_point(|&(a, b, _)| (a, b) < (v, u));
            let rev_len = edges[first..]
                .iter()
                .take_while(|&&(a, b, _)| (a, b) == (v, u))
                .count();
            if rev_len == 0 {
                continue;
            }
            if fwd.len().saturating_mul(rev_len) > MAX_NON_MANIFOLD_PAIR_WORK {
                continue;
            }
            let rev = &edges[first..first + rev_len];
            for &(_, _, id) in fwd {
                let (i, e) = (id as usize / 3, id as usize % 3);
                if i >= indices.len() {
                    continue;
                }
                let mut nearest = -2.;
                for &(_, _, other) in rev {
                    let (j, k) = (other as usize / 3, other as usize % 3);
                    if i == j || !self.reversed(i, e, j, k) {
                        continue;
                    }
                    // Shallowest continuation wins. Sorted corner IDs put real
                    // faces before ghosts and break normal ties by input order.
                    let normal = normal_at(j);
                    let cos = clamp_f32(normals[i].dot(normal), -1., 1.);
                    if cos > nearest {
                        nearest = cos;
                        adjacent[i][e] = j as u32;
                        let ids = indices[i];
                        let dir = vertices[ids[(e + 1) % 3] as usize] - vertices[ids[e] as usize];
                        angles[i][e] = dihedral(normals[i], normal, dir);
                        if cos == 1. {
                            break;
                        }
                    }
                }
            }
        }
        drop(edges);
        for (id, representative) in copies {
            let (i, e) = (id as usize / 3, id as usize % 3);
            let (j, k) = (representative as usize / 3, representative as usize % 3);
            adjacent[i][e] = adjacent[j][k];
            angles[i][e] = angles[j][k];
        }
        let fans = qbvh::VertexFans::build(indices, canon, &ghost_ids, adjacent, ghost_normals)?;
        Ok((fans, angles))
    }
}

impl TriMesh3d {
    /// Validates all references, drops zero-area faces and bakes sorted edge adjacency.
    pub fn try_new(vertices: Vec<Vec3>, indices: Vec<[u32; 3]>) -> Result<Self, PhysicsError> {
        Self::try_new_with_ghost_halo(vertices, indices, Vec::new())
    }
    /// Bakes oppositely wound neighbors sharing local endpoint coordinates (including UV-split
    /// duplicate vertices within local weld tolerance). Ghost faces participate only in
    /// adjacency. At non-manifold edges the largest normal dot product wins, with real faces
    /// then input order breaking ties.
    pub fn try_new_with_ghost_halo(
        mut vertices: Vec<Vec3>,
        mut indices: Vec<[u32; 3]>,
        mut ghosts: Vec<[Vec3; 3]>,
    ) -> Result<Self, PhysicsError> {
        for v in vertices.iter_mut().chain(ghosts.iter_mut().flatten()) {
            if !(v.abs() * 2.0).is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            *v = v.flush_subnormal();
        }
        if indices.len() > CHILD_INDEX_MASK as usize
            || vertices.len() > u32::MAX as usize
            || ghosts.len() > CHILD_INDEX_MASK as usize
        {
            return Err(PhysicsError::CapacityExceeded);
        }
        // Reserve headroom for the cooked u32 directory and 32-bit Vec limits.
        let upper = 256
            + vertices.len() as u64 * 20
            + indices.len() as u64 * 256
            + ghosts.len() as u64 * 64;
        if upper > u32::MAX as u64 || upper > isize::MAX as u64 {
            return Err(PhysicsError::CapacityExceeded);
        }
        if indices
            .iter()
            .flatten()
            .any(|&i| i as usize >= vertices.len())
        {
            return Err(PhysicsError::DegenerateShape);
        }
        let original_count = indices.len();
        let mut normals = Vec::new();
        let mut leaves = Vec::new();
        let mut originals = Vec::new();
        let mut next_id = 0;
        let mut radii = vec![f64::INFINITY; vertices.len()];
        indices.retain(|&ids| {
            let original = next_id;
            next_id += 1;
            let [a, b, c] = ids.map(|i| vertices[i as usize]);
            let normal = triangle_normal([a, b, c]);
            if normal == Vec3::ZERO {
                return false;
            }
            accumulate_weld_radii(&mut radii, ids, [a, b, c]);
            let tri = normals.len();
            normals.push(normal);
            originals.push(original);
            leaves.push((tri as u32, Aabb3::new(a.min(b).min(c), a.max(b).max(c))));
            true
        });
        if normals.is_empty() {
            return Err(PhysicsError::DegenerateShape);
        }
        if normals.iter().any(|n| !n.is_finite()) {
            return Err(PhysicsError::NonFinite);
        }
        let weld = WeldGeometry {
            vertices: &vertices,
            radii: &radii,
            indices: &indices,
            ghosts: &ghosts,
        };
        let mut ghost_normals = reserved(ghosts.len())?;
        for &points in &ghosts {
            let normal = triangle_normal(points);
            if normal == Vec3::ZERO {
                return Err(PhysicsError::DegenerateShape);
            }
            ghost_normals.push(normal);
        }
        let tree = VertexBvh::new(weld.vertices, weld.radii)?;
        let canon = weld.weld_vertices(&tree)?;
        let (fans, edge_angles) = weld.topology(canon, &normals, ghost_normals)?;
        let accel = Arc::new(qbvh::Accel::build(
            &mut leaves,
            &vertices,
            &indices,
            &normals,
            &edge_angles,
            fans,
        ));
        Ok(Self {
            originals,
            ghosts,
            vertices,
            indices,
            normals,
            edge_angles,
            accel,
            back_face_mode: BackFaceMode::CollideWithBackFaces,
            material_ids: Arc::default(),
            original_count,
        })
    }
    /// Returns a shallow clone sharing cooked buffers with a different back-face policy.
    pub fn with_back_face_mode(&self, mode: BackFaceMode) -> Self {
        let mut copy = self.clone();
        copy.back_face_mode = mode;
        copy
    }
    /// Default back-face collision policy for this mesh.
    pub fn back_face_mode(&self) -> BackFaceMode {
        self.back_face_mode
    }
    /// Original input triangle ordinal before degenerate face removal.
    pub fn original_subshape_id(&self, compacted_tri: u32) -> Option<u32> {
        self.originals.get(compacted_tri as usize).copied()
    }
    /// Returns the local winding normal and material for a contact's original
    /// triangle ID (e.g. subshape_b). Removed faces and unknown IDs have no surface.
    pub fn surface_by_subshape(&self, id: u32) -> Option<(Vec3, u16)> {
        let index = if self.originals.len() == self.original_count {
            let index = id as usize;
            if index >= self.originals.len() {
                return None;
            }
            debug_assert_eq!(self.originals[index], id);
            index
        } else {
            self.originals.binary_search(&id).ok()?
        };
        Some((self.normals[index], self.triangle_material(id)))
    }
    /// Sets one material ID for each original input triangle.
    pub fn with_triangle_materials(mut self, materials: Vec<u16>) -> Result<Self, PhysicsError> {
        if materials.len() != self.original_count {
            return Err(PhysicsError::DegenerateShape);
        }
        self.material_ids = Arc::new(materials);
        Ok(self)
    }
    /// Returns the material for an original input triangle, or zero when absent.
    pub fn triangle_material(&self, original_tri_id: u32) -> u16 {
        self.material_ids
            .get(original_tri_id as usize)
            .copied()
            .unwrap_or(0)
    }
    /// Material IDs in original input order, or an empty slice when absent.
    pub fn triangle_materials(&self) -> &[u16] {
        &self.material_ids
    }
    pub(crate) fn copy_face_metadata(&mut self, source: &Self) {
        self.originals.clone_from(&source.originals);
        self.original_count = source.original_count;
        self.material_ids.clone_from(&source.material_ids);
    }
    /// Rebuild edge codes for the currently resident subset of a streamed halo.
    pub fn with_active_halo(&self, ghosts: Vec<[Vec3; 3]>) -> Result<Self, PhysicsError> {
        let mut mesh =
            Self::try_new_with_ghost_halo(self.vertices.clone(), self.indices.clone(), ghosts)?;
        mesh.copy_face_metadata(self);
        mesh.back_face_mode = self.back_face_mode;
        Ok(mesh)
    }
    /// Non-colliding adjacency supplied at cook time.
    pub fn ghost_halo(&self) -> &[[Vec3; 3]] {
        &self.ghosts
    }
    /// Original vertex positions.
    pub fn vertices(&self) -> &[Vec3] {
        &self.vertices
    }
    /// Compacted triangle index triples.
    pub fn indices(&self) -> &[[u32; 3]] {
        &self.indices
    }
    /// Unit normals following vertex winding.
    pub fn normals(&self) -> &[Vec3] {
        &self.normals
    }
    /// Per-edge codes for 01, 12, 20. Zero denotes an open or reversed edge,
    /// -1 a smooth seam, positive codes convex folds and codes below -1 concave folds.
    pub fn edge_angles(&self) -> &[[i8; 3]] {
        &self.edge_angles
    }
    /// Exact local bounds of retained faces, excluding unreferenced vertices and ghosts.
    pub fn local_bounds(&self) -> Aabb3 {
        self.accel.bounds
    }
    /// Visits compact triangle indices whose local AABBs overlap the closed query box.
    pub fn query_aabb_triangles(
        &self,
        bounds: Aabb3,
        mode: baryx_foundation::simd::SimdMode,
        mut visit: impl FnMut(u32),
    ) {
        if bounds.intersects(self.local_bounds()) {
            self.visit_packets(bounds, mode, false, None, |face| visit(face.tri_idx));
        }
    }
    /// Returns `true` if any triangle's local AABB and plane slab overlap the closed query box.
    pub fn overlaps_local_aabb(&self, area: Aabb3, mode: baryx_foundation::simd::SimdMode) -> bool {
        area.intersects(self.local_bounds()) && self.accel.overlaps_aabb(area, mode)
    }
    /// Whether the front side of this edge may contribute a distinct collision normal. Invalid indices return false.
    pub fn is_edge_active(&self, tri_idx: usize, edge_idx: usize) -> bool {
        self.edge_angles
            .get(tri_idx)
            .and_then(|row| row.get(edge_idx))
            .is_some_and(|&code| code >= 0)
    }
    pub(crate) fn triangle(&self, i: usize) -> [Vec3; 3] {
        self.indices[i].map(|id| self.vertices[id as usize])
    }
    /// Tests the vertex support cone and the normal arcs of convex ridges
    /// incident on compacted triangle `tri_idx` corner `corner`.
    pub(crate) fn is_in_vertex_cone(
        &self,
        compacted_tri: u32,
        corner: usize,
        outward_normal: Vec3,
        backside: bool,
    ) -> bool {
        self.accel
            .is_in_vertex_cone(self, compacted_tri, corner, outward_normal, backside)
    }
}
pub(crate) fn triangle_normal(points: [Vec3; 3]) -> Vec3 {
    unit(area_vector(points))
}
pub(crate) fn area_vector(points: [Vec3; 3]) -> DVec3 {
    // Minimize the product of the incident lengths (largest sine). A coordinate
    // tie break is independent of vertex indices and works for unindexed halos.
    let v = points.map(wide);
    let mut best = f64::INFINITY;
    let mut key = [u32::MAX; 3];
    let mut normal = DVec3::ZERO;
    for (i, p) in points.into_iter().enumerate() {
        let a = v[(i + 1) % 3] - v[i];
        let b = v[(i + 2) % 3] - v[i];
        let cost = a.length_squared() * b.length_squared();
        let bits = [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
        if (cost, bits) < (best, key) {
            best = cost;
            key = bits;
            normal = a.cross(b);
        }
    }
    normal
}
pub(crate) fn dihedral(a: Vec3, b: Vec3, dir: Vec3) -> i8 {
    let cos = clamp_f32(a.dot(b), -1.0, 1.0);
    let turn = wide(a).cross(wide(b)).dot(wide(dir));
    if cos >= 0.996 {
        -1
    } else if cos <= -0.999848 {
        0
    } else {
        let angle = (acos(cos) * (126.0 / core::f32::consts::PI)) as i8 + 1;
        if turn < 0.0 { -angle } else { angle }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum EdgeFilterResult {
    Keep,
    SnapToFace,
    Skip,
}
#[derive(Clone, Copy, Default)]
pub(crate) struct SurfaceTriangle {
    pub vertices: [Vec3; 3],
    pub normal: Vec3,
    pub angles: [i8; 3],
    pub id: u32,
    pub tri_idx: u32,
}
impl SurfaceTriangle {
    fn barycentric(&self, p: Vec3) -> [f64; 3] {
        let [a, b, c] = self.vertices.map(wide);
        let n = wide(self.normal);
        let p = wide(p);
        let area = (b - a).cross(c - a).dot(n);
        [(b, c), (c, a), (a, b)].map(|(x, y)| (y - x).cross(p - x).dot(n) / area)
    }
    pub(crate) fn contains_projection(&self, p: Vec3) -> bool {
        self.barycentric(p).iter().all(|&w| w >= -1.0e-6)
    }
    // Measure distance in the face plane. Cap the physical band on tiny
    // features so that a short edge still has a distinct interior.
    fn feature_band_sq(&self) -> f64 {
        let [a, b, c] = self.vertices.map(wide);
        let shortest_sq = min_f64(
            (a - b).length_squared(),
            min_f64((b - c).length_squared(), (c - a).length_squared()),
        );
        let slop = f64::from(crate::MIN_SHAPE_THICKNESS_3D) * 0.02;
        min_f64(slop * slop, 1e-4 * shortest_sq)
    }
    #[cfg(test)]
    pub(crate) fn vertex_corner(&self, p: Vec3) -> Option<usize> {
        self.corner_within(p, self.feature_band_sq())
    }
    fn corner_within(&self, p: Vec3, band_sq: f64) -> Option<usize> {
        self.vertices.iter().position(|&v| {
            (wide(p) - wide(v))
                .cross(wide(self.normal))
                .length_squared()
                <= band_sq
        })
    }
    /// Classifies an outward contact normal (triangle-to-body, in triangle local space) against
    /// this triangle's baked edge dihedrals and vertex Voronoi cones.
    #[cfg(test)]
    pub(crate) fn classify_contact_normal(
        &self,
        p: Vec3,
        outward_normal: Vec3,
        backside: bool,
    ) -> EdgeFilterResult {
        self.classify_contact_normal_with_corner(p, outward_normal, backside)
            .0
    }
    /// Classifies an outward contact normal (triangle-to-body, in triangle local space) against
    /// this triangle's baked edge dihedrals and vertex Voronoi cones, also returning the matched
    /// corner index when `p` lies within the vertex feature band.
    pub(crate) fn classify_contact_normal_with_corner(
        &self,
        p: Vec3,
        outward_normal: Vec3,
        backside: bool,
    ) -> (EdgeFilterResult, Option<usize>) {
        const NEIGHBOR_TOL: f32 = 0.0175;
        let band_sq = self.feature_band_sq();
        let corner = self.corner_within(p, band_sq);
        let (edges, edge_count) = if let Some(i) = corner {
            ([i, (i + 2) % 3], 2)
        } else {
            let Some(i) = (0..3).find(|&i| {
                let start = wide(self.vertices[i]);
                let edge = wide(self.vertices[(i + 1) % 3]) - start;
                let side = edge.cross(wide(p) - start).dot(wide(self.normal));
                let along = edge.dot(wide(p) - start);
                (0. ..=edge.length_squared()).contains(&along)
                    && side * side <= band_sq * edge.length_squared()
            }) else {
                return (EdgeFilterResult::Keep, None);
            };
            ([i, 0], 1)
        };
        let n_face = if backside { -self.normal } else { self.normal };
        let mut any_active = false;
        let mut violated_convex = false;
        let mut violated_inactive = false;

        for &e in &edges[..edge_count] {
            let code = self.angles[e];
            let eff = if code == 0 || code == -1 {
                code
            } else if backside {
                -code
            } else {
                code
            };
            let raw_edge = (self.vertices[(e + 1) % 3] - self.vertices[e]).normalize_or_zero();
            if raw_edge == Vec3::ZERO {
                continue;
            }
            let d_edge = if backside { -raw_edge } else { raw_edge };
            let out_in_plane = d_edge.cross(n_face);

            if eff == 0 {
                // Open boundary or back-to-back fold: unrestricted active edge.
                any_active = true;
            } else if eff < 0 {
                // Smooth seam (-1) or concave fold (< -1).
                if edge_count == 1 || outward_normal.dot(out_in_plane) > NEIGHBOR_TOL {
                    violated_inactive = true;
                }
            } else {
                // Active convex fold: reconstruct neighbor tangent from stored dihedral magnitude.
                any_active = true;
                let theta = (eff as f32) * (core::f32::consts::PI / 126.0);
                let (sin_t, cos_t) = sin_cos(theta);
                let t_neighbor = out_in_plane * cos_t - n_face * sin_t;
                if outward_normal.dot(t_neighbor) > NEIGHBOR_TOL {
                    violated_convex = true;
                }
            }
        }

        let res = if !any_active || violated_inactive {
            EdgeFilterResult::SnapToFace
        } else if violated_convex {
            EdgeFilterResult::Skip
        } else {
            EdgeFilterResult::Keep
        };
        (res, corner)
    }
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    std::thread_local! {
        pub(super) static REVERSE_COMPARISONS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
        pub(super) static VERTEX_BVH_VISITS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    }

    #[test]
    fn repeated_opposite_faces_share_reverse_edge_searches() {
        const N: usize = 512;
        let mut indices = vec![[0, 1, 2]; N];
        indices.resize(2 * N, [1, 0, 2]);
        REVERSE_COMPARISONS.set(0);
        let mesh = TriMesh3d::try_new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], indices).unwrap();
        let comparisons = REVERSE_COMPARISONS.get();
        assert_eq!(comparisons, 6, "one search per directed edge");
        for (i, &neighbors) in mesh.accel.fans.adjacent.iter().enumerate() {
            assert_eq!(neighbors, [if i < N { N as u32 } else { 0 }; 3]);
            assert_eq!(mesh.edge_angles[i], [0; 3]);
        }
    }

    #[test]
    fn non_manifold_book_spine_degrades_to_active_edges_in_linear_time() {
        const PAGES: usize = 64;
        let mut vertices = vec![Vec3::ZERO, Vec3::X];
        let mut indices = Vec::with_capacity(2 * PAGES);
        for p in 0..PAGES {
            let angle = (p as f32 + 0.5) * (core::f32::consts::PI / PAGES as f32);
            let (s, c) = sin_cos(angle);
            let r_fwd = 1.0 + 0.02 * p as f32;
            let apex = vertices.len() as u32;
            vertices.push(Vec3::new(0.5, r_fwd * c, r_fwd * s));
            indices.push([0, 1, apex]);
            let r_rev = 1.01 + 0.02 * p as f32;
            let opp_apex = vertices.len() as u32;
            vertices.push(Vec3::new(0.5, -r_rev * c, -r_rev * s));
            indices.push([1, 0, opp_apex]);
        }
        REVERSE_COMPARISONS.set(0);
        let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
        assert_eq!(
            REVERSE_COMPARISONS.get(),
            0,
            "pathological non-manifold book-spine must bypass quadratic pairwise matching"
        );
        assert!(mesh.edge_angles.iter().all(|a| a[0] == 0));
    }

    #[test]
    fn repeated_edges_prefer_the_shallowest_fold_then_lowest_corner() {
        let vertices = vec![
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            -Vec3::Y - Vec3::Z,
            -Vec3::Y + Vec3::Z,
        ];
        // Two opposite folds have equal normal dots. Their signed angles differ.
        for [first, second] in [[4, 5], [5, 4]] {
            let mut faces = vec![[0, 1, 2]; 5];
            faces.extend([
                [1, 0, 3],
                [1, 0, first],
                [1, 0, second],
                [1, 0, second],
                [1, 0, first],
            ]);
            let mesh = TriMesh3d::try_new(vertices.clone(), faces).unwrap();
            let angle = dihedral(Vec3::Z, mesh.normals[6], Vec3::X);
            assert_ne!(angle, dihedral(Vec3::Z, mesh.normals[7], Vec3::X));
            for i in 0..5 {
                assert_eq!(mesh.accel.fans.adjacent[i][0], 6);
                assert_eq!(mesh.edge_angles[i][0], angle);
            }
        }
    }

    #[test]
    fn planar_wall_weld_candidates_stay_local() {
        // Count the actual candidate visits instead of using a wall-clock limit.
        let vertices: Vec<_> = (0..3600)
            .map(|i| Vec3::new(0., (i / 60) as f32, (i % 60) as f32))
            .collect();
        let radii = vec![1e-5; vertices.len()];
        let weld = WeldGeometry {
            vertices: &vertices,
            radii: &radii,
            indices: &[],
            ghosts: &[],
        };
        let tree = VertexBvh::new(weld.vertices, weld.radii).unwrap();
        let visits: usize = vertices.iter().map(|&p| tree.nearby(p).count()).sum();
        assert_eq!(visits, vertices.len());
    }

    #[test]
    fn invalid_faces_and_compacted_ids() {
        let v = vec![Vec3::ZERO, Vec3::X, Vec3::Z];
        for faces in [
            vec![],
            vec![[0, 1, 3]],
            vec![[1, 1, 1]],
            vec![[0, 1, 2], [0, 2, u32::MAX]],
        ] {
            assert!(matches!(
                TriMesh3d::try_new(v.clone(), faces),
                Err(PhysicsError::DegenerateShape)
            ))
        }
        let mut bad = v.clone();
        bad.push(Vec3::splat(f32::NAN));
        assert!(matches!(
            TriMesh3d::try_new(bad, vec![[0, 1, 2]]),
            Err(PhysicsError::NonFinite)
        ));
        let m = TriMesh3d::try_new(v, vec![[0, 0, 1], [0, 2, 1]]).unwrap();
        assert_eq!(m.accel.packets.len(), 1);
        assert_eq!(m.accel.packets[0].ids[0], 0);
        assert_eq!(m.normals(), &[Vec3::Y]);
        let m = m.with_triangle_materials(vec![7, 31]).unwrap();
        assert_eq!(m.surface_by_subshape(0), None);
        assert_eq!(m.surface_by_subshape(1), Some((Vec3::Y, 31)));
        assert_eq!(m.surface_by_subshape(u32::MAX), None);
        assert!(!m.is_edge_active(0, 3));
        assert!(!m.is_edge_active(usize::MAX, 0));
    }
    #[test]
    fn saddle_keeps_ridge_arc_but_rejects_valley_and_ghost_intrusions() {
        let o = Vec3::ZERO;
        let ridge = Vec3::Z;
        let ramp = Vec3::Y - Vec3::Z;
        for height in [-0.5, 0.5] {
            let right = Vec3::X + Vec3::Y * height;
            let left = -Vec3::X + Vec3::Y * height;
            let v = vec![o, ridge, right, left, ramp];
            let all =
                TriMesh3d::try_new(v.clone(), vec![[0, 1, 2], [1, 0, 3], [0, 2, 4], [0, 4, 3]])
                    .unwrap();
            let halo = TriMesh3d::try_new_with_ghost_halo(
                v,
                vec![[0, 1, 2]],
                vec![[ridge, o, left], [o, right, ramp], [o, ramp, left]],
            )
            .unwrap();
            for mesh in [all, halo] {
                assert_eq!(mesh.is_in_vertex_cone(0, 0, Vec3::Y, false), height < 0.);
                assert_eq!(mesh.is_in_vertex_cone(0, 0, -Vec3::Y, true), height > 0.);
                assert!(!mesh.is_in_vertex_cone(0, 0, Vec3::X, false));
                if height < 0. {
                    use baryx_foundation::{math::Transform3, simd::SimdMode};
                    let sphere = crate::Shape3d::Sphere(crate::Sphere3d::try_new(0.5).unwrap());
                    let mut out = Vec::new();
                    crate::collide_shape_trimesh_3d(
                        &sphere,
                        Transform3 {
                            p: Vec3::Y * 0.49,
                            ..Transform3::IDENTITY
                        },
                        &mesh,
                        Transform3::IDENTITY,
                        0.,
                        SimdMode::Scalar4,
                        &mut out,
                    );
                    assert!(out.iter().any(|m| m.normal.y < -0.9999), "{out:?}");
                }
            }
        }
        let mesh = TriMesh3d::try_new(vec![o, ridge, Vec3::X], vec![[0, 1, 2]]).unwrap();
        assert!(mesh.is_in_vertex_cone(0, 0, Vec3::Y, false));
        let halo = mesh.with_active_halo(vec![[o, ramp, -Vec3::X]]).unwrap();
        assert!(!halo.is_in_vertex_cone(0, 0, Vec3::Y, false));
    }

    #[test]
    fn local_weld_scale_survives_unrelated_detail_and_halos() {
        let a = Vec3::X * 100.;
        let b = a + Vec3::Z;
        let offset = Vec3::X * (100_f32.next_up() - 100.);
        let other = [b + offset, a + offset, a - Vec3::X];
        let mut v = vec![
            a,
            b,
            a + Vec3::X,
            Vec3::ZERO,
            Vec3::X * 0.01,
            Vec3::Z * 0.01,
        ];
        let mut ids = vec![[0, 1, 2], [3, 4, 5]];
        let halo = TriMesh3d::try_new_with_ghost_halo(v.clone(), ids.clone(), vec![other]).unwrap();
        assert_eq!(halo.edge_angles()[0][0], -1);
        v.extend(other);
        ids.push([6, 7, 8]);
        let mesh = TriMesh3d::try_new(v, ids).unwrap();
        assert_eq!(mesh.edge_angles()[0][0], -1);
        assert_eq!(mesh.edge_angles()[2][0], -1);
        assert_eq!(mesh.edge_angles()[1], [0; 3]);
    }

    #[test]
    fn concave_fold_is_inactive_convex_fold_and_boundary_are_active() {
        let v = vec![Vec3::ZERO, Vec3::Z, Vec3::X, Vec3::Y, -Vec3::Y, -Vec3::X];
        for (k, active) in [(3, false), (4, true)] {
            let mesh = TriMesh3d::try_new(v.clone(), vec![[0, 1, 2], [1, 0, k]]).unwrap();
            assert_eq!(mesh.is_edge_active(0, 0), active);
            assert_eq!(mesh.is_edge_active(1, 0), active);
            assert!(mesh.is_edge_active(1, 1));
        }
        for faces in [
            vec![[0, 1, 2], [1, 0, 4], [1, 0, 5]],
            vec![[0, 1, 2], [1, 0, 5], [1, 0, 4]],
        ] {
            let mesh = TriMesh3d::try_new(v.clone(), faces).unwrap();
            assert_eq!(mesh.edge_angles()[0], [-1, 0, 0]);
        }
    }

    #[test]
    fn weld_boxes_survive_mixed_scales_and_far_coordinates() {
        let mut vertices: Vec<_> = (0..3600)
            .map(|i| Vec3::new(0., (i / 60) as f32, (i % 60) as f32))
            .collect();
        let mut radii = vec![1e-5; vertices.len()];
        for tri in [
            [Vec3::X * 1e30, Vec3::Y * 1e30, Vec3::Z * 1e30],
            [
                Vec3::X * 1e15,
                Vec3::new(1e15, 1e-10, 0.),
                Vec3::new(1e15, 0., 1e-10),
            ],
        ] {
            vertices.extend(tri);
            radii.extend(weld_radii(tri));
        }
        let tree = VertexBvh::new(&vertices, &radii).unwrap();
        for (i, &p) in vertices.iter().enumerate() {
            assert!(tree.nearby(p).eq([i as u32]));
        }
    }
    #[test]
    fn duplicate_ghosts_share_the_real_destination_index() {
        let vertices = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
        let m = TriMesh3d::try_new_with_ghost_halo(
            vertices,
            vec![[0, 1, 2]; 50000],
            vec![[Vec3::X, Vec3::ZERO, -Vec3::Y]; 50000],
        )
        .unwrap();
        assert!(m.edge_angles.iter().all(|a| a[0] == -1));
    }
    #[test]
    fn seam_filter_uses_physical_distance_at_both_terrain_and_detail_scale() {
        for scale in [0.01, 1000.] {
            let tri = SurfaceTriangle {
                vertices: [Vec3::ZERO, Vec3::X * scale, Vec3::Y * scale],
                normal: Vec3::Z,
                angles: [-1, 0, 0],
                ..Default::default()
            };
            let classify =
                |d| tri.classify_contact_normal(Vec3::new(scale * 0.5, d, 0.), -Vec3::Y, false);
            assert_ne!(classify(0.00005), EdgeFilterResult::Keep);
            assert_eq!(classify(0.001), EdgeFilterResult::Keep);
            assert_eq!(tri.vertex_corner(Vec3::X * 0.00005), Some(0));
            assert_eq!(tri.vertex_corner(Vec3::X * 0.001), None);
        }
    }

    #[test]
    fn mixed_big_and_tiny_weld_radii_stay_linearithmic() {
        // Exact P0-1 adversarial fixture: 2,000 big vertices at origin (r ~ 1e-5) +
        // 2,000 separated tiny triangles at x in [1e-7, 9e-6] (r ~ 1e-10).
        const N: usize = 2_000;
        let mut vertices = Vec::with_capacity(N * 3 + N * 3);
        let mut indices = Vec::with_capacity(N * 2);
        for i in 0..N {
            let base = vertices.len() as u32;
            let z = i as f32 * 0.01;
            vertices.push(Vec3::ZERO);
            vertices.push(Vec3::new(1.0, 0.0, z));
            vertices.push(Vec3::new(0.0, 1.0, z));
            indices.push([base, base + 1, base + 2]);
        }
        for i in 0..N {
            let base = vertices.len() as u32;
            let x = 1e-7 + (i as f32) * (8.9e-6 / N as f32);
            vertices.push(Vec3::new(x, 0.0, 0.0));
            vertices.push(Vec3::new(x + 1e-8, 0.0, 0.0));
            vertices.push(Vec3::new(x, 1e-8, 0.0));
            indices.push([base, base + 1, base + 2]);
        }
        VERTEX_BVH_VISITS.set(0);
        let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
        let visits = VERTEX_BVH_VISITS.get();
        assert_eq!(mesh.indices.len(), N * 2);
        // Quadratic would exceed 4,000,000 visits; symmetric pruning + remaining count stays O(V log V).
        assert!(
            visits < 250_000,
            "mixed weld radii caused excessive VertexBvh visits: {visits}"
        );
    }

    #[test]
    fn ghost_owners_avoid_quadratic_star_hub_and_coincident_vertex_scans() {
        // Exact P0-2 adversarial fixtures:
        // (1) Star hub: 2,000 real triangles sharing origin + 2,000 ghosts touching origin.
        const N: usize = 2_000;
        let mut verts = Vec::with_capacity(N + 2);
        verts.push(Vec3::ZERO);
        for k in 0..=N {
            let a = (k as f32) * (core::f32::consts::TAU / (N + 1) as f32);
            let (s, c) = sin_cos(a);
            verts.push(Vec3::new(c, s, 0.0));
        }
        let real: Vec<[u32; 3]> = (1..=N as u32).map(|k| [0, k, k + 1]).collect();
        let ghosts: Vec<[Vec3; 3]> = (1..=N)
            .map(|k| [verts[k + 1], Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)])
            .collect();
        VERTEX_BVH_VISITS.set(0);
        let star = TriMesh3d::try_new_with_ghost_halo(verts, real, ghosts).unwrap();
        assert_eq!(star.indices.len(), N);
        assert!(VERTEX_BVH_VISITS.get() < 250_000);

        // (2) Coincident real vertices: 2,000 distinct indices all at origin + 2,000 ghosts.
        let mut c_verts = Vec::with_capacity(N * 3);
        let mut c_real = Vec::with_capacity(N);
        for i in 0..N {
            let base = c_verts.len() as u32;
            c_verts.push(Vec3::ZERO);
            c_verts.push(Vec3::new(1.0, 0.0, i as f32 * 0.01));
            c_verts.push(Vec3::new(0.0, 1.0, i as f32 * 0.01));
            c_real.push([base, base + 1, base + 2]);
        }
        let c_ghosts = vec![[Vec3::X, Vec3::ZERO, -Vec3::Y]; N];
        VERTEX_BVH_VISITS.set(0);
        let cloud = TriMesh3d::try_new_with_ghost_halo(c_verts, c_real, c_ghosts).unwrap();
        assert_eq!(cloud.indices.len(), N);
        assert!(
            VERTEX_BVH_VISITS.get() < 250_000,
            "coincident real vertices caused excessive halo visits: {}",
            VERTEX_BVH_VISITS.get()
        );
    }
}
