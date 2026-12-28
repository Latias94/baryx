//! Indexed triangle surfaces with baked active edges and a local-space BVH4.
use crate::BackFaceMode;
use crate::precision::{sqrt, unit, wide};
use alloc::{sync::Arc, vec, vec::Vec};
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
    pub(crate) material_ids: Arc<[u16]>,
    pub(crate) original_count: usize,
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

pub(crate) fn coincident((a, ra): (Vec3, f64), (b, rb): (Vec3, f64)) -> bool {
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
impl WeldGeometry<'_> {
    pub(crate) fn vertex_order(&self, order: &mut Vec<u32>) {
        let vertices = self.vertices;
        order.extend((0..vertices.len() as u32).filter(|&i| self.radii[i as usize].is_finite()));
        order.sort_unstable_by(|&a, &b| {
            let va = vertices[a as usize];
            let vb = vertices[b as usize];
            (va.x + 0.0)
                .total_cmp(&(vb.x + 0.0))
                .then((va.y + 0.0).total_cmp(&(vb.y + 0.0)))
                .then((va.z + 0.0).total_cmp(&(vb.z + 0.0)))
                .then(a.cmp(&b))
        });
    }

    // Match real coordinates before mapping to a fan. A short ghost edge can
    // resolve two real vertices that welded together at their coarser scale.
    pub(crate) fn ghost_owner(
        &self,
        order: &[u32],
        canon: &[u32],
        corner: (Vec3, f64),
    ) -> Option<u32> {
        let (v, tol) = corner;
        let x = f64::from(v.x);
        let start = order.partition_point(|&i| x - f64::from(self.vertices[i as usize].x) > tol);
        order[start..]
            .iter()
            .map(|&i| i as usize)
            .take_while(|&i| f64::from(self.vertices[i].x) - x <= tol)
            .filter(|&i| coincident(corner, (self.vertices[i], self.radii[i])))
            .min_by_key(|&i| {
                (wide(self.vertices[i]) - wide(v))
                    .length_squared()
                    .to_bits()
            })
            .map(|i| canon[i])
    }

    pub(crate) fn corner(&self, face: usize, k: usize) -> (Vec3, f64) {
        if let Some(ids) = self.indices.get(face) {
            let i = ids[k] as usize;
            (self.vertices[i], self.radii[i])
        } else {
            let points = self.ghosts[face - self.indices.len()];
            (points[k], weld_radii(points)[k])
        }
    }
    pub(crate) fn reversed(&self, i: usize, e: usize, j: usize, k: usize) -> bool {
        coincident(self.corner(i, e), self.corner(j, (k + 1) % 3))
            && coincident(self.corner(i, (e + 1) % 3), self.corner(j, k))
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
            if !v.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            *v = v.flush_subnormal();
        }
        if vertices.iter().any(|v| !(v.abs() * 2.0).is_finite()) {
            return Err(PhysicsError::NonFinite);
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
        // Coordinate-keyed spatial vertex clustering welds UV/normal-split duplicate vertices
        // for edge adjacency without mutating the caller's vertex or index buffers.
        // Unreferenced vertices must not become weld representatives.
        let weld_geometry = WeldGeometry {
            vertices: &vertices,
            radii: &radii,
            indices: &indices,
            ghosts: &ghosts,
        };
        let mut order = Vec::with_capacity(vertices.len());
        weld_geometry.vertex_order(&mut order);
        let mut canon = vec![u32::MAX; vertices.len()];
        for i in 0..order.len() {
            let vi = order[i] as usize;
            if canon[vi] != u32::MAX {
                continue;
            }
            let cid = order[i];
            canon[vi] = cid;
            let pi = wide(vertices[vi]);
            let mut j = i + 1;
            while j < order.len() {
                let vj = order[j] as usize;
                let pj = wide(vertices[vj]);
                if pj.x - pi.x > radii[vi] {
                    break;
                }
                if canon[vj] == u32::MAX
                    && coincident((vertices[vi], radii[vi]), (vertices[vj], radii[vj]))
                {
                    canon[vj] = cid;
                }
                j += 1;
            }
        }
        let mut edges = Vec::with_capacity(indices.len() * 3);
        for (tri, &ids) in indices.iter().enumerate() {
            for e in 0..3 {
                let (u, v) = (ids[e], ids[(e + 1) % 3]);
                let (cu, cv) = (canon[u as usize], canon[v as usize]);
                if cu != cv {
                    edges.push(((cu.min(cv), cu.max(cv)), tri, e, cu < cv, u, v));
                }
            }
        }
        let mut edge_angles = vec![[0; 3]; indices.len()];
        let mut halo = alloc::collections::BTreeMap::new();
        let mut ghost_ids = Vec::with_capacity(ghosts.len());
        if !ghosts.is_empty() {
            for &points in &ghosts {
                let normal = triangle_normal(points);
                if normal == Vec3::ZERO {
                    return Err(PhysicsError::DegenerateShape);
                }
                let j = normals.len();
                normals.push(normal);
                let tolerances = weld_radii(points);
                let ids: [_; 3] = core::array::from_fn(|k| {
                    weld_geometry.ghost_owner(&order, &canon, (points[k], tolerances[k]))
                });
                ghost_ids.push(ids);
                for e in 0..3 {
                    if let (Some(u), Some(v)) = (ids[(e + 1) % 3], ids[e]) {
                        halo.entry((u, v)).or_insert_with(Vec::new).push((j, e));
                    }
                }
            }
        }
        let mut adjacent = vec![[u32::MAX; 3]; indices.len()];
        edges.sort_unstable();
        for group in edges.chunk_by(|a, b| a.0 == b.0) {
            for &(_, i, e, forward, u, v) in group {
                let dir = vertices[v as usize] - vertices[u as usize];
                // Only oppositely wound neighbors bound an exterior sector. At T-junctions
                // prefer the shallowest continuation, so a branch cannot activate a flat seam.
                let mut nearest = -2.0;
                let local = group
                    .iter()
                    .filter_map(|&(_, j, k, other, _, _)| (forward != other).then_some((j, k)));
                let neighbors = halo.get(&(canon[u as usize], canon[v as usize]));
                for (j, k) in local.chain(neighbors.into_iter().flatten().copied()) {
                    if !weld_geometry.reversed(i, e, j, k) {
                        continue;
                    }
                    let cos = clamp_f32(normals[i].dot(normals[j]), -1.0, 1.0);
                    if cos <= nearest {
                        continue;
                    }
                    nearest = cos;
                    adjacent[i][e] = j as u32;
                    edge_angles[i][e] = dihedral(normals[i], normals[j], dir);
                }
            }
        }

        let accel = Arc::new(qbvh::Accel::build(
            &mut leaves,
            &vertices,
            &indices,
            &normals,
            &edge_angles,
            qbvh::VertexFans::build(
                &indices,
                canon,
                &ghost_ids,
                adjacent,
                &normals[indices.len()..],
            ),
        ));
        normals.truncate(indices.len());
        Ok(Self {
            originals,
            ghosts,
            vertices,
            indices,
            normals,
            edge_angles,
            accel,
            back_face_mode: BackFaceMode::CollideWithBackFaces,
            material_ids: Arc::from([]),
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
        let index = self.originals.binary_search(&id).ok()?;
        Some((self.normals[index], self.triangle_material(id)))
    }
    /// Sets one material ID for each original input triangle.
    pub fn with_triangle_materials(mut self, materials: Vec<u16>) -> Result<Self, PhysicsError> {
        if materials.len() != self.original_count {
            return Err(PhysicsError::DegenerateShape);
        }
        self.material_ids = Arc::from(materials);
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
    /// Returns the corner index (`0..3`) if `p` lies within vertex tolerance of a triangle vertex.
    pub(crate) fn vertex_corner(&self, p: Vec3) -> Option<usize> {
        let [u, v, w] = self.barycentric(p);
        const ONE_MINUS_EPS: f64 = 1.0 - 1.0e-4;
        if u > ONE_MINUS_EPS {
            Some(0)
        } else if v > ONE_MINUS_EPS {
            Some(1)
        } else if w > ONE_MINUS_EPS {
            Some(2)
        } else {
            None
        }
    }
    /// Classifies an outward contact normal (triangle-to-body, in triangle local space) against
    /// this triangle's baked edge dihedrals and vertex Voronoi cones.
    pub(crate) fn classify_contact_normal(
        &self,
        p: Vec3,
        outward_normal: Vec3,
        backside: bool,
    ) -> EdgeFilterResult {
        const EPS: f64 = 1.0e-4;
        const ONE_MINUS_EPS: f64 = 1.0 - EPS;
        const NEIGHBOR_TOL: f32 = 0.0175; // ~1 degree (Box3D B3_NEIGHBOR_TOLERANCE)

        let [u, v, w] = self.barycentric(p);
        let (edges, edge_count) = if u > ONE_MINUS_EPS {
            ([0usize, 2], 2)
        } else if v > ONE_MINUS_EPS {
            ([1usize, 0], 2)
        } else if w > ONE_MINUS_EPS {
            ([2usize, 1], 2)
        } else if u < EPS {
            ([1usize, 0], 1)
        } else if v < EPS {
            ([2usize, 0], 1)
        } else if w < EPS {
            ([0usize, 0], 1)
        } else {
            return EdgeFilterResult::Keep;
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

        if !any_active || violated_inactive {
            EdgeFilterResult::SnapToFace
        } else if violated_convex {
            EdgeFilterResult::Skip
        } else {
            EdgeFilterResult::Keep
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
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
}
