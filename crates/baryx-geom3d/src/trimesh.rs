//! Indexed triangle surfaces with baked active edges and a local-space BVH4.
use crate::precision::{Vector64, wide};
use alloc::{sync::Arc, vec, vec::Vec};
mod qbvh;
mod ray;
use baryx_foundation::{
    bvh::{Bvh4Leaf3d, Bvh4Tree3d, CHILD_INDEX_MASK, CollisionFilter},
    error::PhysicsError,
    math::{Aabb3, DVec3, Vec3, acos, clamp_f32},
};
pub use qbvh::MeshCandidateCache3d;

/// Immutable two-sided triangle soup. Indices and leaf IDs refer to the compacted triangles.
#[derive(Clone, Debug)]
pub struct TriMesh3d {
    vertices: Vec<Vec3>,
    indices: Vec<[u32; 3]>,
    normals: Vec<Vec3>,
    edge_angles: Vec<[i8; 3]>,
    bvh: Bvh4Tree3d,
    accel: Arc<qbvh::Accel>,
    pub(crate) originals: Vec<u32>,
    pub(crate) ghosts: Vec<[Vec3; 3]>,
}
impl TriMesh3d {
    /// Validates all references, drops zero-area faces and bakes sorted edge adjacency.
    pub fn try_new(vertices: Vec<Vec3>, indices: Vec<[u32; 3]>) -> Result<Self, PhysicsError> {
        Self::try_new_with_ghost_halo(vertices, indices, Vec::new())
    }
    /// Bakes oppositely wound neighbors sharing exact local endpoint coordinates.
    /// Ghost faces participate only in adjacency. At non-manifold edges the largest
    /// normal dot product wins, with real faces then input order breaking ties.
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
        // Reserve headroom for the V1 u32 directory and 32-bit Vec limits.
        let upper = 256
            + vertices.len() as u64 * 12
            + indices.len() as u64 * 256
            + ghosts.len() as u64 * 36;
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
        let mut normals = Vec::new();
        let mut leaves = Vec::new();
        let mut edges = Vec::new();
        let mut originals = Vec::new();
        let mut next_id = 0;
        indices.retain(|&ids| {
            let original = next_id;
            next_id += 1;
            let [a, b, c] = ids.map(|i| vertices[i as usize]);
            let normal = triangle_normal([a, b, c]);
            if normal == Vec3::ZERO {
                return false;
            }
            let tri = normals.len();
            normals.push(normal);
            originals.push(original);
            leaves.push(Bvh4Leaf3d {
                bounds: Aabb3::new(a.min(b).min(c), a.max(b).max(c)),
                leaf_id: tri as u32,
                tie_key: tri as u64,
                filter: CollisionFilter::ALL,
            });
            for e in 0..3 {
                let (u, v) = (ids[e], ids[(e + 1) % 3]);
                edges.push(((u.min(v), u.max(v)), tri, e, u < v))
            }
            true
        });
        if normals.is_empty() {
            return Err(PhysicsError::DegenerateShape);
        }
        if normals.iter().any(|n| !n.is_finite()) {
            return Err(PhysicsError::NonFinite);
        }
        let mut edge_angles = vec![[0; 3]; indices.len()];
        let mut halo = alloc::collections::BTreeMap::new();
        let key = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        if !ghosts.is_empty() {
            // Match endpoints by value without welding distinct real vertex indices.
            for &points in &ghosts {
                let normal = triangle_normal(points);
                if normal == Vec3::ZERO {
                    return Err(PhysicsError::DegenerateShape);
                }
                let j = normals.len();
                normals.push(normal);
                for e in 0..3 {
                    halo.entry((key(points[(e + 1) % 3]), key(points[e])))
                        .or_insert_with(Vec::new)
                        .push(j);
                }
            }
        }
        edges.sort_unstable();
        for group in edges.chunk_by(|a, b| a.0 == b.0) {
            for &((a, b), i, e, forward) in group {
                let dir = vertices[b as usize] - vertices[a as usize];
                let dir = if forward { dir } else { -dir };
                // Only oppositely wound neighbors bound an exterior sector. At T-junctions
                // prefer the shallowest continuation, so a branch cannot activate a flat seam.
                let mut nearest = -2.0;
                let local = group
                    .iter()
                    .filter_map(|&(_, j, _, other)| (forward != other).then_some(j));
                let (x, y) = if forward { (a, b) } else { (b, a) };
                let neighbors = halo.get(&(key(vertices[x as usize]), key(vertices[y as usize])));
                for j in local.chain(neighbors.into_iter().flatten().copied()) {
                    let cos = clamp_f32(normals[i].dot(normals[j]), -1.0, 1.0);
                    if cos <= nearest {
                        continue;
                    }
                    nearest = cos;
                    edge_angles[i][e] = dihedral(normals[i], normals[j], dir);
                }
            }
        }
        normals.truncate(indices.len());
        let bvh = Bvh4Tree3d::try_build_sah(leaves)?;
        let accel = Arc::new(qbvh::Accel::build(
            &bvh,
            &vertices,
            &indices,
            &normals,
            &edge_angles,
        ));
        Ok(Self {
            originals,
            ghosts,
            vertices,
            indices,
            normals,
            edge_angles,
            bvh,
            accel,
        })
    }
    /// Original input triangle ordinal before degenerate face removal.
    pub fn original_subshape_id(&self, compacted_tri: u32) -> Option<u32> {
        self.originals.get(compacted_tri as usize).copied()
    }
    /// Rebuild edge codes for the currently resident subset of a streamed halo.
    pub fn with_active_halo(&self, ghosts: Vec<[Vec3; 3]>) -> Result<Self, PhysicsError> {
        let mut mesh =
            Self::try_new_with_ghost_halo(self.vertices.clone(), self.indices.clone(), ghosts)?;
        mesh.originals.clone_from(&self.originals);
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
    /// Local acceleration structure with one leaf per retained triangle.
    pub fn bvh(&self) -> &Bvh4Tree3d {
        &self.bvh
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
    pub(crate) fn face(&self, i: usize) -> SurfaceTriangle {
        SurfaceTriangle {
            vertices: self.triangle(i),
            normal: self.normals[i],
            angles: self.edge_angles[i],
            id: self.originals[i],
        }
    }
}
pub(crate) fn triangle_normal(points: [Vec3; 3]) -> Vec3 {
    area_vector(points).unit()
}
pub(crate) fn area_vector(points: [Vec3; 3]) -> DVec3 {
    // Minimize the product of the incident lengths (largest sine). A coordinate
    // tie break is independent of vertex indices and works for unindexed halos.
    let v = points.map(wide);
    let mut best = f64::INFINITY;
    let mut key = [u32::MAX; 3];
    let mut normal = DVec3::ZERO;
    for (i, p) in points.into_iter().enumerate() {
        let a = v[(i + 1) % 3].sub(v[i]);
        let b = v[(i + 2) % 3].sub(v[i]);
        let cost = a.norm2() * b.norm2();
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
    if cos >= 0.996 && turn <= 0. {
        -1
    } else if cos <= -0.999848 {
        0
    } else {
        let angle = (acos(cos) * (126.0 / core::f32::consts::PI)) as i8 + 1;
        if turn < 0.0 { -angle } else { angle }
    }
}
#[derive(Clone, Copy, Default)]
pub(crate) struct SurfaceTriangle {
    pub vertices: [Vec3; 3],
    pub normal: Vec3,
    pub angles: [i8; 3],
    pub id: u32,
}
impl SurfaceTriangle {
    fn barycentric(&self, p: Vec3) -> [f64; 3] {
        let [a, b, c] = self.vertices.map(wide);
        let n = wide(self.normal);
        let p = wide(p);
        let area = b.sub(a).cross(c.sub(a)).dot(n);
        [(b, c), (c, a), (a, b)].map(|(x, y)| y.sub(x).cross(p.sub(x)).dot(n) / area)
    }
    pub(crate) fn contains_projection(&self, p: Vec3) -> bool {
        self.barycentric(p).iter().all(|&w| w >= -1.0e-6)
    }
    // A vertex with any active incident edge remains active. Only folds reverse
    // their classification on the back side, never boundaries or smooth seams.
    pub(crate) fn on_inactive_edge(&self, p: Vec3, backside: bool) -> bool {
        let mut active_mask = 0;
        for (edge, code) in self.angles.into_iter().enumerate() {
            if code != -1 && (if backside { code <= 0 } else { code >= 0 }) {
                active_mask |= 1 << edge;
            }
        }
        if active_mask == 0b111 {
            return false;
        }
        let [u, v, w] = self.barycentric(p);
        const EPS: f64 = 1.0e-4;
        const ONE_MINUS_EPS: f64 = 1.0 - EPS;
        let colliding_mask = if u > ONE_MINUS_EPS {
            0b101
        } else if v > ONE_MINUS_EPS {
            0b011
        } else if w > ONE_MINUS_EPS {
            0b110
        } else if u < EPS {
            0b010
        } else if v < EPS {
            0b100
        } else if w < EPS {
            0b001
        } else {
            return false;
        };
        (active_mask & colliding_mask) == 0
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
        assert_eq!(m.bvh().leaf_count(), 1);
        assert_eq!(m.bvh().leaves()[0].leaf_id, 0);
        assert_eq!(m.normals(), &[Vec3::Y]);
        assert!(!m.is_edge_active(0, 3));
        assert!(!m.is_edge_active(usize::MAX, 0));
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
