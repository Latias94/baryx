//! Indexed triangle surfaces with baked active edges and a local-space BVH4.
use alloc::{vec, vec::Vec};
use baryx_foundation::{
    bvh::{Bvh4Leaf3d, Bvh4Tree3d, CHILD_INDEX_MASK, CollisionFilter},
    error::PhysicsError,
    math::{Aabb3, Vec3, acos, clamp_f32},
};

/// Immutable two-sided triangle soup. Indices and leaf IDs refer to the compacted triangles.
#[derive(Clone, Debug)]
pub struct TriMesh3d {
    vertices: Vec<Vec3>,
    indices: Vec<[u32; 3]>,
    normals: Vec<Vec3>,
    edge_angles: Vec<[i8; 3]>,
    bvh: Bvh4Tree3d,
}
impl TriMesh3d {
    /// Validates all references, drops zero-area faces and bakes sorted edge adjacency.
    pub fn try_new(vertices: Vec<Vec3>, mut indices: Vec<[u32; 3]>) -> Result<Self, PhysicsError> {
        if vertices.iter().any(|v| !v.is_finite()) {
            return Err(PhysicsError::NonFinite);
        }
        if indices.len() > CHILD_INDEX_MASK as usize {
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
        indices.retain(|&ids| {
            let [a, b, c] = ids.map(|i| vertices[i as usize]);
            let normal = (b - a).cross(c - a).normalize_or_zero().flush_subnormal();
            if normal == Vec3::ZERO {
                return false;
            }
            let tri = normals.len();
            normals.push(normal);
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
        edges.sort_unstable();
        for group in edges.chunk_by(|a, b| a.0 == b.0) {
            for &((a, b), i, e, forward) in group {
                let dir = vertices[b as usize] - vertices[a as usize];
                let dir = if forward { dir } else { -dir };
                // Only oppositely wound neighbors bound an exterior sector. At T-junctions
                // prefer the shallowest continuation, so a branch cannot activate a flat seam.
                let mut nearest = -2.0;
                for &(_, j, _, other) in group {
                    if forward == other {
                        continue;
                    }
                    let cos = clamp_f32(normals[i].dot(normals[j]), -1.0, 1.0);
                    if cos <= nearest {
                        continue;
                    }
                    nearest = cos;
                    let concave = normals[i].cross(normals[j]).dot(dir) < 0.0;
                    edge_angles[i][e] = if cos >= 0.996 || (concave && cos > -0.999848) {
                        -((acos(cos) * (126.0 / core::f32::consts::PI)) as i8 + 1)
                    } else {
                        0
                    };
                }
            }
        }
        Ok(Self {
            vertices,
            indices,
            normals,
            edge_angles,
            bvh: Bvh4Tree3d::build_sah(leaves),
        })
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
    /// Per-edge codes for 01, 12, 20. Zero is active, negative values encode inactive folds.
    pub fn edge_angles(&self) -> &[[i8; 3]] {
        &self.edge_angles
    }
    /// Local acceleration structure with one leaf per retained triangle.
    pub fn bvh(&self) -> &Bvh4Tree3d {
        &self.bvh
    }
    /// Whether this edge may contribute a distinct collision normal. Invalid indices return false.
    pub fn is_edge_active(&self, tri_idx: usize, edge_idx: usize) -> bool {
        self.edge_angles
            .get(tri_idx)
            .and_then(|row| row.get(edge_idx))
            == Some(&0)
    }
    pub(crate) fn triangle(&self, i: usize) -> [Vec3; 3] {
        self.indices[i].map(|id| self.vertices[id as usize])
    }
    pub(crate) fn on_inactive_edge(&self, i: usize, p: Vec3) -> bool {
        let v = self.triangle(i);
        (0..3).any(|e| {
            let edge = v[(e + 1) % 3] - v[e];
            !self.is_edge_active(i, e)
                && edge.cross(p - v[e]).dot(self.normals[i]) <= 1.0e-5 * edge.length()
        })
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
