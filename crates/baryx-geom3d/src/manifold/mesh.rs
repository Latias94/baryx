use super::{
    collide_shapes_3d_with_options,
    triangle::{MeshBox, prepared_triangle_patch},
    types::{Manifold3d, ManifoldPoint3d, reduce_cluster_points},
};
use crate::{
    BackFaceMode, Shape3d, ShapeQueryOptions3d, TriMesh3d, local,
    trimesh::{MeshCandidateCache3d, SurfaceTriangle},
    valid_tf,
};
use alloc::vec::Vec;
use baryx_foundation::{
    math::{Aabb3, Transform3, Vec3, min_f32},
    simd::SimdMode,
};

/// Replaces the output with up to eight clustered patches, oriented from shape A toward mesh B.
/// Reuse an output vector of capacity eight to keep traversal allocation-free.
pub fn collide_shape_trimesh_3d(
    shape_a: &Shape3d,
    tf_a: Transform3,
    mesh_b: &TriMesh3d,
    tf_b: Transform3,
    speculative_distance: f32,
    simd_mode: SimdMode,
    out: &mut Vec<Manifold3d>,
) {
    out.clear();
    visit_clustered_with_options(
        shape_a.baked(),
        tf_a,
        mesh_b,
        tf_b,
        speculative_distance,
        simd_mode,
        ShapeQueryOptions3d::default(),
        None,
        &mut MeshContactScratch3d::default(),
        |m| out.push(m),
    )
}

fn octant(n: Vec3) -> u8 {
    u8::from(n.x < 0.0) | u8::from(n.y < 0.0) << 1 | u8::from(n.z < 0.0) << 2
}

/// Collect up to eight patches for either kind of static triangle surface.
pub fn collide_surface_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    out: &mut Vec<Manifold3d>,
) {
    collide_surface_3d_with_options(
        a,
        ta,
        b,
        tb,
        limit,
        ShapeQueryOptions3d::default(),
        mode,
        out,
    );
}
/// Collect up to eight clustered surface patches honoring `options`.
#[allow(clippy::too_many_arguments)]
pub fn collide_surface_3d_with_options(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
    out: &mut Vec<Manifold3d>,
) {
    out.clear();
    visit_clustered_with_options(
        a.baked(),
        ta,
        b.baked(),
        tb,
        limit,
        mode,
        options,
        None,
        &mut MeshContactScratch3d::default(),
        |m| out.push(m),
    );
}
/// Visit clustered contacts with optional cross-frame packet reuse. The
/// callback sees the same order and witnesses as collide_shape_trimesh_3d.
#[allow(clippy::too_many_arguments)]
pub fn visit_cached_trimesh_3d(
    a: &Shape3d,
    ta: Transform3,
    mesh: &TriMesh3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    cache: &mut MeshCandidateCache3d,
    emit: impl FnMut(Manifold3d),
) {
    visit_cached_trimesh_3d_with_scratch(
        a,
        ta,
        mesh,
        tb,
        limit,
        mode,
        cache,
        &mut MeshContactScratch3d::default(),
        emit,
    );
}

/// Reusable contact reduction buffers. Only the current visit's prefixes are live.
#[derive(Default)]
pub struct MeshContactScratch3d {
    clusters: [ContactCluster; 8],
    faces: [SurfaceTriangle; 12],
}

/// Visit cached mesh patches using caller-owned reduction and welding buffers.
#[allow(clippy::too_many_arguments)]
pub fn visit_cached_trimesh_3d_with_scratch(
    a: &Shape3d,
    ta: Transform3,
    mesh: &TriMesh3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    cache: &mut MeshCandidateCache3d,
    scratch: &mut MeshContactScratch3d,
    emit: impl FnMut(Manifold3d),
) {
    visit_clustered_with_options(
        a.baked(),
        ta,
        mesh,
        tb,
        limit,
        mode,
        ShapeQueryOptions3d::default(),
        Some(cache),
        scratch,
        emit,
    );
}
pub(super) trait Surface {
    fn mesh(&self) -> Option<&TriMesh3d>;
    fn material(&self, id: u32) -> u16;
    fn subshape(&self, id: u32) -> u32 {
        id
    }
    fn default_back_face_mode(&self) -> BackFaceMode;
    fn visit_faces(
        &self,
        b: Aabb3,
        mode: SimdMode,
        visit: impl FnMut(crate::trimesh::SurfaceTriangle),
    );
}
impl Surface for TriMesh3d {
    fn mesh(&self) -> Option<&TriMesh3d> {
        Some(self)
    }
    fn material(&self, id: u32) -> u16 {
        self.triangle_material(id)
    }
    fn default_back_face_mode(&self) -> BackFaceMode {
        self.back_face_mode()
    }
    fn visit_faces(
        &self,
        b: Aabb3,
        mode: SimdMode,
        visit: impl FnMut(crate::trimesh::SurfaceTriangle),
    ) {
        self.visit_packets(b, mode, false, None, visit)
    }
}
impl Surface for Shape3d {
    fn subshape(&self, id: u32) -> u32 {
        match self {
            Self::HeightField(_) => id / 2,
            Self::Voxels(_) => id / 12,
            _ => id,
        }
    }
    fn material(&self, id: u32) -> u16 {
        match self {
            Shape3d::TriMesh(mesh) => mesh.triangle_material(id),
            Shape3d::HeightField(grid) => grid
                .decode_subshape_id(id)
                .map_or(0, |(x, z, _)| grid.cell_material(x, z)),
            Shape3d::Voxels(grid) => grid
                .decode_subshape_id(id)
                .map_or(0, |(x, y, z, _, _)| grid.cell_material(x, y, z)),
            _ => 0,
        }
    }
    fn mesh(&self) -> Option<&TriMesh3d> {
        if let Shape3d::TriMesh(m) = self {
            Some(m)
        } else {
            None
        }
    }
    fn default_back_face_mode(&self) -> BackFaceMode {
        match self {
            Shape3d::HeightField(h) => h.back_face_mode(),
            Shape3d::Voxels(v) => v.back_face_mode(),
            Shape3d::TriMesh(m) => m.back_face_mode(),
            _ => BackFaceMode::CollideWithBackFaces,
        }
    }
    fn visit_faces(
        &self,
        b: Aabb3,
        mode: SimdMode,
        visit: impl FnMut(crate::trimesh::SurfaceTriangle),
    ) {
        match self {
            Shape3d::HeightField(h) => h.visit(b, mode, visit),
            Shape3d::Voxels(v) => v.visit(b, mode, visit),
            Shape3d::TriMesh(m) => m.visit_faces(b, mode, visit),
            _ => (),
        }
    }
}
/// Visit unclustered contact patches with stable primitive IDs and supporting face normals.
pub fn visit_contact_patches_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    mut emit: impl FnMut(u32, Manifold3d, Vec3),
) {
    visit_oriented_patches_3d(a, ta, b, tb, limit, mode, |id, m, n, _| emit(id, m, n));
}
/// Like visit_contact_patches_3d, retaining the side before normal reorientation.
pub fn visit_oriented_patches_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    emit: impl FnMut(u32, Manifold3d, Vec3, bool),
) {
    visit_oriented_patches_3d_with_options(
        a,
        ta,
        b,
        tb,
        limit,
        ShapeQueryOptions3d::default(),
        mode,
        emit,
    );
}
/// Like [visit_oriented_patches_3d], honoring `options` (`back_face_mode`, `extra_convex_radius`,
/// and `active_edge_movement_direction`).
#[allow(clippy::too_many_arguments)]
pub fn visit_oriented_patches_3d_with_options(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
    mut emit: impl FnMut(u32, Manifold3d, Vec3, bool),
) {
    let (a, b) = (a.baked(), b.baked());
    if !b.is_concave() {
        let m = collide_shapes_3d_with_options(a, ta, b, tb, limit, options, mode);
        if m.point_count > 0 {
            // A radial contact at a box or hull rim may be buried by the neighboring tile.
            // Preserve the actual separating normal and supply the closest face axis
            // separately so the moving-body collector can defer that rim.
            let face = match b {
                Shape3d::Box(_) => {
                    let local = tb.q.inv_rotate(m.normal);
                    let v = local.abs();
                    let axis = if v.x >= v.y && v.x >= v.z {
                        Vec3::X
                    } else if v.y >= v.z {
                        Vec3::Y
                    } else {
                        Vec3::Z
                    };
                    let n = tb.q.rotate(axis);
                    if n.dot(m.normal) < 0. { -n } else { n }
                }
                Shape3d::ConvexHull(h) => {
                    // Find closest face normal on B opposing m.normal (which points A -> B).
                    let local_n = tb.q.inv_rotate(-m.normal);
                    let mut best = h.planes()[0].normal;
                    let mut best_dot = best.dot(local_n);
                    for p in &h.planes()[1..] {
                        let d = p.normal.dot(local_n);
                        if d > best_dot {
                            best_dot = d;
                            best = p.normal;
                        }
                    }
                    -tb.q.rotate(best)
                }
                _ => m.normal,
            };
            emit(0, m, face, false)
        }
        return;
    }
    let extra = options.extra_convex_radius;
    if a.is_concave()
        || a.validate().is_err()
        || !valid_tf(ta)
        || !valid_tf(tb)
        || !limit.is_finite()
        || limit < 0.
        || !extra.is_finite()
        || extra < 0.
    {
        return;
    }
    let origin = ta.p;
    let (ta, tb) = crate::relative_pair(ta, tb);
    let bounds = a.compute_aabb(Transform3 {
        p: local(tb, ta.p),
        q: tb.q.conjugate() * ta.q,
    });
    let pad = Vec3::splat(limit + extra);
    let bf_mode = options
        .back_face_mode
        .unwrap_or_else(|| b.default_back_face_mode());
    let mesh_ref = b.mesh();
    b.visit_faces(Aabb3::new(bounds.min - pad, bounds.max + pad), mode, |f| {
        let mut m = prepared_triangle_patch(
            a,
            ta,
            f,
            tb,
            limit,
            mode,
            bf_mode,
            options.active_edge_movement_direction,
            extra,
            None,
            mesh_ref,
        );
        if m.point_count > 0 {
            m.subshape_materials[1] = b.material(f.id);
            for p in m.points_mut() {
                p.subshape_b = b.subshape(f.id);
            }
            let n = tb.q.rotate(f.normal);
            emit(
                f.id,
                m.translated(origin),
                if n.dot(m.normal) < 0. { -n } else { n },
                n.dot(m.normal) > 0.,
            )
        }
    });
}

/// Fixed-capacity buffered contact cluster for global 4-point quad reduction (zero allocs).
#[derive(Clone, Copy)]
struct ContactCluster {
    normal: Vec3,
    min_sep: f32,
    material: u16,
    points: [ManifoldPoint3d; 32],
    count: u8,
}
impl Default for ContactCluster {
    fn default() -> Self {
        Self {
            normal: Vec3::ZERO,
            min_sep: f32::MAX,
            material: 0,
            points: [ManifoldPoint3d::default(); 32],
            count: 0,
        }
    }
}
impl ContactCluster {
    fn reset(&mut self, m: Manifold3d) {
        self.normal = m.normal;
        self.min_sep = m.depth();
        self.material = m.subshape_materials[1];
        self.count = m.point_count;
        self.points[..self.count as usize].copy_from_slice(m.points());
    }
    fn push_point(&mut self, p: ManifoldPoint3d) {
        self.min_sep = min_f32(self.min_sep, p.separation);
        let c = self.count as usize;
        if c == self.points.len() {
            let kept = reduce_cluster_points(&mut self.points[..c], c, self.normal);
            self.count = kept as u8;
        }
        self.points[self.count as usize] = p;
        self.count += 1;
    }
    fn finalize(&mut self, single_point: bool) -> Manifold3d {
        let c = self.count as usize;
        if c == 0 {
            return Manifold3d::default();
        }
        let mut m = Manifold3d::with_normal(self.normal);
        m.subshape_materials[1] = self.material;
        if single_point {
            let mut best = 0usize;
            for i in 1..c {
                let a = self.points[i];
                let b = self.points[best];
                if a.separation < b.separation
                    || (a.separation == b.separation && a.feature_id.0 < b.feature_id.0)
                {
                    best = i;
                }
            }
            m.point_count = 1;
            m.points[0] = self.points[best];
            return m;
        }
        let kept = reduce_cluster_points(&mut self.points[..c], c, self.normal);
        m.point_count = kept as u8;
        m.points[..kept].copy_from_slice(&self.points[..kept]);
        m
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn visit_clustered_with_options(
    a: &Shape3d,
    ta: Transform3,
    mesh: &impl Surface,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    options: ShapeQueryOptions3d,
    cache: Option<&mut MeshCandidateCache3d>,
    scratch: &mut MeshContactScratch3d,
    mut visit: impl FnMut(Manifold3d),
) {
    let extra = options.extra_convex_radius;
    if !valid_tf(ta)
        || !valid_tf(tb)
        || !limit.is_finite()
        || limit < 0.0
        || !extra.is_finite()
        || extra < 0.0
        || a.validate().is_err()
    {
        return;
    }
    if a.is_concave() {
        return;
    }
    let origin = ta.p;
    let (ta, tb) = crate::relative_pair(ta, tb);
    let relative = Transform3 {
        p: local(tb, ta.p),
        q: tb.q.conjugate() * ta.q,
    };
    let bounds = a.compute_aabb(relative);
    let pad = Vec3::splat(limit + extra);
    let MeshContactScratch3d { clusters, faces } = scratch;
    let mut len = 0usize;
    let query = Aabb3::new(bounds.min - pad, bounds.max + pad);
    let triangles = mesh.mesh();
    let bf_mode = options
        .back_face_mode
        .unwrap_or_else(|| mesh.default_back_face_mode());
    let one_sided = bf_mode == BackFaceMode::IgnoreBackFaces;
    // Center the mesh-local frame on A to retain small contact offsets.
    // The original vertex coordinates remain the B anchors used by welding.
    let (at, bt) = if triangles.is_some() {
        (
            Transform3 {
                p: Vec3::ZERO,
                q: relative.q,
            },
            Transform3 {
                p: -relative.p,
                ..Transform3::IDENTITY
            },
        )
    } else {
        (ta, tb)
    };
    let local_move = options.active_edge_movement_direction.map(|v| {
        if triangles.is_some() {
            tb.q.inv_rotate(v)
        } else {
            v
        }
    });
    let prepared = match (a, triangles) {
        (Shape3d::Box(b), Some(_)) if extra == 0.0 => Some(MeshBox::new(*b, at)),
        _ => None,
    };
    let mut collect = |face: crate::trimesh::SurfaceTriangle| {
        let id = face.id;
        let mut m = prepared_triangle_patch(
            a,
            at,
            face,
            bt,
            limit,
            mode,
            bf_mode,
            local_move,
            extra,
            prepared.as_ref(),
            triangles,
        );
        if m.point_count == 0 {
            return;
        }
        m.subshape_materials[1] = mesh.material(id);
        for p in m.points_mut() {
            p.subshape_b = mesh.subshape(id);
            p.feature_id.0 ^= id.wrapping_mul(0x9e37_79b9) & 0x7fff_ffff
        }
        if let Some(old) = clusters[..len]
            .iter_mut()
            .find(|c| c.material == m.subshape_materials[1] && c.normal.dot(m.normal) > 0.996)
        {
            for &point in m.points() {
                old.push_point(point);
            }
        } else if len < 8 {
            clusters[len].reset(m);
            len += 1;
        } else {
            let sector = octant(m.normal);
            let mut counts = [0; 8];
            for c in clusters.iter() {
                counts[octant(c.normal) as usize] += 1;
            }
            let mut replace = None;
            let mut shallow = f32::NEG_INFINITY;
            for (j, c) in clusters.iter().enumerate() {
                let o = octant(c.normal);
                if (o == sector || counts[o as usize] > 1) && c.min_sep > shallow {
                    shallow = c.min_sep;
                    replace = Some(j);
                }
            }
            if let Some(j) = replace
                && (counts[sector as usize] == 0 || m.depth() < shallow)
            {
                clusters[j].reset(m);
            }
        }
    };
    if let (Some(mesh), Some(b)) = (triangles, &prepared) {
        // Buffer a small neighborhood for welding. Overflow streams the
        // entire original sequence through SAT, including the saved prefix.

        let mut count = 0;
        mesh.visit_packets(query, mode, true, cache, |face| {
            if count < faces.len() {
                faces[count] = face;
            } else {
                if count == faces.len() {
                    for &f in faces.iter() {
                        collect(f);
                    }
                }
                collect(face);
            }
            count += 1;
        });
        if let Some(group) = faces.get(..count) {
            // Welded corner IDs persist while sliding, but a material boundary
            // needs independent friction constraints on each side.
            if let Some(mut patch) = b.welded_face(group, query, at, bt, limit, one_sided)
                && patch.points().iter().all(|p| {
                    mesh.material(p.subshape_b) == mesh.material(patch.points[0].subshape_b)
                })
            {
                patch.subshape_materials[1] = mesh.material(patch.points[0].subshape_b);
                clusters[0].reset(patch);
                len = 1;
            } else {
                for &f in group {
                    collect(f);
                }
            }
        }
    } else if let Some(t) = triangles {
        t.visit_packets(query, mode, false, cache, &mut collect);
    } else {
        mesh.visit_faces(query, mode, collect);
    }
    let single_point = matches!(a, Shape3d::Sphere(_));
    for cluster in &mut clusters[..len] {
        let mut m = cluster.finalize(single_point);
        if m.point_count == 0 {
            continue;
        }
        if triangles.is_some() && tb.q != Transform3::IDENTITY.q {
            m.normal = tb.q.rotate(m.normal).flush_subnormal();
            for point in m.points_mut() {
                point.point = tb.q.rotate(point.point);
            }
        }
        visit(m.translated(origin))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_scratch_ignores_poisoned_tails() {
        let mesh = TriMesh3d::try_new(
            alloc::vec![-Vec3::X - Vec3::Z, Vec3::Z, Vec3::X - Vec3::Z],
            alloc::vec![[0, 1, 2]],
        )
        .unwrap();
        let mut scratch = MeshContactScratch3d::default();
        let mut cache = MeshCandidateCache3d::default();
        for shape in [
            Shape3d::Box(crate::Box3d::try_new(Vec3::splat(0.35)).unwrap()),
            Shape3d::Sphere(crate::Sphere3d::try_new(0.35).unwrap()),
        ] {
            let pose = Transform3 {
                p: Vec3::Y * 0.32,
                ..Transform3::IDENTITY
            };
            let visit = |scratch: &mut MeshContactScratch3d, cache: &mut MeshCandidateCache3d| {
                let mut out = Vec::new();
                visit_cached_trimesh_3d_with_scratch(
                    &shape,
                    pose,
                    &mesh,
                    Transform3::IDENTITY,
                    0.01,
                    SimdMode::Scalar4,
                    cache,
                    scratch,
                    |m| out.push(m),
                );
                out
            };
            let expected = visit(&mut MeshContactScratch3d::default(), &mut cache);
            assert!(!expected.is_empty());
            let poison = Vec3::splat(f32::NAN);
            for c in &mut scratch.clusters {
                c.count = 32;
                c.normal = poison;
                c.min_sep = f32::NEG_INFINITY;
                for p in &mut c.points {
                    p.point = poison;
                    p.normal_impulse = 42.;
                    p.separation = f32::NAN;
                }
            }
            for f in &mut scratch.faces {
                f.vertices = [poison; 3];
                f.normal = poison;
                f.id = u32::MAX;
            }
            assert_eq!(visit(&mut scratch, &mut cache), expected);
            assert!(scratch.clusters[0].points[31].separation.is_nan());
        }
    }
}
