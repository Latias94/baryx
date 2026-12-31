use super::{
    collide_shapes_3d_with_options,
    poly::HullGeometry,
    triangle::{MeshBox, PreparedMeshShape, prepared_triangle_patch},
    types::{Manifold3d, ManifoldPoint3d, reduce_cluster_points},
};
use crate::{
    BackFaceMode, Shape3d, ShapeQueryOptions3d, TriMesh3d, local,
    trimesh::{MeshCandidateCache3d, SurfaceTriangle},
    valid_tf,
};
use alloc::boxed::Box;
use alloc::vec::Vec;
use baryx_foundation::{
    math::{Aabb3, Transform3, Vec3},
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
    collide_surface_3d_with_options_and_scratch(
        a,
        ta,
        b,
        tb,
        limit,
        options,
        mode,
        &mut MeshContactScratch3d::default(),
        out,
    );
}

/// Collect up to eight clustered surface patches honoring `options` using caller-owned scratch
/// buffers (zero steady-state heap allocations once `scratch` is warmed).
#[allow(clippy::too_many_arguments)]
pub fn collide_surface_3d_with_options_and_scratch(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
    scratch: &mut MeshContactScratch3d,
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
        scratch,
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
    mut emit: impl FnMut(Manifold3d),
) {
    let baked = a.baked();
    if let Shape3d::Box(cube) = baked {
        let key = box_mesh_key(cube.half_extents, limit, ta, tb);
        if let Some(saved) = cache.standalone_patch.as_deref()
            && saved.matches(mesh, key)
        {
            emit(saved.patch);
            return;
        }
        let mut first = None;
        let mut count = 0usize;
        visit_clustered_with_options(
            baked,
            ta,
            mesh,
            tb,
            limit,
            mode,
            ShapeQueryOptions3d::default(),
            Some(cache),
            &mut MeshContactScratch3d::default(),
            |m| {
                count += 1;
                if count == 1 {
                    first = Some(m);
                }
                emit(m);
            },
        );
        if let Some(patch) = first
            && count == 1
        {
            if let Some(saved) = cache.standalone_patch.as_deref_mut() {
                saved.update(mesh, key, patch);
            } else {
                cache.standalone_patch = Some(Box::new(BoxMeshContact::new(mesh, key, patch)));
            }
        }
        return;
    }
    visit_clustered_with_options(
        baked,
        ta,
        mesh,
        tb,
        limit,
        mode,
        ShapeQueryOptions3d::default(),
        Some(cache),
        &mut MeshContactScratch3d::default(),
        emit,
    );
}

// Keep the reduction buffers out of the recursive shape dispatch frame.
#[inline(never)]
pub(super) fn deepest_patch(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    options: ShapeQueryOptions3d,
) -> Manifold3d {
    let mut result = Manifold3d::default();
    visit_clustered_with_options(
        a,
        ta,
        b,
        tb,
        limit,
        mode,
        options,
        None,
        &mut MeshContactScratch3d::default(),
        |m| {
            if m.depth() < result.depth() {
                result = m;
            }
        },
    );
    result
}

struct MeshScratchBuf {
    clusters: Box<[ContactCluster]>,
    faces: Box<[SurfaceTriangle]>,
}

impl MeshScratchBuf {
    #[inline(never)]
    fn new_boxed() -> Box<Self> {
        let mut clusters = Vec::with_capacity(8);
        clusters.resize_with(8, ContactCluster::default);
        let mut faces = Vec::with_capacity(12);
        faces.resize_with(12, SurfaceTriangle::default);
        Box::new(Self {
            clusters: clusters.into_boxed_slice(),
            faces: faces.into_boxed_slice(),
        })
    }
}

/// Reusable contact reduction buffers. Only the current visit's prefixes are live.
///
/// Backing storage is allocated lazily on the heap on first use (or eagerly via [`Self::warm`])
/// so embedding or default-constructing this type costs zero stack space and zero heap allocations
/// for worlds without mesh surfaces.
#[derive(Default)]
pub struct MeshContactScratch3d {
    buf: Option<Box<MeshScratchBuf>>,
    // A block-local victim cache. Hints may migrate between workers, but
    // patches never move with the sorted pair list. Always verify the key.
    patches: Vec<Option<BoxMeshContact>>,
    next_patch: usize,
}

impl MeshContactScratch3d {
    /// Pre-allocates the internal heap reduction buffers so subsequent surface queries perform
    /// zero heap allocations.
    pub fn warm(&mut self) {
        let _ = self.ensure_buf();
        self.warm_patches();
    }
    fn warm_patches(&mut self) {
        // Cover a full narrowphase block, even when every pair is a box.
        self.patches.resize_with(32, || None);
    }

    #[inline]
    fn ensure_buf(&mut self) -> &mut MeshScratchBuf {
        self.buf.get_or_insert_with(MeshScratchBuf::new_boxed)
    }
}

// A hot result is valid only for identical geometric inputs, including signed
// zero. Material overrides and sidedness may differ on clones sharing a QBVH.
pub(crate) struct BoxMeshContact {
    tree: alloc::sync::Weak<crate::trimesh::qbvh::Accel>,
    materials: alloc::sync::Weak<Vec<u16>>,
    side: BackFaceMode,
    key: [u32; 18],
    patch: Manifold3d,
}
impl BoxMeshContact {
    fn new(mesh: &TriMesh3d, key: [u32; 18], patch: Manifold3d) -> Self {
        use alloc::sync::Arc;
        Self {
            tree: Arc::downgrade(&mesh.accel),
            materials: Arc::downgrade(&mesh.material_ids),
            side: mesh.back_face_mode(),
            key,
            patch,
        }
    }
    #[inline]
    fn matches(&self, mesh: &TriMesh3d, key: [u32; 18]) -> bool {
        use alloc::sync::Arc;
        self.key == key
            && self.side == mesh.back_face_mode()
            && self.tree.as_ptr() == Arc::as_ptr(&mesh.accel)
            && self.materials.as_ptr() == Arc::as_ptr(&mesh.material_ids)
    }
    fn update(&mut self, mesh: &TriMesh3d, key: [u32; 18], patch: Manifold3d) {
        use alloc::sync::Arc;
        if self.tree.as_ptr() != Arc::as_ptr(&mesh.accel) {
            self.tree = Arc::downgrade(&mesh.accel);
        }
        if self.materials.as_ptr() != Arc::as_ptr(&mesh.material_ids) {
            self.materials = Arc::downgrade(&mesh.material_ids);
        }
        self.side = mesh.back_face_mode();
        self.key = key;
        self.patch = patch;
    }
}
#[inline]
fn box_mesh_key(h: Vec3, limit: f32, ta: Transform3, tb: Transform3) -> [u32; 18] {
    [
        h.x, h.y, h.z, limit, ta.p.x, ta.p.y, ta.p.z, ta.q.x, ta.q.y, ta.q.z, ta.q.w, tb.p.x,
        tb.p.y, tb.p.z, tb.q.x, tb.q.y, tb.q.z, tb.q.w,
    ]
    .map(f32::to_bits)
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
    let a = a.baked();
    let Shape3d::Box(cube) = a else {
        return visit_clustered_with_options(
            a,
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
    };
    let key = box_mesh_key(cube.half_extents, limit, ta, tb);
    let mut emit = emit;
    if let Some(slot) = cache.patch_slot
        && !scratch.patches.is_empty()
        && let Some(saved) = &scratch.patches[usize::from(slot) % scratch.patches.len()]
        && saved.matches(mesh, key)
    {
        emit(saved.patch);
        return;
    }
    let mut first = None;
    let mut count = 0;
    visit_clustered_with_options(
        a,
        ta,
        mesh,
        tb,
        limit,
        mode,
        ShapeQueryOptions3d::default(),
        Some(cache),
        scratch,
        |m| {
            count += 1;
            if count == 1 {
                first = Some(m);
            }
            emit(m);
        },
    );
    if let Some(patch) = first
        && count == 1
    {
        if scratch.patches.is_empty() {
            scratch.warm_patches();
        }
        let slot = *cache.patch_slot.get_or_insert_with(|| {
            let next = scratch.next_patch;
            scratch.next_patch = (next + 1) % scratch.patches.len();
            next as u8
        });
        let idx = usize::from(slot) % scratch.patches.len();
        let contact = &mut scratch.patches[idx];
        if let Some(saved) = contact {
            saved.update(mesh, key, patch);
        } else {
            *contact = Some(BoxMeshContact::new(mesh, key, patch));
        }
    }
}
// Round the speculative skin and query bounds outwards before packet culling.
fn padded(bounds: Aabb3, limit: f32, extra: f32) -> Aabb3 {
    let pad = baryx_foundation::math::DVec3::splat(f64::from(limit) + f64::from(extra));
    crate::precision::outward(
        crate::precision::wide(bounds.min) - pad,
        crate::precision::wide(bounds.max) + pad,
    )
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
        self.visit_packets(b, mode, true, None, visit)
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
    emit: impl FnMut(u32, Manifold3d, Vec3, bool),
) {
    visit_oriented_cached(a, ta, b, tb, limit, options, mode, None, emit);
}

/// Visit individual primitives, optionally reusing the sweep's packet neighborhood.
#[allow(clippy::too_many_arguments)]
pub fn visit_oriented_cached(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
    cache: Option<&mut MeshCandidateCache3d>,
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
    let bf_mode = options
        .back_face_mode
        .unwrap_or_else(|| b.default_back_face_mode());
    let mesh_ref = b.mesh();
    let prepared = match a {
        Shape3d::Box(cube)
            if mesh_ref.is_some() && tb.q == Transform3::IDENTITY.q && extra == 0. =>
        {
            Some(MeshBox::new(*cube, ta))
        }
        _ => None,
    };
    let query = padded(bounds, limit, extra);
    let mut hull = matches!(a, Shape3d::ConvexHull(_)).then(HullGeometry::default);
    let pair = PreparedMeshShape::new(a, ta, tb, mode, extra, hull.as_mut());
    let collect = |f: SurfaceTriangle| {
        let mut m = prepared_triangle_patch(
            &pair,
            f,
            limit,
            bf_mode,
            options.active_edge_movement_direction,
            prepared.as_ref(),
            mesh_ref,
            false,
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
    };
    if let Some(mesh) = mesh_ref {
        mesh.visit_filtered_packets(
            query,
            mode,
            true,
            cache,
            pair.packet_filter(limit, bf_mode == BackFaceMode::IgnoreBackFaces),
            collect,
        );
    } else {
        b.visit_faces(query, mode, collect);
    }
}

/// Fixed-capacity buffered contact cluster for global 4-point quad reduction (zero allocs).
struct ContactCluster {
    normal: Vec3,
    min_sep: f32,
    normal_key: (u32, u32),
    material: u16,
    points: [ManifoldPoint3d; 32],
    extremal: bool,
    count: u8,
}
impl Default for ContactCluster {
    fn default() -> Self {
        Self {
            normal: Vec3::ZERO,
            min_sep: f32::MAX,
            normal_key: (u32::MAX, u32::MAX),
            material: 0,
            points: [ManifoldPoint3d::default(); 32],
            extremal: false,
            count: 0,
        }
    }
}
impl ContactCluster {
    fn reset(&mut self, m: Manifold3d) {
        self.extremal = false;
        self.normal_key = (u32::MAX, u32::MAX);
        self.min_sep = f32::MAX;
        self.material = m.subshape_materials[1];
        self.count = 0;
        self.merge(&m);
    }
    fn merge(&mut self, m: &Manifold3d) {
        for &p in m.points() {
            // Keep the winning witness key even if a later buffer reduction
            // drops that point in favor of a wider patch.
            let key = (p.feature_id.0, p.subshape_b);
            if p.separation < self.min_sep
                || (p.separation == self.min_sep && key < self.normal_key)
            {
                self.min_sep = p.separation;
                self.normal_key = key;
                self.normal = m.normal;
            }
            self.push_point(p);
        }
    }
    fn push_point(&mut self, p: ManifoldPoint3d) {
        if !self.extremal && (self.count as usize) < self.points.len() {
            self.points[self.count as usize] = p;
            self.count += 1;
            return;
        }
        // The deepest normal may change. Use fixed spatial directions (all
        // 26 neighbors of the center of a cube) so each maximum is associative.
        // The zero direction independently preserves the deepest witness.
        if !self.extremal {
            let original = self.points;
            self.extremal = true;
            self.count = 27;
            self.points[..27].fill(p);
            for old in original {
                self.offer(old);
            }
        } else {
            self.offer(p);
        }
    }
    fn offer(&mut self, p: ManifoldPoint3d) {
        for (i, old) in self.points[..27].iter_mut().enumerate() {
            let dir = baryx_foundation::math::DVec3::new(
                (i % 3) as f64 - 1.,
                (i / 3 % 3) as f64 - 1.,
                (i / 9) as f64 - 1.,
            );
            let score = |q: ManifoldPoint3d| dir.dot(crate::precision::wide(q.point));
            let key = |q: ManifoldPoint3d| {
                (
                    q.feature_id,
                    q.subshape_b,
                    q.subshape_a,
                    q.point.x.to_bits(),
                    q.point.y.to_bits(),
                    q.point.z.to_bits(),
                )
            };
            if score(p)
                .total_cmp(&score(*old))
                .then_with(|| old.separation.total_cmp(&p.separation))
                .then_with(|| key(*old).cmp(&key(p)))
                .is_gt()
            {
                *old = p;
            }
        }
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
                    || (a.separation == b.separation
                        && (a.feature_id, a.subshape_b) < (b.feature_id, b.subshape_b))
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
    let MeshScratchBuf { clusters, faces } = scratch.ensure_buf();
    let mut len = 0usize;
    let query = padded(bounds, limit, extra);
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
    let mut hull = matches!(a, Shape3d::ConvexHull(_)).then(HullGeometry::default);
    let pair = PreparedMeshShape::new(a, at, bt, mode, extra, hull.as_mut());
    let mut collect = |face: crate::trimesh::SurfaceTriangle| {
        let id = face.id;
        let mut m = prepared_triangle_patch(
            &pair,
            face,
            limit,
            bf_mode,
            local_move,
            prepared.as_ref(),
            triangles,
            true,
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
            old.merge(&m);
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
        let mut cache = cache;
        mesh.visit_packets(query, mode, true, cache.as_deref_mut(), |face| {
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
            if let Some((first, rest)) = group.split_first()
                && let Some(footprint) = b.footprint(first, bt, one_sided)
                && let material = mesh.material(first.id)
                && (mesh.triangle_materials().is_empty()
                    || rest.iter().all(|f| mesh.material(f.id) == material))
                && let Some(mut patch) = b
                    .welded_face(
                        group,
                        &footprint,
                        query,
                        at,
                        bt,
                        limit,
                        one_sided,
                        cache.as_deref_mut().map(|c| &mut c.plane),
                    )
                    .or_else(|| {
                        if local_move.is_some() {
                            return None;
                        }
                        b.crease_face(
                            group,
                            &footprint,
                            at,
                            bt,
                            limit,
                            cache.map(|c| &mut c.plane),
                        )
                    })
            {
                patch.subshape_materials[1] = material;
                // All points already share one normal and material. Apply
                // canonical deduplication without a second cluster copy.
                patch.point_count = reduce_cluster_points(&mut patch.points, 4, patch.normal) as u8;
                patch.points[patch.point_count as usize..].fill(ManifoldPoint3d::default());
                publish_patch(patch, tb, origin, true, &mut visit);
                return;
            } else {
                for &f in group {
                    collect(f);
                }
            }
        }
    } else if let Some(t) = triangles {
        t.visit_filtered_packets(
            query,
            mode,
            true,
            cache,
            pair.packet_filter(limit, one_sided),
            &mut collect,
        );
    } else {
        mesh.visit_faces(query, mode, collect);
    }
    let single_point = matches!(a, Shape3d::Sphere(_));
    for cluster in &mut clusters[..len] {
        let m = cluster.finalize(single_point);
        if m.point_count == 0 {
            continue;
        }
        publish_patch(m, tb, origin, triangles.is_some(), &mut visit);
    }
}

fn publish_patch(
    mut m: Manifold3d,
    tb: Transform3,
    origin: Vec3,
    local: bool,
    visit: &mut impl FnMut(Manifold3d),
) {
    if local && tb.q != Transform3::IDENTITY.q {
        m.normal = tb.q.rotate(m.normal).flush_subnormal();
        for point in m.points_mut() {
            point.point = tb.q.rotate(point.point);
        }
    }
    visit(m.translated(origin))
}

#[cfg(test)]
pub(super) mod tests;
