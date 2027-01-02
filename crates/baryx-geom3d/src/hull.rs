//! Incremental convex hull cooking, closed half-edge topology and SIMD support queries.
use crate::{
    Box3d, HullDispatchTier, MIN_SHAPE_THICKNESS_3D, MassProperties3d, classify_hull_tier,
    precision::{narrow, wide},
};
use PhysicsError::{CapacityExceeded, DegenerateShape, NonFinite};
use alloc::{collections::BTreeMap, vec, vec::Vec};
use baryx_foundation::{
    error::PhysicsError,
    math::{Aabb3, DVec3, SymMat3, Vec3, abs_f32, max_f32, min_f32},
    simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd},
};

/// Outward unit plane bounding the half-space n·x ≤ offset.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Plane3 {
    /// Unit outward normal.
    pub normal: Vec3,
    /// Signed displacement from the local origin.
    pub offset: f32,
}
impl Plane3 {
    /// Signed distance, positive outside.
    pub fn separation(self, p: Vec3) -> f32 {
        self.normal.dot(p) - self.offset
    }
}
/// Directed edge in a closed, counterclockwise face loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HullHalfEdge {
    /// Next edge around this face.
    pub next: u16,
    /// Oppositely directed edge on the adjacent face.
    pub twin: u16,
    /// Start vertex index.
    pub origin: u16,
    /// Owning face index.
    pub face: u16,
}
/// One planar polygon, viewed from outside the hull.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HullFace {
    /// Entry into the half-edge loop.
    pub first_edge: u16,
    /// Number of boundary edges.
    pub edge_count: u16,
}
/// One representative per twin pair, in increasing half-edge order.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HullEdge {
    pub origin: u16,
    pub twin_origin: u16,
    pub face0: u16,
    pub face1: u16,
    pub half_edge_id: u16,
    pub cos_dihedral: f32,
}

/// Immutable polyhedral core plus a spherical collision margin.
#[derive(Clone, Debug)]
pub struct ConvexHull3d {
    vertices: Vec<Vec3>,
    pub(crate) soa_x: Vec<f32>,
    pub(crate) soa_y: Vec<f32>,
    pub(crate) soa_z: Vec<f32>,
    planes: Vec<Plane3>,
    pub(crate) face_nx: Vec<f32>,
    pub(crate) face_ny: Vec<f32>,
    pub(crate) face_nz: Vec<f32>,
    face_offset: Vec<f32>,
    pub(crate) face_centroid_sep: Vec<f32>,
    pub(crate) aabb: Aabb3,
    pub(crate) edges: Vec<HullEdge>,
    pub(crate) edge_cos: Vec<f32>,
    faces: Vec<HullFace>,
    half_edges: Vec<HullHalfEdge>,
    edge_ids: Vec<u16>,
    edge_axes: Vec<Vec3>,
    vertex_edge: Vec<u16>,
    centroid: Vec3,
    inscribed_radius: f32,
    radius: f32,
    tier: HullDispatchTier,
    unit_mass: MassProperties3d,
}
impl ConvexHull3d {
    /// Exact box with six quadrilateral faces and no rounding.
    pub fn from_box(half_extents: Vec3) -> Result<Self, PhysicsError> {
        let h = Box3d::try_new(half_extents)?.half_extents;
        let vertices = (0..8).map(|i| box_vertex(h, i)).collect();
        Self::assemble(
            vertices,
            BOX_FACES.iter().map(|f| f.to_vec()).collect(),
            0.0,
        )
    }
    /// Cooks a point cloud in canonical order, dropping duplicate and interior points.
    /// The radius expands the result for contacts but does not change the solid's mass.
    pub fn try_from_points(points: &[Vec3], radius: f32) -> Result<Self, PhysicsError> {
        if !radius.is_finite() || points.iter().any(|p| !p.is_finite()) {
            return Err(NonFinite);
        }
        if radius < 0.0 || points.len() < 4 {
            return Err(DegenerateShape);
        }
        let mut v = points.to_vec();
        v.sort_unstable_by(|a, b| {
            a.x.total_cmp(&b.x)
                .then(a.y.total_cmp(&b.y))
                .then(a.z.total_cmp(&b.z))
        });
        v.dedup();
        if v.len() < 4 {
            return Err(DegenerateShape);
        }
        match Self::cook_sorted(&v, radius, Some(1.0e-6)) {
            // Nearly coplanar triangles need not form a single convex polygon
            // at the merge tolerance. Retry with the full f64 triangulation.
            Err(DegenerateShape) => Self::cook_sorted(&v, radius, None),
            result => result,
        }
    }

    fn cook_sorted(v: &[Vec3], radius: f32, tolerance: Option<f32>) -> Result<Self, PhysicsError> {
        let mut polygons = quick_hull(v, tolerance)?;
        let mut remap = vec![usize::MAX; v.len()];
        for &i in polygons.iter().flatten() {
            remap[i] = 0
        }
        let mut vertices = Vec::new();
        for (i, &p) in v.iter().enumerate() {
            if remap[i] == 0 {
                remap[i] = vertices.len();
                vertices.push(p)
            }
        }
        for i in polygons.iter_mut().flatten() {
            *i = remap[*i]
        }
        Self::assemble(vertices, polygons, radius)
    }
    /// Reconstructs a convex hull from explicit ordered vertices and flat CCW face loops,
    /// preserving exact vertex order, face order, half-edge order, and undirected edge IDs.
    ///
    /// Validates finiteness, `convex_radius >= 0`, Euler closure (`V + F == E + 2`), vertex
    /// degrees (`>= 3`), per-face planarity and CCW convexity, outward half-space convexity,
    /// twin-edge manifoldness, single connected component, minimum thickness, and positive volume.
    pub fn from_verified_topology(
        vertices: &[Vec3],
        face_indices: &[u16],
        face_counts: &[u16],
        convex_radius: f32,
    ) -> Result<Self, PhysicsError> {
        if !convex_radius.is_finite() || vertices.iter().any(|p| !p.is_finite()) {
            return Err(NonFinite);
        }
        if convex_radius < 0.0 || vertices.len() < 4 || face_counts.len() < 4 {
            return Err(DegenerateShape);
        }
        if vertices.len() > u16::MAX as usize || face_counts.len() > u16::MAX as usize {
            return Err(CapacityExceeded);
        }
        let mut total_edges = 0usize;
        for &count in face_counts {
            if count < 3 {
                return Err(DegenerateShape);
            }
            total_edges = total_edges
                .checked_add(count as usize)
                .ok_or(CapacityExceeded)?;
        }
        if total_edges != face_indices.len() {
            return Err(PhysicsError::InvalidParameter);
        }
        if total_edges > u16::MAX as usize {
            return Err(CapacityExceeded);
        }
        if !total_edges.is_multiple_of(2)
            || vertices.len() + face_counts.len() != total_edges / 2 + 2
        {
            return Err(DegenerateShape);
        }

        let span = coordinate_span(vertices);

        let mut vertex_degree = vec![0u32; vertices.len()];
        let mut seen_in_face = vec![u32::MAX; vertices.len()];
        let mut polygons = Vec::with_capacity(face_counts.len());
        let mut cursor = 0usize;
        for (face_idx, &count) in face_counts.iter().enumerate() {
            let n = count as usize;
            let slice = &face_indices[cursor..cursor + n];
            cursor += n;
            let mut poly = Vec::with_capacity(n);
            for &raw_idx in slice {
                let idx = raw_idx as usize;
                if idx >= vertices.len() || seen_in_face[idx] == face_idx as u32 {
                    return Err(DegenerateShape);
                }
                seen_in_face[idx] = face_idx as u32;
                vertex_degree[idx] += 1;
                poly.push(idx);
            }
            // Verify face planarity and CCW polygon convexity before full assembly.
            let origin = wide(vertices[poly[0]]);
            let mut area = wide(Vec3::ZERO);
            for i in 0..n {
                let a = wide(vertices[poly[i]]);
                let b = wide(vertices[poly[(i + 1) % n]]);
                area += (a - origin).cross(b - origin);
            }
            let area_len = crate::precision::sqrt(area.length_squared());
            if !area_len.is_finite() || area_len <= 0.0 {
                return Err(DegenerateShape);
            }
            let inv_area = 1.0 / area_len;
            let face_n = area * inv_area;
            let plane_tol = plane_tolerance(face_n, span);
            for &idx in &poly {
                let d = (face_n.dot(origin - wide(vertices[idx]))) as f32;
                if !d.is_finite() || abs_f32(d) > plane_tol {
                    return Err(DegenerateShape);
                }
            }
            for i in 0..n {
                let prev = wide(vertices[poly[(i + n - 1) % n]]);
                let curr = wide(vertices[poly[i]]);
                let next = wide(vertices[poly[(i + 1) % n]]);
                let e1 = curr - prev;
                let e2 = next - curr;
                let corner = e1.cross(e2).dot(face_n);
                let edge_scale = crate::precision::sqrt(e1.length_squared() * e2.length_squared());
                // Both the signed turn and edge product have units of area.
                if !corner.is_finite() || corner < -16. * f64::from(f32::EPSILON) * edge_scale {
                    return Err(DegenerateShape);
                }
            }
            polygons.push(poly);
        }
        if vertex_degree.iter().any(|&deg| deg < 3) {
            return Err(DegenerateShape);
        }

        let hull = Self::assemble(vertices.to_vec(), polygons, convex_radius)?;

        // Reject self-adjacent faces and disconnected multi-component hulls.
        for e in &hull.half_edges {
            if hull.half_edges[e.twin as usize].face == e.face {
                return Err(DegenerateShape);
            }
        }
        let mut visited = vec![false; hull.faces.len()];
        let mut queue = Vec::with_capacity(hull.faces.len());
        visited[0] = true;
        queue.push(0usize);
        let mut head = 0usize;
        while head < queue.len() {
            let f_idx = queue[head];
            head += 1;
            let f = hull.faces[f_idx];
            let mut e_idx = f.first_edge;
            for _ in 0..f.edge_count {
                let e = hull.half_edges[e_idx as usize];
                let nb = hull.half_edges[e.twin as usize].face as usize;
                if !visited[nb] {
                    visited[nb] = true;
                    queue.push(nb);
                }
                e_idx = e.next;
            }
        }
        if queue.len() != hull.faces.len() {
            return Err(DegenerateShape);
        }

        Ok(hull)
    }
    // An invertible diagonal map preserves incidence. Reuse the exact face loops
    // instead of reclassifying nearly coplanar points with QuickHull tolerances.
    pub(crate) fn scaled(
        &self,
        vertices: Vec<Vec3>,
        radius: f32,
        mirrored: bool,
    ) -> Result<Self, PhysicsError> {
        if !radius.is_finite() || vertices.iter().any(|v| !v.is_finite()) {
            return Err(NonFinite);
        }
        let mut polygons = Vec::with_capacity(self.faces.len());
        for face in &self.faces {
            let mut edge = face.first_edge;
            let mut polygon = Vec::with_capacity(face.edge_count as usize);
            for _ in 0..face.edge_count {
                let half = self.half_edges[edge as usize];
                polygon.push(half.origin as usize);
                edge = half.next;
            }
            if mirrored {
                polygon[1..].reverse()
            }
            polygons.push(polygon);
        }
        Self::assemble(vertices, polygons, radius)
    }
    fn assemble(
        vertices: Vec<Vec3>,
        polygons: Vec<Vec<usize>>,
        radius: f32,
    ) -> Result<Self, PhysicsError> {
        let count: usize = polygons.iter().map(Vec::len).sum();
        if count > u16::MAX as usize {
            return Err(CapacityExceeded);
        }
        if vertices.len() < 4 || vertices.len() + polygons.len() != count / 2 + 2 {
            return Err(DegenerateShape);
        }
        let span = coordinate_span(&vertices);

        let mut faces = Vec::new();
        let mut planes = Vec::new();
        let mut half_edges = Vec::with_capacity(count);
        let mut directed = BTreeMap::new();
        let mut vertex_edge = vec![u16::MAX; vertices.len()];
        for (face, poly) in polygons.iter().enumerate() {
            let first = half_edges.len();
            let n = poly.len();
            if n < 3 {
                return Err(DegenerateShape);
            }
            let origin = vertices[poly[0]];
            let mut area = wide(Vec3::ZERO);
            for (i, &a) in poly.iter().enumerate() {
                let j = (i + 1) % n;
                let b = poly[j];
                area += (wide(vertices[a]) - wide(origin)).cross(wide(vertices[b]) - wide(origin));
                let he_idx = half_edges.len();
                if directed.insert((a, b), he_idx).is_some() {
                    return Err(DegenerateShape);
                }
                if vertex_edge[a] == u16::MAX {
                    vertex_edge[a] = he_idx as u16;
                }
                half_edges.push(HullHalfEdge {
                    origin: a as u16,
                    next: (first + j) as u16,
                    twin: 0,
                    face: face as u16,
                });
            }
            let inv_area = 1.0 / crate::precision::sqrt(area.length_squared());
            let face_n = area * inv_area;
            let normal = narrow(face_n);
            let plane_tol = plane_tolerance(face_n, span);
            if normal == Vec3::ZERO || !normal.is_finite() {
                return Err(DegenerateShape);
            }
            let mut width = 0.0;
            for &p in &vertices {
                // Test against the unrounded plane, including its defining vertices.
                let d = (area.dot(wide(origin) - wide(p)) * inv_area) as f32;
                if d < -plane_tol {
                    return Err(DegenerateShape);
                }
                width = max_f32(width, d)
            }
            if width < MIN_SHAPE_THICKNESS_3D {
                return Err(DegenerateShape);
            }
            planes.push(Plane3 {
                normal,
                offset: wide(normal).dot(wide(origin)) as f32,
            });
            faces.push(HullFace {
                first_edge: first as u16,
                edge_count: n as u16,
            });
        }
        for (&(a, b), &i) in &directed {
            half_edges[i].twin = *directed.get(&(b, a)).ok_or(DegenerateShape)? as u16
        }
        let mut edge_ids = vec![0u16; half_edges.len()];
        let mut edges = Vec::with_capacity(count / 2);
        for i in 0..half_edges.len() {
            let twin = half_edges[i].twin as usize;
            if i < twin {
                let id = edges.len() as u16;
                edge_ids[i] = id;
                edge_ids[twin] = id;
                let (a, b) = (half_edges[i], half_edges[twin]);
                edges.push(HullEdge {
                    origin: a.origin,
                    twin_origin: b.origin,
                    face0: a.face,
                    face1: b.face,
                    half_edge_id: i as u16,
                    cos_dihedral: planes[a.face as usize]
                        .normal
                        .dot(planes[b.face as usize].normal),
                });
            }
        }
        let is_canonical_box = vertices.len() == 8
            && radius == 0.0
            && polygons.len() == 6
            && Box3d::try_new(vertices[7]).is_ok()
            && (0..8).all(|i| vertices[i] == box_vertex(vertices[7], i))
            && polygons
                .iter()
                .zip(BOX_FACES.iter())
                .all(|(p, f)| p.as_slice() == f.as_slice());
        let unit_mass = if is_canonical_box {
            crate::Shape3d::Box(Box3d {
                half_extents: vertices[7],
            })
            .compute_mass_properties(1.0)
        } else {
            integrate(&vertices, &polygons)
        };
        if unit_mass.mass <= 0.0 {
            return Err(DegenerateShape);
        }
        let centroid = if is_canonical_box {
            Vec3::ZERO
        } else {
            unit_mass.center
        };
        let inscribed_radius = planes.iter().zip(&polygons).fold(f32::MAX, |r, (p, f)| {
            min_f32(r, p.normal.dot(vertices[f[0]] - centroid))
        });
        // Face widths alone miss antipodal skew edges (e.g. a regular tetrahedron).
        // A sufficiently large interior ball already certifies every possible width.
        if inscribed_radius * 2.0 < MIN_SHAPE_THICKNESS_3D {
            check_edge_widths(&vertices, &half_edges, &planes)?;
        }
        let tier = classify_hull_tier(vertices.len(), faces.len(), count / 2);
        let padded = vertices.len().next_multiple_of(8);
        let pack = |get: fn(Vec3) -> f32| {
            let mut data: Vec<_> = vertices.iter().copied().map(get).collect();
            data.resize(padded, data[0]);
            data
        };
        let pack_face = |get: fn(Plane3) -> f32| {
            let mut data: Vec<_> = planes.iter().copied().map(get).collect();
            data.resize(planes.len().next_multiple_of(8), 0.0);
            data
        };
        let face_centroid_sep = {
            let mut data: Vec<_> = planes
                .iter()
                .map(|p| (wide(p.normal).dot(wide(centroid)) - f64::from(p.offset)) as f32)
                .collect();
            data.resize(planes.len().next_multiple_of(8), 0.0);
            data
        };
        let edge_cos = if tier == HullDispatchTier::FastSimdSat {
            let mut data: Vec<_> = edges.iter().map(|e| e.cos_dihedral).collect();
            data.resize(edges.len().next_multiple_of(8), 0.0);
            data
        } else {
            Vec::new()
        };
        Ok(Self {
            face_nx: pack_face(|p| p.normal.x),
            face_ny: pack_face(|p| p.normal.y),
            face_nz: pack_face(|p| p.normal.z),
            face_offset: pack_face(|p| p.offset),
            face_centroid_sep,
            // Incident selection uses |axis dot normal|, so twins share one
            // normalized axis. Keep the original rounding and tie order.
            edge_axes: edges
                .iter()
                .map(|e| {
                    (vertices[e.twin_origin as usize] - vertices[e.origin as usize])
                        .normalize_or_zero()
                })
                .collect(),
            edge_cos,
            edges,
            aabb: vertices
                .iter()
                .fold(Aabb3::EMPTY, |bounds, &v| bounds.union(Aabb3::new(v, v))),
            soa_x: pack(|v| v.x),
            soa_y: pack(|v| v.y),
            soa_z: pack(|v| v.z),
            vertices,
            planes,
            faces,
            half_edges,
            edge_ids,
            vertex_edge,
            centroid,
            inscribed_radius,
            radius,
            tier,
            unit_mass,
        })
    }
    /// Unique core vertices, without padding.
    pub fn vertices(&self) -> &[Vec3] {
        &self.vertices
    }
    /// Bounding planes in face order.
    pub fn planes(&self) -> &[Plane3] {
        &self.planes
    }
    /// Polygon loops in the half-edge table.
    pub fn faces(&self) -> &[HullFace] {
        &self.faces
    }
    /// All directed edges, including twins.
    pub fn half_edges(&self) -> &[HullHalfEdge] {
        &self.half_edges
    }
    /// Dense undirected edge index per half-edge (`0..128` for `FastSimdSat` hulls).
    pub fn edge_ids(&self) -> &[u16] {
        &self.edge_ids
    }
    /// Iterates the ordered CCW vertex indices of `face_index` without allocation.
    /// Returns an empty iterator if `face_index` is out of bounds.
    pub fn face_vertex_indices(&self, face_index: usize) -> impl Iterator<Item = u16> + '_ {
        let (mut edge, remaining) = self
            .faces
            .get(face_index)
            .map_or((0u16, 0u16), |f| (f.first_edge, f.edge_count));
        (0..remaining).map(move |_| {
            let e = self.half_edges[edge as usize];
            edge = e.next;
            e.origin
        })
    }
    /// Exports exact ordered CCW face vertex loops as flat `(face_indices, face_counts)`
    /// suitable for [`Self::from_verified_topology`].
    pub fn face_loops_flat(&self) -> (Vec<u16>, Vec<u16>) {
        let mut indices = Vec::with_capacity(self.half_edges.len());
        let mut counts = Vec::with_capacity(self.faces.len());
        for face in &self.faces {
            counts.push(face.edge_count);
            let mut edge = face.first_edge;
            for _ in 0..face.edge_count {
                let e = self.half_edges[edge as usize];
                indices.push(e.origin);
                edge = e.next;
            }
        }
        (indices, counts)
    }
    /// Volume centroid.
    pub fn centroid(&self) -> Vec3 {
        self.centroid
    }
    /// Largest sphere centered on the centroid contained in the core.
    pub fn inscribed_radius(&self) -> f32 {
        self.inscribed_radius
    }
    /// Spherical margin.
    pub fn radius(&self) -> f32 {
        self.radius
    }
    /// Dispatch tier including the undirected edge limit.
    pub fn tier(&self) -> HullDispatchTier {
        self.tier
    }
    /// Cached solid mass properties at unit density.
    pub fn unit_mass(&self) -> MassProperties3d {
        self.unit_mass
    }
    /// Dense undirected edge index for a half-edge (`0..128` for `FastSimdSat` hulls).
    #[inline]
    pub(crate) fn undirected_edge_id(&self, half_edge: usize) -> u16 {
        self.edge_ids[half_edge]
    }
    /// Box3D-style vertex-rooted incident face lookup: finds the deepest support vertex along
    /// `-local_ref_normal`, picks the incident edge most perpendicular to `local_ref_normal`,
    /// then chooses the adjacent face most anti-parallel to `local_ref_normal`.
    pub(crate) fn find_incident_face(&self, local_ref_normal: Vec3, mode: SimdMode) -> usize {
        let (v_idx, _) = self.support_vertex_simd(-local_ref_normal, mode);
        self.find_incident_face_from_vertex(v_idx, local_ref_normal)
    }

    pub(crate) fn find_incident_face_from_vertex(
        &self,
        v_idx: usize,
        local_ref_normal: Vec3,
    ) -> usize {
        let start = self.vertex_edge[v_idx];
        if start == u16::MAX {
            let mut best = 0;
            let mut best_dot = self.planes[0].normal.dot(local_ref_normal);
            for (j, plane) in self.planes.iter().enumerate().skip(1) {
                let d = plane.normal.dot(local_ref_normal);
                if d < best_dot {
                    best_dot = d;
                    best = j;
                }
            }
            return best;
        }
        let mut min_edge = start;
        let mut min_proj = f32::INFINITY;
        let mut edge_idx = start;
        let max_walk = self.half_edges.len();
        for _ in 0..max_walk {
            let e = self.half_edges[edge_idx as usize];
            let twin = self.half_edges[e.twin as usize];
            let axis = self.edge_axes[self.edge_ids[edge_idx as usize] as usize];
            if axis != Vec3::ZERO {
                let proj = abs_f32(axis.dot(local_ref_normal));
                if proj < min_proj {
                    min_proj = proj;
                    min_edge = edge_idx;
                }
            }
            edge_idx = twin.next;
            if edge_idx == start {
                break;
            }
        }
        let e = self.half_edges[min_edge as usize];
        let twin = self.half_edges[e.twin as usize];
        let f1 = e.face as usize;
        let f2 = twin.face as usize;
        if self.planes[f1].normal.dot(local_ref_normal)
            < self.planes[f2].normal.dot(local_ref_normal)
        {
            f1
        } else {
            f2
        }
    }
    #[inline(always)]
    pub(crate) fn face_dots<S: Simd, const PLANES: bool>(&self, s: S, d: Vec3, out: &mut [f32]) {
        for i in (0..self.face_nx.len()).step_by(S::LANES) {
            let x = s.mul(s.load_f32s(&self.face_nx[i..]), s.splat_f32(d.x));
            let y = s.mul(s.load_f32s(&self.face_ny[i..]), s.splat_f32(d.y));
            let z = s.mul(s.load_f32s(&self.face_nz[i..]), s.splat_f32(d.z));
            let mut dot = s.add(s.add(x, y), z);
            if PLANES {
                dot = s.sub(dot, s.load_f32s(&self.face_offset[i..]));
            }
            s.store_f32s(dot, &mut out[i..]);
        }
    }

    #[inline(always)]
    fn vertex_dots<S: Simd>(&self, s: S, i: usize, d: Vec3) -> S::F32s {
        let x = s.mul(s.load_f32s(&self.soa_x[i..]), s.splat_f32(d.x));
        let y = s.mul(s.load_f32s(&self.soa_y[i..]), s.splat_f32(d.y));
        let z = s.mul(s.load_f32s(&self.soa_z[i..]), s.splat_f32(d.z));
        s.add(s.add(x, y), z)
    }

    // Padding duplicates vertex zero, so no tail mask or index tags are needed.
    #[inline(always)]
    pub(crate) fn support_max_dot<S: Simd>(&self, s: S, d: Vec3) -> f32 {
        let mut best = s.splat_f32(f32::NEG_INFINITY);
        for i in (0..self.soa_x.len()).step_by(S::LANES) {
            best = s.max(best, self.vertex_dots(s, i, d));
        }
        s.horizontal_max_f32(best)
    }

    #[inline(always)]
    pub(crate) fn support_index_with_simd<S: Simd>(&self, s: S, d: Vec3) -> usize {
        self.support_projection::<S, false>(s, d).1
    }

    // Preserve the full projection for SAT and the first winning vertex for
    // the probe and incident-face walk. Equal values keep the earlier tag.
    #[inline(always)]
    pub(crate) fn support_projection<S: Simd, const SAT: bool>(
        &self,
        s: S,
        d: Vec3,
    ) -> (f32, usize) {
        debug_assert!(self.vertices.len() <= 128);
        let mut best = s.splat_f32(f32::NEG_INFINITY);
        // Compare full projections before tagging. Embedding directly into a projection
        // would discard seven significant bits for nearly coplanar support vertices.
        let bias = s.splat_f32(1.0 + 16.0 * f32::EPSILON);
        let mut tags = s.embed_index(bias, 0);
        for i in (0..self.soa_x.len()).step_by(S::LANES) {
            let dot = self.vertex_dots(s, i, d);
            let take = s.cmp_gt(dot, best);
            tags = s.select(take, s.embed_index(bias, i as u32), tags);
            // SAT must use exactly the same max operation as support_max_dot,
            // including the last operand on a tie. Tags still select the first.
            best = if SAT {
                s.max(best, dot)
            } else {
                s.select(take, dot, best)
            };
        }
        let max = s.horizontal_max_f32(best);
        let index = s.min_index(s.select(
            s.cmp_eq(best, s.splat_f32(max)),
            tags,
            s.splat_f32(f32::INFINITY),
        )) as usize;
        (max, index)
    }

    /// Negated SoA transform `out = -(R * v (+ p))` matching `Mat3::mul_vec3` addition order.
    #[inline(always)]
    pub(crate) fn negative_transform_soa<S: Simd, const POINT: bool>(
        s: S,
        r: baryx_foundation::math::Mat3,
        p: Vec3,
        src: [&[f32]; 3],
        dst: [&mut [f32]; 3],
    ) {
        let [in_x, in_y, in_z] = src;
        let [out_x, out_y, out_z] = dst;
        let r0x = s.splat_f32(r.x_axis.x);
        let r0y = s.splat_f32(r.y_axis.x);
        let r0z = s.splat_f32(r.z_axis.x);
        let r1x = s.splat_f32(r.x_axis.y);
        let r1y = s.splat_f32(r.y_axis.y);
        let r1z = s.splat_f32(r.z_axis.y);
        let r2x = s.splat_f32(r.x_axis.z);
        let r2y = s.splat_f32(r.y_axis.z);
        let r2z = s.splat_f32(r.z_axis.z);
        let px = s.splat_f32(p.x);
        let py = s.splat_f32(p.y);
        let pz = s.splat_f32(p.z);
        for i in (0..in_x.len()).step_by(S::LANES) {
            let vx = s.load_f32s(&in_x[i..]);
            let vy = s.load_f32s(&in_y[i..]);
            let vz = s.load_f32s(&in_z[i..]);
            let mut ox = s.add(s.add(s.mul(r0x, vx), s.mul(r0y, vy)), s.mul(r0z, vz));
            let mut oy = s.add(s.add(s.mul(r1x, vx), s.mul(r1y, vy)), s.mul(r1z, vz));
            let mut oz = s.add(s.add(s.mul(r2x, vx), s.mul(r2y, vy)), s.mul(r2z, vz));
            if POINT {
                ox = s.add(ox, px);
                oy = s.add(oy, py);
                oz = s.add(oz, pz);
            }
            s.store_f32s(s.neg(ox), &mut out_x[i..]);
            s.store_f32s(s.neg(oy), &mut out_y[i..]);
            s.store_f32s(s.neg(oz), &mut out_z[i..]);
        }
    }

    /// Maximizes the local dot product, taking the first vertex on exact ties.
    pub fn support_vertex_simd(&self, dir: Vec3, mode: SimdMode) -> (usize, Vec3) {
        let i = if !dir.is_finite() {
            0
        } else if self.vertices.len() > 128 {
            let mut best = 0;
            for i in 1..self.vertices.len() {
                if self.vertices[i].dot(dir) > self.vertices[best].dot(dir) {
                    best = i
                }
            }
            best
        } else {
            dispatch_simd(SimdLevel::resolve(mode), Support(self, dir))
        };
        (i, self.vertices[i])
    }
}
fn check_edge_widths(
    v: &[Vec3],
    edges: &[HullHalfEdge],
    planes: &[Plane3],
) -> Result<(), PhysicsError> {
    let unique = edges
        .iter()
        .enumerate()
        .filter(|(i, e)| *i < e.twin as usize)
        .map(|(_, e)| {
            let twin = edges[e.twin as usize];
            let a = v[e.origin as usize];
            (
                a,
                v[twin.origin as usize] - a,
                planes[e.face as usize].normal,
                planes[twin.face as usize].normal,
            )
        })
        .collect::<Vec<_>>();
    for (i, &(a, u, x, y)) in unique.iter().enumerate() {
        for &(b, w, r, s) in &unique[..i] {
            if x.dot(w) * y.dot(w) >= 0.0 || r.dot(u) * s.dot(u) >= 0.0 {
                continue;
            }
            let n = u.cross(w).normalize_or_zero();
            if n == Vec3::ZERO || abs_f32((a - b).dot(n)) >= MIN_SHAPE_THICKNESS_3D {
                continue;
            }
            // Check the actual support interval, avoiding a rejection for edges on
            // the same side or a pair whose supporting arcs do not intersect.
            let (mut lo, mut hi) = (0.0, 0.0);
            for &p in v {
                let d = (p - a).dot(n);
                lo = min_f32(lo, d);
                hi = max_f32(hi, d);
                if hi - lo >= MIN_SHAPE_THICKNESS_3D {
                    break;
                }
            }
            if hi - lo < MIN_SHAPE_THICKNESS_3D {
                return Err(DegenerateShape);
            }
        }
    }
    Ok(())
}

struct Support<'a>(&'a ConvexHull3d, Vec3);
impl SimdDispatch for Support<'_> {
    type Output = usize;
    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> usize {
        self.0.support_index_with_simd(s, self.1)
    }
}

pub(crate) const BOX_FACES: [[usize; 4]; 6] = [
    [0, 4, 6, 2],
    [1, 3, 7, 5],
    [0, 1, 5, 4],
    [2, 6, 7, 3],
    [0, 2, 3, 1],
    [4, 5, 7, 6],
];
pub(crate) fn box_vertex(h: Vec3, i: usize) -> Vec3 {
    Vec3::new(
        if i & 1 == 0 { -h.x } else { h.x },
        if i & 2 == 0 { -h.y } else { h.y },
        if i & 4 == 0 { -h.z } else { h.z },
    )
}

// Accumulate determinants and moments in double precision during cooking only.
fn triple(a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let [x, y, z] = [a.x as f64, a.y as f64, a.z as f64];
    let [u, v, w] = [b.x as f64, b.y as f64, b.z as f64];
    x * (v * c.z as f64 - w * c.y as f64)
        + y * (w * c.x as f64 - u * c.z as f64)
        + z * (u * c.y as f64 - v * c.x as f64)
}
#[derive(Clone, Copy)]
struct Triangle {
    ids: [usize; 3],
    normal: Vec3,
    inv_area: f64,
}
impl Triangle {
    fn new(v: &[Vec3], ids: [usize; 3]) -> Result<Self, PhysicsError> {
        let [a, b, c] = ids.map(|i| v[i]);
        let n = (b - a).cross(c - a);
        let len = n.length();
        if !len.is_finite() || len <= 1.0e-20 {
            return Err(DegenerateShape);
        }
        Ok(Self {
            ids,
            normal: n * (1.0 / len),
            inv_area: 1.0 / len as f64,
        })
    }
    fn distance(self, v: &[Vec3], p: Vec3) -> f32 {
        let [a, b, c] = self.ids.map(|i| v[i]);
        (triple(b - a, c - a, p - a) * self.inv_area) as f32
    }
    fn toggle(self, edges: &mut BTreeMap<(usize, usize), ()>) {
        let [a, b, c] = self.ids;
        for (i, j) in [(a, b), (b, c), (c, a)] {
            if edges.remove(&(j, i)).is_none() {
                edges.insert((i, j), ());
            }
        }
    }
}
fn coordinate_span(vertices: &[Vec3]) -> DVec3 {
    let mut lo = vertices[0];
    let mut hi = vertices[0];
    for &p in &vertices[1..] {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    wide(hi) - wide(lo)
}

fn plane_tolerance(normal: DVec3, span: DVec3) -> f32 {
    // Bound the absolute terms of the local dot product on this face.
    let projected = normal.abs().dot(span);
    max_f32(2.0e-5, (16.0 * f64::from(f32::EPSILON) * projected) as f32)
}

fn quick_hull(v: &[Vec3], tolerance: Option<f32>) -> Result<Vec<Vec<usize>>, PhysicsError> {
    let mut vmin = v[0];
    let mut vmax = v[0];
    for &p in &v[1..] {
        vmin = vmin.min(p);
        vmax = vmax.max(p);
    }
    // Every determinant below is relative to a triangle vertex. Measure
    // tolerance in the same local frame, keeping the original vertex bits.
    let extent = (wide(vmax) - wide(vmin)) * 0.5;
    let max_extent = (extent.x + extent.y + extent.z) as f32;
    // Never let a long tangential axis hide a valid minimum-width ridge.
    let eps = min_f32(
        MIN_SHAPE_THICKNESS_3D / 64.,
        max_f32(
            tolerance.unwrap_or_default(),
            4.0 * f32::EPSILON * max_extent,
        ),
    );
    let points: Vec<_> = v.iter().copied().map(wide).collect();
    let hull = crate::quickhull::build(
        &points,
        points.len(),
        if tolerance.is_some() {
            f64::from(eps)
        } else {
            0.
        },
    )
    .ok_or(DegenerateShape)?;
    if hull.faces.len() > u16::MAX as usize {
        return Err(CapacityExceeded);
    }
    if tolerance.is_none() {
        return Ok(hull.faces.iter().map(|f| f.tri.to_vec()).collect());
    }
    let mut tris = hull
        .faces
        .iter()
        .map(|f| Triangle::new(v, f.tri))
        .collect::<Result<Vec<_>, _>>()?;
    // Cancel internal diagonals in each supporting plane, then follow its single boundary.
    let mut polygons = Vec::new();
    while let Some(seed) = tris.pop() {
        let mut edges = BTreeMap::new();
        seed.toggle(&mut edges);
        tris.retain(|t| {
            if seed.normal.dot(t.normal) > 0.99999
                && t.ids
                    .iter()
                    .all(|&i| abs_f32(seed.distance(v, v[i])) <= eps)
            {
                t.toggle(&mut edges);
                false
            } else {
                true
            }
        });
        let mut next = BTreeMap::new();
        for ((i, j), ()) in edges {
            if next.insert(i, j).is_some() {
                return Err(DegenerateShape);
            }
        }
        let mut p = *next.keys().next().ok_or(DegenerateShape)?;
        let mut poly = Vec::new();
        while let Some(q) = next.remove(&p) {
            poly.push(p);
            p = q
        }
        if !next.is_empty() || p != poly[0] {
            return Err(DegenerateShape);
        }
        let n = poly.len();
        let mut corners = Vec::new();
        for i in 0..n {
            let x = v[poly[(i + n - 1) % n]];
            let y = v[poly[i]];
            let z = v[poly[(i + 1) % n]];
            if (y - x).cross(z - x).length() > eps * (z - x).length() {
                corners.push(poly[i])
            }
        }
        polygons.push(corners)
    }
    Ok(polygons)
}
fn integrate(v: &[Vec3], polys: &[Vec<usize>]) -> MassProperties3d {
    let origin = v[0];
    let mut volume = 0.0;
    let mut first = [0.0; 3];
    let mut second = [0.0; 6];
    let pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
    for f in polys {
        for i in 2..f.len() {
            let vs = [f[0], f[i - 1], f[i]].map(|j| v[j] - origin);
            let dv = triple(vs[0], vs[1], vs[2]) / 6.0;
            volume += dv;
            let coords = vs.map(|p| [p.x as f64, p.y as f64, p.z as f64]);
            let sum =
                core::array::from_fn::<_, 3, _>(|k| coords[0][k] + coords[1][k] + coords[2][k]);
            for k in 0..3 {
                first[k] += dv * sum[k] / 4.0
            }
            // Integral of barycentric products: V/10 on the diagonal, V/20 elsewhere.
            for (k, (r, c)) in pairs.into_iter().enumerate() {
                let diag = coords.iter().map(|p| p[r] * p[c]).sum::<f64>();
                second[k] += dv * (sum[r] * sum[c] + diag) / 20.0;
            }
        }
    }
    if volume <= 0.0 {
        return MassProperties3d::default();
    }
    let mean = first.map(|x| x / volume);
    for (k, (r, c)) in pairs.into_iter().enumerate() {
        second[k] -= volume * mean[r] * mean[c]
    }
    let [x, y, z, xy, xz, yz] = second;
    let center = origin + Vec3::new(mean[0] as f32, mean[1] as f32, mean[2] as f32);
    MassProperties3d::new(
        volume as f32,
        center,
        SymMat3 {
            xx: (y + z) as f32,
            yy: (x + z) as f32,
            zz: (x + y) as f32,
            xy: -xy as f32,
            xz: -xz as f32,
            yz: -yz as f32,
        },
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape3d;
    use baryx_foundation::math::sin_cos;
    #[test]
    fn long_box_rejects_a_dimple_in_its_thin_axis() {
        let h = Vec3::new(4096., 1., 1.);
        let mut indices: Vec<_> = BOX_FACES[..5].iter().flatten().map(|&i| i as u16).collect();
        indices.extend([4, 5, 8, 5, 7, 8, 7, 6, 8, 6, 4, 8]);
        for shift in [Vec3::ZERO, Vec3::X * 131_072.] {
            let mut vertices: Vec<_> = (0..8).map(|i| box_vertex(h, i) + shift).collect();
            vertices.push(shift + Vec3::Z * (1. - 3. / 512.));
            assert_eq!(
                ConvexHull3d::from_verified_topology(
                    &vertices,
                    &indices,
                    &[4, 4, 4, 4, 4, 3, 3, 3, 3],
                    0.
                )
                .unwrap_err(),
                DegenerateShape
            );
        }
    }

    #[test]
    fn translated_topology_rejects_a_cap_cutting_off_a_retained_vertex() {
        // Replacing just the -Y face leaves a closed mesh whose new 0-X
        // triangle excludes Y. No translation can make it convex.
        let triangles = [0, 2, 1, 0, 1, 4, 1, 3, 4, 3, 0, 4, 0, 3, 2, 1, 2, 3];
        let points = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::new(0.5, -2e-6, -5e-7),
        ];
        for shift in [Vec3::ZERO, Vec3::X * 131_072.] {
            let vertices = points.map(|p| p + shift);
            assert_eq!(
                ConvexHull3d::from_verified_topology(&vertices, &triangles, &[3; 6], 0.)
                    .unwrap_err(),
                DegenerateShape
            );
        }
    }

    #[test]
    fn translated_grazing_cap_preserves_supporting_faces() {
        let points = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::new(0.5, -2e-6, -5e-7),
        ];
        let cook = |shift| {
            let cloud = points.map(|p| p + shift);
            let hull = ConvexHull3d::try_from_points(&cloud, 0.).unwrap();
            assert_eq!(hull.vertices().len(), 5);
            for (i, plane) in hull.planes().iter().enumerate() {
                let anchor = hull.vertices()[hull.face_vertex_indices(i).next().unwrap() as usize];
                assert!(cloud.iter().all(|&p| plane.normal.dot(p - anchor) <= 1e-6));
            }
            hull.face_loops_flat()
        };
        assert_eq!(cook(Vec3::ZERO), cook(Vec3::X * 131_072.));
    }

    #[test]
    fn cube_with_two_grazing_ridges_has_supporting_faces() {
        let mut points = ConvexHull3d::from_box(Vec3::splat(0.5))
            .unwrap()
            .vertices()
            .iter()
            .map(|&p| p - Vec3::splat(0.5))
            .collect::<Vec<_>>();
        points.push(Vec3::new(-0.5, 1.1e-6, 0.9e-6));
        let tiny = 1. / (1u64 << 45) as f32;
        points.push(Vec3::new(tiny, -0.5, tiny * 0.5));
        let hull = ConvexHull3d::try_from_points(&points, 0.).unwrap();
        for (i, plane) in hull.planes().iter().enumerate() {
            let anchor = hull.vertices()[hull.face_vertex_indices(i).next().unwrap() as usize];
            for &p in &points {
                assert!(
                    wide(plane.normal).dot(wide(p) - wide(anchor)) <= 1e-9,
                    "face {i}: {plane:?}, anchor {anchor:?}, point {p:?}"
                );
            }
        }
    }

    #[test]
    fn noisy_unit_cube_top_cooks_without_losing_closure() {
        let mut seed = 71u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as f32 / u32::MAX as f32
        };
        for trial in 0..500 {
            let mut points = Vec::new();
            for i in 0..8 {
                points.push(Vec3::new(
                    (i & 1) as f32,
                    ((i >> 1) & 1) as f32,
                    (i >> 2) as f32,
                ));
            }
            for _ in 0..30 {
                points.push(Vec3::new(random(), 1. + (random() - 0.5) * 6e-5, random()));
            }
            assert!(
                ConvexHull3d::try_from_points(&points, 0.).is_ok(),
                "trial {trial}"
            );
        }
    }
    #[test]
    fn large_prism_edges_are_dense_and_unique_across_twins() {
        let h = prism(100);
        let mut counts = vec![0; h.half_edges.len() / 2];
        assert!(counts.len() > 255);
        for (i, e) in h.half_edges.iter().enumerate() {
            let id = h.edge_ids()[i];
            assert_eq!(id, h.edge_ids()[e.twin as usize]);
            counts[id as usize] += 1;
        }
        assert!(counts.iter().all(|&n| n == 2));
        let (indices, counts) = h.face_loops_flat();
        let copy =
            ConvexHull3d::from_verified_topology(h.vertices(), &indices, &counts, 0.).unwrap();
        assert_eq!(copy.edge_ids(), h.edge_ids());
    }
    #[test]
    fn long_boxes_retain_thin_faces_and_reject_reflex_loops() {
        let h = Vec3::new(524288., 1., 0.01);
        let cloud = core::array::from_fn::<_, 8, _>(|i| box_vertex(h, i));
        let solid = ConvexHull3d::try_from_points(&cloud, 0.).unwrap();
        assert_eq!(solid.vertices().len(), 8);
        let (indices, counts) = solid.face_loops_flat();
        ConvexHull3d::from_verified_topology(solid.vertices(), &indices, &counts, 0.).unwrap();
        // Partition the same planar end cap into a concave pentagon and a
        // pair of triangles. Every vertex still has degree at least three.
        let mut vertices = cloud.to_vec();
        vertices.push(Vec3::new(-h.x, 0., 0.));
        vertices.push(Vec3::new(-h.x, 0., h.z));
        let mut loops = vec![0, 4, 8, 6, 2, 4, 9, 8, 9, 6, 8];
        for face in &BOX_FACES[1..] {
            loops.extend(face.iter().map(|&i| i as u16));
        }
        loops.push(9);
        assert!(
            ConvexHull3d::from_verified_topology(&vertices, &loops, &[5, 3, 3, 4, 4, 4, 4, 5], 0.)
                .is_err()
        );
    }
    fn prism(n: usize) -> ConvexHull3d {
        let mut points = Vec::new();
        for i in 0..n {
            let (s, c) = sin_cos(core::f32::consts::TAU * i as f32 / n as f32);
            for y in [-1.0, 1.0] {
                points.push(Vec3::new(c, y, s))
            }
        }
        ConvexHull3d::try_from_points(&points, 0.0).unwrap()
    }
    #[test]
    fn translated_box_cloud_merges_faces_and_preserves_central_tensor() {
        let h = Vec3::new(2.0, 3.0, 4.0);
        let t = Vec3::new(32768.0, -1024.0, 4096.0);
        let mut v = Vec::new();
        for x in -2..=2 {
            for y in -3..=3 {
                for z in [-4.0, 0.0, 4.0] {
                    v.push(t + Vec3::new(x as f32, y as f32, z))
                }
            }
        }
        v.push(v[0]);
        let hull = ConvexHull3d::try_from_points(&v, 0.0).unwrap();
        v.reverse();
        let reversed = ConvexHull3d::try_from_points(&v, 0.0).unwrap();
        assert_eq!(hull.half_edges(), reversed.half_edges());
        assert_eq!(hull.vertices(), reversed.vertices());
        assert_eq!(
            (
                hull.vertices().len(),
                hull.faces().len(),
                hull.half_edges().len()
            ),
            (8, 6, 24)
        );
        for (i, e) in hull.half_edges().iter().enumerate() {
            let t = hull.half_edges()[e.twin as usize];
            assert_eq!(t.twin as usize, i);
            assert_eq!(t.origin, hull.half_edges()[e.next as usize].origin)
        }
        let expected = Shape3d::Box(Box3d::try_new(h).unwrap()).compute_mass_properties(1.0);
        assert_eq!(hull.centroid(), t);
        assert_eq!(hull.inscribed_radius(), 2.0);
        assert_eq!(hull.unit_mass().mass, expected.mass);
        assert_eq!(hull.unit_mass().inertia, expected.inertia);
        assert_eq!(ConvexHull3d::from_box(h).unwrap().unit_mass(), expected);
    }
    #[test]
    fn support_is_exact_with_padding_near_ties_and_large_indices() {
        for n in [11, 42, 43, 67] {
            let h = prism(n);
            assert_eq!(h.vertices().len(), 2 * n);
            assert_eq!(h.faces().len(), n + 2);
            assert_eq!(h.half_edges().len(), 6 * n);
            assert_eq!(
                h.tier(),
                if n > 42 {
                    HullDispatchTier::LargeGjkEpa
                } else {
                    HullDispatchTier::FastSimdSat
                }
            );
            for i in 0..80 {
                let (x, z) = sin_cos(i as f32 * 0.3);
                let d = Vec3::new(x, 1.0e-7, z);
                let expected = (0..2 * n).fold(0, |a, b| {
                    if h.vertices()[b].dot(d) > h.vertices()[a].dot(d) {
                        b
                    } else {
                        a
                    }
                });
                for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                    assert_eq!(
                        h.support_vertex_simd(d, mode),
                        (expected, h.vertices()[expected])
                    );
                    assert_eq!(h.support_vertex_simd(Vec3::ZERO, mode).0, 0)
                }
            }
        }
    }
    #[test]
    fn rejects_nonfinite_coplanar_and_thin_clouds() {
        let tetra = [
            Vec3::splat(1.0),
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(-1.0, -1.0, 1.0),
        ];
        for size in [0.0023, 0.0025, 0.003] {
            assert_eq!(
                ConvexHull3d::try_from_points(&tetra.map(|p| p * size), 0.0).is_ok(),
                size >= 0.0025
            );
        }
        assert!(matches!(
            ConvexHull3d::try_from_points(&[Vec3::splat(f32::NAN); 5], 0.0),
            Err(NonFinite)
        ));
        for h in [0.0, 0.001, 0.0025, 0.005] {
            let points: Vec<_> = (0..8)
                .map(|i| box_vertex(Vec3::new(15.0, h, 5.0), i))
                .collect();
            assert_eq!(
                ConvexHull3d::try_from_points(&points, 0.0).is_ok(),
                h >= 0.0025
            )
        }
    }
}
#[cfg(test)]
mod cloud_tests {
    use super::*;
    use crate::{Shape3d, Sphere3d, collide_shapes_3d};
    use alloc::sync::Arc;
    use baryx_foundation::math::{Transform3, sin_cos};
    #[test]
    fn large_solid_dispatches_to_epa_and_keeps_witness_depth() {
        let mut points = Vec::new();
        for i in 0..48 {
            let (s, c) = sin_cos(core::f32::consts::TAU * i as f32 / 48.0);
            for y in [-1.0, 1.0] {
                points.push(Vec3::new(c, y, s))
            }
        }
        let h = ConvexHull3d::try_from_points(&points, 0.0).unwrap();
        assert_eq!(h.tier(), HullDispatchTier::LargeGjkEpa);
        let a = Shape3d::ConvexHull(Arc::new(h));
        let t = Transform3::default();
        for y in [1.75, 2.0, 2.25] {
            let b = Transform3 {
                p: Vec3::Y * y,
                ..t
            };
            let m = collide_shapes_3d(&a, t, &a, b, 0.01, SimdMode::Auto);
            for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
                assert_eq!(collide_shapes_3d(&a, t, &a, b, 0.01, mode), m);
            }
            if y > 2.0 {
                assert_eq!(m.point_count, 0)
            } else {
                assert_eq!(m.point_count, 4);
                assert!(m.normal.y > 0.9999, "{m:?}");
                for p in m.points() {
                    assert!(abs_f32(p.separation - (y - 2.0)) < 1.0e-5, "{m:?}");
                }
            }
        }
        let ball = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
        let b = Transform3 {
            p: Vec3::Y * 1.125,
            ..t
        };
        let m = collide_shapes_3d(&a, t, &ball, b, 0.0, SimdMode::Scalar4);
        assert_eq!(m.point_count, 1);
        assert!(abs_f32(m.points[0].separation + 0.125) < 1.0e-5)
    }
    #[test]
    fn irregular_cloud_is_enclosed_and_euler_closed() {
        let mut state = 123456u32;
        let mut random = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608.0 - 1.0
        };
        for _ in 0..12 {
            let v: Vec<_> = (0..80)
                .map(|_| Vec3::new(random(), random(), random()))
                .collect();
            let h = ConvexHull3d::try_from_points(&v, 0.0).unwrap();
            assert_eq!(
                h.vertices().len() + h.faces().len(),
                h.half_edges().len() / 2 + 2
            );
            assert!(
                h.planes()
                    .iter()
                    .all(|p| v.iter().all(|&x| p.separation(x) < 1.0e-5))
            );
        }
    }
}
