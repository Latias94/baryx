use crate::{
    Result,
    coloring::{anchor_hops, batches_ordered},
    constraints::{bending, neo_hookean::NeoHookeanTet3d, volume},
    finite,
    hair::{
        AngleLimit3d, HairStrandDesc3d, HairStrandMeta, RodBendTwist3d, RodStretchShear3d,
        build_hair_strands_asset, validate_angle_limits, validate_rods,
    },
    require,
    skinning::VertexWeightMap3d,
    state::{is_bit_set, set_bit},
};
use alloc::{sync::Arc, vec, vec::Vec};
use baryx_3d::{PhysicsError, Vec3};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    hash::CanonicalHasher,
    math::{abs_f32, max_f32},
};
use core::f32::consts::PI;

/// Stretch or shear edge constraint between two particles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceConstraint3d {
    /// Zero-based particle indices in the rest array.
    pub vertices: [usize; 2],
    /// Rest length in metres (`> 0.0`).
    pub rest_length: f32,
    /// Nonnegative inverse stiffness. Zero enforces a hard constraint.
    pub compliance: f32,
}

impl DistanceConstraint3d {
    /// Creates a distance constraint row for validation by [`SoftBodyAsset3d::try_new`].
    pub const fn new(vertices: [usize; 2], rest_length: f32, compliance: f32) -> Self {
        Self {
            vertices,
            rest_length,
            compliance,
        }
    }
}

/// Signed dihedral bending hinge `[edge_start, edge_end, opposite_a, opposite_b]`.
///
/// Uses Bridson/Muller gradients strictly orthogonal to the two triangle faces so in-plane
/// stretching never fights bending, 180-degree folds never collapse triangle area, and
/// curved rest shapes remain free of sign-flipping bistable minima.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DihedralBendConstraint3d {
    /// Zero-based particle indices `[x0, x1, x2, x3]` where `(x0, x1)` is the shared edge
    /// and `x2`, `x3` are the two opposite vertices.
    pub vertices: [usize; 4],
    /// Signed rest dihedral angle in radians, in `[-PI, PI]`. Zero is flat.
    pub rest_angle: f32,
    /// Nonnegative inverse stiffness. Zero enforces a hard constraint.
    pub compliance: f32,
}

impl DihedralBendConstraint3d {
    /// Creates a signed dihedral hinge with an explicit rest angle in `[-PI, PI]`.
    pub const fn new(vertices: [usize; 4], rest_angle: f32, compliance: f32) -> Self {
        Self {
            vertices,
            rest_angle,
            compliance,
        }
    }

    /// Computes the exact signed dihedral rest angle from `rest` vertex positions.
    pub fn from_rest(vertices: [usize; 4], rest: &[Vec3], compliance: f32) -> Result<Self> {
        let n = rest.len();
        require(
            vertices
                .iter()
                .enumerate()
                .all(|(j, &i)| i < n && !vertices[..j].contains(&i)),
        )?;
        finite(compliance.is_finite())?;
        require(compliance >= 0.0)?;
        let angle = bending::rest_angle(vertices.map(|i| rest[i]))?;
        Ok(Self {
            vertices,
            rest_angle: angle,
            compliance,
        })
    }
}

/// Backwards-compatible alias for [`DihedralBendConstraint3d`].
pub type BendingConstraint3d = DihedralBendConstraint3d;

/// Positively oriented tetrahedral volume preservation constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumeConstraint3d {
    /// Zero-based particle indices in the rest array.
    pub vertices: [usize; 4],
    /// Positive rest volume in cubic metres.
    pub rest_volume: f32,
    /// Nonnegative inverse stiffness. Zero enforces a hard constraint.
    pub compliance: f32,
}

impl VolumeConstraint3d {
    /// Creates a volume constraint row for validation by [`SoftBodyAsset3d::try_new`].
    pub const fn new(vertices: [usize; 4], rest_volume: f32, compliance: f32) -> Self {
        Self {
            vertices,
            rest_volume,
            compliance,
        }
    }
}

/// Metric used when generating [`LraConstraint3d`] lengths from pinned anchors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LraDistanceMode {
    /// Straight-line Euclidean distance between anchor and vertex in rest pose.
    Euclidean,
    /// Shortest graph path (Dijkstra geodesic) along distance constraints.
    Geodesic,
}

/// Unilateral long-range attachment clamping `|x[vertex] - x[anchor]| <= max_distance`.
///
/// At runtime this row activates only while `anchor` is currently pinned and `vertex` is
/// movable, keeping mutable runtime pins and rollback safe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LraConstraint3d {
    /// Zero-based index of the pinned anchor particle.
    pub anchor: usize,
    /// Zero-based index of the constrained movable particle.
    pub vertex: usize,
    /// Maximum allowed distance in metres (`> 0.0`).
    pub max_distance: f32,
}

impl LraConstraint3d {
    /// Creates a long-range attachment row.
    pub const fn new(anchor: usize, vertex: usize, max_distance: f32) -> Self {
        Self {
            anchor,
            vertex,
            max_distance,
        }
    }
}

/// Soft-skinning constraint limiting a vertex to a sphere around an animated skinned target,
/// with an optional spherical backstop along `-normal` to prevent character body penetration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinnedConstraint3d {
    /// Zero-based index of the constrained particle.
    pub vertex: usize,
    /// Maximum allowed distance from the animated target in metres (`>= 0.0`).
    /// `0.0` kinematically locks the particle to the target; `f32::MAX` disables the outer clamp.
    pub max_distance: f32,
    /// Distance from the target along `-normal` to the backstop surface (`>= 0.0`).
    /// Active only when `backstop_radius > 0.0` and `backstop_distance < max_distance`.
    pub backstop_distance: f32,
    /// Radius of the backstop exclusion sphere in metres (`>= 0.0`). `0.0` disables backstop.
    pub backstop_radius: f32,
    /// Optional surface face indices (up to 4) used to derive normals when explicit normals are omitted.
    pub normal_face_indices: [u32; 4],
    /// Number of valid entries in `normal_face_indices` (`0..=4`).
    pub normal_face_count: u8,
}

impl SkinnedConstraint3d {
    /// Creates a skinned constraint with no explicit normal faces.
    pub const fn new(
        vertex: usize,
        max_distance: f32,
        backstop_distance: f32,
        backstop_radius: f32,
    ) -> Self {
        Self {
            vertex,
            max_distance,
            backstop_distance,
            backstop_radius,
            normal_face_indices: [0; 4],
            normal_face_count: 0,
        }
    }

    /// Attaches up to 4 surface face indices used to compute averaged animated surface normals.
    pub const fn with_normal_faces(mut self, face_indices: [u32; 4], count: u8) -> Self {
        self.normal_face_indices = face_indices;
        self.normal_face_count = count;
        self
    }
}

/// Immutable rest geometry, surface topology, mass data, constraints and conflict-free batches.
#[derive(Clone, Debug)]
pub struct SoftBodyAsset3d {
    pub(crate) rest: Vec<Vec3>,
    pub(crate) weights: Vec<f32>,
    pub(crate) radii: Vec<f32>,
    pub(crate) distances: Vec<DistanceConstraint3d>,
    pub(crate) bends: Vec<DihedralBendConstraint3d>,
    pub(crate) volumes: Vec<VolumeConstraint3d>,
    pub(crate) faces: Vec<[usize; 3]>,
    pub(crate) lra: Vec<LraConstraint3d>,
    pub(crate) lra_graph_connected: Vec<u32>,
    pub(crate) skinned: Vec<SkinnedConstraint3d>,
    vertex_to_skinned: Vec<u32>,
    pub(crate) colors: [Vec<Vec<usize>>; 3],
    pub(crate) adj_offsets: Vec<u32>,
    pub(crate) adj_neighbors: Vec<u32>,
    pub(crate) vert_edges: Csr,
    pub(crate) vert_faces: Csr,
    pub(crate) tears: Arc<TearAdjacency>,
    pub(crate) max_radius: f32,
    pub(crate) default_inv_mass: f32,
    // Optional anime hair/cloth, FEM, and vertex-split capacity extensions.
    pub(crate) weight_map: Option<VertexWeightMap3d>,
    pub(crate) rods: Vec<RodStretchShear3d>,
    pub(crate) rod_bends: Vec<RodBendTwist3d>,
    pub(crate) hair_strands: Vec<HairStrandMeta>,
    pub(crate) hair_gravity: Vec<Option<Vec3>>,
    pub(crate) rod_to_strand: Vec<u32>,
    pub(crate) strand_fractions: Vec<f32>,
    pub(crate) angle_limits: Vec<AngleLimit3d>,
    pub(crate) neo_hookean_tets: Vec<NeoHookeanTet3d>,
    pub(crate) neo_hookean_colors: Vec<Vec<usize>>,
    pub(crate) max_split_vertices: usize,
}

/// Packed topology rows ordered by constraint ID or, for split seams, neighbor ID.
#[derive(Clone, Debug)]
pub(crate) struct Csr {
    offsets: Vec<u32>,
    indices: Vec<u32>,
}

impl Csr {
    pub(crate) fn for_seams(vertices: usize, extra_edges: usize) -> Result<Self> {
        let mut offsets = Vec::new();
        let mut indices = Vec::new();
        if extra_edges != 0 {
            offsets
                .try_reserve_exact(vertices + 1)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            // extra_edge_capacity_for bounds twice the edge count within u32.
            indices
                .try_reserve_exact(2 * extra_edges)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        Ok(Self { offsets, indices })
    }

    pub(crate) fn rebuild_seams(&mut self, n: usize, edges: &[[u32; 2]], torn: &[u32]) {
        let live = edges
            .iter()
            .enumerate()
            .filter_map(|(id, &pair)| (!is_bit_set(torn, id)).then_some(pair));
        self.offsets.clear();
        self.offsets.resize(n + 1, 0);
        for [a, b] in live.clone() {
            self.offsets[a as usize] += 1;
            self.offsets[b as usize] += 1;
        }
        // Inclusive ends double as write cursors. Backfill to leave row starts
        // without a second offsets buffer.
        let mut end = 0;
        for count in &mut self.offsets {
            end += *count;
            *count = end;
        }
        self.indices.resize(end as usize, 0);
        for [a, b] in live {
            for (v, other) in [(a, b), (b, a)] {
                let cursor = &mut self.offsets[v as usize];
                *cursor -= 1;
                self.indices[*cursor as usize] = other;
            }
        }
        for range in self.offsets.windows(2) {
            if range[1] - range[0] > 1 {
                self.indices[range[0] as usize..range[1] as usize].sort_unstable();
            }
        }
    }

    pub fn row(&self, i: usize) -> &[u32] {
        &self.indices[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    fn build<K: Ord>(keys: impl Iterator<Item = K>, mut pairs: Vec<(K, u32)>) -> Result<Self> {
        pairs.sort_unstable();
        let mut offsets = Vec::with_capacity(keys.size_hint().0 + 1);
        let mut indices = Vec::new();
        offsets.push(0);
        for key in keys {
            let start = pairs.partition_point(|(k, _)| *k < key);
            for (k, index) in &pairs[start..] {
                if *k != key {
                    break;
                }
                indices.push(*index);
            }
            offsets.push(u32::try_from(indices.len()).map_err(|_| PhysicsError::CapacityExceeded)?);
        }
        Ok(Self { offsets, indices })
    }
}

fn edge_key(u: usize, v: usize) -> [u32; 2] {
    [u.min(v) as u32, u.max(v) as u32]
}

/// Shared by live cuts and Tier-1 validation so both derive exactly the same masks.
#[derive(Debug)]
pub(crate) struct TearAdjacency {
    edge_faces: Csr,
    edge_bends: Csr,
}

impl TearAdjacency {
    pub fn mark_dependents(&self, edge: usize, faces: &mut [u32], bends: &mut [u32]) {
        for &face in self.edge_faces.row(edge) {
            set_bit(faces, face as usize);
        }
        for &bend in self.edge_bends.row(edge) {
            set_bit(bends, bend as usize);
        }
    }
}

fn tear_adjacency(
    n: usize,
    distances: &[DistanceConstraint3d],
    bends: &[DihedralBendConstraint3d],
    faces: &[[usize; 3]],
) -> Result<(Csr, Arc<TearAdjacency>)> {
    let keys = distances
        .iter()
        .map(|e| edge_key(e.vertices[0], e.vertices[1]));
    let mut face_edges = Vec::new();
    let mut incident = Vec::new();
    let mut triangles = Vec::with_capacity(faces.len());
    for (i, &[a, b, c]) in faces.iter().enumerate() {
        let i = u32::try_from(i).map_err(|_| PhysicsError::CapacityExceeded)?;
        incident.extend([a, b, c].map(|v| (v as u32, i)));
        for (u, v) in [(a, b), (b, c), (c, a)] {
            face_edges.push((edge_key(u, v), i));
        }
        let mut tri = [a, b, c];
        tri.sort_unstable();
        triangles.push(tri);
    }
    let edge_faces = Csr::build(keys.clone(), face_edges)?;
    triangles.sort_unstable();
    let mut bend_edges = Vec::new();
    for (i, bend) in bends.iter().enumerate() {
        let i = u32::try_from(i).map_err(|_| PhysicsError::CapacityExceeded)?;
        let [u, v, a, b] = bend.vertices;
        // The hinge itself always breaks, even for assets without explicit surface faces.
        bend_edges.push((edge_key(u, v), i));
        for w in [a, b] {
            let mut tri = [u, v, w];
            tri.sort_unstable();
            if triangles.binary_search(&tri).is_ok() {
                bend_edges.push((edge_key(u, w), i));
                bend_edges.push((edge_key(v, w), i));
            }
        }
    }
    let vert_faces = Csr::build(0..n as u32, incident)?;
    let edge_bends = Csr::build(keys, bend_edges)?;
    Ok((
        vert_faces,
        Arc::new(TearAdjacency {
            edge_faces,
            edge_bends,
        }),
    ))
}

pub(crate) fn grid(dims: &[usize], spacing: f32, mass: f32) -> Result<usize> {
    finite(spacing.is_finite() && mass.is_finite())?;
    require(spacing > 0.0 && mass > 0.0 && (1.0 / mass).is_finite())?;
    let n = dims
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or(PhysicsError::CapacityExceeded)?;
    if n > MAX_PARTICLES {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok(n)
}

pub(crate) const MAX_PARTICLES: usize = 1 << 20;

fn validate_vertices<const N: usize>(v: [usize; N], n: usize) -> Result {
    require(
        v.iter()
            .enumerate()
            .all(|(j, &i)| i < n && !v[..j].contains(&i)),
    )
}

fn validate_nonneg<const N: usize>(v: [usize; N], n: usize, r: f32, c: f32) -> Result {
    finite(r.is_finite() && c.is_finite())?;
    require(c >= 0.0 && r >= 0.0)?;
    validate_vertices(v, n)
}

fn build_adjacency(
    n: usize,
    distances: &[DistanceConstraint3d],
    faces: &[[usize; 3]],
) -> (Vec<u32>, Vec<u32>) {
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(distances.len() * 2 + faces.len() * 6);
    for e in distances {
        let (a, b) = (e.vertices[0] as u32, e.vertices[1] as u32);
        pairs.push((a, b));
        pairs.push((b, a));
    }
    for &[a, b, c] in faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            pairs.push((u as u32, v as u32));
            pairs.push((v as u32, u as u32));
        }
    }
    pairs.sort_unstable();
    pairs.dedup();

    let mut offsets = vec![0u32; n + 1];
    for &(u, _) in &pairs {
        offsets[u as usize + 1] += 1;
    }
    for i in 0..n {
        offsets[i + 1] += offsets[i];
    }
    let neighbors = pairs.into_iter().map(|(_, v)| v).collect();
    (offsets, neighbors)
}

fn extract_tet_surface_faces(volumes: &[VolumeConstraint3d]) -> Vec<[usize; 3]> {
    // For a positively oriented tet [v0, v1, v2, v3], these 4 faces have outward CCW normals.
    let mut all: Vec<([usize; 3], [usize; 3])> = Vec::with_capacity(volumes.len() * 4);
    for t in volumes {
        let [v0, v1, v2, v3] = t.vertices;
        for face in [[v0, v2, v1], [v0, v1, v3], [v0, v3, v2], [v1, v2, v3]] {
            let mut key = face;
            key.sort_unstable();
            all.push((key, face));
        }
    }
    all.sort_unstable_by_key(|&(key, _)| key);
    let mut boundary = Vec::new();
    let mut i = 0;
    while i < all.len() {
        let mut j = i + 1;
        while j < all.len() && all[j].0 == all[i].0 {
            j += 1;
        }
        if j - i == 1 {
            boundary.push(all[i].1);
        }
        i = j;
    }
    boundary
}

impl SoftBodyAsset3d {
    /// Validates parallel particle arrays and indexed constraints in permanent ID order.
    /// Zero inverse mass pins a particle. At least one particle must be movable.
    /// Builder and custom meshes support up to 2^20 particles.
    pub fn try_new(
        rest: Vec<Vec3>,
        weights: Vec<f32>,
        radii: Vec<f32>,
        distances: Vec<DistanceConstraint3d>,
        bends: Vec<DihedralBendConstraint3d>,
        volumes: Vec<VolumeConstraint3d>,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        let n = rest.len();
        if n > MAX_PARTICLES {
            return Err(PhysicsError::CapacityExceeded);
        }
        require(n == weights.len() && n == radii.len())?;
        let mut max_radius = 0.0_f32;
        for i in 0..n {
            finite(rest[i].is_finite() && weights[i].is_finite() && radii[i].is_finite())?;
            require(weights[i] >= 0.0 && radii[i] >= 0.0)?;
            max_radius = max_f32(max_radius, radii[i]);
        }
        let default_inv_mass = weights
            .iter()
            .copied()
            .find(|&w| w > 0.0)
            .ok_or(PhysicsError::InvalidParameter)?;
        for e in &distances {
            validate_nonneg(e.vertices, n, e.rest_length, e.compliance)?;
            require(e.rest_length > 0.0)?;
        }
        for b in &bends {
            finite(b.rest_angle.is_finite() && b.compliance.is_finite())?;
            require(b.compliance >= 0.0 && abs_f32(b.rest_angle) <= PI + 1e-4)?;
            validate_vertices(b.vertices, n)?;
        }
        for t in &volumes {
            validate_nonneg(t.vertices, n, t.rest_volume, t.compliance)?;
            let v = volume::signed(t.vertices.map(|i| rest[i]));
            finite(v.is_finite())?;
            require(t.rest_volume > 0.0 && v > 0.0)?;
        }
        let mut incident = Vec::new();
        for (i, edge) in distances.iter().enumerate() {
            let i = u32::try_from(i).map_err(|_| PhysicsError::CapacityExceeded)?;
            incident.extend(edge.vertices.map(|v| (v as u32, i)));
        }
        let vert_edges = Csr::build(0..n as u32, incident)?;
        let (vert_faces, tears) = tear_adjacency(n, &distances, &bends, &[])?;
        let (adj_offsets, adj_neighbors) = build_adjacency(n, &distances, &[]);
        let hops = anchor_hops(n, &weights, &adj_offsets, &adj_neighbors);
        let colors = [
            batches_ordered(n, &hops, distances.iter().map(|e| e.vertices)),
            batches_ordered(n, &hops, bends.iter().map(|e| e.vertices)),
            batches_ordered(n, &hops, volumes.iter().map(|e| e.vertices)),
        ];
        Ok(Self {
            rest,
            weights,
            radii,
            distances,
            bends,
            volumes,
            faces: Vec::new(),
            lra: Vec::new(),
            lra_graph_connected: Vec::new(),
            skinned: Vec::new(),
            vertex_to_skinned: vec![u32::MAX; n],
            colors,
            adj_offsets,
            adj_neighbors,
            vert_edges,
            vert_faces,
            tears,
            max_radius,
            default_inv_mass,
            weight_map: None,
            rods: Vec::new(),
            rod_bends: Vec::new(),
            hair_strands: Vec::new(),
            hair_gravity: Vec::new(),
            rod_to_strand: Vec::new(),
            strand_fractions: Vec::new(),
            angle_limits: Vec::new(),
            neo_hookean_tets: Vec::new(),
            neo_hookean_colors: Vec::new(),
            max_split_vertices: 0,
        })
    }

    /// Attaches surface triangle topology used for raycasts, aerodynamic drag/lift,
    /// internal gas pressure, and moving-rigid face CCD.
    pub fn with_faces(mut self, faces: Vec<[usize; 3]>) -> Result<Self> {
        let n = self.rest.len();
        for &f in &faces {
            validate_vertices(f, n)?;
        }
        for row in &self.skinned {
            require(
                row.normal_face_indices[..row.normal_face_count as usize]
                    .iter()
                    .all(|&i| (i as usize) < faces.len()),
            )?;
        }
        (self.vert_faces, self.tears) = tear_adjacency(n, &self.distances, &self.bends, &faces)?;
        self.faces = faces;
        let (adj_offsets, adj_neighbors) = build_adjacency(n, &self.distances, &self.faces);
        self.adj_offsets = adj_offsets;
        self.adj_neighbors = adj_neighbors;
        Ok(self)
    }

    /// Extracts outward-oriented boundary triangles from this asset's tetrahedral volume constraints.
    pub fn with_tet_surface_faces(self) -> Result<Self> {
        let faces = extract_tet_surface_faces(&self.volumes);
        self.with_faces(faces)
    }

    /// Label distance components by their lowest vertex plus one. Faces never link LRA islands.
    pub(crate) fn distance_components(
        &self,
        component: &mut [u32],
        queue: &mut Vec<usize>,
        torn: impl Fn(usize) -> bool,
    ) {
        component.fill(0);
        for root in 0..component.len() {
            if component[root] != 0 {
                continue;
            }
            let id = root as u32 + 1;
            component[root] = id;
            queue.clear();
            queue.push(root);
            let mut head = 0;
            while head < queue.len() {
                let u = queue[head];
                head += 1;
                for &edge in self.vert_edges.row(u) {
                    let edge = edge as usize;
                    if torn(edge) {
                        continue;
                    }
                    let [a, b] = self.distances[edge].vertices;
                    let v = if u == a { b } else { a };
                    if component[v] == 0 {
                        component[v] = id;
                        queue.push(v);
                    }
                }
            }
        }
    }

    pub(crate) fn still_adjacent(&self, i: usize, j: usize, edges: &[u32], faces: &[u32]) -> bool {
        self.vert_edges.row(i).iter().any(|&edge| {
            let edge = edge as usize;
            !is_bit_set(edges, edge) && self.distances[edge].vertices.contains(&j)
        }) || self.vert_faces.row(i).iter().any(|&face| {
            let face = face as usize;
            !is_bit_set(faces, face) && self.faces[face].contains(&j)
        })
    }

    /// Attaches explicit long-range attachment constraints. Tethers between disconnected
    /// rest components are independent of distance-edge tears.
    pub fn with_lra_constraints(mut self, lra: Vec<LraConstraint3d>) -> Result<Self> {
        let n = self.rest.len();
        for row in &lra {
            finite(row.max_distance.is_finite())?;
            require(
                row.anchor < n
                    && row.vertex < n
                    && row.anchor != row.vertex
                    && row.max_distance > 0.0,
            )?;
        }
        self.lra_graph_connected = vec![0; lra.len().div_ceil(32)];
        if !lra.is_empty() {
            let mut component = vec![0; n];
            self.distance_components(&mut component, &mut Vec::with_capacity(n), |_| false);
            for (i, row) in lra.iter().enumerate() {
                if component[row.anchor] == component[row.vertex] {
                    set_bit(&mut self.lra_graph_connected, i);
                }
            }
        }
        self.lra = lra;
        Ok(self)
    }

    /// Replaces long-range attachments with tethers to the nearest asset pins,
    /// allowing 2% slack along shortest rest-mesh paths. Unanchored components
    /// stay free. Use [`Self::with_generated_lra`] to customize the limit.
    pub fn with_default_geodesic_lra(self) -> Result<Self> {
        self.with_generated_lra(LraDistanceMode::Geodesic, 1.02)
    }

    /// Generates [`LraConstraint3d`] rows from all asset-pinned vertices (`weights[i] == 0.0`)
    /// using deterministic Dijkstra traversal over distance constraints.
    pub fn with_generated_lra(
        self,
        mode: LraDistanceMode,
        max_distance_multiplier: f32,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        finite(max_distance_multiplier.is_finite())?;
        require(max_distance_multiplier > 0.0)?;
        let n = self.rest.len();

        // Deterministic binary min-heap Dijkstra keyed by (distance, vertex).
        let mut dist = vec![f32::INFINITY; n];
        let mut root = vec![usize::MAX; n];
        let mut heap: Vec<(f32, usize)> = Vec::new();
        let heap_push = |h: &mut Vec<(f32, usize)>, item: (f32, usize)| {
            h.push(item);
            let mut idx = h.len() - 1;
            while idx > 0 {
                let parent = (idx - 1) / 2;
                let better =
                    h[idx].0 < h[parent].0 || (h[idx].0 == h[parent].0 && h[idx].1 < h[parent].1);
                if better {
                    h.swap(idx, parent);
                    idx = parent;
                } else {
                    break;
                }
            }
        };
        let heap_pop = |h: &mut Vec<(f32, usize)>| -> Option<(f32, usize)> {
            if h.is_empty() {
                return None;
            }
            let top = h.swap_remove(0);
            let mut idx = 0;
            loop {
                let left = idx * 2 + 1;
                let right = left + 1;
                let mut best = idx;
                for cand in [left, right] {
                    if cand < h.len()
                        && (h[cand].0 < h[best].0
                            || (h[cand].0 == h[best].0 && h[cand].1 < h[best].1))
                    {
                        best = cand;
                    }
                }
                if best != idx {
                    h.swap(idx, best);
                    idx = best;
                } else {
                    break;
                }
            }
            Some(top)
        };

        for (i, &w) in self.weights.iter().enumerate() {
            if w == 0.0 {
                dist[i] = 0.0;
                root[i] = i;
                heap_push(&mut heap, (0.0, i));
            }
        }
        while let Some((d, u)) = heap_pop(&mut heap) {
            if d > dist[u] {
                continue;
            }
            for &edge in self.vert_edges.row(u) {
                let [a, b] = self.distances[edge as usize].vertices;
                let v = if a == u { b } else { a };
                let edge_len = (self.rest[b] - self.rest[a]).length();
                let nd = d + edge_len;
                if nd < dist[v] || (nd == dist[v] && root[u] < root[v]) {
                    dist[v] = nd;
                    root[v] = root[u];
                    heap_push(&mut heap, (nd, v));
                }
            }
        }

        let mut lra = Vec::new();
        for v in 0..n {
            if self.weights[v] > 0.0 && root[v] != usize::MAX {
                let anchor = root[v];
                let base_len = match mode {
                    LraDistanceMode::Euclidean => (self.rest[v] - self.rest[anchor]).length(),
                    LraDistanceMode::Geodesic => dist[v],
                };
                let max_d = base_len * max_distance_multiplier;
                if max_d.is_finite() && max_d > 0.0 {
                    lra.push(LraConstraint3d::new(anchor, v, max_d));
                }
            }
        }
        self.with_lra_constraints(lra)
    }

    /// Attaches soft-skinning constraints with optional spherical backstops.
    pub fn with_skinned_constraints(
        mut self,
        mut skinned: Vec<SkinnedConstraint3d>,
    ) -> Result<Self> {
        let n = self.rest.len();
        let face_count = self.faces.len();
        self.vertex_to_skinned.fill(u32::MAX);
        for (k, row) in skinned.iter_mut().enumerate() {
            finite(
                row.max_distance.is_finite()
                    && row.backstop_distance.is_finite()
                    && row.backstop_radius.is_finite(),
            )?;
            require(
                row.vertex < n
                    && self.vertex_to_skinned[row.vertex] == u32::MAX
                    && row.max_distance >= 0.0
                    && row.backstop_distance >= 0.0
                    && row.backstop_radius >= 0.0
                    && row.normal_face_count <= 4,
            )?;
            self.vertex_to_skinned[row.vertex] = k as u32;
            for &fi in &row.normal_face_indices[..row.normal_face_count as usize] {
                require((fi as usize) < face_count)?;
            }
            // Populate up to 4 incident surface faces automatically if none were specified.
            if row.normal_face_count == 0 && !self.faces.is_empty() {
                let incident = self.vert_faces.row(row.vertex);
                let count = incident.len().min(row.normal_face_indices.len());
                row.normal_face_indices[..count].copy_from_slice(&incident[..count]);
                row.normal_face_count = count as u8;
            }
        }
        self.skinned = skinned;
        Ok(self)
    }

    /// Returns the unique skin constraint row for a base vertex, if present.
    pub fn skinned_row(&self, vertex: usize) -> Option<usize> {
        let k = *self.vertex_to_skinned.get(vertex)?;
        (k != u32::MAX).then_some(k as usize)
    }

    /// Particle count.
    pub fn particle_count(&self) -> usize {
        self.rest.len()
    }

    /// Local rest vertices.
    pub fn rest_positions(&self) -> &[Vec3] {
        &self.rest
    }

    /// Inverse masses in reciprocal kilograms.
    pub fn inverse_masses(&self) -> &[f32] {
        &self.weights
    }

    /// Collision sphere radii in metres.
    pub fn collision_radii(&self) -> &[f32] {
        &self.radii
    }

    /// Stretch and shear edges in stable ID order, also suitable for wireframe rendering.
    pub fn distance_constraints(&self) -> &[DistanceConstraint3d] {
        &self.distances
    }

    /// Signed dihedral bending hinges in stable ID order.
    pub fn bending_constraints(&self) -> &[DihedralBendConstraint3d] {
        &self.bends
    }

    /// Signed dihedral bending hinges in stable ID order.
    pub fn dihedral_bend_constraints(&self) -> &[DihedralBendConstraint3d] {
        &self.bends
    }

    /// Tetrahedra in stable ID order.
    pub fn volume_constraints(&self) -> &[VolumeConstraint3d] {
        &self.volumes
    }

    /// Surface triangle indices `[a, b, c]` in CCW outward winding order.
    pub fn faces(&self) -> &[[usize; 3]] {
        &self.faces
    }

    /// Long-range attachment constraints.
    pub fn lra_constraints(&self) -> &[LraConstraint3d] {
        &self.lra
    }

    /// Soft-skinning constraints with optional backstop spheres.
    pub fn skinned_constraints(&self) -> &[SkinnedConstraint3d] {
        &self.skinned
    }

    /// Conflict-free row IDs grouped by color for distance, bending and volume respectively.
    pub fn constraint_batches(&self) -> &[Vec<Vec<usize>>; 3] {
        &self.colors
    }

    /// Builds a 1D bone-chain / Cosserat elastic rod hair or ribbon asset from one or more
    /// [`HairStrandDesc3d`] strand descriptors.
    pub fn hair_strands(strands: &[HairStrandDesc3d]) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        build_hair_strands_asset(strands)
    }

    /// Attaches optional per-vertex weight maps (drag, lift, damping, gravity scale, anim drive,
    /// world transform influence, collider mask, and cloth layer).
    pub fn with_vertex_weight_map(mut self, map: VertexWeightMap3d) -> Result<Self> {
        map.validate(self.rest.len())?;
        self.weight_map = Some(map);
        Ok(self)
    }

    /// Optional per-vertex weight map if configured.
    pub fn vertex_weight_map(&self) -> Option<&VertexWeightMap3d> {
        self.weight_map.as_ref()
    }

    /// Attaches Cosserat elastic rod stretch-shear and bend-twist constraints.
    pub fn with_cosserat_rods(
        mut self,
        rods: Vec<RodStretchShear3d>,
        rod_bends: Vec<RodBendTwist3d>,
    ) -> Result<Self> {
        validate_rods(&rods, &rod_bends, self.rest.len())?;
        self.rods = rods;
        self.rod_bends = rod_bends;
        self.hair_strands.clear();
        self.hair_gravity.clear();
        self.rod_to_strand.clear();
        Ok(self)
    }

    /// Cosserat rod stretch-shear constraints in stable ID order.
    pub fn rod_stretch_shear_constraints(&self) -> &[RodStretchShear3d] {
        &self.rods
    }

    /// Cosserat rod bend-twist constraints in stable ID order.
    pub fn rod_bend_twist_constraints(&self) -> &[RodBendTwist3d] {
        &self.rod_bends
    }

    /// Attaches per-bone angular cone limits.
    pub fn with_angle_limits(mut self, limits: Vec<AngleLimit3d>) -> Result<Self> {
        validate_angle_limits(&limits, self.rest.len())?;
        self.angle_limits = limits;
        Ok(self)
    }

    /// Per-bone angular cone limits in stable ID order.
    pub fn angle_limits(&self) -> &[AngleLimit3d] {
        &self.angle_limits
    }

    /// Attaches Stable Neo-Hookean anti-inversion tetrahedral FEM elements.
    pub fn with_neo_hookean_tets(mut self, tets: Vec<NeoHookeanTet3d>) -> Result<Self> {
        let n = self.rest.len();
        for t in &tets {
            validate_vertices(t.vertices, n)?;
            finite(
                t.rest_volume.is_finite()
                    && t.mu.is_finite()
                    && t.lambda.is_finite()
                    && t.inv_rest_matrix.x_axis.is_finite()
                    && t.inv_rest_matrix.y_axis.is_finite()
                    && t.inv_rest_matrix.z_axis.is_finite(),
            )?;
            require(t.rest_volume > 0.0 && t.mu > 0.0 && t.lambda > 0.0)?;
            // Validate rest geometry positivity and consistency of rest_volume & inv_rest_matrix.
            let expected = NeoHookeanTet3d::from_lame(t.vertices, &self.rest, t.mu, t.lambda)?;
            let vol_tol = max_f32(1e-5, 1e-2 * expected.rest_volume);
            require(abs_f32(t.rest_volume - expected.rest_volume) <= vol_tol)?;
            let pts = t.vertices.map(|i| self.rest[i]);
            let dm = baryx_foundation::math::Mat3 {
                x_axis: pts[1] - pts[0],
                y_axis: pts[2] - pts[0],
                z_axis: pts[3] - pts[0],
            };
            let prod_x = dm.mul_vec3(t.inv_rest_matrix.x_axis) - Vec3::X;
            let prod_y = dm.mul_vec3(t.inv_rest_matrix.y_axis) - Vec3::Y;
            let prod_z = dm.mul_vec3(t.inv_rest_matrix.z_axis) - Vec3::Z;
            let max_abs = |v: Vec3| max_f32(abs_f32(v.x), max_f32(abs_f32(v.y), abs_f32(v.z)));
            let err = max_f32(max_f32(max_abs(prod_x), max_abs(prod_y)), max_abs(prod_z));
            finite(err.is_finite())?;
            require(err < 1e-2)?;
        }
        let hops = anchor_hops(n, &self.weights, &self.adj_offsets, &self.adj_neighbors);
        self.neo_hookean_colors = batches_ordered(n, &hops, tets.iter().map(|t| t.vertices));
        self.neo_hookean_tets = tets;
        Ok(self)
    }

    /// Stable Neo-Hookean tetrahedral FEM elements in stable ID order.
    pub fn neo_hookean_tets(&self) -> &[NeoHookeanTet3d] {
        &self.neo_hookean_tets
    }

    /// Preallocates up to `max_split_vertices` spare vertex slots for zero-allocation
    /// [`crate::TearMode::VertexSplit`] tearing.
    pub fn with_max_split_vertices(mut self, max_split_vertices: usize) -> Result<Self> {
        let total = self
            .rest
            .len()
            .checked_add(max_split_vertices)
            .ok_or(PhysicsError::CapacityExceeded)?;
        if total > MAX_PARTICLES {
            return Err(PhysicsError::CapacityExceeded);
        }
        self.max_split_vertices = max_split_vertices;
        Ok(self)
    }

    /// Preallocated spare vertex slot capacity configured on this asset.
    pub fn max_split_vertices(&self) -> usize {
        self.max_split_vertices
    }

    #[inline]
    pub(crate) fn are_adjacent(&self, i: usize, j: usize) -> bool {
        let start = self.adj_offsets[i] as usize;
        let end = self.adj_offsets[i + 1] as usize;
        self.adj_neighbors[start..end]
            .binary_search(&(j as u32))
            .is_ok()
    }

    pub(crate) fn hash(&self, h: &mut CanonicalHasher) -> Result {
        h.push_u64(self.rest.len() as u64);
        h.push_f32(self.default_inv_mass)?;
        for i in 0..self.rest.len() {
            h.push_vec3(self.rest[i])?;
            h.push_f32(self.weights[i])?;
            h.push_f32(self.radii[i])?;
        }
        macro_rules! rows {
            ($rows:expr,$r:ident) => {{
                h.push_u64($rows.len() as u64);
                for e in &$rows {
                    for i in e.vertices {
                        h.push_u64(i as u64);
                    }
                    h.push_f32(e.$r)?;
                    h.push_f32(e.compliance)?;
                }
            }};
        }
        rows!(self.distances, rest_length);
        rows!(self.bends, rest_angle);
        rows!(self.volumes, rest_volume);
        h.push_u64(self.faces.len() as u64);
        for &[a, b, c] in &self.faces {
            h.push_u64(a as u64);
            h.push_u64(b as u64);
            h.push_u64(c as u64);
        }
        h.push_u64(self.lra.len() as u64);
        for row in &self.lra {
            h.push_u64(row.anchor as u64);
            h.push_u64(row.vertex as u64);
            h.push_f32(row.max_distance)?;
        }
        h.push_u64(self.skinned.len() as u64);
        for row in &self.skinned {
            h.push_u64(row.vertex as u64);
            h.push_f32(row.max_distance)?;
            h.push_f32(row.backstop_distance)?;
            h.push_f32(row.backstop_radius)?;
            h.push_u32(u32::from(row.normal_face_count));
            for &fi in &row.normal_face_indices {
                h.push_u32(fi);
            }
        }
        if let Some(wm) = &self.weight_map {
            h.push_u32(1);
            wm.hash(h)?;
        } else {
            h.push_u32(0);
        }
        h.push_u64(self.rods.len() as u64);
        for r in &self.rods {
            h.push_u64(r.vertices[0] as u64);
            h.push_u64(r.vertices[1] as u64);
            h.push_f32(r.rest_length)?;
            h.push_f32(r.inv_mass)?;
            h.push_f32(r.compliance)?;
            h.push_f32(r.bishop.x)?;
            h.push_f32(r.bishop.y)?;
            h.push_f32(r.bishop.z)?;
            h.push_f32(r.bishop.w)?;
        }
        h.push_u64(self.rod_bends.len() as u64);
        for b in &self.rod_bends {
            h.push_u64(b.rods[0] as u64);
            h.push_u64(b.rods[1] as u64);
            h.push_f32(b.compliance)?;
            h.push_f32(b.omega0.x)?;
            h.push_f32(b.omega0.y)?;
            h.push_f32(b.omega0.z)?;
            h.push_f32(b.omega0.w)?;
        }
        // Preserve existing asset fingerprints when no gravity is overridden.
        // An impossible strand count tags the optional extension.
        if !self.hair_gravity.is_empty() {
            h.push_u64(u64::MAX);
            h.push_u64(self.hair_gravity.len() as u64);
            for g in &self.hair_gravity {
                h.push_u32(u32::from(g.is_some()));
                if let Some(v) = g {
                    h.push_vec3(*v)?;
                }
            }
        }
        if self
            .hair_strands
            .iter()
            .any(|m| m.linear_damping_rate != 0.0)
        {
            h.push_u64(u64::MAX - 1);
            for m in &self.hair_strands {
                h.push_f32(m.linear_damping_rate)?;
            }
        }
        h.push_u64(self.hair_strands.len() as u64);
        for m in &self.hair_strands {
            h.push_u32(m.vertex_start);
            h.push_u32(m.vertex_count);
            h.push_u32(m.rod_start);
            h.push_u32(m.rod_count);
            h.push_u32(m.bend_start);
            h.push_u32(m.bend_count);
            m.global_pose_stiffness.hash(h)?;
            h.push_f32(m.angular_damping)?;
            h.push_f32(m.max_angular_velocity)?;
            h.push_u32(u32::from(m.root_bend_compliance.is_some()));
            if let Some(rc) = m.root_bend_compliance {
                h.push_f32(rc)?;
            }
            h.push_f32(m.root_target_bishop.x)?;
            h.push_f32(m.root_target_bishop.y)?;
            h.push_f32(m.root_target_bishop.z)?;
            h.push_f32(m.root_target_bishop.w)?;
        }
        h.push_u64(self.strand_fractions.len() as u64);
        for &sf in &self.strand_fractions {
            h.push_f32(sf)?;
        }
        h.push_u64(self.angle_limits.len() as u64);
        for lim in &self.angle_limits {
            h.push_u64(lim.parent as u64);
            h.push_u64(lim.vertex as u64);
            h.push_u64(lim.child as u64);
            h.push_f32(lim.max_angle)?;
            h.push_f32(lim.compliance)?;
            h.push_vec3(lim.rest_axis)?;
            h.push_vec3(lim.rest_parent_axis)?;
        }
        h.push_u64(self.neo_hookean_tets.len() as u64);
        for t in &self.neo_hookean_tets {
            for v in t.vertices {
                h.push_u64(v as u64);
            }
            h.push_f32(t.rest_volume)?;
            h.push_f32(t.mu)?;
            h.push_f32(t.lambda)?;
            h.push_vec3(t.inv_rest_matrix.x_axis)?;
            h.push_vec3(t.inv_rest_matrix.y_axis)?;
            h.push_vec3(t.inv_rest_matrix.z_axis)?;
        }
        h.push_u64(self.max_split_vertices as u64);
        Ok(())
    }
}
