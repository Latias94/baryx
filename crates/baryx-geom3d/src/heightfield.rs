//! Regular terrain with a BVH4 over 4 by 4 cell blocks.
use crate::{
    MIN_SHAPE_THICKNESS_3D, Manifold3d, Shape3d, ShapeRayHit3d, local,
    manifold::triangle_patch,
    precision::{Vector64, wide},
    relative_pair,
    trimesh::{SurfaceTriangle, dihedral, triangle_normal},
    unit_or, valid_tf,
};
use alloc::{vec, vec::Vec};
use baryx_foundation::{
    bvh::{Bvh4Leaf3d, Bvh4Tree3d, CollisionFilter, Ray3d},
    error::PhysicsError,
    math::{Aabb3, Transform3, Vec3, flush_subnormal_f32, min_f32},
    simd::SimdMode,
};
const BLOCK: u32 = 4;
/// Samples advance in X within each Z row. The diagonal connects (x,z) to (x+1,z+1).
/// Triangle zero follows origin, +Z, diagonal and one follows origin, diagonal, +X.
/// Both face +Y before instance scaling. Holes reserve their IDs.
#[derive(Clone, Debug)]
pub struct HeightField3d {
    rows: u32,
    cols: u32,
    scale: Vec3,
    heights: Vec<f32>,
    holes: Option<Vec<u8>>,
    materials: Option<Vec<u16>>,
    angles: Vec<[i8; 3]>,
    blocks: Bvh4Tree3d,
    bounds: Aabb3,
    mirrored: bool,
}
impl HeightField3d {
    /// Builds an immutable grid. Hole bits are least significant first, one per row-major cell.
    /// Materials, when present, contain exactly one ID per cell.
    pub fn try_new(
        rows: u32,
        cols: u32,
        scale: Vec3,
        mut heights: Vec<f32>,
        holes: Option<Vec<u8>>,
        materials: Option<Vec<u16>>,
    ) -> Result<Self, PhysicsError> {
        use PhysicsError::*;
        if !scale.is_finite() || heights.iter().any(|x| !x.is_finite()) {
            return Err(NonFinite);
        }
        if rows < 2 || cols < 2 || scale.x <= 0. || scale.y <= 0. || scale.z <= 0. {
            return Err(InvalidParameter);
        }
        let cells = u64::from(rows - 1) * u64::from(cols - 1);
        let blocks = u64::from((rows - 1).div_ceil(BLOCK)) * u64::from((cols - 1).div_ceil(BLOCK));
        if blocks > u64::from(baryx_foundation::bvh::CHILD_INDEX_MASK / 2)
            || blocks > isize::MAX as u64 / 128
        {
            return Err(CapacityExceeded);
        }
        if cells > 1 << 31 || cells > isize::MAX as u64 / 6 || rows > 1 << 24 || cols > 1 << 24 {
            return Err(CapacityExceeded);
        }
        if heights.len() as u64 != u64::from(rows) * u64::from(cols)
            || holes
                .as_ref()
                .is_some_and(|v| v.len() != (cells as usize).div_ceil(8))
            || materials
                .as_ref()
                .is_some_and(|v| v.len() != cells as usize)
        {
            return Err(InvalidParameter);
        }
        for h in &mut heights {
            *h = flush_subnormal_f32(*h);
        }
        Self {
            rows,
            cols,
            scale,
            heights,
            holes,
            materials,
            angles: Vec::new(),
            blocks: Bvh4Tree3d::default(),
            bounds: Aabb3::EMPTY,
            mirrored: false,
        }
        .bake()
    }
    pub(crate) fn scaled(&self, s: Vec3) -> Result<Self, PhysicsError> {
        let mut grid = Self {
            rows: self.rows,
            cols: self.cols,
            scale: Vec3::new(self.scale.x * s.x, self.scale.y * s.y, self.scale.z * s.z),
            heights: self.heights.clone(),
            holes: self.holes.clone(),
            materials: self.materials.clone(),
            angles: Vec::new(),
            blocks: Bvh4Tree3d::default(),
            bounds: Aabb3::EMPTY,
            mirrored: false,
        };
        let d = grid.scale;
        grid.mirrored = (d.x < 0.) ^ (d.y < 0.) ^ (d.z < 0.);
        grid.bake()
    }
    fn bake(mut self) -> Result<Self, PhysicsError> {
        let s = self.scale.abs();
        if !s.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if s.x < MIN_SHAPE_THICKNESS_3D || s.z < MIN_SHAPE_THICKNESS_3D || s.y == 0. {
            return Err(PhysicsError::DegenerateShape);
        }
        let w = self.cols - 1;
        let h = self.rows - 1;
        for (n, step) in [(w, s.x), (h, s.z)] {
            for i in 1..=n {
                if i as f32 * step == (i - 1) as f32 * step {
                    return Err(PhysicsError::DegenerateShape);
                }
            }
        }
        let mut bounds = Aabb3::EMPTY;
        for z in 0..=h {
            for x in 0..=w {
                let p = self.vertex(x, z);
                if !(p * 2.).is_finite() {
                    return Err(PhysicsError::NonFinite);
                }
                bounds = bounds.union(Aabb3::new(p, p));
            }
        }
        if !(bounds.max - bounds.min).length_squared().is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.bounds = bounds;
        self.angles = vec![[0; 3]; w as usize * h as usize * 2];
        let mut leaves = Vec::new();
        for z in (0..h).step_by(BLOCK as usize) {
            for x in (0..w).step_by(BLOCK as usize) {
                let id = z * w + x;
                let mut b = Aabb3::EMPTY;
                self.visit_block(id, |face| {
                    for v in face.vertices {
                        b = b.union(Aabb3::new(v, v));
                    }
                });
                if b.min.is_finite() {
                    leaves.push(Bvh4Leaf3d {
                        bounds: b,
                        leaf_id: id,
                        tie_key: id as u64,
                        filter: CollisionFilter::ALL,
                    });
                }
            }
        }
        self.blocks = Bvh4Tree3d::build_sah(leaves);
        for z in 0..h {
            for x in 0..w {
                for t in 0..2 {
                    let Some(f) = self.face(x, z, t) else {
                        continue;
                    };
                    let mut adj = if t == 0 {
                        [(x.wrapping_sub(1), z, 1), (x, z + 1, 1), (x, z, 1)]
                    } else {
                        [(x, z, 0), (x + 1, z, 0), (x, z.wrapping_sub(1), 0)]
                    };
                    if self.mirrored {
                        adj.reverse()
                    }
                    for (e, (u, v, k)) in adj.into_iter().enumerate() {
                        if let Some(g) = self.face(u, v, k) {
                            self.angles[f.id as usize][e] = dihedral(
                                f.normal,
                                g.normal,
                                f.vertices[(e + 1) % 3] - f.vertices[e],
                            );
                        }
                    }
                }
            }
        }
        Ok(self)
    }
    /// Sample row count along Z.
    pub fn rows(&self) -> u32 {
        self.rows
    }
    /// Sample column count along X.
    pub fn cols(&self) -> u32 {
        self.cols
    }
    /// Sample spacing and height multiplier.
    pub fn scale(&self) -> Vec3 {
        self.scale
    }
    /// Grid bounds including samples belonging to holes.
    pub fn local_aabb(&self) -> Aabb3 {
        self.bounds
    }
    /// Conservative transformed sample bounds.
    pub fn world_aabb(&self, tf: Transform3) -> Aabb3 {
        if !valid_tf(tf) {
            return Aabb3::EMPTY;
        }
        let b = self.bounds;
        let mut out = Aabb3::EMPTY;
        // Rotate the corners explicitly to avoid cancellation on thin axes.
        for x in [b.min.x, b.max.x] {
            for y in [b.min.y, b.max.y] {
                for z in [b.min.z, b.max.z] {
                    let v = tf.q.rotate(Vec3::new(x, y, z));
                    out = out.union(Aabb3::new(v, v));
                }
            }
        }
        Aabb3::from_f64_offset(out, wide(tf.p))
    }
    fn cell(&self, x: u32, z: u32) -> Option<u32> {
        (x < self.cols - 1 && z < self.rows - 1).then(|| z * (self.cols - 1) + x)
    }
    /// Packs twice the row-major cell ordinal plus the triangle bit.
    pub fn subshape_id(&self, x: u32, z: u32, t: u8) -> Option<u32> {
        let i = self.cell(x, z)?;
        (t < 2).then(|| 2 * i + t as u32)
    }
    /// Decodes a reserved ID, including holes.
    pub fn decode_subshape_id(&self, id: u32) -> Option<(u32, u32, u8)> {
        let i = id / 2;
        let w = self.cols - 1;
        (i / w < self.rows - 1).then_some((i % w, i / w, (id & 1) as u8))
    }
    /// Returns zero for absent materials and invalid coordinates.
    pub fn cell_material(&self, x: u32, z: u32) -> u16 {
        self.cell(x, z)
            .and_then(|i| self.materials.as_ref()?.get(i as usize))
            .copied()
            .unwrap_or(0)
    }
    /// Out-of-grid cells count as holes.
    pub fn is_hole(&self, x: u32, z: u32) -> bool {
        self.cell(x, z).is_none_or(|i| {
            self.holes
                .as_ref()
                .is_some_and(|v| v[(i / 8) as usize] & (1 << (i % 8)) != 0)
        })
    }
    fn vertex(&self, x: u32, z: u32) -> Vec3 {
        Vec3::new(
            x as f32 * self.scale.x,
            self.heights[z as usize * self.cols as usize + x as usize] * self.scale.y,
            z as f32 * self.scale.z,
        )
        .flush_subnormal()
    }
    /// Wound local vertices of a collidable triangle.
    pub fn triangle(&self, x: u32, z: u32, t: u8) -> Option<[Vec3; 3]> {
        if t > 1 || self.is_hole(x, z) {
            return None;
        }
        let a = self.vertex(x, z);
        let b = self.vertex(x + 1, z + 1);
        let mut v = if t == 0 {
            [a, self.vertex(x, z + 1), b]
        } else {
            [a, b, self.vertex(x + 1, z)]
        };
        if self.mirrored {
            v.swap(1, 2)
        }
        Some(v)
    }
    /// Edge codes for 01, 12, 20 in the same convention as a triangle mesh.
    pub fn edge_angles(&self, x: u32, z: u32, t: u8) -> Option<[i8; 3]> {
        let i = self.subshape_id(x, z, t)?;
        (!self.is_hole(x, z)).then(|| self.angles[i as usize])
    }
    fn face(&self, x: u32, z: u32, t: u8) -> Option<SurfaceTriangle> {
        let vertices = self.triangle(x, z, t)?;
        let id = self.subshape_id(x, z, t)?;
        Some(SurfaceTriangle {
            vertices,
            id,
            normal: triangle_normal(vertices),
            angles: self.angles[id as usize],
        })
    }
    fn visit_block(&self, id: u32, mut visit: impl FnMut(SurfaceTriangle)) {
        let x = id % (self.cols - 1);
        let z = id / (self.cols - 1);
        for j in z..(z + BLOCK).min(self.rows - 1) {
            for i in x..(x + BLOCK).min(self.cols - 1) {
                for t in 0..2 {
                    if let Some(f) = self.face(i, j, t) {
                        visit(f)
                    }
                }
            }
        }
    }
    pub(crate) fn visit(&self, b: Aabb3, mode: SimdMode, mut visit: impl FnMut(SurfaceTriangle)) {
        self.blocks
            .query_aabb_with(b, CollisionFilter::ALL, mode, |id| {
                self.visit_block(id, |f| {
                    let [p, q, r] = f.vertices;
                    if b.intersects(Aabb3::new(p.min(q).min(r), p.max(q).max(r))) {
                        visit(f)
                    }
                })
            });
    }
}
/// Two-sided ray test bounded by both ray.max_t and max_t. Ties use the packed ID.
pub fn raycast_heightfield_3d(
    hf: &HeightField3d,
    tf: Transform3,
    ray: Ray3d,
    max_t: f32,
) -> Option<ShapeRayHit3d> {
    if !valid_tf(tf) || !ray.max_t.is_finite() || !max_t.is_finite() {
        return None;
    }
    let o = local(tf, ray.origin);
    let d = tf.q.inv_rotate(ray.dir);
    let max_t = min_f32(ray.max_t, max_t);
    let mut best: Option<(f64, u32, Vec3)> = None;
    hf.blocks.cast_ray(
        Ray3d {
            origin: o,
            dir: d,
            max_t,
        },
        CollisionFilter::ALL,
        SimdMode::Scalar4,
        |leaf, _, _| {
            hf.visit_block(leaf.leaf_id, |f| {
                let [a, b, c] = f.vertices.map(wide);
                let e = b.sub(a);
                let g = c.sub(a);
                let p = wide(d).cross(g);
                let det = e.dot(p);
                if det == 0. {
                    return;
                }
                let q = wide(o).sub(a);
                let u = q.dot(p) / det;
                let v = wide(d).dot(q.cross(e)) / det;
                let t = g.dot(q.cross(e)) / det;
                if u >= 0.
                    && v >= 0.
                    && u + v <= 1.
                    && t >= 0.
                    && t <= max_t as f64
                    && best.is_none_or(|(old, i, _)| (t, f.id) < (old, i))
                {
                    best = Some((t, f.id, f.normal))
                }
            });
            // Round the pruning limit outward so equal-time neighbors in
            // different blocks still enter the packed-ID tie break.
            best.map(|(t, _, _)| min_f32((t as f32).next_up(), max_t))
        },
    );
    let (time, id, n) = best?;
    let n = if n.dot(d) > 0. { -n } else { n };
    Some(ShapeRayHit3d {
        t: time as f32 + 0.,
        normal: unit_or(tf.q.rotate(n), Vec3::Y),
        point: wide(ray.origin).add(wide(ray.dir).scale(time)).narrow(),
        subshape_id: id,
        triangle_index: Some(id),
    })
}
/// Replaces output with per-triangle patches in packed ID order. Normals follow the
/// manifold convention from the convex query towards the terrain.
pub fn collide_shape_heightfield_3d(
    a: &Shape3d,
    ta: Transform3,
    hf: &HeightField3d,
    tb: Transform3,
    margin: f32,
    mode: SimdMode,
    out: &mut Vec<(u32, Manifold3d)>,
) {
    out.clear();
    if !valid_tf(ta)
        || !valid_tf(tb)
        || !margin.is_finite()
        || margin < 0.
        || a.validate().is_err()
        || a.is_concave()
    {
        return;
    }
    let origin = ta.p;
    let (ta, tb) = relative_pair(ta, tb);
    let b = a.compute_aabb(Transform3 {
        p: local(tb, ta.p),
        q: tb.q.conjugate() * ta.q,
    });
    let pad = Vec3::splat(margin);
    hf.visit(Aabb3::new(b.min - pad, b.max + pad), mode, |f| {
        let m = triangle_patch(a, ta, f, tb, margin, mode);
        if m.point_count > 0 {
            out.push((f.id, m.translated(origin)))
        }
    });
    out.sort_unstable_by_key(|p| p.0);
}
