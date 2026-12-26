//! Indexed, outward-wound surface extraction and exact tile selection.
use crate::{
    precision::{Vector64, wide},
    trimesh::SurfaceTriangle,
    *,
};
use alloc::{collections::BTreeMap, vec::Vec};
use baryx_foundation::{
    bvh::CollisionFilter,
    math::{Aabb3, Transform3, Vec3, atan2, max_f64, min_f64, sin_cos},
    simd::SimdMode,
};
/// Sampling counts clamped to 3..=256, 1..=128 and 1..=128.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TessellationConfig3d {
    /// Samples around each parallel.
    pub radial_segments: u32,
    /// Intervals along the straight portion.
    pub height_rings: u32,
    /// Intervals per rounded end.
    pub cap_rings: u32,
}
impl Default for TessellationConfig3d {
    fn default() -> Self {
        Self {
            radial_segments: 16,
            height_rings: 4,
            cap_rings: 4,
        }
    }
}
/// Indexed triangle list in the requested frame.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct TriangulatedMesh3d {
    /// Shared positions.
    pub vertices: Vec<Vec3>,
    /// Counterclockwise face indices.
    pub indices: Vec<[u32; 3]>,
}
pub(crate) fn bounds([a, b, c]: [Vec3; 3]) -> Aabb3 {
    Aabb3::new(a.min(b).min(c), a.max(b).max(c))
}
pub(crate) fn valid_box(b: Aabb3) -> bool {
    b.min.is_finite() && b.max.is_finite() && b.intersects(b)
}
pub(crate) fn local_box(tf: Transform3, b: Aabb3) -> Aabb3 {
    let mut q = precision::outward(wide(b.min) - wide(tf.p), wide(b.max) - wide(tf.p));
    let pad = b.min.abs().max(b.max.abs()) * (2. * f32::EPSILON);
    q.min -= pad;
    q.max += pad;
    heightfield::grid_world_aabb(
        q,
        Transform3 {
            p: Vec3::ZERO,
            q: tf.q.conjugate(),
        },
    )
}
// Inclusive triangle/AABB SAT with box axes, face normal and nine cross axes.
pub(crate) fn intersects(t: [Vec3; 3], b: Aabb3) -> bool {
    if !bounds(t).intersects(b) {
        return false;
    }
    let c = (wide(b.min) + wide(b.max)).scale(0.5);
    let h = wide(b.max) - c;
    let p = t.map(|v| wide(v) - c);
    let e = [p[1] - p[0], p[2] - p[1], p[0] - p[2]];
    let test = |n: baryx_foundation::math::DVec3| {
        let r = h.x * n.x.abs() + h.y * n.y.abs() + h.z * n.z.abs();
        let [x, y, z] = p.map(|v| v.dot(n));
        min_f64(x, min_f64(y, z)) <= r && max_f64(x, max_f64(y, z)) >= -r
    };
    test(e[0].cross(e[1]))
        && e.into_iter().all(|v| {
            [Vec3::X, Vec3::Y, Vec3::Z]
                .into_iter()
                .all(|a| test(v.cross(wide(a))))
        })
}
pub(crate) fn key(p: Vec3) -> [u32; 3] {
    [p.x, p.y, p.z].map(|x| if x == 0. { 0 } else { x.to_bits() })
}
pub(crate) struct Writer<'a> {
    v: &'a mut Vec<Vec3>,
    i: &'a mut Vec<[u32; 3]>,
    ids: BTreeMap<[u32; 3], u32>,
}
impl<'a> Writer<'a> {
    pub(crate) fn new(v: &'a mut Vec<Vec3>, i: &'a mut Vec<[u32; 3]>) -> Self {
        Self {
            v,
            i,
            ids: BTreeMap::new(),
        }
    }
    pub(crate) fn push(&mut self, t: [Vec3; 3]) {
        if self.v.len() > u32::MAX as usize - 3
            || !t.iter().all(|v| v.is_finite())
            || trimesh::area_vector(t).norm2() == 0.
        {
            return;
        }
        let ids = t.map(|v| {
            *self.ids.entry(key(v)).or_insert_with(|| {
                let id = self.v.len() as u32;
                self.v.push(v);
                id
            })
        });
        self.i.push(ids);
    }
}
fn surface(shape: &Shape3d, area: Aabb3, mode: SimdMode, mut visit: impl FnMut(SurfaceTriangle)) {
    match shape.baked() {
        Shape3d::TriMesh(m) => m
            .bvh()
            .query_aabb_with(area, CollisionFilter::ALL, mode, |id| {
                visit(m.surface_face(id))
            }),
        Shape3d::Voxels(v) => v.visit(area, mode, visit),
        Shape3d::HeightField(h) => {
            let s = h.scale();
            for z in grid_range(area.min.z, area.max.z, s.z, h.rows() - 1) {
                for x in grid_range(area.min.x, area.max.x, s.x, h.cols() - 1) {
                    for t in 0..2 {
                        if let Some(vertices) = h.triangle(x, z, t)
                            && area.intersects(bounds(vertices))
                            && let Some(id) = h.subshape_id(x, z, t)
                        {
                            visit(SurfaceTriangle {
                                vertices,
                                normal: trimesh::triangle_normal(vertices),
                                id,
                                tri_idx: id,
                                angles: [0; 3],
                            });
                        }
                    }
                }
            }
        }
        _ => {}
    }
}
/// Returns a deterministic boundary mesh. Half-spaces and empty shapes have no finite mesh.
pub fn triangulate_shape_3d(
    shape: &Shape3d,
    tf: Transform3,
    cfg: TessellationConfig3d,
) -> TriangulatedMesh3d {
    let mut m = TriangulatedMesh3d::default();
    append_triangulated_shape_3d(shape, tf, cfg, &mut m.vertices, &mut m.indices);
    m
}
/// Applies a local diagonal scale to the tessellated surface, then a rigid placement.
/// This also supports render-only ellipsoids and elliptical cylinders whose exact
/// solid representation is unavailable through the collision shape constructor.
/// For an already baked scaled shape, this applies an additional scale.
pub fn triangulate_scaled_shape_3d(
    shape: &Shape3d,
    scale: Vec3,
    tf: Transform3,
    cfg: TessellationConfig3d,
) -> TriangulatedMesh3d {
    if !valid_tf(tf) || !scale.is_finite() || scale.x == 0. || scale.y == 0. || scale.z == 0. {
        return TriangulatedMesh3d::default();
    }
    let mut mesh = triangulate_shape_3d(shape, Transform3::IDENTITY, cfg);
    for p in &mut mesh.vertices {
        *p = tf.transform_point(Vec3::new(p.x * scale.x, p.y * scale.y, p.z * scale.z));
        if !p.is_finite() {
            return TriangulatedMesh3d::default();
        }
    }
    if (scale.x < 0.) ^ (scale.y < 0.) ^ (scale.z < 0.) {
        for face in &mut mesh.indices {
            face.swap(1, 2);
        }
    }
    // World-space rounding may weld distinct local vertices after scaling.
    let mut out = TriangulatedMesh3d::default();
    let mut writer = Writer::new(&mut out.vertices, &mut out.indices);
    for face in mesh.indices {
        writer.push(face.map(|i| mesh.vertices[i as usize]));
    }
    out
}
/// Appends a complete shape with indices based at the existing vertex count.
pub fn append_triangulated_shape_3d(
    shape: &Shape3d,
    tf: Transform3,
    cfg: TessellationConfig3d,
    v: &mut Vec<Vec3>,
    i: &mut Vec<[u32; 3]>,
) {
    emit_shape(shape, tf, None, cfg, &mut Writer::new(v, i))
}
/// Appends whole triangles intersecting the closed world box. No boundary vertices are cut.
pub fn get_triangles_in_aabb_3d(
    shape: &Shape3d,
    tf: Transform3,
    region: Aabb3,
    cfg: TessellationConfig3d,
    v: &mut Vec<Vec3>,
    i: &mut Vec<[u32; 3]>,
) {
    if valid_box(region) {
        emit_shape(shape, tf, Some(region), cfg, &mut Writer::new(v, i))
    }
}
/// Appends all children of a compound in slot order.
pub fn append_triangulated_compound_3d(
    c: &CompoundShape3d,
    tf: Transform3,
    cfg: TessellationConfig3d,
    v: &mut Vec<Vec3>,
    i: &mut Vec<[u32; 3]>,
) {
    if valid_tf(tf) {
        for (_, child) in c.children() {
            append_triangulated_shape_3d(&child.shape, tf * child.local_transform, cfg, v, i)
        }
    }
}
/// Selects compound children through the cached hierarchy before testing triangles.
pub fn get_compound_triangles_in_aabb_3d(
    c: &CompoundShape3d,
    tf: Transform3,
    region: Aabb3,
    cfg: TessellationConfig3d,
    v: &mut Vec<Vec3>,
    i: &mut Vec<[u32; 3]>,
) {
    if !valid_box(region) || !valid_tf(tf) {
        return;
    }
    let area = local_box(tf, region);
    c.visit_bounds(
        1,
        &mut (),
        &|_, a| area.intersects(a),
        &mut |_, _, child| {
            get_triangles_in_aabb_3d(&child.shape, tf * child.local_transform, region, cfg, v, i)
        },
    );
}
// Exact endpoints keep the same seam vertices on faces, strips and caps.
fn arc(a: Vec3, b: Vec3, i: u32, n: u32) -> Vec3 {
    if i == 0 {
        return a;
    }
    if i == n {
        return b;
    }
    let tangent = a.cross(b).cross(a);
    let angle = atan2(a.cross(b).length(), a.dot(b));
    let (s, c) = sin_cos(angle * i as f32 / n as f32);
    unit_or(a * c + unit_or(tangent, perpendicular(a)) * s, a)
}
fn rounded_hull(h: &ConvexHull3d, steps: u32, emit: &mut impl FnMut([Vec3; 3])) {
    let mut centers = alloc::vec![Vec3::ZERO;h.vertices().len()];
    for e in h.half_edges() {
        centers[e.origin as usize] += h.planes()[e.face as usize].normal;
    }
    for n in &mut centers {
        *n = unit_or(*n, Vec3::Y);
    }
    let r = h.radius();
    for (i, e) in h.half_edges().iter().enumerate() {
        if i >= e.twin as usize {
            continue;
        }
        let twin = h.half_edges()[e.twin as usize];
        let [u, v] = [e.origin, twin.origin].map(|i| i as usize);
        let [a, b] = [u, v].map(|j| h.vertices()[j]);
        let [na, nb] = [e.face, twin.face].map(|j| h.planes()[j as usize].normal);
        let mut prev = na;
        for k in 1..=steps {
            let next = arc(na, nb, k, steps);
            let [a0, b0] = [a, b].map(|p| p + prev * r);
            let [a1, b1] = [a, b].map(|p| p + next * r);
            emit([b0, a0, a1]);
            emit([b0, a1, b1]);
            // Each end contributes one sector to the cyclic vertex patch.
            // Reverse the arc at the first end to oppose the strip winding.
            for (j, left, right) in [(u, next, prev), (v, prev, next)] {
                let center = centers[j];
                let p = h.vertices()[j];
                let mut x = p + center * r;
                let mut y = x;
                for row in 1..=steps {
                    let [l, h] = [left, right].map(|n| p + arc(center, n, row, steps) * r);
                    emit([x, l, h]);
                    if row > 1 {
                        emit([x, h, y]);
                    }
                    (x, y) = (l, h);
                }
            }
            prev = next;
        }
    }
}
fn emit_shape(
    shape: &Shape3d,
    tf: Transform3,
    region: Option<Aabb3>,
    cfg: TessellationConfig3d,
    w: &mut Writer<'_>,
) {
    if !valid_tf(tf) || shape.validate().is_err() {
        return;
    }
    let mut emit = |tri: [Vec3; 3]| {
        let t = tri.map(|p| world(tf, p));
        if region.is_none_or(|b| intersects(t, b)) {
            w.push(t)
        }
    };
    let mut round = |a: Vec3, b: Vec3, ra: f32, rb: f32, margin: Option<f32>| {
        let axis = unit_or(b - a, Vec3::Y);
        let u = perpendicular(axis);
        let v = axis.cross(u);
        let n = cfg.radial_segments.clamp(3, 256) as usize;
        let caps = cfg.cap_rings.clamp(1, 128);
        let rows = cfg.height_rings.clamp(1, 128);
        let mut ring = [Vec3::ZERO; 256];
        let mut prev = None;
        let mut parallel = |center: Vec3, r: f32| {
            if prev == Some((center, r)) {
                return;
            }
            let mut next = [Vec3::ZERO; 256];
            for (i, p) in next[..n].iter_mut().enumerate() {
                let (s, c) = sin_cos(core::f32::consts::TAU * i as f32 / n as f32);
                *p = center + (u * c + v * s) * r;
            }
            if prev.is_some() {
                for i in 0..n {
                    let j = (i + 1) % n;
                    emit([ring[i], ring[j], next[j]]);
                    emit([ring[i], next[j], next[i]]);
                }
            }
            ring = next;
            prev = Some((center, r));
        };
        // For a capsule the common tangent normal tilts by asin((ra-rb)/length).
        let len = (b - a).length();
        let half = core::f32::consts::FRAC_PI_2;
        let (r0, r1, m0, m1, angle) = if let Some(m) = margin {
            (ra, rb, m, m, atan2(ra - rb, len))
        } else {
            let tilt = if len > 0. {
                half - baryx_foundation::math::acos(baryx_foundation::math::clamp_f32(
                    (ra - rb) / len,
                    -1.,
                    1.,
                ))
            } else {
                0.
            };
            (0., 0., ra, rb, tilt)
        };
        let at = |p: Vec3, r: f32, m: f32, t: f32| {
            let (s, c) = sin_cos(t);
            (p + axis * (m * s), r + m * c)
        };
        parallel(a - axis * m0, 0.);
        if r0 > 0. {
            parallel(a - axis * m0, r0)
        }
        for i in 1..caps {
            let (p, r) = at(a, r0, m0, -half + (angle + half) * i as f32 / caps as f32);
            parallel(p, r);
        }
        let (lo, lr) = at(a, r0, m0, angle);
        let (hi, hr) = at(b, r1, m1, angle);
        parallel(lo, lr);
        for j in 1..rows {
            let t = j as f32 / rows as f32;
            parallel(lo + (hi - lo) * t, lr + (hr - lr) * t)
        }
        parallel(hi, hr);
        for i in 1..caps {
            let (p, r) = at(b, r1, m1, angle + (half - angle) * i as f32 / caps as f32);
            parallel(p, r);
        }
        if r1 > 0. {
            parallel(b + axis * m1, r1)
        }
        parallel(b + axis * m1, 0.);
    };
    // Scaling (including odd reflections) is already baked in the stored geometry.
    match shape.baked() {
        Shape3d::Box(b) => {
            for face in hull::BOX_FACES {
                let [a, b, c, d] = face.map(|i| hull::box_vertex(b.half_extents, i));
                emit([a, b, c]);
                emit([a, c, d]);
            }
        }
        Shape3d::ConvexHull(h) => {
            for i in 0..h.faces().len() {
                let offset = h.planes()[i].normal * h.radius();
                let mut pts = h
                    .face_vertex_indices(i)
                    .map(|j| h.vertices()[j as usize] + offset);
                if let (Some(a), Some(mut b)) = (pts.next(), pts.next()) {
                    for c in pts {
                        emit([a, b, c]);
                        b = c;
                    }
                }
            }
            if h.radius() > 0. {
                rounded_hull(h, cfg.cap_rings.clamp(1, 128), &mut emit);
            }
        }
        Shape3d::Sphere(s) => round(s.center, s.center, s.radius, s.radius, None),
        Shape3d::Capsule(c) => round(c.a, c.b, c.radius, c.radius, None),
        Shape3d::TaperedCapsule(c) => {
            if let Some(Shape3d::Sphere(s)) = c.simple() {
                round(s.center, s.center, s.radius, s.radius, None)
            } else {
                round(c.a, c.b, c.radius_a, c.radius_b, None)
            }
        }
        Shape3d::Cylinder(c) => round(
            -Vec3::Y * c.half_height,
            Vec3::Y * c.half_height,
            c.radius,
            c.radius,
            Some(0.),
        ),
        Shape3d::TaperedCylinder(c) => {
            let f = c.core_frustum();
            round(
                Vec3::Y * f.y_bot as f32,
                Vec3::Y * f.y_top as f32,
                f.r_bot as f32,
                f.r_top as f32,
                Some(f.margin as f32),
            )
        }
        s if s.is_concave() => surface(
            s,
            region.map_or_else(
                || s.compute_aabb(Transform3::IDENTITY),
                |b| local_box(tf, b),
            ),
            SimdMode::Auto,
            |f| emit(f.vertices),
        ),
        _ => {}
    }
}
pub(crate) fn grid_range(lo: f32, hi: f32, step: f32, count: u32) -> core::ops::Range<u32> {
    let (lo, hi, s) = if step < 0. {
        (-hi, -lo, -step)
    } else {
        (lo, hi, step)
    };
    // Binary search the actual rounded grid edges, including both neighbors at a seam.
    let first = |upper: bool| {
        let (mut l, mut r) = (0, count);
        while l < r {
            let mid = l + (r - l) / 2;
            let before = if upper {
                mid as f32 * s <= hi
            } else {
                (mid + 1) as f32 * s < lo
            };
            if before { l = mid + 1 } else { r = mid }
        }
        l
    };
    first(false)..first(true)
}
