use super::{
    capsule::{LocalSweep, Sweep, closest_segments, local_poly_sweep},
    clip::{
        SupportingFace, clip_supporting_faces, supporting_face_along, supporting_face_triangle,
    },
    cylinder::enrich_poly_cylinder_face,
    poly::{AXES, Core, HullGeometry, Poly},
    sat::{FaceAxis, box_witness, clip_faces, clip_incident, clip_prepared, coords, polys},
    types::{FeatureId3d, Manifold3d, edge_axis_bias},
};
use crate::{
    BackFaceMode, Box3d, ConvexSupport3d, Shape3d, TriMesh3d,
    gjk::{InflatedSupport, collide_supports, convex},
    hull::{BOX_FACES, box_vertex},
    local,
    precision::{narrow, sqrt, wide},
    trimesh::{EdgeFilterResult, SurfaceTriangle},
    unit_or, world,
};
use baryx_foundation::{
    math::{Aabb3, DVec3, Transform3, Vec3, abs_f32, max_f32, min_f32},
    simd::SimdMode,
};

// L1 magnitudes dominate each absolute product sum. Allow for the rounded
// rotation, dot and support subtraction, plus the edge cross and its projection.
pub(super) const FACE_EPS: f32 = 16. * f32::EPSILON;
pub(super) const CROSS_EPS: f32 = 64. * f32::EPSILON;
pub(super) const CROSS_SIN_SQ: f32 = 1e-8;
const COPLANAR_DOT: f32 = 0.99999;
const CREASE_DOT: f32 = 0.996;

// Bound to the exact ordered packet masks by Query. A cloned mesh can
// replace its material array without changing the acceleration structure.
#[derive(Default)]
pub(crate) struct WeldPlane {
    materials: alloc::sync::Weak<alloc::vec::Vec<u16>>,
    uniform: Option<u16>,
    min_dot: f32,
    max_dot: f32,
    // Zero bits denote an interior plane, otherwise the second flank.
    verified: Option<(u16, f32)>,
}
impl WeldPlane {
    pub(super) fn classify(&mut self, mesh: &TriMesh3d, faces: &[SurfaceTriangle]) -> Option<u16> {
        use alloc::sync::Arc;
        let first = faces.first()?;
        if self.materials.as_ptr() != Arc::as_ptr(&mesh.material_ids) {
            let material = mesh.triangle_material(first.id);
            self.uniform = Some(material);
            self.min_dot = f32::INFINITY;
            self.max_dot = f32::NEG_INFINITY;
            for face in faces {
                let dot = face.normal.dot(first.normal);
                self.min_dot = min_f32(self.min_dot, dot);
                self.max_dot = max_f32(self.max_dot, dot);
                if !mesh.triangle_materials().is_empty()
                    && mesh.triangle_material(face.id) != material
                {
                    self.uniform = None;
                }
            }
            self.materials = Arc::downgrade(&mesh.material_ids);
        }
        self.uniform
    }

    pub(super) fn planar(&self) -> bool {
        self.min_dot >= COPLANAR_DOT
    }

    pub(super) fn possible_crease(&self) -> bool {
        self.min_dot > CREASE_DOT && self.min_dot < COPLANAR_DOT && self.max_dot >= COPLANAR_DOT
    }
}

// The box axes and corners live in mesh coordinates rebased at the box center.
// Only a winning edge needs a segment witness. The axes are shared by all faces.
pub(super) struct MeshBox {
    pub(super) axes: [Vec3; 3],
    pub(super) half: Vec3,
    // Conservative mesh-space projection of the box on each coordinate axis.
    extent: Vec3,
    corners: [Vec3; 8],
    projection: Option<BoxProjection>,
}
struct BoxProjection {
    normal: Vec3,
    local: Vec3,
    incident: usize,
}
pub(super) struct WeldFootprint {
    n: Vec3,
    incident: usize,
    verts: [Vec3; 4],
    alignment: f32,
    width2: f32,
}
impl MeshBox {
    pub(super) fn new(b: Box3d, t: Transform3) -> Self {
        let axes = AXES.map(|axis| t.q.rotate(axis));
        let [x, y, z] = axes.map(Vec3::abs);
        let h = b.half_extents;
        let extent = x * h.x + y * h.y + z * h.z;
        Self {
            axes,
            half: h,
            extent,
            projection: None,
            corners: core::array::from_fn(|i| t.q.rotate(box_vertex(b.half_extents, i))),
        }
    }
    // SAT uses the opposite normal to the weld. Keep the original inverse
    // rotation arithmetic, which need not round like three axis dot products.
    pub(super) fn reuse_footprint(&mut self, footprint: &WeldFootprint, ta: Transform3) {
        let normal = -footprint.n;
        self.projection = Some(BoxProjection {
            normal,
            local: ta.q.inv_rotate(normal),
            incident: footprint.incident,
        });
    }

    pub(super) fn footprint(
        &self,
        first: &SurfaceTriangle,
        tb: Transform3,
        one_sided: bool,
    ) -> Option<WeldFootprint> {
        let normal = first.normal;
        let offset = (first.vertices[0] + tb.p).dot(normal);
        let n = if !one_sided && offset > 0. {
            normal
        } else {
            -normal
        };
        let mut incident = 0;
        let mut alignment = 0.;
        for (i, axis) in self.axes.iter().enumerate() {
            let d = axis.dot(n);
            if abs_f32(d) > alignment {
                alignment = abs_f32(d);
                incident = 2 * i + usize::from(d > 0.);
            }
        }
        if alignment <= 0.996 {
            return None;
        }
        let verts = BOX_FACES[incident].map(|i| self.corners[i]);
        // Restrict welding to narrow footprints. When both dimensions span
        // multiple half-edges, retain the per-triangle clipping features.
        let width2 = min_f32(
            (verts[0] - verts[1]).length_squared(),
            (verts[0] - verts[3]).length_squared(),
        );
        for i in 0..3 {
            if (first.vertices[(i + 1) % 3] - first.vertices[i]).length_squared() <= 4. * width2 {
                return None;
            }
        }
        Some(WeldFootprint {
            n,
            incident,
            verts,
            alignment,
            width2,
        })
    }
    // A shared plane can support the entire incident quad. Use its four
    // corners only when every projected witness has a real owning triangle.
    // Folds, exposed edges, partial coverage and deep contacts stay on SAT.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn welded_face(
        &self,
        faces: &[SurfaceTriangle],
        footprint: &WeldFootprint,
        bounds: Aabb3,
        ta: Transform3,
        tb: Transform3,
        limit: f32,
        one_sided: bool,
        certificate: &mut WeldPlane,
    ) -> Option<Manifold3d> {
        let WeldFootprint {
            n,
            incident,
            verts,
            alignment,
            width2,
        } = *footprint;
        if alignment < 0.9999 {
            return None;
        }
        let first = faces.first()?;
        let origin = first.vertices[0];
        let normal = first.normal;
        let plane = origin + tb.p;
        let offset = plane.dot(normal);
        if one_sided && offset > coords(self.half).iter().copied().fold(0.0, max_f32) {
            return None;
        }
        let gaps = verts.map(|p| (plane - p).dot(n));
        let depth = min_f32(limit, min_f32(0.01, coords(self.half)[incident / 2] * 0.05));
        if gaps.iter().any(|&g| g > limit || g < -depth) {
            return None;
        }
        if let Some((0, shortest)) = certificate.verified {
            if shortest <= 4. * width2 {
                return None;
            }
        } else {
            let mut shortest = f32::INFINITY;
            let mut interior = true;
            for f in faces {
                for (i, &v) in f.vertices.iter().enumerate() {
                    let w = f.vertices[(i + 1) % 3];
                    shortest = min_f32(shortest, (w - v).length_squared());
                    if shortest <= 4. * width2
                        || (wide(v) - wide(origin)).dot(wide(normal)).abs() > 1.0e-5
                    {
                        return None;
                    }
                    if f.angles[i] != -1 {
                        interior = false;
                        if bounds.intersects(Aabb3::new(v.min(w), v.max(w))) {
                            return None;
                        }
                    }
                }
            }
            if interior {
                certificate.verified = Some((0, shortest));
            }
        }
        let mut patch = Manifold3d::with_normal(n);
        for (j, (&a, &gap)) in verts.iter().zip(&gaps).enumerate() {
            let b = a + n * gap;
            let projected = b - tb.p;
            let owner = faces.iter().find(|f| {
                let [u, v, w] = f.vertices;
                (v - u).cross(projected - u).dot(normal) >= -1.0e-5
                    && (w - v).cross(projected - v).dot(normal) >= -1.0e-5
                    && (u - w).cross(projected - w).dot(normal) >= -1.0e-5
            })?;
            // Do not XOR owning triangle ID: welded flat-plane slides keep persistent corner IDs.
            let mut key = FeatureId3d::new(1, 255, j as u8, true);
            key.0 |= (incident as u32) << 17;
            let index = patch.point_count as usize;
            patch.add(ta, tb, a, b, key, limit);
            if index < patch.point_count as usize {
                patch.points[index].subshape_b = owner.id;
            }
        }
        (patch.point_count == 4).then_some(patch)
    }

    // On the front of a shallow valley the surface is the upper envelope
    // of two planes. Along the incident face normal the first intersection
    // is the minimum of two affine distances. Its minimum over the quad is
    // attained at a corner. A ridge does not have this property.
    pub(super) fn crease_face(
        &self,
        faces: &[SurfaceTriangle],
        footprint: &WeldFootprint,
        ta: Transform3,
        tb: Transform3,
        limit: f32,
        certificate: &mut WeldPlane,
    ) -> Option<Manifold3d> {
        if !(2..=12).contains(&faces.len()) {
            return None;
        }
        let first = &faces[0];
        let n = first.normal;
        // A crease requires the front of the first face. A two-sided
        // footprint selected on the reverse side cannot support it.
        if (first.vertices[0] + tb.p).dot(n) >= 0. {
            return None;
        }
        let WeldFootprint {
            incident,
            verts,
            width2,
            ..
        } = *footprint;
        let axis = incident / 2;
        let dir = if incident % 2 == 1 {
            self.axes[axis]
        } else {
            -self.axes[axis]
        };
        // Only immutable mesh data can be reused. Recheck the current pose,
        // speculative limit, material and owner for every new query.
        let (second, shortest) = if let Some(verified) = certificate.verified {
            verified
        } else {
            let other = faces.iter().find(|f| f.normal.dot(n) < COPLANAR_DOT)?;
            let m = other.normal;
            if n.dot(m) <= CREASE_DOT {
                return None;
            }
            let mut bits = 0u16;
            let mut shortest = f32::INFINITY;
            let mut shared = false;
            for (i, f) in faces.iter().enumerate() {
                if f.angles != [-1; 3] {
                    return None;
                }
                let right = f.normal == m;
                if !right && f.normal != n {
                    return None;
                }
                if right {
                    bits |= 1 << i;
                }
                let (own, opposite) = if right {
                    (other, first)
                } else {
                    (first, other)
                };
                for (j, &v) in f.vertices.iter().enumerate() {
                    let w = f.vertices[(j + 1) % 3];
                    shortest = min_f32(shortest, (w - v).length_squared());
                    if (wide(v) - wide(own.vertices[0]))
                        .dot(wide(own.normal))
                        .abs()
                        > 1e-6
                        || (wide(v) - wide(opposite.vertices[0])).dot(wide(opposite.normal)) < -1e-6
                    {
                        return None;
                    }
                    if !shared && right {
                        shared = faces.iter().any(|p| {
                            p.normal == n
                                && (0..3)
                                    .any(|k| p.vertices[k] == w && p.vertices[(k + 1) % 3] == v)
                        });
                    }
                }
            }
            if !shared {
                return None;
            }
            certificate.verified = Some((bits, shortest));
            (bits, shortest)
        };
        if shortest <= 4. * width2 {
            return None;
        }
        let other = &faces[second.trailing_zeros() as usize];
        let m = other.normal;
        let p = first.vertices[0] + tb.p;
        let q = other.vertices[0] + tb.p;
        if dir.dot(m) >= -0.996 || q.dot(m) >= 0. {
            return None;
        }
        // Keep the reaction inside the cone generated by the two support
        // normals. In particular, a slight roll along the crease must not
        // produce a lateral impulse parallel to it.
        let span = m - n;
        let blend = (-dir - n).dot(span) / span.length_squared();
        let dir = -(n + span * min_f32(1., max_f32(0., blend))).normalize_or_zero();
        let depth = min_f32(limit, min_f32(0.01, coords(self.half)[axis] * 0.05));
        let mut patch = Manifold3d::with_normal(dir);
        let mut bearing_sides = 0;
        for (j, a) in verts.into_iter().enumerate() {
            let x = (p - a).dot(n) / dir.dot(n);
            let y = (q - a).dot(m) / dir.dot(m);
            let gap = min_f32(x, y);
            if gap > limit || gap < -depth {
                return None;
            }
            let right = y < x;
            // A speculative point cannot support the blended reaction.
            if gap <= 1.0e-5 {
                bearing_sides |= 1 << usize::from(right);
            }
            let b = a + dir * gap;
            let local = b - tb.p;
            let (_, owner) = faces
                .iter()
                .enumerate()
                .find(|(k, f)| (second & (1 << k) != 0) == right && f.contains_projection(local))?;
            let mut key = FeatureId3d::new(1, 255, j as u8, true);
            key.0 |= (incident as u32) << 17;
            patch.add(ta, tb, a, b, key, limit);
            if patch.point_count as usize != j + 1 {
                return None;
            }
            patch.points[j].subshape_b = owner.id;
        }
        // On a single flank, the plane normal must still drive sliding.
        (bearing_sides == 3).then_some(patch)
    }
    #[allow(clippy::too_many_arguments)]
    fn collide(
        &self,
        a: Poly<'_>,
        b: Poly<'_>,
        v: [Vec3; 3],
        normal: Vec3,
        limit: f32,
        one_sided: bool,
        defer_reduce: bool,
    ) -> Manifold3d {
        let empty = Manifold3d::default();
        let origin = v[0] + b.tf.p;
        let side = origin.dot(normal);
        let n = if !one_sided && side > 0. {
            -normal
        } else {
            normal
        };
        let max_gap = limit + a.margin();
        // The box is centrally symmetric. Project one cached corner for both
        // sides. A tied local axis uses the face/edge center, as in Box3d::support.
        let projection = self.projection.as_ref().filter(|p| p.normal == n);
        let d = projection.map_or_else(|| a.tf.q.inv_rotate(n), |p| p.local);
        // Test the triangle plane against the OBB, retaining the exact support
        // arithmetic for contacts and near ties (including one-sided recovery).
        let radius = d.abs().dot(self.half);
        let h = coords(self.half);
        let extent = h[0] + h[1] + h[2];
        let slack = FACE_EPS * (extent + radius + max_gap + origin.abs().dot(n.abs()));
        if abs_f32(side) > radius + max_gap + slack {
            return empty;
        }
        let support = if d.x != 0. && d.y != 0. && d.z != 0. {
            let id =
                usize::from(d.x > 0.) | usize::from(d.y > 0.) << 1 | usize::from(d.z > 0.) << 2;
            self.corners[id]
        } else {
            a.support(n)
        };
        let plane_offset = || (wide(v[0]) + wide(b.tf.p)).dot(wide(n));
        if one_sided {
            let reach = (support - origin).dot(n);
            if reach < -slack
                || (abs_f32(reach) <= slack && a.support_height(wide(n)) <= plane_offset())
            {
                return empty;
            }
        }
        let mut fb = FaceAxis {
            index: usize::from(!one_sided && side > 0.),
            n,
            gap: (-support - origin).dot(n),
        };
        if abs_f32(fb.gap - max_gap) <= slack {
            fb.gap = (-a.support_height(-wide(n)) - plane_offset()) as f32;
        }
        if fb.gap > max_gap {
            return empty;
        }
        let p = [origin, v[1] + b.tf.p, v[2] + b.tf.p];
        let magnitude = |v: Vec3| abs_f32(v.x) + abs_f32(v.y) + abs_f32(v.z);
        let scale = p.map(magnitude);
        let vertex_scale = max_f32(scale[0], max_f32(scale[1], scale[2]));
        let mut fa = FaceAxis {
            index: 0,
            n: Vec3::ZERO,
            gap: f32::NEG_INFINITY,
        };
        for (i, &axis) in self.axes.iter().enumerate() {
            let [x, y, z] = p.map(|v| v.dot(axis));
            let mut low = min_f32(x, min_f32(y, z)) - h[i];
            let mut high = -max_f32(x, max_f32(y, z)) - h[i];
            let err = FACE_EPS * (vertex_scale + h[i] + max_gap);
            if abs_f32(max_f32(low, high) - max_gap) <= err {
                let dir = crate::precision::rotate(a.tf.q, wide(AXES[i]));
                let offset = wide(b.tf.p).dot(dir);
                low = (offset - b.support_height(-dir) - f64::from(h[i])) as f32;
                high = (-offset - b.support_height(dir) - f64::from(h[i])) as f32;
            }
            if low > max_gap || high > max_gap {
                return empty;
            }
            if high > fa.gap {
                fa = FaceAxis {
                    index: 2 * i,
                    n: -axis,
                    gap: high,
                };
            }
            if low > fa.gap {
                fa = FaceAxis {
                    index: 2 * i + 1,
                    n: axis,
                    gap: low,
                };
            }
        }
        let pushing_down = one_sided && fa.n.dot(normal) > 0.25;
        // If the center straddles a double-sided plane, two nearly tied
        // face axes can point in opposite directions. Prefer the triangle
        // side used by the vertex cone instead of clipping its reverse.
        let ambiguous_side = !one_sided
            && fa.n.dot(fb.n) > COPLANAR_DOT
            && abs_f32(fb.gap - fa.gap) <= FACE_EPS * (vertex_scale + extent);
        let use_fb = pushing_down || ambiguous_side || fb.gap > fa.gap + 1e-6;
        let gap = if pushing_down {
            fb.gap
        } else {
            max_f32(fa.gap, fb.gap)
        };

        let mut highest = min_f32(gap + 1e-5, max_gap);
        let mut winner = None;
        for (j, &start) in p.iter().enumerate() {
            let edge = p[(j + 1) % 3] - start;
            let length = edge.length_squared();
            if length == 0. || !length.is_finite() {
                return polys(a, b, limit);
            }
            // Bound the *unnormalized* projection. The cross product loses
            // absolute precision proportional to |edge| even when |n| is tiny.
            let cross_err = CROSS_EPS * magnitude(edge) * (scale[j] + extent + max_gap);
            let outward = edge.cross(normal);
            for (i, &axis) in self.axes.iter().enumerate() {
                let mut n = axis.cross(edge);
                let len2 = n.length_squared();
                if len2 <= CROSS_SIN_SQ * length {
                    let cross = crate::precision::rotate(a.tf.q, wide(AXES[i]))
                        .cross(wide(v[(j + 1) % 3]) - wide(v[j]));
                    if cross == DVec3::ZERO {
                        continue;
                    }
                    let bound = f64::from(max_gap) * sqrt(cross.length_squared());
                    if a.gap(b, cross) > bound || a.gap(b, -cross) > bound {
                        return empty;
                    }
                    continue;
                }
                // Choose the sign for which this edge supports the triangle.
                // The opposite sign supports a vertex and is redundant with
                // the face/edge axes of the Minkowski difference.
                if n.dot(outward) > 0. {
                    n = -n;
                }
                let u = n.dot(self.axes[(i + 1) % 3]);
                let w = n.dot(self.axes[(i + 2) % 3]);
                let start_dot = start.dot(n);
                let raw = start_dot - abs_f32(u) * h[(i + 1) % 3] - abs_f32(w) * h[(i + 2) % 3];
                let uncertain = !raw.is_finite()
                    || abs_f32(raw) <= cross_err
                    || (raw > 0.
                        && (raw - cross_err) * (raw - cross_err) <= max_gap * max_gap * len2
                        && (raw + cross_err) * (raw + cross_err) >= max_gap * max_gap * len2);
                let (separation, unit_n) = if uncertain {
                    let edge64 = wide(v[(j + 1) % 3]) - wide(v[j]);
                    let mut axis64 = crate::precision::rotate(a.tf.q, wide(AXES[i])).cross(edge64);
                    if axis64.dot(edge64.cross(wide(normal))) > 0. {
                        axis64 = -axis64;
                    }
                    let len = sqrt(axis64.length_squared());
                    if len == 0. {
                        continue;
                    }
                    let unit = axis64 * (1. / len);
                    (a.gap(b, unit) as f32, narrow(unit))
                } else {
                    if raw <= 0. && (highest >= 0. || raw * raw >= highest * highest * len2) {
                        continue;
                    }
                    let inv = 1. / baryx_foundation::math::sqrt_f32(len2);
                    (raw * inv, n * inv)
                };
                if separation > max_gap {
                    return empty;
                }
                if separation > highest && u != 0. && w != 0. {
                    highest = separation;
                    winner = Some((i, j, unit_n, separation));
                }
            }
        }
        let emit_edge = |i: usize, j: usize, n: Vec3| -> Manifold3d {
            let (_, id) = box_witness(a.tf, self.half, i, n);
            let (x, y) = closest_segments(self.edge(id), [p[j], p[(j + 1) % 3]]);
            let mut patch = Manifold3d::with_normal(n);
            patch.add(
                a.tf,
                b.tf,
                x + n * a.margin(),
                y,
                FeatureId3d::new(3, id as u8, j as u8, false),
                limit,
            );
            patch
        };
        if let Some((i, j, n, edge_sep)) = winner
            && edge_sep > min_f32(gap + edge_axis_bias(a.ball().1, b.ball().1), max_gap)
            && !(one_sided && n.dot(normal) > 0.25)
        {
            return emit_edge(i, j, n);
        }
        let patch = if use_fb {
            if let Some(p) = projection {
                clip_incident::<8>(
                    b,
                    a,
                    fb,
                    limit,
                    Some(&self.corners),
                    defer_reduce,
                    p.incident,
                )
                .flip()
            } else {
                clip_prepared::<8>(b, a, fb, limit, Some(&self.corners), defer_reduce).flip()
            }
        } else {
            clip_prepared::<8>(a, b, fa, limit, Some(&self.corners), defer_reduce)
        };
        if patch.point_count == 0
            && let Some((i, j, n, _)) = winner
            && !(one_sided && n.dot(normal) > 0.25)
        {
            let m = emit_edge(i, j, n);
            if m.point_count != 0 {
                return m;
            }
        }
        if patch.point_count == 0 && gap <= 0.0 {
            return polys(a, b, limit);
        }
        if patch.point_count != 0 || gap <= 0. || (limit + a.margin()) == 0. {
            return patch;
        }
        // Speculative corner contacts have no overlapping face projections.
        let mut best = max_gap * max_gap;
        let mut result = empty;
        // A triangle edge outside the padded box AABB cannot be the closest
        // speculative pair. Test it once instead of against all twelve edges.
        let pad =
            Vec3::splat(max_gap + 16. * f32::EPSILON * (self.half.x + self.half.y + self.half.z));
        let bounds = Aabb3::new(-self.extent - pad, self.extent + pad);
        let candidates = [0, 1, 2].map(|j| {
            let (x, y) = (p[j], p[(j + 1) % 3]);
            bounds.intersects(Aabb3::new(x.min(y), x.max(y)))
        });
        for i in 0..12 {
            let e = self.edge(i);
            let lo = e[0].min(e[1]);
            let hi = e[0].max(e[1]);
            for (j, &candidate) in candidates.iter().enumerate() {
                if !candidate {
                    continue;
                }
                let (x, y) = (p[j], p[(j + 1) % 3]);
                if (x.min(y) - hi)
                    .max(lo - x.max(y))
                    .max(Vec3::ZERO)
                    .length_squared()
                    > best
                {
                    continue;
                }
                let (x, y) = closest_segments(e, [x, y]);
                let d = (y - x).length_squared();
                if d < best || (d == best && result.point_count == 0) {
                    best = d;
                    let n = unit_or(y - x, fa.n);
                    result = Manifold3d::with_normal(n);
                    result.add(
                        a.tf,
                        b.tf,
                        x + n * a.margin(),
                        y,
                        FeatureId3d::new(7, i as u8, j as u8, false),
                        limit,
                    );
                }
            }
        }
        result
    }
    fn edge(&self, id: usize) -> [Vec3; 2] {
        let axis = id / 4;
        let bits = ((id & 1) << ((axis + 1) % 3)) | (((id >> 1) & 1) << ((axis + 2) % 3));
        [self.corners[bits], self.corners[bits | (1 << axis)]]
    }
}
/// Interior reference point for every convex shape, used to determine triangle front/back
/// side independently of oblique GJK/SAT witness normals.
fn convex_interior_point(a: &Shape3d, ta: Transform3) -> Vec3 {
    match a.baked() {
        Shape3d::Sphere(s) => world(ta, s.center),
        Shape3d::Capsule(c) => world(ta, (c.a + c.b) * 0.5),
        Shape3d::TaperedCapsule(c) => world(ta, (c.a + c.b) * 0.5),
        Shape3d::TaperedCylinder(c) => world(ta, Vec3::Y * (c.center_of_mass_y() as f32)),
        Shape3d::Box(_) | Shape3d::Cylinder(_) => ta.p,
        Shape3d::ConvexHull(h) => world(ta, h.centroid()),
        _ => ta.p,
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn triangle_patch_with_options(
    a: &Shape3d,
    ta: Transform3,
    face: crate::trimesh::SurfaceTriangle,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    back_face_mode: BackFaceMode,
    movement_dir: Option<Vec3>,
    extra: f32,
    mesh: Option<&TriMesh3d>,
) -> Manifold3d {
    let mut hull =
        matches!(a, Shape3d::ConvexHull(h) if h.vertices().len() <= 32).then(HullGeometry::default);
    let pair = PreparedMeshShape::new(a, ta, tb, mode, extra, hull.as_mut());
    // CCD already rebases on A. With an unrotated target, all box axes
    // and triangle vertices are in the same frame used by the mesh SAT.
    if let Shape3d::Box(cube) = a
        && ta.p == Vec3::ZERO
        && tb.q == Transform3::IDENTITY.q
        && extra == 0.
    {
        let prepared = MeshBox::new(*cube, ta);
        let patch = prepared_triangle_patch(
            &pair,
            face,
            limit,
            back_face_mode,
            movement_dir,
            Some(&prepared),
            mesh,
            false,
        );
        // Retain the general SAT for numerically marginal cast witnesses.
        if patch.point_count != 0 {
            return patch;
        }
    }
    prepared_triangle_patch(
        &pair,
        face,
        limit,
        back_face_mode,
        movement_dir,
        None,
        mesh,
        false,
    )
}

// Use the very same f64 predicates and projection as the Voronoi oracle.
// A rounded packet normal is insufficient, even on an interior hit: a
// one-ulp witness change can alter the subsequent active-edge classification.
pub(super) fn sphere_witness(
    p: DVec3,
    [a, b, c]: [DVec3; 3],
) -> (DVec3, crate::precision::TriFeature) {
    let ab = b - a;
    let ap = p - a;
    let n = ab.cross(c - a);
    let area2 = n.length_squared();
    let guard = area2 * (8. * f32::EPSILON as f64);
    if area2 > 0.
        && ab.cross(ap).dot(n) > guard
        && (c - b).cross(p - b).dot(n) > guard
        && (a - c).cross(p - c).dot(n) > guard
    {
        return (
            p - n * (ap.dot(n) / area2),
            crate::precision::TriFeature::Face,
        );
    }
    crate::precision::closest_point_on_triangle_f64(p, a, b, c)
}

/// Analytic Sphere-vs-Triangle contact patch using Ericson Voronoi closest-point regions
/// with plane-distance and squared-distance early-outs (zero `clip_segment`, zero `segment_distance_3d`).
#[allow(clippy::too_many_arguments)]
fn sphere_triangle_patch(
    sphere: LocalSweep,
    ta: Transform3,
    v: [Vec3; 3],
    normal: Vec3,
    tb: Transform3,
    limit: f32,
    one_sided: bool,
) -> Manifold3d {
    let r = sphere.sweep.r;
    let center_world = sphere.sweep.line[0];
    let p = sphere.line[0];
    let [a0, b0, c0] = v;
    let max_dist = r + limit;
    let signed_dist = (p - a0).dot(normal);
    let plane_slack =
        4.0 * f32::EPSILON * (max_dist + p.abs().dot(normal.abs()) + a0.abs().dot(normal.abs()));
    if one_sided {
        if signed_dist > max_dist + plane_slack || signed_dist + r <= 0.0 {
            return Manifold3d::default();
        }
    } else if abs_f32(signed_dist) > max_dist + plane_slack {
        return Manifold3d::default();
    }

    let (closest64, feat) = sphere_witness(wide(p), [a0, b0, c0].map(wide));
    // A mesh-local ulp can be larger than the penetration. Keep the entire
    // Voronoi witness relative to the sphere until after the distance test.
    let delta = closest64 - wide(p);
    let (is_face, feat_idx) = match feat {
        crate::precision::TriFeature::Face => (true, 0u8),
        crate::precision::TriFeature::Edge(i) => (false, i as u8),
        crate::precision::TriFeature::Vertex(i) => (false, i as u8),
    };

    let bound = f64::from(r) + f64::from(limit);
    if delta.length_squared() > bound * bound {
        return Manifold3d::default();
    }
    let delta_local = narrow(delta);
    let backside = !one_sided && signed_dist < 0.0;
    let face_n_local = if backside { normal } else { -normal };
    let n_local = if is_face {
        face_n_local
    } else {
        unit_or(delta_local, face_n_local)
    };
    let n = tb.q.rotate(n_local).flush_subnormal();
    let fid = if is_face {
        FeatureId3d::new(4, u8::from(backside), 0, true)
    } else {
        FeatureId3d::new(5, feat_idx, 0, true)
    };
    let mut m = Manifold3d::with_normal(n);
    m.add(
        ta,
        tb,
        center_world + n * r,
        center_world + tb.q.rotate(delta_local),
        fid,
        limit,
    );
    m
}
/// Stack-only polygon support produced by clipping a huge/needle triangle in `f64`
/// against the query shape's local neighborhood box `[-half, +half]^3`.
#[derive(Clone, Copy)]
struct ClippedTriangleSupport {
    verts: [Vec3; 10],
    count: usize,
}

/// Clips a triangle in `f64` against the axis-aligned box `[-half, +half]^3` without allocations.
fn clip_triangle_to_box_f64(tri: [DVec3; 3], half: f64) -> ([Vec3; 10], usize) {
    use super::clip::{ClipVertex, clip_plane};
    let mut src = [ClipVertex::default(); 10];
    let mut dst = src;
    for (slot, p) in src.iter_mut().zip(tri) {
        slot.p = p;
    }
    let mut count = 3;
    for axis in 0..3 {
        for sign in [-1.0, 1.0] {
            let coord = |p: DVec3| match axis {
                0 => p.x,
                1 => p.y,
                _ => p.z,
            };
            let pin = |mut p: DVec3| {
                match axis {
                    0 => p.x = sign * half,
                    1 => p.y = sign * half,
                    _ => p.z = sign * half,
                }
                p
            };
            count = clip_plane(&src[..count], &mut dst, 0, |p| half - sign * coord(p), pin)
                .unwrap_or(0);
            core::mem::swap(&mut src, &mut dst);
        }
    }
    let out = src.map(|v| narrow(v.p));
    (out, count)
}

pub(super) struct PreparedMeshShape<'a> {
    shape: &'a Shape3d,
    ta: Transform3,
    tb: Transform3,
    mode: SimdMode,
    extra: f32,
    interior: Vec3,
    support: Option<crate::gjk::ShapeSupport<'a>>,
    poly: Option<Poly<'a>>,
    pub(super) sweep: Option<LocalSweep>,
}
impl<'a> PreparedMeshShape<'a> {
    pub(super) fn packet_filter(
        &self,
        limit: f32,
        one_sided: bool,
    ) -> Option<crate::trimesh::qbvh::PacketFilter<'_>> {
        use crate::trimesh::qbvh::PacketFilter;
        if let Some(s) = self.sweep {
            return Some(if matches!(self.shape, Shape3d::Sphere(_)) {
                PacketFilter::Sphere {
                    center: s.line[0],
                    radius: s.sweep.r,
                    limit,
                    one_sided,
                }
            } else {
                PacketFilter::Capsule {
                    line: s.line,
                    max_gap: limit + s.sweep.r,
                    threshold: limit + s.sweep.r + s.rot_err,
                    one_sided,
                }
            });
        }
        let poly = self.poly?;
        if let Core::Hull(h, Some(g)) = poly.core
            && self.tb.q == Transform3::IDENTITY.q
        {
            Some(PacketFilter::Hull {
                vertices: &g.vertices[..h.vertices().len()],
                planes: &g.planes[..g.planes.len().min(h.faces().len())],
                translation: self.tb.p,
                threshold: limit + poly.margin(),
            })
        } else {
            None
        }
    }

    pub(super) fn new(
        shape: &'a Shape3d,
        ta: Transform3,
        tb: Transform3,
        mode: SimdMode,
        extra: f32,
        hull: Option<&'a mut HullGeometry>,
    ) -> Self {
        let mut poly = Poly::new_with_extra(shape, ta, mode, extra);
        if let (Some(hull), Some(p)) = (hull, &mut poly) {
            hull.prepare(p);
        }
        let sweep = Sweep::new_with_extra(shape, ta, extra).map(|s| s.in_frame(tb, 0.));
        Self {
            shape,
            ta,
            tb,
            mode,
            extra,
            interior: convex_interior_point(shape, ta),
            support: convex(shape, mode),
            poly,
            sweep,
        }
    }
}
#[allow(clippy::too_many_arguments)]
pub(super) fn prepared_triangle_patch(
    pair: &PreparedMeshShape<'_>,
    face: crate::trimesh::SurfaceTriangle,
    limit: f32,
    back_face_mode: BackFaceMode,
    movement_dir: Option<Vec3>,
    prepared: Option<&MeshBox>,
    mesh: Option<&TriMesh3d>,
    defer_reduce: bool,
) -> Manifold3d {
    let PreparedMeshShape {
        shape: a,
        ta,
        tb,
        mode,
        extra,
        poly,
        ..
    } = *pair;
    let Some(raw_support) = pair.support else {
        return Manifold3d::default();
    };
    let support = InflatedSupport {
        inner: raw_support,
        extra,
    };
    let v = face.vertices;
    let normal = face.normal;
    let world_tri_n = tb.q.rotate(normal);
    let plane_point = world(tb, v[0]);
    let one_sided = back_face_mode == BackFaceMode::IgnoreBackFaces;

    // Fast analytic Sphere-vs-Triangle path (handles plane early-out + one-sided check directly).
    let (mut clipped_tri, mut m);
    if let (Shape3d::Sphere(_), Some(sphere)) = (a, pair.sweep) {
        clipped_tri = None;
        m = sphere_triangle_patch(sphere, ta, v, normal, tb, limit, one_sided);
    } else {
        // For one-sided surfaces (IgnoreBackFaces), cull bodies completely behind the triangle plane
        // while keeping straddling bodies (e.g. a thin box sunk past its center) recovering upward.
        if one_sided && prepared.is_none() {
            let highest = world(ta, support.support(ta.q.inv_rotate(world_tri_n)))
                + world_tri_n * support.radius();
            if (highest - plane_point).dot(world_tri_n) <= 0.0 {
                return Manifold3d::default();
            }
        }

        let tri = Poly {
            core: Core::Triangle(v, normal, one_sided),
            tf: tb,
            mode,
            extra_margin: 0.0,
        };
        clipped_tri = None;
        m = if let (Some(b), Some(poly)) = (prepared, poly) {
            b.collide(poly, tri, v, normal, limit, one_sided, defer_reduce)
        } else if let Some(s) = pair.sweep {
            local_poly_sweep(tri, s, limit).flip()
        } else if let Some(poly) = poly {
            polys(poly, tri, limit)
        } else {
            // Clip huge/needle triangles in `f64` around `ta.p` before GJK/EPA so 200 m sliver
            // coordinates cannot cause `f32` cancellation or ill-conditioned EPA polytopes (N1).
            let local_bounds = a.compute_aabb(Transform3::IDENTITY);
            let r_a = local_bounds.min.abs().max(local_bounds.max.abs()).length() + extra;
            let half = 4.0 * f64::from(r_a) + f64::from(limit) + 0.05;
            let clip_trigger = baryx_foundation::math::max_f64(half * 2.0, 8.0 + f64::from(limit));
            let v_rel =
                v.map(|p| (crate::precision::rotate(tb.q, wide(p)) + wide(tb.p)) - wide(ta.p));
            let needs_clip = v_rel.iter().any(|p| {
                p.x.abs() > clip_trigger || p.y.abs() > clip_trigger || p.z.abs() > clip_trigger
            });
            if needs_clip {
                let (mut verts, count) = clip_triangle_to_box_f64(v_rel, half);
                if count < 3 {
                    return Manifold3d::default();
                }
                clipped_tri = Some(ClippedTriangleSupport { verts, count });
                let mut center = DVec3::ZERO;
                for &p in &verts[..count] {
                    center += wide(p);
                }
                let center_v = narrow(center * (1.0 / count as f64));
                for p in &mut verts[..count] {
                    *p -= center_v;
                }
                let support_b = crate::gjk::ShapeSupport::Polygon(&verts[..count]);
                let ta_zero = Transform3 {
                    p: Vec3::ZERO,
                    q: ta.q,
                };
                let tb_clipped = Transform3 {
                    p: center_v,
                    q: baryx_foundation::math::Quat::IDENTITY,
                };
                let mut cm = collide_supports(&support, ta_zero, &support_b, tb_clipped, limit);
                let inv_tb_q = tb.q.conjugate();
                let ta_p = wide(ta.p);
                let tb_p = wide(tb.p);
                let cv = wide(center_v);
                for pt in cm.points_mut() {
                    let wb_rel = cv + wide(pt.local_anchor_b);
                    pt.local_anchor_b =
                        narrow(crate::precision::rotate(inv_tb_q, (ta_p + wb_rel) - tb_p));
                    pt.point += ta.p;
                }
                cm
            } else {
                collide_supports(
                    &support,
                    ta,
                    &crate::gjk::ShapeSupport::Triangle(&v),
                    tb,
                    limit,
                )
            }
        };
    }
    if m.point_count == 0 {
        return Manifold3d::default();
    }

    // Determine side using every convex shape's interior centroid/center (never falling back
    // to witness normal on oblique valley edges). One-sided mode always treats hits as front-side.
    let mut n = world_tri_n;
    let side = if one_sided {
        1.0
    } else {
        let interior = pair.interior;
        let d = (interior - plane_point).dot(n);
        if d != 0.0 { d } else { n.dot(-m.normal) }
    };
    let backside = !one_sided && side < 0.0;
    if side > 0.0 {
        n = -n;
    }

    // One-sided recovery guard for non-poly GJK/EPA shapes (Cylinder, TaperedCapsule, LargeHull)
    // straddling the triangle plane: never allow EPA to eject downward through the surface.
    if one_sided && m.normal.dot(world_tri_n) > 0.25 {
        let extreme = world(ta, support.support(ta.q.inv_rotate(n))) + n * support.radius();
        let projected = extreme - n * (extreme - plane_point).dot(n);
        let mut rec = Manifold3d::with_normal(n);
        let witness = m.points[0];
        let local_projection = local(tb, projected);
        if face.contains_projection(local_projection) {
            rec.add(ta, tb, extreme, projected, witness.feature_id, limit);
        } else if matches!(
            a.baked(),
            Shape3d::Cylinder(_) | Shape3d::TaperedCylinder(_) | Shape3d::TaperedCapsule(_)
        ) || (poly.is_none() && matches!(a.baked(), Shape3d::ConvexHull(_)))
        {
            // Clamp in the triangle frame. Trace back from the lower support
            // plane to get the actual curved surface at this footprint, not
            // the depth of a distant overhanging tip. For a tilted body the
            // closest edge may miss the solid, so also try EPA's witness.
            let [u, v, w] = face.vertices.map(wide);
            for seed in [local_projection, witness.local_anchor_b] {
                let (q, _) = crate::precision::closest_point_on_triangle_f64(wide(seed), u, v, w);
                let b = world(tb, narrow(q));
                let depth = (extreme - b).dot(n);
                let ray = baryx_foundation::bvh::Ray3d {
                    origin: b + n * depth,
                    dir: -n,
                    max_t: depth + limit + extra,
                };
                if let Some(hit) = crate::raycast_shape_3d(a, ta, ray, mode) {
                    rec.add(ta, tb, hit.point + n * extra, b, witness.feature_id, limit);
                    if rec.point_count != 0 {
                        break;
                    }
                }
            }
        }
        if rec.point_count == 0 {
            return rec;
        }
        m = rec;
    }

    if n != m.normal {
        let local_outward = tb.q.inv_rotate(-m.normal);
        let mut action = EdgeFilterResult::Keep;
        for p in m.points() {
            let (res, corner) =
                face.classify_contact_normal_with_corner(p.local_anchor_b, local_outward, backside);
            match res {
                EdgeFilterResult::SnapToFace => {
                    action = EdgeFilterResult::SnapToFace;
                    break;
                }
                EdgeFilterResult::Skip => {
                    action = EdgeFilterResult::Skip;
                }
                EdgeFilterResult::Keep => {
                    // Check full multi-triangle vertex fan Voronoi cone on TriMesh3d.
                    if let Some(tm) = mesh
                        && let Some(corner) = corner
                        && !tm.is_in_vertex_cone(face.tri_idx, corner, local_outward, backside)
                    {
                        action = EdgeFilterResult::SnapToFace;
                        break;
                    }
                }
            }
        }
        // Jolt ActiveEdges::FixNormal movement hint: if keeping `m.normal` opposes motion less
        // than snapping to the triangle face normal `n`, keep `m.normal` to avoid grazing bounce.
        if action == EdgeFilterResult::SnapToFace
            && let Some(mv) = movement_dir
            && mv != Vec3::ZERO
            && (mv - n * mv.dot(n)).dot(m.normal) < 0.
            && mv.dot(m.normal) < mv.dot(n)
        {
            action = EdgeFilterResult::Keep;
        }
        if action == EdgeFilterResult::Skip {
            return Manifold3d::default();
        }
        if action == EdgeFilterResult::SnapToFace {
            // On an internal seam the face, not the diagonal, supplies the separating
            // direction. Recompute the gap as well as the normal for rounded contacts.
            let extreme = world(ta, support.support(ta.q.inv_rotate(n))) + n * support.radius();
            let projected = extreme - n * (extreme - plane_point).dot(n);
            let projected_inside = face.contains_projection(local(tb, projected));
            // Only fall back to face reclipping when overhanging a narrow strip with a
            // face-aligned contact; never turn a lateral outer-edge SAT hit into a deep face push.
            let is_cylinder = matches!(a, Shape3d::Cylinder(_));
            let is_taper = matches!(a, Shape3d::TaperedCapsule(_) | Shape3d::TaperedCylinder(_));
            if !projected_inside
                && ((poly.is_none() && !is_cylinder && !is_taper && m.normal.dot(n) < 0.995)
                    || m.normal.dot(n) <= 0.5)
            {
                return Manifold3d::default();
            }
            // Reclip on the owning triangle so snapping a seam normal does not
            // collapse a supporting polygon to one vertex. On a general hull the
            // most aligned face need not contain the extreme vertex.
            let mut fixed = Manifold3d::with_normal(n);
            if let Some(poly) = poly {
                let tri = Poly {
                    core: Core::Triangle(v, normal, one_sided),
                    tf: tb,
                    mode,
                    extra_margin: 0.0,
                };
                let axis = FaceAxis {
                    index: usize::from(backside),
                    n: -n,
                    gap: 0.,
                };
                fixed = if let Some(box_geometry) = prepared {
                    clip_prepared::<8>(
                        tri,
                        poly,
                        axis,
                        limit,
                        Some(&box_geometry.corners),
                        defer_reduce,
                    )
                } else if matches!(poly.core, Core::Box(_)) {
                    clip_faces::<8>(tri, poly, axis, limit)
                } else {
                    clip_faces::<16>(tri, poly, axis, limit)
                }
                .flip();
            } else if let Shape3d::Cylinder(cyl) = a
                && extra == 0.0
            {
                let tri = Poly {
                    core: Core::Triangle(v, normal, one_sided),
                    tf: tb,
                    mode,
                    extra_margin: 0.0,
                };
                let ref_idx = usize::from(backside);
                let clipped = enrich_poly_cylinder_face(
                    tri,
                    ref_idx,
                    tri.normal(ref_idx),
                    Manifold3d::with_normal(-n),
                    *cyl,
                    ta,
                    limit,
                );
                if clipped.point_count > 0 {
                    fixed = clipped.flip();
                }
            }
            if projected_inside {
                fixed.add(ta, tb, extreme, projected, m.points[0].feature_id, limit);
            } else if fixed.point_count == 0 {
                if m.normal.dot(n) >= 0.995 {
                    for p in m.points() {
                        fixed.add(
                            ta,
                            tb,
                            world(ta, p.local_anchor_a),
                            world(tb, p.local_anchor_b),
                            p.feature_id,
                            limit,
                        );
                    }
                }
                if fixed.point_count == 0 {
                    return Manifold3d::default();
                }
            }
            m = fixed;
        }
    }
    // Enrich non-poly convex shapes (Cylinder, TaperedCapsule, LargeGjkEpa) with multi-point
    // supporting-face clipping against the triangle.
    if poly.is_none()
        && m.point_count > 0
        && matches!(
            a.baked(),
            Shape3d::Cylinder(_)
                | Shape3d::TaperedCapsule(_)
                | Shape3d::TaperedCylinder(_)
                | Shape3d::ConvexHull(_)
        )
    {
        let mut fa = SupportingFace::EMPTY;
        let mut fb = SupportingFace::EMPTY;
        supporting_face_along(a, ta, m.normal, extra, mode, &mut fa);
        let outward_dir = -m.normal;
        if let Some(ct) = &clipped_tri {
            if world_tri_n.dot(outward_dir) >= 0.0 {
                for &p in &ct.verts[..ct.count] {
                    fb.push(ta.p + p);
                }
            } else {
                for &p in ct.verts[..ct.count].iter().rev() {
                    fb.push(ta.p + p);
                }
            }
        } else {
            supporting_face_triangle(v, normal, tb, outward_dir, &mut fb);
        }
        // The triangle supplies the plane for tilted cylinder caps.
        m = if matches!(a.baked(), Shape3d::Cylinder(_)) {
            clip_supporting_faces(tb, ta, &fb, &fa, m.flip(), limit).flip()
        } else {
            clip_supporting_faces(ta, tb, &fa, &fb, m, limit)
        };
    }
    m
}

#[cfg(test)]
mod audit_c_geom_tests {
    use crate::{
        BackFaceMode, Box3d, Capsule3d, Shape3d, Sphere3d, TriMesh3d,
        manifold::collide_shapes_3d,
        sweep::{cast_shape_3d, visit_pivot_hits_3d},
    };
    use alloc::sync::Arc;
    use alloc::vec;
    use baryx_foundation::{
        math::{Quat, Transform3, Vec3},
        simd::SimdMode,
    };

    fn at(p: Vec3) -> Transform3 {
        Transform3 {
            p,
            q: Quat::IDENTITY,
        }
    }

    #[test]
    fn skinny_triangle_sphere_contact_and_sweep_do_not_miss() {
        let tri = [
            Vec3::ZERO,
            Vec3::new(32.0, 0.0, 0.0),
            Vec3::new(32.0, 0.005, 0.0),
        ];
        let mesh = Arc::new(TriMesh3d::try_new(tri.to_vec(), vec![[0, 1, 2]]).unwrap());
        let sphere = Shape3d::Sphere(Sphere3d::try_new(0.005).unwrap());
        let shape_mesh = Shape3d::TriMesh(mesh);

        // Discrete contact strictly inside the skinny triangle face.
        let m = collide_shapes_3d(
            &sphere,
            at(Vec3::new(24.0, 0.001, 0.00495)),
            &shape_mesh,
            Transform3::IDENTITY,
            0.0,
            SimdMode::Scalar4,
        );
        assert!(
            m.point_count > 0,
            "skinny triangle f32 Voronoi cancellation missed real sphere contact"
        );

        // Linear sweep from +Z onto the skinny triangle face.
        let hit = cast_shape_3d(
            &sphere,
            at(Vec3::new(24.0, 0.001, 1.0)),
            Vec3::new(0.0, 0.0, -2.0),
            &shape_mesh,
            Transform3::IDENTITY,
            1.0,
            SimdMode::Scalar4,
        );
        assert!(
            hit.is_some(),
            "linear sweep onto skinny triangle face must not miss"
        );
    }

    #[test]
    fn long_distance_sphere_triangle_edge_sweep_preserves_precision() {
        let mesh = Arc::new(
            TriMesh3d::try_new(vec![Vec3::ZERO, Vec3::Y, Vec3::Z], vec![[0, 1, 2]])
                .unwrap()
                .with_back_face_mode(BackFaceMode::CollideWithBackFaces),
        );
        let sphere = Shape3d::Sphere(Sphere3d::try_new(0.01).unwrap());
        let hit = cast_shape_3d(
            &sphere,
            at(Vec3::new(262_144.0, -0.0098, 0.5)),
            Vec3::new(-524_288.0, 0.0, 0.0),
            &Shape3d::TriMesh(mesh),
            Transform3::IDENTITY,
            1.0,
            SimdMode::Scalar4,
        )
        .expect("long-distance sphere vs triangle edge sweep must hit");
        let hit_x = 262_144.0f64 - 524_288.0f64 * f64::from(hit.fraction);
        // `ShapeCastHit3d::fraction` is `f32` (half-ULP at 0.5 times 524_288 is 0.015625 m).
        assert!(
            (0.0..=0.02).contains(&hit_x),
            "unexpected edge hit_x={hit_x} (fraction={})",
            hit.fraction
        );
        assert!(
            hit.witness_target.x.abs() < 1.0e-4 && hit.witness_target.y.abs() < 1.0e-4,
            "expected witness on y=0 edge, got {:?}",
            hit.witness_target
        );
    }

    #[test]
    fn grazing_capsule_near_long_rotated_box_survives_inverse_rotation() {
        let bx = Shape3d::Box(Box3d::try_new(Vec3::new(1000.0, 0.005, 1.0)).unwrap());
        let cap = Shape3d::Capsule(
            Capsule3d::try_from_segment(
                Vec3::new(-0.125, 0.0, 0.0),
                Vec3::new(0.125, 0.0, 0.0),
                0.005,
            )
            .unwrap(),
        );
        let m = collide_shapes_3d(
            &bx,
            Transform3 {
                p: Vec3::ZERO,
                q: Quat::from_xyzw(0.5, 0.5, 0.5, 0.5),
            },
            &cap,
            at(Vec3::new(0.0, 500.0, 0.00999)),
            0.0,
            SimdMode::Scalar4,
        );
        assert!(
            m.point_count > 0,
            "grazing capsule near long rotated box was falsely culled"
        );
    }

    #[test]
    fn pivot_sweep_bounds_axial_target_quaternion_normalization_defect() {
        let q_sphere = Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap());
        let t_sphere =
            Shape3d::Sphere(Sphere3d::try_new_at(Vec3::new(0.0, 10.0, 0.0), 0.1).unwrap());
        let mut hits = 0usize;
        visit_pivot_hits_3d(
            &q_sphere,
            at(Vec3::new(0.0, -10.195, 0.0)),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            &t_sphere,
            Transform3 {
                p: Vec3::ZERO,
                q: Quat::from_xyzw(0.0, 0.0, 0.99975, 0.0),
            },
            Vec3::Y,
            Vec3::ZERO,
            1.0,
            SimdMode::Scalar4,
            |_| hits += 1,
        );
        assert!(
            hits > 0,
            "axial target quaternion normalization jump must not be missed"
        );
    }
}
