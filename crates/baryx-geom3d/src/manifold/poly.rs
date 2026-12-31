use crate::{
    Box3d, ConvexHull3d, ConvexSupport3d, HullDispatchTier, Shape3d,
    hull::{BOX_FACES, box_vertex},
    precision::wide,
    world,
};
use baryx_foundation::{
    math::{DVec3, Transform3, Vec3, min_f32},
    simd::SimdMode,
};

#[derive(Clone, Copy)]
pub(super) enum Core<'a> {
    Box(Box3d),
    Hull(&'a ConvexHull3d, Option<&'a HullGeometry>),
    Triangle([Vec3; 3], Vec3, bool),
}
#[derive(Clone, Copy)]
pub(super) struct Poly<'a> {
    pub(super) core: Core<'a>,
    pub(super) tf: Transform3,
    pub(super) mode: SimdMode,
    pub(super) extra_margin: f32,
}
pub(super) const AXES: [Vec3; 3] = [Vec3::X, Vec3::Y, Vec3::Z];
#[derive(Clone, Copy, Default)]
pub(super) struct Edge {
    pub(super) line: [Vec3; 2],
    pub(super) normals: [Vec3; 2],
    pub(super) id: usize,
}
// Bounded pair-local storage. Keep the original half-edge IDs and iteration
// order even though only one edge per twin pair is stored. Larger hulls use
// the identical on-demand transforms below.
// Euler's formula bounds a closed convex hull with V vertices by
// 2V - 4 faces and 3V - 6 undirected edges, including triangulated hulls.
pub(super) struct HullGeometry {
    pub(super) vertices: [Vec3; 32],
    normals: [Vec3; 60],
    pub(super) planes: [(Vec3, Vec3); 6],
    edges: [Edge; 90],
}
impl Default for HullGeometry {
    fn default() -> Self {
        Self {
            vertices: [Vec3::ZERO; 32],
            normals: [Vec3::ZERO; 60],
            planes: [(Vec3::ZERO, Vec3::ZERO); 6],
            edges: [Edge::default(); 90],
        }
    }
}
impl HullGeometry {
    pub(super) fn prepare<'a>(&'a mut self, poly: &mut Poly<'a>) {
        let Core::Hull(h, _) = poly.core else {
            return;
        };
        if h.vertices().len() > self.vertices.len()
            || h.faces().len() > self.normals.len()
            || poly.undirected_edge_count() > self.edges.len()
        {
            return;
        }
        for (dst, &v) in self.vertices.iter_mut().zip(h.vertices()) {
            *dst = world(poly.tf, v);
        }
        for (dst, plane) in self.normals.iter_mut().zip(h.planes()) {
            *dst = poly.tf.q.rotate(plane.normal);
        }
        // Sample actual hull faces around the hull. Their outward normals
        // and origins are exactly the ones used by face_axis.
        let count = self.planes.len().min(h.faces().len());
        for (i, dst) in self.planes[..count].iter_mut().enumerate() {
            let face = i * h.faces().len() / count;
            let edge = h.half_edges()[h.faces()[face].first_edge as usize];
            *dst = (self.normals[face], self.vertices[edge.origin as usize]);
        }
        let mut count = 0;
        for (id, e) in h.half_edges().iter().enumerate() {
            if id > e.twin as usize {
                continue;
            }
            let twin = h.half_edges()[e.twin as usize];
            self.edges[count] = Edge {
                line: [
                    self.vertices[e.origin as usize],
                    self.vertices[twin.origin as usize],
                ],
                normals: [
                    self.normals[e.face as usize],
                    self.normals[twin.face as usize],
                ],
                id,
            };
            count += 1;
        }
        poly.core = Core::Hull(h, Some(self));
    }
}
pub(super) fn box_edge_id(u: usize, v: usize) -> u8 {
    let diff = u ^ v;
    let axis = diff.trailing_zeros() as usize;
    let j = (axis + 1) % 3;
    let k = (axis + 2) % 3;
    let lo = u & v;
    (4 * axis + ((lo >> j) & 1) + 2 * ((lo >> k) & 1)) as u8
}
impl<'a> Poly<'a> {
    pub(super) fn new(s: &'a Shape3d, tf: Transform3, mode: SimdMode) -> Option<Self> {
        Self::new_with_extra(s, tf, mode, 0.0)
    }
    pub(super) fn new_with_extra(
        s: &'a Shape3d,
        tf: Transform3,
        mode: SimdMode,
        extra_margin: f32,
    ) -> Option<Self> {
        let core = match s {
            Shape3d::Box(b) => Core::Box(*b),
            Shape3d::ConvexHull(h) if h.tier() == HullDispatchTier::FastSimdSat => {
                Core::Hull(h, None)
            }
            _ => return None,
        };
        Some(Self {
            core,
            tf,
            mode,
            extra_margin,
        })
    }
    pub(super) fn margin(self) -> f32 {
        let base = if let Core::Hull(h, _) = self.core {
            h.radius()
        } else {
            0.0
        };
        base + self.extra_margin
    }
    pub(super) fn ball(self) -> (Vec3, f32) {
        match self.core {
            Core::Box(b) => {
                let h = b.half_extents;
                (self.tf.p, min_f32(h.x, min_f32(h.y, h.z)))
            }
            Core::Hull(h, _) => (world(self.tf, h.centroid()), h.inscribed_radius()),
            Core::Triangle(v, _, _) => (world(self.tf, v[0]), 0.0),
        }
    }
    pub(super) fn support(self, n: Vec3) -> Vec3 {
        let d = self.tf.q.inv_rotate(n);
        if let Core::Hull(h, Some(g)) = self.core {
            return g.vertices[h.support_vertex_simd(d, self.mode).0];
        }
        world(
            self.tf,
            match self.core {
                Core::Box(b) => b.support(d),
                Core::Hull(h, _) => h.support_vertex_simd(d, self.mode).1,
                Core::Triangle(v, _, _) => v.support(d),
            },
        )
    }
    // Full projection for poorly conditioned cross products. Rotate the
    // direction in binary64 so a long axis cannot amplify f32 rounding.
    pub(super) fn support_height(self, n: DVec3) -> f64 {
        let d = crate::precision::rotate(self.tf.q.conjugate(), n);
        let vertices: &[Vec3] = match self.core {
            Core::Box(b) => return wide(b.half_extents).dot(d.abs()),
            Core::Hull(h, _) => h.vertices(),
            Core::Triangle(ref v, _, _) => v,
        };
        vertices
            .iter()
            .map(|&p| wide(p).dot(d))
            .fold(f64::NEG_INFINITY, baryx_foundation::math::max_f64)
    }
    pub(super) fn gap(self, other: Self, n: DVec3) -> f64 {
        (wide(other.tf.p) - wide(self.tf.p)).dot(n)
            - self.support_height(n)
            - other.support_height(-n)
    }
    pub(super) fn face_count(self) -> usize {
        match self.core {
            Core::Box(_) => 6,
            Core::Hull(h, _) => h.faces().len(),
            Core::Triangle(_, _, one_sided) => {
                if one_sided {
                    1
                } else {
                    2
                }
            }
        }
    }
    pub(super) fn local_normal(self, i: usize) -> Vec3 {
        match self.core {
            Core::Box(_) => AXES[i / 2] * if i.is_multiple_of(2) { -1.0 } else { 1.0 },
            Core::Hull(h, _) => h.planes()[i].normal,
            Core::Triangle(_, n, _) => {
                if i == 0 {
                    n
                } else {
                    -n
                }
            }
        }
    }
    pub(super) fn normal(self, i: usize) -> Vec3 {
        if let Core::Hull(_, Some(g)) = self.core {
            return g.normals[i];
        }
        self.tf.q.rotate(self.local_normal(i))
    }
    pub(super) fn sides(self, i: usize) -> usize {
        match self.core {
            Core::Box(_) => 4,
            Core::Hull(h, _) => h.faces()[i].edge_count as usize,
            Core::Triangle(..) => 3,
        }
    }
    pub(super) fn local_vertex(self, i: usize, j: usize) -> Vec3 {
        match self.core {
            Core::Box(b) => box_vertex(b.half_extents, BOX_FACES[i][j]),
            Core::Hull(h, _) => {
                let e = h.half_edges()[h.faces()[i].first_edge as usize + j];
                h.vertices()[e.origin as usize]
            }
            Core::Triangle(v, _, _) => v[if i == 0 { j } else { 2 - j }],
        }
    }
    pub(super) fn vertex(self, i: usize, j: usize) -> Vec3 {
        if let Core::Hull(h, Some(g)) = self.core {
            let e = h.half_edges()[h.faces()[i].first_edge as usize + j];
            return g.vertices[e.origin as usize];
        }
        world(self.tf, self.local_vertex(i, j))
    }
    pub(super) fn face_edge_id(self, face: usize, j: usize) -> u16 {
        match self.core {
            Core::Box(_) => {
                let u = BOX_FACES[face][j];
                let v = BOX_FACES[face][(j + 1) % 4];
                u16::from(box_edge_id(u, v))
            }
            Core::Hull(h, _) => h.undirected_edge_id(h.faces()[face].first_edge as usize + j),
            Core::Triangle(..) => {
                if face == 0 {
                    j as u16
                } else {
                    [1, 0, 2][j]
                }
            }
        }
    }
    pub(super) fn find_incident_face(self, ref_normal: Vec3) -> usize {
        if let Core::Hull(h, _) = self.core {
            let local_n = self.tf.q.inv_rotate(ref_normal);
            return h.find_incident_face(local_n, self.mode);
        }
        let mut incident = 0;
        let mut best_dot = self.normal(0).dot(ref_normal);
        for j in 1..self.face_count() {
            let d = self.normal(j).dot(ref_normal);
            if d < best_dot {
                best_dot = d;
                incident = j;
            }
        }
        incident
    }
    pub(super) fn edge_count(self) -> usize {
        match self.core {
            Core::Box(_) => 12,
            Core::Hull(h, _) => h.half_edges().len(),
            Core::Triangle(..) => 3,
        }
    }
    pub(super) fn undirected_edge_count(self) -> usize {
        match self.core {
            Core::Box(_) => 12,
            Core::Hull(h, _) => h.half_edges().len() / 2,
            Core::Triangle(..) => 3,
        }
    }
    pub(super) fn core_world_bounds(self) -> (Vec3, Vec3) {
        match self.core {
            Core::Box(b) => {
                let rot = baryx_foundation::math::Mat3::from_quat(self.tf.q);
                let h = b.half_extents;
                let ext = rot.x_axis.abs() * h.x + rot.y_axis.abs() * h.y + rot.z_axis.abs() * h.z;
                let pad = Vec3::splat(
                    16.0 * f32::EPSILON * (1.0 + ext.x + ext.y + ext.z + self.tf.p.length()),
                );
                (self.tf.p - ext - pad, self.tf.p + ext + pad)
            }
            Core::Hull(h, _) => {
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                for &v in h.vertices() {
                    let w = world(self.tf, v);
                    lo = lo.min(w);
                    hi = hi.max(w);
                }
                (lo, hi)
            }
            Core::Triangle(v, _, _) => {
                let w = v.map(|p| world(self.tf, p));
                (w[0].min(w[1]).min(w[2]), w[0].max(w[1]).max(w[2]))
            }
        }
    }
    pub(super) fn local_edge(self, i: usize) -> Option<Edge> {
        let (line, normals) = match self.core {
            Core::Box(b) => {
                let axis = i / 4;
                let j = (axis + 1) % 3;
                let k = (axis + 2) % 3;
                let bits = ((i & 1) << j) | (((i >> 1) & 1) << k);
                (
                    [
                        box_vertex(b.half_extents, bits),
                        box_vertex(b.half_extents, bits | (1 << axis)),
                    ],
                    [
                        self.local_normal(2 * j + (i & 1)),
                        self.local_normal(2 * k + ((i >> 1) & 1)),
                    ],
                )
            }
            Core::Hull(h, _) => {
                let e = h.half_edges()[i];
                if i > e.twin as usize {
                    return None;
                }
                let twin = h.half_edges()[e.twin as usize];
                (
                    [
                        h.vertices()[e.origin as usize],
                        h.vertices()[twin.origin as usize],
                    ],
                    [
                        self.local_normal(e.face as usize),
                        self.local_normal(twin.face as usize),
                    ],
                )
            }
            Core::Triangle(v, _, _) => {
                let n = self.local_normal(0);
                ([v[i], v[(i + 1) % 3]], [n, -n])
            }
        };
        Some(Edge {
            line,
            normals,
            id: i,
        })
    }
    pub(super) fn local_edges(self) -> impl Iterator<Item = Edge> + 'a {
        (0..self.edge_count()).filter_map(move |i| self.local_edge(i))
    }
    pub(super) fn triangle_edges(self) -> Option<[Edge; 3]> {
        let Core::Triangle(v, n, _) = self.core else {
            return None;
        };
        let points = v.map(|p| world(self.tf, p));
        let normals = [n, -n].map(|d| self.tf.q.rotate(d));
        Some(core::array::from_fn(|i| Edge {
            line: [points[i], points[(i + 1) % 3]],
            normals,
            id: i,
        }))
    }
    pub(super) fn edge(self, i: usize) -> Option<Edge> {
        let e = self.local_edge(i)?;
        Some(Edge {
            line: e.line.map(|p| world(self.tf, p)),
            normals: e.normals.map(|n| self.tf.q.rotate(n)),
            id: e.id,
        })
    }
    pub(super) fn edges(self) -> impl Iterator<Item = Edge> + 'a {
        let cached = match self.core {
            Core::Hull(_, Some(g)) => Some(&g.edges[..self.undirected_edge_count()]),
            _ => None,
        };
        (0..cached.map_or(self.edge_count(), <[Edge]>::len)).filter_map(move |i| {
            if let Some(edges) = cached {
                Some(edges[i])
            } else {
                self.edge(i)
            }
        })
    }
}
impl ConvexSupport3d for [Vec3; 3] {
    fn support(&self, d: Vec3) -> Vec3 {
        let mut p = self[0];
        for &q in &self[1..] {
            if q.dot(d) > p.dot(d) {
                p = q
            }
        }
        p
    }
}
