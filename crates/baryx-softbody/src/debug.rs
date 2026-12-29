//! Zero-allocation debug draw helpers for XPBD cloth and volumetric soft bodies.

use crate::SoftBodyController3d;
use baryx_3d::{DebugDraw3d, Vec3, WorldPos3};

const PARTICLE_FREE: u32 = 0x57c4ffff;
const PARTICLE_SLEEPING: u32 = 0x5c7aa8ff;
const PARTICLE_PIN_FIXED: u32 = 0xffb040ff;
const PARTICLE_PIN_BODY: u32 = 0xe066ffff;
const EDGE_STRUCTURAL: u32 = 0x45efb5ff;
const SURFACE: u32 = 0x45efb540;
const EDGE_BEND: u32 = 0x38dffaff;
const EDGE_TET: u32 = 0xffd54fff;
const SKINNED_TARGET: u32 = 0x78ee88ff;
const SKINNED_TETHER: u32 = 0xffe066ff;
const SKINNED_BACKSTOP: u32 = 0xff4660ff;

impl<P: WorldPos3 + 'static> SoftBodyController3d<P> {
    /// Emit particles, structural/bend/tetrahedral edges, pinned markers, and skinned
    /// target/backstop tethers relative to the world origin without heap allocations.
    pub fn debug_draw(&self, sink: &mut dyn DebugDraw3d) {
        self.debug_draw_relative_to(P::default(), sink);
    }

    /// Emit particles, structural/bend/tetrahedral edges, pinned markers, and skinned
    /// target/backstop tethers relative to `origin`, subtracting in world precision before
    /// narrowing to `f32`, without heap allocations.
    /// Callbacks may query this controller through the same immutable borrow.
    pub fn debug_draw_relative_to(&self, origin: P, sink: &mut dyn DebugDraw3d) {
        let asset = self.asset();
        use crate::state::{Pin, is_bit_set};
        let view = self.view();
        let shift = view.origin.to_dvec3() - origin.to_dvec3();
        let relative =
            |v: Vec3| (shift + baryx_3d::DVec3::from(v)).sub_to_f32(baryx_3d::DVec3::ZERO);
        let point = |i| relative(view.load_oriented_x(i));
        let orient = |v| {
            if view.local_frame_active {
                view.ref_rot.rotate(v)
            } else {
                v
            }
        };
        for i in 0..asset.faces.len() {
            if !view.is_face_torn(i) {
                let [a, b, c] = view.load_face(i).map(point);
                sink.triangle(a, b, c, SURFACE);
            }
        }
        for i in 0..view.active_edges {
            if !view.is_edge_torn(i) {
                let [a, b] = view.load_edge(i).map(point);
                sink.line(a, b, EDGE_STRUCTURAL);
            }
        }
        for i in 0..asset.bends.len() {
            if !is_bit_set(&view.torn_bends, i) {
                let [_, _, a, b] = view.load_bend(i);
                sink.line(point(a), point(b), EDGE_BEND);
            }
        }
        for rod in &asset.rods {
            let [a, b] = rod.vertices.map(point);
            sink.line(a, b, EDGE_STRUCTURAL);
        }
        const TET_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        for tet in &asset.neo_hookean_tets {
            for (i, j) in TET_EDGES {
                sink.line(point(tet.vertices[i]), point(tet.vertices[j]), EDGE_TET);
            }
        }
        for tet in &asset.volumes {
            for (i, j) in TET_EDGES {
                let (u, v) = (tet.vertices[i], tet.vertices[j]);
                let torn = asset.vert_edges.row(u).iter().any(|&id| {
                    view.is_edge_torn(id as usize)
                        && asset.distances[id as usize].vertices.contains(&v)
                });
                if !torn {
                    sink.line(point(u), point(v), EDGE_TET);
                }
            }
        }
        for i in 0..view.active_particles {
            let p = point(i);
            let (color, anchor) = match view.pins[i] {
                Pin::Fixed(x) => (PARTICLE_PIN_FIXED, Some(relative(orient(x)))),
                Pin::Body(..) => (PARTICLE_PIN_BODY, None),
                Pin::Free => {
                    sink.point(
                        p,
                        3.,
                        if view.sleeping {
                            PARTICLE_SLEEPING
                        } else {
                            PARTICLE_FREE
                        },
                    );
                    continue;
                }
            };
            sink.point(p, 5.0, color);
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                sink.line(p - axis * 0.05, p + axis * 0.05, color);
            }
            if let Some(anchor) = anchor
                && (anchor - p).length_squared() > 1e-10
            {
                sink.line(anchor, p, color);
            }
        }
        if view.skinned_initialized {
            for (k, sk) in asset.skinned.iter().enumerate() {
                let p = point(sk.vertex);
                let target = relative(orient(view.skinned_curr[k]));
                let normal = orient(view.skinned_normals[k]);
                sink.point(target, 4.0, SKINNED_TARGET);
                sink.line(target, p, SKINNED_TETHER);
                if sk.backstop_radius > 0.0
                    && sk.backstop_distance < sk.max_distance
                    && normal.length_squared() > 1e-8
                {
                    let surface = target - normal.normalize_or_zero() * sk.backstop_distance;
                    sink.line(target, surface, SKINNED_BACKSTOP);
                    sink.point(surface, 3.5, SKINNED_BACKSTOP);
                }
            }
        }
    }
}
