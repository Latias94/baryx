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
    /// Callbacks may query this controller. Concurrent world restores can be observed
    /// between batches of primitives.
    pub fn debug_draw_relative_to(&self, origin: P, sink: &mut dyn DebugDraw3d) {
        let asset = self.asset();
        let base_n = asset.particle_count();
        let active_n = self.shared.active_particle_count();
        let active_edges = self.shared.active_edge_count();
        self.shared.debug_batches(
            origin,
            base_n,
            asset.faces.len(),
            |r, i| (!r.face_torn(i)).then(|| r.face(i).map(|v| r.x(v))),
            |[a, b, c]| sink.triangle(a, b, c, SURFACE),
        );
        self.shared.debug_batches(
            origin,
            base_n,
            active_edges,
            |r, i| (i < r.active_edges && !r.edge_disabled(i)).then(|| r.edge(i).map(|v| r.x(v))),
            |[a, b]| sink.line(a, b, EDGE_STRUCTURAL),
        );
        self.shared.debug_batches(
            origin,
            base_n,
            asset.bends.len(),
            |r, i| {
                (!r.bend_torn(i)).then(|| {
                    let [_, _, a, b] = r.bend(i);
                    (r.x(a), r.x(b))
                })
            },
            |(a, b)| sink.line(a, b, EDGE_BEND),
        );

        self.shared.debug_batches(
            origin,
            base_n,
            asset.rods.len(),
            |r, i| Some(asset.rods[i].vertices.map(|v| r.x(v))),
            |[a, b]| sink.line(a, b, EDGE_STRUCTURAL),
        );

        const TET_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        self.shared.debug_batches(
            origin,
            base_n,
            asset.neo_hookean_tets.len() * TET_EDGES.len(),
            |r, edge| {
                let t = &asset.neo_hookean_tets[edge / TET_EDGES.len()];
                let (i, j) = TET_EDGES[edge % TET_EDGES.len()];
                Some((r.x(t.vertices[i]), r.x(t.vertices[j])))
            },
            |(a, b)| sink.line(a, b, EDGE_TET),
        );
        self.shared.debug_batches(
            origin,
            base_n,
            asset.volumes.len() * TET_EDGES.len(),
            |r, edge| {
                let t = &asset.volumes[edge / TET_EDGES.len()];
                let (i, j) = TET_EDGES[edge % TET_EDGES.len()];
                let (u, v) = (t.vertices[i], t.vertices[j]);
                let torn = asset.vert_edges.row(u).iter().any(|&id| {
                    r.edge_disabled(id as usize)
                        && asset.distances[id as usize].vertices.contains(&v)
                });
                (!torn).then(|| (r.x(u), r.x(v)))
            },
            |(a, b)| sink.line(a, b, EDGE_TET),
        );

        self.shared.debug_batches(
            origin,
            base_n,
            active_n,
            |r, i| {
                if i >= r.active_particles {
                    return None;
                }
                let tag = r.pin_tag(i);
                Some((r.x(i), tag, (tag == 1).then(|| r.pin_anchor(i)), r.sleeping))
            },
            |(p, tag, anchor, sleeping)| {
                let color = match tag {
                    1 => PARTICLE_PIN_FIXED,
                    2 => PARTICLE_PIN_BODY,
                    _ => {
                        sink.point(
                            p,
                            3.0,
                            if sleeping {
                                PARTICLE_SLEEPING
                            } else {
                                PARTICLE_FREE
                            },
                        );
                        return;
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
            },
        );

        self.shared.debug_batches(
            origin,
            base_n,
            asset.skinned.len(),
            |r, k| {
                r.skinned_init.then(|| {
                    let sk = &asset.skinned[k];
                    (k, r.x(sk.vertex), r.skinned_target(k), r.skinned_normal(k))
                })
            },
            |(k, p, target, normal)| {
                let sk = &asset.skinned[k];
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
            },
        );
    }
}
