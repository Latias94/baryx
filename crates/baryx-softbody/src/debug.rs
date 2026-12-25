//! Zero-allocation debug draw helpers for XPBD cloth and volumetric soft bodies.

use crate::SoftBodyController3d;
use baryx_3d::{DVec3, DebugDraw3d, Vec3, WorldPos3};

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
    pub fn debug_draw_relative_to(&self, origin: P, sink: &mut dyn DebugDraw3d) {
        let asset = self.asset();
        let n = asset.particle_count();
        self.shared
            .debug_visit::<P>(n, |frame_origin, sleeping, skinned_init, r| {
                let shift = frame_origin.to_dvec3() - origin.to_dvec3();
                let to_rel = |v: Vec3| -> Vec3 {
                    DVec3::new(
                        shift.x + f64::from(v.x),
                        shift.y + f64::from(v.y),
                        shift.z + f64::from(v.z),
                    )
                    .sub_to_f32(DVec3::ZERO)
                };

                for (i, &[a, b, c]) in asset.faces.iter().enumerate() {
                    if !r.face_torn(i) {
                        sink.triangle(to_rel(r.x(a)), to_rel(r.x(b)), to_rel(r.x(c)), SURFACE);
                    }
                }

                // Structural / distance constraints
                for (i, d) in asset.distances.iter().enumerate() {
                    if r.edge_torn(i) {
                        continue;
                    }
                    let a = to_rel(r.x(d.vertices[0]));
                    let b = to_rel(r.x(d.vertices[1]));
                    sink.line(a, b, EDGE_STRUCTURAL);
                }

                // Dihedral bend edges (hinge edge + opposite-vertex span)
                for (i, b) in asset.bends.iter().enumerate() {
                    if r.bend_torn(i) {
                        continue;
                    }
                    let opp_a = to_rel(r.x(b.vertices[2]));
                    let opp_b = to_rel(r.x(b.vertices[3]));
                    sink.line(opp_a, opp_b, EDGE_BEND);
                }

                // Tetrahedral volume edges (6 edges per tet)
                const TET_EDGES: [(usize, usize); 6] =
                    [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
                for t in &asset.volumes {
                    for (i, j) in TET_EDGES {
                        let (u, v) = (t.vertices[i], t.vertices[j]);
                        if asset.vert_edges.row(u).iter().any(|&id| {
                            r.edge_torn(id as usize)
                                && asset.distances[id as usize].vertices.contains(&v)
                        }) {
                            continue;
                        }
                        let a = to_rel(r.x(t.vertices[i]));
                        let b = to_rel(r.x(t.vertices[j]));
                        sink.line(a, b, EDGE_TET);
                    }
                }

                // Particles & pinned markers
                let free_color = if sleeping {
                    PARTICLE_SLEEPING
                } else {
                    PARTICLE_FREE
                };
                for i in 0..n {
                    let p = to_rel(r.x(i));
                    match r.pin_tag(i) {
                        1 => {
                            sink.point(p, 5.0, PARTICLE_PIN_FIXED);
                            let s = 0.05;
                            sink.line(p - Vec3::X * s, p + Vec3::X * s, PARTICLE_PIN_FIXED);
                            sink.line(p - Vec3::Y * s, p + Vec3::Y * s, PARTICLE_PIN_FIXED);
                            sink.line(p - Vec3::Z * s, p + Vec3::Z * s, PARTICLE_PIN_FIXED);
                            let anchor = to_rel(r.pin_anchor(i));
                            if (anchor - p).length_squared() > 1e-10 {
                                sink.line(anchor, p, PARTICLE_PIN_FIXED);
                            }
                        }
                        2 => {
                            sink.point(p, 5.0, PARTICLE_PIN_BODY);
                            let s = 0.05;
                            sink.line(p - Vec3::X * s, p + Vec3::X * s, PARTICLE_PIN_BODY);
                            sink.line(p - Vec3::Y * s, p + Vec3::Y * s, PARTICLE_PIN_BODY);
                            sink.line(p - Vec3::Z * s, p + Vec3::Z * s, PARTICLE_PIN_BODY);
                        }
                        _ => {
                            sink.point(p, 3.0, free_color);
                        }
                    }
                }

                // Skinned targets & backstop tethers
                if skinned_init {
                    for (k, sk) in asset.skinned.iter().enumerate() {
                        let p = to_rel(r.x(sk.vertex));
                        let target = to_rel(r.skinned_target(k));
                        sink.point(target, 4.0, SKINNED_TARGET);
                        sink.line(target, p, SKINNED_TETHER);
                        if sk.backstop_radius > 0.0 && sk.backstop_distance < sk.max_distance {
                            let normal = r.skinned_normal(k);
                            if normal.length_squared() > 1e-8 {
                                let n_dir = normal.normalize_or_zero();
                                let backstop_surface = target - n_dir * sk.backstop_distance;
                                sink.line(target, backstop_surface, SKINNED_BACKSTOP);
                                sink.point(backstop_surface, 3.5, SKINNED_BACKSTOP);
                            }
                        }
                    }
                }
            });
    }
}
