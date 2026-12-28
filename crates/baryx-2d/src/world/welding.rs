//! Local seam tests shared by discrete manifolds and continuous casts.
use super::*;
use baryx_geom2d::{InternalEdgeRemovingCollector2d, ShapeCastHit2d, ShapeCastStatus2d};

const EPS: f32 = 1.0e-4;

// Enumerate straight boundary spans in world space. Rounded polygon cores
// are offset to the actual face plane. No adjacency table or per-pair allocation.
fn spans(shape: &Shape2d, tf: Transform2, mut visit: impl FnMut(Vec2, Vec2, Vec2) -> bool) -> bool {
    let world = |v| tf.p + tf.q.rotate(v);
    let rect;
    let p = match shape.primitive() {
        Shape2d::Box(b) => {
            rect = b.to_polygon();
            &rect
        }
        Shape2d::Polygon(p) => p,
        Shape2d::ChainSegment(c) => {
            return visit(world(c.a), world(c.b), tf.q.rotate(c.outward_normal()));
        }
        Shape2d::Segment(c) => {
            let d = c.b - c.a;
            let n = tf.q.rotate(Vec2::new(-d.y, d.x).normalize_or_zero());
            let (a, b) = (world(c.a), world(c.b));
            return visit(a, b, n) || visit(a, b, -n);
        }
        _ => return false,
    };
    let v = p.vertices();
    p.normals().iter().enumerate().any(|(i, n)| {
        let offset = *n * p.radius;
        visit(
            world(v[i] + offset),
            world(v[(i + 1) % v.len()] + offset),
            tf.q.rotate(*n),
        )
    })
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    // Query only the seam endpoint. A flush neighbor must supply a real
    // support at the moving pose, even for a late hit many tiles into a cast.
    pub(super) fn hidden_edge(
        &self,
        moving: u32,
        pose: Transform2,
        target: u32,
        mut edge: ShapeCastHit2d,
        filter: &dyn PureParallelContactFilter,
    ) -> bool {
        let tile = &self.shapes[target as usize];
        if tile.one_way.is_some()
            || edge.status == ShapeCastStatus2d::IterationCap
            || self.body_type(tile.body_id) != Some(BodyType::Static)
        {
            return false;
        }
        let query = &self.shapes[moving as usize];
        let tf = compose_transform_2d(
            self.bodies[tile.body_id.index as usize].transform,
            tile.local_transform,
        );
        let slop = max_f32(EPS, self.config.linear_slop);
        let pad = Vec2::splat(EPS);
        edge.fraction = 0.; // Both samples use the same instantaneous pose.
        edge.target_id = target as u64;
        spans(&tile.shape, tf, |a, b, tile_normal| {
            let (end, far) = if (edge.witness_target - a).length_squared() <= slop * slop {
                (a, b)
            } else if (edge.witness_target - b).length_squared() <= slop * slop {
                (b, a)
            } else {
                return false;
            };
            let tangent = (far - end).normalize_or_zero();
            if edge.contact_normal.dot(tangent) >= -1.0e-6 {
                return false;
            }
            let mut hidden = false;
            self.static_bvh.committed().query_aabb_with(
                Aabb2::new(end - pad, end + pad),
                query.filter,
                self.config.simd_mode,
                |other| {
                    if hidden || other == target {
                        return;
                    }
                    let support = &self.shapes[other as usize];
                    if support.is_sensor
                        || support.one_way.is_some()
                        || support.material != tile.material
                        || support.filter.memberships != tile.filter.memberships
                    {
                        return;
                    }
                    let ts = compose_transform_2d(
                        self.bodies[support.body_id.index as usize].transform,
                        support.local_transform,
                    );
                    let extends = |p: Vec2, q: Vec2| {
                        (p - end).length_squared() <= EPS * EPS
                            && (q - end).dot(tangent) < 0.
                            && abs_f32((q - end).perp_dot(tangent)) <= EPS
                    };
                    if !spans(&support.shape, ts, |p, q, normal| {
                        tile_normal.dot(normal) > 1. - EPS && (extends(p, q) || extends(q, p))
                    }) || self
                        .allowed_pair(ContactKey2d::new(moving, other), filter)
                        .is_none()
                    {
                        return;
                    }
                    let patch = boxes::collide(&query.shape, pose, &support.shape, ts, slop);
                    if abs_f32(patch.normal.dot(tangent)) > EPS {
                        return;
                    }
                    for k in 0..patch.points().len() {
                        let Some(mut face) = ShapeCastHit2d::from_manifold(&patch, k, pose, ts, 0)
                        else {
                            continue;
                        };
                        face.target_id = other as u64;
                        if tile_normal.dot(face.surface_normal) <= 1. - EPS
                            || abs_f32((face.witness_target - end).dot(face.surface_normal)) > EPS
                            || query::aabb_support_dot(tile.aabb, face.surface_normal)
                                > end.dot(face.surface_normal) + 2e-4
                        {
                            continue;
                        }
                        // The collector handles oblique vertex normals. A box can
                        // also present its exactly perpendicular buried side.
                        let radius =
                            self.bodies[query.body_id.index as usize].max_extent * 2. + slop;
                        if InternalEdgeRemovingCollector2d::hides(face, edge, radius, true)
                            || abs_f32(face.surface_normal.dot(edge.contact_normal)) <= EPS
                        {
                            hidden = true;
                            break;
                        }
                    }
                },
            );
            hidden
        })
    }
}
