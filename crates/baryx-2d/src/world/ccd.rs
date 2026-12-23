//! Continuous dynamic-vs-static collision for compound bullets.
use super::*;
use baryx_geom2d::Capsule2d;

impl World2d {
    pub(super) fn bullet_hit(
        &self,
        idx: usize,
        state: BodyState2d,
        filter: &dyn PureParallelContactFilter,
    ) -> Option<(f32, Vec2)> {
        let body = &self.bodies[idx];
        let delta = state.delta_pos;
        let mut best: Option<(f32, Vec2)> = None;
        let mut cursor = body.first_shape;
        while let Some(moving) = self.shapes.get(cursor as usize) {
            let id = cursor;
            cursor = moving.next_body_shape;
            if !moving.alive || moving.is_sensor {
                continue;
            }
            let start = compose_transform_2d(body.transform, moving.local_transform);
            // A vertex travels at most radius * angle (and at most one diameter
            // from its start). The solver accumulates an upper bound on the angle.
            let mut pad = 0.0;
            if state.angular_travel > 0.0 {
                vertices(&moving.shape, |p| {
                    let arm = moving.local_transform.p + moving.local_transform.q.rotate(p)
                        - body.local_center;
                    pad = max_f32(pad, arm.length() * min_f32(state.angular_travel, 2.0));
                });
            }
            let r = Vec2::splat(pad);
            let bounds = Aabb2::new(moving.aabb.min - r, moving.aabb.max + r);
            let swept = bounds.union(Aabb2::new(bounds.min + delta, bounds.max + delta));
            // Query each subshape directly, so even the broadphase uses its own mask.
            self.static_bvh
                .query_aabb_with(swept, moving.filter, self.config.simd_mode, |other| {
                    let target = &self.shapes[other as usize];
                    if target.is_sensor
                        || !target.aabb.intersects(swept)
                        || self
                            .allowed_pair(ContactKey2d::new(id, other), filter)
                            .is_none()
                    {
                        return;
                    }
                    let end = compose_transform_2d(
                        self.bodies[target.body_id.index as usize].transform,
                        target.local_transform,
                    );
                    if let Shape2d::ChainSegment(chain) = target.shape
                        && end.q.rotate(chain.outward_normal()).dot(delta) >= 0.0
                    {
                        return;
                    }
                    // Initial overlaps belong to the discrete solver. Do not pin separating bullets.
                    if moving.aabb.intersects(target.aabb) {
                        let m = collide_shapes_2d(&moving.shape, start, &target.shape, end, 0.0);
                        if m.point_count > 0 {
                            if delta.dot(m.normal) > 0.0 {
                                best = Some((0.0, -m.normal));
                            }
                            return;
                        }
                    }
                    // A first contact between translating convex cores has a vertex on
                    // at least one side. Sweep in both frames for edge-vs-vertex hits.
                    let mut cast =
                        |a: &Shape2d, ta: Transform2, b: &Shape2d, tb: Transform2, sign: f32| {
                            let inflated = inflate(*b, radius(a) + pad);
                            vertices(a, |p| {
                                let ray = Ray2d {
                                    origin: ta.p + ta.q.rotate(p),
                                    dir: delta * sign,
                                    max_t: best.map_or(1.0, |v| v.0),
                                };
                                if let Some(hit) = raycast_shape_2d(&inflated, tb, ray)
                                    && best.is_none_or(|v| hit.t < v.0)
                                {
                                    best = Some((hit.t, hit.normal * sign));
                                }
                            });
                        };
                    cast(&moving.shape, start, &target.shape, end, 1.0);
                    if !matches!(moving.shape, Shape2d::Circle(_)) {
                        cast(&target.shape, end, &moving.shape, start, -1.0);
                    }
                });
        }
        best
    }
}

fn vertices(shape: &Shape2d, mut visit: impl FnMut(Vec2)) {
    match shape {
        Shape2d::Circle(s) => visit(s.center),
        Shape2d::Box(s) => s.to_polygon().vertices().iter().copied().for_each(visit),
        Shape2d::Polygon(s) => s.vertices().iter().copied().for_each(visit),
        Shape2d::Capsule(s) => {
            visit(s.a);
            visit(s.b);
        }
        Shape2d::Segment(s) => {
            visit(s.a);
            visit(s.b);
        }
        Shape2d::ChainSegment(s) => {
            visit(s.a);
            visit(s.b);
        }
    }
}

fn radius(shape: &Shape2d) -> f32 {
    match shape {
        Shape2d::Circle(s) => s.radius,
        Shape2d::Capsule(s) => s.radius,
        Shape2d::Polygon(s) => s.radius,
        _ => 0.0,
    }
}

fn inflate(shape: Shape2d, r: f32) -> Shape2d {
    if r == 0.0 {
        return shape;
    }
    match shape {
        Shape2d::Circle(mut s) => {
            s.radius += r;
            Shape2d::Circle(s)
        }
        Shape2d::Capsule(mut s) => {
            s.radius += r;
            Shape2d::Capsule(s)
        }
        Shape2d::Polygon(mut s) => {
            s.radius += r;
            Shape2d::Polygon(s)
        }
        Shape2d::Box(s) => {
            let mut p = s.to_polygon();
            p.radius = r;
            Shape2d::Polygon(p)
        }
        Shape2d::Segment(s) => Shape2d::Capsule(Capsule2d {
            a: s.a,
            b: s.b,
            radius: r,
        }),
        Shape2d::ChainSegment(s) => Shape2d::Capsule(Capsule2d {
            a: s.a,
            b: s.b,
            radius: r,
        }),
    }
}
