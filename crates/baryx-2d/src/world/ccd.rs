//! Convex compound sweeps and passage detection share the shape query kernel.
use super::*;
use baryx_foundation::math::atan2;
use baryx_geom2d::{ShapeCastStatus2d, cast_shape_about_2d, cmp_cast_hit_2d};
impl World2d {
    pub(super) fn bullet_hit(
        &mut self,
        idx: usize,
        state: BodyState2d,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
        bullet: bool,
        kinematic_pad: Vec2,
    ) -> Option<(f32, Vec2, BodyState2d)> {
        let body = self.bodies[idx];
        let delta = state.delta_pos;
        let angle = if state.angular_travel > core::f32::consts::PI {
            state.angular_travel.copysign(state.ang_vel)
        } else {
            atan2(state.delta_rot.sin, state.delta_rot.cos)
        };
        let mut best = None;
        let mut target_motion = BodyState2d::default();
        let mut cursor = body.first_shape;
        let mut pending = core::mem::take(&mut self.passage_scratch);
        pending.clear();
        while let Some(moving) = self.shapes.get(cursor as usize) {
            let id = cursor;
            cursor = moving.next_body_shape;
            if !moving.alive || moving.is_sensor {
                continue;
            }
            let start = compose_transform_2d(body.transform, moving.local_transform);
            let arm = moving
                .local_transform
                .q
                .inv_rotate(moving.local_transform.p - body.local_center);
            let pivot = Transform2 {
                p: body.world_center,
                q: start.q,
            };
            let b = moving.aabb;
            let r = Vec2::splat(
                ((b.max - body.world_center).abs() + (b.min - body.world_center).abs()).length()
                    * min_f32(2., state.angular_travel),
            );
            let bounds = Aabb2::new(b.min - r, b.max + r);
            let swept = bounds.union(Aabb2::new(bounds.min + delta, bounds.max + delta));
            let mut visit = |other: u32| {
                let target = &self.shapes[other as usize];
                let ti = target.body_id.index as usize;
                if target.is_sensor
                    || (!bullet && target.one_way.is_none())
                    || self
                        .body_slots
                        .get(ti)
                        .is_none_or(|s| s.body_type() == BodyType::Dynamic)
                {
                    return;
                }
                let key = ContactKey2d::new(id, other);
                let Some((a, b)) = self.allowed_pair(key, filter) else {
                    return;
                };
                let surface = if other == key.shape_a { a } else { b };
                let end = compose_transform_2d(self.bodies[ti].transform, target.local_transform);
                if let Some(p) = target.one_way {
                    if hooks::passing(&self.passages, moving.body_id, surface) {
                        return;
                    }
                    if hooks::behind(target, end, moving, start, p) {
                        pending.push((moving.body_id, surface));
                        return;
                    }
                }
                if hooks.is_some() && self.disabled_pairs.binary_search(&key).is_ok() {
                    return;
                }
                let enc = self.solver_scratch.body_to_encoded[ti];
                let motion = self.solver_scratch.readonly_states[decode_state_index(enc)];
                let relative = delta - motion.delta_pos;
                // Persist ordinary resting contacts through the discrete solver.
                if !bullet
                    && moving.aabb.intersects(target.aabb)
                    && collide_shapes_2d(&moving.shape, start, &target.shape, end, 0.).point_count
                        > 0
                {
                    return;
                }
                let Some(mut hit) = cast_shape_about_2d(
                    &moving.shape,
                    pivot,
                    arm,
                    relative,
                    angle,
                    &target.shape,
                    end,
                    1.,
                    64,
                    self.config.simd_mode,
                ) else {
                    return;
                };
                if matches!(
                    hit.status,
                    ShapeCastStatus2d::Separating | ShapeCastStatus2d::ZeroMotion
                ) {
                    return;
                }
                let n = hit.contact_normal;
                if hit.fraction == 0.
                    && relative.dot(n) + angle * (hit.witness_query - body.world_center).perp_dot(n)
                        >= 0.
                {
                    return;
                }
                if let Some(h) = hooks {
                    let sa = &self.shapes[a.index as usize];
                    let sb = &self.shapes[b.index as usize];
                    let mut out = SolverContact2d::mixed(sa, sb);
                    h.modify_solver_contacts(
                        ContactContext2d {
                            a: (a, sa.body_id),
                            b: (b, sb.body_id),
                            normal: if a == surface { n } else { -n },
                            continuous: true,
                        },
                        &mut out,
                    );
                    if !out.enabled {
                        return;
                    }
                }
                hit.target_id = surface.raw();
                if best
                    .as_ref()
                    .is_none_or(|old| cmp_cast_hit_2d(&hit, old).is_lt())
                {
                    target_motion = motion;
                    best = Some(hit)
                }
            };
            self.static_bvh.query_aabb_with(
                swept,
                moving.filter,
                self.config.simd_mode,
                &mut visit,
            );
            self.dynamic_bvh.query_aabb_with(
                Aabb2::new(swept.min - kinematic_pad, swept.max + kinematic_pad),
                moving.filter,
                self.config.simd_mode,
                visit,
            );
        }
        for &(body, surface) in &pending {
            self.latch(body, surface, false)
        }
        self.passage_scratch = pending;
        best.map(|h| (h.fraction, h.contact_normal, target_motion))
    }
}
