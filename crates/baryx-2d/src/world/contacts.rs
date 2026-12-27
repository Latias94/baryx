//! 2D broadphase tree rebuild, pair filtering, material mixing, and narrowphase contact updates.

use super::*;

impl World2d {
    pub(super) fn rebuild_broadphase(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.epoch_kind = QueryEpoch2d::Committed;
        let spec_pad = Vec2::splat(max_f32(
            self.config.speculative_distance,
            self.config.linear_slop,
        ));

        self.pairs_dirty |=
            self.static_bvh_dirty || self.sleeping_bvh_dirty || self.awake_bvh_dirty;
        if self.static_bvh_dirty {
            self.static_leaves_scratch.clear();
            for s_idx in 0..self.shapes.len() {
                let s = &mut self.shapes[s_idx];
                if !s.alive {
                    continue;
                }
                let b_idx = s.body_id.index as usize;
                let Some(slot) = self.body_slots.get(b_idx) else {
                    continue;
                };
                if !slot.is_alive()
                    || slot.body_type() != BodyType::Static
                    || self.bodies[b_idx].disabled
                    || self.bodies[b_idx].quarantined
                {
                    continue;
                }
                let w_tf = compose_transform_2d(self.bodies[b_idx].transform, s.local_transform);
                let aabb = s.shape.compute_aabb(w_tf);
                s.aabb = aabb;
                self.static_leaves_scratch.push(Bvh4Leaf2d {
                    bounds: Aabb2::new(aabb.min - spec_pad, aabb.max + spec_pad),
                    leaf_id: s_idx as u32,
                    tie_key: s_idx as u64,
                    filter: s.filter,
                });
            }
            self.static_bvh
                .rebuild_sah_with_scratch(&self.static_leaves_scratch, &mut self.bvh_scratch);
            self.static_bvh_dirty = false;
        }

        if self.sleeping_bvh_dirty {
            self.static_leaves_scratch.clear();
            for (i, b) in self.bodies.iter().enumerate() {
                if !b.awake
                    && !b.disabled
                    && !b.quarantined
                    && self
                        .body_slots
                        .get(i)
                        .is_some_and(|s| s.is_alive() && s.body_type() == BodyType::Dynamic)
                {
                    activity::append_shapes(
                        b,
                        &mut self.shapes,
                        spec_pad,
                        &mut self.static_leaves_scratch,
                    );
                }
            }
            self.sleeping_bvh
                .rebuild_sah_with_scratch(&self.static_leaves_scratch, &mut self.bvh_scratch);
            self.sleeping_bvh_dirty = false;
        }
        if self.awake_bvh_dirty {
            self.awake_leaves_scratch.clear();
            self.removals.invalidate();
            self.active.sort_unstable();
            for &i in &self.active {
                let b = &self.bodies[i];
                if b.awake && !b.quarantined {
                    activity::append_shapes(
                        b,
                        &mut self.shapes,
                        spec_pad + Vec2::splat(self.config.speculative_distance),
                        &mut self.awake_leaves_scratch,
                    );
                }
            }
            self.awake_bvh
                .rebuild_sah_with_scratch(&self.awake_leaves_scratch, &mut self.bvh_scratch);
            self.awake_bvh_dirty = false;
        }
    }

    // Narrowphase and CCD must see the same handles, order, masks, and joint policy.
    pub(super) fn allowed_pair(
        &self,
        key: ContactKey2d,
        filter: &dyn PureParallelContactFilter,
    ) -> Option<(ShapeId, ShapeId)> {
        let sa = &self.shapes[key.shape_a as usize];
        let sb = &self.shapes[key.shape_b as usize];
        let a = sa.body_id;
        let b = sb.body_id;
        let ba = &self.bodies[a.index as usize];
        let bb = &self.bodies[b.index as usize];
        if !sa.alive
            || !sb.alive
            || a == b
            || (!sa.is_sensor
                && !sb.is_sensor
                && self.body_slots.get(a.index as usize)?.body_type() != BodyType::Dynamic
                && self.body_slots.get(b.index as usize)?.body_type() != BodyType::Dynamic)
            || ba.disabled
            || bb.disabled
            || ba.quarantined
            || bb.quarantined
            || self.ignored.contains(a, b)
            || !sa.filter.matches(sb.filter)
        {
            return None;
        }
        if ba.non_colliding_joint_count > 0
            && bb.non_colliding_joint_count > 0
            && self
                .excluded_joints
                .binary_search(&(a.index.min(b.index), a.index.max(b.index)))
                .is_ok()
        {
            return None;
        }
        let sid_a = ShapeId::from_raw(key.shape_a, self.shape_ids.generation_of(key.shape_a)?);
        let sid_b = ShapeId::from_raw(key.shape_b, self.shape_ids.generation_of(key.shape_b)?);
        filter
            .should_collide(
                sid_a,
                a,
                *self.body_user_data.get(a.index as usize)?,
                sid_b,
                b,
                *self.body_user_data.get(b.index as usize)?,
            )
            .then_some((sid_a, sid_b))
    }

    pub(super) fn mix_contact_material(
        &self,
        a: &ShapeRecord2d,
        b: &ShapeRecord2d,
    ) -> SolverContact2d {
        use baryx_core::CoefficientCombineRule;
        let friction = if let Some(cb) = &self.friction_combiner {
            let raw = (cb.0)(
                a.friction,
                u32::from(a.material),
                b.friction,
                u32::from(b.material),
            );
            if raw.is_finite() {
                flush_subnormal_f32(max_f32(raw, 0.0))
            } else {
                0.0
            }
        } else if a.friction_combine_rule == CoefficientCombineRule::DEFAULT_FRICTION
            && b.friction_combine_rule == CoefficientCombineRule::DEFAULT_FRICTION
        {
            let raw = ContactRecord2d::mix_friction(a.friction, b.friction);
            if raw.is_finite() {
                raw
            } else if raw.is_sign_positive() {
                f32::MAX
            } else {
                0.0
            }
        } else {
            let raw = CoefficientCombineRule::resolve_friction(
                a.friction_combine_rule,
                b.friction_combine_rule,
            )
            .combine(a.friction, b.friction);
            if raw.is_finite() {
                raw
            } else if raw.is_sign_positive() {
                f32::MAX
            } else {
                0.0
            }
        };
        let restitution = if let Some(cb) = &self.restitution_combiner {
            let raw = (cb.0)(
                a.restitution,
                u32::from(a.material),
                b.restitution,
                u32::from(b.material),
            );
            if raw.is_finite() {
                flush_subnormal_f32(baryx_foundation::math::clamp_f32(raw, 0.0, 1.0))
            } else {
                0.0
            }
        } else if a.restitution_combine_rule == CoefficientCombineRule::DEFAULT_RESTITUTION
            && b.restitution_combine_rule == CoefficientCombineRule::DEFAULT_RESTITUTION
        {
            ContactRecord2d::mix_restitution(a.restitution, b.restitution)
        } else {
            CoefficientCombineRule::resolve_restitution(
                a.restitution_combine_rule,
                b.restitution_combine_rule,
            )
            .combine(a.restitution, b.restitution)
        };
        SolverContact2d {
            friction,
            restitution,
            tangent_velocity: baryx_foundation::math::clamp_f32(
                a.tangent_speed + b.tangent_speed,
                -f32::MAX,
                f32::MAX,
            ),
            enabled: true,
            latch_state: 0,
        }
    }

    #[inline]
    pub(super) fn contact_for_pair(
        &self,
        key: ContactKey2d,
        prev_rec: Option<&ContactRecord2d>,
        filter: &dyn PureParallelContactFilter,
        passage: &mut Option<(BodyId, ShapeId, ShapeId)>,
    ) -> Option<ContactRecord2d> {
        let sa = &self.shapes[key.shape_a as usize];
        let sb = &self.shapes[key.shape_b as usize];
        if sa.is_sensor && sb.is_sensor {
            return None;
        }
        let (sid_a, sid_b) = self.allowed_pair(key, filter)?;
        let ba_idx = sa.body_id.index as usize;
        let bb_idx = sb.body_id.index as usize;
        let tf_a = compose_transform_2d(self.bodies[ba_idx].transform, sa.local_transform);
        let tf_b = compose_transform_2d(self.bodies[bb_idx].transform, sb.local_transform);
        let is_sensor = sa.is_sensor || sb.is_sensor;
        let sensor_is_b = !sa.is_sensor && sb.is_sensor;
        let spec = if is_sensor {
            0.0
        } else {
            max_f32(self.config.speculative_distance, self.config.linear_slop)
        };
        if !is_sensor && (sa.one_way.is_some() || sb.one_way.is_some()) {
            let (surface, id, ts, moving, tm) = if sa.one_way.is_some() {
                (sa, sid_a, tf_a, sb, tf_b)
            } else {
                (sb, sid_b, tf_b, sa, tf_a)
            };
            if hooks::passing(&self.passages, moving.body_id, id) {
                return None;
            }
            if let Some(policy) = surface.one_way
                && hooks::behind(surface, ts, moving, tm, policy, &self.bodies)
            {
                let body = moving.body_id;
                if collide_shapes_2d(&moving.shape, tm, &hooks::two_sided(&surface.shape), ts, 0.)
                    .point_count
                    != 0
                {
                    *passage = Some((body, id, if id == sid_a { sid_b } else { sid_a }));
                }
                return None;
            }
        }
        let mut manifold = boxes::collide(&sa.shape, tf_a, &sb.shape, tf_b, spec);
        if manifold.point_count == 0 {
            return None;
        }
        if !is_sensor && self.static_bvh.leaf_count() > 1 {
            let (moving, tm, tile, ts, m) = if self.body_type(sa.body_id) == Some(BodyType::Static)
            {
                (key.shape_b, tf_b, key.shape_a, tf_a, manifold.flip())
            } else {
                (key.shape_a, tf_a, key.shape_b, tf_b, manifold)
            };
            if (0..m.points().len()).all(|k| {
                baryx_geom2d::ShapeCastHit2d::from_manifold(&m, k, tm, ts, 0)
                    .is_some_and(|edge| self.hidden_edge(moving, tm, tile, edge, filter))
            }) {
                return None;
            }
        }
        // Lift contact anchors from shape-local into body-local coordinates so 1:N compound
        // and offset shapes compute exact solver lever arms (`r = q * (anchor_body - local_center)`).
        // Most box fixtures are centered and unrotated. Adding the zero
        // translation still canonicalizes signed zeros as in the full lift.
        let identity = |tf: Transform2| {
            tf.q == Rot2::IDENTITY && tf.p.x.to_bits() == 0 && tf.p.y.to_bits() == 0
        };
        if identity(sa.local_transform) && identity(sb.local_transform) {
            for pt in manifold.points_mut() {
                pt.local_anchor_a = Vec2::ZERO + pt.local_anchor_a;
                pt.local_anchor_b = Vec2::ZERO + pt.local_anchor_b;
            }
        } else {
            for pt in manifold.points_mut() {
                pt.local_anchor_a =
                    sa.local_transform.p + sa.local_transform.q.rotate(pt.local_anchor_a);
                pt.local_anchor_b =
                    sb.local_transform.p + sb.local_transform.q.rotate(pt.local_anchor_b);
            }
        }
        if let Some(prev) = prev_rec
            && !self.bodies[ba_idx].teleported
            && !self.bodies[bb_idx].teleported
        {
            manifold.match_warm_start(&prev.manifold);
        }

        let min_sep = manifold
            .points()
            .iter()
            .map(|p| p.separation)
            .fold(f32::INFINITY, min_f32);
        let touching = min_sep
            <= if is_sensor {
                0.0
            } else {
                self.config.linear_slop
            };
        let was_touching = prev_rec.is_some_and(|p| p.touching);

        if !is_sensor || touching {
            let mixed = self.mix_contact_material(sa, sb);
            return Some(ContactRecord2d {
                last_h: prev_rec.map_or(0.0, |c| c.last_h),
                retired: false,
                key,
                shape_a: sid_a,
                shape_b: sid_b,
                body_a: sa.body_id,
                body_b: sb.body_id,
                manifold,
                friction: mixed.friction,
                restitution: mixed.restitution,
                rolling_resistance: ContactRecord2d::mix_rolling(
                    sa.rolling_resistance,
                    sb.rolling_resistance,
                ),
                tangent_speed: mixed.tangent_velocity,
                has_manifold: true,
                touching,
                was_touching,
                is_sensor,
                sensor_is_b,
                enable_hit_events: sa.enable_hit_events || sb.enable_hit_events,
                max_approach_speed: 0.0,
                total_normal_impulse: 0.0,
            });
        }
        None
    }

    pub(super) fn update_contacts_narrowphase(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
    ) -> Result<(), PhysicsError> {
        // The merge is linear and canonical. Independent geometry can then be
        // distributed in contiguous ranges. One-way latches require key order.
        let distribute = self.one_way_count == 0
            && self.active.len() >= PARALLEL_WORLD_BODIES
            && self.candidate_pairs.len() >= 512;
        if !distribute {
            self.next_contacts.clear();
        }
        self.previous_indices.clear();
        let mut old = 0;
        for i in 0..self.candidate_pairs.len() {
            let (a, b) = self.candidate_pairs[i];
            let key = ContactKey2d::new(a, b);
            while old < self.contacts.len() && self.contacts[old].key < key {
                old += 1;
            }
            let previous = if old < self.contacts.len() && self.contacts[old].key == key {
                old
            } else {
                usize::MAX
            };
            if distribute {
                self.previous_indices.push(previous);
            } else {
                let mut passage = None;
                if let Some(c) =
                    self.contact_for_pair(key, self.contacts.get(previous), filter, &mut passage)
                {
                    self.next_contacts.push(c);
                }
                if let Some((body, surface, trigger)) = passage {
                    self.latch(body, surface, Some(trigger));
                }
            }
        }
        if distribute {
            let mut pairs = core::mem::take(&mut self.candidate_pairs);
            let mut previous = core::mem::take(&mut self.previous_indices);
            let mut results = core::mem::take(&mut self.next_contacts);
            results.resize_with(pairs.len(), ContactRecord2d::default);
            let status = baryx_core::disjoint::for_each_dense_range(
                &mut pairs,
                &mut previous,
                &mut results,
                scheduler,
                |keys, indices, out| {
                    for ((&(a, b), &index), slot) in keys.iter().zip(indices.iter()).zip(out) {
                        if let Some(c) = self.contact_for_pair(
                            ContactKey2d::new(a, b),
                            self.contacts.get(index),
                            filter,
                            &mut None,
                        ) {
                            *slot = c;
                        } else {
                            slot.has_manifold = false;
                        }
                    }
                },
            );
            self.candidate_pairs = pairs;
            self.previous_indices = previous;
            self.next_contacts = results;
            status?;
            self.next_contacts.retain(|c| c.has_manifold);
        }

        // A later fixture in the same compound can establish a passage. Apply
        // that decision to earlier pairs as well, independent of shape order.
        if !self.passages.is_empty() {
            let passages = &self.passages;
            self.next_contacts.retain(|c| {
                c.is_sensor
                    || !(hooks::passing(passages, c.body_a, c.shape_b)
                        || hooks::passing(passages, c.body_b, c.shape_a))
            });
        }
        core::mem::swap(&mut self.contacts, &mut self.next_contacts);
        Ok(())
    }
}
