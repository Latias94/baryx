//! Publish final poses and sleep state for articulated trees.
use super::*;

impl<P: WorldPos3> Trees<P> {
    // Absorb large floating-base root displacements (> 16 m) into high-precision `entry.origin`
    // and evaluate per-tree sleep state once per tick.
    pub(in crate::world) fn finish_tick(
        &mut self,
        dt: f32,
        cfg: SolverConfig,
        gravity: Vec3,
        events: &mut StepEvents,
        states: &mut [BodyState3d],
    ) -> Res {
        let first_failure = events.quarantined.len();
        let pad = cfg.speculative_distance;
        let lin_sq = cfg.sleep_linear_threshold * cfg.sleep_linear_threshold;
        let ang_sq = cfg.sleep_angular_threshold * cfg.sleep_angular_threshold;
        self.transaction.restored.clear();
        self.finish_origins.clear();
        self.finish_origins
            .extend(self.entries.iter().map(|e| e.origin));
        let pre_dirty = self.links_dirty;
        if pre_dirty {
            self.link_leaves.clear();
            self.link_indices.resize(self.shape_owners.len(), (0, 0));
        }
        for (tree, e) in self.entries.iter_mut().enumerate() {
            if pre_dirty {
                for (j, c) in e.shapes.iter().enumerate() {
                    self.link_indices[c.id.index as usize] = (tree, j);
                }
            }
            if e.sleeping || e.quarantined || self.transaction.blocked(tree) {
                if pre_dirty && !e.shapes.is_empty() {
                    Entry::bounds_and_leaves(
                        &e.tree,
                        &e.shapes,
                        e.origin,
                        0.,
                        Some(&mut self.link_leaves),
                    )?;
                }
                continue;
            }
            let leaf_start = self.link_leaves.len();
            let validated_bounds = Entry::bounds_and_leaves(
                &e.tree,
                &e.shapes,
                e.origin,
                pad,
                pre_dirty.then_some(&mut self.link_leaves),
            );
            if let Err(error) = validated_bounds {
                if pre_dirty {
                    self.link_leaves.truncate(leaf_start);
                }
                if !numerical_tree_error(error) {
                    return Err(error);
                }
                e.quarantine(events);
                continue;
            }
            let old_origin = e.origin;
            if e.tree.is_floating() {
                let root_p = e.tree.link_world_pose(0)?.p;
                if root_p.length_squared() > 16.0 * 16.0 {
                    let new_origin = e.origin.add_f32(root_p);
                    if !valid_pos(new_origin) {
                        e.quarantine(events);
                        continue;
                    }
                    let actual = new_origin.sub_to_f32(e.origin);
                    if actual != Vec3::ZERO {
                        if let Err(error) = e.tree.shift_world_origin(actual) {
                            if !numerical_tree_error(error) {
                                return Err(error);
                            }
                            e.quarantine(events);
                            continue;
                        }
                        e.origin = new_origin;
                        self.links_dirty |= !e.shapes.is_empty();
                    }
                }
            }
            let bounds = if e.origin == old_origin {
                validated_bounds
            } else {
                if pre_dirty {
                    self.link_leaves.truncate(leaf_start);
                }
                Entry::bounds_and_leaves(
                    &e.tree,
                    &e.shapes,
                    e.origin,
                    pad,
                    pre_dirty.then_some(&mut self.link_leaves),
                )
            };
            match bounds {
                Ok(bounds) => e.cached_aabb = bounds,
                Err(error) if numerical_tree_error(error) => {
                    if pre_dirty {
                        self.link_leaves.truncate(leaf_start);
                    }
                    e.origin = old_origin;
                    e.quarantine(events);
                    continue;
                }
                Err(error) => return Err(error),
            }
        }
        // Bounds validation and origin rebasing can still reject the last substep.
        for failure in &events.quarantined[first_failure..] {
            let id = failure.body_id;
            let tree = self.index(ArticulationId(id.index, !id.generation))?;
            self.transaction
                .rollback(tree, &mut self.entries, states, &mut self.late);
        }
        if events.quarantined.len() != first_failure {
            events.contacts.retain(|e| {
                !matches!(e.kind, ContactEventKind::Hit { .. })
                    || !self.failed_pair([e.body_a, e.body_b])
            });
        }
        if events.quarantined.len() != first_failure {
            self.store_loops(cfg);
        }
        self.transaction.rigid.fill(None);
        // Healthy peers may have rebased before a later tree failed.
        for (tree, e) in self.entries.iter_mut().enumerate() {
            if self.transaction.blocked(tree) && events.quarantined.len() != first_failure {
                e.origin = self.finish_origins[tree];
                self.links_dirty |= !e.shapes.is_empty();
            }
            if e.quarantined || self.transaction.blocked(tree) {
                e.refresh_aabb(pad)?;
                continue;
            }
            if e.sleeping {
                continue;
            }
            if cfg.enable_sleeping
                && !self.keep_awake.get(tree).copied().unwrap_or(false)
                && e.tree.can_sleep(lin_sq, ang_sq)
                && (!e.tree.is_floating() || gravity == Vec3::ZERO || e.supported)
            {
                e.sleep_time = flush_subnormal_f32(e.sleep_time + dt);
                if e.sleep_time >= cfg.sleep_time_threshold
                    && !self.loops.contains_active_tree(e.id)
                {
                    e.sleeping = true;
                    e.tree.zero_velocities();
                }
            } else {
                e.sleep_time = 0.;
            }
        }
        if self.links_dirty {
            if pre_dirty && events.quarantined.len() == first_failure {
                self.publish_link_bvh()?;
            } else {
                self.rebuild_links()?;
            }
        }
        Ok(())
    }
}
