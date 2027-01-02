//! Continuous sweep sampling and query paths for articulated links.
use super::*;

#[derive(Default)]
pub(super) struct LinkSweep {
    pub(super) parts: usize,
    pub(super) start: DVec3,
    pub(super) last: DVec3,
    pub(super) rotation: Quat,
    pub(super) bounds: Aabb3,
}

pub(in crate::world) struct LinkPath<'a> {
    tree: &'a ArticulationTree,
    motion: &'a ArticulationSweep,
    link: usize,
    parts: usize,
}

impl LinkPath<'_> {
    pub(in crate::world) fn stop(&self) -> Option<f32> {
        self.motion.stop
    }
    pub(in crate::world) fn len(&self) -> usize {
        self.motion.steps().max(1) * self.parts
    }
    pub(in crate::world) fn origin(&self) -> DVec3 {
        self.motion.origin
    }
    // Keep the pivot local until the sweep's query origin is known.
    pub(in crate::world) fn at(&self, time: f32) -> Res<Transform3> {
        self.motion.pivot(self.tree, self.link, time)
    }
}

impl<P: WorldPos3> Trees<P> {
    // Record collider frames before the first push. All samples contribute to
    // the broad phase, including motion around an offset link pivot.
    pub(super) fn sample_sweeps(&mut self, step: Option<u32>) -> Res {
        if !self.any_collidable_links {
            return Ok(());
        }
        if step.is_none() {
            let n = self.shape_ids.high_water_mark();
            rollback::reserve(&mut self.sweeps, n)?;
            self.sweeps.resize_with(n, Default::default);
            rollback::reserve(&mut self.motions, self.entries.len())?;
            if self.entries.len() > self.motions.len() {
                self.motions
                    .resize_with(self.entries.len(), Default::default);
            }
        }
        for (e, motion) in self.entries.iter().zip(&mut self.motions) {
            if e.quarantined
                || step.is_some_and(|s| s >= e.steps)
                || !e.shapes.iter().any(Collider::is_collidable)
            {
                continue;
            }
            motion.record(&e.tree, e.origin.to_dvec3(), step.is_none())?;
            let mut parts = 1;
            for c in e.shapes.iter() {
                if !c.is_collidable() {
                    continue;
                }
                let frame = e.tree.link_world_pose(c.link)?;
                let pivot = e.origin.to_dvec3().offset(frame.p);
                let b = c.desc.shape.compute_aabb(c.desc.local_transform);
                let radius = b.min.abs().max(b.max.abs()).length();
                let error = motion.chord_error(c.link, radius)?;
                let extent = Vec3::splat(radius + error);
                let bounds = |center| Aabb3::from_f64_offset(Aabb3::new(-extent, extent), center);
                let sweep = self.sweeps.get_mut(c.id.index as usize).ok_or(BAD)?;
                if step.is_some() {
                    sweep.bounds = sweep.bounds.union(bounds(pivot)).union(bounds(sweep.last));
                    // Halving a time interval quarters the chord error. Keep
                    // work bounded even for very long chains and tiny fixtures.
                    let size = b.max - b.min;
                    let tolerance = max_f32(1e-6, min_f32(size.x, min_f32(size.y, size.z)) * 0.01);
                    while sweep.parts < 256
                        && error > tolerance * (sweep.parts * sweep.parts) as f32
                    {
                        sweep.parts *= 2;
                    }
                } else {
                    sweep.parts = 1;
                    sweep.start = pivot;
                    sweep.rotation = frame.q;
                    sweep.bounds = bounds(pivot);
                }
                sweep.last = pivot;
                parts = parts.max(sweep.parts);
            }
            if step.is_some_and(|k| k + 1 == e.steps) {
                motion.prepare_grid(&e.tree, parts)?;
            }
        }
        Ok(())
    }

    pub(in crate::world) fn ccd_link_sweeps(
        &self,
        area: Aabb3,
        mut visit: impl FnMut(ArticulationLinkId, ShapeId, &ShapeDesc3d, LinkPath<'_>) -> Res,
    ) -> Res {
        if !self.sampling || !self.any_collidable_links {
            return Ok(());
        }
        for (e, motion) in self.entries.iter().zip(&self.motions) {
            if e.quarantined {
                continue;
            }
            for c in e.shapes.iter() {
                if !c.is_collidable() {
                    continue;
                }
                let sample = self.sweeps.get(c.id.index as usize).ok_or(BAD)?;
                if !sample.bounds.intersects(area) {
                    continue;
                }
                visit(
                    ArticulationLinkId(e.id, c.link),
                    c.id,
                    &c.desc,
                    LinkPath {
                        tree: &e.tree,
                        motion,
                        link: c.link,
                        parts: sample.parts,
                    },
                )?;
            }
        }
        Ok(())
    }

    pub(in crate::world) fn sweep_stop(&self, index: usize) -> Option<f32> {
        self.motions.get(index)?.stop
    }

    pub(in crate::world) fn visit_stopped_shapes(
        &self,
        index: usize,
        pad: f32,
        mut visit: impl FnMut(Aabb3, CollisionFilter),
    ) -> Res {
        let e = &self.entries[index];
        for c in e.shapes.iter().filter(|c| c.is_solid()) {
            visit(e.collider_bounds(c, pad)?, c.desc.filter);
        }
        Ok(())
    }
}
