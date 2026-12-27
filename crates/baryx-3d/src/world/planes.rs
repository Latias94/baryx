//! Infinite shapes live outside the finite proxy trees. Resolve the current
//! static pose on demand so rebasing never rounds a cached plane offset.
use super::*;

// Express a static plane in the query frame. The large translation and
// local offset cancel before any conversion to the solver's precision.
pub(super) fn relative<P: WorldPos3>(
    body: &BodySim3d<P>,
    desc: &ShapeDesc3d,
    origin: DVec3,
) -> Option<Shape3d> {
    let Shape3d::HalfSpace(h) = *desc.shape.baked() else {
        return None;
    };
    let normal = (body.rotation * desc.local_transform.q)
        .rotate(h.normal)
        .normalize_or_zero();
    let gap = (origin - query::instance(body, desc)).dot(normal.to_dvec3()) - h.offset as f64;
    Some(Shape3d::HalfSpace(HalfSpace3d {
        normal,
        offset: flush_subnormal_f32(-gap as f32),
    }))
}

pub(super) fn intersects<P: WorldPos3>(
    body: &BodySim3d<P>,
    desc: &ShapeDesc3d,
    area: Aabb3,
    margin: f32,
) -> bool {
    let Shape3d::HalfSpace(h) = *desc.shape.baked() else {
        return false;
    };
    let normal = (body.rotation * desc.local_transform.q)
        .rotate(h.normal)
        .normalize_or_zero();
    let corner = Vec3::new(
        if normal.x < 0. {
            area.max.x
        } else {
            area.min.x
        },
        if normal.y < 0. {
            area.max.y
        } else {
            area.min.y
        },
        if normal.z < 0. {
            area.max.z
        } else {
            area.min.z
        },
    );
    (corner.to_dvec3() - query::instance(body, desc)).dot(normal.to_dvec3())
        <= h.offset as f64 + margin as f64
}
impl<P: WorldPos3> State<P> {
    pub(super) fn register_plane(&mut self, id: ShapeId, enabled: bool) {
        match (self.ids.planes.binary_search(&id), enabled) {
            (Ok(i), false) => {
                Arc::make_mut(&mut self.ids).planes.remove(i);
            }
            (Err(i), true) => Arc::make_mut(&mut self.ids).planes.insert(i, id),
            _ => {}
        }
    }
    pub(super) fn plane_pairs(
        &self,
        body: &BodySim3d<P>,
        out: &mut Vec<PairKey>,
        limit: usize,
    ) -> Res {
        let dynamic = self.slot(body.id)?.body_type() == BodyType::Dynamic;
        let mut cursor = body.head;
        while let Some(id) = cursor {
            let sh = self.shape(id)?;
            cursor = sh.next;
            if sh.data().shape.is_empty() {
                continue;
            }
            let bounds = self.bounds(sh);
            for &pid in &self.ids.planes {
                let plane = self.shape(pid)?;
                if (dynamic || sh.data().is_sensor || plane.data().is_sensor)
                    && sh.data().filter.matches(plane.data().filter)
                    && intersects(
                        self.sim(self.slot(plane.owner)?),
                        plane.data(),
                        bounds,
                        self.config.speculative_distance * 0.5,
                    )
                {
                    if out.len() >= limit {
                        return Err(PhysicsError::CapacityExceeded);
                    }
                    out.push(PairKey::new(id.index, pid.index));
                }
            }
        }
        Ok(())
    }
}
impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn collect_plane(&mut self, body: BodySim3d<P>, desc: &ShapeDesc3d) {
        #[cfg(feature = "articulation")]
        self.s.trees.collect_wakes(
            &mut self.broad.wakes.trees,
            desc.filter,
            self.s.config.speculative_distance,
            |area| intersects(&body, desc, area, self.s.config.speculative_distance * 0.5),
        );
        for slab in self.s.sets.sleeping_directory().iter().flatten() {
            for b in &slab.bodies {
                let mut cursor = b.head;
                while let Some(id) = cursor {
                    let sh = self.s.by_index(id.index);
                    cursor = sh.next;
                    if sh.data().shape.is_empty() {
                        continue;
                    }
                    if sh.data().filter.matches(desc.filter)
                        && intersects(
                            &body,
                            desc,
                            self.s.bounds(sh),
                            self.s.config.speculative_distance * 0.5,
                        )
                    {
                        self.broad.wakes.bodies.push(b.id);
                        break;
                    }
                }
            }
        }
    }
}
