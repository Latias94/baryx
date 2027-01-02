//! Tick-wide conservative link envelopes for rigid island ownership.
use super::*;
use crate::body::MAX_LINEAR_SPEED_3D;

impl<P: WorldPos3> Trees<P> {
    pub(in crate::world) fn coupled_bodies(&self) -> impl Iterator<Item = BodyId> + '_ {
        self.rows
            .iter()
            .flat_map(|row| {
                row.ends.iter().filter_map(|end| match *end {
                    End::Body { id, .. } => Some(id),
                    _ => None,
                })
            })
            .chain(self.loops.bodies())
    }

    pub(in crate::world) fn solver_envelopes(
        &self,
        pad: f32,
        reach: &mut Vec<f32>,
        out: &mut Vec<Aabb3>,
    ) -> Res {
        out.clear();
        reserve(out, self.entries.len())?;
        for e in &self.entries {
            if e.sleeping || e.quarantined || !e.shapes.iter().any(Collider::is_collidable) {
                continue;
            }
            // translate_com and each prismatic advance independently bound
            // travel by MAX_LINEAR_SPEED_3D * h, including solver impulses,
            // drives and adaptive splits. A rounded addition to a large f32
            // pivot can move by up to twice the requested increment.
            let travel = 2.01 * MAX_LINEAR_SPEED_3D * self.dt;
            let model = &e.tree;
            reach.clear();
            reserve(reach, model.link_count())?;
            reach.push(if model.is_floating() { travel } else { 0. });
            for (link, state) in model.links.iter().zip(&model.states).skip(1) {
                let mut offset = link.rest.p.length();
                if matches!(link.joint, ArticulationJoint::Prismatic { .. }) {
                    offset += abs_f32(state.joint.position) + travel;
                }
                // Bound the entire FK arc regardless of joint rotation.
                reach.push(reach[link.parent] + 2.01 * offset);
            }
            let mut radius = 0.;
            for c in e.shapes.iter().filter(|c| c.is_solid()) {
                let fixture = &c.desc;
                let b = fixture.shape.compute_aabb(Transform3::IDENTITY);
                let r = fixture.local_transform.p.length() + b.min.abs().max(b.max.abs()).length();
                radius = max_f32(radius, reach[c.link] + r * 1.01);
            }
            let root = model.states[0].world.p;
            let center = e.origin.to_dvec3().offset(root);
            let half = Vec3::splat(radius + pad) + root.abs() * (8. * f32::EPSILON);
            let area = Aabb3::from_f64_offset(Aabb3::new(-half, half), center);
            out.push(area);
        }
        Ok(())
    }
}
