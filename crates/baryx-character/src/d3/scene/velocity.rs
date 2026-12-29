use super::*;
#[derive(Clone, Copy)]
pub(in crate::d3) struct VelView3d<'a, P: WorldPos3> {
    pub(in crate::d3) query: &'a QueryView3d<'a, P>,
    pub(in crate::d3) peers: &'a [CharacterPeer3d<'a, P>],
}

impl<P: WorldPos3> VelView3d<'_, P> {
    fn dynamic_motion(&self, body: BodyId, dt: f32) -> Option<StepMotion<Vec3, P, Quat>> {
        let (origin, lin, ang) = self.body_motion_state(body, None)?;
        (ang != Vec3::ZERO).then(|| Scene3d::<P>::step_motion_from_velocities(origin, lin, ang, dt))
    }
}

impl<P: WorldPos3> SceneVelocity<Vec3, P> for VelView3d<'_, P> {
    type Rotation = Quat;
    fn kind(&self, body: BodyId) -> Option<BodyType> {
        self.query
            .body_type(body)
            .filter(|_| self.query.is_body_enabled(body) == Some(true))
    }
    fn is_link(&self, body: BodyId) -> bool {
        link_id(self.query, body).is_some()
    }
    fn velocity(&self, body: BodyId, position: P) -> Result<Vec3> {
        self.query.try_velocity_at_point(body, position)
    }
    fn step_motion(&self, body: BodyId, dt: f32) -> Result<Option<StepMotion<Vec3, P, Quat>>> {
        if link_id(self.query, body).is_some() {
            return Ok(self.dynamic_motion(body, dt));
        }
        match self.kind(body) {
            Some(BodyType::Dynamic) => return Ok(self.dynamic_motion(body, dt)),
            Some(BodyType::Kinematic) => {}
            _ => return Ok(None),
        }

        let start = self
            .query
            .body_transform(body)
            .ok_or(PhysicsError::InvalidHandle)?;
        let end = self.query.predicted_step_pose(body, dt)?;
        Ok(Some(StepMotion::new(start.p, end.p, start.q, end.q)))
    }
    fn peer_velocity(&self, id: u64) -> Option<Vec3> {
        let index = self.peers.binary_search_by_key(&id, |p| p.id).ok()?;
        Some(self.peers[index].linear_velocity)
    }
    fn kinematic_velocity(&self, body: BodyId, point: P, dt: f32) -> Result<Vec3> {
        self.query.try_predicted_velocity_at_point(body, point, dt)
    }

    fn conveyor_velocity(&self, contact: CharacterContact<Vec3, P>) -> Vec3 {
        conveyor_velocity_3d(self.query, contact)
    }

    fn body_motion_state(&self, body: BodyId, dt: Option<f32>) -> Option<(P, Vec3, Vec3)> {
        if let Some(link) = link_id(self.query, body) {
            let pose = self.query.articulation_link_pose(link).ok()?;
            let v = self.query.articulation_link_velocity(link).ok()?;
            return Some((pose.p, v.linear, v.angular));
        }
        let tf = self.query.body_transform(body)?;
        let (lin, ang) = match self.query.body_type(body)? {
            BodyType::Static => (Vec3::ZERO, Vec3::ZERO),
            BodyType::Kinematic => {
                if let Some(dt) = dt {
                    self.query
                        .try_predicted_step_velocity(body, dt)
                        .ok()
                        .or_else(|| self.query.body_velocity(body))?
                } else {
                    self.query.body_velocity(body)?
                }
            }
            BodyType::Dynamic => self.query.body_velocity(body)?,
        };
        let mut origin = tf.p;
        if self.query.body_type(body) == Some(BodyType::Dynamic) && ang.length_squared() > 1e-16 {
            // At the body origin v - v_com = omega x (origin - com). The component
            // parallel to omega cancels in both the chord and the point velocity.
            let dv = self.query.velocity_at_point(body, tf.p)? - lin;
            origin = tf.p.shifted(ang.cross(dv) * (1. / ang.length_squared()));
        }
        Some((origin, lin, ang))
    }

    fn adjusted_origin(&self, body: BodyId, origin: P) -> P {
        // A listener can supply a different rotation axis, including on a stationary
        // body. The public query view exposes inverse effective mass, whose sum over
        // orthogonal directions is a quadratic centered on the world COM. Recover
        // its minimum from symmetric samples only when the angular hook changes it.
        if self.query.body_type(body) != Some(BodyType::Dynamic) {
            return origin;
        }
        let estimate = (|| {
            let mass = |delta: Vec3| -> Option<f32> {
                let p = origin.shifted(delta);
                Some(
                    self.query.inverse_mass_at_point(body, p, Vec3::X)?
                        + self.query.inverse_mass_at_point(body, p, Vec3::Y)?
                        + self.query.inverse_mass_at_point(body, p, Vec3::Z)?,
                )
            };
            let base = mass(Vec3::ZERO)?;
            let plus = [mass(Vec3::X)?, mass(Vec3::Y)?, mass(Vec3::Z)?];
            let minus = [mass(-Vec3::X)?, mass(-Vec3::Y)?, mass(-Vec3::Z)?];
            let axes = [Vec3::X, Vec3::Y, Vec3::Z];
            let diagonal = |i: usize| plus[i] + minus[i] - 2. * base;
            let mixed = |i: usize, j: usize| -> Option<f32> {
                Some(mass(axes[i] + axes[j])? - plus[i] - plus[j] + base)
            };
            let xy = mixed(0, 1)?;
            let xz = mixed(0, 2)?;
            let yz = mixed(1, 2)?;
            let a = Vec3::new(diagonal(0), xy, xz);
            let b = Vec3::new(xy, diagonal(1), yz);
            let c = Vec3::new(xz, yz, diagonal(2));
            let det = a.dot(b.cross(c));
            if det <= 0. {
                return None;
            }
            Some(
                (b.cross(c) * (minus[0] - plus[0])
                    + c.cross(a) * (minus[1] - plus[1])
                    + a.cross(b) * (minus[2] - plus[2]))
                    * (0.5 / det),
            )
        })();
        estimate
            .filter(|delta| delta.is_finite())
            .map_or(origin, |delta| origin.shifted(delta))
    }
    fn point_velocity_from_body(origin: P, point: P, linear: Vec3, angular: Vec3) -> Vec3 {
        let arm = point.difference(origin);
        (linear + angular.cross(arm)).flush_subnormal()
    }
}
