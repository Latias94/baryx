//! Point mobility of rigid bodies and articulation links at wheel witnesses.
use crate::{Result, finite, require};
use baryx_3d::{
    ArticulationLinkId, ArticulationResponseScratch, BodyId, BuoyancySurface3d, DVec3,
    PhysicsError, SymMat3, Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::math::flush_subnormal_f32;
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Mobility {
    pub linear: Vec3,
    pub angular: SymMat3,
}
#[derive(Clone, Copy, Default)]
pub(crate) struct Motion {
    pub v: Vec3,
    pub w: Vec3,
}
impl Motion {
    pub fn at(self, arm: Vec3) -> Vec3 {
        self.v + self.w.cross(arm)
    }
    pub fn add(&mut self, m: Mobility, arm: Vec3, j: Vec3) {
        self.v += m.translate(j);
        self.w += m.angular.mul_vec3(arm.cross(j));
    }

    pub fn add_support(
        &mut self,
        rigid: Mobility,
        link: Option<&LinkSupport>,
        arm: Vec3,
        impulse: Vec3,
    ) {
        if let Some(link) = link {
            let delta = link.response(arm, impulse);
            self.v += delta.v;
            self.w += delta.w;
        } else {
            self.add(rigid, arm, impulse);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LinkSupport {
    pub id: Option<ArticulationLinkId>,
    pub inverse: [[f32; 6]; 6],
}

impl LinkSupport {
    pub fn sample<P: WorldPos3>(
        world: &World3dCore<P>,
        id: ArticulationLinkId,
        point: P,
        scratch: &mut ArticulationResponseScratch,
    ) -> Result<(Self, Vec3)> {
        let pose = world.articulation_link_pose(id)?;
        // The host's dry buoyancy sample exposes the COM offset from the inboard frame.
        let surface = BuoyancySurface3d::try_new(
            P::from_dvec3(DVec3::new(0., -f64::from(f32::MAX), 0.)),
            Vec3::Y,
            0.,
        )?;
        let dry = world.query_articulation_buoyancy(id, &surface)?;
        require(dry.submerged_volume == 0.)?;
        let center = dry.relative_center_of_buoyancy;
        let response =
            world.articulation_link_spatial_response_with_scratch(id, pose.p, scratch)?;
        let mut inverse = [[0.; 6]; 6];
        for (column, axis) in [Vec3::X, Vec3::Y, Vec3::Z]
            .into_iter()
            .cycle()
            .take(6)
            .enumerate()
        {
            let (linear, angular) = if column < 3 {
                (axis, center.cross(axis))
            } else {
                (Vec3::ZERO, axis)
            };
            let wrench = [
                linear.x, linear.y, linear.z, angular.x, angular.y, angular.z,
            ]
            .map(f64::from);
            let [x, y, z, wx, wy, wz] =
                response.map(|row| row.into_iter().zip(wrench).map(|(m, j)| m * j).sum::<f64>());
            let at_center = DVec3::new(x, y, z) + DVec3::new(wx, wy, wz).cross(center.to_dvec3());
            for (row, value) in
                inverse
                    .iter_mut()
                    .zip([at_center.x, at_center.y, at_center.z, wx, wy, wz])
            {
                row[column] = flush_subnormal_f32(value as f32);
            }
        }
        let arm = point.sub_to_f32(pose.p) - center;
        finite(arm.is_finite() && inverse.iter().flatten().all(|v| v.is_finite()))?;
        Ok((
            Self {
                id: Some(id),
                inverse,
            },
            arm,
        ))
    }

    pub fn response(&self, arm: Vec3, impulse: Vec3) -> Motion {
        let torque = arm.cross(impulse);
        let wrench = [
            impulse.x, impulse.y, impulse.z, torque.x, torque.y, torque.z,
        ]
        .map(f64::from);
        let [x, y, z, wx, wy, wz] = self.inverse.each_ref().map(|row| {
            row.iter()
                .zip(wrench)
                .map(|(&m, j)| f64::from(m) * j)
                .sum::<f64>() as f32
        });
        Motion {
            v: Vec3::new(x, y, z),
            w: Vec3::new(wx, wy, wz),
        }
    }
}
impl Mobility {
    pub fn translate(self, j: Vec3) -> Vec3 {
        Vec3::new(
            self.linear.x * j.x,
            self.linear.y * j.y,
            self.linear.z * j.z,
        )
    }
    pub fn response(self, arm: Vec3, n: Vec3) -> Vec3 {
        self.translate(n) + self.angular.mul_vec3(arm.cross(n)).cross(arm)
    }
    pub fn inverse_mass_at_point<P: WorldPos3>(self, com: P, point: P, dir: Vec3) -> Result<f32> {
        finite(point.to_dvec3().sub_to_f32(DVec3::ZERO).is_finite() && dir.is_finite())?;
        let n = dir.normalize_or_zero();
        require(n != Vec3::ZERO)?;
        let t = point.sub_to_f32(com).cross(n);
        let x = n.dot(self.translate(n)) + t.dot(self.angular.mul_vec3(t));
        finite(x.is_finite())?;
        Ok(x)
    }
    pub fn sample<P: WorldPos3>(
        world: &World3dCore<P>,
        body: BodyId,
        origin: P,
    ) -> Result<(Self, P)> {
        finite(origin.to_dvec3().sub_to_f32(DVec3::ZERO).is_finite())?;
        let (com, linear, angular) = world
            .body_mobility_world(body)
            .ok_or(PhysicsError::InvalidHandle)?;
        finite(
            com.to_dvec3().sub_to_f32(DVec3::ZERO).is_finite()
                && linear.is_finite()
                && angular.mul_vec3(Vec3::ONE).is_finite(),
        )?;
        Ok((Self { linear, angular }, com))
    }
}
