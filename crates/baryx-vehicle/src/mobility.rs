//! Query the rigid point response, including compound COM offsets and axis
//! locks, in O(1) via `World3dCore::body_mobility_world`.
use crate::{Result, finite};
use baryx_3d::{BodyId, DVec3, PhysicsError, SymMat3, Vec3, World3dCore, WorldPos3};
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
