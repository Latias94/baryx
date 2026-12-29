//! Point mobility of rigid bodies and articulation links at wheel witnesses.
use crate::{Result, desc::MAX_WHEELS, finite, require};
use baryx_3d::{
    ArticulationLinkId, BodyId, DVec3, PhysicsError, SymMat3, Vec3, World3dCore, WorldPos3,
};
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LinkSupport {
    pub id: ArticulationLinkId,
    pub inverse: Response,
}

impl LinkSupport {
    pub fn sample<P: WorldPos3>(
        world: &mut World3dCore<P>,
        id: ArticulationLinkId,
        point: P,
    ) -> Result<(Self, Vec3)> {
        let pose = world.articulation_link_pose(id)?;
        let offset = world.articulation_link_com_offset(id)?;
        let inverse = world.articulation_link_spatial_response_at_com_offset(id, Vec3::ZERO)?;
        finite(inverse.iter().flatten().all(|x| x.is_finite()))?;

        let arm = (point.sub_to_f32(pose.p) - offset).flush_subnormal();
        finite(arm.is_finite())?;
        // The host scatters link_jacobian at the exact COM. Never round it to a world point.
        Ok((Self { id, inverse }, arm))
    }

    pub fn response(&self, arm: Vec3, impulse: Vec3) -> Motion {
        apply_response(&self.inverse, false, arm, impulse)
    }
}

fn apply_response(matrix: &Response, transpose: bool, arm: Vec3, impulse: Vec3) -> Motion {
    let torque = arm.cross(impulse);
    let wrench = [
        impulse.x, impulse.y, impulse.z, torque.x, torque.y, torque.z,
    ]
    .map(f64::from);
    let [x, y, z, wx, wy, wz] = core::array::from_fn(|r| {
        (0..6)
            .map(|c| {
                let m = if transpose {
                    matrix[c][r]
                } else {
                    matrix[r][c]
                };
                m * wrench[c]
            })
            .sum::<f64>() as f32
    });
    Motion {
        v: Vec3::new(x, y, z),
        w: Vec3::new(wx, wy, wz),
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

pub(crate) type Response = [[f64; 6]; 6];
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct LinkPair {
    pub wheels: [usize; 2],
    // K_ba maps a wrench on wheels[0] to motion at wheels[1].
    pub cross: Response,
}

// Each distinct link uses its first wheel as a representative. The same
// traversal determines the order of the live cross responses.
pub(crate) fn visit_pairs(
    links: &[Option<LinkSupport>; MAX_WHEELS],
    mut visit: impl FnMut([usize; 2], ArticulationLinkId, ArticulationLinkId) -> Result,
) -> Result {
    let mut unique = [None; MAX_WHEELS];
    for (i, link) in links.iter().enumerate() {
        let Some(a) = link.map(|l| l.id) else {
            continue;
        };
        if unique[..i].contains(&Some(a)) {
            continue;
        }
        for (j, &b) in unique[..i].iter().enumerate() {
            if let Some(b) = b
                && a.articulation() == b.articulation()
            {
                visit([i, j], a, b)?;
            }
        }
        unique[i] = Some(a);
    }
    Ok(())
}

impl LinkPair {
    pub fn sample<P: WorldPos3>(
        world: &mut World3dCore<P>,
        wheels: [usize; 2],
        a: ArticulationLinkId,
        b: ArticulationLinkId,
    ) -> Result<Self> {
        let cross = world.articulation_cross_spatial_response_at_com_offset(
            a,
            Vec3::ZERO,
            b,
            Vec3::ZERO,
        )?;
        finite(cross.iter().flatten().all(|x| x.is_finite()))?;
        Ok(Self { wheels, cross })
    }

    pub fn response(&self, source: usize, arm: Vec3, impulse: Vec3) -> Motion {
        apply_response(&self.cross, source == self.wheels[1], arm, impulse)
    }
}
