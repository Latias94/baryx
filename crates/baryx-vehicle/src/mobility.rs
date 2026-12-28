//! Point mobility of rigid bodies and articulation links at wheel witnesses.
use crate::{Result, desc::MAX_WHEELS, finite, require, state::Frame};
use alloc::vec::Vec;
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
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LinkSupport {
    pub id: Option<ArticulationLinkId>,
    pub inverse: Response,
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
        validate_response(&inverse)?;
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

pub(crate) type Response = [[f32; 6]; 6];

// Diagonal pivoting keeps the largest remaining pivot first. A singular
// trailing block must be small throughout, including its off-diagonal terms.
pub(crate) fn validate_response(response: &Response) -> Result {
    let mut m = response.map(|row| row.map(f64::from));
    finite(m.iter().flatten().all(|x| x.is_finite()))?;
    let scale = m
        .iter()
        .flatten()
        .fold(0f64, |v, x| baryx_foundation::math::max_f64(v, x.abs()));
    let tol = scale * 32. * f64::from(f32::EPSILON);
    for i in 0..6 {
        require(m[i][i] >= 0.)?;
        for j in 0..i {
            require((m[i][j] - m[j][i]).abs() <= tol)?;
        }
    }
    for k in 0..6 {
        let mut pivot = k;
        for i in k + 1..6 {
            if m[i][i] > m[pivot][pivot] {
                pivot = i;
            }
        }
        if m[pivot][pivot] <= tol {
            return require(
                m[k..]
                    .iter()
                    .all(|row| row[k..].iter().all(|x| x.abs() <= tol)),
            );
        }
        m.swap(k, pivot);
        for row in &mut m {
            row.swap(k, pivot);
        }
        for i in k + 1..6 {
            let factor = m[i][k] / m[k][k];
            for j in k + 1..6 {
                m[i][j] -= factor * m[k][j];
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LinkPair {
    pub wheels: [usize; 2],
    pub relative: Response,
    pub cross: LinkSupport,
}

// Each distinct link uses its first wheel as a representative. The same
// traversal defines the canonical order for capture and binary rebind.
pub(crate) fn visit_pairs(
    links: &[Option<LinkSupport>; MAX_WHEELS],
    mut visit: impl FnMut([usize; 2], ArticulationLinkId, ArticulationLinkId) -> Result,
) -> Result {
    let mut unique = [None; MAX_WHEELS];
    for (i, link) in links.iter().enumerate() {
        let Some(a) = link.and_then(|l| l.id) else {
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
    // Polarization gives the symmetric cross response, which may itself be
    // indefinite. Only the diagonal and relative PSD matrices go on the wire.
    // Derive the cross block once, before the first PGS sweep.
    pub fn new<P>(frame: &Frame<P>, wheels: [usize; 2], relative: Response) -> Result<Self> {
        let [a, b] = wheels.map(|i| frame.links[i].as_ref());
        let (Some(a), Some(b)) = (a, b) else {
            return Err(PhysicsError::InvalidParameter);
        };
        let inverse = core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                flush_subnormal_f32(
                    (0.5 * (f64::from(a.inverse[r][c]) + f64::from(b.inverse[r][c])
                        - f64::from(relative[r][c]))) as f32,
                )
            })
        });
        finite(inverse.iter().flatten().all(|x| x.is_finite()))?;
        Ok(Self {
            wheels,
            relative,
            cross: LinkSupport { id: None, inverse },
        })
    }

    pub fn sample<P: WorldPos3>(
        world: &mut World3dCore<P>,
        frame: &Frame<P>,
        pairs: &mut Vec<Self>,
    ) -> Result {
        pairs.clear();
        let center = |i: usize| {
            frame.wheels[i]
                .contact_point
                .add_f32(-frame.corners[i].ground_arm)
        };
        visit_pairs(&frame.links, |wheels, a, b| {
            let relative = world
                .articulation_paired_spatial_response(a, center(wheels[0]), b, center(wheels[1]))?
                .map(|row| row.map(|x| flush_subnormal_f32(x as f32)));
            validate_response(&relative)?;
            pairs.push(Self::new(frame, wheels, relative)?);
            Ok(())
        })
    }
}
