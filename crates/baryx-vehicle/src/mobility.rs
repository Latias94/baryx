//! Point mobility of rigid bodies and articulation links at wheel witnesses.
use crate::{Result, desc::MAX_WHEELS, finite, require};
use alloc::vec;
use baryx_3d::{
    ArticulationLinkId, BodyId, BuoyancySurface3d, DVec3, PhysicsError, SymMat3, Vec3, World3dCore,
    WorldPos3,
};
use baryx_foundation::math::{flush_subnormal_f32, max_f64, sqrt_f64};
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
        world: &mut World3dCore<P>,
        id: ArticulationLinkId,
        point: P,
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
        let offset = dry.relative_center_of_buoyancy;

        let arm = (point.sub_to_f32(pose.p) - offset).flush_subnormal();
        finite(arm.is_finite())?;
        // The host scatters link_jacobian at the exact COM. Never round it to a world point.
        let mut inverse =
            narrow(world.articulation_link_spatial_response_at_com_offset(id, Vec3::ZERO)?)?;
        let active = active_axes(&inverse);
        restrict_axes(&mut inverse, active, active);
        validate_response(&inverse)?;
        Ok((
            Self {
                id: Some(id),
                inverse,
            },
            arm,
        ))
    }

    pub fn response(&self, arm: Vec3, impulse: Vec3) -> Motion {
        apply_response(&self.inverse, false, arm, impulse)
    }
}

fn narrow(block: [[f64; 6]; 6]) -> Result<Response> {
    let m = block.map(|row| row.map(|x| flush_subnormal_f32(x as f32)));
    finite(m.iter().flatten().all(|x| x.is_finite()))?;
    Ok(m)
}

fn active_axes(m: &Response) -> [bool; 6] {
    core::array::from_fn(|i| m[i][i] != 0.)
}

// A zero diagonal in a PSD matrix implies a zero row and column across the
// entire coupled system. Apply this projection only to trusted host samples.
fn restrict_axes(m: &mut Response, rows: [bool; 6], cols: [bool; 6]) {
    for (row, active) in m.iter_mut().zip(rows) {
        for (x, enabled) in row.iter_mut().zip(cols) {
            if !active || !enabled {
                *x = 0.;
            }
        }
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
                f64::from(m) * wrench[c]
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

pub(crate) type Response = [[f32; 6]; 6];

pub(crate) fn validate_response(response: &Response) -> Result {
    let mut m = [0.; 36];
    for (dst, &src) in m.iter_mut().zip(response.iter().flatten()) {
        *dst = f64::from(src);
    }
    validate_psd(&mut m, 6)
}

// Only first-wheel representatives have cross blocks on the wire. Unpaired
// wheels are independent diagonal blocks, already checked by the reader.
pub(crate) fn validate_coupled(
    links: &[Option<LinkSupport>; MAX_WHEELS],
    pairs: &[LinkPair],
) -> Result {
    if pairs.is_empty() {
        return Ok(());
    }
    let mut base = [None; MAX_WHEELS];
    let mut n = 0;
    for pair in pairs {
        for i in pair.wheels {
            if base[i].is_none() {
                base[i] = Some(n);
                n += 6;
            }
        }
    }
    // Decode-only scratch, bounded by six coordinates per wheel.
    let mut m = vec![0.; n * n];
    for (link, offset) in links.iter().zip(base) {
        let Some(i) = offset else { continue };
        let link = link.as_ref().ok_or(PhysicsError::InvalidParameter)?;
        for r in 0..6 {
            for c in 0..6 {
                m[(i + r) * n + i + c] = f64::from(link.inverse[r][c]);
            }
        }
    }
    for pair in pairs {
        let [Some(a), Some(b)] = pair.wheels.map(|i| base[i]) else {
            return Err(PhysicsError::InvalidParameter);
        };
        for r in 0..6 {
            for c in 0..6 {
                let x = f64::from(pair.cross[r][c]);
                m[(b + r) * n + a + c] = x;
                m[(a + c) * n + b + r] = x;
            }
        }
    }
    validate_psd(&mut m, n)
}

// Normalize before diagonal-pivoted LDL^T so a large translation or inertia
// cannot hide an invalid minor in a much smaller coordinate.
fn validate_psd(m: &mut [f64], n: usize) -> Result {
    let tol = 64. * f64::from(f32::EPSILON);
    finite(m.iter().all(|x| x.is_finite()))?;
    for i in 0..n {
        let d = m[i * n + i];
        require(d >= 0.)?;
        for j in 0..i {
            let a = m[i * n + j];
            let b = m[j * n + i];
            let scale = sqrt_f64(d * m[j * n + j]);
            if scale == 0. {
                require(a == 0. && b == 0.)?;
                continue;
            }
            require((a - b).abs() <= tol * max_f64(scale, max_f64(a.abs(), b.abs())))?;
            let x = 0.5 * (a + b) / scale;
            require(x.abs() <= 1. + tol)?;
            m[i * n + j] = x;
            m[j * n + i] = x;
        }
    }
    for i in 0..n {
        if m[i * n + i] > 0. {
            m[i * n + i] = 1.;
        }
    }
    for k in 0..n {
        let mut pivot = k;
        for i in k + 1..n {
            if m[i * n + i] > m[pivot * n + pivot] {
                pivot = i;
            }
        }
        if m[pivot * n + pivot] <= tol {
            return require(
                m.chunks_exact(n)
                    .skip(k)
                    .all(|row| row[k..].iter().all(|x| x.abs() <= tol)),
            );
        }
        if pivot != k {
            for i in 0..n {
                m.swap(k * n + i, pivot * n + i);
            }
            for row in m.chunks_exact_mut(n) {
                row.swap(k, pivot);
            }
        }
        for i in k + 1..n {
            let factor = m[i * n + k] / m[k * n + k];
            for j in k + 1..=i {
                m[i * n + j] -= factor * m[k * n + j];
                m[j * n + i] = m[i * n + j];
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct LinkPair {
    pub wheels: [usize; 2],
    // K_ba maps a wrench on wheels[0] to motion at wheels[1].
    pub cross: Response,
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
    pub fn sample<P: WorldPos3>(
        world: &mut World3dCore<P>,
        wheels: [usize; 2],
        a: ArticulationLinkId,
        b: ArticulationLinkId,
        links: &[Option<LinkSupport>; MAX_WHEELS],
    ) -> Result<Self> {
        let [Some(src), Some(dst)] = wheels.map(|i| links[i].as_ref()) else {
            return Err(PhysicsError::InvalidParameter);
        };
        let mut cross = narrow(world.articulation_cross_spatial_response_at_com_offset(
            a,
            Vec3::ZERO,
            b,
            Vec3::ZERO,
        )?)?;
        restrict_axes(
            &mut cross,
            active_axes(&dst.inverse),
            active_axes(&src.inverse),
        );
        Ok(Self { wheels, cross })
    }

    pub fn response(&self, source: usize, arm: Vec3, impulse: Vec3) -> Motion {
        apply_response(&self.cross, source == self.wheels[1], arm, impulse)
    }
}
