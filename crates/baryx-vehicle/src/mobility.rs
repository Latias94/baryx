//! Recover the rigid point response, including compound COM offsets and axis
//! locks, from the public quadratic directional mobility query.
use crate::{Result, finite};
use baryx_3d::{BodyId, SymMat3, Vec3, World3dCore, WorldPos3};
use baryx_foundation::math::max_zero_f32;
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
        // q(p,n) = n.M^-1.n + ((p-c) x n).I^-1.((p-c) x n).
        // In each coordinate plane its Hessian gives the angular mobility,
        // and its stationary point recovers the projected COM.
        let mut center = Vec3::ZERO;
        let mut weight = Vec3::ZERO;
        let mut angular = SymMat3::ZERO;
        for (i, (n, u, v)) in [
            (Vec3::X, Vec3::Y, Vec3::Z),
            (Vec3::Y, Vec3::Z, Vec3::X),
            (Vec3::Z, Vec3::X, Vec3::Y),
        ]
        .into_iter()
        .enumerate()
        {
            let q = |p| world.try_inverse_mass_at_point(body, origin.add_f32(p), n);
            let base = q(Vec3::ZERO)?;
            let (a, b, c, d) = (q(u)?, q(-u)?, q(v)?, q(-v)?);
            let xx = max_zero_f32((a + b) * 0.5 - base);
            let yy = max_zero_f32((c + d) * 0.5 - base);
            let xy = if xx > 0. && yy > 0. {
                ((q(u + v)? - q(u - v)?) + (q(-u - v)? - q(v - u)?)) * 0.125
            } else {
                0.
            };
            match i {
                0 => {
                    angular.zz = xx;
                    angular.yz = -xy;
                }
                1 => {
                    angular.xx = xx;
                    angular.xz = -xy;
                }
                _ => {
                    angular.yy = xx;
                    angular.xy = -xy;
                }
            }
            let (x, y) = ((b - a) * 0.25, (d - c) * 0.25);
            let det = xx * yy - xy * xy;
            if det > xx * yy * 1e-6 {
                center += u * ((yy * x - xy * y) / det) + v * ((xx * y - xy * x) / det);
                weight += u + v;
            } else if xy == 0. {
                if xx > 0. {
                    center += u * (x / xx);
                    weight += u;
                }
                if yy > 0. {
                    center += v * (y / yy);
                    weight += v;
                }
            }
        }
        let mean = |a: f32, b: f32| if b > 0. { a / b } else { 0. };
        let com = origin.add_f32(Vec3::new(
            mean(center.x, weight.x),
            mean(center.y, weight.y),
            mean(center.z, weight.z),
        ));
        let m = |n| world.try_inverse_mass_at_point(body, com, n);
        let linear = Vec3::new(m(Vec3::X)?, m(Vec3::Y)?, m(Vec3::Z)?);
        finite(linear.is_finite() && angular.mul_vec3(Vec3::ONE).is_finite())?;
        Ok((Self { linear, angular }, com))
    }
}
