//! Optional zero-cost `glam` public boundary conversions (ADR-0001).

use super::{DMat3, DMat4, DQuat, DVec4, Mat4, types::*};

impl From<glam::DVec4> for DVec4 {
    fn from(v: glam::DVec4) -> Self {
        Self::from_array(v.to_array())
    }
}

impl From<DVec4> for glam::DVec4 {
    fn from(v: DVec4) -> Self {
        Self::from_array(v.to_array())
    }
}

impl From<glam::DQuat> for DQuat {
    fn from(q: glam::DQuat) -> Self {
        let [x, y, z, w] = q.to_array();
        Self::from_xyzw(x, y, z, w)
    }
}

impl From<DQuat> for glam::DQuat {
    fn from(q: DQuat) -> Self {
        Self::from_xyzw(q.x, q.y, q.z, q.w)
    }
}

impl From<glam::DMat3> for DMat3 {
    fn from(m: glam::DMat3) -> Self {
        Self::from_cols_array(&m.to_cols_array())
    }
}

impl From<DMat3> for glam::DMat3 {
    fn from(m: DMat3) -> Self {
        Self::from_cols_array(&m.to_cols_array())
    }
}

impl From<glam::DMat4> for DMat4 {
    fn from(m: glam::DMat4) -> Self {
        Self::from_cols_array(&m.to_cols_array())
    }
}

impl From<DMat4> for glam::DMat4 {
    fn from(m: DMat4) -> Self {
        Self::from_cols_array(&m.to_cols_array())
    }
}

impl From<glam::Vec2> for Vec2 {
    #[inline(always)]
    fn from(v: glam::Vec2) -> Self {
        Self::new(v.x, v.y)
    }
}

impl From<Vec2> for glam::Vec2 {
    #[inline(always)]
    fn from(v: Vec2) -> Self {
        Self::new(v.x, v.y)
    }
}

impl From<glam::Vec3> for Vec3 {
    #[inline(always)]
    fn from(v: glam::Vec3) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

impl From<Vec3> for glam::Vec3 {
    #[inline(always)]
    fn from(v: Vec3) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

impl From<glam::Vec4> for Vec4 {
    #[inline]
    fn from(v: glam::Vec4) -> Self {
        let [x, y, z, w] = v.to_array();
        Self::new(x, y, z, w)
    }
}

impl From<Vec4> for glam::Vec4 {
    #[inline]
    fn from(v: Vec4) -> Self {
        Self::new(v.x, v.y, v.z, v.w)
    }
}

impl From<glam::DVec2> for DVec2 {
    #[inline(always)]
    fn from(v: glam::DVec2) -> Self {
        Self::new(v.x, v.y)
    }
}

impl From<DVec2> for glam::DVec2 {
    #[inline(always)]
    fn from(v: DVec2) -> Self {
        Self::new(v.x, v.y)
    }
}

impl From<glam::DVec3> for DVec3 {
    #[inline(always)]
    fn from(v: glam::DVec3) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

impl From<DVec3> for glam::DVec3 {
    #[inline(always)]
    fn from(v: DVec3) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

impl From<glam::Quat> for Quat {
    #[inline(always)]
    fn from(q: glam::Quat) -> Self {
        let [x, y, z, w] = q.to_array();
        Self::from_xyzw(x, y, z, w)
    }
}

impl From<Quat> for glam::Quat {
    #[inline(always)]
    fn from(q: Quat) -> Self {
        Self::from_xyzw(q.x, q.y, q.z, q.w)
    }
}

impl From<glam::Mat2> for Mat2 {
    #[inline(always)]
    fn from(m: glam::Mat2) -> Self {
        Self {
            x_axis: m.x_axis.into(),
            y_axis: m.y_axis.into(),
        }
    }
}

impl From<Mat2> for glam::Mat2 {
    #[inline(always)]
    fn from(m: Mat2) -> Self {
        Self::from_cols(m.x_axis.into(), m.y_axis.into())
    }
}

impl From<glam::Mat3> for Mat3 {
    #[inline(always)]
    fn from(m: glam::Mat3) -> Self {
        Self {
            x_axis: m.x_axis.into(),
            y_axis: m.y_axis.into(),
            z_axis: m.z_axis.into(),
        }
    }
}

impl From<Mat3> for glam::Mat3 {
    #[inline(always)]
    fn from(m: Mat3) -> Self {
        Self::from_cols(m.x_axis.into(), m.y_axis.into(), m.z_axis.into())
    }
}

impl From<glam::Mat4> for Mat4 {
    #[inline]
    fn from(m: glam::Mat4) -> Self {
        Self::from_cols(
            m.x_axis.into(),
            m.y_axis.into(),
            m.z_axis.into(),
            m.w_axis.into(),
        )
    }
}

impl From<Mat4> for glam::Mat4 {
    #[inline]
    fn from(m: Mat4) -> Self {
        Self::from_cols(
            m.x_axis.into(),
            m.y_axis.into(),
            m.z_axis.into(),
            m.w_axis.into(),
        )
    }
}

impl From<glam::Vec3A> for Vec3 {
    #[inline(always)]
    fn from(v: glam::Vec3A) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

impl From<Vec3> for glam::Vec3A {
    #[inline(always)]
    fn from(v: Vec3) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

impl From<Rot2> for glam::Vec2 {
    #[inline(always)]
    fn from(r: Rot2) -> Self {
        Self::new(r.cos, r.sin)
    }
}

impl From<glam::Vec2> for Rot2 {
    #[inline(always)]
    fn from(v: glam::Vec2) -> Self {
        Self { cos: v.x, sin: v.y }.normalize()
    }
}

impl From<Transform3> for (glam::Vec3, glam::Quat) {
    #[inline(always)]
    fn from(tf: Transform3) -> Self {
        (tf.p.into(), tf.q.into())
    }
}

impl From<(glam::Vec3, glam::Quat)> for Transform3 {
    #[inline(always)]
    fn from((p, q): (glam::Vec3, glam::Quat)) -> Self {
        Self {
            p: p.into(),
            q: q.into(),
        }
    }
}

impl From<Transform3> for glam::Affine3A {
    #[inline(always)]
    fn from(tf: Transform3) -> Self {
        let m = Mat3::from_quat(tf.q);
        Self::from_cols(
            m.x_axis.into(),
            m.y_axis.into(),
            m.z_axis.into(),
            tf.p.into(),
        )
    }
}

impl From<WorldTransform3F64> for (glam::DVec3, glam::Quat) {
    #[inline(always)]
    fn from(tf: WorldTransform3F64) -> Self {
        (tf.p.into(), tf.q.into())
    }
}

impl From<(glam::DVec3, glam::Quat)> for WorldTransform3F64 {
    #[inline(always)]
    fn from((p, q): (glam::DVec3, glam::Quat)) -> Self {
        Self {
            p: p.into(),
            q: q.into(),
        }
    }
}

impl From<Transform2> for (glam::Vec2, glam::Vec2) {
    #[inline(always)]
    fn from(t: Transform2) -> Self {
        (t.p.into(), glam::Vec2::new(t.q.cos, t.q.sin))
    }
}
impl From<(glam::Vec2, glam::Vec2)> for Transform2 {
    #[inline(always)]
    fn from((p, q): (glam::Vec2, glam::Vec2)) -> Self {
        Self {
            p: p.into(),
            q: Rot2::from(q),
        }
    }
}
impl From<WorldTransform2F64> for (glam::DVec2, glam::Vec2) {
    #[inline(always)]
    fn from(tf: WorldTransform2F64) -> Self {
        (tf.p.into(), glam::Vec2::new(tf.q.cos, tf.q.sin))
    }
}
impl From<(glam::DVec2, glam::Vec2)> for WorldTransform2F64 {
    #[inline(always)]
    fn from((p, q): (glam::DVec2, glam::Vec2)) -> Self {
        Self {
            p: p.into(),
            q: Rot2::from(q),
        }
    }
}
impl From<Transform2> for glam::Affine2 {
    fn from(t: Transform2) -> Self {
        Self::from_cols(
            glam::Vec2::new(t.q.cos, t.q.sin),
            glam::Vec2::new(-t.q.sin, t.q.cos),
            t.p.into(),
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glam_roundtrip_is_bit_exact() {
        let gv = glam::Vec3::new(1.25, -2.5, 3.75);
        let bv: Vec3 = gv.into();
        let back: glam::Vec3 = bv.into();
        assert_eq!(gv, back);

        let gq = glam::Quat::from_xyzw(0.1, 0.2, 0.3, 0.927_361_85);
        let bq: Quat = gq.into();
        let back_q: glam::Quat = bq.into();
        assert_eq!(gq, back_q);

        let wt2 = WorldTransform2F64 {
            p: DVec2::new(1234.5, -6789.25),
            q: Rot2::from_radians(0.75),
        };
        let raw2: (glam::DVec2, glam::Vec2) = wt2.into();
        let back_wt2: WorldTransform2F64 = raw2.into();
        assert_eq!(wt2.p, back_wt2.p);
        assert!((wt2.q.cos - back_wt2.q.cos).abs() < 1e-6);
        assert!((wt2.q.sin - back_wt2.q.sin).abs() < 1e-6);

        let unnorm: Transform2 = (glam::Vec2::new(1.0, 2.0), glam::Vec2::new(3.0, 4.0)).into();
        assert!((unnorm.q.cos - 0.6).abs() < 1e-6);
        assert!((unnorm.q.sin - 0.8).abs() < 1e-6);
        let pose = Transform2 {
            p: Vec2::X,
            q: Rot2 { cos: 0., sin: 1. },
        };
        let pair: (glam::Vec2, glam::Vec2) = pose.into();
        assert_eq!(Transform2::from(pair), pose);
        assert_eq!(
            glam::Affine2::from(pose).transform_point2(glam::Vec2::X),
            glam::Vec2::ONE
        );
        let t = Transform3 {
            p: Vec3::X,
            q: Quat::IDENTITY,
        };
        let pair: (glam::Vec3, glam::Quat) = t.into();
        assert_eq!(Transform3::from(pair), t);
        assert_eq!(
            glam::Affine3A::from(t).transform_point3(glam::Vec3::ZERO),
            glam::Vec3::X
        );
    }
}
