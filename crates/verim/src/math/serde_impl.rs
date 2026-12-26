//! Fixed tuples recursively preserve field order, scalar widths and matrix columns.

use super::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

macro_rules! tuple {
    ($ty:ident, $($field:ident),+) => {
        impl Serialize for $ty {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                ($(self.$field,)+).serialize(serializer)
            }
        }

        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let ($($field,)+) = Deserialize::deserialize(deserializer)?;
                Ok(Self { $($field),+ })
            }
        }
    };
}

tuple!(Vec2, x, y);
tuple!(Vec3, x, y, z);
tuple!(Vec4, x, y, z, w);
tuple!(DVec2, x, y);
tuple!(DVec3, x, y, z);
tuple!(DVec4, x, y, z, w);
tuple!(Rot2, cos, sin);
tuple!(Quat, x, y, z, w);
tuple!(DQuat, x, y, z, w);
tuple!(Mat2, x_axis, y_axis);
tuple!(Mat3, x_axis, y_axis, z_axis);
tuple!(Mat4, x_axis, y_axis, z_axis, w_axis);
tuple!(DMat3, x_axis, y_axis, z_axis);
tuple!(DMat4, x_axis, y_axis, z_axis, w_axis);
tuple!(SymMat2, xx, xy, yy);
tuple!(SymMat3, xx, yy, zz, xy, xz, yz);
tuple!(Transform2, p, q);
tuple!(Transform3, p, q);
tuple!(WorldTransform2F64, p, q);
tuple!(WorldTransform3F64, p, q);
tuple!(Aabb2, min, max);
tuple!(Aabb3, min, max);
