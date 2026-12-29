use super::*;

pub(crate) trait Write {
    fn word(&mut self, value: u32);
    fn wide(&mut self, value: u64);

    fn float(&mut self, value: f32) {
        self.word(flush_subnormal_f32(value).to_bits());
    }

    fn signature(&mut self, digest: [u8; 32]) {
        for &word in digest.as_chunks::<4>().0 {
            self.word(u32::from_le_bytes(word));
        }
    }
}

impl Write for Vec<u8> {
    fn word(&mut self, value: u32) {
        self.extend_from_slice(&value.to_le_bytes());
    }

    fn wide(&mut self, value: u64) {
        self.extend_from_slice(&value.to_le_bytes());
    }
}

impl Write for CanonicalHasher {
    fn word(&mut self, value: u32) {
        self.push_u32(value);
    }

    fn wide(&mut self, value: u64) {
        self.push_u64(value);
    }
}

pub(crate) struct Read<'a>(pub(crate) &'a [u8]);

impl Read<'_> {
    pub(crate) fn read_header(&mut self, signature: [u8; 32]) -> Result {
        check(self.word()? == STATE_VERSION)?;
        check(self.take::<32>()? == signature)?;
        Ok(())
    }

    pub(crate) fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (head, tail) = self
            .0
            .split_first_chunk::<N>()
            .ok_or(PhysicsError::InvalidParameter)?;
        self.0 = tail;
        Ok(*head)
    }

    pub(crate) fn word(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take()?))
    }

    pub(crate) fn wide(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take()?))
    }

    pub(crate) fn float(&mut self) -> Result<f32> {
        let value = f32::from_bits(self.word()?);
        finite(value.is_finite())?;
        check(value.to_bits() == flush_subnormal_f32(value).to_bits())?;
        Ok(value)
    }

    #[cfg(any(feature = "3d", feature = "f64-world"))]
    fn coordinate(&mut self, wide: bool) -> Result<f64> {
        let value = f64::from_bits(self.wide()?);
        finite(value.is_finite())?;
        check(value.to_bits() == canonical_coordinate(value, wide).to_bits())?;
        Ok(value)
    }
}

#[cfg(any(feature = "3d", feature = "f64-world"))]
fn canonical_coordinate(value: f64, wide: bool) -> f64 {
    if !wide {
        f64::from(flush_subnormal_f32(value as f32))
    } else if value == 0. || value.is_subnormal() {
        0.
    } else {
        value
    }
}

pub(crate) trait Vector:
    CharacterAngular
    + Copy
    + Default
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Neg<Output = Self>
    + Mul<f32, Output = Self>
{
    const LINKS: bool = false;
    type Plane: Copy;
    const ZERO: Self;
    fn dot(self, rhs: Self) -> f32;
    fn length(self) -> f32;
    fn length_squared(self) -> f32 {
        self.dot(self)
    }
    fn unit(self) -> Self;
    fn clean(self) -> Self;
    fn finite(self) -> bool;
    fn plane(normal: Self, offset: f32) -> Self::Plane;
    fn solve(planes: &[Self::Plane], velocity: Self) -> Self;
    fn write(self, out: &mut impl Write);
    fn read(input: &mut Read<'_>) -> Result<Self>;
    fn angular_is_zero(ang: Self::Angular) -> bool;
    fn angular_is_finite(ang: Self::Angular) -> bool;
    fn angular_sub(a: Self::Angular, b: Self::Angular) -> Self::Angular;
    fn ortho_basis(up: Self) -> (Self, Self);
    fn total_cmp_coords(self, other: Self) -> CmpOrdering;

    fn lateral(self, up: Self) -> Self {
        (self - up * self.dot(up)).clean()
    }
}

#[cfg(feature = "2d")]
mod vec2 {
    use super::*;
    use baryx_2d::{ConstraintPlane2d, solve_planes_2d};
    use baryx_foundation::math::{Vec2, abs_f32};

    impl CharacterAngular for Vec2 {
        type Angular = f32;
    }

    impl Vector for Vec2 {
        type Plane = ConstraintPlane2d;
        const ZERO: Self = Self::ZERO;
        fn dot(self, rhs: Self) -> f32 {
            self.dot(rhs)
        }
        fn length(self) -> f32 {
            self.length()
        }
        fn unit(self) -> Self {
            self.normalize_or_zero()
        }
        fn clean(self) -> Self {
            self.flush_subnormal()
        }
        fn finite(self) -> bool {
            self.is_finite()
        }
        fn plane(normal: Self, offset: f32) -> Self::Plane {
            ConstraintPlane2d { normal, offset }
        }
        fn solve(planes: &[Self::Plane], velocity: Self) -> Self {
            solve_planes_2d(planes, velocity, Self::splat(f32::MAX))
        }
        fn write(self, out: &mut impl Write) {
            out.float(self.x);
            out.float(self.y);
        }
        fn read(input: &mut Read<'_>) -> Result<Self> {
            Ok(Self {
                x: input.float()?,
                y: input.float()?,
            })
        }
        fn angular_is_zero(ang: f32) -> bool {
            abs_f32(ang) <= 1e-12
        }
        fn angular_is_finite(ang: f32) -> bool {
            ang.is_finite()
        }
        fn angular_sub(a: f32, b: f32) -> f32 {
            a - b
        }
        fn ortho_basis(up: Self) -> (Self, Self) {
            if up == Self::ZERO {
                (Self::X, Self::Y)
            } else {
                (Self::new(up.y, -up.x).normalize_or_zero(), Self::ZERO)
            }
        }
        fn total_cmp_coords(self, other: Self) -> CmpOrdering {
            self.x
                .total_cmp(&other.x)
                .then_with(|| self.y.total_cmp(&other.y))
        }
    }
}

#[cfg(feature = "3d")]
mod vec3 {
    use super::*;
    use baryx_3d::{ConstraintPlane3d, solve_planes_3d};
    use baryx_foundation::math::{Vec3, build_orthonormal_basis};

    impl CharacterAngular for Vec3 {
        type Angular = Vec3;
    }

    impl Vector for Vec3 {
        const LINKS: bool = true;
        type Plane = ConstraintPlane3d;
        const ZERO: Self = Self::ZERO;
        fn dot(self, rhs: Self) -> f32 {
            self.dot(rhs)
        }
        fn length(self) -> f32 {
            self.length()
        }
        fn unit(self) -> Self {
            self.normalize_or_zero()
        }
        fn clean(self) -> Self {
            self.flush_subnormal()
        }
        fn finite(self) -> bool {
            self.is_finite()
        }
        fn plane(normal: Self, offset: f32) -> Self::Plane {
            ConstraintPlane3d { normal, offset }
        }
        fn solve(planes: &[Self::Plane], velocity: Self) -> Self {
            solve_planes_3d(planes, velocity, Self::splat(f32::MAX))
        }
        fn write(self, out: &mut impl Write) {
            out.float(self.x);
            out.float(self.y);
            out.float(self.z);
        }
        fn read(input: &mut Read<'_>) -> Result<Self> {
            Ok(Self {
                x: input.float()?,
                y: input.float()?,
                z: input.float()?,
            })
        }
        fn angular_is_zero(ang: Vec3) -> bool {
            ang.length_squared() <= 1e-12
        }
        fn angular_is_finite(ang: Vec3) -> bool {
            ang.is_finite()
        }
        fn angular_sub(a: Vec3, b: Vec3) -> Vec3 {
            (a - b).flush_subnormal()
        }
        fn ortho_basis(up: Self) -> (Self, Self) {
            let n = if up == Self::ZERO { Self::Y } else { up.unit() };
            build_orthonormal_basis(n)
        }
        fn total_cmp_coords(self, other: Self) -> CmpOrdering {
            self.x
                .total_cmp(&other.x)
                .then_with(|| self.y.total_cmp(&other.y))
                .then_with(|| self.z.total_cmp(&other.z))
        }
    }
}

pub(crate) trait Position<V: Vector>: Copy + Default {
    fn shifted(self, delta: V) -> Self;
    fn difference(self, origin: Self) -> V;
    fn distance_squared(self, origin: Self) -> f64;
    fn finite(self) -> bool;
    fn write(self, out: &mut impl Write);
    fn read(input: &mut Read<'_>) -> Result<Self>;
    fn total_cmp_coords(self, other: Self) -> CmpOrdering;
}

#[cfg(feature = "2d")]
impl Position<baryx_foundation::math::Vec2> for baryx_foundation::math::Vec2 {
    fn shifted(self, delta: Self) -> Self {
        (self + delta).clean()
    }
    fn difference(self, origin: Self) -> Self {
        self - origin
    }
    fn distance_squared(self, origin: Self) -> f64 {
        let x = f64::from(self.x) - f64::from(origin.x);
        let y = f64::from(self.y) - f64::from(origin.y);
        x * x + y * y
    }
    fn finite(self) -> bool {
        self.is_finite()
    }
    fn write(self, out: &mut impl Write) {
        Vector::write(self, out);
    }
    fn read(input: &mut Read<'_>) -> Result<Self> {
        Vector::read(input)
    }
    fn total_cmp_coords(self, other: Self) -> CmpOrdering {
        Vector::total_cmp_coords(self, other)
    }
}

#[cfg(all(feature = "2d", feature = "f64-world"))]
impl Position<baryx_foundation::math::Vec2> for baryx_foundation::math::DVec2 {
    fn shifted(self, delta: baryx_foundation::math::Vec2) -> Self {
        self.offset(delta)
    }
    fn difference(self, origin: Self) -> baryx_foundation::math::Vec2 {
        self.sub_to_f32(origin)
    }
    fn distance_squared(self, origin: Self) -> f64 {
        let d = self - origin;
        d.x * d.x + d.y * d.y
    }
    fn finite(self) -> bool {
        self.is_finite()
    }
    fn write(self, out: &mut impl Write) {
        for value in [self.x, self.y] {
            out.wide(canonical_coordinate(value, true).to_bits());
        }
    }
    fn read(input: &mut Read<'_>) -> Result<Self> {
        let point = Self::new(input.coordinate(true)?, input.coordinate(true)?);
        finite(point.is_finite())?;
        Ok(point)
    }
    fn total_cmp_coords(self, other: Self) -> CmpOrdering {
        self.x
            .total_cmp(&other.x)
            .then_with(|| self.y.total_cmp(&other.y))
    }
}

#[cfg(feature = "3d")]
impl<P: baryx_3d::WorldPos3> Position<baryx_3d::Vec3> for P {
    fn shifted(self, delta: baryx_3d::Vec3) -> Self {
        self.add_f32(delta)
    }
    fn difference(self, origin: Self) -> baryx_3d::Vec3 {
        self.sub_to_f32(origin)
    }
    fn distance_squared(self, origin: Self) -> f64 {
        let d = self.to_dvec3() - origin.to_dvec3();
        d.x * d.x + d.y * d.y + d.z * d.z
    }
    fn finite(self) -> bool {
        self.to_dvec3()
            .sub_to_f32(baryx_3d::DVec3::ZERO)
            .is_finite()
    }
    fn write(self, out: &mut impl Write) {
        let point = self.to_dvec3();
        for value in [point.x, point.y, point.z] {
            out.wide(canonical_coordinate(value, P::IS_F64).to_bits());
        }
    }
    fn read(input: &mut Read<'_>) -> Result<Self> {
        let point = baryx_3d::DVec3::new(
            input.coordinate(P::IS_F64)?,
            input.coordinate(P::IS_F64)?,
            input.coordinate(P::IS_F64)?,
        );
        finite(point.sub_to_f32(baryx_3d::DVec3::ZERO).is_finite())?;
        Ok(Self::from_dvec3(point))
    }
    fn total_cmp_coords(self, other: Self) -> CmpOrdering {
        let a = self.to_dvec3();
        let b = other.to_dvec3();
        a.x.total_cmp(&b.x)
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.z.total_cmp(&b.z))
    }
}
