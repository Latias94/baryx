use alloc::{boxed::Box, vec::Vec};
use baryx_foundation::{
    error::PhysicsError,
    hash::CanonicalHasher,
    id::{BodyId, ShapeId},
    math::{canonicalize_zero_f32, sin_cos},
};
use core::{
    array,
    hint::spin_loop,
    ops::{Add, Mul, Neg, Sub},
    sync::atomic::{AtomicBool, AtomicU32, Ordering},
};

pub(crate) type Result<T = ()> = core::result::Result<T, PhysicsError>;
pub(crate) const STATE_VERSION: u32 = 1;
pub(crate) const MAX_SHARED_PROFILES: usize = 64;

pub(crate) struct SpinLock(AtomicBool);

pub(crate) struct SpinGuard<'a>(&'a AtomicBool);

impl Drop for SpinGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl SpinLock {
    pub(crate) const fn new() -> Self {
        Self(AtomicBool::new(false))
    }

    pub(crate) fn lock(&self) -> SpinGuard<'_> {
        while self
            .0
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            spin_loop();
        }
        SpinGuard(&self.0)
    }
}

pub(crate) struct AtomicProfiles {
    count: AtomicU32,
    digests: Box<[[AtomicU32; 8]]>,
}

impl AtomicProfiles {
    pub(crate) fn new<S>(initial: &[Profile<S>]) -> Result<Self> {
        if initial.len() > MAX_SHARED_PROFILES {
            return Err(PhysicsError::CapacityExceeded);
        }
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(MAX_SHARED_PROFILES)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..MAX_SHARED_PROFILES {
            storage.push(array::from_fn(|_| AtomicU32::new(0)));
        }
        let table = Self {
            count: AtomicU32::new(initial.len() as u32),
            digests: storage.into_boxed_slice(),
        };
        for (slot, entry) in table.digests.iter().zip(initial) {
            write_digest_words(slot, entry.digest);
        }
        Ok(table)
    }

    pub(crate) fn push_locked(&self, digest: [u8; 32]) -> Result<u32> {
        let index = self.count.load(Ordering::Relaxed) as usize;
        if index >= self.digests.len() {
            return Err(PhysicsError::CapacityExceeded);
        }
        write_digest_words(&self.digests[index], digest);
        self.count.store((index + 1) as u32, Ordering::Relaxed);
        Ok(index as u32)
    }

    pub(crate) fn digest_locked(&self, id: CharacterShapeId) -> Option<[u8; 32]> {
        let index = id.0 as usize;
        if index >= self.count.load(Ordering::Relaxed) as usize {
            return None;
        }
        Some(read_digest_words(&self.digests[index]))
    }
}

fn write_digest_words(dst: &[AtomicU32; 8], digest: [u8; 32]) {
    for (slot, chunk) in dst.iter().zip(digest.as_chunks::<4>().0) {
        slot.store(u32::from_le_bytes(*chunk), Ordering::Relaxed);
    }
}

fn read_digest_words(src: &[AtomicU32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (index, word) in src.iter().enumerate() {
        out[index * 4..(index + 1) * 4]
            .copy_from_slice(&word.load(Ordering::Relaxed).to_le_bytes());
    }
    out
}

pub(crate) fn split_u64(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

pub(crate) fn join_u64(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

pub(crate) fn decode_ground(word: u32) -> GroundState {
    match word {
        0 => GroundState::OnGround,
        1 => GroundState::OnSteepGround,
        2 => GroundState::NotSupported,
        _ => GroundState::InAir,
    }
}

pub(crate) struct AtomicWriter<'a> {
    words: &'a [AtomicU32],
    cursor: usize,
}

impl<'a> AtomicWriter<'a> {
    pub(crate) fn new(words: &'a [AtomicU32]) -> Self {
        Self { words, cursor: 0 }
    }

    pub(crate) fn word(&mut self, value: u32) {
        self.words[self.cursor].store(value, Ordering::Relaxed);
        self.cursor += 1;
    }

    pub(crate) fn wide(&mut self, value: u64) {
        for word in split_u64(value) {
            self.word(word);
        }
    }

    pub(crate) fn zeros(&mut self, count: usize) {
        for _ in 0..count {
            self.word(0);
        }
    }

    pub(crate) fn surface_opt(&mut self, surface: Option<Surface>) {
        if let Some(surface) = surface {
            self.wide(surface.body.raw());
            self.wide(surface.shape.raw());
        } else {
            self.wide(BodyId::NULL.raw());
            self.wide(ShapeId::NULL.raw());
        }
    }

    pub(crate) fn finish(self) {
        debug_assert_eq!(self.cursor, self.words.len());
    }
}

pub(crate) struct AtomicReader<'a> {
    words: &'a [AtomicU32],
    cursor: usize,
}

impl<'a> AtomicReader<'a> {
    pub(crate) fn new(words: &'a [AtomicU32]) -> Self {
        Self { words, cursor: 0 }
    }

    pub(crate) fn word(&mut self) -> u32 {
        let value = self.words[self.cursor].load(Ordering::Relaxed);
        self.cursor += 1;
        value
    }

    pub(crate) fn wide(&mut self) -> u64 {
        let lo = self.word();
        let hi = self.word();
        join_u64(lo, hi)
    }

    pub(crate) fn skip(&mut self, count: usize) {
        self.cursor += count;
    }

    pub(crate) fn surface_opt(&mut self) -> Option<Surface> {
        let body = read_body(self.wide());
        let shape = read_shape(self.wide());
        if body.raw() == 0 && shape.raw() == 0 {
            None
        } else {
            Some(Surface { body, shape })
        }
    }

    pub(crate) fn finish(self) {
        debug_assert_eq!(self.cursor, self.words.len());
    }
}

pub(crate) fn check(valid: bool) -> Result {
    valid.then_some(()).ok_or(PhysicsError::InvalidParameter)
}

pub(crate) fn finite(valid: bool) -> Result {
    valid.then_some(()).ok_or(PhysicsError::NonFinite)
}

pub(crate) fn live_body(id: BodyId) -> bool {
    !id.is_null() && id.generation & 1 == 1
}

pub(crate) fn live_shape(id: ShapeId) -> bool {
    !id.is_null() && id.generation & 1 == 1
}

/// Optional assists for an extended update. Both are on by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpdateSettings {
    /// Try an up/forward/down sweep when lateral motion is blocked.
    pub walk_stairs: bool,
    /// Snap to walkable ground just below the feet after losing support.
    pub stick_to_floor: bool,
}

impl Default for UpdateSettings {
    fn default() -> Self {
        Self {
            walk_stairs: true,
            stick_to_floor: true,
        }
    }
}

/// The character's relationship to the last published query epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum GroundState {
    /// Supported by a walkable surface.
    OnGround,
    /// Supported by a surface above the slope limit. The character can slide down it.
    OnSteepGround,
    /// Touching geometry but with no upward support (for example, a wall).
    NotSupported,
    /// No contact within the resting band, or actively jumping away from the ground.
    #[default]
    InAir,
}

/// A supporting contact with normals pointing from the target toward the character.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterContact<V, P = V> {
    /// Target body.
    pub body: BodyId,
    /// Target fixture or instance.
    pub shape: ShapeId,
    /// Target primitive within the shape.
    pub subshape: u32,
    /// Surface material, or zero for untagged geometry.
    pub material: u32,
    /// Target witness in world position precision.
    pub position: P,
    /// Contact normal used for collision response.
    pub normal: V,
    /// Oriented geometric surface normal used for slope decisions.
    pub surface_normal: V,
    /// Rigid-body point velocity at the witness, including angular motion.
    pub velocity: V,
    /// Signed distance in meters, negative for penetration.
    pub separation: f32,
}

impl<V, P> CharacterContact<V, P> {
    pub(crate) fn surface(&self) -> Surface {
        Surface {
            shape: self.shape,
            body: self.body,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Surface {
    pub(crate) shape: ShapeId,
    pub(crate) body: BodyId,
}

impl Surface {
    pub(crate) fn write(self, out: &mut impl Write) {
        out.wide(self.body.raw());
        out.wide(self.shape.raw());
    }

    pub(crate) fn write_optional(surface: Option<Self>, out: &mut impl Write) {
        if let Some(surface) = surface {
            surface.write(out);
        } else {
            out.wide(BodyId::NULL.raw());
            out.wide(ShapeId::NULL.raw());
        }
    }

    pub(crate) fn read_optional(input: &mut Read<'_>) -> Result<Option<Self>> {
        let body = read_body(input.wide()?);
        let shape = read_shape(input.wide()?);
        if body.raw() == 0 && shape.raw() == 0 {
            return Ok(None);
        }
        if !live_body(body) || !live_shape(shape) {
            return Err(PhysicsError::InvalidHandle);
        }
        Ok(Some(Self { body, shape }))
    }
}

/// Index into a character's immutable shape palette.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CharacterShapeId(pub(crate) u32);

pub(crate) struct Profile<S> {
    pub(crate) shape: S,
    pub(crate) digest: [u8; 32],
}

impl<S: Clone> Clone for Profile<S> {
    fn clone(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            digest: self.digest,
        }
    }
}

pub(crate) trait Write {
    fn word(&mut self, value: u32);
    fn wide(&mut self, value: u64);

    fn float(&mut self, value: f32) {
        self.word(canonicalize_zero_f32(value).to_bits());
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
        Ok(value)
    }
}

pub(crate) trait Vector:
    Copy
    + Default
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Neg<Output = Self>
    + Mul<f32, Output = Self>
{
    type Plane: Copy;
    const ZERO: Self;
    fn dot(self, rhs: Self) -> f32;
    fn length(self) -> f32;
    fn unit(self) -> Self;
    fn clean(self) -> Self;
    fn finite(self) -> bool;
    fn plane(normal: Self, offset: f32) -> Self::Plane;
    fn solve(planes: &[Self::Plane], velocity: Self) -> Self;
    fn write(self, out: &mut impl Write);
    fn read(input: &mut Read<'_>) -> Result<Self>;

    fn lateral(self, up: Self) -> Self {
        (self - up * self.dot(up)).clean()
    }
}

macro_rules! vector_impl {
    ($vec:ty, $plane:ident, $solve:ident, $($axis:ident),+) => {
        impl Vector for $vec {
            type Plane = $plane;
            const ZERO: Self = Self::ZERO;
            fn dot(self, rhs: Self) -> f32 { self.dot(rhs) }
            fn length(self) -> f32 { self.length() }
            fn unit(self) -> Self { self.normalize_or_zero() }
            fn clean(self) -> Self { self.flush_subnormal() }
            fn finite(self) -> bool { self.is_finite() }
            fn plane(normal: Self, offset: f32) -> Self::Plane { $plane { normal, offset } }
            fn solve(planes: &[Self::Plane], velocity: Self) -> Self {
                $solve(planes, velocity, Self::splat(f32::MAX))
            }
            fn write(self, out: &mut impl Write) { $(out.float(self.$axis);)+ }
            fn read(input: &mut Read<'_>) -> Result<Self> {
                Ok(Self { $($axis: input.float()?),+ })
            }
        }
    };
}

#[cfg(feature = "2d")]
mod vec2 {
    use super::*;
    use baryx_2d::{ConstraintPlane2d, solve_planes_2d};
    use baryx_foundation::math::Vec2;
    vector_impl!(Vec2, ConstraintPlane2d, solve_planes_2d, x, y);
}

#[cfg(feature = "3d")]
mod vec3 {
    use super::*;
    use baryx_3d::{ConstraintPlane3d, solve_planes_3d};
    use baryx_foundation::math::Vec3;
    vector_impl!(Vec3, ConstraintPlane3d, solve_planes_3d, x, y, z);
}

pub(crate) trait Position<V: Vector>: Copy + Default {
    fn shifted(self, delta: V) -> Self;
    fn difference(self, origin: Self) -> V;
    fn distance_squared(self, origin: Self) -> f64;
    fn finite(self) -> bool;
    fn write(self, out: &mut impl Write);
    fn read(input: &mut Read<'_>) -> Result<Self>;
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
            out.wide(baryx_foundation::math::canonicalize_zero_f64(value).to_bits());
        }
    }
    fn read(input: &mut Read<'_>) -> Result<Self> {
        let point = Self::new(f64::from_bits(input.wide()?), f64::from_bits(input.wide()?));
        finite(point.is_finite())?;
        Ok(point)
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
            out.wide(baryx_foundation::math::canonicalize_zero_f64(value).to_bits());
        }
    }
    fn read(input: &mut Read<'_>) -> Result<Self> {
        let point = baryx_3d::DVec3::new(
            f64::from_bits(input.wide()?),
            f64::from_bits(input.wide()?),
            f64::from_bits(input.wide()?),
        );
        finite(point.sub_to_f32(baryx_3d::DVec3::ZERO).is_finite())?;
        Ok(Self::from_dvec3(point))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Runtime<V, P> {
    pub(crate) position: P,
    pub(crate) velocity: V,
    pub(crate) ground: GroundState,
    pub(crate) support: Option<CharacterContact<V, P>>,
    pub(crate) profile: CharacterShapeId,
    pub(crate) departed: Option<Surface>,
}

impl<V: Vector, P: Position<V>> Runtime<V, P> {
    pub(crate) fn new(position: P) -> Self {
        Self {
            position,
            velocity: V::ZERO,
            ground: GroundState::InAir,
            support: None,
            profile: CharacterShapeId(0),
            departed: None,
        }
    }

    pub(crate) fn detach(&mut self) {
        self.ground = GroundState::InAir;
        self.support = None;
    }

    pub(crate) fn carry(&self) -> V {
        if self.ground == GroundState::OnGround {
            self.support.map_or(V::ZERO, |contact| contact.velocity)
        } else {
            V::ZERO
        }
    }

    pub(crate) fn rebase(&mut self, shift: impl Fn(P) -> P) -> Result {
        let position = shift(self.position);
        let support = self.support.map(|mut contact| {
            contact.position = shift(contact.position);
            contact
        });
        finite(position.finite() && support.is_none_or(|contact| contact.position.finite()))?;
        self.position = position;
        self.support = support;
        Ok(())
    }

    pub(crate) fn write_with(
        &self,
        out: &mut impl Write,
        digest_of: impl Fn(CharacterShapeId) -> [u8; 32],
    ) {
        self.position.write(out);
        self.velocity.write(out);
        out.word(self.ground as u32);
        out.word(self.profile.0);
        out.signature(digest_of(self.profile));
        if let Some(contact) = self.support {
            out.wide(contact.body.raw());
            out.wide(contact.shape.raw());
            out.word(contact.subshape);
            out.word(contact.material);
            contact.position.write(out);
            contact.normal.write(out);
            contact.surface_normal.write(out);
            contact.velocity.write(out);
            out.float(contact.separation);
        }
        Surface::write_optional(self.departed, out);
    }

    pub(crate) fn read_with(
        input: &mut Read<'_>,
        digest_of: impl Fn(CharacterShapeId) -> Option<[u8; 32]>,
        cfg: Tuning<V>,
    ) -> Result<Self> {
        let position = P::read(input)?;
        let velocity = V::read(input)?;
        let ground = match input.word()? {
            0 => GroundState::OnGround,
            1 => GroundState::OnSteepGround,
            2 => GroundState::NotSupported,
            3 => GroundState::InAir,
            _ => return Err(PhysicsError::InvalidParameter),
        };
        let profile = CharacterShapeId(input.word()?);
        let signature = input.take::<32>()?;
        check(digest_of(profile).is_some_and(|expected| expected == signature))?;
        let support = if matches!(ground, GroundState::OnGround | GroundState::OnSteepGround) {
            let body = read_body(input.wide()?);
            let shape = read_shape(input.wide()?);
            if !live_body(body) || !live_shape(shape) {
                return Err(PhysicsError::InvalidHandle);
            }
            let contact = CharacterContact {
                body,
                shape,
                subshape: input.word()?,
                material: input.word()?,
                position: P::read(input)?,
                normal: V::read(input)?,
                surface_normal: V::read(input)?,
                velocity: V::read(input)?,
                separation: input.float()?,
            };
            check(
                [contact.normal, contact.surface_normal]
                    .into_iter()
                    .all(|normal| {
                        (normal.dot(normal) - 1.).abs() <= 1e-4 && normal.dot(cfg.up) > 1e-3
                    })
                    && cfg.steep(contact.surface_normal) == (ground == GroundState::OnSteepGround)
                    && cfg.in_support_band(contact.separation),
            )?;
            Some(contact)
        } else {
            None
        };
        let departed = Surface::read_optional(input)?;
        check(departed.is_none() || support.is_none())?;
        Ok(Self {
            position,
            velocity,
            ground,
            support,
            profile,
            departed,
        })
    }
}

pub(crate) fn read_body(raw: u64) -> BodyId {
    BodyId::from_raw((raw >> 32) as u32, raw as u32)
}

pub(crate) fn read_shape(raw: u64) -> ShapeId {
    ShapeId::from_raw((raw >> 32) as u32, raw as u32)
}

#[derive(Clone, Copy)]
pub(crate) struct Tuning<V> {
    pub(crate) up: V,
    pub(crate) slope_cos: f32,
    pub(crate) inverse_mass: f32,
    pub(crate) max_strength: f32,
    pub(crate) predictive: f32,
    pub(crate) recovery: f32,
    pub(crate) sweeps: u32,
    pub(crate) constraints: usize,
    pub(crate) min_time: f32,
    pub(crate) tolerance: f32,
    pub(crate) padding: f32,
    pub(crate) max_hits: usize,
    pub(crate) reduction_cos: f32,
    pub(crate) step_up: V,
    pub(crate) step_test: f32,
    pub(crate) step_extra: V,
    pub(crate) snap: V,
}

impl<V: Vector> Tuning<V> {
    pub(crate) fn new_slope(angle: f32) -> Result<f32> {
        finite(angle.is_finite())?;
        check((0.0..core::f32::consts::FRAC_PI_2).contains(&angle))?;
        Ok(sin_cos(angle).1)
    }

    pub(crate) fn validate(self, allow_zero_up: bool) -> Result<Self> {
        finite(
            [
                self.inverse_mass,
                self.max_strength,
                self.predictive,
                self.recovery,
                self.min_time,
                self.tolerance,
                self.padding,
                self.reduction_cos,
                self.step_test,
                self.padding + self.tolerance + self.predictive,
            ]
            .into_iter()
            .all(f32::is_finite)
                && [self.up, self.step_up, self.step_extra, self.snap]
                    .into_iter()
                    .all(|value| value.finite() && value.dot(value).is_finite()),
        )?;
        check(
            (allow_zero_up && self.up == V::ZERO || (self.up.dot(self.up) - 1.).abs() <= 1e-4)
                && self.inverse_mass > 0.
                && self.max_strength >= 0.
                && self.predictive >= 0.
                && (0.0..=1.0).contains(&self.recovery)
                && (1..=64).contains(&self.sweeps)
                && (1..=16).contains(&self.constraints)
                && self.min_time >= 0.
                && self.tolerance > 0.
                && self.padding >= 0.
                && (1..=256).contains(&self.max_hits)
                && (0.0..=1.0).contains(&self.reduction_cos)
                && self.step_test >= 0.,
        )?;
        let mut checked = self;
        checked.up = checked.up.unit();
        if checked.up != V::ZERO {
            for directed in [self.step_up, -self.step_extra, -self.snap] {
                check(
                    directed.dot(checked.up) >= 0.
                        && directed.lateral(checked.up).length() <= 1e-4 * directed.length(),
                )?;
            }
        }
        Ok(checked)
    }

    pub(crate) fn band(self) -> f32 {
        self.padding + self.tolerance
    }

    pub(crate) fn in_support_band(self, separation: f32) -> bool {
        separation.abs() <= self.band()
    }
    pub(crate) fn margin(self) -> f32 {
        self.band() + self.predictive
    }

    pub(crate) fn steep(self, normal: V) -> bool {
        let alignment = normal.dot(self.up);
        self.up != V::ZERO && (alignment <= 1e-3 || alignment < self.slope_cos)
    }

    pub(crate) fn write(self, out: &mut impl Write) {
        for value in [self.up, self.step_up, self.step_extra, self.snap] {
            value.write(out);
        }
        for value in [
            self.slope_cos,
            self.inverse_mass,
            self.max_strength,
            self.predictive,
            self.recovery,
            self.min_time,
            self.tolerance,
            self.padding,
            self.reduction_cos,
            self.step_test,
        ] {
            out.float(value);
        }
        for value in [self.sweeps, self.constraints as u32, self.max_hits as u32] {
            out.word(value);
        }
    }
}
