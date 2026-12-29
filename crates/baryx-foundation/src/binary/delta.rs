//! Deterministic, BLAKE3-authenticated incremental body-delta wire framing (`BARYXDLT` v1).
//!
//! Designed for bandwidth-constrained networked replication and lockstep/snapshot-interpolation
//! hosts consuming `World2d::moved_bodies()` / `World3d::moved_bodies()`.
//!
//! ## Wire guarantees
//!
//! - **Deterministic quantization**: reuses `verim::quant` dyadic lattice codecs
//!   (`quantize_dyadic_i64` / `dequantize_dyadic_i64`) for positions and velocities, and
//!   smallest-three quaternion packing (`pack_quat_smallest_three_u32` / `u64`) for 3D rotations.
//! - **Canonical ordering & minimal encoding**: body entries and removed IDs are strictly
//!   ascending by `BodyId`, signed deltas use canonical minimal zigzag ULEB128 varints, and
//!   reserved header/entry bits are rejected on decode.
//! - **Authenticated & OOM-hardened**: the 92-byte fixed header carries a 256-bit BLAKE3
//!   checksum over the header prefix and payload, and defensive [`DeltaLimits`] plus wire-length
//!   lower bounds are verified before any `Vec::try_reserve`.

use crate::{
    binary::check_limit,
    binary::{BinaryReader, BinaryWriter, WorldKind},
    error::{BinaryLimitKind, PhysicsError},
    id::BodyId,
    math::{DVec2, DVec3, Quat, Rot2, Vec2, Vec3, atan2},
    quant::{
        dequantize_dyadic_i64, pack_quat_smallest_three_u32, pack_quat_smallest_three_u64,
        quantize_dyadic_i64, unpack_quat_smallest_three_u32, unpack_quat_smallest_three_u64,
    },
};
use alloc::vec::Vec;

/// Fixed 8-byte wire magic for Baryx incremental delta frames.
pub const DELTA_MAGIC: &[u8; 8] = b"BARYXDLT";
/// Major delta framing schema version.
pub const DELTA_SCHEMA_MAJOR: u16 = 1;
/// Minor delta framing schema version.
pub const DELTA_SCHEMA_MINOR: u16 = 0;

/// Fixed header byte size of a `BARYXDLT` v1 frame.
pub const DELTA_HEADER_LEN: usize = 92;

/// Maximum fractional bits supported for dyadic position quantization (`verim::quant`).
pub const MAX_POSITION_FRAC_BITS: u8 = 52;
/// Maximum fractional bits supported for dyadic velocity quantization.
pub const MAX_VELOCITY_FRAC_BITS: u8 = 30;

const ENTRY_HAS_POSITION: u8 = 1 << 0;
const ENTRY_POSITION_IS_DELTA: u8 = 1 << 1;
const ENTRY_HAS_ROTATION: u8 = 1 << 2;
const ENTRY_HAS_LINEAR_VELOCITY: u8 = 1 << 3;
const ENTRY_HAS_ANGULAR_VELOCITY: u8 = 1 << 4;
const ENTRY_SLEEP_SHIFT: u8 = 5;
const ENTRY_TELEPORTED: u8 = 1 << 7;

/// Minimum wire width of one encoded body entry (`u64 BodyId + u8 flags`).
const MIN_BODY_ENTRY_BYTES: usize = 9;
/// Wire width of one removed body handle (`u64 BodyId`).
const REMOVED_BODY_BYTES: usize = 8;

/// Quaternion wire precision used by 3D `BARYXDLT` frames.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QuatPrecision {
    /// Smallest-three 32-bit packing (2-bit index + 3x10-bit signed components).
    #[default]
    Bits32 = 0,
    /// Smallest-three 64-bit packing (2-bit index + 3x20-bit signed components).
    Bits64 = 1,
}

impl QuatPrecision {
    /// Converts a wire byte into a checked [`QuatPrecision`].
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Bits32),
            1 => Some(Self::Bits64),
            _ => None,
        }
    }
}

/// Deterministic quantization settings stored in the `BARYXDLT` v1 frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaQuantConfig {
    /// Dyadic lattice fractional bits for positions (`0..=52`, default `16` = 1/65536 m).
    pub position_frac_bits: u8,
    /// Dyadic lattice fractional bits for linear/angular velocities (`0..=30`, default `12`).
    pub velocity_frac_bits: u8,
    /// Quaternion packing width for 3D frames (ignored for 2D frames, must be `Bits32` in 2D).
    pub quat_precision: QuatPrecision,
}

impl Default for DeltaQuantConfig {
    fn default() -> Self {
        Self {
            position_frac_bits: 16,
            velocity_frac_bits: 12,
            quat_precision: QuatPrecision::Bits32,
        }
    }
}

impl DeltaQuantConfig {
    /// Validates quantization bit widths prior to encoding or decoding.
    pub fn validate(self) -> Result<Self, PhysicsError> {
        if self.position_frac_bits > MAX_POSITION_FRAC_BITS
            || self.velocity_frac_bits > MAX_VELOCITY_FRAC_BITS
        {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(self)
    }
}

/// Defensive bounds enforced before allocating or iterating over untrusted `BARYXDLT` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaLimits {
    /// Maximum number of body-delta entries accepted in one frame.
    pub max_bodies: usize,
    /// Maximum number of removed body handles accepted in one frame.
    pub max_removed: usize,
    /// Maximum total byte length of the complete `BARYXDLT` frame.
    pub max_total_bytes: usize,
}

impl Default for DeltaLimits {
    fn default() -> Self {
        Self {
            max_bodies: 1 << 20,
            max_removed: 1 << 20,
            max_total_bytes: 16 << 20,
        }
    }
}

impl DeltaLimits {
    /// Removes resource ceilings for trusted frames. Wire checks still apply.
    pub const fn unbounded() -> Self {
        Self {
            max_bodies: usize::MAX,
            max_removed: usize::MAX,
            max_total_bytes: usize::MAX,
        }
    }
    /// Checks that the byte budget can accommodate a delta header.
    pub fn validate(self) -> Result<Self, PhysicsError> {
        check_limit(
            BinaryLimitKind::TotalBytes,
            DELTA_HEADER_LEN,
            self.max_total_bytes,
        )?;
        Ok(self)
    }
}

/// Validated metadata header of a `BARYXDLT` v1 frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaHeader {
    /// Major schema version (`1`).
    pub schema_major: u16,
    /// Minor schema version (`0`).
    pub schema_minor: u16,
    /// World dimension and position precision marker.
    pub world_kind: WorldKind,
    /// Quantization settings applied to all body payloads in this frame.
    pub quant: DeltaQuantConfig,
    /// Reserved container flags (`0` in v1).
    pub flags: u32,
    /// Baseline simulation tick this delta applies on top of.
    pub base_tick: u64,
    /// Target simulation tick produced after applying this delta (`>= base_tick`).
    pub target_tick: u64,
    /// Number of updated body records in this frame.
    pub body_count: u64,
    /// Number of removed body handles in this frame.
    pub removed_count: u64,
}

/// Sleep state change encoded in the two lifecycle transition bits of a body delta.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SleepTransition {
    /// Preserve the prior sleep state.
    Unchanged = 0,
    /// Enter sleep.
    Slept = 1,
    /// Leave sleep.
    Woke = 2,
}

impl SleepTransition {
    /// Decode a standalone two-bit tag, rejecting reserved or extraneous bits.
    pub const fn from_bits(bits: u8) -> Result<Self, PhysicsError> {
        match bits {
            0 => Ok(Self::Unchanged),
            1 => Ok(Self::Slept),
            2 => Ok(Self::Woke),
            _ => Err(PhysicsError::BinaryMalformed),
        }
    }

    /// Encode the canonical two-bit tag.
    pub const fn to_bits(self) -> u8 {
        self as u8
    }
}

/// Lifecycle transition flags carried alongside a body delta.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BodyDeltaFlags {
    /// Park the body after applying this update, even if it was asleep at both sample ticks.
    pub went_to_sleep: bool,
    /// The body woke from a sleeping island between `base_tick` and `target_tick`.
    pub woke_up: bool,
    /// The body was explicitly teleported by the host.
    pub teleported: bool,
}

impl BodyDeltaFlags {
    /// Construct flags from a canonical [`SleepTransition`] and teleport marker.
    pub const fn from_transition(transition: SleepTransition, teleported: bool) -> Self {
        Self {
            went_to_sleep: matches!(transition, SleepTransition::Slept),
            woke_up: matches!(transition, SleepTransition::Woke),
            teleported,
        }
    }

    /// Validate and return the canonical [`SleepTransition`], rejecting mutually
    /// exclusive `went_to_sleep && woke_up`.
    pub const fn sleep_transition(self) -> Result<SleepTransition, PhysicsError> {
        match (self.went_to_sleep, self.woke_up) {
            (false, false) => Ok(SleepTransition::Unchanged),
            (true, false) => Ok(SleepTransition::Slept),
            (false, true) => Ok(SleepTransition::Woke),
            (true, true) => Err(PhysicsError::InvalidParameter),
        }
    }
}

/// Exclusive upper magnitude bound (`2^63`) for signed 64-bit dyadic lattice quantization.
const DYADIC_I64_LIMIT: f64 = 9_223_372_036_854_775_808.0;

/// Checked dyadic quantization verifying the scaled finite value fits strictly within
/// `i64::MIN..=i64::MAX` (`[-2^63, 2^63)`) before invoking [`quantize_dyadic_i64`].
///
/// Returns [`PhysicsError::NonFinite`] for `NaN`/infinities, [`PhysicsError::InvalidParameter`]
/// when `frac_bits > MAX_POSITION_FRAC_BITS`, and [`PhysicsError::CapacityExceeded`] when the
/// scaled finite value exceeds the signed 64-bit dyadic lattice range instead of saturating.
#[inline]
pub fn checked_quantize_dyadic_i64(value: f64, frac_bits: u8) -> Result<i64, PhysicsError> {
    if !value.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if frac_bits > MAX_POSITION_FRAC_BITS {
        return Err(PhysicsError::InvalidParameter);
    }
    let fb = u32::from(frac_bits);
    let scale = f64::from_bits(u64::from(1023 + fb) << 52);
    let scaled = value * scale;
    if !scaled.is_finite() || scaled >= DYADIC_I64_LIMIT || scaled < -DYADIC_I64_LIMIT {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok(quantize_dyadic_i64(value, fb))
}

/// Checked dyadic quantization of a finite `f32` onto the signed 64-bit lattice, returning the
/// canonical dequantized `f32` value (`-0.0` canonicalized to `+0.0`).
///
/// Returns [`PhysicsError::NonFinite`] for `NaN`/infinities, [`PhysicsError::InvalidParameter`]
/// when `frac_bits > MAX_POSITION_FRAC_BITS`, and [`PhysicsError::CapacityExceeded`] when the
/// scaled finite value exceeds `i64::MIN..=i64::MAX`.
#[inline]
pub fn checked_quantize_dyadic_f32_canonical(
    value: f32,
    frac_bits: u8,
) -> Result<f32, PhysicsError> {
    let q = checked_quantize_dyadic_i64(f64::from(value), frac_bits)?;
    let dq = dequantize_dyadic_i64(q, u32::from(frac_bits)) as f32;
    Ok(if dq == 0.0 { 0.0 } else { dq })
}

/// Quantized 2D dyadic position payload (either absolute or relative to a baseline lattice point).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeltaPosition2d {
    /// Absolute dyadic lattice coordinates `[qx, qy]` (`q * 2^-position_frac_bits`).
    Absolute([i64; 2]),
    /// Signed dyadic lattice delta `[dqx, dqy]` relative to the baseline body's quantized pose.
    Relative([i64; 2]),
}

impl DeltaPosition2d {
    /// Quantizes an absolute `Vec2` onto the dyadic lattice with `frac_bits`.
    ///
    /// Returns [`PhysicsError::NonFinite`] on non-finite coordinates,
    /// [`PhysicsError::InvalidParameter`] if `frac_bits > MAX_POSITION_FRAC_BITS`, or
    /// [`PhysicsError::CapacityExceeded`] if any scaled coordinate exceeds `i64::MIN..=i64::MAX`.
    #[inline]
    pub fn absolute_vec2(p: Vec2, frac_bits: u8) -> Result<Self, PhysicsError> {
        Self::absolute_dvec2(DVec2::new(f64::from(p.x), f64::from(p.y)), frac_bits)
    }

    /// Quantizes an absolute `DVec2` onto the dyadic lattice with `frac_bits`.
    ///
    /// Returns [`PhysicsError::NonFinite`] on non-finite coordinates,
    /// [`PhysicsError::InvalidParameter`] if `frac_bits > MAX_POSITION_FRAC_BITS`, or
    /// [`PhysicsError::CapacityExceeded`] if any scaled coordinate exceeds `i64::MIN..=i64::MAX`.
    #[inline]
    pub fn absolute_dvec2(p: DVec2, frac_bits: u8) -> Result<Self, PhysicsError> {
        Ok(Self::Absolute([
            checked_quantize_dyadic_i64(p.x, frac_bits)?,
            checked_quantize_dyadic_i64(p.y, frac_bits)?,
        ]))
    }

    /// Quantizes the signed lattice delta from `base` to `current`.
    ///
    /// Validates that both `base` and `current` fit strictly inside the `i64` dyadic lattice
    /// range (returning [`PhysicsError::CapacityExceeded`] rather than silently saturating), and
    /// falls back to [`Self::Absolute`] if the signed difference would overflow `i64`.
    #[inline]
    pub fn relative_dvec2(
        base: DVec2,
        current: DVec2,
        frac_bits: u8,
    ) -> Result<Self, PhysicsError> {
        let b = [
            checked_quantize_dyadic_i64(base.x, frac_bits)?,
            checked_quantize_dyadic_i64(base.y, frac_bits)?,
        ];
        let c = [
            checked_quantize_dyadic_i64(current.x, frac_bits)?,
            checked_quantize_dyadic_i64(current.y, frac_bits)?,
        ];
        match (c[0].checked_sub(b[0]), c[1].checked_sub(b[1])) {
            (Some(dx), Some(dy)) => Ok(Self::Relative([dx, dy])),
            _ => Ok(Self::Absolute(c)),
        }
    }

    /// Applies this quantized position (relative to `base` when [`Self::Relative`]) into a `DVec2`.
    ///
    /// Returns [`PhysicsError::InvalidParameter`] if `frac_bits > MAX_POSITION_FRAC_BITS`,
    /// [`PhysicsError::NonFinite`] if a relative `base` is non-finite, or
    /// [`PhysicsError::CapacityExceeded`] if a relative `base` exceeds the `i64` dyadic lattice.
    #[inline]
    pub fn resolve_dvec2(self, base: DVec2, frac_bits: u8) -> Result<DVec2, PhysicsError> {
        if frac_bits > MAX_POSITION_FRAC_BITS {
            return Err(PhysicsError::InvalidParameter);
        }
        let fb = u32::from(frac_bits);
        let q = match self {
            Self::Absolute(q) => q,
            Self::Relative(d) => {
                let b = [
                    checked_quantize_dyadic_i64(base.x, frac_bits)?,
                    checked_quantize_dyadic_i64(base.y, frac_bits)?,
                ];
                [
                    b[0].checked_add(d[0])
                        .ok_or(PhysicsError::BinaryMalformed)?,
                    b[1].checked_add(d[1])
                        .ok_or(PhysicsError::BinaryMalformed)?,
                ]
            }
        };
        Ok(DVec2::new(
            dequantize_dyadic_i64(q[0], fb),
            dequantize_dyadic_i64(q[1], fb),
        ))
    }

    /// Applies this quantized position into an `f32` `Vec2`.
    #[inline]
    pub fn resolve_vec2(self, base: Vec2, frac_bits: u8) -> Result<Vec2, PhysicsError> {
        let p = self.resolve_dvec2(DVec2::new(f64::from(base.x), f64::from(base.y)), frac_bits)?;
        let out = Vec2::new(p.x as f32, p.y as f32);
        if !out.x.is_finite() || !out.y.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(out)
    }
}

/// Quantized 3D dyadic position payload (either absolute or relative to a baseline lattice point).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeltaPosition3d {
    /// Absolute dyadic lattice coordinates `[qx, qy, qz]` (`q * 2^-position_frac_bits`).
    Absolute([i64; 3]),
    /// Signed dyadic lattice delta `[dqx, dqy, dqz]` relative to the baseline body's quantized pose.
    Relative([i64; 3]),
}

impl DeltaPosition3d {
    /// Quantizes an absolute `Vec3` onto the dyadic lattice with `frac_bits`.
    ///
    /// Returns [`PhysicsError::NonFinite`] on non-finite coordinates,
    /// [`PhysicsError::InvalidParameter`] if `frac_bits > MAX_POSITION_FRAC_BITS`, or
    /// [`PhysicsError::CapacityExceeded`] if any scaled coordinate exceeds `i64::MIN..=i64::MAX`.
    #[inline]
    pub fn absolute_vec3(p: Vec3, frac_bits: u8) -> Result<Self, PhysicsError> {
        Self::absolute_dvec3(
            DVec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z)),
            frac_bits,
        )
    }

    /// Quantizes an absolute `DVec3` onto the dyadic lattice with `frac_bits`.
    ///
    /// Returns [`PhysicsError::NonFinite`] on non-finite coordinates,
    /// [`PhysicsError::InvalidParameter`] if `frac_bits > MAX_POSITION_FRAC_BITS`, or
    /// [`PhysicsError::CapacityExceeded`] if any scaled coordinate exceeds `i64::MIN..=i64::MAX`.
    #[inline]
    pub fn absolute_dvec3(p: DVec3, frac_bits: u8) -> Result<Self, PhysicsError> {
        Ok(Self::Absolute([
            checked_quantize_dyadic_i64(p.x, frac_bits)?,
            checked_quantize_dyadic_i64(p.y, frac_bits)?,
            checked_quantize_dyadic_i64(p.z, frac_bits)?,
        ]))
    }

    /// Quantizes the signed lattice delta from `base` to `current`.
    ///
    /// Validates that both `base` and `current` fit strictly inside the `i64` dyadic lattice
    /// range (returning [`PhysicsError::CapacityExceeded`] rather than silently saturating), and
    /// falls back to [`Self::Absolute`] if any axis difference would overflow `i64`.
    #[inline]
    pub fn relative_dvec3(
        base: DVec3,
        current: DVec3,
        frac_bits: u8,
    ) -> Result<Self, PhysicsError> {
        let b = [
            checked_quantize_dyadic_i64(base.x, frac_bits)?,
            checked_quantize_dyadic_i64(base.y, frac_bits)?,
            checked_quantize_dyadic_i64(base.z, frac_bits)?,
        ];
        let c = [
            checked_quantize_dyadic_i64(current.x, frac_bits)?,
            checked_quantize_dyadic_i64(current.y, frac_bits)?,
            checked_quantize_dyadic_i64(current.z, frac_bits)?,
        ];
        match (
            c[0].checked_sub(b[0]),
            c[1].checked_sub(b[1]),
            c[2].checked_sub(b[2]),
        ) {
            (Some(dx), Some(dy), Some(dz)) => Ok(Self::Relative([dx, dy, dz])),
            _ => Ok(Self::Absolute(c)),
        }
    }

    /// Applies this quantized position (relative to `base` when [`Self::Relative`]) into a `DVec3`.
    ///
    /// Returns [`PhysicsError::InvalidParameter`] if `frac_bits > MAX_POSITION_FRAC_BITS`,
    /// [`PhysicsError::NonFinite`] if a relative `base` is non-finite, or
    /// [`PhysicsError::CapacityExceeded`] if a relative `base` exceeds the `i64` dyadic lattice.
    #[inline]
    pub fn resolve_dvec3(self, base: DVec3, frac_bits: u8) -> Result<DVec3, PhysicsError> {
        if frac_bits > MAX_POSITION_FRAC_BITS {
            return Err(PhysicsError::InvalidParameter);
        }
        let fb = u32::from(frac_bits);
        let q = match self {
            Self::Absolute(q) => q,
            Self::Relative(d) => {
                let b = [
                    checked_quantize_dyadic_i64(base.x, frac_bits)?,
                    checked_quantize_dyadic_i64(base.y, frac_bits)?,
                    checked_quantize_dyadic_i64(base.z, frac_bits)?,
                ];
                [
                    b[0].checked_add(d[0])
                        .ok_or(PhysicsError::BinaryMalformed)?,
                    b[1].checked_add(d[1])
                        .ok_or(PhysicsError::BinaryMalformed)?,
                    b[2].checked_add(d[2])
                        .ok_or(PhysicsError::BinaryMalformed)?,
                ]
            }
        };
        Ok(DVec3::new(
            dequantize_dyadic_i64(q[0], fb),
            dequantize_dyadic_i64(q[1], fb),
            dequantize_dyadic_i64(q[2], fb),
        ))
    }

    /// Applies this quantized position into an `f32` `Vec3`.
    #[inline]
    pub fn resolve_vec3(self, base: Vec3, frac_bits: u8) -> Result<Vec3, PhysicsError> {
        let p = self.resolve_dvec3(
            DVec3::new(f64::from(base.x), f64::from(base.y), f64::from(base.z)),
            frac_bits,
        )?;
        let out = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
        if !out.x.is_finite() || !out.y.is_finite() || !out.z.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(out)
    }
}

/// Canonical packed 3D orientation payload (smallest-three `u32` or `u64`).
///
/// Storing the packed wire bits directly preserves byte-exact decode/re-encode fidelity when
/// forwarding [`DeltaFrame3d`] records without mutating rotations, including on tied or near-tied
/// largest quaternion components such as `(0.5, 0.5, 0.5, 0.5)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeltaRotation3d {
    /// Smallest-three 32-bit packed quaternion (`pack_quat_smallest_three_u32`).
    Packed32(u32),
    /// Smallest-three 64-bit packed quaternion (`pack_quat_smallest_three_u64`).
    Packed64(u64),
}

impl DeltaRotation3d {
    /// Validates and packs a finite [`Quat`] using the requested [`QuatPrecision`].
    #[inline]
    pub fn from_quat(q: Quat, precision: QuatPrecision) -> Result<Self, PhysicsError> {
        if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() || !q.w.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(match precision {
            QuatPrecision::Bits32 => Self::Packed32(pack_quat_smallest_three_u32(q)),
            QuatPrecision::Bits64 => Self::Packed64(pack_quat_smallest_three_u64(q)),
        })
    }

    /// Reconstructs the deterministic unit [`Quat`] from the packed smallest-three bits.
    #[inline]
    pub fn to_quat(self) -> Quat {
        match self {
            Self::Packed32(bits) => unpack_quat_smallest_three_u32(bits),
            Self::Packed64(bits) => unpack_quat_smallest_three_u64(bits),
        }
    }

    /// Returns the wire [`QuatPrecision`] of this packed rotation.
    #[inline]
    pub const fn precision(self) -> QuatPrecision {
        match self {
            Self::Packed32(_) => QuatPrecision::Bits32,
            Self::Packed64(_) => QuatPrecision::Bits64,
        }
    }
}

/// Quantized incremental state update for a single 2D rigid body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyDelta2d {
    /// Stable generational body handle.
    pub body_id: BodyId,
    /// Optional absolute or relative dyadic position update.
    pub position: Option<DeltaPosition2d>,
    /// Optional 2D orientation (packed as a 16-bit angle on wire).
    pub rotation: Option<Rot2>,
    /// Optional linear velocity (quantized onto the dyadic velocity lattice).
    pub linear_velocity: Option<Vec2>,
    /// Optional angular velocity (quantized onto the dyadic velocity lattice).
    pub angular_velocity: Option<f32>,
    /// Lifecycle transition flags (`went_to_sleep`, `woke_up`, `teleported`).
    pub flags: BodyDeltaFlags,
}

/// Quantized incremental state update for a single 3D rigid body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyDelta3d {
    /// Stable generational body handle.
    pub body_id: BodyId,
    /// Optional absolute or relative dyadic position update.
    pub position: Option<DeltaPosition3d>,
    /// Optional 3D orientation (canonical smallest-three packed `u32` or `u64`).
    pub rotation: Option<DeltaRotation3d>,
    /// Optional linear velocity (quantized onto the dyadic velocity lattice).
    pub linear_velocity: Option<Vec3>,
    /// Optional angular velocity (quantized onto the dyadic velocity lattice).
    pub angular_velocity: Option<Vec3>,
    /// Lifecycle transition flags (`went_to_sleep`, `woke_up`, `teleported`).
    pub flags: BodyDeltaFlags,
}

/// Owned 2D incremental delta snapshot ready to encode or apply.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaFrame2d {
    /// Target 2D world kind (`World2d` or `World2dF64`).
    pub world_kind: WorldKind,
    /// Quantization configuration used to encode positions and velocities.
    pub quant: DeltaQuantConfig,
    /// Baseline tick this delta applies on top of.
    pub base_tick: u64,
    /// Target tick after applying this delta (`>= base_tick`).
    pub target_tick: u64,
    /// Strictly ascending body updates.
    pub bodies: Vec<BodyDelta2d>,
    /// Strictly ascending removed body handles (disjoint from `bodies`).
    pub removed_bodies: Vec<BodyId>,
}

impl Default for DeltaFrame2d {
    fn default() -> Self {
        Self {
            world_kind: WorldKind::World2d,
            quant: DeltaQuantConfig::default(),
            base_tick: 0,
            target_tick: 0,
            bodies: Vec::new(),
            removed_bodies: Vec::new(),
        }
    }
}

/// Owned 3D incremental delta snapshot ready to encode or apply.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaFrame3d {
    /// Target 3D world kind (`World3d` or `World3dF64`).
    pub world_kind: WorldKind,
    /// Quantization configuration used to encode positions, rotations, and velocities.
    pub quant: DeltaQuantConfig,
    /// Baseline tick this delta applies on top of.
    pub base_tick: u64,
    /// Target tick after applying this delta (`>= base_tick`).
    pub target_tick: u64,
    /// Strictly ascending body updates.
    pub bodies: Vec<BodyDelta3d>,
    /// Strictly ascending removed body handles (disjoint from `bodies`).
    pub removed_bodies: Vec<BodyId>,
}

impl Default for DeltaFrame3d {
    fn default() -> Self {
        Self {
            world_kind: WorldKind::World3d,
            quant: DeltaQuantConfig::default(),
            base_tick: 0,
            target_tick: 0,
            bodies: Vec::new(),
            removed_bodies: Vec::new(),
        }
    }
}

/// Deterministically packs a 2D rotation into an unsigned 16-bit angle over `[0, 2π)`.
///
/// Code `0` maps bit-identically to [`Rot2::IDENTITY`]. Non-finite or zero inputs encode `0`.
#[inline]
pub fn pack_rot2_u16(rot: Rot2) -> u16 {
    if !rot.cos.is_finite() || !rot.sin.is_finite() {
        return 0;
    }
    let norm_sq = f64::from(rot.cos) * f64::from(rot.cos) + f64::from(rot.sin) * f64::from(rot.sin);
    if !(norm_sq > 0.0 && norm_sq.is_finite()) {
        return 0;
    }
    let angle = f64::from(atan2(rot.sin, rot.cos));
    let turns = angle / core::f64::consts::TAU;
    let rounded = quantize_dyadic_i64(turns * 65_536.0, 0);
    rounded.rem_euclid(65_536) as u16
}

/// Reconstructs a 2D rotation packed by [`pack_rot2_u16`] using `verim`'s deterministic `sin_cos`.
#[inline]
pub fn unpack_rot2_u16(bits: u16) -> Rot2 {
    if bits == 0 {
        return Rot2::IDENTITY;
    }
    let signed = if bits < 32_768 {
        i32::from(bits)
    } else {
        i32::from(bits) - 65_536
    };
    let angle = (f64::from(signed) * (core::f64::consts::TAU / 65_536.0)) as f32;
    Rot2::from_radians(angle)
}

#[inline]
fn zigzag_encode(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
fn zigzag_decode(z: u64) -> i64 {
    ((z >> 1) as i64) ^ (-((z & 1) as i64))
}

/// Writes a canonical minimal ULEB128 varint (`1..=10` bytes).
fn write_varint_u64(w: &mut BinaryWriter<'_>, mut value: u64) -> Result<(), PhysicsError> {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        w.u8(byte)?;
        if value == 0 {
            return Ok(());
        }
    }
}

/// Reads a canonical minimal ULEB128 varint, rejecting overlong or overflowing encodings.
fn read_varint_u64(r: &mut BinaryReader<'_>) -> Result<u64, PhysicsError> {
    let mut value = 0u64;
    let mut shift = 0u32;
    for i in 0..10 {
        let byte = r.u8()?;
        let low = u64::from(byte & 0x7f);
        if i == 9 && byte > 1 {
            // 10th byte may only carry bit 63 (0x01) with continuation bit cleared.
            return Err(PhysicsError::BinaryMalformed);
        }
        if i > 0 && byte == 0 {
            // Reject non-canonical trailing zero continuation bytes.
            return Err(PhysicsError::BinaryMalformed);
        }
        value |= low << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
        shift += 7;
    }
    Err(PhysicsError::BinaryMalformed)
}

#[inline]
fn write_signed_varint(w: &mut BinaryWriter<'_>, value: i64) -> Result<(), PhysicsError> {
    write_varint_u64(w, zigzag_encode(value))
}

#[inline]
fn read_signed_varint(r: &mut BinaryReader<'_>) -> Result<i64, PhysicsError> {
    Ok(zigzag_decode(read_varint_u64(r)?))
}

#[inline]
fn write_quant_f32(w: &mut BinaryWriter<'_>, v: f32, frac_bits: u8) -> Result<(), PhysicsError> {
    let q = checked_quantize_dyadic_i64(f64::from(v), frac_bits)?;
    write_signed_varint(w, q)
}

#[inline]
fn read_quant_f32(r: &mut BinaryReader<'_>, frac_bits: u8) -> Result<f32, PhysicsError> {
    let q = read_signed_varint(r)?;
    let raw = dequantize_dyadic_i64(q, u32::from(frac_bits)) as f32;
    if !raw.is_finite() {
        return Err(PhysicsError::BinaryMalformed);
    }
    let v = if raw == 0.0 { 0.0 } else { raw };
    if checked_quantize_dyadic_i64(f64::from(v), frac_bits) != Ok(q) {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(v)
}

#[inline]
fn body_id_from_raw(raw: u64) -> BodyId {
    BodyId::from_raw((raw >> 32) as u32, raw as u32)
}

fn validate_sorted_disjoint(
    bodies: impl Iterator<Item = BodyId>,
    removed: &[BodyId],
) -> Result<(), PhysicsError> {
    let mut prev_removed: Option<BodyId> = None;
    for &id in removed {
        if prev_removed.is_some_and(|p| id <= p) {
            return Err(PhysicsError::InvalidParameter);
        }
        prev_removed = Some(id);
    }
    let mut prev_body: Option<BodyId> = None;
    for id in bodies {
        if prev_body.is_some_and(|p| id <= p) {
            return Err(PhysicsError::InvalidParameter);
        }
        if removed.binary_search(&id).is_ok() {
            return Err(PhysicsError::InvalidParameter);
        }
        prev_body = Some(id);
    }
    Ok(())
}

fn finalize_delta_frame(
    out: &mut Vec<u8>,
    header: DeltaHeader,
    payload: &[u8],
) -> Result<(), PhysicsError> {
    let total = DELTA_HEADER_LEN
        .checked_add(payload.len())
        .ok_or(PhysicsError::CapacityExceeded)?;
    // Complete all fallible work before replacing the caller's last valid packet.
    out.try_reserve(total.saturating_sub(out.len()))
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    out.clear();
    out.extend_from_slice(DELTA_MAGIC);
    out.extend_from_slice(&header.schema_major.to_le_bytes());
    out.extend_from_slice(&header.schema_minor.to_le_bytes());
    out.push(header.world_kind as u8);
    out.push(header.quant.position_frac_bits);
    out.push(header.quant.velocity_frac_bits);
    out.push(header.quant.quat_precision as u8);
    out.extend_from_slice(&header.flags.to_le_bytes());
    out.extend_from_slice(&header.base_tick.to_le_bytes());
    out.extend_from_slice(&header.target_tick.to_le_bytes());
    out.extend_from_slice(&header.body_count.to_le_bytes());
    out.extend_from_slice(&header.removed_count.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&[0u8; 32]);
    out.extend_from_slice(payload);

    let mut hasher = blake3::Hasher::new();
    hasher.update(&out[..60]);
    hasher.update(payload);
    out[60..DELTA_HEADER_LEN].copy_from_slice(hasher.finalize().as_bytes());

    Ok(())
}

/// Validates and parses only the authenticated header + payload slice of a `BARYXDLT` v1 frame.
pub fn decode_delta_header(
    bytes: &[u8],
    limits: DeltaLimits,
) -> Result<(DeltaHeader, &[u8]), PhysicsError> {
    check_limit(
        BinaryLimitKind::TotalBytes,
        bytes.len(),
        limits.max_total_bytes,
    )?;
    if bytes.len() < DELTA_HEADER_LEN || &bytes[..8] != DELTA_MAGIC {
        return Err(PhysicsError::BinaryMalformed);
    }

    let mut r = BinaryReader::new(bytes);
    if r.bytes(8)? != DELTA_MAGIC {
        return Err(PhysicsError::BinaryMalformed);
    }
    let schema_major = r.u16()?;
    let schema_minor = r.u16()?;
    if schema_major != DELTA_SCHEMA_MAJOR || schema_minor != DELTA_SCHEMA_MINOR {
        return Err(PhysicsError::BinarySchema);
    }
    let world_kind = WorldKind::from_u8(r.u8()?)?;
    let position_frac_bits = r.u8()?;
    let velocity_frac_bits = r.u8()?;
    let quat_precision = QuatPrecision::from_u8(r.u8()?).ok_or(PhysicsError::BinarySchema)?;
    if position_frac_bits > MAX_POSITION_FRAC_BITS || velocity_frac_bits > MAX_VELOCITY_FRAC_BITS {
        return Err(PhysicsError::BinaryMalformed);
    }
    let flags = r.u32()?;
    if flags != 0 {
        return Err(PhysicsError::BinarySchema);
    }
    let base_tick = r.u64()?;
    let target_tick = r.u64()?;
    if target_tick < base_tick {
        return Err(PhysicsError::BinaryMalformed);
    }
    let body_count = r.u64()?;
    let removed_count = r.u64()?;
    let payload_len = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
    let checksum = r.bytes(32)?;
    if payload_len != bytes.len().saturating_sub(DELTA_HEADER_LEN) {
        return Err(PhysicsError::BinaryMalformed);
    }

    let payload = &bytes[DELTA_HEADER_LEN..];
    let mut hasher = blake3::Hasher::new();
    hasher.update(&bytes[..60]);
    hasher.update(payload);
    if hasher.finalize().as_bytes() != checksum {
        return Err(PhysicsError::BinaryChecksum);
    }

    let body_usize = usize::try_from(body_count).map_err(|_| PhysicsError::CapacityExceeded)?;
    let removed_usize =
        usize::try_from(removed_count).map_err(|_| PhysicsError::CapacityExceeded)?;
    check_limit(BinaryLimitKind::Bodies, body_usize, limits.max_bodies)?;
    check_limit(
        BinaryLimitKind::RemovedBodies,
        removed_usize,
        limits.max_removed,
    )?;

    // Check both arrays against one payload before reserving either, even
    // when trusted callers disable all configured ceilings.
    if body_usize > payload.len() / MIN_BODY_ENTRY_BYTES
        || removed_usize > (payload.len() - body_usize * MIN_BODY_ENTRY_BYTES) / REMOVED_BODY_BYTES
    {
        return Err(PhysicsError::BinaryMalformed);
    }

    let quant = DeltaQuantConfig {
        position_frac_bits,
        velocity_frac_bits,
        quat_precision,
    };
    Ok((
        DeltaHeader {
            schema_major,
            schema_minor,
            world_kind,
            quant,
            flags,
            base_tick,
            target_tick,
            body_count,
            removed_count,
        },
        payload,
    ))
}

fn entry_flags_byte(
    has_pos: bool,
    pos_is_delta: bool,
    has_rot: bool,
    has_lin_vel: bool,
    has_ang_vel: bool,
    flags: BodyDeltaFlags,
) -> Result<u8, PhysicsError> {
    let transition = flags.sleep_transition()?;
    let mut b = 0u8;
    if has_pos {
        b |= ENTRY_HAS_POSITION;
        if pos_is_delta {
            b |= ENTRY_POSITION_IS_DELTA;
        }
    }
    if has_rot {
        b |= ENTRY_HAS_ROTATION;
    }
    if has_lin_vel {
        b |= ENTRY_HAS_LINEAR_VELOCITY;
    }
    if has_ang_vel {
        b |= ENTRY_HAS_ANGULAR_VELOCITY;
    }
    b |= transition.to_bits() << ENTRY_SLEEP_SHIFT;
    if flags.teleported {
        b |= ENTRY_TELEPORTED;
    }
    Ok(b)
}

/// Encodes a [`DeltaFrame2d`] into a BLAKE3-authenticated `BARYXDLT` v1 byte buffer.
///
/// The output buffer `out` is replaced atomically only after full validation succeeds.
/// Returns [`PhysicsError::CapacityExceeded`] if any finite velocity exceeds the `i64` dyadic
/// velocity lattice at `frame.quant.velocity_frac_bits`.
pub fn encode_delta_2d(frame: &DeltaFrame2d, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
    encode_delta_2d_into(frame, &mut Vec::new(), out)
}

/// Encode using caller-owned payload scratch. Reuses both capacities after
/// warm-up and leaves the output untouched on error.
pub fn encode_delta_2d_into(
    frame: &DeltaFrame2d,
    payload: &mut Vec<u8>,
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    if !matches!(frame.world_kind, WorldKind::World2d | WorldKind::World2dF64) {
        return Err(PhysicsError::InvalidParameter);
    }
    if frame.target_tick < frame.base_tick {
        return Err(PhysicsError::InvalidParameter);
    }
    let mut quant = frame.quant.validate()?;
    // 2D frames always encode quat_precision as canonical Bits32 (0).
    quant.quat_precision = QuatPrecision::Bits32;
    validate_sorted_disjoint(
        frame.bodies.iter().map(|b| b.body_id),
        &frame.removed_bodies,
    )?;

    payload.clear();
    {
        let mut w = BinaryWriter::new(payload);
        for b in &frame.bodies {
            w.u64(b.body_id.raw())?;
            let (has_pos, pos_is_delta) = match b.position {
                Some(DeltaPosition2d::Absolute(_)) => (true, false),
                Some(DeltaPosition2d::Relative(_)) => (true, true),
                None => (false, false),
            };
            let ef = entry_flags_byte(
                has_pos,
                pos_is_delta,
                b.rotation.is_some(),
                b.linear_velocity.is_some(),
                b.angular_velocity.is_some(),
                b.flags,
            )?;
            w.u8(ef)?;
            if let Some(pos) = b.position {
                let coords = match pos {
                    DeltaPosition2d::Absolute(q) | DeltaPosition2d::Relative(q) => q,
                };
                write_signed_varint(&mut w, coords[0])?;
                write_signed_varint(&mut w, coords[1])?;
            }
            if let Some(rot) = b.rotation {
                if !rot.cos.is_finite() || !rot.sin.is_finite() {
                    return Err(PhysicsError::NonFinite);
                }
                w.u16(pack_rot2_u16(rot))?;
            }
            if let Some(v) = b.linear_velocity {
                write_quant_f32(&mut w, v.x, quant.velocity_frac_bits)?;
                write_quant_f32(&mut w, v.y, quant.velocity_frac_bits)?;
            }
            if let Some(av) = b.angular_velocity {
                write_quant_f32(&mut w, av, quant.velocity_frac_bits)?;
            }
        }
        for &id in &frame.removed_bodies {
            w.u64(id.raw())?;
        }
    }

    finalize_delta_frame(
        out,
        DeltaHeader {
            schema_major: DELTA_SCHEMA_MAJOR,
            schema_minor: DELTA_SCHEMA_MINOR,
            world_kind: frame.world_kind,
            quant,
            flags: 0,
            base_tick: frame.base_tick,
            target_tick: frame.target_tick,
            body_count: frame.bodies.len() as u64,
            removed_count: frame.removed_bodies.len() as u64,
        },
        payload,
    )
}

/// Validates and decodes an untrusted 2D `BARYXDLT` v1 frame under explicit [`DeltaLimits`].
pub fn decode_delta_2d(bytes: &[u8], limits: DeltaLimits) -> Result<DeltaFrame2d, PhysicsError> {
    let mut frame = DeltaFrame2d::default();
    decode_delta_2d_into(bytes, limits, &mut frame)?;
    Ok(frame)
}

/// Validates and decodes an untrusted 2D `BARYXDLT` v1 frame into caller-owned storage `out`.
///
/// Reuses `out.bodies` and `out.removed_bodies` capacity across calls so steady-state decoding
/// performs zero heap allocations once warmed up. Contents of `out` are unspecified on error.
pub fn decode_delta_2d_into(
    bytes: &[u8],
    limits: DeltaLimits,
    out: &mut DeltaFrame2d,
) -> Result<(), PhysicsError> {
    let (header, payload) = decode_delta_header(bytes, limits)?;
    if !matches!(
        header.world_kind,
        WorldKind::World2d | WorldKind::World2dF64
    ) || header.quant.quat_precision != QuatPrecision::Bits32
    {
        return Err(PhysicsError::BinarySchema);
    }

    let body_count = header.body_count as usize;
    let removed_count = header.removed_count as usize;
    out.bodies.clear();
    out.bodies
        .try_reserve(body_count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    out.removed_bodies.clear();
    out.removed_bodies
        .try_reserve(removed_count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;

    let mut r = BinaryReader::new(payload);
    let mut prev_body: Option<BodyId> = None;
    for _ in 0..body_count {
        let body_id = body_id_from_raw(r.u64()?);
        if prev_body.is_some_and(|p| body_id <= p) {
            return Err(PhysicsError::BinaryMalformed);
        }
        prev_body = Some(body_id);

        let ef = r.u8()?;
        if ef & ENTRY_POSITION_IS_DELTA != 0 && ef & ENTRY_HAS_POSITION == 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let sleep_transition = SleepTransition::from_bits((ef >> ENTRY_SLEEP_SHIFT) & 0b11)?;
        let position = if ef & ENTRY_HAS_POSITION != 0 {
            let x = read_signed_varint(&mut r)?;
            let y = read_signed_varint(&mut r)?;
            Some(if ef & ENTRY_POSITION_IS_DELTA != 0 {
                DeltaPosition2d::Relative([x, y])
            } else {
                DeltaPosition2d::Absolute([x, y])
            })
        } else {
            None
        };
        let rotation = if ef & ENTRY_HAS_ROTATION != 0 {
            Some(unpack_rot2_u16(r.u16()?))
        } else {
            None
        };
        let linear_velocity = if ef & ENTRY_HAS_LINEAR_VELOCITY != 0 {
            let vx = read_quant_f32(&mut r, header.quant.velocity_frac_bits)?;
            let vy = read_quant_f32(&mut r, header.quant.velocity_frac_bits)?;
            Some(Vec2::new(vx, vy))
        } else {
            None
        };
        let angular_velocity = if ef & ENTRY_HAS_ANGULAR_VELOCITY != 0 {
            Some(read_quant_f32(&mut r, header.quant.velocity_frac_bits)?)
        } else {
            None
        };
        out.bodies.push(BodyDelta2d {
            body_id,
            position,
            rotation,
            linear_velocity,
            angular_velocity,
            flags: BodyDeltaFlags::from_transition(sleep_transition, ef & ENTRY_TELEPORTED != 0),
        });
    }

    let mut prev_removed: Option<BodyId> = None;
    for _ in 0..removed_count {
        let id = body_id_from_raw(r.u64()?);
        if prev_removed.is_some_and(|p| id <= p) {
            return Err(PhysicsError::BinaryMalformed);
        }
        if out.bodies.binary_search_by_key(&id, |b| b.body_id).is_ok() {
            return Err(PhysicsError::BinaryMalformed);
        }
        prev_removed = Some(id);
        out.removed_bodies.push(id);
    }

    if r.remaining() != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }

    out.world_kind = header.world_kind;
    out.quant = header.quant;
    out.base_tick = header.base_tick;
    out.target_tick = header.target_tick;
    Ok(())
}

/// Encodes a [`DeltaFrame3d`] into a BLAKE3-authenticated `BARYXDLT` v1 byte buffer.
///
/// The output buffer `out` is replaced atomically only after full validation succeeds.
/// Returns [`PhysicsError::CapacityExceeded`] if any finite velocity exceeds the `i64` dyadic
/// velocity lattice at `frame.quant.velocity_frac_bits`, or [`PhysicsError::InvalidParameter`]
/// if a packed rotation does not match `frame.quant.quat_precision` or sets reserved bits.
pub fn encode_delta_3d(frame: &DeltaFrame3d, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
    encode_delta_3d_into(frame, &mut Vec::new(), out)
}

/// Encode using caller-owned payload scratch. Reuses both capacities after
/// warm-up and leaves the output untouched on error.
pub fn encode_delta_3d_into(
    frame: &DeltaFrame3d,
    payload: &mut Vec<u8>,
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    if !matches!(frame.world_kind, WorldKind::World3d | WorldKind::World3dF64) {
        return Err(PhysicsError::InvalidParameter);
    }
    if frame.target_tick < frame.base_tick {
        return Err(PhysicsError::InvalidParameter);
    }
    let quant = frame.quant.validate()?;
    validate_sorted_disjoint(
        frame.bodies.iter().map(|b| b.body_id),
        &frame.removed_bodies,
    )?;

    payload.clear();
    {
        let mut w = BinaryWriter::new(payload);
        for b in &frame.bodies {
            w.u64(b.body_id.raw())?;
            let (has_pos, pos_is_delta) = match b.position {
                Some(DeltaPosition3d::Absolute(_)) => (true, false),
                Some(DeltaPosition3d::Relative(_)) => (true, true),
                None => (false, false),
            };
            let ef = entry_flags_byte(
                has_pos,
                pos_is_delta,
                b.rotation.is_some(),
                b.linear_velocity.is_some(),
                b.angular_velocity.is_some(),
                b.flags,
            )?;
            w.u8(ef)?;
            if let Some(pos) = b.position {
                let coords = match pos {
                    DeltaPosition3d::Absolute(q) | DeltaPosition3d::Relative(q) => q,
                };
                write_signed_varint(&mut w, coords[0])?;
                write_signed_varint(&mut w, coords[1])?;
                write_signed_varint(&mut w, coords[2])?;
            }
            if let Some(rot) = b.rotation {
                match (quant.quat_precision, rot) {
                    (QuatPrecision::Bits32, DeltaRotation3d::Packed32(word)) => w.u32(word)?,
                    (QuatPrecision::Bits64, DeltaRotation3d::Packed64(word)) => {
                        if word >> 62 != 0 {
                            return Err(PhysicsError::InvalidParameter);
                        }
                        w.u64(word)?;
                    }
                    _ => return Err(PhysicsError::InvalidParameter),
                }
            }
            if let Some(v) = b.linear_velocity {
                write_quant_f32(&mut w, v.x, quant.velocity_frac_bits)?;
                write_quant_f32(&mut w, v.y, quant.velocity_frac_bits)?;
                write_quant_f32(&mut w, v.z, quant.velocity_frac_bits)?;
            }
            if let Some(av) = b.angular_velocity {
                write_quant_f32(&mut w, av.x, quant.velocity_frac_bits)?;
                write_quant_f32(&mut w, av.y, quant.velocity_frac_bits)?;
                write_quant_f32(&mut w, av.z, quant.velocity_frac_bits)?;
            }
        }
        for &id in &frame.removed_bodies {
            w.u64(id.raw())?;
        }
    }

    finalize_delta_frame(
        out,
        DeltaHeader {
            schema_major: DELTA_SCHEMA_MAJOR,
            schema_minor: DELTA_SCHEMA_MINOR,
            world_kind: frame.world_kind,
            quant,
            flags: 0,
            base_tick: frame.base_tick,
            target_tick: frame.target_tick,
            body_count: frame.bodies.len() as u64,
            removed_count: frame.removed_bodies.len() as u64,
        },
        payload,
    )
}

/// Validates and decodes an untrusted 3D `BARYXDLT` v1 frame under explicit [`DeltaLimits`].
pub fn decode_delta_3d(bytes: &[u8], limits: DeltaLimits) -> Result<DeltaFrame3d, PhysicsError> {
    let mut frame = DeltaFrame3d::default();
    decode_delta_3d_into(bytes, limits, &mut frame)?;
    Ok(frame)
}

/// Validates and decodes an untrusted 3D `BARYXDLT` v1 frame into caller-owned storage `out`.
///
/// Reuses `out.bodies` and `out.removed_bodies` capacity across calls so steady-state decoding
/// performs zero heap allocations once warmed up. Contents of `out` are unspecified on error.
pub fn decode_delta_3d_into(
    bytes: &[u8],
    limits: DeltaLimits,
    out: &mut DeltaFrame3d,
) -> Result<(), PhysicsError> {
    let (header, payload) = decode_delta_header(bytes, limits)?;
    if !matches!(
        header.world_kind,
        WorldKind::World3d | WorldKind::World3dF64
    ) {
        return Err(PhysicsError::BinarySchema);
    }

    let body_count = header.body_count as usize;
    let removed_count = header.removed_count as usize;
    out.bodies.clear();
    out.bodies
        .try_reserve(body_count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    out.removed_bodies.clear();
    out.removed_bodies
        .try_reserve(removed_count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;

    let mut r = BinaryReader::new(payload);
    let mut prev_body: Option<BodyId> = None;
    for _ in 0..body_count {
        let body_id = body_id_from_raw(r.u64()?);
        if prev_body.is_some_and(|p| body_id <= p) {
            return Err(PhysicsError::BinaryMalformed);
        }
        prev_body = Some(body_id);

        let ef = r.u8()?;
        if ef & ENTRY_POSITION_IS_DELTA != 0 && ef & ENTRY_HAS_POSITION == 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let sleep_transition = SleepTransition::from_bits((ef >> ENTRY_SLEEP_SHIFT) & 0b11)?;
        let position = if ef & ENTRY_HAS_POSITION != 0 {
            let x = read_signed_varint(&mut r)?;
            let y = read_signed_varint(&mut r)?;
            let z = read_signed_varint(&mut r)?;
            Some(if ef & ENTRY_POSITION_IS_DELTA != 0 {
                DeltaPosition3d::Relative([x, y, z])
            } else {
                DeltaPosition3d::Absolute([x, y, z])
            })
        } else {
            None
        };
        let rotation = if ef & ENTRY_HAS_ROTATION != 0 {
            Some(match header.quant.quat_precision {
                QuatPrecision::Bits32 => DeltaRotation3d::Packed32(r.u32()?),
                QuatPrecision::Bits64 => {
                    let word = r.u64()?;
                    // Top two reserved bits must be zero in canonical 64-bit smallest-three output.
                    if word >> 62 != 0 {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    DeltaRotation3d::Packed64(word)
                }
            })
        } else {
            None
        };
        let linear_velocity = if ef & ENTRY_HAS_LINEAR_VELOCITY != 0 {
            let vx = read_quant_f32(&mut r, header.quant.velocity_frac_bits)?;
            let vy = read_quant_f32(&mut r, header.quant.velocity_frac_bits)?;
            let vz = read_quant_f32(&mut r, header.quant.velocity_frac_bits)?;
            Some(Vec3::new(vx, vy, vz))
        } else {
            None
        };
        let angular_velocity = if ef & ENTRY_HAS_ANGULAR_VELOCITY != 0 {
            let ax = read_quant_f32(&mut r, header.quant.velocity_frac_bits)?;
            let ay = read_quant_f32(&mut r, header.quant.velocity_frac_bits)?;
            let az = read_quant_f32(&mut r, header.quant.velocity_frac_bits)?;
            Some(Vec3::new(ax, ay, az))
        } else {
            None
        };
        out.bodies.push(BodyDelta3d {
            body_id,
            position,
            rotation,
            linear_velocity,
            angular_velocity,
            flags: BodyDeltaFlags::from_transition(sleep_transition, ef & ENTRY_TELEPORTED != 0),
        });
    }

    let mut prev_removed: Option<BodyId> = None;
    for _ in 0..removed_count {
        let id = body_id_from_raw(r.u64()?);
        if prev_removed.is_some_and(|p| id <= p) {
            return Err(PhysicsError::BinaryMalformed);
        }
        if out.bodies.binary_search_by_key(&id, |b| b.body_id).is_ok() {
            return Err(PhysicsError::BinaryMalformed);
        }
        prev_removed = Some(id);
        out.removed_bodies.push(id);
    }

    if r.remaining() != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }

    out.world_kind = header.world_kind;
    out.quant = header.quant;
    out.base_tick = header.base_tick;
    out.target_tick = header.target_tick;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn roundtrip_3d_relative_and_absolute_deltas_with_both_quat_precisions() {
        for precision in [QuatPrecision::Bits32, QuatPrecision::Bits64] {
            let quant = DeltaQuantConfig {
                position_frac_bits: 16,
                velocity_frac_bits: 12,
                quat_precision: precision,
            };
            let base = DVec3::new(100_000.25, -42.5, 999.125);
            let moved = DVec3::new(100_000.265625, -42.484375, 999.140625);
            let q = Quat::from_axis_angle(Vec3::Y, 0.75);

            let frame = DeltaFrame3d {
                world_kind: WorldKind::World3dF64,
                quant,
                base_tick: 120,
                target_tick: 121,
                bodies: vec![
                    BodyDelta3d {
                        body_id: BodyId::from_raw(0, 1),
                        position: Some(
                            DeltaPosition3d::relative_dvec3(base, moved, quant.position_frac_bits)
                                .unwrap(),
                        ),
                        rotation: Some(DeltaRotation3d::from_quat(q, precision).unwrap()),
                        linear_velocity: Some(Vec3::new(1.5, -0.25, 0.0)),
                        angular_velocity: Some(Vec3::new(0.0, 0.5, -0.125)),
                        flags: BodyDeltaFlags {
                            went_to_sleep: false,
                            woke_up: true,
                            teleported: false,
                        },
                    },
                    BodyDelta3d {
                        body_id: BodyId::from_raw(3, 2),
                        position: Some(
                            DeltaPosition3d::absolute_vec3(
                                Vec3::new(-3.0, 4.5, 5.25),
                                quant.position_frac_bits,
                            )
                            .unwrap(),
                        ),
                        rotation: Some(
                            DeltaRotation3d::from_quat(Quat::IDENTITY, precision).unwrap(),
                        ),
                        linear_velocity: None,
                        angular_velocity: None,
                        flags: BodyDeltaFlags {
                            went_to_sleep: true,
                            woke_up: false,
                            teleported: true,
                        },
                    },
                ],
                removed_bodies: vec![BodyId::from_raw(1, 1), BodyId::from_raw(7, 3)],
            };

            let mut bytes = Vec::new();
            encode_delta_3d(&frame, &mut bytes).unwrap();
            assert!(bytes.starts_with(DELTA_MAGIC));

            let decoded = decode_delta_3d(&bytes, DeltaLimits::default()).unwrap();
            assert_eq!(decoded.world_kind, WorldKind::World3dF64);
            assert_eq!(decoded.quant, quant);
            assert_eq!(decoded.base_tick, 120);
            assert_eq!(decoded.target_tick, 121);
            assert_eq!(decoded.removed_bodies, frame.removed_bodies);
            assert_eq!(decoded.bodies.len(), 2);

            // Relative dyadic delta resolves bit-identically on exact dyadic points.
            let resolved = decoded.bodies[0]
                .position
                .unwrap()
                .resolve_dvec3(base, quant.position_frac_bits)
                .unwrap();
            assert_eq!(resolved, moved);

            // Rotation matches smallest-three precision bound.
            let dq = decoded.bodies[0].rotation.unwrap().to_quat();
            let dot = crate::math::abs_f32(q.dot(dq));
            let min_dot = match precision {
                QuatPrecision::Bits32 => 0.9999,
                QuatPrecision::Bits64 => 0.9999999,
            };
            assert!(dot > min_dot, "quat precision {precision:?} dot={dot}");
            assert_eq!(
                decoded.bodies[0].linear_velocity,
                Some(Vec3::new(1.5, -0.25, 0.0))
            );
            assert_eq!(
                decoded.bodies[0].angular_velocity,
                Some(Vec3::new(0.0, 0.5, -0.125))
            );
            assert_eq!(decoded.bodies[0].flags, frame.bodies[0].flags);

            // Re-encoding decoded frame must be byte-for-byte canonical.
            let mut reencoded = Vec::new();
            encode_delta_3d(&decoded, &mut reencoded).unwrap();
            assert_eq!(bytes, reencoded);
        }
    }

    #[test]
    fn roundtrip_2d_delta_and_rot2_packing() {
        assert_eq!(pack_rot2_u16(Rot2::IDENTITY), 0);
        assert_eq!(unpack_rot2_u16(0), Rot2::IDENTITY);
        assert_eq!(
            pack_rot2_u16(Rot2 {
                cos: f32::NAN,
                sin: 0.0
            }),
            0
        );

        let quant = DeltaQuantConfig::default();
        let base = Vec2::new(10.0, -5.0);
        let next = Vec2::new(10.125, -4.875);
        let rot = Rot2::from_radians(1.2345);
        let frame = DeltaFrame2d {
            world_kind: WorldKind::World2d,
            quant,
            base_tick: 10,
            target_tick: 12,
            bodies: vec![BodyDelta2d {
                body_id: BodyId::from_raw(2, 1),
                position: Some(
                    DeltaPosition2d::relative_dvec2(
                        DVec2::new(f64::from(base.x), f64::from(base.y)),
                        DVec2::new(f64::from(next.x), f64::from(next.y)),
                        quant.position_frac_bits,
                    )
                    .unwrap(),
                ),
                rotation: Some(rot),
                linear_velocity: Some(Vec2::new(3.5, -2.25)),
                angular_velocity: Some(-1.5),
                flags: BodyDeltaFlags::default(),
            }],
            removed_bodies: vec![BodyId::from_raw(5, 1)],
        };
        let mut bytes = Vec::new();
        encode_delta_2d(&frame, &mut bytes).unwrap();
        let decoded = decode_delta_2d(&bytes, DeltaLimits::default()).unwrap();
        assert_eq!(
            decoded.bodies[0]
                .position
                .unwrap()
                .resolve_vec2(base, quant.position_frac_bits)
                .unwrap(),
            next
        );
        let dr = decoded.bodies[0].rotation.unwrap();
        assert!(crate::math::abs_f32(dr.cos - rot.cos) < 1e-4);
        assert!(crate::math::abs_f32(dr.sin - rot.sin) < 1e-4);
        assert_eq!(
            decoded.bodies[0].linear_velocity,
            Some(Vec2::new(3.5, -2.25))
        );
        assert_eq!(decoded.bodies[0].angular_velocity, Some(-1.5));
        assert_eq!(decoded.removed_bodies, vec![BodyId::from_raw(5, 1)]);
    }

    #[test]
    fn checksum_tamper_limits_and_malformed_inputs_are_rejected() {
        let frame = DeltaFrame3d {
            world_kind: WorldKind::World3d,
            quant: DeltaQuantConfig::default(),
            base_tick: 1,
            target_tick: 2,
            bodies: vec![BodyDelta3d {
                body_id: BodyId::from_raw(0, 1),
                position: Some(DeltaPosition3d::Relative([1, -2, 3])),
                rotation: None,
                linear_velocity: None,
                angular_velocity: None,
                flags: BodyDeltaFlags::default(),
            }],
            removed_bodies: vec![],
        };
        let mut bytes = Vec::new();
        encode_delta_3d(&frame, &mut bytes).unwrap();

        // Any flipped bit trips BLAKE3 checksum.
        let mut bad = bytes.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x01;
        assert_eq!(
            decode_delta_3d(&bad, DeltaLimits::default()),
            Err(PhysicsError::BinaryChecksum)
        );

        // Wrong dimension decoder rejects with BinarySchema.
        assert_eq!(
            decode_delta_2d(&bytes, DeltaLimits::default()),
            Err(PhysicsError::BinarySchema)
        );

        // Tight limits reject before allocating.
        assert_eq!(
            decode_delta_3d(
                &bytes,
                DeltaLimits {
                    max_bodies: 0,
                    ..DeltaLimits::default()
                }
            ),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Bodies,
                limit: 0,
                requested: frame.bodies.len()
            })
        );
        assert_eq!(
            decode_delta_3d(
                &bytes,
                DeltaLimits {
                    max_total_bytes: bytes.len() - 1,
                    ..DeltaLimits::default()
                }
            ),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::TotalBytes,
                limit: bytes.len() - 1,
                requested: bytes.len()
            })
        );

        // Unsorted or overlapping body/removed lists are rejected at encode time.
        let dup = DeltaFrame3d {
            removed_bodies: vec![BodyId::from_raw(0, 1)],
            ..frame.clone()
        };
        let mut out = Vec::new();
        assert_eq!(
            encode_delta_3d(&dup, &mut out),
            Err(PhysicsError::InvalidParameter)
        );
        assert!(out.is_empty());

        // Non-canonical varint (overlong 0x80 0x00) is rejected.
        let mut r = BinaryReader::new(&[0x80, 0x00]);
        assert_eq!(read_varint_u64(&mut r), Err(PhysicsError::BinaryMalformed));
    }

    #[test]
    fn out_of_range_finite_positions_and_velocities_return_error_never_saturate() {
        // Exact Codex counterexample: at position_frac_bits = 52, 2^63 / 2^52 = 2048.0, so
        // moving from 3000.0 to 3001.0 must fail instead of silently encoding a 0 delta.
        assert_eq!(
            DeltaPosition3d::relative_dvec3(
                DVec3::new(3000.0, 0.0, 0.0),
                DVec3::new(3001.0, 0.0, 0.0),
                52,
            ),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(
            DeltaPosition2d::relative_dvec2(DVec2::new(3000.0, 0.0), DVec2::new(3001.0, 0.0), 52),
            Err(PhysicsError::CapacityExceeded)
        );
        // Exact boundary checks at frac_bits = 52: +2048.0 overflows i64::MAX (2^63 - 1),
        // while -2048.0 equals i64::MIN (-2^63) exactly and the next f64 below -2048.0 fails.
        assert_eq!(
            DeltaPosition3d::absolute_dvec3(DVec3::new(2048.0, 0.0, 0.0), 52),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(
            DeltaPosition3d::absolute_dvec3(DVec3::new(-2048.0, 0.0, 0.0), 52),
            Ok(DeltaPosition3d::Absolute([i64::MIN, 0, 0]))
        );
        assert_eq!(
            DeltaPosition3d::absolute_dvec3(
                DVec3::new(f64::from_bits((-2048.0_f64).to_bits() + 1), 0.0, 0.0),
                52
            ),
            Err(PhysicsError::CapacityExceeded)
        );
        // Resolve with an out-of-range relative baseline must also fail.
        assert_eq!(
            DeltaPosition3d::Relative([1, 0, 0]).resolve_dvec3(DVec3::new(3000.0, 0.0, 0.0), 52),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(
            DeltaPosition2d::Relative([1, 0]).resolve_dvec2(DVec2::new(3000.0, 0.0), 52),
            Err(PhysicsError::CapacityExceeded)
        );

        // Out-of-range finite velocities must fail cleanly on encode for both 2D and 3D.
        let quant = DeltaQuantConfig {
            position_frac_bits: 16,
            velocity_frac_bits: 30,
            quat_precision: QuatPrecision::Bits32,
        };
        let bad_vel_3d = DeltaFrame3d {
            world_kind: WorldKind::World3d,
            quant,
            base_tick: 1,
            target_tick: 2,
            bodies: vec![BodyDelta3d {
                body_id: BodyId::from_raw(0, 1),
                position: None,
                rotation: None,
                linear_velocity: Some(Vec3::new(1.0e10, 0.0, 0.0)),
                angular_velocity: None,
                flags: BodyDeltaFlags::default(),
            }],
            removed_bodies: vec![],
        };
        let mut out = Vec::new();
        assert_eq!(
            encode_delta_3d(&bad_vel_3d, &mut out),
            Err(PhysicsError::CapacityExceeded)
        );
        assert!(out.is_empty());

        let bad_vel_2d = DeltaFrame2d {
            world_kind: WorldKind::World2d,
            quant,
            base_tick: 1,
            target_tick: 2,
            bodies: vec![BodyDelta2d {
                body_id: BodyId::from_raw(0, 1),
                position: None,
                rotation: None,
                linear_velocity: None,
                angular_velocity: Some(1.0e10),
                flags: BodyDeltaFlags::default(),
            }],
            removed_bodies: vec![],
        };
        assert_eq!(
            encode_delta_2d(&bad_vel_2d, &mut out),
            Err(PhysicsError::CapacityExceeded)
        );
        assert!(out.is_empty());
    }

    #[test]
    fn tied_and_near_tie_quaternions_preserve_byte_exact_wire_encoding_on_forward() {
        let test_quats = [
            // Exact 4-way tie where Bits64 rounding flips the largest component on unpack.
            Quat::from_xyzw(0.5, 0.5, 0.5, 0.5),
            Quat::from_xyzw(-0.5, 0.5, -0.5, 0.5),
            // Near-ties where Bits32 rounding can flip the largest component on unpack.
            Quat::from_xyzw(0.6, 0.6, 0.529_150_25, 0.0),
            Quat::from_xyzw(0.500_001, 0.5, 0.5, 0.499_999),
            Quat::from_xyzw(
                core::f32::consts::FRAC_1_SQRT_2,
                core::f32::consts::FRAC_1_SQRT_2,
                0.0,
                0.0,
            ),
        ];

        for precision in [QuatPrecision::Bits32, QuatPrecision::Bits64] {
            let quant = DeltaQuantConfig {
                position_frac_bits: 16,
                velocity_frac_bits: 12,
                quat_precision: precision,
            };
            let bodies: Vec<_> = test_quats
                .iter()
                .enumerate()
                .map(|(i, &q)| BodyDelta3d {
                    body_id: BodyId::from_raw(i as u32, 1),
                    position: None,
                    rotation: Some(DeltaRotation3d::from_quat(q, precision).unwrap()),
                    linear_velocity: None,
                    angular_velocity: None,
                    flags: BodyDeltaFlags::default(),
                })
                .collect();
            let frame = DeltaFrame3d {
                world_kind: WorldKind::World3d,
                quant,
                base_tick: 10,
                target_tick: 11,
                bodies,
                removed_bodies: vec![],
            };

            let mut wire = Vec::new();
            encode_delta_3d(&frame, &mut wire).unwrap();
            let decoded = decode_delta_3d(&wire, DeltaLimits::default()).unwrap();
            assert_eq!(decoded, frame);

            let mut forwarded = Vec::new();
            encode_delta_3d(&decoded, &mut forwarded).unwrap();
            assert_eq!(
                wire, forwarded,
                "decode->re-encode drifted on tied/near-tie quaternions in {precision:?}"
            );
        }

        // Precision mismatch and reserved top bits in Packed64 are rejected on encode.
        let mismatch = DeltaFrame3d {
            world_kind: WorldKind::World3d,
            quant: DeltaQuantConfig {
                quat_precision: QuatPrecision::Bits64,
                ..DeltaQuantConfig::default()
            },
            base_tick: 0,
            target_tick: 1,
            bodies: vec![BodyDelta3d {
                body_id: BodyId::from_raw(0, 1),
                position: None,
                rotation: Some(DeltaRotation3d::Packed32(3)),
                linear_velocity: None,
                angular_velocity: None,
                flags: BodyDeltaFlags::default(),
            }],
            removed_bodies: vec![],
        };
        let mut out = Vec::new();
        assert_eq!(
            encode_delta_3d(&mismatch, &mut out),
            Err(PhysicsError::InvalidParameter)
        );
        let bad_reserved = DeltaFrame3d {
            bodies: vec![BodyDelta3d {
                rotation: Some(DeltaRotation3d::Packed64(1u64 << 63)),
                ..mismatch.bodies[0]
            }],
            ..mismatch
        };
        assert_eq!(
            encode_delta_3d(&bad_reserved, &mut out),
            Err(PhysicsError::InvalidParameter)
        );
    }

    #[test]
    fn non_canonical_i64_velocity_varints_are_rejected_on_decode() {
        // Forge valid BLAKE3-authenticated BARYXDLT frames containing raw i64 velocity
        // varints that either cannot re-encode (i64::MAX rounds to +2^63 in f32) or lose
        // precision on f32 conversion ((1<<24)+1 rounds to 1<<24 in f32, mutating q).
        for bad_q in [i64::MAX, (1i64 << 24) + 1, -((1i64 << 24) + 1)] {
            // 2D angular velocity
            let mut payload_2d = Vec::new();
            {
                let mut w = BinaryWriter::new(&mut payload_2d);
                w.u64(BodyId::from_raw(0, 1).raw()).unwrap();
                w.u8(ENTRY_HAS_ANGULAR_VELOCITY).unwrap();
                write_signed_varint(&mut w, bad_q).unwrap();
            }
            let mut wire_2d = Vec::new();
            finalize_delta_frame(
                &mut wire_2d,
                DeltaHeader {
                    schema_major: DELTA_SCHEMA_MAJOR,
                    schema_minor: DELTA_SCHEMA_MINOR,
                    world_kind: WorldKind::World2d,
                    quant: DeltaQuantConfig::default(),
                    flags: 0,
                    base_tick: 0,
                    target_tick: 1,
                    body_count: 1,
                    removed_count: 0,
                },
                &payload_2d,
            )
            .unwrap();
            assert_eq!(
                decode_delta_2d(&wire_2d, DeltaLimits::default()),
                Err(PhysicsError::BinaryMalformed),
                "2D must reject non-canonical velocity varint q={bad_q}"
            );

            // 3D linear velocity
            let mut payload_3d = Vec::new();
            {
                let mut w = BinaryWriter::new(&mut payload_3d);
                w.u64(BodyId::from_raw(0, 1).raw()).unwrap();
                w.u8(ENTRY_HAS_LINEAR_VELOCITY).unwrap();
                write_signed_varint(&mut w, bad_q).unwrap();
                write_signed_varint(&mut w, 0).unwrap();
                write_signed_varint(&mut w, 0).unwrap();
            }
            let mut wire_3d = Vec::new();
            finalize_delta_frame(
                &mut wire_3d,
                DeltaHeader {
                    schema_major: DELTA_SCHEMA_MAJOR,
                    schema_minor: DELTA_SCHEMA_MINOR,
                    world_kind: WorldKind::World3d,
                    quant: DeltaQuantConfig::default(),
                    flags: 0,
                    base_tick: 0,
                    target_tick: 1,
                    body_count: 1,
                    removed_count: 0,
                },
                &payload_3d,
            )
            .unwrap();
            assert_eq!(
                decode_delta_3d(&wire_3d, DeltaLimits::default()),
                Err(PhysicsError::BinaryMalformed),
                "3D must reject non-canonical velocity varint q={bad_q}"
            );
        }
    }

    #[test]
    fn rejects_conflicting_sleep_transition_bits_on_encode_and_decode() {
        let bad_flags = BodyDeltaFlags {
            went_to_sleep: true,
            woke_up: true,
            teleported: false,
        };
        let frame_2d = DeltaFrame2d {
            world_kind: WorldKind::World2d,
            quant: DeltaQuantConfig::default(),
            base_tick: 0,
            target_tick: 1,
            bodies: vec![BodyDelta2d {
                body_id: BodyId::from_raw(0, 1),
                position: None,
                rotation: None,
                linear_velocity: None,
                angular_velocity: None,
                flags: bad_flags,
            }],
            removed_bodies: Vec::new(),
        };
        assert_eq!(
            encode_delta_2d(&frame_2d, &mut Vec::new()),
            Err(PhysicsError::InvalidParameter)
        );
        let frame_3d = DeltaFrame3d {
            world_kind: WorldKind::World3d,
            quant: DeltaQuantConfig::default(),
            base_tick: 0,
            target_tick: 1,
            bodies: vec![BodyDelta3d {
                body_id: BodyId::from_raw(0, 1),
                position: None,
                rotation: None,
                linear_velocity: None,
                angular_velocity: None,
                flags: bad_flags,
            }],
            removed_bodies: Vec::new(),
        };
        assert_eq!(
            encode_delta_3d(&frame_3d, &mut Vec::new()),
            Err(PhysicsError::InvalidParameter)
        );

        let mut payload = Vec::new();
        {
            let mut w = BinaryWriter::new(&mut payload);
            w.u64(BodyId::from_raw(0, 1).raw()).unwrap();
            w.u8(0b11 << ENTRY_SLEEP_SHIFT).unwrap();
        }
        for (kind, is_3d) in [(WorldKind::World2d, false), (WorldKind::World3d, true)] {
            let mut wire = Vec::new();
            finalize_delta_frame(
                &mut wire,
                DeltaHeader {
                    schema_major: DELTA_SCHEMA_MAJOR,
                    schema_minor: DELTA_SCHEMA_MINOR,
                    world_kind: kind,
                    quant: DeltaQuantConfig::default(),
                    flags: 0,
                    base_tick: 0,
                    target_tick: 1,
                    body_count: 1,
                    removed_count: 0,
                },
                &payload,
            )
            .unwrap();
            if is_3d {
                assert_eq!(
                    decode_delta_3d(&wire, DeltaLimits::default()),
                    Err(PhysicsError::BinaryMalformed)
                );
            } else {
                assert_eq!(
                    decode_delta_2d(&wire, DeltaLimits::default()),
                    Err(PhysicsError::BinaryMalformed)
                );
            }
        }
    }
}
