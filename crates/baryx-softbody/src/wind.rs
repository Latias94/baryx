//! Deterministic local wind zones (directional, radial, vortex, and hash/trig turbulence).

use crate::{Result, finite, require};
use baryx_3d::{DVec3, Vec3};
use baryx_foundation::math::{abs_f32, abs_f64, cos, flush_subnormal_f32, sin, sqrt_f32, sqrt_f64};

/// Default preallocated wind zone capacity per controller.
pub const DEFAULT_MAX_WIND_ZONES: usize = 16;

/// Local spatial wind field combined with base uniform wind and induced character wind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindZone3d {
    /// Uniform world-space directional airflow in metres per second.
    Directional {
        /// Wind velocity vector in m/s.
        velocity: Vec3,
    },
    /// Point-source radial wind blowing outward (`strength > 0`) or inward (`strength < 0`).
    Radial {
        /// World-space source position.
        center: Vec3,
        /// Peak wind speed at `center` in m/s.
        strength: f32,
        /// Inverse-square distance falloff coefficient (`>= 0.0`, attenuation `1 / (1 + falloff * d^2)`).
        falloff: f32,
    },
    /// Swirling Rankine-profile vortex wind around an axis with optional inward pull.
    Vortex {
        /// World-space center point on the vortex axis.
        center: Vec3,
        /// Unit spin axis direction (right-handed swirl direction `axis x radial`).
        axis: Vec3,
        /// Peak tangential swirl speed in m/s.
        tangential_speed: f32,
        /// Inward radial suction speed in m/s (negative pushes outward).
        inward_pull: f32,
        /// Characteristic vortex core radius in metres (`> 0.0`).
        radius: f32,
    },
    /// Deterministic trigonometric/hash 3D turbulence field using `verim` math.
    Turbulence {
        /// Peak turbulence wind speed in m/s (`>= 0.0`).
        strength: f32,
        /// Spatial frequency in radians per metre (`>= 0.0`).
        frequency: f32,
        /// Temporal animation speed in radians per second (`>= 0.0`).
        speed: f32,
        /// Deterministic seed controlling phase offsets.
        seed: u32,
    },
}

impl WindZone3d {
    pub(crate) const WORDS_PER_ENTRY: usize = 10;

    /// Validates all fields and normalizes directional axes.
    pub(crate) fn validated(self) -> Result<Self> {
        match self {
            Self::Directional { velocity } => {
                finite(velocity.is_finite())?;
                Ok(Self::Directional {
                    velocity: velocity.flush_subnormal(),
                })
            }
            Self::Radial {
                center,
                strength,
                falloff,
            } => {
                finite(center.is_finite() && strength.is_finite() && falloff.is_finite())?;
                let falloff = flush_subnormal_f32(falloff);
                require(falloff >= 0.0)?;
                Ok(Self::Radial {
                    center: center.flush_subnormal(),
                    strength: flush_subnormal_f32(strength),
                    falloff,
                })
            }
            Self::Vortex {
                center,
                axis,
                tangential_speed,
                inward_pull,
                radius,
            } => {
                finite(
                    center.is_finite()
                        && axis.is_finite()
                        && tangential_speed.is_finite()
                        && inward_pull.is_finite()
                        && radius.is_finite(),
                )?;
                let u = axis.normalize_or_zero();
                let radius = flush_subnormal_f32(radius);
                require(u != Vec3::ZERO && radius > 0.0)?;
                Ok(Self::Vortex {
                    center: center.flush_subnormal(),
                    axis: u.flush_subnormal(),
                    tangential_speed: flush_subnormal_f32(tangential_speed),
                    inward_pull: flush_subnormal_f32(inward_pull),
                    radius,
                })
            }
            Self::Turbulence {
                strength,
                frequency,
                speed,
                seed,
            } => {
                finite(strength.is_finite() && frequency.is_finite() && speed.is_finite())?;
                let strength = flush_subnormal_f32(strength);
                let frequency = flush_subnormal_f32(frequency);
                let speed = flush_subnormal_f32(speed);
                require(strength >= 0.0 && frequency >= 0.0 && speed >= 0.0)?;
                Ok(Self::Turbulence {
                    strength,
                    frequency,
                    speed,
                    seed,
                })
            }
        }
    }

    /// Validates a decoded wind zone strictly in-place without re-normalizing unit axes
    /// (preserving bit-exact Tier-1 capture -> restore -> capture roundtrips).
    pub(crate) fn validate_decoded(self) -> Result {
        let is_canon = |v: f32| v.is_finite() && flush_subnormal_f32(v).to_bits() == v.to_bits();
        let is_canon_v = |v: Vec3| is_canon(v.x) && is_canon(v.y) && is_canon(v.z);
        match self {
            Self::Directional { velocity } => {
                finite(velocity.is_finite())?;
                require(is_canon_v(velocity))
            }
            Self::Radial {
                center,
                strength,
                falloff,
            } => {
                finite(center.is_finite() && strength.is_finite() && falloff.is_finite())?;
                require(
                    is_canon_v(center) && is_canon(strength) && is_canon(falloff) && falloff >= 0.0,
                )
            }
            Self::Vortex {
                center,
                axis,
                tangential_speed,
                inward_pull,
                radius,
            } => {
                finite(
                    center.is_finite()
                        && axis.is_finite()
                        && tangential_speed.is_finite()
                        && inward_pull.is_finite()
                        && radius.is_finite(),
                )?;
                require(
                    is_canon_v(center)
                        && is_canon_v(axis)
                        && is_canon(tangential_speed)
                        && is_canon(inward_pull)
                        && is_canon(radius)
                        && abs_f32(axis.length_squared() - 1.0) < 1e-2
                        && radius > 0.0,
                )
            }
            Self::Turbulence {
                strength,
                frequency,
                speed,
                ..
            } => {
                finite(strength.is_finite() && frequency.is_finite() && speed.is_finite())?;
                require(
                    is_canon(strength)
                        && is_canon(frequency)
                        && is_canon(speed)
                        && strength >= 0.0
                        && frequency >= 0.0
                        && speed >= 0.0,
                )
            }
        }
    }

    /// Shifts spatially anchored wind zones (`Radial` / `Vortex`) when the host shifts world origin.
    pub(crate) fn shift_origin(&mut self, delta: DVec3) -> Result {
        match self {
            Self::Radial { center, .. } | Self::Vortex { center, .. } => {
                let shifted = DVec3::from(*center).sub_to_f32(delta).flush_subnormal();
                finite(shifted.is_finite())?;
                *center = shifted;
                Ok(())
            }
            Self::Directional { .. } | Self::Turbulence { .. } => Ok(()),
        }
    }

    /// Evaluates this wind zone at world position `world_pos` and deterministic simulation time `time`.
    pub fn sample(self, world_pos: DVec3, time: f32) -> Vec3 {
        match self {
            Self::Directional { velocity } => velocity,
            Self::Radial {
                center,
                strength,
                falloff,
            } => {
                let d = world_pos.sub_to_f32(DVec3::from(center));
                let dist_sq = d.length_squared();
                if dist_sq <= 1e-12 {
                    return Vec3::ZERO;
                }
                let dist = sqrt_f32(dist_sq);
                let atten = 1.0 / (1.0 + falloff * dist_sq);
                (d * (strength * atten / dist)).flush_subnormal()
            }
            Self::Vortex {
                center,
                axis,
                tangential_speed,
                inward_pull,
                radius,
            } => {
                // Compute radial projection in f64 with an f64-normalized axis so even 50 km
                // along a tilted f32 unit axis avoids 1-ULP axial leakage into the radial vector.
                let rel = world_pos - DVec3::from(center);
                let ax_raw = DVec3::from(axis);
                let ax_len_sq = ax_raw.x * ax_raw.x + ax_raw.y * ax_raw.y + ax_raw.z * ax_raw.z;
                if ax_len_sq <= 1e-20 || !ax_len_sq.is_finite() {
                    return Vec3::ZERO;
                }
                let inv_ax = 1.0 / sqrt_f64(ax_len_sq);
                let ax = DVec3::new(ax_raw.x * inv_ax, ax_raw.y * inv_ax, ax_raw.z * inv_ax);
                let axial_dot = rel.x * ax.x + rel.y * ax.y + rel.z * ax.z;
                let radial = DVec3::new(
                    rel.x - ax.x * axial_dot,
                    rel.y - ax.y * axial_dot,
                    rel.z - ax.z * axial_dot,
                );
                let r = sqrt_f64(radial.x * radial.x + radial.y * radial.y + radial.z * radial.z);
                if r <= 1e-6 || !r.is_finite() {
                    return Vec3::ZERO;
                }
                let inv_r = 1.0 / r;
                let r_hat = Vec3::new(
                    (radial.x * inv_r) as f32,
                    (radial.y * inv_r) as f32,
                    (radial.z * inv_r) as f32,
                );
                let t_hat = axis.cross(r_hat);
                // True Rankine vortex profile: solid-body r/R inside core, free-vortex R/r outside.
                let rad = f64::from(radius);
                let atten = if r <= rad {
                    (r / rad) as f32
                } else {
                    (rad / r) as f32
                };
                ((t_hat * tangential_speed - r_hat * inward_pull) * atten).flush_subnormal()
            }
            Self::Turbulence {
                strength,
                frequency,
                speed,
                seed,
            } => {
                if strength <= 0.0 {
                    return Vec3::ZERO;
                }
                // Compute trigonometric phases and wrap modulo TAU in f64 to keep 50 km precision.
                let freq = f64::from(frequency);
                let px = world_pos.x * freq;
                let py = world_pos.y * freq;
                let pz = world_pos.z * freq;
                let wt = f64::from(time) * f64::from(speed);

                let p0 = f64::from(hash_phase(seed ^ 0x9E37_79B9));
                let p1 = f64::from(hash_phase(seed.wrapping_mul(0x85EB_CA6B) ^ 0xC2B2_AE35));
                let p2 = f64::from(hash_phase(seed.wrapping_mul(0x27D4_EB2D) ^ 0x1656_67B1));

                // Three cross-coupled deterministic trigonometric octaves; each component in [-1.5, 1.5].
                let wx = sin(wrap_tau_f64(py + wt + p0))
                    * cos(wrap_tau_f64(pz * 0.73 - wt * 0.61 + p1))
                    + 0.5 * sin(wrap_tau_f64(px * 1.9 - pz * 1.3 + wt * 1.4 + p2));
                let wy = sin(wrap_tau_f64(pz + wt * 0.87 + p1))
                    * cos(wrap_tau_f64(px * 0.67 + wt * 0.53 + p2))
                    + 0.5 * cos(wrap_tau_f64(py * 1.7 + px * 1.1 - wt * 1.2 + p0));
                let wz = sin(wrap_tau_f64(px - wt * 0.93 + p2))
                    * cos(wrap_tau_f64(py * 0.79 + wt * 0.47 + p0))
                    + 0.5 * sin(wrap_tau_f64(pz * 1.8 - py * 1.4 + wt * 1.3 + p1));

                // Normalize by 1.5 * sqrt(3) so the 3D vector magnitude is strictly <= strength.
                const INV_MAX_NORM: f32 = 1.0 / 2.598_076; // 1 / (1.5 * sqrt(3))
                let mut v = Vec3::new(wx, wy, wz) * (strength * INV_MAX_NORM);
                let len_sq = v.length_squared();
                if len_sq > strength * strength && len_sq > 1e-24 {
                    v = v * (strength / sqrt_f32(len_sq));
                }
                v.flush_subnormal()
            }
        }
    }

    pub(crate) fn encode(&self, mut emit: impl FnMut(u32)) {
        match *self {
            Self::Directional { velocity } => {
                emit(0);
                for v in [velocity.x, velocity.y, velocity.z, 0.0, 0.0, 0.0, 0.0, 0.0] {
                    emit(flush_subnormal_f32(v).to_bits());
                }
                emit(0);
            }
            Self::Radial {
                center,
                strength,
                falloff,
            } => {
                emit(1);
                for v in [
                    center.x, center.y, center.z, strength, falloff, 0.0, 0.0, 0.0,
                ] {
                    emit(flush_subnormal_f32(v).to_bits());
                }
                emit(0);
            }
            Self::Vortex {
                center,
                axis,
                tangential_speed,
                inward_pull,
                radius,
            } => {
                emit(2);
                for v in [
                    center.x,
                    center.y,
                    center.z,
                    axis.x,
                    axis.y,
                    axis.z,
                    tangential_speed,
                    inward_pull,
                ] {
                    emit(flush_subnormal_f32(v).to_bits());
                }
                emit(flush_subnormal_f32(radius).to_bits());
            }
            Self::Turbulence {
                strength,
                frequency,
                speed,
                seed,
            } => {
                emit(3);
                for v in [strength, frequency, speed, 0.0, 0.0, 0.0, 0.0, 0.0] {
                    emit(flush_subnormal_f32(v).to_bits());
                }
                emit(seed);
            }
        }
    }

    pub(crate) fn decode(next: &mut impl FnMut() -> u32) -> Result<Self> {
        let tag = next();
        let f = [
            f32::from_bits(next()),
            f32::from_bits(next()),
            f32::from_bits(next()),
            f32::from_bits(next()),
            f32::from_bits(next()),
            f32::from_bits(next()),
            f32::from_bits(next()),
            f32::from_bits(next()),
        ];
        let extra = next();
        let raw = match tag {
            0 => Self::Directional {
                velocity: Vec3::new(f[0], f[1], f[2]),
            },
            1 => Self::Radial {
                center: Vec3::new(f[0], f[1], f[2]),
                strength: f[3],
                falloff: f[4],
            },
            2 => Self::Vortex {
                center: Vec3::new(f[0], f[1], f[2]),
                axis: Vec3::new(f[3], f[4], f[5]),
                tangential_speed: f[6],
                inward_pull: f[7],
                radius: f32::from_bits(extra),
            },
            3 => Self::Turbulence {
                strength: f[0],
                frequency: f[1],
                speed: f[2],
                seed: extra,
            },
            _ => return Err(baryx_3d::PhysicsError::InvalidParameter),
        };
        raw.validate_decoded()?;
        Ok(raw)
    }
}

/// Deterministic `f64` range reduction modulo `TAU` into `[-PI, PI]` without OS `libm`.
#[inline]
fn wrap_tau_f64(angle: f64) -> f32 {
    const TAU64: f64 = core::f64::consts::TAU;
    const INV_TAU64: f64 = 1.0 / core::f64::consts::TAU;
    if !angle.is_finite() {
        return 0.0;
    }
    let q = angle * INV_TAU64;
    if abs_f64(q) >= 4.5e15 {
        return 0.0;
    }
    let k = if q >= 0.0 {
        (q + 0.5) as i64
    } else {
        (q - 0.5) as i64
    } as f64;
    (angle - k * TAU64) as f32
}

/// Deterministic integer hash to `[0, 2*PI)` phase offset.
#[inline]
fn hash_phase(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    let frac = (x & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0);
    frac * core::f32::consts::TAU
}

/// Evaluates the sum of all active wind zones at `world_pos`.
pub(crate) fn sample_wind_zones(zones: &[WindZone3d], world_pos: DVec3, time: f32) -> Vec3 {
    let mut sum = Vec3::ZERO;
    for &z in zones {
        sum += z.sample(world_pos, time);
    }
    sum.flush_subnormal()
}
