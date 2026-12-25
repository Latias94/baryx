//! Stripped single-threaded scalar solver sandbox (`Solver2D` methodology, ADR-0007).
//!
//! Prototype new TGS Soft formulations, joint softness, and articulated solvers here against
//! analytical physics oracles and `Joint Grid` stability gates before porting to wide SIMD.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod articulation;
pub mod body;
pub mod contact;
#[cfg(test)]
mod gates;
pub mod joints;
pub mod mass;
#[cfg(test)]
mod pyramid;
#[cfg(test)]
mod v04_oracles;
pub mod world;

use baryx_foundation::math::{flush_subnormal_f32, min_f32};

/// Computes Box2D v3 / Box3D Soft Step constraint compliance coefficients for substep `h`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Softness {
    /// Velocity bias rate (`omega / a1`).
    pub bias_rate: f32,
    /// Compliant effective mass scale (`a2 / (1 + a2)`).
    pub mass_scale: f32,
    /// Impulse decay scale (`1 / (1 + a2)`).
    pub impulse_scale: f32,
}

impl Softness {
    /// Unbiased hard velocity projection.
    pub const RIGID: Self = Self {
        bias_rate: 0.0,
        mass_scale: 1.0,
        impulse_scale: 0.0,
    };
    /// Derives Soft Step parameters from frequency `hertz` (capped at `1 / (8 * h)`),
    /// damping ratio `zeta`, and substep duration `h`.
    pub fn from_hertz_zeta(hertz: f32, zeta: f32, h: f32) -> Self {
        Self::from_hertz_zeta_with_cap(hertz, zeta, h, 0.125)
    }
    /// As above with a maximum frequency in cycles per substep.
    pub fn from_hertz_zeta_with_cap(hertz: f32, zeta: f32, h: f32, cap: f32) -> Self {
        if hertz <= 0.0 || cap <= 0.0 {
            return Self::RIGID;
        }
        let max_hertz = cap / h;
        let clamped_hertz = min_f32(hertz, max_hertz);
        let omega = core::f32::consts::TAU * clamped_hertz;
        let a1 = (2.0 * zeta) + (h * omega);
        let a2 = (h * omega) * a1;
        let a3 = 1.0 / (1.0 + a2);
        Self {
            bias_rate: flush_subnormal_f32(omega / a1),
            mass_scale: flush_subnormal_f32(a2 * a3),
            impulse_scale: flush_subnormal_f32(a3),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softness_coefficients_preserve_partition_of_unity() {
        let s = Softness::from_hertz_zeta(30.0, 10.0, 1.0 / 240.0);
        let sum = s.mass_scale + s.impulse_scale;
        assert!(
            baryx_foundation::math::abs_f32(sum - 1.0) < 1.0e-6,
            "expected mass_scale + impulse_scale == 1, got {sum}"
        );
        assert!(s.bias_rate > 0.0);
    }
}
