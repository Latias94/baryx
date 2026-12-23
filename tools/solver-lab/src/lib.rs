//! Stripped single-threaded scalar solver sandbox (`Solver2D` methodology, ADR-0007).
//!
//! Prototype new TGS Soft formulations, joint softness, and articulated solvers here against
//! analytical physics oracles and `Joint Grid` stability gates before porting to wide SIMD.

#![forbid(unsafe_code)]

use baryx_foundation::math::flush_subnormal_f32;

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
    /// Derives Soft Step parameters from frequency `hertz` (capped at `1 / (8 * h)`),
    /// damping ratio `zeta`, and substep duration `h`.
    pub fn from_hertz_zeta(hertz: f32, zeta: f32, h: f32) -> Self {
        let max_hertz = 0.125 / h;
        let clamped_hertz = if hertz < max_hertz { hertz } else { max_hertz };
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
            (sum - 1.0).abs() < 1.0e-6,
            "expected mass_scale + impulse_scale == 1, got {sum}"
        );
        assert!(s.bias_rate > 0.0);
    }
}
