//! Deterministic surface material coefficient combine rules shared by 2D and 3D engines.

use baryx_foundation::math::{flush_subnormal_f32, max_f32, max_zero_f32, min_f32, sqrt_f32};

/// Rule governing how two touching shapes' surface coefficients (friction or restitution)
/// are combined into a single contact coefficient.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum CoefficientCombineRule {
    /// Arithmetic mean `(a + b) * 0.5`.
    Average = 0,
    /// Minimum `min(a, b)`.
    Min = 1,
    /// Product `a * b`.
    Multiply = 2,
    /// Maximum `max(a, b)` (default for restitution).
    Max = 3,
    /// Geometric mean `sqrt(a) * sqrt(b)` (default for friction; matches Box2D v3 / Baryx v0.3).
    #[default]
    GeometricMean = 4,
}

impl CoefficientCombineRule {
    /// Default combine rule for contact friction (`sqrt(a) * sqrt(b)`), preserving Baryx v0.3
    /// behavior bit-for-bit.
    pub const DEFAULT_FRICTION: Self = Self::GeometricMean;

    /// Default combine rule for contact restitution (`max(a, b)`), preserving Baryx v0.3
    /// behavior bit-for-bit.
    pub const DEFAULT_RESTITUTION: Self = Self::Max;

    /// Converts a wire discriminant byte into a checked [`CoefficientCombineRule`].
    #[inline]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Average),
            1 => Some(Self::Min),
            2 => Some(Self::Multiply),
            3 => Some(Self::Max),
            4 => Some(Self::GeometricMean),
            _ => None,
        }
    }

    /// Deterministically combines two surface coefficients using `verim` math primitives.
    ///
    /// Uses separate multiply/add (no FMA), canonical `min_f32` / `max_f32` / `sqrt_f32`,
    /// flushes subnormals below `1e-20` to `+0.0`, and is symmetric (`combine(a, b) == combine(b, a)`)
    /// for all finite non-negative inputs.
    #[inline]
    pub fn combine(self, a: f32, b: f32) -> f32 {
        let raw = match self {
            Self::Average => {
                let sum = a + b;
                if sum.is_finite() {
                    sum * 0.5
                } else {
                    (a * 0.5) + (b * 0.5)
                }
            }
            Self::Min => min_f32(a, b),
            Self::Multiply => {
                let prod = a * b;
                if a.is_finite() && b.is_finite() && !prod.is_finite() {
                    if prod.is_sign_negative() {
                        -f32::MAX
                    } else {
                        f32::MAX
                    }
                } else {
                    prod
                }
            }
            Self::Max => max_f32(a, b),
            Self::GeometricMean => {
                // Match Baryx's existing `sqrt_f32(a) * sqrt_f32(b)` bit-for-bit while
                // clamping negative inputs to `+0.0` so invalid inputs cannot produce NaN.
                let a = max_zero_f32(a);
                let b = max_zero_f32(b);
                let root_a = sqrt_f32(a);
                if a.to_bits() == b.to_bits() {
                    root_a * root_a
                } else {
                    root_a * sqrt_f32(b)
                }
            }
        };
        flush_subnormal_f32(raw)
    }

    #[inline]
    const fn precedence(self) -> u8 {
        match self {
            Self::GeometricMean => 0,
            Self::Average => 1,
            Self::Min => 2,
            Self::Multiply => 3,
            Self::Max => 4,
        }
    }

    /// Symmetrically resolves two shape rules given a channel's `default` rule.
    ///
    /// If one shape keeps `default` and the other sets an explicit non-default rule, the explicit
    /// override wins regardless of shape order. When both specify distinct non-default rules,
    /// ties break symmetrically by `Max > Multiply > Min > Average > GeometricMean`.
    #[inline]
    pub const fn resolve_with_default(a: Self, b: Self, default: Self) -> Self {
        if a as u8 == b as u8 {
            return a;
        }
        if a as u8 == default as u8 {
            return b;
        }
        if b as u8 == default as u8 {
            return a;
        }
        if a.precedence() >= b.precedence() {
            a
        } else {
            b
        }
    }

    /// Symmetrically resolves two friction combine rules using [`Self::DEFAULT_FRICTION`].
    #[inline]
    pub const fn resolve_friction(a: Self, b: Self) -> Self {
        Self::resolve_with_default(a, b, Self::DEFAULT_FRICTION)
    }

    /// Symmetrically resolves two restitution combine rules using [`Self::DEFAULT_RESTITUTION`].
    #[inline]
    pub const fn resolve_restitution(a: Self, b: Self) -> Self {
        Self::resolve_with_default(a, b, Self::DEFAULT_RESTITUTION)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_v03_friction_and_restitution_bit_for_bit() {
        assert_eq!(
            CoefficientCombineRule::DEFAULT_FRICTION,
            CoefficientCombineRule::GeometricMean
        );
        assert_eq!(
            CoefficientCombineRule::DEFAULT_RESTITUTION,
            CoefficientCombineRule::Max
        );
        let samples = [0.0_f32, 0.1, 0.25, 0.5, 0.6, 0.85, 1.0, 2.5];
        for &a in &samples {
            for &b in &samples {
                let legacy_fric = sqrt_f32(a) * sqrt_f32(b);
                assert_eq!(
                    CoefficientCombineRule::DEFAULT_FRICTION
                        .combine(a, b)
                        .to_bits(),
                    legacy_fric.to_bits()
                );
                let legacy_rest = max_f32(a, b);
                assert_eq!(
                    CoefficientCombineRule::DEFAULT_RESTITUTION
                        .combine(a, b)
                        .to_bits(),
                    legacy_rest.to_bits()
                );
            }
        }
    }

    #[test]
    fn all_rules_are_commutative_flush_subnormals_and_avoid_nan() {
        let rules = [
            CoefficientCombineRule::Average,
            CoefficientCombineRule::Min,
            CoefficientCombineRule::Multiply,
            CoefficientCombineRule::Max,
            CoefficientCombineRule::GeometricMean,
        ];
        for (i, &rule) in rules.iter().enumerate() {
            assert_eq!(CoefficientCombineRule::from_u8(i as u8), Some(rule));
            // Commutativity across finite positive and signed-zero inputs.
            for (a, b) in [
                (0.2_f32, 0.8_f32),
                (-0.0_f32, 0.0_f32),
                (1.0e-25_f32, 1.0e-25_f32),
                (0.0_f32, 0.5_f32),
            ] {
                assert_eq!(
                    rule.combine(a, b).to_bits(),
                    rule.combine(b, a).to_bits(),
                    "non-commutative for {rule:?} on ({a}, {b})"
                );
            }
            // Subnormals flush to +0.0.
            assert_eq!(rule.combine(1.0e-30, 1.0e-30).to_bits(), 0.0_f32.to_bits());
            assert_eq!(rule.combine(-0.0, 0.0).to_bits(), 0.0_f32.to_bits());
        }
        assert_eq!(CoefficientCombineRule::from_u8(5), None);
        assert_eq!(
            CoefficientCombineRule::Average.combine(0.2, 0.8).to_bits(),
            0.5_f32.to_bits()
        );
        assert_eq!(
            CoefficientCombineRule::Min.combine(0.2, 0.8).to_bits(),
            0.2_f32.to_bits()
        );
        assert_eq!(
            CoefficientCombineRule::Multiply
                .combine(0.25, 0.5)
                .to_bits(),
            0.125_f32.to_bits()
        );
        assert_eq!(
            CoefficientCombineRule::Max.combine(0.2, 0.8).to_bits(),
            0.8_f32.to_bits()
        );
        // Negative inputs to GeometricMean clamp to +0.0 instead of NaN.
        assert_eq!(
            CoefficientCombineRule::GeometricMean
                .combine(-1.0, 0.5)
                .to_bits(),
            0.0_f32.to_bits()
        );
    }

    #[test]
    fn average_avoids_overflow_on_extreme_finite_pairs_and_stays_commutative() {
        let pairs = [
            (f32::MAX, f32::MAX),
            (f32::MAX, f32::MAX * 0.5),
            (f32::MAX, 1.0e38_f32),
            (f32::MAX, 0.0_f32),
            (-f32::MAX, -f32::MAX),
            (3.0e38_f32, 2.0e38_f32),
        ];
        for (a, b) in pairs {
            let ab = CoefficientCombineRule::Average.combine(a, b);
            let ba = CoefficientCombineRule::Average.combine(b, a);
            assert!(
                ab.is_finite(),
                "Average overflowed on finite ({a}, {b}) -> {ab}"
            );
            assert_eq!(
                ab.to_bits(),
                ba.to_bits(),
                "Average non-commutative on ({a}, {b})"
            );
        }
        assert_eq!(
            CoefficientCombineRule::Average
                .combine(f32::MAX, f32::MAX)
                .to_bits(),
            f32::MAX.to_bits()
        );
        assert_eq!(
            CoefficientCombineRule::Average
                .combine(-f32::MAX, -f32::MAX)
                .to_bits(),
            (-f32::MAX).to_bits()
        );
    }

    #[test]
    fn multiply_saturates_finite_overflow_to_finite_max_and_stays_commutative() {
        for &(a, b) in &[
            (1.0e20_f32, 1.0e20_f32),
            (f32::MAX, 2.0_f32),
            (f32::MAX, f32::MAX),
        ] {
            let ab = CoefficientCombineRule::Multiply.combine(a, b);
            let ba = CoefficientCombineRule::Multiply.combine(b, a);
            assert!(
                ab.is_finite(),
                "Multiply overflowed on finite ({a}, {b}) -> {ab}"
            );
            assert_eq!(ab.to_bits(), f32::MAX.to_bits());
            assert_eq!(ab.to_bits(), ba.to_bits());
        }
    }

    #[test]
    fn rule_resolution_is_symmetric_and_honors_non_default_overrides() {
        let all = [
            CoefficientCombineRule::Average,
            CoefficientCombineRule::Min,
            CoefficientCombineRule::Multiply,
            CoefficientCombineRule::Max,
            CoefficientCombineRule::GeometricMean,
        ];
        for &a in &all {
            for &b in &all {
                assert_eq!(
                    CoefficientCombineRule::resolve_friction(a, b),
                    CoefficientCombineRule::resolve_friction(b, a)
                );
                assert_eq!(
                    CoefficientCombineRule::resolve_restitution(a, b),
                    CoefficientCombineRule::resolve_restitution(b, a)
                );
            }
        }
        // An ice patch (`Min`) overrides a default (`GeometricMean`) floor.
        assert_eq!(
            CoefficientCombineRule::resolve_friction(
                CoefficientCombineRule::DEFAULT_FRICTION,
                CoefficientCombineRule::Min
            ),
            CoefficientCombineRule::Min
        );
        // A mud pit (`Min`) overrides a default (`Max`) surface for restitution.
        assert_eq!(
            CoefficientCombineRule::resolve_restitution(
                CoefficientCombineRule::DEFAULT_RESTITUTION,
                CoefficientCombineRule::Min
            ),
            CoefficientCombineRule::Min
        );
    }
}
