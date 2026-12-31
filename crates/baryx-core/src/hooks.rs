//! Shared deterministic contact-hook configuration and response types.

use baryx_foundation::{error::PhysicsError, math::flush_subnormal_f32};
use core::mem::{align_of, offset_of, size_of};

/// Controls which solid contact pairs invoke Tier-2/3 `PhysicsHooks` callbacks.
///
/// Tier-1 parallel pair filters ([`crate::PureParallelContactFilter`]) always run on all
/// candidate pairs regardless of this setting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ContactHookScope {
    /// Invoke contact modification hooks only on pairs where at least one shape has
    /// `enable_contact_hooks = true` (default; keeps unflagged shapes on the fast path).
    #[default]
    OptInShapes,
    /// Invoke contact modification hooks on every solid contact pair in the world.
    All,
}

/// Response applied after contact modification.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ContactResponseMode {
    /// Resolve the contact with solver impulses.
    #[default]
    Solve,
    /// Report overlap transitions without solver impulses.
    Sensor,
    /// Suppress the contact.
    Ignore,
}

/// Per-side inverse mass and inertia multipliers for one contact.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct ContactMassScale {
    /// Inverse mass multipliers in canonical shape order.
    pub inv_mass: [f32; 2],
    /// Inverse inertia multipliers in canonical shape order.
    pub inv_inertia: [f32; 2],
}

const _: () = {
    assert!(size_of::<ContactMassScale>() == 16);
    assert!(align_of::<ContactMassScale>() == 4);
    assert!(offset_of!(ContactMassScale, inv_mass) == 0);
    assert!(offset_of!(ContactMassScale, inv_inertia) == 8);
};

impl Default for ContactMassScale {
    #[inline]
    fn default() -> Self {
        Self {
            inv_mass: [1.0; 2],
            inv_inertia: [1.0; 2],
        }
    }
}

impl ContactMassScale {
    /// Constructs independent linear and angular response scales for A and B.
    #[inline]
    pub const fn new(
        inv_mass_scale_a: f32,
        inv_mass_scale_b: f32,
        inv_inertia_scale_a: f32,
        inv_inertia_scale_b: f32,
    ) -> Self {
        Self {
            inv_mass: [inv_mass_scale_a, inv_mass_scale_b],
            inv_inertia: [inv_inertia_scale_a, inv_inertia_scale_b],
        }
    }

    /// Swaps sides A and B while keeping linear and angular multipliers paired.
    #[inline]
    pub const fn reversed(self) -> Self {
        let [a, b] = self.inv_mass;
        let [x, y] = self.inv_inertia;
        Self {
            inv_mass: [b, a],
            inv_inertia: [y, x],
        }
    }

    /// Returns `true` when all four scale factors are finite and nonnegative.
    #[inline]
    pub fn is_valid(self) -> bool {
        self.inv_mass
            .into_iter()
            .chain(self.inv_inertia)
            .all(|s| s.is_finite() && s >= 0.0)
    }

    /// Returns `true` when all four multipliers equal `1.0`.
    #[inline]
    pub fn is_identity(self) -> bool {
        self == Self::default()
    }

    /// Validates finite nonnegative multipliers `<= max_scale` before canonicalizing `-0.0`
    /// and flushing subnormals, ensuring tiny negative values (e.g. `-1e-25`) are rejected
    /// identically across 2D and 3D instead of silently flushing to `+0.0`.
    #[inline]
    pub fn validate_and_normalize(self, max_scale: f32) -> Result<Self, PhysicsError> {
        if !max_scale.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if max_scale < 0.0 {
            return Err(PhysicsError::InvalidParameter);
        }
        let check_one = |v: f32| -> Result<f32, PhysicsError> {
            if !v.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            if v < 0.0 || v > max_scale {
                return Err(PhysicsError::InvalidParameter);
            }
            Ok(flush_subnormal_f32(v))
        };
        Ok(Self {
            inv_mass: [check_one(self.inv_mass[0])?, check_one(self.inv_mass[1])?],
            inv_inertia: [
                check_one(self.inv_inertia[0])?,
                check_one(self.inv_inertia[1])?,
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mass_scale_checks_limit_before_elements() {
        let large = ContactMassScale::new(f32::MAX, 1., 1., 1.);
        for limit in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                large.validate_and_normalize(limit),
                Err(PhysicsError::NonFinite)
            );
        }
        assert_eq!(
            ContactMassScale::new(f32::NAN, 0., 0., 0.).validate_and_normalize(-1.),
            Err(PhysicsError::InvalidParameter)
        );
    }

    #[test]
    fn contact_hook_defaults_and_mass_scale_invariants() {
        assert_eq!(ContactHookScope::default(), ContactHookScope::OptInShapes);
        assert_eq!(ContactResponseMode::default(), ContactResponseMode::Solve);
        let id = ContactMassScale::default();
        assert!(id.is_identity());
        assert!(id.is_valid());
        let s = ContactMassScale::new(0.0, 2.0, 0.5, 4.0);
        assert!(!s.is_identity());
        assert!(s.is_valid());
        assert_eq!(s.reversed(), ContactMassScale::new(2.0, 0.0, 4.0, 0.5));
        assert!(!ContactMassScale::new(-0.1, 1.0, 1.0, 1.0).is_valid());
        assert!(!ContactMassScale::new(f32::NAN, 1.0, 1.0, 1.0).is_valid());
        assert!(!ContactMassScale::new(f32::INFINITY, 1.0, 1.0, 1.0).is_valid());

        // Validate ordering: tiny negative below flush threshold must be rejected before flush.
        assert_eq!(
            ContactMassScale::new(-1.0e-25, 1.0, 1.0, 1.0).validate_and_normalize(1.0e6),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            ContactMassScale::new(f32::NAN, 1.0, 1.0, 1.0).validate_and_normalize(1.0e6),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(
            ContactMassScale::new(2.0e6, 1.0, 1.0, 1.0).validate_and_normalize(1.0e6),
            Err(PhysicsError::InvalidParameter)
        );
        let norm = ContactMassScale::new(-0.0, 1.0e-25, 1.0e-20, 1.0)
            .validate_and_normalize(1.0e6)
            .unwrap();
        assert_eq!(norm.inv_mass[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(norm.inv_mass[1].to_bits(), 0.0_f32.to_bits());
        assert_eq!(norm.inv_inertia[0], 1.0e-20);
        assert_eq!(norm.inv_inertia[1], 1.0);
    }
}
