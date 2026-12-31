//! Shared deterministic contact-hook configuration and response types.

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
}

#[cfg(test)]
mod tests {
    use super::*;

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
    }
}
