//! Shared deterministic contact-hook configuration and response types.

use baryx_foundation::{error::PhysicsError, math::flush_subnormal_f32};
use core::mem::{align_of, offset_of, size_of};

/// Shared upper magnitude limit for contact-hook scalar edits across 2D and 3D.
pub const CONTACT_EDIT_LIMIT: f32 = 1.0e6;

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

impl ContactResponseMode {
    /// Applies the `enabled = false` toggle without suppressing explicit [`Self::Sensor`] mode.
    #[inline]
    pub const fn normalize(self, enabled: bool) -> Self {
        if !enabled && matches!(self, Self::Solve) {
            Self::Ignore
        } else {
            self
        }
    }

    /// Returns `true` when solver impulses should be generated for this contact.
    #[inline]
    pub const fn solves(self, enabled: bool) -> bool {
        matches!(self.normalize(enabled), Self::Solve)
    }
}

/// Validates a finite nonnegative hook scalar `<= max_value` before canonicalizing `-0.0`
/// and flushing subnormals, ensuring tiny negative values (e.g. `-1e-25`) are rejected
/// identically across 2D and 3D instead of silently flushing to `+0.0`.
#[doc(hidden)]
#[inline]
pub fn validate_nonnegative_hook_scalar(value: f32, max_value: f32) -> Result<f32, PhysicsError> {
    if !max_value.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if max_value < 0.0 {
        return Err(PhysicsError::InvalidParameter);
    }
    if !value.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if value < 0.0 || value > max_value {
        return Err(PhysicsError::InvalidParameter);
    }
    Ok(flush_subnormal_f32(value))
}

/// Validates a finite hook scalar in `[0.0, 1.0]` before canonicalizing `-0.0` and flushing
/// subnormals.
#[doc(hidden)]
#[inline]
pub fn validate_unit_hook_scalar(value: f32) -> Result<f32, PhysicsError> {
    validate_nonnegative_hook_scalar(value, 1.0)
}

/// Validates a finite signed hook scalar with `|value| <= max_abs` before canonicalizing
/// `-0.0` and flushing subnormals.
#[doc(hidden)]
#[inline]
pub fn validate_signed_hook_scalar(value: f32, max_abs: f32) -> Result<f32, PhysicsError> {
    if !max_abs.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if max_abs < 0.0 {
        return Err(PhysicsError::InvalidParameter);
    }
    if !value.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if value < -max_abs || value > max_abs {
        return Err(PhysicsError::InvalidParameter);
    }
    Ok(flush_subnormal_f32(value))
}

/// Returns `true` when an opted-in solved contact should publish `on_contact_solved`.
///
/// Non-touching speculative manifolds with zero impulse stay silent, while continuous
/// impacts and touching contacts always publish.
#[doc(hidden)]
#[inline]
pub const fn should_publish_solved_contact(
    continuous: bool,
    touching: bool,
    has_nonzero_impulse: bool,
) -> bool {
    continuous || touching || has_nonzero_impulse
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
        Ok(Self {
            inv_mass: [
                validate_nonnegative_hook_scalar(self.inv_mass[0], max_scale)?,
                validate_nonnegative_hook_scalar(self.inv_mass[1], max_scale)?,
            ],
            inv_inertia: [
                validate_nonnegative_hook_scalar(self.inv_inertia[0], max_scale)?,
                validate_nonnegative_hook_scalar(self.inv_inertia[1], max_scale)?,
            ],
        })
    }

    /// Returns `true` when cached impulses from a previous step (`last_h`) may warm-start
    /// the current contact. Any non-identity mass scale isolates cross-frame warm-start.
    #[inline]
    pub fn permits_cached_impulses(self, last_h: f32) -> bool {
        permits_cached_contact_impulses(last_h, !self.is_identity())
    }

    /// Returns the `last_h` cache step to store after solving a step of duration `h`.
    /// Non-identity mass scales write `0.0` so scaled impulses cannot leak into the next step.
    #[inline]
    pub fn cache_step(self, h: f32) -> f32 {
        contact_cache_step(h, !self.is_identity())
    }
}

/// Scalar warm-start eligibility predicate for packed solver lanes.
#[inline]
pub const fn permits_cached_contact_impulses(last_h: f32, has_mass_scale: bool) -> bool {
    last_h > 0.0 && !has_mass_scale
}

/// Scalar post-step cache-duration helper for packed solver lanes.
#[inline]
pub const fn contact_cache_step(h: f32, has_mass_scale: bool) -> f32 {
    if has_mass_scale { 0.0 } else { h }
}

/// Shared scalar fields editable by 2D and 3D contact modification hooks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactEditScalars {
    /// Contact friction coefficient (`[0.0, CONTACT_EDIT_LIMIT]`).
    pub friction: f32,
    /// Contact restitution coefficient (`[0.0, 1.0]`).
    pub restitution: f32,
    /// Contact surface tangent velocity (`[-CONTACT_EDIT_LIMIT, CONTACT_EDIT_LIMIT]`).
    pub tangent_velocity: f32,
    /// Per-side inverse mass and inertia multipliers (`[0.0, CONTACT_EDIT_LIMIT]`).
    pub mass_scale: ContactMassScale,
}

impl ContactEditScalars {
    /// Validates and normalizes hook-edited scalars with deterministic error priority across
    /// 2D and 3D:
    /// 1. `mass_scale` validation and normalization;
    /// 2. overall finiteness check across `friction`, `restitution`, and `tangent_velocity`
    ///    so compound invalid inputs (e.g. `friction = -1.0`, `restitution = NaN`) always
    ///    report [`PhysicsError::NonFinite`];
    /// 3. per-field range checks, `-0.0` canonicalization, and `1e-20` subnormal flush.
    #[inline]
    pub fn validate_and_normalize(self) -> Result<Self, PhysicsError> {
        let mass_scale = self.mass_scale.validate_and_normalize(CONTACT_EDIT_LIMIT)?;
        if !self.friction.is_finite()
            || !self.restitution.is_finite()
            || !self.tangent_velocity.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        Ok(Self {
            friction: validate_nonnegative_hook_scalar(self.friction, CONTACT_EDIT_LIMIT)?,
            restitution: validate_unit_hook_scalar(self.restitution)?,
            tangent_velocity: validate_signed_hook_scalar(
                self.tangent_velocity,
                CONTACT_EDIT_LIMIT,
            )?,
            mass_scale,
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

    #[test]
    fn hook_policy_and_scalar_helpers_enforce_ssot_contracts() {
        assert_eq!(
            ContactResponseMode::Solve.normalize(false),
            ContactResponseMode::Ignore
        );
        assert_eq!(
            ContactResponseMode::Sensor.normalize(false),
            ContactResponseMode::Sensor
        );
        assert_eq!(
            ContactResponseMode::Ignore.normalize(true),
            ContactResponseMode::Ignore
        );
        assert!(ContactResponseMode::Solve.solves(true));
        assert!(!ContactResponseMode::Solve.solves(false));
        assert!(!ContactResponseMode::Sensor.solves(true));

        assert_eq!(
            validate_nonnegative_hook_scalar(-1.0e-25, 1.0e6),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            validate_nonnegative_hook_scalar(-0.0, 1.0e6)
                .unwrap()
                .to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            validate_unit_hook_scalar(-1.0e-25),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            validate_unit_hook_scalar(1.0 + 1.0e-6),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            validate_signed_hook_scalar(-1.0e-25, 1.0e6)
                .unwrap()
                .to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            validate_signed_hook_scalar(-1.0e6 - 1.0, 1.0e6),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            validate_signed_hook_scalar(f32::NAN, 1.0e6),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(
            validate_signed_hook_scalar(0.0, -1.0),
            Err(PhysicsError::InvalidParameter)
        );

        assert!(!should_publish_solved_contact(false, false, false));
        assert!(should_publish_solved_contact(true, false, false));
        assert!(should_publish_solved_contact(false, true, false));
        assert!(should_publish_solved_contact(false, false, true));

        let id = ContactMassScale::default();
        let scaled = ContactMassScale::new(0.5, 1.0, 1.0, 1.0);
        assert!(id.permits_cached_impulses(1.0 / 60.0));
        assert!(!id.permits_cached_impulses(0.0));
        assert!(!scaled.permits_cached_impulses(1.0 / 60.0));
        assert_eq!(id.cache_step(1.0 / 60.0), 1.0 / 60.0);
        assert_eq!(scaled.cache_step(1.0 / 60.0), 0.0);
        assert!(permits_cached_contact_impulses(0.016, false));
        assert!(!permits_cached_contact_impulses(0.016, true));
        assert_eq!(contact_cache_step(0.016, false), 0.016);
        assert_eq!(contact_cache_step(0.016, true), 0.0);

        // Compound invalid input must consistently report NonFinite before range errors.
        let compound = ContactEditScalars {
            friction: -1.0,
            restitution: f32::NAN,
            tangent_velocity: 0.0,
            mass_scale: id,
        };
        assert_eq!(
            compound.validate_and_normalize(),
            Err(PhysicsError::NonFinite)
        );

        let ok = ContactEditScalars {
            friction: -0.0,
            restitution: 1.0e-25,
            tangent_velocity: -1.0e-25,
            mass_scale: ContactMassScale::new(-0.0, 1.0, 1.0, 1.0),
        }
        .validate_and_normalize()
        .unwrap();
        assert_eq!(ok.friction.to_bits(), 0);
        assert_eq!(ok.restitution.to_bits(), 0);
        assert_eq!(ok.tangent_velocity.to_bits(), 0);
        assert_eq!(ok.mass_scale.inv_mass[0].to_bits(), 0);
    }
}
