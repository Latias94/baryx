use super::*;

/// Immutable structural parameters hashed into `config_digest`.
#[derive(Clone, Copy)]
pub(crate) struct StaticConfig {
    pub(crate) predictive: f32,
    pub(crate) recovery: f32,
    pub(crate) sweeps: u32,
    pub(crate) constraints: usize,
    pub(crate) min_time: f32,
    pub(crate) tolerance: f32,
    pub(crate) padding: f32,
    pub(crate) max_hits: usize,
    pub(crate) reduction_cos: f32,
    pub(crate) step_test: f32,
    pub(crate) min_step_forward: f32,
    pub(crate) cos_angle_forward_contact: f32,
}

impl StaticConfig {
    pub(crate) fn validate(self) -> Result<Self> {
        finite(
            [
                self.predictive,
                self.recovery,
                self.min_time,
                self.tolerance,
                self.padding,
                self.reduction_cos,
                self.step_test,
                self.min_step_forward,
                self.cos_angle_forward_contact,
                self.padding + self.tolerance + self.predictive,
            ]
            .into_iter()
            .all(f32::is_finite),
        )?;
        check(
            self.predictive >= 0.
                && (0.0..=1.0).contains(&self.recovery)
                && (1..=64).contains(&self.sweeps)
                && (1..=16).contains(&self.constraints)
                && self.min_time >= 0.
                && self.tolerance > 0.
                && self.padding >= 0.
                && (1..=256).contains(&self.max_hits)
                && (0.0..=1.0).contains(&self.reduction_cos)
                && self.step_test >= 0.
                && self.min_step_forward >= 0.
                && (-1.0..=1.0).contains(&self.cos_angle_forward_contact),
        )?;
        Ok(self)
    }

    pub(crate) fn write(self, out: &mut impl Write) {
        for value in [
            self.predictive,
            self.recovery,
            self.min_time,
            self.tolerance,
            self.padding,
            self.reduction_cos,
            self.step_test,
            self.min_step_forward,
            self.cos_angle_forward_contact,
        ] {
            out.float(value);
        }
        for value in [self.sweeps, self.constraints as u32, self.max_hits as u32] {
            out.word(value);
        }
    }
}

/// Mutable locomotion parameters snapshotted inside [`Runtime`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DynamicTuning<V> {
    pub(crate) up: V,
    pub(crate) slope_cos: f32,
    pub(crate) mass: f32,
    pub(crate) max_strength: f32,
    pub(crate) shape_offset: V,
    pub(crate) supporting_volume: Option<SupportingPlane<V>>,
    pub(crate) step_up: V,
    pub(crate) step_extra: V,
    pub(crate) snap: V,
    pub(crate) enhanced_internal_edge_removal: bool,
    pub(crate) knockback: KnockbackSettings,
}

impl<V: Vector> DynamicTuning<V> {
    pub(crate) fn validate(self, allow_zero_up: bool) -> Result<Self> {
        finite(
            [self.slope_cos, self.mass, self.max_strength]
                .into_iter()
                .all(f32::is_finite)
                && (1.0 / self.mass).is_finite()
                && [
                    self.up,
                    self.shape_offset,
                    self.step_up,
                    self.step_extra,
                    self.snap,
                ]
                .into_iter()
                .all(|value| value.finite() && value.dot(value).is_finite()),
        )?;
        check(
            (allow_zero_up && self.up == V::ZERO || (self.up.dot(self.up) - 1.).abs() <= 1e-4)
                && self.slope_cos > 0.
                && self.slope_cos <= 1.
                && self.mass > 0.
                && self.max_strength >= 0.,
        )?;
        let supporting_volume = self
            .supporting_volume
            .map(SupportingPlane::validate)
            .transpose()?;
        let knockback = self.knockback.validate()?;
        let mut checked = self;
        checked.up = checked.up.unit();
        checked.shape_offset = checked.shape_offset.clean();
        checked.supporting_volume = supporting_volume;
        checked.knockback = knockback;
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

    pub(crate) fn write(self, out: &mut impl Write) {
        self.up.write(out);
        out.float(self.slope_cos);
        out.float(self.mass);
        out.float(self.max_strength);
        self.shape_offset.write(out);
        if let Some(plane) = self.supporting_volume {
            out.word(1);
            plane.write(out);
        } else {
            out.word(0);
        }
        self.step_up.write(out);
        self.step_extra.write(out);
        self.snap.write(out);
    }

    pub(crate) fn read(input: &mut Read<'_>, allow_zero_up: bool) -> Result<Self> {
        let up = V::read(input)?;
        let slope_cos = input.float()?;
        let mass = input.float()?;
        let max_strength = input.float()?;
        let shape_offset = V::read(input)?;
        let has_plane = input.word()?;
        check(has_plane <= 1)?;
        let supporting_volume = if has_plane != 0 {
            Some(SupportingPlane::read(input)?)
        } else {
            None
        };
        let step_up = V::read(input)?;
        let step_extra = V::read(input)?;
        let snap = V::read(input)?;
        Self {
            up,
            slope_cos,
            mass,
            max_strength,
            shape_offset,
            supporting_volume,
            step_up,
            step_extra,
            snap,
            enhanced_internal_edge_removal: false,
            knockback: KnockbackSettings::default(),
        }
        .validate(allow_zero_up)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Tuning<V> {
    pub(crate) up: V,
    pub(crate) slope_cos: f32,
    pub(crate) inverse_mass: f32,
    pub(crate) max_strength: f32,
    pub(crate) shape_offset: V,
    pub(crate) supporting_volume: Option<SupportingPlane<V>>,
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
    pub(crate) min_step_forward: f32,
    pub(crate) cos_angle_forward_contact: f32,
    pub(crate) step_extra: V,
    pub(crate) snap: V,
    pub(crate) enhanced_internal_edge_removal: bool,
    pub(crate) knockback: KnockbackSettings,
}

impl<V: Vector> Tuning<V> {
    pub(crate) fn from_parts(s: StaticConfig, d: DynamicTuning<V>) -> Self {
        Self {
            up: d.up,
            slope_cos: d.slope_cos,
            inverse_mass: 1.0 / d.mass,
            max_strength: d.max_strength,
            shape_offset: d.shape_offset,
            supporting_volume: d.supporting_volume,
            predictive: s.predictive,
            recovery: s.recovery,
            sweeps: s.sweeps,
            constraints: s.constraints,
            min_time: s.min_time,
            tolerance: s.tolerance,
            padding: s.padding,
            max_hits: s.max_hits,
            reduction_cos: s.reduction_cos,
            step_up: d.step_up,
            step_test: s.step_test,
            min_step_forward: s.min_step_forward,
            cos_angle_forward_contact: s.cos_angle_forward_contact,
            step_extra: d.step_extra,
            snap: d.snap,
            enhanced_internal_edge_removal: d.enhanced_internal_edge_removal,
            knockback: d.knockback,
        }
    }

    pub(crate) fn new_slope(angle: f32) -> Result<f32> {
        finite(angle.is_finite())?;
        check((0.0..core::f32::consts::FRAC_PI_2).contains(&angle))?;
        Ok(sin_cos(angle).1)
    }

    pub(crate) fn band(self) -> f32 {
        self.padding + self.tolerance
    }

    /// One-sided support distance bound (`P0-1`): deep floor penetration remains grounded
    /// while constraint pushout resolves negative depth.
    pub(crate) fn in_support_band(self, separation: f32) -> bool {
        separation <= self.band()
    }

    pub(crate) fn margin(self) -> f32 {
        self.band() + self.predictive
    }

    pub(crate) fn recovery_budget(self, shape_radius: f32) -> f32 {
        max_f32(self.margin(), max_f32(shape_radius, 0.25)) * self.recovery
    }

    pub(crate) fn steep(self, normal: V) -> bool {
        let alignment = normal.dot(self.up);
        self.up != V::ZERO && (alignment <= 1e-3 || alignment < self.slope_cos)
    }
}
