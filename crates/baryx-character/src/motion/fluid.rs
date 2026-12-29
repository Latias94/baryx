use crate::state::*;
use baryx_foundation::math::min_f32;

/// The same buoyancy law uses area in 2D and volume in 3D.
pub(crate) struct Immersion<V> {
    pub swimming: SwimmingState<V>,
    pub total: f64,
    pub submerged: f64,
    pub density: f32,
    pub scale: f32,
    pub drag: f32,
    pub settings: SwimmingSettings,
}

impl<V> SwimmingState<V> {
    pub(crate) fn sample(
        submerged_fraction: f32,
        head_submerged: bool,
        current: V,
        settings: SwimmingSettings,
    ) -> Self
    where
        V: Vector,
    {
        Self {
            submerged_fraction,
            is_swimming: submerged_fraction >= settings.swim_submersion_threshold,
            head_submerged,
            fluid_velocity: if submerged_fraction > 0. {
                current
            } else {
                V::ZERO
            },
        }
    }
}

impl<V: Vector> Immersion<V> {
    pub(crate) fn apply<P: Position<V>>(
        self,
        state: &mut Runtime<V, P>,
        dt: f32,
        gravity: V,
    ) -> Result<SwimmingState<V>> {
        let frac = self.swimming.submerged_fraction;
        let settings = self.settings;
        if frac <= 0.0 {
            return Ok(self.swimming);
        }
        let ratio = if let Some(rho_body) = settings.body_density {
            (f64::from(self.density) / f64::from(rho_body)) * f64::from(frac)
        } else if self.total > 0.0 {
            (self.submerged * f64::from(self.density)) / f64::from(state.params.mass)
        } else {
            0.0
        };
        let upthrust_scale =
            (ratio * f64::from(self.scale) * f64::from(settings.buoyancy_scale)) as f32;
        finite(upthrust_scale.is_finite())?;
        let a_buoy = (-gravity * upthrust_scale).clean();
        let carry = state.carry();
        let v_world = (state.velocity + carry).clean();
        let v_rel = (v_world - self.swimming.fluid_velocity).clean();
        let k_lin = (settings.linear_drag + self.drag) * frac;
        let k_quad = settings.quadratic_drag * v_rel.length() * frac;
        let alpha = (k_lin + k_quad) * dt;
        finite(alpha.is_finite())?;
        let v_rel_damped = (v_rel * (1.0 / (1.0 + alpha))).clean();
        let v_next_world = (self.swimming.fluid_velocity + v_rel_damped + a_buoy * dt).clean();
        let mut relative = (v_next_world - carry).clean();
        finite(v_next_world.finite() && relative.finite())?;
        let up = state.params.up;
        if state.ground == GroundState::OnGround && up != V::ZERO {
            let prev_rel_up = state.velocity.dot(up);
            let free_rel_up = (v_next_world + gravity * dt - carry).dot(up);
            if prev_rel_up <= 1.0e-4 && free_rel_up <= 1.0e-6 {
                let cap_up = min_f32(prev_rel_up, 0.0);
                let excess = relative.dot(up) - cap_up;
                if excess > 0.0 {
                    relative = (relative - up * excess).clean();
                }
            }
        }
        state.velocity = relative;
        Ok(self.swimming)
    }
}
