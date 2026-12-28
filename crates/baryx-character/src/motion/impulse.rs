use crate::state::{Result, Vector, finite};
use baryx_foundation::math::{flush_subnormal_f32, max_zero_f32, min_f32};

pub(crate) fn normal_impulse<V: Vector>(
    relative_velocity: V,
    normal: V,
    bias: f32,
    inverse_masses: [f32; 2],
    accumulated: f32,
) -> Result<f32> {
    let inverse_mass = flush_subnormal_f32(inverse_masses[0] + inverse_masses[1]);
    if inverse_mass == 0. {
        return Ok(accumulated);
    }
    let closing_speed = flush_subnormal_f32(relative_velocity.dot(normal) + bias);
    let next = accumulated + closing_speed / inverse_mass;
    finite(next.is_finite() && inverse_mass.is_finite())?;
    Ok(flush_subnormal_f32(project_impulse(next, f32::INFINITY)))
}

fn project_impulse(impulse: f32, limit: f32) -> f32 {
    min_f32(max_zero_f32(impulse), limit)
}

pub(super) fn push_budget_scale(total: f32, budget: f32) -> f32 {
    if total > budget {
        project_impulse(total, budget) / total
    } else {
        1.
    }
}
