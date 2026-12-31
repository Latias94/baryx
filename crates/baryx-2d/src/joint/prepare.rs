//! 2D joint substep preparation, warm-starting, and warm-start writeback.

use crate::body::response;
use baryx_core::solver_sets::Softness;
use baryx_foundation::math::{Vec2, clamp_f32, flush_subnormal_f32};

use crate::body::{BodyData2d, BodyState2d};

use super::{
    JointKind2d, JointRecord2d, PreparedJoint2d, ReactionPeak, active_angular_limit, active_limit,
    relative_angle_error, rigid_softness,
};

impl PreparedJoint2d {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        joint_index: u32,
        record: &JointRecord2d,
        body_a: &BodyData2d,
        body_b: &BodyData2d,
        encoded_a: u32,
        encoded_b: u32,
        h: f32,
        warm_start_scale: f32,
    ) -> Self {
        let (loc_a, loc_b) = match record.desc.kind {
            JointKind2d::Revolute {
                local_anchor_a,
                local_anchor_b,
                ..
            }
            | JointKind2d::Distance {
                local_anchor_a,
                local_anchor_b,
                ..
            }
            | JointKind2d::Weld {
                local_anchor_a,
                local_anchor_b,
                ..
            }
            | JointKind2d::Prismatic {
                local_anchor_a,
                local_anchor_b,
                ..
            }
            | JointKind2d::Wheel {
                local_anchor_a,
                local_anchor_b,
                ..
            }
            | JointKind2d::Pogo {
                local_anchor_a,
                local_anchor_b,
                ..
            } => (local_anchor_a, local_anchor_b),
            JointKind2d::Motor { linear_offset, .. } => (linear_offset, Vec2::ZERO),
            JointKind2d::Filter | JointKind2d::Mover { .. } => (Vec2::ZERO, Vec2::ZERO),
        };

        let r_a0 = body_a.transform.q.rotate(loc_a - body_a.local_center);
        let r_b0 = body_b.transform.q.rotate(loc_b - body_b.local_center);
        let base_delta_c = body_b.world_center - body_a.world_center;
        // A ranged distance has independent spring and unilateral impulses.
        // An explicit spring overrides the descriptor's rest-length drive.
        let distance = record.desc.kind.ranged_distance();
        let spring = record.desc.effective_spring(record.spring);
        let is_soft = record.desc.hertz > 0.0 && distance.is_none();
        let mut kind = record.desc.kind;
        if let JointKind2d::Motor {
            correction_factor, ..
        } = &mut kind
        {
            // The authored gain is per 1/60 second. Compose it over actual elapsed time.
            *correction_factor =
                1. - baryx_foundation::math::powf(1. - *correction_factor, 60. * h);
        }
        let softness = if is_soft {
            Softness::from_hertz_zeta(record.desc.hertz, record.desc.damping_ratio, h)
        } else {
            rigid_softness(h)
        };
        let spring_softness = match spring {
            Some(sp) if sp.hertz > 0.0 => Softness::from_hertz_zeta(sp.hertz, sp.damping_ratio, h),
            _ => Softness::RIGID,
        };
        let wheel_spring_softness = match record.desc.kind {
            JointKind2d::Wheel {
                spring_hertz,
                spring_damping_ratio,
                ..
            }
            | JointKind2d::Pogo {
                spring_hertz,
                spring_damping_ratio,
                ..
            } if spring_hertz > 0.0 => {
                Softness::from_hertz_zeta(spring_hertz, spring_damping_ratio, h)
            }
            _ => rigid_softness(h),
        };

        let warm_start_scale = if body_a.teleported || body_b.teleported {
            0.0
        } else {
            warm_start_scale
        };
        let mut motor_impulse = record.motor_impulse * warm_start_scale;
        if matches!(kind, JointKind2d::Revolute { .. }) {
            let cap = kind.revolute_drive().1 * h;
            motor_impulse = if cap > 0. {
                clamp_f32(motor_impulse, -cap, cap)
            } else {
                0.
            };
        }
        let spring_impulse = match spring {
            Some(sp) if sp.hertz > 0.0 => {
                let scaled = record.spring_impulse * warm_start_scale;
                if let Some(max_e) = sp.max_effort {
                    let cap = max_e * h;
                    clamp_f32(scaled, -cap, cap)
                } else {
                    scaled
                }
            }
            _ => 0.0,
        };
        Self {
            joint_index,
            peak: ReactionPeak::new(&record.desc),
            encoded_a,
            encoded_b,
            inv_mass_a: body_a.mobility(),
            inv_mass_b: body_b.mobility(),
            inv_i_a: body_a.inv_inertia,
            inv_i_b: body_b.inv_inertia,
            r_a0,
            r_b0,
            base_delta_c,
            base_q_a: body_a.transform.q,
            base_q_b: body_b.transform.q,
            softness,
            is_soft,
            kind,
            spring,
            spring_softness,
            limit_softness: record
                .desc
                .limit_spring
                .map(|s| Softness::from_hertz_zeta(s.hertz, s.damping_ratio, h)),
            wheel_spring_softness,
            linear_impulse: record.linear_impulse * warm_start_scale,
            angular_impulse: record.angular_impulse * warm_start_scale,
            motor_impulse,
            limit_impulse: record.limit_impulse * warm_start_scale,
            spring_impulse,
        }
    }

    #[inline(always)]
    pub fn clear_substep_impulses(&mut self) {
        self.linear_impulse = Vec2::ZERO;
        self.angular_impulse = 0.0;
        self.motor_impulse = 0.0;
        self.limit_impulse = 0.0;
        self.spring_impulse = 0.0;
    }

    pub fn warm_start(&mut self, sa: &mut BodyState2d, sb: &mut BodyState2d) {
        self.kind.clear_disabled_motors(
            &mut self.linear_impulse,
            &mut self.angular_impulse,
            &mut self.motor_impulse,
        );
        let r_a = sa.delta_rot.rotate(self.r_a0);
        let r_b = sb.delta_rot.rotate(self.r_b0);
        let dc = self.base_delta_c + (sb.delta_pos - sa.delta_pos);
        match self.kind {
            JointKind2d::Revolute {
                enable_limit,
                lower_angle,
                upper_angle,
                reference_angle,
                ..
            } => {
                if !enable_limit
                    || !active_angular_limit(
                        self.limit_impulse,
                        relative_angle_error(
                            (sa.delta_rot * self.base_q_a).normalize(),
                            (sb.delta_rot * self.base_q_b).normalize(),
                            reference_angle,
                        ),
                        lower_angle,
                        upper_angle,
                    )
                {
                    self.limit_impulse = 0.0;
                }
                let has_spring = self.spring.is_some_and(|sp| sp.hertz > 0.0);
                if !has_spring {
                    self.spring_impulse = 0.0;
                }
                let p = self.linear_impulse;
                let passive = self.kind.is_passive_revolute();
                let ang = if has_spring {
                    (if passive { 0.0 } else { self.motor_impulse })
                        + self.limit_impulse
                        + self.spring_impulse
                } else {
                    (if passive { 0.0 } else { self.motor_impulse }) + self.limit_impulse
                };
                sa.lin_vel -= response(p, self.inv_mass_a);
                sa.ang_vel -= self.inv_i_a * (r_a.perp_dot(p) + ang);
                sb.lin_vel += response(p, self.inv_mass_b);
                sb.ang_vel += self.inv_i_b * (r_b.perp_dot(p) + ang);
                if passive && self.motor_impulse != 0.0 {
                    self.apply_passive_revolute_impulse(sa, sb, r_a, r_b, self.motor_impulse);
                }
            }
            JointKind2d::Distance {
                min_length,
                max_length,
                ..
            } => {
                let has_spring = self.spring.is_some_and(|sp| sp.hertz > 0.0);
                if !has_spring {
                    self.spring_impulse = 0.0;
                }
                let d = (dc + r_b) - r_a;
                let cur_len = d.length();
                let limit_inactive = min_length < max_length
                    && ((min_length == 0.0 && cur_len <= max_length)
                        || (min_length..=max_length).contains(&cur_len)
                        || !active_limit(self.linear_impulse.x, cur_len, min_length, max_length));
                if limit_inactive {
                    self.linear_impulse = Vec2::ZERO;
                    if !has_spring {
                        return;
                    }
                }
                if cur_len <= 1.0e-6 && min_length == 0.0 && !has_spring {
                    self.linear_impulse = Vec2::ZERO;
                    return;
                }
                let axis = if cur_len > 1.0e-6 {
                    d * (1.0 / cur_len)
                } else {
                    (sa.delta_rot * self.base_q_a).normalize().rotate(Vec2::X)
                };
                let total_axial = if has_spring {
                    self.linear_impulse.x + self.spring_impulse
                } else {
                    self.linear_impulse.x
                };
                let p = axis * total_axial;
                sa.lin_vel -= response(p, self.inv_mass_a);
                sa.ang_vel -= self.inv_i_a * r_a.perp_dot(p);
                sb.lin_vel += response(p, self.inv_mass_b);
                sb.ang_vel += self.inv_i_b * r_b.perp_dot(p);
            }
            JointKind2d::Weld { .. } => {
                let p = self.linear_impulse;
                sa.lin_vel -= response(p, self.inv_mass_a);
                sa.ang_vel -= self.inv_i_a * (r_a.perp_dot(p) + self.angular_impulse);
                sb.lin_vel += response(p, self.inv_mass_b);
                sb.ang_vel += self.inv_i_b * (r_b.perp_dot(p) + self.angular_impulse);
            }
            JointKind2d::Prismatic {
                local_axis_a,
                enable_limit,
                lower_translation,
                upper_translation,
                ..
            } => {
                let axis = (sa.delta_rot * self.base_q_a)
                    .normalize()
                    .rotate(local_axis_a)
                    .normalize_or_zero();
                let perp = Vec2::new(-axis.y, axis.x);
                let d = (dc + r_b) - r_a;
                let s1 = (d + r_a).perp_dot(perp);
                let s2 = r_b.perp_dot(perp);
                let a1 = (d + r_a).perp_dot(axis);
                let a2 = r_b.perp_dot(axis);
                let perp_imp = self.linear_impulse.x;
                if !enable_limit
                    || !active_limit(
                        self.limit_impulse,
                        axis.dot(d),
                        lower_translation,
                        upper_translation,
                    )
                {
                    self.limit_impulse = 0.0;
                }
                let has_spring = self.spring.is_some_and(|sp| sp.hertz > 0.0);
                if !has_spring {
                    self.spring_impulse = 0.0;
                }
                let axial_imp = if has_spring {
                    self.motor_impulse + self.limit_impulse + self.spring_impulse
                } else {
                    self.motor_impulse + self.limit_impulse
                };
                let p = (perp * perp_imp) + (axis * axial_imp);
                sa.lin_vel -= response(p, self.inv_mass_a);
                sa.ang_vel -=
                    self.inv_i_a * ((s1 * perp_imp) + (a1 * axial_imp) + self.angular_impulse);
                sb.lin_vel += response(p, self.inv_mass_b);
                sb.ang_vel +=
                    self.inv_i_b * ((s2 * perp_imp) + (a2 * axial_imp) + self.angular_impulse);
            }
            JointKind2d::Motor { .. } => {
                let p = self.linear_impulse;
                sa.lin_vel -= response(p, self.inv_mass_a);
                sa.ang_vel -= self.inv_i_a * (r_a.perp_dot(p) + self.angular_impulse);
                sb.lin_vel += response(p, self.inv_mass_b);
                sb.ang_vel += self.inv_i_b * (r_b.perp_dot(p) + self.angular_impulse);
            }
            JointKind2d::Wheel {
                local_axis_a,
                enable_limit,
                lower_translation,
                upper_translation,
                spring_hertz,
                ..
            } => {
                let axis = (sa.delta_rot * self.base_q_a)
                    .normalize()
                    .rotate(local_axis_a)
                    .normalize_or_zero();
                let perp = Vec2::new(-axis.y, axis.x);
                let d = (dc + r_b) - r_a;
                let s1 = (d + r_a).perp_dot(perp);
                let s2 = r_b.perp_dot(perp);
                let a1 = (d + r_a).perp_dot(axis);
                let a2 = r_b.perp_dot(axis);
                if !enable_limit
                    || !active_limit(
                        self.limit_impulse,
                        axis.dot(d),
                        lower_translation,
                        upper_translation,
                    )
                {
                    self.limit_impulse = 0.0;
                }
                if spring_hertz <= 0.0 {
                    self.linear_impulse.y = 0.0;
                }
                let perp_imp = self.linear_impulse.x;
                let axial_imp = self.linear_impulse.y + self.limit_impulse;
                let p = (perp * perp_imp) + (axis * axial_imp);
                sa.lin_vel -= response(p, self.inv_mass_a);
                sa.ang_vel -=
                    self.inv_i_a * ((s1 * perp_imp) + (a1 * axial_imp) + self.motor_impulse);
                sb.lin_vel += response(p, self.inv_mass_b);
                sb.ang_vel +=
                    self.inv_i_b * ((s2 * perp_imp) + (a2 * axial_imp) + self.motor_impulse);
            }
            JointKind2d::Filter => {}
            JointKind2d::Mover { max_force, .. } => {
                if max_force.x <= 0.0 {
                    self.linear_impulse.x = 0.0;
                }
                if max_force.y <= 0.0 {
                    self.linear_impulse.y = 0.0;
                }
                let p = self.linear_impulse;
                sa.lin_vel -= response(p, self.inv_mass_a);
                sb.lin_vel += response(p, self.inv_mass_b);
            }
            JointKind2d::Pogo { local_axis_a, .. } => {
                let axis = (sa.delta_rot * self.base_q_a)
                    .normalize()
                    .rotate(local_axis_a)
                    .normalize_or_zero();
                let d = (dc + r_b) - r_a;
                let a1 = (d + r_a).perp_dot(axis);
                let a2 = r_b.perp_dot(axis);
                let dp = self.linear_impulse.x;
                let p = axis * dp;
                sa.lin_vel -= response(p, self.inv_mass_a);
                sa.ang_vel -= self.inv_i_a * (a1 * dp);
                sb.lin_vel += response(p, self.inv_mass_b);
                sb.ang_vel += self.inv_i_b * (a2 * dp);
            }
        }
    }

    pub fn store_into(&self, record: &mut JointRecord2d) {
        record.linear_impulse = Vec2::new(
            flush_subnormal_f32(self.linear_impulse.x),
            flush_subnormal_f32(self.linear_impulse.y),
        );
        record.angular_impulse = flush_subnormal_f32(self.angular_impulse);
        record.motor_impulse = flush_subnormal_f32(self.motor_impulse);
        record.limit_impulse = flush_subnormal_f32(self.limit_impulse);
        record.spring_impulse = flush_subnormal_f32(self.spring_impulse);
    }
}
