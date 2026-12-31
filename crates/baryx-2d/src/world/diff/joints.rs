//! Joint geometry, motor and warm-start comparisons.
use super::*;
fn joint_kind_tag_2d(k: JointKind2d) -> u64 {
    match k {
        JointKind2d::Revolute { .. } => 0,
        JointKind2d::Distance { .. } => 1,
        JointKind2d::Weld { .. } => 2,
        JointKind2d::Prismatic { .. } => 3,
        JointKind2d::Motor { .. } => 4,
        JointKind2d::Wheel { .. } => 5,
        JointKind2d::Filter => 6,
        JointKind2d::Mover { .. } => 7,
        JointKind2d::Pogo { .. } => 8,
    }
}

pub(super) fn diff_joint_record_2d<Pos>(
    id: JointId,
    a: &JointRecord2d,
    b: &JointRecord2d,
) -> Option<WorldStateDiff2d<Pos>> {
    if let Some(d) = check_bits_joint(id, "last_h", f32_bits(a.last_h), f32_bits(b.last_h)) {
        return Some(d);
    }
    let (da, db) = (&a.desc, &b.desc);
    if let Some(d) = first_diff!(check_bits_joint, id;
        "body_a" => da.body_a.raw(), db.body_a.raw(),
        "body_b" => da.body_b.raw(), db.body_b.raw(),
        "kind" => joint_kind_tag_2d(da.kind), joint_kind_tag_2d(db.kind),
        "break_force" => f32_bits(da.break_force.unwrap_or(0.)), f32_bits(db.break_force.unwrap_or(0.)),
        "break_torque" => f32_bits(da.break_torque.unwrap_or(0.)), f32_bits(db.break_torque.unwrap_or(0.)),
        "break_impulse" => f32_bits(da.break_impulse.unwrap_or(0.)), f32_bits(db.break_impulse.unwrap_or(0.)),
        "limit_hertz" => f32_bits(da.limit_spring.map_or(0., |s| s.hertz)), f32_bits(db.limit_spring.map_or(0., |s| s.hertz)),
        "limit_damping_ratio" => f32_bits(da.limit_spring.map_or(0., |s| s.damping_ratio)), f32_bits(db.limit_spring.map_or(0., |s| s.damping_ratio)),
        "hertz" => f32_bits(da.hertz), f32_bits(db.hertz),
        "damping_ratio" => f32_bits(da.damping_ratio), f32_bits(db.damping_ratio),
        "collide_connected" => u64::from(da.collide_connected), u64::from(db.collide_connected),
        "user_data" => da.user_data, db.user_data,
    ) {
        return Some(d);
    }

    match (da.kind, db.kind) {
        (
            JointKind2d::Revolute {
                local_anchor_a: la1,
                local_anchor_b: lb1,
                reference_angle: ra1,
                enable_limit: el1,
                lower_angle: lo1,
                upper_angle: hi1,
                enable_motor: em1,
                motor_speed: ms1,
                max_motor_torque: mt1,
                max_friction_torque: ft1,
            },
            JointKind2d::Revolute {
                local_anchor_a: la2,
                local_anchor_b: lb2,
                reference_angle: ra2,
                enable_limit: el2,
                lower_angle: lo2,
                upper_angle: hi2,
                enable_motor: em2,
                motor_speed: ms2,
                max_motor_torque: mt2,
                max_friction_torque: ft2,
            },
        ) => {
            if let Some(d) = first_diff!(check_bits_joint, id;
                "local_anchor_a.x" => f32_bits(la1.x), f32_bits(la2.x),
                "local_anchor_a.y" => f32_bits(la1.y), f32_bits(la2.y),
                "local_anchor_b.x" => f32_bits(lb1.x), f32_bits(lb2.x),
                "local_anchor_b.y" => f32_bits(lb1.y), f32_bits(lb2.y),
                "reference_angle" => f32_bits(ra1), f32_bits(ra2),
                "enable_limit" => u64::from(el1), u64::from(el2),
                "lower_angle" => f32_bits(lo1), f32_bits(lo2),
                "upper_angle" => f32_bits(hi1), f32_bits(hi2),
                "enable_motor" => u64::from(em1), u64::from(em2),
                "motor_speed" => f32_bits(ms1), f32_bits(ms2),
                "max_motor_torque" => f32_bits(mt1), f32_bits(mt2),
                "max_friction_torque" => f32_bits(ft1), f32_bits(ft2),
            ) {
                return Some(d);
            }
        }
        (
            JointKind2d::Distance {
                local_anchor_a: la1,
                local_anchor_b: lb1,
                length: l1,
                min_length: mn1,
                max_length: mx1,
            },
            JointKind2d::Distance {
                local_anchor_a: la2,
                local_anchor_b: lb2,
                length: l2,
                min_length: mn2,
                max_length: mx2,
            },
        ) => {
            if let Some(d) = first_diff!(check_bits_joint, id;
                "local_anchor_a.x" => f32_bits(la1.x), f32_bits(la2.x),
                "local_anchor_a.y" => f32_bits(la1.y), f32_bits(la2.y),
                "local_anchor_b.x" => f32_bits(lb1.x), f32_bits(lb2.x),
                "local_anchor_b.y" => f32_bits(lb1.y), f32_bits(lb2.y),
                "length" => f32_bits(l1), f32_bits(l2),
                "min_length" => f32_bits(mn1), f32_bits(mn2),
                "max_length" => f32_bits(mx1), f32_bits(mx2),
            ) {
                return Some(d);
            }
        }
        (
            JointKind2d::Weld {
                local_anchor_a: la1,
                local_anchor_b: lb1,
                reference_angle: ra1,
            },
            JointKind2d::Weld {
                local_anchor_a: la2,
                local_anchor_b: lb2,
                reference_angle: ra2,
            },
        ) => {
            if let Some(d) = first_diff!(check_bits_joint, id;
                "local_anchor_a.x" => f32_bits(la1.x), f32_bits(la2.x),
                "local_anchor_a.y" => f32_bits(la1.y), f32_bits(la2.y),
                "local_anchor_b.x" => f32_bits(lb1.x), f32_bits(lb2.x),
                "local_anchor_b.y" => f32_bits(lb1.y), f32_bits(lb2.y),
                "reference_angle" => f32_bits(ra1), f32_bits(ra2),
            ) {
                return Some(d);
            }
        }
        (
            JointKind2d::Prismatic {
                local_anchor_a: la1,
                local_anchor_b: lb1,
                local_axis_a: ax1,
                reference_angle: ra1,
                enable_limit: el1,
                lower_translation: lo1,
                upper_translation: hi1,
                enable_motor: em1,
                motor_speed: ms1,
                max_motor_force: mf1,
            },
            JointKind2d::Prismatic {
                local_anchor_a: la2,
                local_anchor_b: lb2,
                local_axis_a: ax2,
                reference_angle: ra2,
                enable_limit: el2,
                lower_translation: lo2,
                upper_translation: hi2,
                enable_motor: em2,
                motor_speed: ms2,
                max_motor_force: mf2,
            },
        ) => {
            if let Some(d) = first_diff!(check_bits_joint, id;
                "local_anchor_a.x" => f32_bits(la1.x), f32_bits(la2.x),
                "local_anchor_a.y" => f32_bits(la1.y), f32_bits(la2.y),
                "local_anchor_b.x" => f32_bits(lb1.x), f32_bits(lb2.x),
                "local_anchor_b.y" => f32_bits(lb1.y), f32_bits(lb2.y),
                "local_axis_a.x" => f32_bits(ax1.x), f32_bits(ax2.x),
                "local_axis_a.y" => f32_bits(ax1.y), f32_bits(ax2.y),
                "reference_angle" => f32_bits(ra1), f32_bits(ra2),
                "enable_limit" => u64::from(el1), u64::from(el2),
                "lower_translation" => f32_bits(lo1), f32_bits(lo2),
                "upper_translation" => f32_bits(hi1), f32_bits(hi2),
                "enable_motor" => u64::from(em1), u64::from(em2),
                "motor_speed" => f32_bits(ms1), f32_bits(ms2),
                "max_motor_force" => f32_bits(mf1), f32_bits(mf2),
            ) {
                return Some(d);
            }
        }
        (
            JointKind2d::Motor {
                linear_offset: lo1,
                angular_offset: ao1,
                max_force: mf1,
                max_torque: mt1,
                correction_factor: cf1,
            },
            JointKind2d::Motor {
                linear_offset: lo2,
                angular_offset: ao2,
                max_force: mf2,
                max_torque: mt2,
                correction_factor: cf2,
            },
        ) => {
            if let Some(d) = first_diff!(check_bits_joint, id;
                "linear_offset.x" => f32_bits(lo1.x), f32_bits(lo2.x),
                "linear_offset.y" => f32_bits(lo1.y), f32_bits(lo2.y),
                "angular_offset" => f32_bits(ao1), f32_bits(ao2),
                "max_force" => f32_bits(mf1), f32_bits(mf2),
                "max_torque" => f32_bits(mt1), f32_bits(mt2),
                "correction_factor" => f32_bits(cf1), f32_bits(cf2),
            ) {
                return Some(d);
            }
        }
        (
            JointKind2d::Wheel {
                local_anchor_a: la1,
                local_anchor_b: lb1,
                local_axis_a: ax1,
                enable_limit: el1,
                lower_translation: lo1,
                upper_translation: hi1,
                enable_motor: em1,
                motor_speed: ms1,
                max_motor_torque: mt1,
                spring_hertz: sh1,
                spring_damping_ratio: sd1,
            },
            JointKind2d::Wheel {
                local_anchor_a: la2,
                local_anchor_b: lb2,
                local_axis_a: ax2,
                enable_limit: el2,
                lower_translation: lo2,
                upper_translation: hi2,
                enable_motor: em2,
                motor_speed: ms2,
                max_motor_torque: mt2,
                spring_hertz: sh2,
                spring_damping_ratio: sd2,
            },
        ) => {
            if let Some(d) = first_diff!(check_bits_joint, id;
                "local_anchor_a.x" => f32_bits(la1.x), f32_bits(la2.x),
                "local_anchor_a.y" => f32_bits(la1.y), f32_bits(la2.y),
                "local_anchor_b.x" => f32_bits(lb1.x), f32_bits(lb2.x),
                "local_anchor_b.y" => f32_bits(lb1.y), f32_bits(lb2.y),
                "local_axis_a.x" => f32_bits(ax1.x), f32_bits(ax2.x),
                "local_axis_a.y" => f32_bits(ax1.y), f32_bits(ax2.y),
                "enable_limit" => u64::from(el1), u64::from(el2),
                "lower_translation" => f32_bits(lo1), f32_bits(lo2),
                "upper_translation" => f32_bits(hi1), f32_bits(hi2),
                "enable_motor" => u64::from(em1), u64::from(em2),
                "motor_speed" => f32_bits(ms1), f32_bits(ms2),
                "max_motor_torque" => f32_bits(mt1), f32_bits(mt2),
                "spring_hertz" => f32_bits(sh1), f32_bits(sh2),
                "spring_damping_ratio" => f32_bits(sd1), f32_bits(sd2),
            ) {
                return Some(d);
            }
        }
        (
            JointKind2d::Mover {
                target_linear_velocity: tv1,
                max_force: mf1,
            },
            JointKind2d::Mover {
                target_linear_velocity: tv2,
                max_force: mf2,
            },
        ) => {
            if let Some(d) = first_diff!(check_bits_joint, id;
                "target_linear_velocity.x" => f32_bits(tv1.x), f32_bits(tv2.x),
                "target_linear_velocity.y" => f32_bits(tv1.y), f32_bits(tv2.y),
                "max_force.x" => f32_bits(mf1.x), f32_bits(mf2.x),
                "max_force.y" => f32_bits(mf1.y), f32_bits(mf2.y),
            ) {
                return Some(d);
            }
        }
        (
            JointKind2d::Pogo {
                local_anchor_a: la1,
                local_anchor_b: lb1,
                local_axis_a: ax1,
                rest_length: rl1,
                spring_hertz: sh1,
                spring_damping_ratio: sd1,
            },
            JointKind2d::Pogo {
                local_anchor_a: la2,
                local_anchor_b: lb2,
                local_axis_a: ax2,
                rest_length: rl2,
                spring_hertz: sh2,
                spring_damping_ratio: sd2,
            },
        ) => {
            if let Some(d) = first_diff!(check_bits_joint, id;
                "local_anchor_a.x" => f32_bits(la1.x), f32_bits(la2.x),
                "local_anchor_a.y" => f32_bits(la1.y), f32_bits(la2.y),
                "local_anchor_b.x" => f32_bits(lb1.x), f32_bits(lb2.x),
                "local_anchor_b.y" => f32_bits(lb1.y), f32_bits(lb2.y),
                "local_axis_a.x" => f32_bits(ax1.x), f32_bits(ax2.x),
                "local_axis_a.y" => f32_bits(ax1.y), f32_bits(ax2.y),
                "rest_length" => f32_bits(rl1), f32_bits(rl2),
                "spring_hertz" => f32_bits(sh1), f32_bits(sh2),
                "spring_damping_ratio" => f32_bits(sd1), f32_bits(sd2),
            ) {
                return Some(d);
            }
        }
        _ => {}
    }

    if let Some(d) = check_bits_joint(
        id,
        "spring.present",
        u64::from(a.spring.is_some()),
        u64::from(b.spring.is_some()),
    ) {
        return Some(d);
    }
    if let (Some(sa), Some(sb)) = (a.spring, b.spring)
        && let Some(d) = first_diff!(check_bits_joint, id;
            "spring.hertz" => f32_bits(sa.hertz), f32_bits(sb.hertz),
            "spring.damping_ratio" => f32_bits(sa.damping_ratio), f32_bits(sb.damping_ratio),
            "spring.target" => f32_bits(sa.target), f32_bits(sb.target),
            "spring.max_effort_present" => u64::from(sa.max_effort.is_some()), u64::from(sb.max_effort.is_some()),
            "spring.max_effort" => f32_bits(sa.max_effort.unwrap_or(0.0)), f32_bits(sb.max_effort.unwrap_or(0.0)),
        )
    {
        return Some(d);
    }

    first_diff!(check_bits_joint, id;
        "linear_impulse.x" => f32_bits(a.linear_impulse.x), f32_bits(b.linear_impulse.x),
        "linear_impulse.y" => f32_bits(a.linear_impulse.y), f32_bits(b.linear_impulse.y),
        "angular_impulse" => f32_bits(a.angular_impulse), f32_bits(b.angular_impulse),
        "motor_impulse" => f32_bits(a.motor_impulse), f32_bits(b.motor_impulse),
        "limit_impulse" => f32_bits(a.limit_impulse), f32_bits(b.limit_impulse),
        "spring_impulse" => f32_bits(a.spring_impulse), f32_bits(b.spring_impulse),
    )
}
