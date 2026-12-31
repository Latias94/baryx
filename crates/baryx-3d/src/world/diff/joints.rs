use super::*;

fn joint_kind_tag_3d(k: JointKind3d) -> u64 {
    match k {
        JointKind3d::Spherical => 0,
        JointKind3d::Distance(..) => 1,
        JointKind3d::Revolute(..) => 2,
        JointKind3d::Prismatic(..) => 3,
        JointKind3d::Fixed => 4,
        JointKind3d::Motor(..) => 5,
        JointKind3d::Generic6Dof(_) => 6,
        JointKind3d::Gear(_) => 7,
        JointKind3d::RackAndPinion(_) => 8,
        JointKind3d::Pulley(_) => 9,
        JointKind3d::SwingTwist(_) => 10,
        JointKind3d::Path(_) => 11,
    }
}

fn opt_f32_bits(v: Option<f32>) -> u64 {
    match v {
        None => u64::MAX,
        Some(x) => f32_bits(x),
    }
}

pub(super) fn diff_link_3d<P: WorldPos3>(
    id: JointId,
    a: &Link,
    b: &Link,
) -> Option<WorldStateDiff3d<P>> {
    let (da, db) = (&a.desc, &b.desc);
    for (field, x, y) in [
        (
            "break_impulse",
            opt_f32_bits(da.break_impulse),
            opt_f32_bits(db.break_impulse),
        ),
        (
            "limit_spring.hertz",
            opt_f32_bits(da.limit_spring.map(|s| s.hertz)),
            opt_f32_bits(db.limit_spring.map(|s| s.hertz)),
        ),
        (
            "limit_spring.damping_ratio",
            opt_f32_bits(da.limit_spring.map(|s| s.damping_ratio)),
            opt_f32_bits(db.limit_spring.map(|s| s.damping_ratio)),
        ),
        (
            "extra_substeps",
            da.extra_substeps.into(),
            db.extra_substeps.into(),
        ),
        (
            "extra_solver_iterations",
            da.extra_solver_iterations.into(),
            db.extra_solver_iterations.into(),
        ),
    ] {
        if let Some(d) = check_joint(id, field, x, y) {
            return Some(d);
        }
    }
    if let Some(d) = check_joint(id, "body_a", da.body_a.raw(), db.body_a.raw())
        .or_else(|| check_joint(id, "body_b", da.body_b.raw(), db.body_b.raw()))
        .or_else(|| {
            check_joint(
                id,
                "kind",
                joint_kind_tag_3d(da.kind),
                joint_kind_tag_3d(db.kind),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_anchor_a.x",
                f32_bits(da.frame.local_anchor_a.x),
                f32_bits(db.frame.local_anchor_a.x),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_anchor_a.y",
                f32_bits(da.frame.local_anchor_a.y),
                f32_bits(db.frame.local_anchor_a.y),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_anchor_a.z",
                f32_bits(da.frame.local_anchor_a.z),
                f32_bits(db.frame.local_anchor_a.z),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_anchor_b.x",
                f32_bits(da.frame.local_anchor_b.x),
                f32_bits(db.frame.local_anchor_b.x),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_anchor_b.y",
                f32_bits(da.frame.local_anchor_b.y),
                f32_bits(db.frame.local_anchor_b.y),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_anchor_b.z",
                f32_bits(da.frame.local_anchor_b.z),
                f32_bits(db.frame.local_anchor_b.z),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_a.x",
                f32_bits(da.frame.local_rot_a.x),
                f32_bits(db.frame.local_rot_a.x),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_a.y",
                f32_bits(da.frame.local_rot_a.y),
                f32_bits(db.frame.local_rot_a.y),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_a.z",
                f32_bits(da.frame.local_rot_a.z),
                f32_bits(db.frame.local_rot_a.z),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_a.w",
                f32_bits(da.frame.local_rot_a.w),
                f32_bits(db.frame.local_rot_a.w),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_b.x",
                f32_bits(da.frame.local_rot_b.x),
                f32_bits(db.frame.local_rot_b.x),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_b.y",
                f32_bits(da.frame.local_rot_b.y),
                f32_bits(db.frame.local_rot_b.y),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_b.z",
                f32_bits(da.frame.local_rot_b.z),
                f32_bits(db.frame.local_rot_b.z),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "frame.local_rot_b.w",
                f32_bits(da.frame.local_rot_b.w),
                f32_bits(db.frame.local_rot_b.w),
            )
        })
        .or_else(|| check_joint(id, "hertz", f32_bits(da.hertz), f32_bits(db.hertz)))
        .or_else(|| check_joint(id, "zeta", f32_bits(da.zeta), f32_bits(db.zeta)))
        .or_else(|| {
            check_joint(
                id,
                "collide_connected",
                u64::from(da.collide_connected),
                u64::from(db.collide_connected),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "break_force",
                opt_f32_bits(da.break_force),
                opt_f32_bits(db.break_force),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "break_torque",
                opt_f32_bits(da.break_torque),
                opt_f32_bits(db.break_torque),
            )
        })
        .or_else(|| check_joint(id, "user_data", da.user_data, db.user_data))
    {
        return Some(d);
    }

    if let Some(d) = diff_joint_kind_3d(id, da.kind, db.kind) {
        return Some(d);
    }

    check_joint(
        id,
        "cache.linear.x",
        f32_bits(a.cache.linear.x),
        f32_bits(b.cache.linear.x),
    )
    .or_else(|| {
        check_joint(
            id,
            "cache.linear.y",
            f32_bits(a.cache.linear.y),
            f32_bits(b.cache.linear.y),
        )
    })
    .or_else(|| {
        check_joint(
            id,
            "cache.linear.z",
            f32_bits(a.cache.linear.z),
            f32_bits(b.cache.linear.z),
        )
    })
    .or_else(|| {
        check_joint(
            id,
            "cache.angular.x",
            f32_bits(a.cache.angular.x),
            f32_bits(b.cache.angular.x),
        )
    })
    .or_else(|| {
        check_joint(
            id,
            "cache.angular.y",
            f32_bits(a.cache.angular.y),
            f32_bits(b.cache.angular.y),
        )
    })
    .or_else(|| {
        check_joint(
            id,
            "cache.angular.z",
            f32_bits(a.cache.angular.z),
            f32_bits(b.cache.angular.z),
        )
    })
    .or_else(|| {
        check_joint(
            id,
            "cache.phase",
            f32_bits(a.cache.phase),
            f32_bits(b.cache.phase),
        )
    })
    .or_else(|| {
        for i in 0..7 {
            if let Some(d) = check_joint(
                id,
                "cache.rows",
                f32_bits(a.cache.rows[i]),
                f32_bits(b.cache.rows[i]),
            ) {
                return Some(d);
            }
        }
        None
    })
}

fn diff_joint_kind_3d<P: WorldPos3>(
    id: JointId,
    a: JointKind3d,
    b: JointKind3d,
) -> Option<WorldStateDiff3d<P>> {
    match (a, b) {
        (JointKind3d::Distance(lo1, hi1), JointKind3d::Distance(lo2, hi2)) => {
            check_joint(id, "distance.min", f32_bits(lo1), f32_bits(lo2))
                .or_else(|| check_joint(id, "distance.max", f32_bits(hi1), f32_bits(hi2)))
        }
        (JointKind3d::Revolute(r1), JointKind3d::Revolute(r2))
            if r1.max_friction_torque != r2.max_friction_torque =>
        {
            check_joint(
                id,
                "revolute.max_friction_torque",
                f32_bits(r1.max_friction_torque),
                f32_bits(r2.max_friction_torque),
            )
        }
        (
            JointKind3d::Revolute(crate::RevoluteJoint3d {
                limits: l1,
                drive: d1,
                ..
            }),
            JointKind3d::Revolute(crate::RevoluteJoint3d {
                limits: l2,
                drive: d2,
                ..
            }),
        )
        | (JointKind3d::Prismatic(l1, d1), JointKind3d::Prismatic(l2, d2)) => {
            let (lo1, hi1) = l1.map_or((None, None), |(x, y)| (Some(x), Some(y)));
            let (lo2, hi2) = l2.map_or((None, None), |(x, y)| (Some(x), Some(y)));
            let (sp1, ef1) = d1.map_or((None, None), |d| (Some(d.speed), Some(d.max_effort)));
            let (sp2, ef2) = d2.map_or((None, None), |d| (Some(d.speed), Some(d.max_effort)));
            check_joint(id, "limit.lo", opt_f32_bits(lo1), opt_f32_bits(lo2))
                .or_else(|| check_joint(id, "limit.hi", opt_f32_bits(hi1), opt_f32_bits(hi2)))
                .or_else(|| check_joint(id, "drive.speed", opt_f32_bits(sp1), opt_f32_bits(sp2)))
                .or_else(|| {
                    check_joint(id, "drive.max_effort", opt_f32_bits(ef1), opt_f32_bits(ef2))
                })
        }
        (JointKind3d::Motor(v1, w1, f1, t1), JointKind3d::Motor(v2, w2, f2, t2)) => {
            check_joint(id, "motor.lin.x", f32_bits(v1.x), f32_bits(v2.x))
                .or_else(|| check_joint(id, "motor.lin.y", f32_bits(v1.y), f32_bits(v2.y)))
                .or_else(|| check_joint(id, "motor.lin.z", f32_bits(v1.z), f32_bits(v2.z)))
                .or_else(|| check_joint(id, "motor.ang.x", f32_bits(w1.x), f32_bits(w2.x)))
                .or_else(|| check_joint(id, "motor.ang.y", f32_bits(w1.y), f32_bits(w2.y)))
                .or_else(|| check_joint(id, "motor.ang.z", f32_bits(w1.z), f32_bits(w2.z)))
                .or_else(|| check_joint(id, "motor.max_force", f32_bits(f1), f32_bits(f2)))
                .or_else(|| check_joint(id, "motor.max_torque", f32_bits(t1), f32_bits(t2)))
        }
        (JointKind3d::SwingTwist(s1), JointKind3d::SwingTwist(s2)) => check_joint(
            id,
            "swing_twist.normal_half_cone_angle",
            f32_bits(s1.normal_half_cone_angle),
            f32_bits(s2.normal_half_cone_angle),
        )
        .or_else(|| {
            check_joint(
                id,
                "swing_twist.plane_half_cone_angle",
                f32_bits(s1.plane_half_cone_angle),
                f32_bits(s2.plane_half_cone_angle),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "swing_twist.twist_min",
                f32_bits(s1.twist_min),
                f32_bits(s2.twist_min),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "swing_twist.twist_max",
                f32_bits(s1.twist_max),
                f32_bits(s2.twist_max),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "swing_twist.max_friction_torque",
                f32_bits(s1.max_friction_torque),
                f32_bits(s2.max_friction_torque),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "swing_twist.has_motor",
                u64::from(s1.motor.is_some()),
                u64::from(s2.motor.is_some()),
            )
        })
        .or_else(|| {
            let (Some(m1), Some(m2)) = (s1.motor, s2.motor) else {
                return None;
            };
            check_joint(
                id,
                "swing_twist.motor.target.x",
                f32_bits(m1.target_orientation.x),
                f32_bits(m2.target_orientation.x),
            )
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.target.y",
                    f32_bits(m1.target_orientation.y),
                    f32_bits(m2.target_orientation.y),
                )
            })
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.target.z",
                    f32_bits(m1.target_orientation.z),
                    f32_bits(m2.target_orientation.z),
                )
            })
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.target.w",
                    f32_bits(m1.target_orientation.w),
                    f32_bits(m2.target_orientation.w),
                )
            })
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.swing.frequency",
                    f32_bits(m1.swing.frequency),
                    f32_bits(m2.swing.frequency),
                )
            })
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.swing.max_torque",
                    f32_bits(m1.swing.max_torque),
                    f32_bits(m2.swing.max_torque),
                )
            })
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.twist.frequency",
                    f32_bits(m1.twist.frequency),
                    f32_bits(m2.twist.frequency),
                )
            })
            .or_else(|| {
                check_joint(
                    id,
                    "swing_twist.motor.twist.max_torque",
                    f32_bits(m1.twist.max_torque),
                    f32_bits(m2.twist.max_torque),
                )
            })
        }),
        (JointKind3d::Generic6Dof(a6), JointKind3d::Generic6Dof(b6)) => {
            for (x, y) in a6.iter().zip(b6.iter()) {
                let tag = |ax: JointAxis3d| match ax {
                    JointAxis3d::Free => 0u64,
                    JointAxis3d::Locked => 1,
                    JointAxis3d::Limited(..) => 2,
                    JointAxis3d::Motorized(_) => 3,
                };
                if let Some(d) = check_joint(id, "generic6dof.axis", tag(*x), tag(*y)) {
                    return Some(d);
                }
                match (*x, *y) {
                    (JointAxis3d::Limited(lo1, hi1), JointAxis3d::Limited(lo2, hi2)) => {
                        if let Some(d) =
                            check_joint(id, "generic6dof.limit.lo", f32_bits(lo1), f32_bits(lo2))
                                .or_else(|| {
                                    check_joint(
                                        id,
                                        "generic6dof.limit.hi",
                                        f32_bits(hi1),
                                        f32_bits(hi2),
                                    )
                                })
                        {
                            return Some(d);
                        }
                    }
                    (JointAxis3d::Motorized(d1), JointAxis3d::Motorized(d2)) => {
                        if let Some(d) = check_joint(
                            id,
                            "generic6dof.drive.speed",
                            f32_bits(d1.speed),
                            f32_bits(d2.speed),
                        )
                        .or_else(|| {
                            check_joint(
                                id,
                                "generic6dof.drive.max_effort",
                                f32_bits(d1.max_effort),
                                f32_bits(d2.max_effort),
                            )
                        }) {
                            return Some(d);
                        }
                    }
                    _ => {}
                }
            }
            None
        }
        (JointKind3d::Gear(g1), JointKind3d::Gear(g2)) => {
            check_joint(id, "gear.ratio", f32_bits(g1.ratio), f32_bits(g2.ratio))
                .or_else(|| {
                    check_joint(
                        id,
                        "gear.axis_a.x",
                        f32_bits(g1.axis_a.x),
                        f32_bits(g2.axis_a.x),
                    )
                })
                .or_else(|| {
                    check_joint(
                        id,
                        "gear.axis_a.y",
                        f32_bits(g1.axis_a.y),
                        f32_bits(g2.axis_a.y),
                    )
                })
                .or_else(|| {
                    check_joint(
                        id,
                        "gear.axis_a.z",
                        f32_bits(g1.axis_a.z),
                        f32_bits(g2.axis_a.z),
                    )
                })
                .or_else(|| {
                    check_joint(
                        id,
                        "gear.axis_b.x",
                        f32_bits(g1.axis_b.x),
                        f32_bits(g2.axis_b.x),
                    )
                })
                .or_else(|| {
                    check_joint(
                        id,
                        "gear.axis_b.y",
                        f32_bits(g1.axis_b.y),
                        f32_bits(g2.axis_b.y),
                    )
                })
                .or_else(|| {
                    check_joint(
                        id,
                        "gear.axis_b.z",
                        f32_bits(g1.axis_b.z),
                        f32_bits(g2.axis_b.z),
                    )
                })
        }
        (JointKind3d::RackAndPinion(r1), JointKind3d::RackAndPinion(r2)) => check_joint(
            id,
            "rack.pitch_radius",
            f32_bits(r1.pitch_radius),
            f32_bits(r2.pitch_radius),
        ),
        (JointKind3d::Pulley(p1), JointKind3d::Pulley(p2)) => check_joint(
            id,
            "pulley.max_length",
            f32_bits(p1.max_length),
            f32_bits(p2.max_length),
        )
        .or_else(|| check_joint(id, "pulley.ratio", f32_bits(p1.ratio), f32_bits(p2.ratio)))
        .or_else(|| {
            check_joint(
                id,
                "pulley.allow_slack",
                u64::from(p1.allow_slack),
                u64::from(p2.allow_slack),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "pulley.ground_anchor_a.x",
                f64_bits(p1.ground_anchor_a.x),
                f64_bits(p2.ground_anchor_a.x),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "pulley.ground_anchor_a.y",
                f64_bits(p1.ground_anchor_a.y),
                f64_bits(p2.ground_anchor_a.y),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "pulley.ground_anchor_a.z",
                f64_bits(p1.ground_anchor_a.z),
                f64_bits(p2.ground_anchor_a.z),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "pulley.ground_anchor_b.x",
                f64_bits(p1.ground_anchor_b.x),
                f64_bits(p2.ground_anchor_b.x),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "pulley.ground_anchor_b.y",
                f64_bits(p1.ground_anchor_b.y),
                f64_bits(p2.ground_anchor_b.y),
            )
        })
        .or_else(|| {
            check_joint(
                id,
                "pulley.ground_anchor_b.z",
                f64_bits(p1.ground_anchor_b.z),
                f64_bits(p2.ground_anchor_b.z),
            )
        }),
        (JointKind3d::Path(p1), JointKind3d::Path(p2)) => {
            check_joint(id, "path.path_id", p1.path_id.raw(), p2.path_id.raw())
                .or_else(|| {
                    check_joint(
                        id,
                        "path.rotation_mode",
                        p1.rotation_mode as u64,
                        p2.rotation_mode as u64,
                    )
                })
                .or_else(|| {
                    check_joint(
                        id,
                        "path.max_friction_force",
                        f32_bits(p1.max_friction_force),
                        f32_bits(p2.max_friction_force),
                    )
                })
                .or_else(|| {
                    let (lo1, hi1) = p1.limits.map_or((None, None), |(x, y)| (Some(x), Some(y)));
                    let (lo2, hi2) = p2.limits.map_or((None, None), |(x, y)| (Some(x), Some(y)));
                    check_joint(id, "path.limit.lo", opt_f32_bits(lo1), opt_f32_bits(lo2)).or_else(
                        || check_joint(id, "path.limit.hi", opt_f32_bits(hi1), opt_f32_bits(hi2)),
                    )
                })
                .or_else(|| {
                    let tag = |m: Option<PathMotor3d>| match m {
                        None => 0u64,
                        Some(PathMotor3d::Velocity { .. }) => 1,
                        Some(PathMotor3d::Position { .. }) => 2,
                    };
                    check_joint(id, "path.motor.kind", tag(p1.motor), tag(p2.motor)).or_else(|| {
                        match (p1.motor, p2.motor) {
                            (
                                Some(PathMotor3d::Velocity {
                                    target_speed: s1,
                                    max_force: f1,
                                }),
                                Some(PathMotor3d::Velocity {
                                    target_speed: s2,
                                    max_force: f2,
                                }),
                            ) => check_joint(
                                id,
                                "path.motor.target_speed",
                                f32_bits(s1),
                                f32_bits(s2),
                            )
                            .or_else(|| {
                                check_joint(id, "path.motor.max_force", f32_bits(f1), f32_bits(f2))
                            }),
                            (
                                Some(PathMotor3d::Position {
                                    target_fraction: t1,
                                    frequency: hz1,
                                    damping_ratio: z1,
                                    max_force: f1,
                                }),
                                Some(PathMotor3d::Position {
                                    target_fraction: t2,
                                    frequency: hz2,
                                    damping_ratio: z2,
                                    max_force: f2,
                                }),
                            ) => check_joint(
                                id,
                                "path.motor.target_fraction",
                                f32_bits(t1),
                                f32_bits(t2),
                            )
                            .or_else(|| {
                                check_joint(
                                    id,
                                    "path.motor.frequency",
                                    f32_bits(hz1),
                                    f32_bits(hz2),
                                )
                            })
                            .or_else(|| {
                                check_joint(
                                    id,
                                    "path.motor.damping_ratio",
                                    f32_bits(z1),
                                    f32_bits(z2),
                                )
                            })
                            .or_else(|| {
                                check_joint(id, "path.motor.max_force", f32_bits(f1), f32_bits(f2))
                            }),
                            _ => None,
                        }
                    })
                })
        }
        _ => None,
    }
}
