//! Canonical deterministic digest encoding for 3D joint links and warm caches.

use super::*;

pub(super) fn hash_joint_links(h: &mut CanonicalHasher, links: LinkIter<'_>) -> Res {
    h.push_u64(links.len() as u64);
    for j in links {
        let d = j.desc;
        h.push_u64(j.id.raw());
        h.push_u64(d.body_a.raw());
        h.push_u64(d.body_b.raw());
        h.push_u32(d.collide_connected as u32);
        h.push_f32(d.hertz)?;
        h.push_f32(d.zeta)?;
        h.push_u32(d.extra_substeps);
        h.push_u32(d.extra_solver_iterations);
        h.push_u64(d.user_data);
        h.push_vec3(d.frame.local_anchor_a)?;
        h.push_vec3(d.frame.local_anchor_b)?;
        h.push_quat(d.frame.local_rot_a)?;
        h.push_quat(d.frame.local_rot_b)?;
        use JointKind3d::*;
        // An extension tag outside the kind range leaves legacy byte streams
        // unchanged when neither threshold is set.
        if d.break_force.is_some() || d.break_torque.is_some() {
            h.push_u32(u32::MAX);
            h.push_f32(d.break_force.unwrap_or(0.))?;
            h.push_f32(d.break_torque.unwrap_or(0.))?;
        }
        if d.break_impulse.is_some() || d.limit_spring.is_some() {
            h.push_u32(u32::MAX - 1);
            h.push_f32(d.break_impulse.unwrap_or(0.))?;
            h.push_f32(d.limit_spring.map_or(0., |s| s.hertz))?;
            h.push_f32(d.limit_spring.map_or(0., |s| s.damping_ratio))?;
        }
        match d.kind {
            Gear(g) => {
                h.push_u32(7);
                h.push_vec3(g.axis_a)?;
                h.push_vec3(g.axis_b)?;
                h.push_f32(g.ratio)?;
                h.push_f32(j.cache.phase)?;
            }
            RackAndPinion(r) => {
                h.push_u32(8);
                h.push_vec3(r.slide_axis_a)?;
                h.push_vec3(r.hinge_axis_b)?;
                h.push_f32(r.pitch_radius)?;
                h.push_f32(j.cache.phase)?;
            }
            Pulley(p) => {
                h.push_u32(9);
                h.push_dvec3(p.ground_anchor_a)?;
                h.push_dvec3(p.ground_anchor_b)?;
                h.push_f32(p.ratio)?;
                h.push_f32(p.max_length)?;
                h.push_u32(p.allow_slack as u32);
            }
            SwingTwist(st) => {
                h.push_u32(binary::friction_tag(10, st.max_friction_torque));
                h.push_f32(st.normal_half_cone_angle)?;
                h.push_f32(st.plane_half_cone_angle)?;
                h.push_f32(st.twist_min)?;
                h.push_f32(st.twist_max)?;
                h.push_u32(st.motor.is_some() as u32);
                if let Some(m) = st.motor {
                    h.push_quat(m.target_orientation)?;
                    h.push_vec3(m.target_angular_velocity)?;
                    for sp in [m.swing, m.twist] {
                        h.push_f32(sp.frequency)?;
                        h.push_f32(sp.damping_ratio)?;
                        h.push_f32(sp.max_torque)?;
                    }
                }
                if st.max_friction_torque > 0. {
                    h.push_f32(st.max_friction_torque)?;
                }
            }
            Path(pc) => {
                h.push_u32(11);
                h.push_u64(pc.path_id.raw());
                h.push_u32(pc.rotation_mode as u32);
                h.push_f32(pc.max_friction_force)?;
                h.push_u32(pc.limits.is_some() as u32);
                if let Some((lo, hi)) = pc.limits {
                    h.push_f32(lo)?;
                    h.push_f32(hi)?;
                }
                match pc.motor {
                    None => h.push_u32(0),
                    Some(PathMotor3d::Velocity {
                        target_speed,
                        max_force,
                    }) => {
                        h.push_u32(1);
                        h.push_f32(target_speed)?;
                        h.push_f32(max_force)?;
                    }
                    Some(PathMotor3d::Position {
                        target_fraction,
                        frequency,
                        damping_ratio,
                        max_force,
                    }) => {
                        h.push_u32(2);
                        h.push_f32(target_fraction)?;
                        h.push_f32(frequency)?;
                        h.push_f32(damping_ratio)?;
                        h.push_f32(max_force)?;
                    }
                }
                h.push_f32(j.cache.phase)?;
            }
            Spherical => h.push_u32(0),
            Fixed => h.push_u32(1),
            Distance(l, u) => {
                h.push_u32(2);
                h.push_f32(l)?;
                h.push_f32(u)?
            }
            Revolute(crate::RevoluteJoint3d {
                limits: b,
                drive: m,
                ..
            })
            | Prismatic(b, m) => {
                let (tag, torque) = if let Revolute(r) = d.kind {
                    (3, r.max_friction_torque)
                } else {
                    (4, 0.)
                };
                h.push_u32(binary::friction_tag(tag, torque));
                h.push_u32(b.is_some() as u32);
                if let Some((l, u)) = b {
                    h.push_f32(l)?;
                    h.push_f32(u)?;
                }
                h.push_u32(m.is_some() as u32);
                if let Some(v) = m {
                    h.push_f32(v.speed)?;
                    h.push_f32(v.max_effort)?;
                }
                if torque > 0. {
                    h.push_f32(torque)?;
                }
            }
            Motor(v, w, f, t) => {
                h.push_u32(5);
                h.push_vec3(v)?;
                h.push_vec3(w)?;
                h.push_f32(f)?;
                h.push_f32(t)?
            }
            Generic6Dof(spec) => {
                h.push_u32(6);
                for a in spec {
                    match a {
                        JointAxis3d::Free => h.push_u32(0),
                        JointAxis3d::Locked => h.push_u32(1),
                        JointAxis3d::Limited(l, u) => {
                            h.push_u32(2);
                            h.push_f32(l)?;
                            h.push_f32(u)?
                        }
                        JointAxis3d::Motorized(v) => {
                            h.push_u32(3);
                            h.push_f32(v.speed)?;
                            h.push_f32(v.max_effort)?
                        }
                    }
                }
            }
        }
        h.push_vec3(j.cache.linear)?;
        h.push_vec3(j.cache.angular)?;
        for v in j.cache.rows {
            h.push_f32(v)?;
        }
        h.push_f32(j.cache.last_h)?;
    }
    Ok(())
}
