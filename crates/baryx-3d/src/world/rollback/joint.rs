//! Canonical deterministic digest encoding for 3D joint links and warm caches.

use super::*;

pub(super) fn hash_joint_links(h: &mut CanonicalHasher, links: &[Link]) -> Res {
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
        h.push_vec3(d.frame.local_anchor_a)?;
        h.push_vec3(d.frame.local_anchor_b)?;
        h.push_quat(d.frame.local_rot_a)?;
        h.push_quat(d.frame.local_rot_b)?;
        use JointKind3d::*;
        match d.kind {
            Spherical => h.push_u32(0),
            Fixed => h.push_u32(1),
            Distance(l, u) => {
                h.push_u32(2);
                h.push_f32(l)?;
                h.push_f32(u)?
            }
            Revolute(b, m) | Prismatic(b, m) => {
                h.push_u32(if matches!(d.kind, Revolute(..)) { 3 } else { 4 });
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
    }
    Ok(())
}
