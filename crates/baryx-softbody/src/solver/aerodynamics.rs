use super::*;

/// World-space face aerodynamics fast path without local drivers or weight maps.
pub(super) fn apply_face_aerodynamics_world_fast<P>(
    a: &SoftBodyAsset3d,
    c: SoftBodyConfig3d,
    f: &mut Frame<P>,
    w: &[f32],
    h: f32,
) {
    let half_rho = 0.5 * c.air_density;
    if half_rho <= 0.0 {
        return;
    }
    for (face, &[i0, i1, i2]) in a.faces.iter().enumerate() {
        if is_bit_set(&f.torn_faces, face) {
            continue;
        }
        if w[i0] == 0.0 && w[i1] == 0.0 && w[i2] == 0.0 {
            continue;
        }
        let e1 = f.x[i1] - f.x[i0];
        let e2 = f.x[i2] - f.x[i0];
        let cross = e1.cross(e2);
        let area2 = cross.length();
        if area2 < 1e-12 {
            continue;
        }
        let area = 0.5 * area2;
        let n = cross * (1.0 / area2);
        let v_tri = (f.velocity[i0] + f.velocity[i1] + f.velocity[i2]) * (1.0 / 3.0);
        let v_rel = v_tri - f.wind;
        let speed = v_rel.length();
        if speed < 1e-10 {
            continue;
        }
        let inv_speed = 1.0 / speed;
        let v_hat = v_rel * inv_speed;
        let cos_theta = v_hat.dot(n);

        let drag_factor =
            half_rho * c.aerodynamic_drag * area * (abs_f32(cos_theta) + 0.05) * speed;
        let f_drag = -v_rel * drag_factor;

        let n_perp = n - v_hat * cos_theta;
        let f_lift = -n_perp * (half_rho * c.aerodynamic_lift * area * speed * speed * cos_theta);

        let impulse_drag = f_drag * (h / 3.0);
        let impulse_lift = f_lift * (h / 3.0);

        for i in [i0, i1, i2] {
            let wi = w[i];
            if wi <= 0.0 {
                continue;
            }
            let mut dv_drag = impulse_drag * wi;
            let dv_drag_len = dv_drag.length();
            let v_rel_i = f.velocity[i] - f.wind;
            let max_dv = v_rel_i.length();
            if dv_drag_len > max_dv && dv_drag_len > 1e-20 {
                dv_drag = dv_drag * (max_dv / dv_drag_len);
            }
            let mut dv_lift = impulse_lift * wi;
            let lift_len = dv_lift.length();
            if lift_len > max_dv && lift_len > 1e-20 {
                dv_lift = dv_lift * (max_dv / lift_len);
            }
            f.velocity[i] += dv_drag + dv_lift;
        }
    }
}

pub(super) struct AirFrame {
    pub(super) origin: DVec3,
    pub(super) q: Quat,
    pub(super) delta: SubstepFrameDelta,
}

impl AirFrame {
    fn wind<P>(&self, f: &Frame<P>, point: Vec3) -> Vec3 {
        let mut wind = f.wind;
        if f.wind_zone_count > 0 {
            let p = self.origin.offset(self.q.rotate(point));
            wind += sample_wind_zones(&f.wind_zones[..f.wind_zone_count], p, f.wind_time);
        }
        self.q.inv_rotate(wind)
    }

    fn velocity<P>(&self, a: &SoftBodyAsset3d, f: &Frame<P>, i: usize) -> Vec3 {
        // Fixed pins store zero local velocity. Free particles include the inertial carry.
        let local = if matches!(f.pins[i], Pin::Fixed(_)) {
            Vec3::ZERO
        } else {
            f.velocity[i]
                - self.delta.carried_velocity(
                    f.x[i],
                    f.local_space,
                    vertex_world_influence(a, f, i),
                )
        };
        local - self.delta.induced_wind(f.local_space)
    }
}

/// Integrate the normal pressure on a cylinder. Sample every segment before applying
/// impulses so neighboring segments see the same incoming endpoint velocities.
pub(super) fn apply_rod_drag<P>(
    a: &SoftBodyAsset3d,
    c: SoftBodyConfig3d,
    f: &mut Frame<P>,
    w: &[f32],
    air: &AirFrame,
    vel: &mut [Vec3],
    h: f32,
) {
    let k = 0.5 * c.air_density * c.aerodynamic_drag;
    if k <= 0.0 {
        return;
    }
    for (i, v) in vel[..f.active_particles].iter_mut().enumerate() {
        *v = air.velocity(a, f, i);
    }
    for rod in &a.rods {
        let [i, j] = rod.vertices;
        let edge = f.x[j] - f.x[i];
        let len = edge.length();
        if len <= 1e-10 {
            continue;
        }
        let tangent = edge * (1.0 / len);
        let rel = (vel[i] + vel[j]) * 0.5 - air.wind(f, (f.x[i] + f.x[j]) * 0.5);
        let perp = rel - tangent * rel.dot(tangent);
        let area = (a.radii[i] + a.radii[j]) * len;
        let drag = a
            .weight_map
            .as_ref()
            .map_or(1.0, |m| (m.drag[i] + m.drag[j]) * 0.5);
        let impulse = 0.5 * h * k * drag * area * perp.length();
        // Cap the shared impulse, retaining the 50/50 split even for unequal masses.
        let max_w = max_f32(w[i], w[j]);
        if max_w > 0.0 {
            let half = perp * min_f32(0.5 / max_w, impulse);
            f.velocity[i] -= half * w[i];
            f.velocity[j] -= half * w[j];
        }
    }
}

/// General per-face aerodynamics supporting local reference frames, wind zones, induced wind,
/// per-vertex drag/lift weight maps, and split-vertex faces.
pub(super) fn apply_face_aerodynamics_general<P: WorldPos3>(
    a: &SoftBodyAsset3d,
    c: SoftBodyConfig3d,
    f: &mut Frame<P>,
    w: &[f32],
    air: &AirFrame,
    h: f32,
) {
    let half_rho = 0.5 * c.air_density;
    if half_rho <= 0.0 {
        return;
    }

    let wm = a.weight_map.as_ref();
    let base_n = f.base_particles;
    let face_count = a.faces.len();
    for face in 0..face_count {
        if is_bit_set(&f.torn_faces, face) {
            continue;
        }
        let [i0, i1, i2] = if f.split_dirty {
            f.dyn_faces[face].map(|v| v as usize)
        } else {
            a.faces[face]
        };
        if w[i0] == 0.0 && w[i1] == 0.0 && w[i2] == 0.0 {
            continue;
        }
        let e1 = f.x[i1] - f.x[i0];
        let e2 = f.x[i2] - f.x[i0];
        let cross = e1.cross(e2);
        let area2 = cross.length();
        if area2 < 1e-12 {
            continue;
        }
        let area = 0.5 * area2;
        let n = cross * (1.0 / area2);

        let centroid = (f.x[i0] + f.x[i1] + f.x[i2]) * (1.0 / 3.0);
        let wind_local = air.wind(f, centroid);
        let (drag_mult, lift_mult) = if let Some(wm) = wm {
            let b0 = base_vertex(i0, base_n, &f.split_parent);
            let b1 = base_vertex(i1, base_n, &f.split_parent);
            let b2 = base_vertex(i2, base_n, &f.split_parent);
            (
                (wm.drag[b0] + wm.drag[b1] + wm.drag[b2]) * (1.0 / 3.0),
                (wm.lift[b0] + wm.lift[b1] + wm.lift[b2]) * (1.0 / 3.0),
            )
        } else {
            (1.0, 1.0)
        };

        let rel = [i0, i1, i2].map(|i| air.velocity(a, f, i) - wind_local);
        let v_rel = (rel[0] + rel[1] + rel[2]) * (1.0 / 3.0);
        let speed = v_rel.length();
        if speed < 1e-10 {
            continue;
        }
        let inv_speed = 1.0 / speed;
        let v_hat = v_rel * inv_speed;
        let cos_theta = v_hat.dot(n);

        let drag_factor = half_rho
            * (c.aerodynamic_drag * drag_mult)
            * area
            * (abs_f32(cos_theta) + 0.05)
            * speed;
        let f_drag = -v_rel * drag_factor;

        let n_perp = n - v_hat * cos_theta;
        let f_lift = -n_perp
            * (half_rho * (c.aerodynamic_lift * lift_mult) * area * speed * speed * cos_theta);

        let impulse_drag = f_drag * (h / 3.0);
        let impulse_lift = f_lift * (h / 3.0);

        for (i, v_rel_i) in [i0, i1, i2].into_iter().zip(rel) {
            let wi = w[i];
            if wi <= 0.0 {
                continue;
            }
            let mut dv_drag = impulse_drag * wi;
            let dv_drag_len = dv_drag.length();

            let max_dv = v_rel_i.length();
            if dv_drag_len > max_dv && dv_drag_len > 1e-20 {
                dv_drag = dv_drag * (max_dv / dv_drag_len);
            }
            let mut dv_lift = impulse_lift * wi;
            let lift_len = dv_lift.length();
            if lift_len > max_dv && lift_len > 1e-20 {
                dv_lift = dv_lift * (max_dv / lift_len);
            }
            f.velocity[i] += dv_drag + dv_lift;
        }
    }
}

/// World-space particle wind drag fast path for faceless 1D chains and point clouds.
pub(super) fn apply_particle_wind_world_fast<P>(
    f: &mut Frame<P>,
    w: &[f32],
    c: SoftBodyConfig3d,
    h: f32,
) {
    let k = max_f32(0.0, c.aerodynamic_drag * c.air_density * 0.1);
    if k <= 0.0 {
        return;
    }
    for i in 0..f.active_particles {
        if w[i] <= 0.0 {
            continue;
        }
        let v_rel = f.velocity[i] - f.wind;
        let speed = v_rel.length();
        if speed > 1e-10 {
            let factor = min_f32(1.0, k * speed * h * w[i]);
            f.velocity[i] -= v_rel * factor;
        }
    }
}

/// General particle wind drag for unstructured point clouds with local frames, wind zones,
/// and per-vertex weight maps.
pub(super) fn apply_particle_wind_general<P: WorldPos3>(
    a: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    w: &[f32],
    c: SoftBodyConfig3d,
    air: &AirFrame,
    h: f32,
) {
    let base_k = max_f32(0.0, c.aerodynamic_drag * c.air_density * 0.1);
    if base_k <= 0.0 {
        return;
    }

    let wm = a.weight_map.as_ref();
    let base_n = f.base_particles;
    for i in 0..f.active_particles {
        if w[i] <= 0.0 {
            continue;
        }
        let wind_local = air.wind(f, f.x[i]);
        let drag_m = wm.map_or(1.0, |m| m.drag[base_vertex(i, base_n, &f.split_parent)]);
        let k = base_k * drag_m;
        let v_rel = air.velocity(a, f, i) - wind_local;
        let speed = v_rel.length();
        if speed > 1e-10 && k > 0.0 {
            let factor = min_f32(1.0, k * speed * h * w[i]);
            f.velocity[i] -= v_rel * factor;
        }
    }
}

/// Closed-surface ideal-gas internal pressure (`P = nRT / V`, Jolt `ApplyPressure`).
pub(super) fn apply_pressure<P>(
    a: &SoftBodyAsset3d,
    c: SoftBodyConfig3d,
    f: &mut Frame<P>,
    w: &[f32],
    h: f32,
) {
    if f.x.is_empty() || f.split_dirty || f.torn_faces.iter().any(|&word| word != 0) {
        return;
    }
    let mut lo = f.x[0];
    let mut hi = lo;
    for &p in &f.x[1..f.active_particles] {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let ref_p = (lo + hi) * 0.5;
    let mut six_volume = 0.0_f32;
    for &[i0, i1, i2] in &a.faces {
        let a0 = f.x[i0] - ref_p;
        let a1 = f.x[i1] - ref_p;
        let a2 = f.x[i2] - ref_p;
        six_volume += a0.cross(a1).dot(a2);
    }
    if six_volume <= 1e-12 || !six_volume.is_finite() {
        return;
    }
    let coeff = c.pressure * h / six_volume;
    for &[i0, i1, i2] in &a.faces {
        let impulse = (f.x[i1] - f.x[i0]).cross(f.x[i2] - f.x[i0]) * coeff;
        for i in [i0, i1, i2] {
            if w[i] > 0.0 {
                f.velocity[i] += impulse * w[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baryx_3d::{BodyPose3d, Quat};

    #[test]
    fn torn_tet_faces_match_explicit_surface_removal_for_wind() {
        let a = SoftBodyAsset3d::tetrahedral_box(1, 1, 1, 1., 1., 0., 0.).unwrap();
        let [u, v] = a.distances[0].vertices;
        let remaining: Vec<_> = a
            .faces
            .iter()
            .copied()
            .filter(|face| !(face.contains(&u) && face.contains(&v)))
            .collect();
        assert_eq!(remaining.len(), a.faces.len() - 2);
        let reference = a.clone().with_faces(remaining).unwrap();
        let pose = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
        let c = SoftBodyConfig3d::default();
        let mut torn = Frame::new(&a, pose, c).unwrap();
        let mut expected = Frame::new(&reference, pose, c).unwrap();
        assert!(mark_edge_torn(&a, &mut torn, 0));
        for (asset, f) in [(&a, &mut torn), (&reference, &mut expected)] {
            f.wind = Vec3::ONE;
            apply_face_aerodynamics_world_fast(asset, c, f, &asset.weights, 0.01);
        }
        assert_eq!(torn.velocity, expected.velocity);
        assert!(torn.velocity.iter().any(|&v| v != Vec3::ZERO));
    }

    #[test]
    fn punctured_tet_vents_pressure_at_any_local_origin() {
        let a = SoftBodyAsset3d::tetrahedral_box(1, 1, 1, 1., 1., 0., 0.).unwrap();
        let c = SoftBodyConfig3d {
            pressure: 2.,
            ..Default::default()
        };
        for shift in [Vec3::ZERO, Vec3::new(27., -31., 13.)] {
            let mut f = Frame::new(&a, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), c).unwrap();
            f.recenter_local(shift);
            apply_pressure(&a, c, &mut f, &a.weights, 0.01);
            assert!(f.velocity.iter().any(|&v| v != Vec3::ZERO));
            f.velocity.fill(Vec3::ZERO);
            assert!(mark_edge_torn(&a, &mut f, 0));
            apply_pressure(&a, c, &mut f, &a.weights, 0.01);
            assert!(f.velocity.iter().all(|&v| v == Vec3::ZERO));
        }
    }
}
