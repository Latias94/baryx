use super::*;
use baryx::foundation::math::{abs_f32, atan2, clamp_f32, cos, sin};
use baryx_softbody::{
    AngleLimit3d, DihedralBendConstraint3d, DistanceConstraint3d, HairStrandDesc3d,
    LocalCollider3d, LocalSpaceConfig3d, SoftBodyAsset3d as Asset, SoftBodyConfig3d as Config,
    SoftBodyController3d as Soft, StrandGradient3d, VertexWeightMap3d,
};
use std::f32::consts::PI;

fn advance(w: &mut World3d, bodies: &mut [Soft], dt: f32) {
    for body in bodies {
        body.prepare_step(w, dt, &InlineScheduler).unwrap();
    }
    w.step(dt).unwrap();
}

pub(super) fn cloth(scale: Scale) -> ExtensionRecord {
    let mut w = scene();
    let n = scale.size(9, 15);
    let asset = Asset::cloth_grid(n, n, 0.2, 0.02, 1e-6, 0.001).unwrap();
    let mut bodies: Vec<_> = (0..scale.size(1, 4))
        .map(|i| {
            let pose = BodyPose3d::new(Vec3::new(i as f32 * 4., 4., 0.), Quat::IDENTITY);
            let mut b = Soft::new(
                asset.clone(),
                pose,
                Config {
                    enable_rigid_coupling: false,
                    iterations: 3,
                    ..Default::default()
                },
            )
            .unwrap();
            b.set_wind(Vec3::Z * 3.).unwrap();
            b
        })
        .collect();
    let mut m = Meter::default();
    let (mut strain, mut bend, mut sway) = (0., 0., 0.);
    for i in 0..WARM + scale.frames() {
        m.frame(&mut w, i, |w| advance(w, &mut bodies, DT));
        for b in &mut bodies {
            m.check(b.particle_velocities().iter().all(|v| v.is_finite()));
            let p = b.particle_positions();
            m.check(p.iter().all(|x| x.is_finite()));
            sway = max_f32(sway, p[n * n - 1].z.abs());
            for edge in asset.distance_constraints() {
                let [a, b] = edge.vertices.map(|k| p[k]);
                strain = max_f32(strain, ((a - b).length() / edge.rest_length - 1.).abs());
            }
            // Adjacent triangles have opposite winding around the shared edge.
            for hinge in asset.bending_constraints() {
                let [a, b, c, d] = hinge.vertices.map(|k| p[k]);
                let left = (b - a).cross(c - a).normalize_or_zero();
                let right = (d - a).cross(b - a).normalize_or_zero();
                bend = max_f32(bend, 1. - left.dot(right));
            }
        }
    }
    let ok = strain < 0.05 && bend < 0.2 && sway > 0.01 && m.peak == 0;
    m.finish(
        "E4",
        ok,
        vec![
            ("max_strain", strain.into()),
            ("bend_1_minus_cos", bend.into()),
            ("sway_m", sway.into()),
            ("particles", (n * n * bodies.len()) as f64),
        ],
    )
}

pub(super) fn volume(scale: Scale) -> ExtensionRecord {
    let mut w = scene();
    floor(&mut w);
    let n = scale.size(2, 3);
    let asset = Asset::tetrahedral_box(n, n, n, 0.2, 0.1, 1e-6, 1e-10).unwrap();
    let rest: f64 = asset
        .volume_constraints()
        .iter()
        .map(|t| f64::from(t.rest_volume))
        .sum();
    let config = Config {
        restitution: 0.65,
        substeps: 8,
        iterations: 4,
        ..Default::default()
    };
    let mut bodies: Vec<_> = (0..scale.size(1, 8))
        .map(|i| {
            let pose = BodyPose3d::new(Vec3::new(i as f32 * 2., 0.6, 0.), Quat::IDENTITY);
            Soft::new(asset.clone(), pose, config).unwrap()
        })
        .collect();
    let mut m = Meter::default();
    let mut drift = 0.;
    let mut inverted = 0;
    let mut bounce = vec![0.; bodies.len()];
    for i in 0..WARM + scale.frames() {
        m.frame(&mut w, i, |w| advance(w, &mut bodies, DT));
        for (b, peak) in bodies.iter_mut().zip(&mut bounce) {
            let p = b.particle_positions();
            m.check(p.iter().all(|x| x.is_finite() && x.y > 0.06));
            let mut v = 0.;
            for row in asset.volume_constraints() {
                let [a, b, c, d] = row.vertices.map(|k| p[k]);
                let signed = f64::from((b - a).cross(c - a).dot(d - a)) / 6.;
                inverted += usize::from(signed <= 0.);
                v += signed;
            }
            m.check(v.is_finite());
            drift = max_f64(drift, ((v - rest) / rest).abs());
            let velocities = b.particle_velocities();
            m.check(velocities.iter().all(|v| v.is_finite()));
            *peak = max_f32(
                *peak,
                velocities.iter().map(|v| v.y).sum::<f32>() / velocities.len() as f32,
            );
        }
    }
    let rebound = bounce.into_iter().fold(f32::INFINITY, min_f32);
    m.finish(
        "E5",
        drift < 0.02 && inverted == 0 && rebound > 0.5,
        vec![
            ("max_volume_drift", drift),
            ("inversions", inverted as f64),
            ("min_bounce_m_s", rebound.into()),
            (
                "tets",
                (asset.volume_constraints().len() * bodies.len()) as f64,
            ),
        ],
    )
}

#[derive(Default)]
struct Catch {
    down: f32,
    up: f32,
    mass: f32,
    impulse: f32,
    deflection: f32,
    penetration: f32,
}

pub(super) fn coupling(scale: Scale) -> ExtensionRecord {
    let mut w = scene();
    let mut sheets = Vec::new();
    let mut loads = Vec::new();
    // Signed dihedral bend compliance has SI units rad^2/(N*m) ~= isometric_m_per_N / spacing^2
    // (0.001 / 0.14^2 ~= 0.05), matching `crates/baryx-softbody/tests/coupling.rs`.
    let asset = Asset::cloth_grid(11, 11, 0.14, 0.012, 1e-5, 0.05).unwrap();
    let config = Config {
        gravity_scale: 0.,
        iterations: 4,
        restitution: 0.15,
        ..Default::default()
    };
    for j in 0..scale.size(1, 4) {
        let center = Vec3::X * (j as f32 * 3.);
        let mut shape = if j % 2 == 0 {
            sphere(0.21)
        } else {
            cube(Vec3::splat(0.16))
        };
        shape.density = if j % 2 == 0 { 5. } else { 6. };
        let mass = shape.shape.mass_properties(shape.density).mass;
        let id = add(
            &mut w,
            BodyDesc3d::dynamic_at(center + Vec3::Y * 0.75),
            shape,
        )
        .0;
        let pose = BodyPose3d::new(
            center + Vec3::new(-0.7, 0., 0.7),
            Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2),
        );
        let mut b = Soft::new(asset.clone(), pose, config).unwrap();
        let start = b.particle_positions().to_vec();
        for (k, &p) in start.iter().enumerate() {
            if k % 11 == 0 || k % 11 == 10 || k >= 110 {
                b.set_particle_pin(k, p).unwrap();
            }
        }
        let anchor = Vec3::Y * 0.32;
        let mut bob = BodyDesc3d::dynamic_at(start[120] - anchor);
        bob.linear_velocity = Vec3::X * 0.6;
        let pendulum = add(&mut w, bob, sphere(0.07)).0;
        b.attach_particle_to_body(120, pendulum, anchor).unwrap();
        sheets.push(b);
        loads.push((
            id,
            pendulum,
            Catch {
                mass,
                ..Default::default()
            },
        ));
    }
    let mut m = Meter::default();
    let mut snapshot = World3dSnapshot::default();
    let mut history = Vec::new();
    let mut saved = Vec::new();
    let signature = |w: &World3d, sheets: &[Soft]| {
        let mut h = baryx::foundation::hash::CanonicalHasher::new("baryx.bench.sheets");
        for sheet in sheets {
            sheet.encode_deterministic(&mut h);
        }
        (digest(w), h.finalize())
    };
    // Record an untimed 120 Hz reference trajectory through first impact.
    // Replay must reproduce both rigid and host-owned XPBD state.
    let dt = DT * 0.5;
    for i in 0..WARM + scale.frames() {
        if i == WARM {
            w.capture_snapshot(&mut snapshot);
            for b in &sheets {
                let mut bytes = Vec::new();
                b.capture_state(&mut bytes);
                saved.push(bytes);
            }
        }
        advance(&mut w, &mut sheets, dt);
        m.check(w.events().quarantined.is_empty());
        if i >= WARM {
            history.push(signature(&w, &sheets));
        }
    }
    w.restore_snapshot(&snapshot).unwrap();
    for (b, bytes) in sheets.iter_mut().zip(saved) {
        b.restore_state(&bytes).unwrap();
    }
    let mut mismatches = 0;
    drop(snapshot);
    for (i, expected) in history.into_iter().enumerate() {
        m.frame(&mut w, i + WARM, |w| advance(w, &mut sheets, dt));
        mismatches += usize::from(signature(&w, &sheets) != expected);
        for (j, (b, (id, bob, c))) in sheets.iter_mut().zip(&mut loads).enumerate() {
            m.check(finite(&w, *id) && finite(&w, *bob) && pos(&w, *id).y > -0.2);
            let vy = w.body_velocity(*id).unwrap().0.y;
            // The cloth is the only non-gravitational source of load momentum.
            c.impulse = max_f32(
                c.impulse,
                c.mass * (vy - w.gravity().y * w.step_index() as f32 * dt),
            );
            c.down = min_f32(c.down, vy);
            if c.down < -2. {
                c.up = max_f32(c.up, vy);
            }
            m.check(b.particle_velocities().iter().all(|v| v.is_finite()));
            let p = b.particle_positions();
            c.deflection = max_f32(c.deflection, -p[60].y);
            for (&x, &r) in p.iter().zip(asset.collision_radii()) {
                m.check(x.is_finite());
                let load_pose = w.body_transform(*id).unwrap();
                let local = load_pose.q.conjugate().rotate(x - load_pose.p);
                let penetration = if j % 2 == 0 {
                    r + 0.21 - local.length()
                } else {
                    let half = Vec3::splat(0.16);
                    let outside = (local.abs() - half).max(Vec3::ZERO);
                    let outside_distance = outside.length();
                    if outside_distance > 0. {
                        r - outside_distance
                    } else {
                        let depth = half - local.abs();
                        r + min_f32(min_f32(depth.x, depth.y), depth.z)
                    }
                };
                c.penetration = max_f32(c.penetration, max_f32(penetration, 0.));
            }
        }
    }
    let mut impulse = f32::INFINITY;
    let mut up = f32::INFINITY;
    let mut sag = f32::INFINITY;
    let mut penetration = 0.;
    for (_, _, c) in loads {
        impulse = min_f32(impulse, c.impulse);
        up = min_f32(up, c.up);
        sag = min_f32(sag, c.deflection);
        penetration = max_f32(penetration, c.penetration);
        m.check(c.up < 5. && c.deflection < 0.5);
    }
    m.finish(
        "E6",
        impulse > 0.3 && up > 0.1 && sag > 0.015 && penetration < 0.03 && mismatches == 0,
        vec![
            ("min_rebound_m_s", up.into()),
            ("min_impulse_ns", impulse.into()),
            ("min_deflection_m", sag.into()),
            ("penetration_m", penetration.into()),
            ("replay_mismatches", mismatches as f64),
            ("sheets", sheets.len() as f64),
        ],
    )
}

fn build_anisotropic_two_layer_skirt(cols: usize, rows: usize) -> (Asset, usize) {
    let su = 0.05;
    let sv = 0.075;
    let half_w = 0.5 * (cols - 1) as f32 * su;
    let inner = Asset::cloth_anisotropic(
        cols, rows, su, sv, 0.015, 1.0e-6, 1.5e-4, 5.0e-5, 1.5e-3, 3.0e-3, None,
    )
    .unwrap();
    let outer = Asset::cloth_anisotropic(
        cols, rows, su, sv, 0.015, 1.0e-6, 3.0e-4, 8.0e-5, 1.5e-3, 5.0e-3, None,
    )
    .unwrap();
    let layer_n = inner.particle_count();
    let total_n = layer_n * 2;
    let mut rest = Vec::with_capacity(total_n);
    let mut weights = Vec::with_capacity(total_n);
    let mut radii = Vec::with_capacity(total_n);
    let mut distances =
        Vec::with_capacity(inner.distance_constraints().len() + outer.distance_constraints().len());
    let mut bends =
        Vec::with_capacity(inner.bending_constraints().len() + outer.bending_constraints().len());
    let mut faces = Vec::with_capacity(inner.faces().len() + outer.faces().len());
    let mut wm = VertexWeightMap3d::uniform(total_n);

    for (layer, src) in [(0u8, &inner), (1u8, &outer)] {
        let base = usize::from(layer) * layer_n;
        let z_off = if layer == 0 { 0.155 } else { 0.205 };
        for (k, &p) in src.rest_positions().iter().enumerate() {
            let row = k / cols;
            let v_frac = row as f32 / (rows - 1) as f32;
            let idx = base + k;
            rest.push(Vec3::new(p.x - half_w, p.y, z_off));
            weights.push(src.inverse_masses()[k]);
            radii.push(0.008);
            wm.cloth_layer[idx] = layer;
            wm.world_transform_influence[idx] = 0.25 + 0.65 * v_frac;
            wm.damping[idx] = 1.5;
        }
        for e in src.distance_constraints() {
            distances.push(DistanceConstraint3d::new(
                [base + e.vertices[0], base + e.vertices[1]],
                e.rest_length,
                e.compliance,
            ));
        }
        for b in src.bending_constraints() {
            bends.push(DihedralBendConstraint3d::new(
                [
                    base + b.vertices[0],
                    base + b.vertices[1],
                    base + b.vertices[2],
                    base + b.vertices[3],
                ],
                b.rest_angle,
                b.compliance,
            ));
        }
        for &[a, b, c] in src.faces() {
            faces.push([base + a, base + b, base + c]);
        }
    }

    let asset = Asset::try_new(rest, weights, radii, distances, bends, Vec::new())
        .unwrap()
        .with_faces(faces)
        .unwrap()
        .with_vertex_weight_map(wm)
        .unwrap();
    (asset, layer_n)
}

fn build_anime_body_proxies(kick_rad: f32, stance_rad: f32) -> [LocalCollider3d; 5] {
    let pelvis =
        LocalCollider3d::capsule(Vec3::new(0.0, 0.06, 0.0), Vec3::new(0.0, 0.42, 0.0), 0.115);
    let head = LocalCollider3d::sphere(Vec3::new(0.0, 0.56, 0.0), 0.10);
    let r_hip = Vec3::new(0.075, -0.055, 0.0);
    let r_dir = Vec3::new(0.0, -cos(kick_rad), sin(kick_rad));
    let right_leg = LocalCollider3d::tapered_capsule(r_hip, r_hip + r_dir * 0.36, 0.068, 0.048);
    let l_hip = Vec3::new(-0.075, -0.055, 0.0);
    let l_dir = Vec3::new(0.0, -cos(stance_rad), sin(stance_rad));
    let left_leg = LocalCollider3d::tapered_capsule(l_hip, l_hip + l_dir * 0.36, 0.068, 0.048);
    let floor_plane = LocalCollider3d::plane(Vec3::Y, -0.85);
    [pelvis, head, right_leg, left_leg, floor_plane]
}

fn anime_motion_at(tick: usize, total: usize) -> (BodyPose3d, f32, f32) {
    let t = (tick + 1) as f32 * DT;
    let u = (tick + 1) as f32 / total as f32;
    let char_pos = Vec3::new(10.0 * t, 1.0, 0.0);
    let char_rot = Quat::from_axis_angle(Vec3::Y, 3.0 * t);
    let kick_rad = sin(u * PI) * 1.40;
    let stance_rad = sin(u * PI) * 0.25;
    (BodyPose3d::new(char_pos, char_rot), kick_rad, stance_rad)
}

fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

fn measure_angle_limit_theta(lim: &AngleLimit3d, positions: &[Vec3]) -> Option<f32> {
    let ref_axis = if lim.parent == lim.vertex {
        lim.rest_axis
    } else {
        let cur_parent = (positions[lim.vertex] - positions[lim.parent]).normalize_or_zero();
        if cur_parent == Vec3::ZERO {
            lim.rest_axis
        } else {
            let cross = lim.rest_parent_axis.cross(cur_parent);
            let sin_a = cross.length();
            let cos_a = clamp_f32(lim.rest_parent_axis.dot(cur_parent), -1.0, 1.0);
            if sin_a > 1e-6 {
                let q = Quat::from_axis_angle(cross * (1.0 / sin_a), atan2(sin_a, cos_a));
                q.rotate(lim.rest_axis).normalize_or_zero()
            } else if cos_a < 0.0 {
                -lim.rest_axis
            } else {
                lim.rest_axis
            }
        }
    };
    if ref_axis == Vec3::ZERO {
        return None;
    }
    let dir = (positions[lim.child] - positions[lim.vertex]).normalize_or_zero();
    if dir == Vec3::ZERO {
        return None;
    }
    let sin_t = ref_axis.cross(dir).length();
    let cos_t = clamp_f32(ref_axis.dot(dir), -1.0, 1.0);
    Some(atan2(sin_t, cos_t))
}

pub(super) fn anime_secondary_motion(scale: Scale) -> ExtensionRecord {
    let mut w = scene();
    let cols = scale.size(7, 11);
    let rows = scale.size(5, 7);
    let (skirt_asset, layer_verts) = build_anisotropic_two_layer_skirt(cols, rows);
    let layer_faces = skirt_asset.faces().len() / 2;
    let segs = scale.size(7, 10);
    let seg_len = 0.075;
    let angle_limit_rad = 0.20_f32;
    let make_tail = |x_sign: f32| {
        let root = Vec3::new(x_sign * 0.125, 0.55, -0.06);
        let dir = Vec3::new(x_sign * 0.12, -1.0, -0.15).normalize_or_zero();
        let pts = (0..=segs)
            .map(|k| root + dir * (k as f32 * seg_len))
            .collect();
        let mut desc = HairStrandDesc3d::new(pts, 0.01);
        desc.material.radius = StrandGradient3d::new(0.01, 0.008, 0.0, 1.0);
        desc.material.bend_compliance = 0.18;
        desc.material.stretch_compliance = 1.0e-8;
        desc.material.gravity_preload_factor = 0.5;
        desc.material.world_transform_influence = StrandGradient3d::new(0.35, 0.95, 0.0, 1.0);
        desc.material.angle_limit = Some(angle_limit_rad);
        desc.material.enable_lra = true;
        desc
    };
    let hair_asset = Asset::hair_strands(&[make_tail(-1.0), make_tail(1.0)]).unwrap();
    let angle_limit_count = hair_asset.angle_limits().len();
    let strand_rest_len = segs as f32 * seg_len;
    let strand_verts = segs + 1;

    let local_space = LocalSpaceConfig3d {
        linear_inertia_scale: 0.3,
        angular_inertia_scale: 0.3,
        max_frame_linear_velocity: 18.0,
        max_frame_angular_velocity: 18.0,
        induced_wind_scale: 0.15,
    };
    let init_pose = BodyPose3d::new(Vec3::Y, Quat::IDENTITY);
    let mut skirt = Soft::new(
        skirt_asset.clone(),
        init_pose,
        Config {
            substeps: 6,
            iterations: 4,
            damping: 2.0,
            enable_rigid_coupling: false,
            enable_self_collision: true,
            enable_surface_self_collision: true,
            local_space,
            ..Default::default()
        },
    )
    .unwrap();
    let hair_local_space = LocalSpaceConfig3d {
        linear_inertia_scale: 0.75,
        angular_inertia_scale: 0.75,
        max_frame_linear_velocity: 18.0,
        max_frame_angular_velocity: 18.0,
        induced_wind_scale: 0.0,
    };
    let mut hair = Soft::new(
        hair_asset.clone(),
        init_pose,
        Config {
            substeps: 6,
            iterations: 6,
            damping: 0.5,
            enable_rigid_coupling: false,
            local_space: hair_local_space,
            ..Default::default()
        },
    )
    .unwrap();

    let init_proxies = build_anime_body_proxies(0.0, 0.0);
    skirt.set_local_colliders(&init_proxies).unwrap();
    hair.set_local_colliders(&init_proxies).unwrap();

    let total = WARM + scale.frames();
    let step_pair = |w: &mut World3d, skirt: &mut Soft, hair: &mut Soft, tick: usize| {
        let (frame, kick_rad, stance_rad) = anime_motion_at(tick, total);
        skirt.set_reference_frame(frame, DT).unwrap();
        hair.set_reference_frame(frame, DT).unwrap();
        let proxies = build_anime_body_proxies(kick_rad, stance_rad);
        for (idx, col) in proxies.iter().enumerate() {
            skirt.update_local_collider_pose(idx, col.shape).unwrap();
            hair.update_local_collider_pose(idx, col.shape).unwrap();
        }
        skirt.prepare_step(w, DT, &InlineScheduler).unwrap();
        hair.prepare_step(w, DT, &InlineScheduler).unwrap();
        w.step(DT).unwrap();
    };

    let mut m = Meter::default();
    let mut snapshot = World3dSnapshot::default();
    let mut history = Vec::with_capacity(scale.frames());
    let mut saved_skirt = Vec::new();
    let mut saved_hair = Vec::new();
    for i in 0..total {
        if i == WARM {
            w.capture_snapshot(&mut snapshot);
            skirt.capture_state(&mut saved_skirt);
            hair.capture_state(&mut saved_hair);
        }
        step_pair(&mut w, &mut skirt, &mut hair, i);
        m.check(w.events().quarantined.is_empty());
        if i >= WARM {
            history.push((digest(&w), skirt.state_digest(), hair.state_digest()));
        }
    }
    w.restore_snapshot(&snapshot).unwrap();
    skirt.restore_state(&saved_skirt).unwrap();
    hair.restore_state(&saved_hair).unwrap();
    drop(snapshot);

    let mut skirt_local = vec![Vec3::ZERO; skirt.particle_count()];
    let mut hair_local = vec![Vec3::ZERO; hair.particle_count()];
    let mut rod_rots = vec![Quat::IDENTITY; hair_asset.rod_stretch_shear_constraints().len()];
    let mut max_pen = 0.0f32;
    let mut min_layer_sep = f32::INFINITY;
    let mut layer_penetrations = 0usize;
    let mut max_stretch = 0.0f32;
    let mut peak_hair_angle = 0.0f32;
    let mut max_angle_violation = 0.0f32;
    let mut angle_limit_activations = 0usize;
    let mut sway = 0.0f32;
    let mut mismatches = 0usize;

    let inner_faces = &skirt_asset.faces()[..layer_faces];

    for (i, expected) in history.into_iter().enumerate() {
        let tick = WARM + i;
        m.frame(&mut w, tick, |w| {
            step_pair(w, &mut skirt, &mut hair, tick);
        });
        mismatches +=
            usize::from((digest(&w), skirt.state_digest(), hair.state_digest()) != expected);

        let (_, kick_rad, stance_rad) = anime_motion_at(tick, total);
        let proxies = build_anime_body_proxies(kick_rad, stance_rad);
        skirt.read_local_positions(&mut skirt_local).unwrap();
        hair.read_local_positions(&mut hair_local).unwrap();
        hair.read_rod_rotations(&mut rod_rots).unwrap();

        m.check(skirt.particle_velocities().iter().all(|v| v.is_finite()));
        m.check(hair.particle_velocities().iter().all(|v| v.is_finite()));
        m.check(rod_rots.iter().all(|q| q.is_finite()));

        for (v_idx, &p) in skirt_local.iter().enumerate() {
            m.check(p.is_finite());
            sway = max_f32(sway, (p - skirt_asset.rest_positions()[v_idx]).length());
            if skirt_asset.inverse_masses()[v_idx] == 0.0 {
                continue;
            }
            let r = skirt_asset.collision_radii()[v_idx];
            for col in &proxies {
                let pen = r - col.shape.signed_distance(p);
                max_pen = max_f32(max_pen, pen);
            }
        }

        // Verify outer pleated layer (layer 1) never penetrates behind inner lining (layer 0).
        for k in 0..layer_verts {
            let v_out = layer_verts + k;
            if skirt_asset.inverse_masses()[v_out] == 0.0 {
                continue;
            }
            let p_out = skirt_local[v_out];
            let mut best_dist_sq = f32::INFINITY;
            let mut best_signed_sep = f32::INFINITY;
            for &[a, b, c] in inner_faces {
                let pa = skirt_local[a];
                let pb = skirt_local[b];
                let pc = skirt_local[c];
                let n_tri = (pb - pa).cross(pc - pa).normalize_or_zero();
                if n_tri == Vec3::ZERO {
                    continue;
                }
                let q = closest_point_on_triangle(p_out, pa, pb, pc);
                let rel = p_out - q;
                let dist_sq = rel.length_squared();
                if dist_sq < best_dist_sq {
                    best_dist_sq = dist_sq;
                    best_signed_sep = rel.dot(n_tri);
                }
            }
            if best_signed_sep.is_finite() {
                min_layer_sep = min_f32(min_layer_sep, best_signed_sep);
                if best_signed_sep < 0.0 {
                    layer_penetrations += 1;
                }
            }
        }

        for (v_idx, &p) in hair_local.iter().enumerate() {
            m.check(p.is_finite());
            sway = max_f32(sway, (p - hair_asset.rest_positions()[v_idx]).length());
            if hair_asset.inverse_masses()[v_idx] == 0.0 {
                continue;
            }
            let r = hair_asset.collision_radii()[v_idx];
            for col in &proxies {
                let pen = r - col.shape.signed_distance(p);
                max_pen = max_f32(max_pen, pen);
            }
        }
        for s in 0..2 {
            let base = s * strand_verts;
            let mut cur_len = 0.0f32;
            for k in 0..segs {
                cur_len += (hair_local[base + k + 1] - hair_local[base + k]).length();
            }
            let stretch = abs_f32(cur_len / strand_rest_len - 1.0);
            max_stretch = max_f32(max_stretch, stretch);
        }
        for lim in hair_asset.angle_limits() {
            if let Some(theta) = measure_angle_limit_theta(lim, &hair_local) {
                m.check(theta.is_finite());
                peak_hair_angle = max_f32(peak_hair_angle, theta);
                let violation = max_f32(0.0, theta - lim.max_angle);
                max_angle_violation = max_f32(max_angle_violation, violation);
                if theta >= lim.max_angle * 0.90 {
                    angle_limit_activations += 1;
                }
            }
        }
    }

    let ok = max_pen <= 0.002
        && min_layer_sep > 0.0
        && layer_penetrations == 0
        && max_stretch < 0.02
        && sway > 0.02
        && angle_limit_count > 0
        && angle_limit_activations > 0
        && max_angle_violation <= 0.03
        && mismatches == 0
        && m.peak == 0;
    m.finish(
        "E11",
        ok,
        vec![
            ("max_penetration_m", max_pen.into()),
            ("min_layer_sep_m", min_layer_sep.into()),
            ("layer_penetrations", layer_penetrations as f64),
            ("max_strand_stretch", max_stretch.into()),
            ("peak_hair_angle_rad", peak_hair_angle.into()),
            ("max_angle_violation_rad", max_angle_violation.into()),
            ("angle_limit_activations", angle_limit_activations as f64),
            ("sway_m", sway.into()),
            ("replay_mismatches", mismatches as f64),
            ("skirt_particles", (layer_verts * 2) as f64),
            ("hair_particles", hair_asset.particle_count() as f64),
            ("angle_limits", angle_limit_count as f64),
        ],
    )
}
