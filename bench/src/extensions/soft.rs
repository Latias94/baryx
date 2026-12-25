use super::*;
use baryx_softbody::{
    SoftBodyAsset3d as Asset, SoftBodyConfig3d as Config, SoftBodyController3d as Soft,
};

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
            let mut b = Soft::register(
                &mut w,
                i as u32 + 1,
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
            Soft::register(&mut w, i as u32 + 1, asset.clone(), pose, config).unwrap()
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
        let mut b = Soft::register(&mut w, j as u32 + 1, asset.clone(), pose, config).unwrap();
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
    // Record an untimed 120 Hz reference trajectory through first impact.
    // The measured replay must match every rigid and registered XPBD state.
    let dt = DT * 0.5;
    for i in 0..WARM + scale.frames() {
        if i == WARM {
            w.capture_snapshot(&mut snapshot);
        }
        advance(&mut w, &mut sheets, dt);
        m.check(w.events().quarantined.is_empty());
        if i >= WARM {
            history.push(digest(&w));
        }
    }
    w.restore_snapshot(&snapshot).unwrap();
    let mut mismatches = 0;
    drop(snapshot);
    for (i, expected) in history.into_iter().enumerate() {
        m.frame(&mut w, i + WARM, |w| advance(w, &mut sheets, dt));
        mismatches += usize::from(digest(&w) != expected);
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
