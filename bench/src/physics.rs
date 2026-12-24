use super::*;
use baryx::foundation::math::{abs_f32, sqrt_f32};
fn tick(w: &mut World3d, n: usize) -> bool {
    let mut valid = true;
    for _ in 0..n {
        w.step(DT).unwrap();
        valid &= w.events().quarantined.is_empty();
    }
    valid
}

pub(super) fn flat_restitution(mode: SimdMode) -> bool {
    let mut valid = true;
    let mut peak = 0f32;
    let mut spin_peak = 0f32;
    let mut error = 0f32;
    for h in [
        Vec3::splat(0.5),
        Vec3::new(0.5, 2., 0.5),
        Vec3::new(2., 0.25, 2.),
    ] {
        for e in [0., 0.5, 1.] {
            for v in [2., 10., 50.] {
                let mut w = world(Vec3::ZERO, mode);
                floor(&mut w);
                let mut d = cube(h);
                d.restitution = e;
                d.enable_hit_events = true;
                let mut desc = BodyDesc3d::dynamic_at(Vec3::Y * h.y);
                desc.linear_velocity = -Vec3::Y * v;
                let (id, _) = add(&mut w, desc, d);
                valid &= tick(&mut w, 1);
                let (u, spin) = w.body_velocity(id).unwrap();
                let i = Shape3d::Box(Box3d { half_extents: h }).compute_mass_properties(1.);
                spin_peak = max_f32(spin_peak, spin.length());
                error = max_f32(error, abs_f32(u.y / v - e));
                let ratio = (u.length_squared() + spin.dot(i.inertia.mul_vec3(spin)) * i.inv_mass)
                    / (v * v);
                peak = max_f32(peak, ratio);
                valid &= rebound_passes(
                    ratio,
                    spin.length(),
                    abs_f32(u.y / v - e),
                    w.events()
                        .contacts
                        .iter()
                        .filter(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
                        .count(),
                );
            }
        }
    }
    println!("cases=27 peak_ratio={peak} rebound_error={error} spin={spin_peak}");
    valid
}

pub(super) fn heavy_on_light(mode: SimdMode) -> bool {
    let mut valid = true;
    for (m, extra, limit) in [(100., 0, 0.01), (1000., 12, 0.02)] {
        let mut w = world(-Vec3::Y * 9.81, mode);
        floor(&mut w);
        let (a, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.5), unit());
        let mut d = unit();
        d.density = m;
        let mut b = BodyDesc3d::dynamic_at(Vec3::Y * 1.5);
        b.extra_substeps = extra;
        let (b, _) = add(&mut w, b, d);
        if extra > 0 {
            let mut c = *w.config();
            c.contact_hertz = 120.;
            w.set_config(c).unwrap();
        }
        let mut peak = 0f32;
        let mut tail = 0f32;
        for t in 0..3600 {
            valid &= tick(&mut w, 1);
            let (x, y) = (pos(&w, a), pos(&w, b));
            let pen = max_f32(
                w.step_profile().penetration,
                max_f32(0.5 - x.y, 1. + x.y - y.y),
            );
            if t >= 3000 {
                tail = max_f32(tail, pen);
            }
            peak = max_f32(peak, pen);
        }
        println!(
            "mass_ratio={m} substeps={} max_pen_m={peak} last_600_m={tail}",
            extra + 4
        );
        valid &= tail <= limit && peak <= 2.5 * limit;
    }
    valid
}

pub(super) fn spinning_rigid_body(mode: SimdMode) -> bool {
    let mut valid = true;
    for (h, spin) in [
        (Vec3::new(1., 1., 0.57735026), Vec3::new(2., 0., 24.)),
        (Vec3::new(1.5, 1., 0.5), Vec3::new(0.05, 10., 0.)),
    ] {
        let mut w = world(Vec3::ZERO, mode);
        let d = cube(h);
        let inertia = d.shape.compute_mass_properties(1.).inertia;
        let mut b = BodyDesc3d::dynamic_at(Vec3::ZERO);
        b.angular_velocity = spin;
        let (id, _) = add(&mut w, b, d);
        let l = inertia.mul_vec3(spin);
        let mut flip = false;
        let mut energy = 0f32;
        let mut momentum = 0f32;
        let mut amplitude = 0f32;
        for _ in 0..600 {
            valid &= tick(&mut w, 1);
            let local = w
                .body_transform(id)
                .unwrap()
                .q
                .inv_rotate(w.body_velocity(id).unwrap().1);
            let m = inertia.mul_vec3(local);
            energy = max_f32(energy, abs_f32(m.dot(local) / l.dot(spin) - 1.));
            momentum = max_f32(momentum, abs_f32(m.length() / l.length() - 1.));
            valid &= abs_f32(m.length() / l.length() - 1.) < 0.01;
            valid &= abs_f32(m.dot(local) / l.dot(spin) - 1.) < 0.01;
            if spin.z > 0. {
                amplitude = max_f32(
                    amplitude,
                    abs_f32(sqrt_f32(local.x * local.x + local.y * local.y) / 2. - 1.),
                );
                valid &= abs_f32(sqrt_f32(local.x * local.x + local.y * local.y) / 2. - 1.) < 0.02;
            }
            flip |= local.y < -9.;
        }
        println!(
            "energy_drift={energy} momentum_drift={momentum} amplitude_error={amplitude} flip={flip}"
        );
        valid &= spin.z > 0. || flip;
    }

    let mut w = world(Vec3::ZERO, mode);
    let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
    d.angular_velocity = Vec3::new(1., 1000., 2.);
    let (id, _) = add(&mut w, d, cube(Vec3::new(1.5, 1., 0.5)));
    for _ in 0..600 {
        valid &= tick(&mut w, 1);
        valid &= finite(&w, id);
    }
    valid
}

pub(super) fn mesh_patches_and_seam(mode: SimdMode) -> bool {
    let mut valid = true;
    let mut w = world(Vec3::ZERO, mode);
    let (_, s) = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(planes(1)),
    );
    let (id, a) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), ball());
    for n in [1, 2, 4, 8, 4, 2, 1] {
        w.replace_shape(s, planes(n)).unwrap();
        w.set_body_transform(id, Vec3::ZERO, Quat::IDENTITY)
            .unwrap();
        valid &= tick(&mut w, 1);
        valid &= w.manifold_count(a, s) == n;
        let hash = w.state_digest(DigestMode::ExactInternal).unwrap();
        w.clear_triangle_cache();
        valid &= hash == w.state_digest(DigestMode::ExactInternal).unwrap();
    }
    let mut reference = Vec::new();
    for scale in [1., -1., 2., -2.] {
        for reverse in [false, true] {
            let mut w = world(-Vec3::Y * 9.81, mode);
            let mut faces = vec![[0, 1, 2], [0, 2, 3]];
            if reverse {
                for f in &mut faces {
                    f.swap(1, 2);
                }
            }
            let x = 5. * scale;
            let mesh = TriMesh3d::try_new(
                vec![
                    Vec3::new(-x, 0., -5.),
                    Vec3::new(-x, 0., 5.),
                    Vec3::new(x, 0., 5.),
                    Vec3::new(x, 0., -5.),
                ],
                faces,
            )
            .unwrap();
            let mut shape = ShapeDesc3d::new(Shape3d::TriMesh(mesh.into()));
            // A half turn about Z reflects X on this planar instance. Keep the
            // same world-space diagonal and traverse it in mirrored directions.
            let sign = if scale < 0. { -1. } else { 1. };
            if sign < 0. {
                shape.local_transform.q = Quat::from_xyzw(0., 0., 1., 0.);
            }
            shape.local_transform.p = -Vec3::Y;
            let (_, ground) = add(&mut w, BodyDesc3d::static_at(Vec3::Y), shape);
            let mut d = ball();
            d.friction = 0.;
            let mut b = BodyDesc3d::dynamic_at(Vec3::new(-sign, 0.5, 0.));
            b.linear_velocity = Vec3::X * (2. * sign);
            let (id, slider) = add(&mut w, b, d);
            valid &= tick(&mut w, 1);
            valid &= w.events().contacts.len() == 1;
            valid &= w
                .events()
                .contacts
                .first()
                .is_some_and(|e| e.kind == ContactEventKind::Begin);
            let mut snap = World3dSnapshot::default();
            w.capture_snapshot(&mut snap);
            let mut cold = World3d::new();
            cold.restore_snapshot(&snap).unwrap();
            valid &= digest(&w) == digest(&cold);
            for i in 0..59 {
                cold.clear_triangle_cache();
                valid &= tick(&mut cold, 1);
                valid &= tick(&mut w, 1);
                valid &= finite(&w, id);
                valid &= digest(&w) == digest(&cold);
                valid &= w.events().contacts.is_empty();
                valid &= w.events().contacts == cold.events().contacts;
                valid &= w.events().sensors == cold.events().sensors;
                let contact = |world: &World3d| {
                    if world.manifold_count(ground, slider) != 1 {
                        return None;
                    }
                    let c = world.contact_impulse(ground, slider, 0)?;
                    (c.load > 0. && c.normal.y > 0.999)
                        .then_some((c.normal, c.load, c.friction, c.rolling, c.twist))
                };
                let branch = contact(&cold);
                valid &= branch.is_some() && contact(&w) == branch;
                let p = pos(&w, id);
                let mirror = Vec3::new(p.x * sign, p.y, p.z);
                if reference.len() == i {
                    reference.push(mirror);
                } else {
                    valid &= (mirror - reference[i]).length() < 1e-5;
                }
            }
            valid &= (pos(&w, id) - Vec3::new(sign, 0.5, 0.)).length() < 0.01;
        }
    }
    println!("patches=1,2,4,8,4,2,1 mirrored_winding_cases=8 branch_ticks=472");
    valid
}

pub(super) fn friction(mode: SimdMode) -> bool {
    let mut valid = true;
    let base = Vec3::new(0., -0.5, 0.);
    let triangle = ConvexHull3d::try_from_points(
        &[
            Vec3::new(-0.5, -0.5, -0.25),
            Vec3::new(0.5, -0.5, -0.25),
            Vec3::new(0., -0.5, 0.5),
            Vec3::Y * 0.5,
        ],
        0.,
    )
    .unwrap();
    let mut covered = 0u8;
    for (name, mut sh, y, v, spin, gravity, ticks) in [
        ("slider", unit(), 0.5, 8., Vec3::ZERO, 0., 60),
        ("incline", unit(), 0.5, 0., Vec3::ZERO, 0.8, 60),
        (
            "disk",
            ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.05, 0.5).unwrap())),
            0.05,
            0.,
            Vec3::Y * 24.,
            0.,
            600,
        ),
        ("top", ball(), 0.5, 0., Vec3::Y * 24., 0., 600),
        (
            "rolling",
            ShapeDesc3d::new(Shape3d::Capsule(
                Capsule3d::try_from_segment(-Vec3::X, Vec3::X, 0.5).unwrap(),
            )),
            0.5,
            0.,
            Vec3::X * 4.,
            0.,
            60,
        ),
        (
            "tripod",
            ShapeDesc3d::new(Shape3d::ConvexHull(triangle.into())),
            0.5,
            1.,
            Vec3::Y * 2.,
            0.,
            1,
        ),
    ] {
        let mut w = world(Vec3::new(gravity, -9.81, 0.), mode);
        let (_, ground) = floor(&mut w);
        sh.twist_resistance = if name == "top" { 0.001 } else { 0.02 };
        sh.rolling_resistance = 0.01;
        let props = sh.shape.compute_mass_properties(1.);
        let start = Vec3::Y * y;
        let mut d = BodyDesc3d::dynamic_at(start);
        d.linear_velocity = Vec3::X * v;
        d.angular_velocity = spin;
        let (id, shape) = add(&mut w, d, sh.clone());
        let energy = |w: &World3d| {
            let (v, u) = w.body_velocity(id).unwrap();
            let r = w.body_transform(id).unwrap().q.inv_rotate(u);
            0.5 * (props.mass * v.length_squared() + r.dot(props.inertia.mul_vec3(r)))
        };
        let mut gain = 0f32;
        let mut drift = 0f32;
        let mut excess = 0f32;
        let patch = geom::collide_shapes_3d(
            &w.shape(ground).unwrap().shape,
            Transform3 {
                p: base,
                q: Quat::IDENTITY,
            },
            &sh.shape,
            Transform3 {
                p: start,
                q: Quat::IDENTITY,
            },
            0.02,
            mode,
        );
        covered |= 1 << patch.point_count;
        for _ in 0..ticks {
            let prev = pos(&w, id);
            let before = energy(&w);
            valid &= tick(&mut w, 1);
            let after = energy(&w);
            valid &= after.is_finite();
            // Remove external work down the incline before the passivity check.
            let work = props.mass * gravity * (pos(&w, id).x - prev.x);
            gain = max_f32(gain, after - before - work);
            drift = max_f32(drift, (pos(&w, id) - start).length());
            if let Some(c) = w.contact_impulse(ground, shape, 0) {
                let mut twist_load = 0.0f32;
                let pair = [ground.min(shape), ground.max(shape)];
                w.visit_contact_manifolds(|a, b, m| {
                    if [a.min(b), a.max(b)] == pair && m.point_count > 1 {
                        let pts = m.points();
                        let use_a = a == ground;
                        let mut center = Vec3::ZERO;
                        for p in pts {
                            center += if use_a {
                                p.local_anchor_a
                            } else {
                                p.local_anchor_b
                            };
                        }
                        center = center * (1.0 / pts.len() as f32);
                        for p in pts {
                            let d = if use_a {
                                p.local_anchor_a
                            } else {
                                p.local_anchor_b
                            } - center;
                            let planar = d - m.normal * m.normal.dot(d);
                            twist_load += sqrt_f32(planar.length_squared()) * p.normal_impulse;
                        }
                    }
                });
                let slide_cap = sh.friction * c.load;
                let remaining = if slide_cap > 0.0 {
                    let ratio = c.friction.length() / slide_cap;
                    sqrt_f32(max_f32(0.0, 1.0 - ratio * ratio))
                } else {
                    0.0
                };
                let twist_cap = sh.twist_resistance * c.load + remaining * sh.friction * twist_load;
                excess = max_f32(excess, c.friction.length() - slide_cap);
                valid &= c.friction.length() <= slide_cap + 1e-5
                    && c.rolling.length() <= sh.rolling_resistance * c.load + 1e-5
                    && abs_f32(c.twist) <= twist_cap + 1e-5;
            } else {
                valid = false;
            }
        }
        println!(
            "{name} points={} max_passive_gain={gain} drift_m={drift} max_cone_excess={excess}",
            patch.point_count
        );
        // Absolute f32 roundoff budget for kinetic energy, in joules.
        valid &= gain <= 1e-6 && (!matches!(name, "top" | "incline") || drift <= 0.01);
    }
    valid && covered & 30 == 30
}

pub(super) fn sweeps(mode: SimdMode) -> bool {
    let mut valid = true;
    let mut bad = 0;
    let mut duplicates = 0;
    for ratio in [250., 500., 2000., 3000.] {
        let mut w = world(Vec3::ZERO, mode);
        for x in [-0.005, 0.005] {
            w.mount_static_chunk(chunk(
                DVec3::new(x, 0., 0.),
                Vec3::new(0.005, 1.25, ratio * 0.005),
            ))
            .unwrap();
        }
        let mut sh = sphere(0.05);
        sh.enable_hit_events = true;
        let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
        d.is_bullet = true;
        let (id, _) = add(&mut w, d, sh);
        for i in 0..2500 {
            let sign = if i % 2 == 0 { 1. } else { -1. };
            let z = [0., 1., 12.][i % 3];
            let y = (i % 100) as f32 * 0.02 - 1.;
            w.set_body_transform(id, Vec3::new(sign, y, -z), Quat::IDENTITY)
                .unwrap();
            w.set_body_linear_velocity(id, Vec3::new(-120. * sign, 0., 120. * z))
                .unwrap();
            valid &= tick(&mut w, 1);
            let hits = |w: &World3d| {
                w.events()
                    .contacts
                    .iter()
                    .filter(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
                    .count()
            };
            let n = hits(&w);
            bad += usize::from(!(0.059..=0.061).contains(&(pos(&w, id).x * sign)) || n == 0);
            duplicates += n.saturating_sub(1);
            valid &= tick(&mut w, 1);
            duplicates += hits(&w);
            bad += usize::from(pos(&w, id).x * sign <= 0.);
        }
    }
    println!("sweeps=10000 misses={bad} duplicates={duplicates}");
    valid && bad == 0 && duplicates == 0
}
fn rebound_passes(ratio: f32, spin: f32, error: f32, hits: usize) -> bool {
    ratio <= 1.001 && spin <= 0.01 && error <= 0.01 && hits == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numerical_failure_has_a_physical_verdict() {
        for ok in [
            rebound_passes(1.002, 0., 0., 1),
            rebound_passes(1., 0.02, 0., 1),
            rebound_passes(1., 0., 0., 0),
        ] {
            let outcome = Outcome::timed(ok, None);
            assert_eq!(outcome.physical, Some(false));
            assert!(!outcome.passed());
        }
    }
    #[test]
    fn restored_mesh_branch_matches_warm_seam_motion() {
        assert!(mesh_patches_and_seam(SimdMode::Scalar4));
    }
    #[test]
    fn coupled_rolling_and_friction_stay_passive() {
        for mode in backend_modes() {
            assert!(friction(mode));
        }
    }
}
