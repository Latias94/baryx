//! Structural constraints exercised through the scalar and batched world solver.
use super::*;

fn scene() -> World3d {
    World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap()
}

fn attach(w: &mut World3d, id: BodyId, shape: Shape3d, offset: Vec3, density: f32) {
    let mut d = ShapeDesc3d::new(shape);
    d.local_transform.p = offset;
    d.friction = 0.6;
    d.restitution = 0.;
    d.density = density;
    w.attach_shape(id, d).unwrap();
}

fn midpoint(delta: Vec3) -> JointFrame3d {
    JointFrame3d {
        local_anchor_a: delta * 0.5,
        local_anchor_b: delta * -0.5,
        ..Default::default()
    }
}

// Match the compare fixture's float dimensions and double-precision volume.
fn density(r: f32, half: f32) -> f32 {
    let volume = ::core::f64::consts::PI
        * f64::from(r)
        * f64::from(r)
        * (f64::from(4. * r) / 3. + f64::from(2. * half));
    (1. / volume) as f32
}

fn ragdoll(w: &mut World3d, p: Vec3, speed: f32, joints: &mut Vec<JointDesc3d>) {
    let root = w
        .create_body(BodyDesc3d {
            linear_velocity: Vec3::Z * speed,
            ..BodyDesc3d::dynamic_at(p)
        })
        .unwrap();
    let half = Vec3::new(0.19, 0.15, 0.12);
    let rho = (2. / (8. * f64::from(half.x) * f64::from(half.y) * f64::from(half.z))) as f32;
    for y in [-half.y, half.y] {
        attach(
            w,
            root,
            Shape3d::Box(Box3d::try_new(half).unwrap()),
            Vec3::Y * y,
            rho,
        );
    }
    let head_pos = p + Vec3::Y * 0.45;
    let head = w.create_body(BodyDesc3d::dynamic_at(head_pos)).unwrap();
    attach(
        w,
        head,
        Shape3d::Sphere(Sphere3d::try_new(0.14).unwrap()),
        Vec3::ZERO,
        density(0.14, 0.),
    );
    joints.push(JointDesc3d::spherical(root, head, midpoint(head_pos - p)));
    for arm in [true, false] {
        let (x, y, r, limits) = if arm {
            (0.31, 0.1, 0.07, (-2.3, 0.08))
        } else {
            (0.105, -0.5, 0.086, (-0.08, 2.3))
        };
        for dx in [-x, x] {
            let upper = p + Vec3::new(dx, y, 0.);
            let lower = upper - Vec3::Y * 0.4;
            let [a, b] = [upper, lower].map(|pos| {
                let id = w.create_body(BodyDesc3d::dynamic_at(pos)).unwrap();
                let h = 0.19 - r;
                attach(
                    w,
                    id,
                    Shape3d::Capsule(Capsule3d::try_vertical(h, r).unwrap()),
                    Vec3::ZERO,
                    density(r, h),
                );
                id
            });
            joints.push(JointDesc3d::spherical(
                root,
                a,
                JointFrame3d {
                    local_anchor_a: Vec3::new(dx, y + 0.2, 0.),
                    local_anchor_b: Vec3::Y * 0.2,
                    ..Default::default()
                },
            ));
            joints.push(JointDesc3d::revolute(
                a,
                b,
                midpoint(lower - upper),
                Some(limits),
                None,
            ));
        }
    }
}

fn energy(w: &World3d) -> f32 {
    let awake = &w.s.sets.awake_set;
    awake
        .sims
        .iter()
        .zip(&awake.states)
        .map(|(b, v)| {
            let spin = b.rotation.inv_rotate(v.ang_vel);
            let height = (b.position + b.rotation.rotate(b.center)).y;
            (-w.s.gravity.y * height + 0.5 * v.lin_vel.length_squared()) / b.inv_mass
                + 0.5 * spin.dot(b.inertia.mul_vec3(spin))
        })
        .sum()
}

fn anchors(w: &World3d) -> (f32, f32) {
    let mut worst = 0_f32;
    let mut sum = 0.;
    for link in &w.s.links {
        let j = &link.desc;
        let a = w.body_transform(j.body_a).unwrap();
        let b = w.body_transform(j.body_b).unwrap();
        let pa = a.p + a.q.rotate(j.frame.local_anchor_a);
        let pb = b.p + b.q.rotate(j.frame.local_anchor_b);
        let sq = (pa - pb).length_squared();
        assert!(sq.is_finite());
        worst = max_f32(worst, sq);
        sum += sq;
    }
    (
        1000. * sqrt_f32(worst),
        1000. * sqrt_f32(sum / w.s.links.len() as f32),
    )
}

#[test]
fn four_layer_ragdoll_pile() {
    let mut w = scene();
    let floor = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    attach(
        &mut w,
        floor,
        Shape3d::Box(Box3d::try_new(Vec3::new(256., 0.5, 256.)).unwrap()),
        Vec3::ZERO,
        1.,
    );
    let mut joints = Vec::new();
    // Same layout, offsets, collision exclusions and launch speeds as
    // ragdolls() in bench/compare/common/fixtures.c. Score all 180 ticks.
    for i in 0..100 {
        let layer = i / 25;
        let shift = (layer % 2) as f32;
        let p = Vec3::new(
            ((i % 5) as f32 - 2.) * 1.18 + 0.32 * shift,
            1.27 + layer as f32 * 2.1,
            ((i / 5 % 5) as f32 - 2.) * 0.7 + 0.21 * shift,
        );
        ragdoll(&mut w, p, if i % 2 == 0 { -0.6 } else { 0.6 }, &mut joints);
    }
    for joint in joints {
        w.create_joint(joint).unwrap();
    }
    assert_eq!(w.s.links.len(), 900);
    let initial = energy(&w);
    let (mut max_mm, mut rms_mm) = (0_f32, 0_f32);
    for _ in 0..180 {
        w.step(1. / 60.).unwrap();
        assert!(w.events().quarantined.is_empty());
        let (max, rms) = anchors(&w);
        max_mm = max_f32(max_mm, max);
        rms_mm = max_f32(rms_mm, rms);
        let e = energy(&w);
        assert!(e.is_finite() && e <= initial, "{e} > {initial}");
    }

    assert!(
        max_mm < 55. && rms_mm < 15.,
        "{max_mm} mm max, {rms_mm} mm RMS"
    );
}

// Three cross-linked columns retain the full 99-link depth of JointGrid.
#[test]
fn hanging_grid() {
    let mut w = scene();
    let mut ids = Vec::new();
    for row in 0..100 {
        for col in 0..3 {
            let p = Vec3::new(col as f32, -(row as f32), 0.);
            let id = w
                .create_body(if row == 0 {
                    BodyDesc3d::static_at(p)
                } else {
                    BodyDesc3d::dynamic_at(p)
                })
                .unwrap();
            let mut d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap()));
            d.density = density(0.4, 0.);
            d.filter = CollisionFilter::new(2, 0);
            w.attach_shape(id, d).unwrap();
            if row > 0 {
                w.create_joint(JointDesc3d::spherical(
                    ids[ids.len() - 3],
                    id,
                    midpoint(-Vec3::Y),
                ))
                .unwrap();
                if col > 0 {
                    w.create_joint(JointDesc3d::spherical(
                        ids[ids.len() - 1],
                        id,
                        midpoint(Vec3::X),
                    ))
                    .unwrap();
                }
            }
            ids.push(id);
        }
    }
    let mut peak = (0_f32, 0_f32);
    for tick in 0..180 {
        w.step(1. / 60.).unwrap();
        assert!(w.events().quarantined.is_empty());
        if tick >= 120 {
            let (max, rms) = anchors(&w);
            peak.0 = max_f32(peak.0, max);
            peak.1 = max_f32(peak.1, rms);
        }
    }

    assert!(peak.0 < 50. && peak.1 < 10., "{peak:?}");
}

#[test]
fn undamped_pendulum() {
    for gravity in [0., 9.81] {
        let mut w = scene();
        w.set_gravity(-Vec3::Y * gravity).unwrap();
        let pivot = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let bob = w
            .create_body(BodyDesc3d {
                linear_velocity: Vec3::X * 4.,
                angular_velocity: Vec3::Z * 4.,
                ..BodyDesc3d::dynamic_at(-Vec3::Y)
            })
            .unwrap();
        attach(
            &mut w,
            bob,
            Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap()),
            Vec3::ZERO,
            density(0.2, 0.),
        );
        w.create_joint(JointDesc3d::spherical(
            pivot,
            bob,
            JointFrame3d {
                local_anchor_b: Vec3::Y,
                ..Default::default()
            },
        ))
        .unwrap();
        // A tangential launch starts with zero relative anchor velocity.
        // Gravity integration introduces a phase-dependent energy ripple.
        // Check net work over ten seconds and isolate constraint work in free flight.
        let initial = energy(&w);
        for _ in 0..600 {
            w.step(1. / 60.).unwrap();
            assert!(w.events().quarantined.is_empty());
            let e = energy(&w);
            assert!(e.is_finite());
            if gravity == 0. {
                assert!(e <= initial, "{e} > {initial}");
            }
        }
        assert!(energy(&w) <= initial);
    }
}

#[test]
fn undamped_free_ragdoll() {
    let mut w = scene();
    w.set_gravity(Vec3::ZERO).unwrap();
    let mut joints = Vec::new();
    ragdoll(&mut w, Vec3::ZERO, 4., &mut joints);
    for joint in joints {
        w.create_joint(joint).unwrap();
    }
    let initial = energy(&w);

    for _ in 0..600 {
        w.step(1. / 60.).unwrap();
        assert!(w.events().quarantined.is_empty());
        let e = energy(&w);
        assert!(e.is_finite() && e <= initial, "{e} > {initial}");
    }
}
