//! Per-tick physical oracles. Sample published poses independently of the
//! solver's contact cache so a missed pair cannot hide its own penetration.
use crate::DT;
use baryx::d2::{
    BodyDesc2d, BodyId, BodyType, Box2d, Capsule2d, Circle2d, DigestMode, JointDesc2d, Shape2d,
    ShapeDesc2d, SolverConfig, World2d, geom::collide_shapes_2d,
};
use baryx::d3::{
    BodyDesc3d, Box3d, Capsule3d, JointDesc3d, JointFrame3d, Shape3d, ShapeDesc3d, Sphere3d,
    World3d, geom::collide_shape_3d,
};
use baryx::foundation::{
    math::{Quat, Rot2, Transform3, Vec2, Vec3, max_f32, min_f32, sin_cos},
    simd::SimdMode,
};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
struct Sample {
    p: Vec3,
    v: Vec3,
    omega: Vec3,
}
fn xy(p: Vec2) -> Vec3 {
    Vec3::new(p.x, p.y, 0.)
}
trait Scene {
    fn advance(&mut self, dt: f32);
    fn visit(&self, f: impl FnMut(BodyId, Sample));
}
impl Scene for World2d {
    fn advance(&mut self, dt: f32) {
        self.step_default(dt).unwrap();
        assert!(self.events().quarantined.is_empty());
    }
    fn visit(&self, mut f: impl FnMut(BodyId, Sample)) {
        self.visit_bodies(|id, tf| {
            assert!(tf.q.cos.is_finite() && tf.q.sin.is_finite());
            if self.body_type(id) == Some(BodyType::Dynamic) {
                let (v, w) = self.body_velocity(id).unwrap();
                f(
                    id,
                    Sample {
                        p: xy(tf.p),
                        v: xy(v),
                        omega: Vec3::Z * w,
                    },
                );
            }
        });
    }
}
impl Scene for World3d {
    fn advance(&mut self, dt: f32) {
        self.step(dt).unwrap();
        assert!(self.events().quarantined.is_empty());
    }
    fn visit(&self, mut f: impl FnMut(BodyId, Sample)) {
        self.visit_bodies(|id, tf| {
            assert!(tf.q.is_finite());
            if self.body_type(id) == Some(BodyType::Dynamic) {
                let (v, omega) = self.body_velocity(id).unwrap();
                f(id, Sample { p: tf.p, v, omega });
            }
        });
    }
}

#[derive(Default)]
struct Probe {
    tick: usize,
    bodies: BTreeMap<BodyId, (Sample, u32)>,
}
impl Probe {
    fn step(&mut self, world: &mut impl Scene, dt: f32) {
        if self.tick == 0 {
            world.visit(|id, s| {
                self.bodies.insert(id, (s, 0));
            });
        }
        world.advance(dt);
        self.tick += 1;
        world.visit(|id, s| {
            assert!(
                s.p.is_finite() && s.v.is_finite() && s.omega.is_finite(),
                "tick {} {id:?} {s:?}",
                self.tick
            );
            let (old, streak) = self.bodies.entry(id).or_insert((s, 0));
            let speed = s.v.length();
            let dx = (s.p - old.p).length();
            *streak = if speed > 1.5 && dx < 0.12 * speed * dt {
                *streak + 1
            } else {
                0
            };
            assert!(*streak < 3, "stall tick {} {id:?} {s:?} dx={dx}", self.tick);
            *old = s;
        });
    }
    fn get(&self, id: BodyId) -> Sample {
        self.bodies[&id].0
    }
}

#[derive(Default)]
struct Penetration(f32);
impl Penetration {
    fn check(&mut self, tick: usize, a: BodyId, b: BodyId, separation: f32, limit: f32) {
        assert!(
            separation.is_finite() && separation > -limit,
            "tick {tick} {a:?} vs {b:?} separation {separation}"
        );
        self.0 = max_f32(self.0, -separation);
    }
}

fn rect(h: Vec2) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(h).unwrap()))
}
fn cuboid(h: Vec3) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(h).unwrap()))
}

#[test]
fn rotating_tumbler_2d() {
    // Match the playground's creation order (including the rotor in body_count).
    let mut w = World2d::new();
    let mut drum = BodyDesc2d::kinematic_at(Vec2::ZERO);
    drum.angular_velocity = 0.72;
    let frame = w.create_body(drum).unwrap();
    for (axis, h) in [
        (Vec2::X, Vec2::new(0.15, 4.15)),
        (Vec2::Y, Vec2::new(4.15, 0.15)),
    ] {
        for side in [-4., 4.] {
            let mut wall = rect(h);
            wall.local_transform.p = axis * side;
            w.attach_shape(frame, wall).unwrap();
        }
    }
    let mut shapes = Vec::new();
    for j in 0..6 {
        for i in 0..8 {
            let p = Vec2::new((i as f32 - 3.5) * 0.8, (j as f32 - 2.5) * 0.94);
            let shape = match w.body_count() % 3 {
                0 => Shape2d::Circle(Circle2d::try_new(0.32).unwrap()),
                1 => Shape2d::Capsule(Capsule2d::try_vertical(0.21, 0.21).unwrap()),
                _ => rect(Vec2::splat(0.29)).shape,
            };
            let id = w.create_body(BodyDesc2d::dynamic_at(p)).unwrap();
            w.attach_shape(id, ShapeDesc2d::new(shape.clone())).unwrap();
            shapes.push((id, shape));
        }
    }
    let mut probe = Probe::default();
    let mut depth = Penetration::default();
    let mut poses = Vec::new();
    for tick in 0..900 {
        probe.step(&mut w, DT);
        poses.clear();
        for (id, shape) in &shapes {
            let pose = w.body_transform(*id).unwrap();
            let local = w.body_transform(frame).unwrap().q.inv_rotate(pose.p);
            assert!(
                local.x.abs() < 3.85 && local.y.abs() < 3.85,
                "escaped {id:?} {local:?}"
            );
            let area = shape.compute_aabb(pose);
            for &(b, other, target, bounds) in &poses {
                if area.intersects(bounds) {
                    for pt in collide_shapes_2d(shape, pose, other, target, 0.).points() {
                        depth.check(tick, *id, b, pt.separation, 0.035);
                    }
                }
            }
            poses.push((*id, shape, pose, area));
        }
    }
    assert!(depth.0 > 0.);
    println!("2D peak penetration {} m", depth.0);
}

#[test]
fn soak_rotating_tumbler_3d() {
    let mut w = World3d::new();
    let mut drum = BodyDesc3d::kinematic_at(Vec3::ZERO);
    drum.angular_velocity = Vec3::Z * 0.72;
    let frame = w.create_body(drum).unwrap();
    for (axis, h) in [
        (Vec3::X, Vec3::new(0.15, 4.15, 1.65)),
        (Vec3::Y, Vec3::new(4.15, 0.15, 1.65)),
        (Vec3::Z, Vec3::new(4.15, 4.15, 0.15)),
    ] {
        let offset = if axis == Vec3::Z { 1.5 } else { 4. };
        for side in [-offset, offset] {
            let mut wall = cuboid(h);
            wall.local_transform.p = axis * side;
            w.attach_shape(frame, wall).unwrap();
        }
    }
    let mut shapes = Vec::new();
    for j in 0..3 {
        for i in 0..6 {
            let p = Vec3::new(
                (i as f32 - 2.5) * 0.9,
                (j as f32 - 1.) * 0.94,
                (i % 2) as f32 * 0.4 - 0.2,
            );
            let shape = match w.body_count() % 3 {
                0 => Shape3d::Sphere(Sphere3d::try_new(0.32).unwrap()),
                1 => Shape3d::Capsule(Capsule3d::try_vertical(0.21, 0.21).unwrap()),
                _ => cuboid(Vec3::splat(0.29)).shape,
            };
            let id = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
            w.attach_shape(id, ShapeDesc3d::new(shape.clone())).unwrap();
            shapes.push((id, shape));
        }
    }
    let mut probe = Probe::default();
    let mut depth = Penetration::default();
    let mut poses = Vec::new();
    for tick in 0..900 {
        probe.step(&mut w, DT);
        poses.clear();
        for (id, shape) in &shapes {
            let body = w.body_transform(*id).unwrap();
            let pose = Transform3 {
                p: body.p,
                q: body.q,
            };
            let local = w.body_transform(frame).unwrap().q.inv_rotate(pose.p);
            assert!(
                local.x.abs() < 3.85 && local.y.abs() < 3.85 && local.z.abs() < 1.35,
                "escaped {id:?} {local:?}"
            );
            let area = shape.compute_aabb(pose);
            for &(b, other, target, bounds) in &poses {
                if area.intersects(bounds) {
                    for pt in
                        collide_shape_3d(shape, pose, other, target, 0., SimdMode::Auto).points()
                    {
                        depth.check(tick, *id, b, pt.separation, 0.035);
                    }
                }
            }
            poses.push((*id, shape, pose, area));
        }
    }
    assert!(depth.0 > 0.);
    println!("3D peak penetration {} m", depth.0);
}

// The first case is the playground camera. Subsequent cases draw from a
// fixed LCG so every failure is reproducible without a fuzzing runtime.
#[derive(Debug, Clone, Copy)]
struct Shot {
    yaw: f32,
    pitch: f32,
    speed: f32,
    radius: f32,
    spin: f32,
}
fn shots() -> impl Iterator<Item = Shot> {
    let mut seed = 0x0932_0217_u32;
    let mut unit = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216.
    };
    (0..16).map(move |i| {
        if i == 0 {
            Shot {
                yaw: 0.48,
                pitch: 0.29,
                speed: 21.5,
                radius: 0.46,
                spin: 8.,
            }
        } else {
            Shot {
                yaw: unit() * 1.3 - 0.65,
                pitch: 0.08 + unit() * 0.32,
                speed: 18. + unit() * 24.,
                radius: 0.28 + unit() * 0.24,
                spin: if i == 1 { -15. } else { 2. * i as f32 - 15. },
            }
        }
    })
}

fn pyramid(rows: usize) -> impl Iterator<Item = Vec2> {
    (0..rows).flat_map(move |row| {
        let width = rows - row;
        (0..width).map(move |i| {
            Vec2::new(
                (i as f32 - (width - 1) as f32 * 0.5) * 1.08,
                row as f32 + 0.5,
            )
        })
    })
}

#[derive(Debug, Copy, Clone, PartialEq)]
enum Target {
    Sleeping,
    Awake,
    Spinning,
}
fn launch3(shot: Shot, target: Target, mode: SimdMode) -> [u8; 32] {
    println!("3D {target:?} {mode:?} {shot:?}");
    let mut w = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            simd_mode: mode,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.2))
        .unwrap();
    w.attach_shape(floor, cuboid(Vec3::new(100., 0.2, 100.)))
        .unwrap();
    let mut blocks = Vec::new();
    let single = target == Target::Spinning;
    let aim = Vec3::Y * 2.4;
    for p in pyramid(if single { 1 } else { 5 }) {
        let mut d = BodyDesc3d::dynamic_at(if single { aim } else { xy(p) });
        if single {
            d.angular_velocity = Vec3::Y * shot.spin;
        }
        let id = w.create_body(d).unwrap();
        w.attach_shape(id, cuboid(Vec3::splat(0.5))).unwrap();
        if target == Target::Sleeping {
            w.set_body_sleeping(id, true).unwrap();
        }
        assert_eq!(w.is_body_awake(id), Some(target != Target::Sleeping));
        blocks.push(id);
    }
    let (sy, cy) = sin_cos(shot.yaw);
    let (sp, cp) = sin_cos(shot.pitch);
    let dir = Vec3::new(-sy * cp, -sp, -cy * cp);
    let mut d = BodyDesc3d::dynamic_at(aim - dir * 6.);
    d.linear_velocity = dir * shot.speed + Vec3::Y * 1.2;
    d.is_bullet = true;
    let ball = w.create_body(d).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(shot.radius).unwrap()));
    shape.density = 4.;
    w.attach_shape(ball, shape).unwrap();
    let mut probe = Probe::default();
    let mut hit = false;
    for _ in 0..100 {
        probe.step(&mut w, DT);
        hit |= blocks.iter().any(|&id| probe.get(id).v.z.abs() > 0.5);
        assert!(
            probe.get(ball).p.y > shot.radius - 0.04,
            "floor escape {shot:?}"
        );
    }
    assert!(hit, "missed {target:?} {shot:?}");
    w.state_digest(DigestMode::ExactInternal).unwrap()
}

#[test]
fn oblique_cannonball_digest() {
    let run = |mode| launch3(shots().next().unwrap(), Target::Sleeping, mode);
    let digest = run(SimdMode::Scalar4);
    assert_eq!(digest, run(SimdMode::Wide4));
    assert_eq!(digest, run(SimdMode::Auto));
}

#[test]
fn seeded_3d_cannonballs() {
    for shot in shots() {
        for target in [Target::Sleeping, Target::Awake, Target::Spinning] {
            launch3(shot, target, SimdMode::Auto);
        }
    }
}

#[test]
fn seeded_2d_cannonballs() {
    for shot in shots() {
        for target in [Target::Sleeping, Target::Awake, Target::Spinning] {
            println!("2D {target:?} {shot:?}");
            let mut w = World2d::new();
            let floor = w
                .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.2))
                .unwrap();
            w.attach_shape(floor, rect(Vec2::new(100., 0.2))).unwrap();
            let single = target == Target::Spinning;
            let aim = Vec2::Y * 2.4;
            let mut blocks = Vec::new();
            for p in pyramid(if single { 1 } else { 5 }) {
                let mut d = BodyDesc2d::dynamic_at(if single { aim } else { p });
                if single {
                    d.angular_velocity = shot.spin;
                }
                let id = w.create_body(d).unwrap();
                w.attach_shape(id, rect(Vec2::splat(0.5))).unwrap();
                if target == Target::Sleeping {
                    w.set_body_sleeping(id, true).unwrap();
                }
                assert_eq!(w.is_body_awake(id), Some(target != Target::Sleeping));
                blocks.push(id);
            }
            let (s, c) = sin_cos(shot.pitch);
            let dir = Vec2::new(c * shot.yaw.signum(), -s);
            let mut d = BodyDesc2d::dynamic_at(aim - dir * 6.);
            d.linear_velocity = dir * shot.speed + Vec2::Y * 1.2;
            d.is_bullet = true;
            let ball = w.create_body(d).unwrap();
            let mut shape =
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(shot.radius).unwrap()));
            shape.density = 4.;
            w.attach_shape(ball, shape).unwrap();
            let mut probe = Probe::default();
            let mut hit = false;
            for _ in 0..100 {
                probe.step(&mut w, DT);
                hit |= blocks.iter().any(|&id| probe.get(id).v.x.abs() > 0.5);
                assert!(
                    probe.get(ball).p.y > shot.radius - 0.04,
                    "floor escape {shot:?}"
                );
            }
            assert!(hit, "missed {target:?} {shot:?}");
        }
    }
}

// Signed tangential contact speed, including the rotational contribution.
// Unlike comparing magnitudes, this rejects spin in the wrong direction.
#[derive(Default)]
struct Rolling {
    previous: f32,
    tail_slip: f32,
}
impl Rolling {
    fn check(&mut self, tick: usize, s: Sample, normal: Vec3, radius: f32) {
        let tangent = normal.cross(Vec3::Z);
        let speed = s.v.dot(tangent);
        let slip = (s.v + s.omega.cross(-normal * radius)).dot(tangent);
        assert!(speed > 0.5 * self.previous, "abrupt stop at {tick} {s:?}");
        if tick >= 100 {
            // Tile edges can briefly lift the ball. Bound both instantaneous
            // slip and the mean over the entire final 50-tick window.
            assert!(
                speed > 1. && slip.abs() < 0.15 * speed,
                "tick {tick} slip {slip} {s:?}"
            );
            self.tail_slip += slip.abs() / speed;
        }
        self.previous = speed;
    }
}

fn balls(
    w2: &mut World2d,
    w3: &mut World3d,
    p: Vec2,
    speed: f32,
    r: f32,
    friction: f32,
) -> [BodyId; 2] {
    let mut disk = BodyDesc2d::dynamic_at(p);
    disk.linear_velocity = Vec2::X * speed;
    disk.is_bullet = true;
    let a = w2.create_body(disk).unwrap();
    let mut sh = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(r).unwrap()));
    sh.friction = friction;
    w2.attach_shape(a, sh).unwrap();
    let mut ball = BodyDesc3d::dynamic_at(xy(p));
    ball.linear_velocity = Vec3::X * speed;
    ball.is_bullet = true;
    let b = w3.create_body(ball).unwrap();
    let mut sh = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()));
    sh.friction = friction;
    w3.attach_shape(b, sh).unwrap();
    [a, b]
}

#[test]
fn rolling_and_rapier_932_tiled_floor() {
    for (tiles, angle, speed, mu) in [
        (40, 0., 30., 0.),
        (40, 0., 8., 0.8),
        (1, 0., 8., 0.8),
        (1, 0.25, 0., 0.8),
    ] {
        let mut w2 = World2d::new();
        let mut w3 = World3d::new();
        let (s, c) = sin_cos(angle);
        let n = Vec2::new(s, c);
        let half = 20. / tiles as f32;
        for i in 0..tiles {
            let p = Vec2::new(c, -s) * ((2 * i + 1) as f32 * half) - n * 0.25;
            let mut d = BodyDesc2d::static_at(p);
            d.rotation = Rot2::from_radians(-angle);
            let floor = w2.create_body(d).unwrap();
            let mut shape = rect(Vec2::new(half, 0.25));
            shape.friction = mu;
            w2.attach_shape(floor, shape).unwrap();
            let mut d = BodyDesc3d::static_at(xy(p));
            d.rotation = Quat::from_axis_angle(Vec3::Z, -angle);
            let floor = w3.create_body(d).unwrap();
            let mut shape = cuboid(Vec3::new(half, 0.25, 2.));
            shape.friction = mu;
            w3.attach_shape(floor, shape).unwrap();
        }
        let start = Vec2::new(c, -s) * 0.5 + n * 0.2;
        let [a, b] = balls(&mut w2, &mut w3, start, speed, 0.2, mu);
        let (mut p2, mut p3) = (Probe::default(), Probe::default());
        let mut rolling = [Rolling::default(), Rolling::default()];
        let mut last = [0.5; 2];
        for tick in 0..if mu == 0. { 78 } else { 150 } {
            p2.step(&mut w2, DT);
            p3.step(&mut w3, DT);
            for (i, ball) in [p2.get(a), p3.get(b)].into_iter().enumerate() {
                assert!(ball.p.dot(xy(n)) > 0.18, "sank at {tick} {ball:?}");
                if mu == 0. {
                    assert!(
                        ball.p.x - last[i] >= 0.2 * speed * DT,
                        "tile stutter {tick} {ball:?}"
                    );
                } else {
                    rolling[i].check(tick, ball, xy(n), 0.2);
                }
                last[i] = ball.p.x;
            }
        }
        if mu == 0. {
            assert!(last.iter().all(|&x| x > 38.));
        } else {
            for probe in rolling {
                assert!(
                    probe.tail_slip / 50. < 0.05,
                    "slip {}",
                    probe.tail_slip / 50.
                );
            }
        }
    }
}

#[test]
fn rapier_217_large_dt_thin_wall() {
    let mut w2 = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let mut w3 = World3d::try_with_config(Vec3::ZERO, Default::default()).unwrap();
    let wall = w2
        .create_body(BodyDesc2d::static_at(Vec2::X * 12.205))
        .unwrap();
    w2.attach_shape(wall, rect(Vec2::new(0.005, 5.))).unwrap();
    let wall = w3
        .create_body(BodyDesc3d::static_at(Vec3::X * 12.205))
        .unwrap();
    w3.attach_shape(wall, cuboid(Vec3::new(0.005, 5., 5.)))
        .unwrap();
    let [a, b] = balls(&mut w2, &mut w3, Vec2::ZERO, 20., 0.5, 0.);
    let (mut p2, mut p3) = (Probe::default(), Probe::default());
    for tick in 1..=10 {
        p2.step(&mut w2, 0.25);
        p3.step(&mut w3, 0.25);
        for ball in [p2.get(a), p3.get(b)] {
            let expected = min_f32(tick as f32 * 5., 11.7);
            assert!(
                (ball.p.x - expected).abs() < 0.003,
                "hitch or escape {tick} {ball:?}"
            );
            if tick >= 3 {
                assert!(ball.v.x.abs() < 0.1, "{ball:?}");
            }
        }
    }
}

// Uniform centered rectangles and cuboids of density one. The bridge has
// square cross sections and rotates in the XY plane, so I_z applies to both.
fn settles(w: &mut impl Scene, mass: f32, inertia: f32) {
    let mut probe = Probe::default();
    let mut peak = [0.0_f32; 2];
    let mut tail = [0.0_f32; 2];
    for tick in 0..480 {
        probe.step(w, DT);
        let mut energy = 0.;
        let mut spin = 0.0_f32;
        for &(s, _) in probe.bodies.values() {
            energy += 0.5 * (mass * s.v.length_squared() + inertia * s.omega.length_squared());
            spin = max_f32(spin, s.omega.length());
        }
        assert!(energy.is_finite());
        for (i, value) in [energy, spin].into_iter().enumerate() {
            if tick < 120 {
                peak[i] = max_f32(peak[i], value);
            }
            if tick >= 360 {
                tail[i] = max_f32(tail[i], value);
            }
        }
    }
    assert!(
        peak[0] > 1e-5 && tail[0] < 0.01 * peak[0] && tail[0] < 0.001,
        "energy peak={peak:?} tail={tail:?}"
    );
    assert!(
        tail[1] < 0.05 && tail[1] <= 0.1 * peak[1] + 0.001,
        "spin peak={peak:?} tail={tail:?}"
    );
}

#[test]
fn gravity_only_stacks_and_pyramids_decay() {
    for stack in [true, false] {
        let config = SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        };
        let mut w2 = World2d::try_with_config(-Vec2::Y * 9.81, config).unwrap();
        let mut w3 = World3d::try_with_config(-Vec3::Y * 9.81, config).unwrap();
        let floor = w2
            .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.2))
            .unwrap();
        w2.attach_shape(floor, rect(Vec2::new(8., 0.2))).unwrap();
        let floor = w3
            .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.2))
            .unwrap();
        w3.attach_shape(floor, cuboid(Vec3::new(8., 0.2, 8.)))
            .unwrap();
        for (i, p) in pyramid(4).enumerate() {
            if stack && i >= 5 {
                break;
            }
            let p = if stack {
                Vec2::new(0., i as f32 + 0.5)
            } else {
                p
            };
            let p = p + Vec2::Y * 0.08;
            let b = w2.create_body(BodyDesc2d::dynamic_at(p)).unwrap();
            w2.attach_shape(b, rect(Vec2::splat(0.5))).unwrap();
            let b = w3.create_body(BodyDesc3d::dynamic_at(xy(p))).unwrap();
            w3.attach_shape(b, cuboid(Vec3::splat(0.5))).unwrap();
        }
        settles(&mut w2, 1., 1. / 6.);
        settles(&mut w3, 1., 1. / 6.);
    }
}

#[test]
fn suspended_joint_bridges_decay() {
    let config = SolverConfig {
        enable_sleeping: false,
        substeps: 8,
        ..Default::default()
    };
    let mut w2 = World2d::try_with_config(-Vec2::Y * 9.81, config).unwrap();
    let mut w3 = World3d::try_with_config(-Vec3::Y * 9.81, config).unwrap();
    let mut prev2 = w2
        .create_body(BodyDesc2d::static_at(-Vec2::X * 0.5))
        .unwrap();
    let mut prev3 = w3
        .create_body(BodyDesc3d::static_at(-Vec3::X * 0.5))
        .unwrap();
    let mut cursor = Vec2::ZERO;
    for angle in [-0.3, -0.18, -0.06, 0.06, 0.18, 0.3, 0.] {
        let (s, c) = sin_cos(angle);
        let axis = Vec2::new(c, s);
        let p = cursor + axis * 0.5;
        let (next2, next3) = if angle == 0. {
            (
                w2.create_body(BodyDesc2d::static_at(p)).unwrap(),
                w3.create_body(BodyDesc3d::static_at(xy(p))).unwrap(),
            )
        } else {
            let mut d = BodyDesc2d::dynamic_at(p);
            d.rotation = Rot2::from_radians(angle);
            d.linear_damping = 0.4;
            d.angular_damping = 1.5;
            let a = w2.create_body(d).unwrap();
            w2.attach_shape(a, rect(Vec2::new(0.45, 0.1))).unwrap();
            let mut d = BodyDesc3d::dynamic_at(xy(p));
            d.rotation = Quat::from_axis_angle(Vec3::Z, angle);
            d.linear_damping = 0.4;
            d.angular_damping = 1.5;
            let b = w3.create_body(d).unwrap();
            w3.attach_shape(b, cuboid(Vec3::new(0.45, 0.1, 0.1)))
                .unwrap();
            (a, b)
        };
        w2.create_joint(JointDesc2d::revolute(
            prev2,
            next2,
            Vec2::X * 0.5,
            -Vec2::X * 0.5,
        ))
        .unwrap();
        let frame = JointFrame3d {
            local_anchor_a: Vec3::X * 0.5,
            local_anchor_b: -Vec3::X * 0.5,
            ..Default::default()
        };
        w3.create_joint(JointDesc3d::spherical(prev3, next3, frame))
            .unwrap();
        (prev2, prev3) = (next2, next3);
        cursor += axis;
    }
    let iz = (0.9 * 0.9 + 0.2 * 0.2) / 12.;
    settles(&mut w2, 0.18, 0.18 * iz);
    settles(&mut w3, 0.036, 0.036 * iz);
}

#[test]
fn centered_spin_and_tangent_do_not_spend_normal_budget() {
    // A 30 mm gap closes with just 3 mm to spare. With no speculative
    // contacts this tick, the full displacement must reach the discrete solver.
    let cfg = SolverConfig {
        speculative_distance: 0.,
        ..Default::default()
    };
    let mut w2 = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
    let mut w3 = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
    let floor = w2
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
        .unwrap();
    w2.attach_shape(floor, rect(Vec2::new(4., 0.5))).unwrap();
    let floor = w3
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    w3.attach_shape(floor, cuboid(Vec3::new(4., 0.5, 4.)))
        .unwrap();
    let [a, b] = balls(&mut w2, &mut w3, Vec2::Y * 0.23, 30., 0.2, 0.);
    let v = Vec2::new(30., -0.033 / DT);
    w2.set_body_velocity(a, v, 120.).unwrap();
    w3.set_body_velocity(b, xy(v), Vec3::Z * 120.).unwrap();
    w2.step_default(DT).unwrap();
    w3.step(DT).unwrap();
    for p in [
        xy(w2.body_transform(a).unwrap().p),
        w3.body_transform(b).unwrap().p,
    ] {
        assert!((p - Vec3::new(0.5, 0.197, 0.)).length() < 0.0001, "{p:?}");
    }
}

#[test]
fn fast_bullets_stop_at_zero_thickness_surfaces() {
    use baryx::d2::geom::Segment2d;
    use baryx::d3::TriMesh3d;
    let mut w2 = World2d::new();
    let mut w3 = World3d::new();
    let wall = w2.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let segment = Segment2d::try_new(-Vec2::Y * 4., Vec2::Y * 4.).unwrap();
    w2.attach_shape(wall, ShapeDesc2d::new(Shape2d::Segment(segment)))
        .unwrap();
    let wall = w3.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mesh = TriMesh3d::try_new(
        vec![
            Vec3::new(0., -4., -4.),
            Vec3::new(0., -4., 4.),
            Vec3::Y * 4.,
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();
    w3.attach_shape(wall, ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())))
        .unwrap();
    let [a, b] = balls(&mut w2, &mut w3, -Vec2::X * 1.5, 240., 0.1, 0.);
    for _ in 0..5 {
        w2.step_default(DT).unwrap();
        w3.step(DT).unwrap();
        for x in [
            w2.body_transform(a).unwrap().p.x,
            w3.body_transform(b).unwrap().p.x,
        ] {
            assert!((-0.101..=-0.0975).contains(&x), "x={x}");
        }
    }
}
