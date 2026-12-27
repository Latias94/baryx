//! Wave 2.1 containment and rollback contracts.
#![forbid(unsafe_code)]
use baryx_2d::*;
use foundation::math::{max_f32, min_f32};

fn solid(half: Vec2) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(half).unwrap()))
}

#[test]
fn rotating_tumbler_contains_packed_boxes() {
    let mut w = World2d::try_with_config(
        -Vec2::Y * 9.81,
        SolverConfig {
            substeps: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut wall = BodyDesc2d::kinematic_at(Vec2::ZERO);
    wall.angular_velocity = 8.;
    let rotor = w.create_body(wall).unwrap();
    let side = 1.815;
    for axis in [Vec2::X, Vec2::Y] {
        for sign in [-1., 1.] {
            let mut s = solid(Vec2::splat(side) - axis * (side - 0.25));
            s.local_transform.p = axis * (sign * (side + 0.25));
            w.attach_shape(rotor, s).unwrap();
        }
    }
    let half = 0.3;
    let mut bodies = Vec::new();
    for y in 0..6 {
        for x in 0..6 {
            let id = w
                .create_body(BodyDesc2d::dynamic_at(
                    Vec2::new(x as f32 - 2.5, y as f32 - 2.5) * 0.603,
                ))
                .unwrap();
            w.attach_shape(id, solid(Vec2::splat(half))).unwrap();
            bodies.push(id);
        }
    }
    let mut peak = 0.0_f32;
    for tick in 0..60 {
        w.step(1. / 60.).unwrap();
        let frame = w.body_transform(rotor).unwrap();
        for &id in &bodies {
            let p = w.body_transform(id).unwrap();
            let c = frame.q.inv_rotate(p.p - frame.p).abs();
            let q = frame.q.inv_mul(p.q);
            let edge = max_f32(c.x, c.y) + half * (q.cos.abs() + q.sin.abs());
            assert!(
                edge.is_finite() && max_f32(c.x, c.y) < side,
                "escape at {tick}"
            );
            peak = max_f32(peak, edge - side);
        }
    }
    println!("peak wall depth {peak} m");
    assert!(peak <= 0.025, "wall penetration {peak} m");
}

#[test]
fn spinning_boxes_switch_support_corners_above_floor() {
    let mut min_y = f32::INFINITY;
    let half = Vec2::new(0.42, 0.085);
    for spin in [-68.0_f32, -34., 34., 68.] {
        for (angle, gap) in [(0.12, 0.), (0.25, 0.), (0.5, 0.001)] {
            let mut w = World2d::try_with_config(
                -Vec2::Y * 9.81,
                SolverConfig {
                    substeps: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            let floor = w
                .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.25))
                .unwrap();
            w.attach_shape(floor, solid(Vec2::new(8., 0.25))).unwrap();
            let rotation = Rot2::from_radians(-spin.signum() * angle);
            let height = half.y * rotation.cos.abs() + half.x * rotation.sin.abs();
            let mut d = BodyDesc2d::dynamic_at(Vec2::Y * (height + gap));
            d.rotation = rotation;
            d.angular_velocity = spin;
            d.linear_velocity = -Vec2::Y * 15.;
            let id = w.create_body(d).unwrap();
            w.attach_shape(id, solid(half)).unwrap();
            for _ in 0..30 {
                w.step(1. / 60.).unwrap();
                let pose = w.body_transform(id).unwrap();
                let low = pose.p.y - half.x * pose.q.sin.abs() - half.y * pose.q.cos.abs();
                assert!(low.is_finite());
                min_y = min_f32(min_y, low);
            }
        }
    }
    println!("minimum corner height {min_y} m");
    assert!(min_y >= -0.015, "lowest corner {min_y} m");
}

#[test]
fn ownership_mass_layers_and_sleep_round_trip() {
    let mut w = World2d::new();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X * 3.)).unwrap();
    let shape = w.attach_shape(a, solid(Vec2::splat(0.25))).unwrap();
    w.set_body_mass_properties(a, 7., Vec2::ZERO, 2.).unwrap();
    w.set_shape_filter(shape, CollisionFilter::new(1, 3))
        .unwrap();
    w.replace_shape(shape, solid(Vec2::splat(0.5))).unwrap();
    let q = w.sync_queries().unwrap();
    assert_eq!(q.shape_owner(shape), Some(a));
    assert_eq!(
        q.inverse_mass_at_point(a, Vec2::ZERO, Vec2::X).unwrap(),
        1. / 7.
    );
    w.ignore_body_pair(a, b).unwrap();
    w.ignore_pair_in_layer(b, a, 4).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut other = World2d::new();
    other.decode_binary_state(&bytes).unwrap();
    other.unignore_pair_in_layer(a, b, 4).unwrap();
    assert!(other.is_body_pair_ignored(b, a));
    other.remove_ignored_body_pair(a, b).unwrap();
    assert!(!other.is_body_pair_ignored(a, b));
    for sleeping in [true, false] {
        other
            .reconcile_body_state_with_sleep(
                a,
                other.body_transform(a).unwrap(),
                Vec2::ZERO,
                0.,
                Default::default(),
                Some(sleeping),
            )
            .unwrap();
        assert_eq!(other.is_body_awake(a), Some(!sleeping));
    }
    other.detach_shape(shape).unwrap();
    other.attach_shape(b, solid(Vec2::splat(0.2))).unwrap();
    assert_eq!(other.sync_queries().unwrap().shape_owner(shape), None);
}
