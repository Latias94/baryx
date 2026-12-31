use super::*;

#[test]
fn ccd_oncoming_dynamic_pair_shares_toi_and_momentum() {
    for both in [false, true] {
        let mut w = logged();
        let mut target = bullet(Vec3::X * 2., -Vec3::X * 240.);
        target.is_bullet = both;
        target.extra_substeps = 3;
        let (b, _) = add(&mut w, target, ball());
        let (a, _) = add(&mut w, bullet(-Vec3::X * 2., Vec3::X * 240.), ball());
        tick(&mut w, 1);
        for (id, x) in [(a, -0.5), (b, 0.5)] {
            assert!((pos(&w, id).x - x).abs() < 1e-4, "{:?}", pos(&w, id));
            assert!(w.body_velocity(id).unwrap().0.length() < 1e-3);
        }
    }
}

#[test]
fn ccd_wakes_and_transfers_impulse_to_sleeping_target() {
    let mut w = logged();
    let (target, _) = add(&mut w, BodyDesc3d::default(), ball());
    tick(&mut w, 90);
    assert_eq!(w.is_body_awake(target), Some(false));
    let (a, _) = add(&mut w, bullet(-Vec3::X * 2., Vec3::X * 240.), ball());
    tick(&mut w, 1);
    assert_eq!(w.is_body_awake(target), Some(true));
    for id in [a, target] {
        assert!((w.body_velocity(id).unwrap().0.x - 120.).abs() < 1e-3);
    }
}

fn thin_wall(w: &mut World3d, x: f32) {
    add(
        w,
        BodyDesc3d::static_at(Vec3::X * x),
        cube(Vec3::new(0.005, 3., 3.)),
    );
}

#[test]
fn ccd_reversed_end_velocity_still_clamps_the_earlier_hit() {
    let mut w = world(-Vec3::X * 18000.);
    thin_wall(&mut w, 0.);
    let (a, _) = add(&mut w, bullet(-Vec3::X * 1.1, Vec3::X * 240.), ball());
    tick(&mut w, 1);
    assert!((pos(&w, a).x + 0.505).abs() < 1e-4, "{:?}", pos(&w, a));
    assert!(w.body_velocity(a).unwrap().0.x < -59.);
}

#[test]
fn ccd_flush_and_high_spin_spheres_stop_at_thin_wall() {
    for (start, speed, spin) in [(0.505, 240., 0.), (0.512, 2.4, 360.)] {
        let mut w = logged();
        w.set_config(SolverConfig {
            speculative_distance: 0.,
            ..*w.config()
        })
        .unwrap();
        thin_wall(&mut w, 0.);
        let mut d = bullet(-Vec3::X * start, Vec3::X * speed);
        d.angular_velocity = Vec3::X * spin;
        let (a, _) = add(&mut w, d, ball());
        tick(&mut w, 1);
        assert!(
            (pos(&w, a).x + 0.505).abs() < 1e-4,
            "{spin} {:?}",
            pos(&w, a)
        );
    }
}

#[test]
fn ccd_thin_plate_spin_and_large_slop_cannot_hide_impacts() {
    for spin in [true, false] {
        let mut w = logged();
        w.set_config(SolverConfig {
            speculative_distance: 0.,
            linear_slop: if spin { 0.005 } else { 0.5 },
            ..*w.config()
        })
        .unwrap();
        thin_wall(&mut w, 0.);
        let mut d = bullet(-Vec3::X * 0.0095, Vec3::ZERO);
        if spin {
            d.angular_velocity = Vec3::Z * 0.2;
        } else {
            d.linear_velocity = Vec3::X * 3.;
        }
        let (a, _) = add(&mut w, d, cube(Vec3::new(0.0025, 1., 0.5)));
        tick(&mut w, 1);
        let t = w.body_transform(a).unwrap();
        let edge = t.p + t.q.rotate(Vec3::new(0.0025, -1., 0.));
        assert!((edge.x + 0.005).abs() < 1e-4, "{spin} {edge:?}");
    }
}

#[test]
fn ccd_flat_impact_has_no_tipping_impulse() {
    for shape in [
        unit(),
        ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.4).unwrap())),
    ] {
        let mut w = logged();
        floor(&mut w);
        let (a, _) = add(&mut w, bullet(Vec3::Y * 2., -Vec3::Y * 240.), shape);
        tick(&mut w, 1);
        let (v, spin) = w.body_velocity(a).unwrap();
        assert!(
            (pos(&w, a).y - 0.5).abs() < 1e-4 && spin.length() < 1e-3 && v.length() < 1e-3,
            "{v:?} {spin:?}"
        );
    }
}

#[test]
fn ccd_kinematic_carry_stops_at_opposing_wall() {
    let mut w = logged();
    thin_wall(&mut w, 1.5);
    let (plate, _) = add(
        &mut w,
        BodyDesc3d::kinematic_at(-Vec3::X * 2.),
        cube(Vec3::new(0.1, 2., 2.)),
    );
    let (a, _) = add(&mut w, bullet(Vec3::ZERO, Vec3::ZERO), ball());
    w.set_kinematic_target(plate, Vec3::X * 3., Quat::IDENTITY)
        .unwrap();
    tick(&mut w, 1);
    assert!((pos(&w, a).x - 0.995).abs() < 1e-4, "{:?}", pos(&w, a));
    assert!(w.body_velocity(a).unwrap().0.x < 1e-3);
}

#[test]
fn ccd_iteration_cap_cannot_advance_through_the_last_safe_pose() {
    let mut w = logged();
    w.set_config(SolverConfig {
        speculative_distance: 0.,
        ..*w.config()
    })
    .unwrap();
    thin_wall(&mut w, 0.);
    let wall = cube(Vec3::new(0.005, 3., 3.));
    let start = Transform3 {
        p: -Vec3::X * 0.512,
        q: Quat::IDENTITY,
    };
    for (shape, status) in [
        (unit(), ShapeCastStatus::IterationCap),
        (ball(), ShapeCastStatus::Hit),
    ] {
        let mut cast = None;
        geom::visit_pivot_hits_3d(
            &shape.shape,
            start,
            Vec3::X * 0.01,
            Vec3::X * 1.5,
            Vec3::ZERO,
            &wall.shape,
            Transform3::IDENTITY,
            Vec3::ZERO,
            Vec3::ZERO,
            1.,
            SimdMode::Scalar4,
            |hit| cast = Some(hit),
        );
        let hit = cast.unwrap();
        assert_eq!(hit.status, status);
        if status == ShapeCastStatus::Hit {
            continue;
        }
        let mut d = bullet(start.p, Vec3::X * 2.4);
        d.angular_velocity = Vec3::X * 360.;
        let (id, _) = add(&mut w, d, shape);
        tick(&mut w, 1);
        assert!(w.events().contacts.is_empty());
        assert_eq!(w.body_velocity(id).unwrap().0.x, 2.4);
        assert!(
            (pos(&w, id).x - (start.p.x + 0.01 * hit.fraction)).abs() < 1e-5,
            "{:?}",
            pos(&w, id)
        );
    }
}

#[test]
fn ccd_earliest_bullet_controls_shared_target_pose() {
    for reverse in [false, true] {
        let mut w = logged();
        let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
        d.linear_velocity = Vec3::X * 60.;
        d.angular_velocity = Vec3::Y * 3.;
        let (target, _) = add(&mut w, d, ball());
        let mut shots = [
            bullet(-Vec3::X * 2., Vec3::X * 240.),
            bullet(Vec3::X * 4., -Vec3::X * 240.),
        ];
        if reverse {
            shots.reverse();
        }
        for shot in shots {
            add(&mut w, shot, ball());
        }
        tick(&mut w, 1);
        let pose = w.body_transform(target).unwrap();
        assert!((pose.p.x - 1. / 3.).abs() < 1e-4, "{pose:?}");
        assert!((pose.q.twist_angle(Vec3::Y) - DT).abs() < 1e-4);
    }
}

#[test]
fn ccd_off_center_dynamic_hit_uses_target_inertia() {
    let mut w = logged();
    let (target, _) = add(&mut w, BodyDesc3d::default(), unit());
    let (a, _) = add(
        &mut w,
        bullet(Vec3::new(-2., 0.25, 0.), Vec3::X * 240.),
        ball(),
    );
    tick(&mut w, 1);
    let (v, spin) = w.body_velocity(target).unwrap();
    let (shot, shot_spin) = w.body_velocity(a).unwrap();
    assert!(v.x > 0. && spin.z < 0.);
    // The unit cube has Izz = 1/6 and the contact arm is (-0.5, 0.25, 0).
    // The normal solve equalizes x speeds before friction adds a second torque.
    let normal_spin = -1.5 * v.x;
    assert!((shot.x - (v.x - 0.25 * normal_spin)).abs() < 1e-3);
    assert!((spin.z - (normal_spin - 3. * v.y)).abs() < 1e-3);
    // The resulting tangential slip is within the sticking friction cone.
    assert!(shot.y > 0. && v.y < 0.);
    assert!((shot.y + 0.5 * shot_spin.z - (v.y - 0.5 * spin.z)).abs() < 1e-3);
}

#[test]
fn ccd_wakes_target_outside_the_initial_velocity_sweep() {
    let mut w = logged();
    let (target, _) = add(&mut w, BodyDesc3d::default(), ball());
    tick(&mut w, 90);
    assert_eq!(w.is_body_awake(target), Some(false));
    let (a, _) = add(&mut w, bullet(-Vec3::X * 2., Vec3::ZERO), ball());
    // The pre-solver wake sweep sees zero velocity. Only the integrated
    // trajectory reaches the sleeping island.
    w.apply_force(a, Vec3::X * 6000.).unwrap();
    tick(&mut w, 1);
    assert_eq!(w.is_body_awake(target), Some(true));
    assert!((pos(&w, a).x + 1.).abs() < 1e-4);
    let speed = w.body_velocity(target).unwrap().0.x;
    assert!(speed > 0. && (w.body_velocity(a).unwrap().0.x - speed).abs() < 1e-3);
    tick(&mut w, 1);
    assert!(pos(&w, target).x > 0.);
}

fn ccd_one_step(slop: f32) -> World3d {
    World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 1,
            linear_slop: slop,
            speculative_distance: 0.,
            ..Default::default()
        },
    )
    .unwrap()
}
fn frictionless_ground(w: &mut World3d) {
    let mut ground = ShapeDesc3d::new(Shape3d::HalfSpace(
        HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
    ));
    ground.friction = 0.;
    add(w, BodyDesc3d::static_at(Vec3::ZERO), ground);
}
#[test]
fn ccd_spinning_box_switches_support_corner() {
    let mut w = ccd_one_step(0.005);
    frictionless_ground(&mut w);
    let mut d = bullet(Vec3::Y * 0.66, -Vec3::Y * (0.63 / DT));
    d.rotation = Quat::from_axis_angle(Vec3::Z, -0.6);
    d.angular_velocity = Vec3::Z * (0.7 / DT);
    let (id, _) = add(&mut w, d, cube(Vec3::new(1., 0.1, 0.1)));
    tick(&mut w, 1);
    let p = w.body_transform(id).unwrap();
    let bottom = p.p.y - p.q.rotate(Vec3::X).y.abs() - 0.1 * p.q.rotate(Vec3::Y).y.abs();
    assert!(
        (-0.005..=0.005).contains(&bottom) && p.p.y < 0.66,
        "{bottom} {p:?}"
    );
}
#[test]
fn ccd_close_impact_cannot_push_target_through_thin_wall() {
    let mut w = ccd_one_step(0.005);
    thin_wall(&mut w, 1.005);
    let (id, _) = add(&mut w, BodyDesc3d::default(), ball());
    let (shot, _) = add(&mut w, bullet(-Vec3::X * 1.003, Vec3::X * 240.), ball());
    tick(&mut w, 1);
    // Target is pushed into the thin wall (at x = 1.0 - 0.5 = 0.5) and stopped
    // cleanly without crossing it; the bullet also stays behind the wall.
    assert!(
        pos(&w, id).x > 0. && pos(&w, id).x <= 0.505,
        "{:?}",
        pos(&w, id)
    );
    assert!(pos(&w, shot).x <= 0.505, "{:?}", pos(&w, shot));
}
#[test]
fn ccd_full_turn_eccentric_kinematic_bar_strikes_mid_arc() {
    for sign in [-1., 1.] {
        let mut w = ccd_one_step(0.005);
        let mut bar = BodyDesc3d::kinematic_at(Vec3::ZERO);
        bar.angular_velocity = Vec3::Z * (sign * std::f32::consts::TAU / DT);
        let mut shape = cube(Vec3::new(0.75, 0.05, 0.05));
        shape.local_transform.p = Vec3::X * 1.25;
        add(&mut w, bar, shape);
        let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 1.5), ball());
        tick(&mut w, 1);
        let v = w.body_velocity(b).unwrap().0;
        assert!(v.x * sign < -1., "{v:?}");
    }
}
#[test]
fn ccd_filtered_kinematics_do_not_correct_unrelated_penetration() {
    let run = |filtered| {
        let mut w = ccd_one_step(0.005);
        let (a, _) = add(&mut w, BodyDesc3d::default(), ball());
        let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 0.8), ball());
        if filtered {
            let mut platform = BodyDesc3d::kinematic_at(-Vec3::X * 2.);
            platform.linear_velocity = Vec3::X * 240.;
            let mut sh = unit();
            sh.filter = CollisionFilter::NONE;
            add(&mut w, platform, sh);
        }
        tick(&mut w, 1);
        [pos(&w, a), pos(&w, b)]
    };
    assert_eq!(run(true), run(false));
}
#[test]
fn ccd_zero_slop_pure_normal_spin_preserves_rotation() {
    let mut w = ccd_one_step(0.);
    frictionless_ground(&mut w);
    let mut d = bullet(Vec3::Y * 0.5, Vec3::ZERO);
    d.angular_velocity = Vec3::Y * (0.7 / DT);
    let (id, _) = add(&mut w, d, unit());
    tick(&mut w, 1);
    let pose = w.body_transform(id).unwrap();
    assert!(
        (pose.q.rotate(Vec3::X) - Quat::from_axis_angle(Vec3::Y, 0.7).rotate(Vec3::X)).length()
            < 1e-5,
        "{pose:?}"
    );
    assert_eq!(pose.p.y, 0.5);
}

#[test]
fn ccd_carry_tests_sibling_shelf_in_both_creation_orders() {
    for reverse in [false, true] {
        let mut w = ccd_one_step(0.005);
        let mut d = BodyDesc3d::kinematic_at(-Vec3::X * 2.);
        d.linear_velocity = Vec3::X * 300.;
        let pusher = w.create_body(d).unwrap();
        let wall = cube(Vec3::new(0.1, 2., 2.));
        let mut shelf = cube(Vec3::new(1., 0.05, 2.));
        shelf.local_transform.p = Vec3::new(1., 1.5, 0.);
        let mut shapes = [wall, shelf];
        if reverse {
            shapes.reverse();
        }
        for shape in shapes {
            w.attach_shape(pusher, shape).unwrap();
        }
        let (b, _) = add(&mut w, bullet(Vec3::ZERO, Vec3::Y * 120.), ball());
        tick(&mut w, 1);
        let p = pos(&w, b);
        assert!(p.x > 0.5 && (p.y - 0.95).abs() < 1e-4, "{p:?}");
    }
}
#[test]
fn ccd_iteration_cap_inside_slop_still_stops() {
    let mut w = ccd_one_step(0.005);
    thin_wall(&mut w, 0.);
    let mut d = bullet(-Vec3::X * 0.506, Vec3::X * (0.002 / DT));
    d.angular_velocity = Vec3::X * (1.5 / DT);
    let (b, _) = add(&mut w, d, unit());
    tick(&mut w, 1);
    // Even the full displacement would fit the 2.5 mm wall budget.
    assert!(pos(&w, b).x < -0.505, "{:?}", pos(&w, b));
    assert!(w.events().contacts.is_empty());
}

#[test]
fn huge_finite_velocity_is_clamped_or_quarantined_before_translation() {
    for angular in [false, true] {
        for speed in [2e15, 1e19, f32::MAX] {
            let mut w = world(Vec3::ZERO);
            let b = add(&mut w, BodyDesc3d::default(), unit()).0;
            let velocity = Vec3::X * speed;
            if angular {
                w.set_body_angular_velocity(b, velocity).unwrap();
            } else {
                w.set_body_linear_velocity(b, velocity).unwrap();
                if speed == 2e15 {
                    assert_eq!(w.try_predicted_step_velocity(b, DT).unwrap().0.x, 400.);
                }
            }
            w.step(DT).unwrap();
            if speed == 2e15 {
                assert!(w.events().quarantined.is_empty());
                let (linear, spin) = w.body_velocity(b).unwrap();
                if angular {
                    assert!(
                        spin.x > 0.
                            && spin.x
                                <= std::f32::consts::FRAC_PI_2 * w.config().substeps as f32 / DT
                    );
                } else {
                    assert_eq!(linear.x, 400.);
                    assert!((pos(&w, b).x - 400. * DT).abs() < 1e-5);
                }
            } else {
                assert_eq!(w.events().quarantined.len(), 1);
                assert_eq!(pos(&w, b), Vec3::ZERO);
            }
        }
    }
}

#[test]
fn state_diff_reports_each_motion_option_and_ignored_layer() {
    let build = |desc, layer| {
        let mut w = world(Vec3::ZERO);
        let a = add(&mut w, desc, unit()).0;
        let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 3.), unit()).0;
        w.ignore_pair_in_layer(a, b, layer).unwrap();
        w
    };
    let d = BodyDesc3d::default();
    let a = build(d, 1);
    let mut variants = [d; 5];
    variants[0].max_linear_velocity = 3.;
    variants[1].max_angular_velocity = 4.;
    variants[2].apply_gyroscopic_force = !d.apply_gyroscopic_force;
    variants[3].enhanced_internal_edge_removal = !d.enhanced_internal_edge_removal;
    for (i, desc) in variants.into_iter().enumerate() {
        let b = build(desc, if i == 4 { 2 } else { 1 });
        assert_ne!(digest(&a), digest(&b));
        assert!(diff_world_state_3d(&a, &b).is_some());
    }
}
