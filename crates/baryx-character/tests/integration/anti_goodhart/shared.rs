use super::*;

use baryx_character::{LedgeProbeSettings, UpdateSettings};
pub(super) const DT: f32 = 1. / 60.;
pub(super) fn solid(w: &mut W, p: V, q: Q, h: V) -> BodyId {
    let mut d = Body::static_at(p);
    d.rotation = q;
    let id = w.create_body(d).unwrap();
    w.attach_shape(id, Fixture::new(cube(h))).unwrap();
    id
}
pub(super) fn tick(w: &mut W, ch: &mut Player, dt: f32, wish: V, g: V) {
    sync(w);
    let mut cmds = Commands::default();
    ch.set_relative_velocity(wish).unwrap();
    ch.extended_update(
        dt,
        g,
        UpdateSettings::default(),
        &w.query_view().unwrap(),
        &mut cmds,
    )
    .unwrap();
    apply(w, &mut cmds);
    advance(w, dt);
    sync(w);
}
fn ramp(w: &mut W, angle: f32, end: V) -> V {
    let q = tilt(angle.to_radians());
    let n = q.rotate(V::Y);
    solid(w, end - q.rotate(v(4., 0.25, 0.)), q, v(4., 0.25, 5.));
    n
}

#[test]
fn crest_has_no_synthetic_jump() {
    let mut w = W::new();
    let n = ramp(&mut w, 40., V::ZERO);
    solid(&mut w, v(3., -0.25, 0.), Q::IDENTITY, v(3., 0.25, 3.));
    let mut ch = Player::new(Settings::default(), v(-1., 0.5 + (0.32 + n.x) / n.y, 0.)).unwrap();
    for k in 0..35 {
        tick(&mut w, &mut ch, DT, V::X * 4., -V::Y * 9.81);
        assert_eq!(
            ch.ground_state(),
            Ground::OnGround,
            "tick {k} {:?}",
            ch.position()
        );
        assert!(ch.position().y < 0.835, "tick {k} {:?}", ch.position());
    }
    assert!(ch.position().x > 1.);
}

#[test]
fn wedged_support_never_becomes_a_launch_ramp() {
    let mut w = W::new();
    let q = tilt(75_f32.to_radians());
    let n = q.rotate(V::Y);
    solid(&mut w, -n * 0.25, q, v(4., 0.25, 4.));
    solid(&mut w, v(-0.57, 1., 0.), Q::IDENTITY, v(0.25, 5., 4.));
    let start = V::Y * (0.5 + 0.32 / n.y);
    let mut ch = Player::new(Settings::default(), start).unwrap();
    for k in 0..60 {
        tick(&mut w, &mut ch, DT, V::X * 4., -V::Y * 9.81);
        assert_eq!(
            ch.ground_state(),
            Ground::OnGround,
            "{k} {:?}",
            ch.active_contacts()
        );
        assert!(
            (ch.position().y - start.y).abs() < 0.005,
            "{k} {:?}",
            ch.position()
        );
    }
}

#[test]
fn recovery_respects_grazing_ramp() {
    let mut w = W::new();
    let q = tilt(30_f32.to_radians());
    let n = q.rotate(V::Y);
    solid(&mut w, -n * 0.25, q, v(4., 0.25, 4.));
    solid(&mut w, v(-0.505, 0., 0.), Q::IDENTITY, v(0.25, 5., 4.));
    let mut ch = Player::new(Settings::new(ball(V::ZERO)), V::Y * (0.2994 / n.y)).unwrap();
    for _ in 0..2 {
        tick(&mut w, &mut ch, DT, V::ZERO, V::ZERO);
    }
    let p = ch.position();
    assert!(p.x >= 0.0439 && p.dot(n) >= 0.2989, "{p:?}");
}

#[test]
fn sprint_cannot_enter_five_degree_wedge() {
    let mut w = W::new();
    for sign in [-1., 1.] {
        let q = tilt(sign * 2.5_f32.to_radians());
        let n = q.rotate(V::Y) * sign;
        solid(&mut w, -n * 0.57, q, v(9., 0.25, 5.));
    }
    let mut ch = Player::new(Settings::new(ball(V::ZERO)), -V::X * 2.).unwrap();
    for _ in 0..25 {
        tick(&mut w, &mut ch, DT, V::X * 15., V::ZERO);
        let p = ch.position();
        for sign in [-1., 1.] {
            let n = tilt(sign * 2.5_f32.to_radians()).rotate(V::Y) * sign;
            assert!(p.dot(n) + 0.32 >= 0.29999, "{p:?}");
        }
    }
    assert!(ch.position().x > -0.4, "{:?}", ch.position());
}

#[test]
fn spring_equilibrium_measures_weight_even_at_zero_strength() {
    let mut w = W::new();
    w.set_gravity(V::ZERO).unwrap();
    let id = w.create_body(Body::dynamic_at(V::ZERO)).unwrap();
    let mut f = Fixture::new(cube(v(2., 0.25, 2.)));
    f.density = 200. / volume(v(2., 0.25, 2.));
    w.attach_shape(id, f).unwrap();
    w.set_body_can_sleep(id, false).unwrap();
    w.set_body_damping(id, 0., 0.).unwrap();
    let mut ch = Player::new(
        Settings {
            mass: 75.,
            max_strength: 0.,
            ..Settings::default()
        },
        V::Y * 1.07,
    )
    .unwrap();
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for k in 0..240 {
        let y = w.body_transform(id).unwrap().p.y;
        let vy = w.body_velocity(id).unwrap().0.y;
        w.apply_force(id, V::Y * (-5000. * y - 1800. * vy)).unwrap();
        tick(&mut w, &mut ch, DT, V::ZERO, -V::Y * 9.81);
        assert_eq!(ch.ground_body(), Some(id), "{k} {y} {:?}", ch.position());
        if k >= 180 {
            lo = baryx_foundation::math::min_f32(lo, y);
            hi = baryx_foundation::math::max_f32(hi, y);
        }
    }
    assert!((lo + 0.147).abs() < 0.01 && hi - lo < 0.002, "{lo}..{hi}");
}

#[test]
fn pitching_deck_velocity_and_departure_use_character_origin() {
    let mut w = W::new();
    let id = w.create_body(Body::kinematic_at(V::ZERO)).unwrap();
    w.attach_shape(id, Fixture::new(cube(v(5., 0.25, 4.))))
        .unwrap();
    let mut ch = Player::new(Settings::default(), v(1., 1.07, 0.)).unwrap();
    tick(&mut w, &mut ch, DT, V::ZERO, V::ZERO);
    w.set_body_velocity(id, V::ZERO, spin(2.)).unwrap();
    sync(&mut w);
    for jump in [false, true] {
        let p = ch.position();
        let chord = (tilt(2. * DT).rotate(p) - p) * (1. / DT);
        ch.update_ground_velocity_for_step(&w.query_view().unwrap(), DT)
            .unwrap();
        assert!((ch.ground_velocity() - chord).length() < 0.002);
        tick(
            &mut w,
            &mut ch,
            DT,
            if jump { V::Y * 5. } else { V::ZERO },
            V::ZERO,
        );
        let measured = (ch.position() - p) * (1. / DT);
        assert!(
            (measured - ch.linear_velocity()).length() < 0.02,
            "{measured:?} {:?}",
            ch.linear_velocity()
        );
        assert!((measured.x - chord.x).abs() < 0.02);
        assert_eq!(ch.ground_state() == Ground::InAir, jump);
    }
}

#[test]
fn rejected_switch_is_transactional_at_large_coordinates() {
    let mut w = W::new();
    let start = v(12345.6, -420.5, 8910.2);
    solid(
        &mut w,
        start - v(0., 0.57, 0.),
        Q::IDENTITY,
        v(10., 0.25, 5.),
    );
    solid(&mut w, start + V::X * 0.5, Q::IDENTITY, v(0.05, 1., 4.));
    sync(&mut w);
    let query = w.query_view().unwrap();
    let mut ch = Player::new(Settings::new(ball(V::ZERO)), start).unwrap();
    let id = ch.register_shape(ball(V::X)).unwrap();
    ch.refresh_contacts(&query).unwrap();
    assert!(ch.active_contact_count() > 0);
    let mut before = Vec::new();
    ch.capture_state(&mut before);
    assert_eq!(
        ch.try_switch_shape_with_offset(id, 0.2, 0.005, &query)
            .unwrap(),
        None
    );
    let mut after = Vec::new();
    ch.capture_state(&mut after);
    assert_eq!(before, after);
}

#[test]
fn crouch_on_reversing_elevator_stays_attached() {
    let mut w = W::new();
    let id = w.create_body(Body::kinematic_at(V::ZERO)).unwrap();
    w.attach_shape(id, Fixture::new(cube(v(4., 0.25, 3.))))
        .unwrap();
    let mut ch = Player::new(Settings::default(), V::Y * 1.07).unwrap();
    let short = ch.register_shape(ball(V::ZERO)).unwrap();
    w.set_body_velocity(id, V::Y * 2., spin(0.)).unwrap();
    tick(&mut w, &mut ch, DT, V::ZERO, V::ZERO);
    assert_eq!(ch.ground_body(), Some(id));
    w.set_body_velocity(id, -V::Y * 2., spin(0.)).unwrap();
    sync(&mut w);
    assert!(ch.set_shape(short, &w.query_view().unwrap()).unwrap());
    assert_eq!(ch.ground_state(), Ground::OnGround);
    assert_eq!(ch.ground_body(), Some(id));
}
fn arena(q: Q, t: V, is_box: bool) -> (V, V, V) {
    let mut w = W::new();
    let point = |p| t + q.rotate(p);
    solid(&mut w, point(-V::Y * 0.25), q, v(10., 0.25, 10.));
    solid(&mut w, point(v(2., 0.5, 0.)), q, v(1., 0.5, 2.));
    let shape = if is_box {
        cube(v(0.35, 0.85, 0.35))
    } else {
        capsule(1.)
    };
    let mut ch = Player::new(
        Settings::new(shape).with_up(q.rotate(V::Y)).unwrap(),
        point(v(0., if is_box { 0.87 } else { 0.82 }, 0.)),
    )
    .unwrap();
    ch.set_rotation(q).unwrap();
    for k in 1..=11 {
        tick(
            &mut w,
            &mut ch,
            DT,
            q.rotate(V::X * 3.),
            q.rotate(-V::Y * 9.81),
        );
        assert_eq!(ch.ground_state(), Ground::OnGround);
        let expected = point(v(k as f32 * 0.05, if is_box { 0.87 } else { 0.82 }, 0.));
        assert!((ch.position() - expected).length() < 0.002);
        assert!((ch.rotation().rotate(V::X) - q.rotate(V::X)).length() < 0.002);
    }
    let query = w.query_view().unwrap();
    let hit = ch
        .probe_ledge(q.rotate(V::X), LedgeProbeSettings::default(), &query)
        .unwrap()
        .expect("open ledge");
    assert!(
        ch.probe_ledge(-q.rotate(V::X), LedgeProbeSettings::default(), &query)
            .unwrap()
            .is_none()
    );
    let id = ch.register_shape(cube(v(0.55, 0.75, 0.35))).unwrap();
    let offset = ch
        .try_switch_shape_with_offset(id, 0.5, 0.005, &query)
        .unwrap()
        .expect("sideways clearance");
    assert!(offset.length() > 0.09);
    (ch.position() - t, hit.ledge_point - t, offset)
}

#[test]
fn rigid_transform_preserves_pose_ledge_and_clearance() {
    for is_box in [false, true] {
        let q = frame();
        let (a, b, c) = arena(Q::IDENTITY, V::ZERO, is_box);
        let (d, e, f) = arena(q, v(13.7, -4.2, 8.9), is_box);
        for (p, r) in [(a, d), (b, e), (c, f)] {
            assert!((q.rotate(p) - r).length() < 0.002, "{p:?} {r:?}");
        }
    }
}
fn scaled(s: f32) -> Settings {
    Settings {
        character_padding: 0.02 * s,
        collision_tolerance: 0.001 * s,
        predictive_contact_distance: 0.1 * s,
        step_up: V::Y * (0.4 * s),
        step_down_extra: -V::Y * (0.05 * s),
        stick_to_floor_step_down: -V::Y * (0.5 * s),
        step_forward_test: 0.15 * s,
        walk_stairs_min_step_forward: 0.02 * s,
        max_strength: 200. * s,
        ..Settings::new(capsule(s))
    }
}
fn course(s: f32, hz: u32) -> [V; 5] {
    let dt = 1. / hz as f32;
    let mut w = W::new();
    w.set_gravity(V::ZERO).unwrap();
    solid(
        &mut w,
        -V::Y * (0.25 * s),
        Q::IDENTITY,
        v(15., 0.25, 4.) * s,
    );
    for i in 0..5 {
        let height = 0.17 * (i + 1) as f32;
        solid(
            &mut w,
            v(0.16 + i as f32 * 0.32, height * 0.5, 0.) * s,
            Q::IDENTITY,
            v(0.16, height * 0.5, 2.) * s,
        );
    }
    let mut ch = Player::new(scaled(s), v(-0.6, 0.82, 0.) * s).unwrap();
    for _ in 0..hz {
        tick(&mut w, &mut ch, dt, V::X * (2. * s), -V::Y * (9.81 * s));
    }
    let stairs = ch.position() * (1. / s);
    assert!((stairs.y - 1.67).abs() < 0.03, "{s} {hz} {stairs:?}");
    let mut w = W::new();
    let q = tilt(28_f32.to_radians());
    let n = q.rotate(V::Y);
    solid(&mut w, -n * (0.25 * s), q, v(6., 0.25, 5.) * s);
    let lateral = v(0., 0., 1.);
    let wall = if lateral == V::ZERO { V::X } else { lateral };
    solid(
        &mut w,
        wall * (0.57 * s),
        Q::IDENTITY,
        if lateral == V::ZERO {
            v(0.25, 5., 0.)
        } else {
            v(6., 5., 0.25)
        } * s,
    );
    let mut ch = Player::new(scaled(s), V::Y * ((0.5 + 0.32 / n.y) * s)).unwrap();
    for _ in 0..hz {
        let prev = ch.position();
        tick(
            &mut w,
            &mut ch,
            dt,
            (V::X * 2. + lateral * 2.) * s,
            -V::Y * (9.81 * s),
        );
        assert!(
            (ch.position() - prev).x <= 2. * dt * s + 1e-4,
            "wall boost {s} {hz} {prev:?} {:?} {:?}",
            ch.position(),
            ch.active_contacts()
        );
    }
    let slide = ch.position() * (1. / s);
    assert!(slide.dot(wall) < 0.025);
    if lateral != V::ZERO {
        assert!(slide.x > 1.95 && slide.y > 1.8, "{slide:?}");
    }
    let mut w = W::new();
    w.set_gravity(V::ZERO).unwrap();
    let crate_id = w
        .create_body(Body::dynamic_at(v(0.72, 0.82, 0.) * s))
        .unwrap();
    let half = v(0.4, 0.4, 0.4) * s;
    let mut f = Fixture::new(cube(half));
    f.density = 4.5 / volume(half);
    w.attach_shape(crate_id, f).unwrap();
    w.set_body_damping(crate_id, 0., 0.).unwrap();
    let mut ch = Player::new(scaled(s), V::Y * (0.82 * s)).unwrap();
    for _ in 0..hz {
        tick(&mut w, &mut ch, dt, V::X * (1.2 * s), V::ZERO);
    }
    let pusher = ch.position() * (1. / s);
    let pushed = w.body_transform(crate_id).unwrap().p * (1. / s);
    assert!(pushed.x > 1.6, "{pushed:?}");
    let mut w = W::new();
    let platform = w.create_body(Body::kinematic_at(V::ZERO)).unwrap();
    w.attach_shape(platform, Fixture::new(cube(v(5., 0.25, 5.) * s)))
        .unwrap();
    let mut ch = Player::new(scaled(s), v(1., 1.07, 0.) * s).unwrap();
    for k in 0..hz {
        let omega = if lateral == V::ZERO {
            spin(if (k / (hz / 4)).is_multiple_of(2) {
                1.
            } else {
                -1.
            })
        } else {
            yaw()
        };
        w.set_body_velocity(platform, V::ZERO, omega * 2.4).unwrap();
        tick(&mut w, &mut ch, dt, V::ZERO, V::ZERO);
        assert_eq!(ch.ground_body(), Some(platform), "{k} {:?}", ch.position());
    }
    [stairs, slide, pushed, pusher, ch.position() * (1. / s)]
}

#[test]
fn obstacles_are_invariant_to_rate_and_units() {
    let baseline = course(1., 60);
    for s in [0.35, 1., 2.6] {
        let a = course(s, 60);
        let b = course(s, 120);
        for i in 0..a.len() {
            assert!(
                (a[i] - b[i]).length() * s < 0.04,
                "{s} {i} {:?} {:?}",
                a[i],
                b[i]
            );
            for p in [a[i], b[i]] {
                assert!(
                    (p - baseline[i]).length() <= 0.02 * baseline[i].length(),
                    "scale {s} obstacle {i} {p:?} {:?}",
                    baseline[i]
                );
            }
        }
    }
}

#[test]
fn descending_treads_stay_grounded() {
    let mut w = W::new();
    solid(&mut w, -V::Y * 0.25, Q::IDENTITY, v(8., 0.25, 4.));
    for i in 0..5 {
        let h = 0.17 * (i + 1) as f32;
        solid(
            &mut w,
            v(0.16 + i as f32 * 0.32, h * 0.5, 0.),
            Q::IDENTITY,
            v(0.16, h * 0.5, 2.),
        );
    }
    let mut ch = Player::new(Settings::default(), v(1.45, 1.67, 0.)).unwrap();
    for k in 0..65 {
        let prev = ch.position();
        tick(&mut w, &mut ch, DT, -V::X * 2., -V::Y * 9.81);
        assert_eq!(
            ch.ground_state(),
            Ground::OnGround,
            "{k} {prev:?} {:?}",
            ch.position()
        );
        assert!(ch.position().y <= prev.y + 0.002);
    }
    assert!(
        ch.position().x < -0.5 && (ch.position().y - 0.82).abs() < 0.01,
        "{:?}",
        ch.position()
    );
}

#[test]
fn partial_recovery_is_a_time_fraction() {
    for hz in [60, 120] {
        for sweeps in [1, 8] {
            let mut w = W::new();
            solid(&mut w, -V::Y * 0.25, Q::IDENTITY, v(4., 0.25, 4.));
            let mut ch = Player::new(
                Settings {
                    penetration_recovery_speed: 0.25,
                    max_collision_iterations: sweeps,
                    ..Settings::default()
                },
                V::Y * 0.759,
            )
            .unwrap();
            for _ in 0..hz / 60 {
                tick(&mut w, &mut ch, 1. / hz as f32, V::ZERO, V::ZERO);
            }
            assert!((ch.position().y - 0.769).abs() < 1e-5);
        }
    }
}

#[test]
fn listener_angular_adjustment_uses_fixture_mass_center() {
    struct Rotate;
    impl baryx_character::CharacterContactListener<V> for Rotate {
        fn on_adjust_body_velocity(
            &mut self,
            _: &baryx_character::CharacterContact<V, V>,
            _: &mut V,
            angular: &mut Angular,
        ) {
            *angular = spin(2.);
        }
    }
    let mut w = W::new();
    let id = w.create_body(Body::dynamic_at(V::ZERO)).unwrap();
    let mut fixture = Fixture::new(cube(v(2., 0.25, 2.)));
    fixture.local_transform.p = V::X * 0.75;
    w.attach_shape(id, fixture).unwrap();
    sync(&mut w);
    let start = v(1., 1.07, 0.);
    let mut ch = Player::new(Settings::default(), start).unwrap();
    let query = w.query_view().unwrap();
    ch.refresh_contacts_with(&query, &[], &mut Rotate).unwrap();
    let contact = ch.ground_contact().unwrap();
    let r = contact.position - V::X * 0.75;
    assert!(
        (contact.velocity - v(-2. * r.y, 2. * r.x, 0.)).length() < 0.001,
        "{contact:?}"
    );
}

#[test]
fn descending_platform_is_advanced_on_the_snap_tick() {
    let mut w = W::new();
    solid(&mut w, v(-1., -0.25, 0.), Q::IDENTITY, v(1., 0.25, 4.));
    let id = w
        .create_body(Body::kinematic_at(v(1.5, -0.32, 0.)))
        .unwrap();
    w.attach_shape(id, Fixture::new(cube(v(1.5, 0.25, 4.))))
        .unwrap();
    w.set_body_velocity(id, -V::Y * 2.5, spin(0.)).unwrap();
    let mut ch = Player::new(Settings::default(), v(-0.01, 0.82, 0.)).unwrap();
    for k in 0..15 {
        tick(&mut w, &mut ch, DT, V::X * 3., -V::Y * 9.81);
        assert_eq!(
            ch.ground_state(),
            Ground::OnGround,
            "{k} {:?}",
            ch.position()
        );
        if ch.ground_body() == Some(id) {
            let y = w.body_transform(id).unwrap().p.y;
            assert!((ch.position().y - y - 1.07).abs() < 0.005);
        }
    }
    assert_eq!(ch.ground_body(), Some(id));
}

#[test]
fn manual_stance_change_honors_peers_and_validation() {
    let mut w = W::new();
    sync(&mut w);
    let mut ch = Player::new(Settings::new(ball(V::ZERO)), V::Y * 0.3).unwrap();
    let tall = ch.register_shape(capsule(1.)).unwrap();
    let overhead = Player::new(Settings::new(ball(V::ZERO)), V::Y * 1.4).unwrap();
    let peers = [overhead.as_peer(23)];
    let query = w.query_view().unwrap();
    assert!(
        !ch.set_shape_with_listener(
            tall,
            0.001,
            None,
            &query,
            &peers,
            &mut baryx_character::DefaultContactListener
        )
        .unwrap()
    );
    struct IgnorePeer;
    impl baryx_character::CharacterContactListener<V> for IgnorePeer {
        fn validate(&mut self, c: &baryx_character::CharacterContact<V, V>) -> bool {
            c.peer != Some(23)
        }
    }
    assert!(
        ch.set_shape_with_listener(tall, 0.001, None, &query, &peers, &mut IgnorePeer)
            .unwrap()
    );
}

fn standing_on_peer(w: &W, peer: &Player) -> Player {
    let mut ch = Player::new(Settings::new(ball(V::ZERO)), V::Y * 0.64)
        .unwrap()
        .with_peer_id(42);
    ch.refresh_contacts_with(
        &w.query_view().unwrap(),
        &[peer.as_peer(7)],
        &mut baryx_character::DefaultContactListener,
    )
    .unwrap();
    assert_eq!(ch.ground_state(), Ground::OnGround);
    assert_eq!(ch.ground_contact().unwrap().peer, Some(7));
    assert!(ch.has_collided_with_peer(7));
    ch
}

#[test]
fn peer_support_and_active_contacts_require_canonical_handles_and_distinct_identity() {
    let mut w = W::new();
    sync(&mut w);
    let peer = Player::new(Settings::new(ball(V::ZERO)), V::ZERO).unwrap();
    let source = standing_on_peer(&w, &peer);
    let mut bytes = Vec::new();
    source.capture_state(&mut bytes);
    let mut receiver = Player::new(Settings::new(ball(V::ZERO)), V::X).unwrap();
    receiver.validate_state(&bytes).unwrap();
    let before = receiver.state_digest();

    // Both records start with null body and shape, the presence flag and the peer ID.
    let mut prefix = [0u8; 28];
    prefix[16..20].copy_from_slice(&1u32.to_le_bytes());
    prefix[20..].copy_from_slice(&7u64.to_le_bytes());
    let records: Vec<_> = bytes
        .windows(prefix.len())
        .enumerate()
        .filter_map(|(i, window)| (window == prefix).then_some(i))
        .collect();
    assert_eq!(records.len(), 2);
    for start in records {
        // Generation zero with index one is null, but has a different wire encoding.
        for (field, raw) in [(0, 1u64 << 32), (8, 1u64 << 32), (20, 42)] {
            let mut bad = bytes.clone();
            let offset = start + field;
            bad[offset..offset + 8].copy_from_slice(&raw.to_le_bytes());
            assert!(
                receiver.validate_state(&bad).is_err(),
                "record {start}, field {field}"
            );
            assert!(receiver.restore_state(&bad).is_err());
            assert_eq!(receiver.state_digest(), before);
        }
    }
}

fn supported_ball(w: &W, position: V, peers: &[(&Player, u64, V)]) -> Player {
    let peers: Vec<_> = peers
        .iter()
        .map(|&(player, id, velocity)| {
            let mut peer = player.as_peer(id);
            peer.linear_velocity = velocity;
            peer
        })
        .collect();
    let mut ch = Player::new(Settings::new(ball(V::ZERO)), position).unwrap();
    ch.refresh_contacts_with(
        &w.query_view().unwrap(),
        &peers,
        &mut baryx_character::DefaultContactListener,
    )
    .unwrap();
    assert_eq!(ch.ground_state(), Ground::OnGround);
    ch
}

fn round_trip_support(ch: &mut Player) {
    let mut bytes = Vec::new();
    ch.capture_state(&mut bytes);
    let digest = ch.state_digest();
    ch.set_position(V::X).unwrap();
    ch.restore_state(&bytes).unwrap();
    assert_eq!(ch.state_digest(), digest);
}

#[test]
fn excluding_evicted_peer_invalidates_incomplete_support_after_rollback() {
    let mut w = W::new();
    sync(&mut w);
    let floor = Player::new(Settings::new(ball(V::ZERO)), V::ZERO).unwrap();
    let mut peers: Vec<_> = (1..=33).map(|id| (&floor, id, V::ZERO)).collect();
    peers[32].2 = V::X * 33.;
    let mut ch = supported_ball(&w, V::Y * 0.64, &peers);
    assert_eq!(ch.active_contacts().len(), 32);
    assert!(!ch.has_collided_with_peer(33));
    assert_eq!(ch.ground_velocity(), V::X);
    let built = ch.clone().with_peer_id(33);
    round_trip_support(&mut ch);
    ch.set_peer_id(Some(33));
    assert_eq!(ch.ground_velocity(), V::ZERO);
    assert_eq!(ch.linear_velocity(), V::ZERO);
    assert_eq!(ch.ground_state(), Ground::InAir);
    assert_eq!(ch.state_digest(), built.state_digest());

    // Filling every slot is still complete. The highest slot must survive the codec.
    peers[31].2 = V::X * 32.;
    let mut full = supported_ball(&w, V::Y * 0.64, &peers[..32]);
    assert_eq!(full.ground_velocity(), V::X);
    round_trip_support(&mut full);
    full.set_peer_id(Some(32));
    assert_eq!(full.ground_state(), Ground::OnGround);
    assert_eq!(full.ground_velocity(), V::ZERO);
}

#[test]
fn excluding_secondary_peers_preserves_refreshed_platform_velocity() {
    for for_step in [false, true] {
        let mut w = W::new();
        let deck = w.create_body(Body::kinematic_at(-V::Y * 0.09)).unwrap();
        w.attach_shape(deck, Fixture::new(cube(v(2., 0.1, 2.))))
            .unwrap();
        sync(&mut w);
        let floor = Player::new(Settings::new(ball(V::ZERO)), -V::Y * 0.32).unwrap();
        let mut ch = supported_ball(
            &w,
            V::Y * 0.32,
            &[(&floor, 2, V::ZERO), (&floor, 3, V::ZERO)],
        );
        assert_eq!(ch.ground_body(), Some(deck));
        assert!(ch.has_collided_with_peer(2) && ch.has_collided_with_peer(3));
        w.set_body_velocity(deck, V::X * 3., spin(0.)).unwrap();
        sync(&mut w);
        let query = w.query_view().unwrap();
        if for_step {
            ch.update_ground_velocity_for_step(&query, DT).unwrap();
        } else {
            ch.update_ground_velocity(&query).unwrap();
        }
        let refreshed = ch.ground_velocity();
        assert!((refreshed.x - 3.).abs() < 1e-5);
        assert_eq!(
            ch.active_contacts()
                .iter()
                .find(|c| c.body == deck)
                .unwrap()
                .velocity,
            refreshed
        );
        round_trip_support(&mut ch);
        for id in [2, 3] {
            ch.set_peer_id(Some(id));
            assert_eq!(ch.ground_body(), Some(deck));
            assert_eq!(ch.ground_velocity(), refreshed);
        }
    }
}

#[test]
fn excluding_one_groove_face_restores_the_remaining_slope_and_normal() {
    let mut w = W::new();
    sync(&mut w);
    for angle in [25_f32, 60.] {
        let offset = tilt(angle.to_radians()).rotate(V::Y) * 0.64;
        let a = Player::new(Settings::new(ball(V::ZERO)), -offset).unwrap();
        let b = Player::new(Settings::new(ball(V::ZERO)), v(offset.x, -offset.y, 0.)).unwrap();
        let mut ch = supported_ball(&w, V::ZERO, &[(&a, 1, V::ZERO), (&b, 2, V::ZERO)]);
        assert_eq!(ch.ground_contact().unwrap().peer, Some(1));
        assert!((ch.ground_normal() - V::Y).length() < 1e-4);
        let remaining = ch
            .active_contacts()
            .iter()
            .find(|c| c.peer == Some(1))
            .unwrap()
            .surface_normal;
        round_trip_support(&mut ch);
        ch.set_peer_id(Some(2));
        assert_eq!(ch.ground_normal(), remaining);
        assert_eq!(
            ch.ground_state(),
            if angle > 45. {
                Ground::OnSteepGround
            } else {
                Ground::OnGround
            }
        );
    }
}

#[test]
fn excluding_secondary_peer_removes_its_carry_without_detaching_primary() {
    let mut w = W::new();
    sync(&mut w);
    let primary = Player::new(Settings::new(ball(V::ZERO)), V::ZERO).unwrap();
    let mut secondary = primary.clone();
    secondary.set_relative_velocity(V::X * 2.).unwrap();
    let mut ch = Player::new(Settings::new(ball(V::ZERO)), V::Y * 0.64).unwrap();
    ch.refresh_contacts_with(
        &w.query_view().unwrap(),
        &[primary.as_peer(1), secondary.as_peer(2)],
        &mut baryx_character::DefaultContactListener,
    )
    .unwrap();
    assert_eq!(ch.ground_contact().unwrap().peer, Some(1));
    assert!(ch.has_collided_with_peer(2));
    assert_eq!(ch.ground_velocity(), V::X);
    assert_eq!(ch.linear_velocity(), V::X);

    let built = ch.clone().with_peer_id(2);
    ch.set_peer_id(Some(2));
    assert_eq!(ch.ground_state(), Ground::OnGround);
    assert_eq!(ch.ground_contact().unwrap().peer, Some(1));
    assert!(ch.has_collided_with_peer(1));
    assert!(!ch.has_collided_with_peer(2));
    assert_eq!(ch.ground_velocity(), V::ZERO);
    assert_eq!(ch.linear_velocity(), V::ZERO);
    assert_eq!(ch.state_digest(), built.state_digest());
}

#[test]
#[cfg(feature = "f64-world")]
fn excluding_peers_after_restore_averages_only_remaining_ground_contacts() {
    let mut w = W64::new();
    w.sync_queries().unwrap();
    let origin = P64::splat(50_000.);
    let floor = Player::new(Settings::new(ball(V::ZERO)), origin).unwrap();
    let mut ch = Player::new(Settings::new(ball(V::ZERO)), origin.offset(V::Y * 0.64)).unwrap();
    let mut peers = [
        floor.as_peer(1),
        floor.as_peer(2),
        floor.as_peer(3),
        floor.as_peer(4),
    ];
    peers[1].linear_velocity = V::X * 2.;
    peers[2].linear_velocity = V::X * 10.;
    peers[3].position = ch.position().offset(V::X * 0.64);
    peers[3].linear_velocity = V::Y * 8.;
    ch.refresh_contacts_with(
        &w.query_view().unwrap(),
        &peers,
        &mut baryx_character::DefaultContactListener,
    )
    .unwrap();
    assert!(ch.has_collided_with_peer(4));
    assert_eq!(ch.ground_velocity(), V::X * 4.);
    let mut bytes = Vec::new();
    ch.capture_state(&mut bytes);
    ch.set_position(P64::ZERO).unwrap();
    ch.restore_state(&bytes).unwrap();

    ch.set_peer_id(Some(2));
    assert_eq!(ch.ground_velocity(), V::X * 5.);
    ch.set_peer_id(Some(3));
    assert_eq!(ch.ground_velocity(), V::ZERO);
    assert_eq!(ch.ground_contact().unwrap().peer, Some(1));
    assert_eq!(ch.ground_state(), Ground::OnGround);
}

#[test]
fn adopting_support_peer_id_drops_cached_contacts_and_prevents_airborne_drift() {
    let mut w = W::new();
    sync(&mut w);
    let mut peer = Player::new(Settings::new(ball(V::ZERO)), V::ZERO).unwrap();
    let mut ch = standing_on_peer(&w, &peer);
    let start = ch.position();
    ch.set_peer_id(None);
    assert_eq!(ch.ground_contact().unwrap().peer, Some(7));
    assert!(ch.has_collided_with_peer(7));
    let built = ch.clone().with_peer_id(7);
    ch.set_peer_id(Some(7));
    assert_eq!(ch.state_digest(), built.state_digest());
    assert_eq!(ch.ground_state(), Ground::InAir);
    assert!(ch.ground_contact().is_none());
    assert!(!ch.has_collided_with_peer(7));
    let mut bytes = Vec::new();
    ch.capture_state(&mut bytes);
    ch.restore_state(&bytes).unwrap();
    peer.set_relative_velocity(V::X * 3.).unwrap();
    ch.update_with(
        DT,
        V::ZERO,
        &w.query_view().unwrap(),
        &[peer.as_peer(7)],
        &mut baryx_character::DefaultContactListener,
        &mut Commands::default(),
    )
    .unwrap();
    assert_eq!(ch.position(), start);
    assert_eq!(ch.linear_velocity(), V::ZERO);
    assert_eq!(ch.ground_state(), Ground::InAir);
}

#[test]
fn translating_peer_cannot_pass_through_a_head_on_or_stationary_character() {
    let mut w = W::new();
    sync(&mut w);
    for speed in [0., 10.] {
        let mut ch = Player::new(Settings::new(ball(V::ZERO)), -V::X).unwrap();
        let mut other = Player::new(Settings::new(ball(V::ZERO)), V::X).unwrap();
        other.set_relative_velocity(-V::X * 10.).unwrap();
        ch.set_relative_velocity(V::X * speed).unwrap();
        let mut commands = Commands::default();
        ch.update_with(
            0.2,
            V::ZERO,
            &w.query_view().unwrap(),
            &[other.as_peer(7)],
            &mut baryx_character::DefaultContactListener,
            &mut commands,
        )
        .unwrap();
        assert!(
            ch.has_collided_with_peer(7),
            "{speed}: {:?}",
            ch.active_contacts()
        );
        let peer_end = other.position() - V::X * 2.;
        let gap = peer_end.x - ch.position().x;
        assert!((0.599..0.66).contains(&gap), "{speed}: gap={gap}");
    }
}

#[test]
fn closing_pistons_signal_crush_once_and_a_stationary_corridor_clears_it() {
    #[derive(Default)]
    struct Listener(usize);
    impl baryx_character::CharacterContactListener<V> for Listener {
        fn on_crushed(&mut self) {
            self.0 += 1;
        }
    }
    let mut w = W::new();
    let walls = [-1., 1.].map(|sign| {
        let id = w
            .create_body(Body::kinematic_at(V::X * (sign * 0.42)))
            .unwrap();
        w.attach_shape(id, Fixture::new(cube(v(0.1, 2., 2.))))
            .unwrap();
        (id, sign)
    });
    sync(&mut w);
    let mut ch = Player::new(Settings::new(ball(V::ZERO)), V::ZERO).unwrap();
    let mut listener = Listener::default();
    let mut commands = Commands::default();
    let mut saved = Vec::new();
    for (index, closing) in [false, true, false].into_iter().enumerate() {
        for (id, sign) in walls {
            let x = if closing { 0.37 } else { 0.42 };
            w.set_kinematic_target(id, V::X * (sign * x), Q::IDENTITY)
                .unwrap();
        }
        ch.extended_update_with(
            DT,
            V::ZERO,
            UpdateSettings::default(),
            &w.query_view().unwrap(),
            &[],
            &mut listener,
            &mut commands,
        )
        .unwrap();
        assert_eq!(ch.is_crushed(), closing, "{:?}", ch.active_contacts());
        assert_eq!(listener.0, usize::from(index > 0));
        if closing {
            ch.capture_state(&mut saved);
        }
    }
    ch.restore_state(&saved).unwrap();
    assert!(ch.is_crushed());
}

#[test]
fn fixed_tick_proxy_predicts_velocity_and_manual_sync_teleports() {
    let mut w = W::new();
    let proxy = w.create_body(Body::kinematic_at(V::ZERO)).unwrap();
    let fixture = w.attach_shape(proxy, Fixture::new(ball(V::ZERO))).unwrap();
    sync(&mut w);
    let mut ch = Player::new(
        Settings {
            enable_inner_body: Some(proxy),
            enable_inner_body_shape: Some(fixture),
            ..Settings::new(ball(V::ZERO))
        },
        V::ZERO,
    )
    .unwrap();
    let mut commands = Commands::default();
    assert_eq!(w.query_view().unwrap().shape_owner(fixture), Some(proxy));
    ch.set_relative_velocity(V::X * 3.).unwrap();
    ch.update(DT, V::ZERO, &w.query_view().unwrap(), &mut commands)
        .unwrap();
    apply(&mut w, &mut commands);
    assert_eq!(w.body_transform(proxy).unwrap().p, V::ZERO);
    let velocity = w.try_predicted_step_velocity(proxy, DT).unwrap().0;
    assert!((velocity - V::X * 3.).length() < 1e-5, "{velocity:?}");
    advance(&mut w, DT);
    assert_eq!(w.body_transform(proxy).unwrap().p, ch.position());
    commands.clear(1);
    sync(&mut w);
    ch.set_position(V::Y).unwrap();
    ch.sync_inner_body(&w.query_view().unwrap(), &mut commands)
        .unwrap();
    apply(&mut w, &mut commands);
    assert_eq!(w.body_transform(proxy).unwrap().p, V::Y);
}

#[test]
fn detached_participant_clone_and_digest_are_independent_and_restore_is_atomic() {
    use baryx_core::RollbackParticipant;
    let original = Player::new(Settings::default(), V::ZERO).unwrap();
    let mut ch = original.clone();
    let mut bytes = vec![1, 2, 3];
    RollbackParticipant::capture_state(&original, &mut bytes);
    assert_eq!(&bytes[..3], &[1, 2, 3]);
    ch.set_position(V::X).unwrap();
    let moved = ch.state_digest();
    assert_ne!(original.state_digest(), moved);
    assert_eq!(original.position(), V::ZERO);
    assert!(RollbackParticipant::validate_state(&ch, &bytes[3..bytes.len() - 1]).is_err());
    assert!(RollbackParticipant::restore_state(&mut ch, &bytes[3..bytes.len() - 1]).is_err());
    assert_eq!(ch.state_digest(), moved);
    RollbackParticipant::restore_state(&mut ch, &bytes[3..]).unwrap();
    assert_eq!(ch.state_digest(), original.state_digest());
}
