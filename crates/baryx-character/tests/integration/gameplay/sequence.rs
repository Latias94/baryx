mod sequence {
    #![forbid(unsafe_code)]
    // Both dimensions use the same tape. The parent modules adapt query publication,
    // command submission and snapshot APIs to their respective engines.
    use super::*;

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / 16_777_216.0
        }
    }

    fn capture(player: &Player) -> Vec<u8> {
        let mut bytes = Vec::new();
        player.capture_state(&mut bytes);
        bytes
    }

    fn body(w: &mut World, desc: Body, half: V) -> BodyId {
        let id = w.create_body(desc).unwrap();
        w.attach_shape(id, ShapeDesc::new(cuboid(half))).unwrap();
        id
    }

    #[test]
    fn movement_and_edits_replay() {
        const REWIND: u64 = 45;
        for seed in 0..12 {
            let mut w = World::new();
            let platform = body(&mut w, Body::kinematic_at(-V::Y * 0.25), half(2., 0.25));
            let ramp = V::X * 6.;
            let rotation = slope();
            let normal = rotation.rotate(V::Y);
            let mut desc = Body::static_at(ramp - normal * 0.25);
            desc.rotation = rotation;
            let slope_id = body(&mut w, desc, half(2., 0.25));
            let stairs = -V::X * 6.;
            body(
                &mut w,
                Body::static_at(stairs - V::Y * 0.25),
                half(3., 0.25),
            );
            for i in 0..2 {
                let h = 0.1 * (i + 1) as f32;
                body(
                    &mut w,
                    Body::static_at(stairs + V::X * (i as f32 + 0.5) + V::Y * h),
                    half(0.5, h),
                );
            }
            let crate_pos = V::Y * 5.;
            let obstacle = body(&mut w, Body::dynamic_at(crate_pos), V::splat(0.25));
            let mut player = Player::new(Settings::default(), V::Y * 0.82).unwrap();
            let upright = player.shape_id();
            let low = player.register_shape(cuboid(V::splat(0.25))).unwrap();
            let mut snapshot = Snapshot::default();
            let mut saved = Vec::new();
            let mut trace = Vec::new();
            for replay in [false, true] {
                if replay {
                    restore(&mut w, &snapshot);
                    player.restore_state(&saved).unwrap();
                }
                for tick in (if replay { REWIND } else { 0 })..90 {
                    if tick == REWIND && !replay {
                        w.capture_snapshot(&mut snapshot);
                        saved = capture(&player);
                    }
                    let mut rng = SplitMix64(seed * 90 + tick);
                    let shift = (tick as f32 + rng.unit()) * 0.005;
                    w.set_kinematic_target(
                        platform,
                        V::X * shift - V::Y * 0.25,
                        Rotation::IDENTITY,
                    )
                    .unwrap();
                    sync(&mut w);
                    let view = w.query_view().unwrap();
                    let phase = tick % 36;
                    match phase {
                        0 => player.set_position(V::X * shift + V::Y * 0.82).unwrap(),
                        8 => player
                            .set_position(ramp + V::Y * (0.5 + 0.315 / normal.y))
                            .unwrap(),
                        14 | 26 => player
                            .set_position(stairs - V::X * 0.36 + V::Y * 0.82)
                            .unwrap(),
                        21 | 25 => {
                            let id = if phase == 21 { low } else { upright };
                            assert!(player.set_shape(id, &view).unwrap());
                        }
                        32 => player
                            .set_position(w.body_transform(obstacle).unwrap().p - V::X * 0.58)
                            .unwrap(),
                        _ => {}
                    }
                    let jump = if phase == 5 || phase == 29 {
                        3. + rng.unit()
                    } else {
                        0.
                    };
                    let speed = if phase < 8 {
                        rng.unit() - 0.5
                    } else {
                        4. + rng.unit() * 2.
                    };
                    player
                        .set_relative_velocity(V::X * speed + V::Y * jump)
                        .unwrap();
                    let assists = UpdateSettings {
                        walk_stairs: phase == 15 || rng.unit() > 0.2,
                        stick_to_floor: rng.unit() > 0.25,
                    };
                    let mut commands = Commands::default();
                    player
                        .extended_update(DT, GRAVITY, assists, &view, &mut commands)
                        .unwrap();
                    if phase == 0 {
                        assert_eq!(player.ground_body(), Some(platform));
                    }
                    if phase == 8 {
                        assert_eq!(player.ground_body(), Some(slope_id));
                        assert!(player.is_slope_too_steep(normal));
                    }
                    flush(&mut w, &mut commands);
                    if phase == 32 {
                        assert!(w.body_velocity(obstacle).unwrap().0.x > 0.);
                    }
                    step(&mut w);
                    let p = player.position();
                    let v = player.linear_velocity();
                    assert!(
                        p.is_finite()
                            && v.is_finite()
                            && player.ground_normal().is_finite()
                            && player.ground_velocity().is_finite()
                    );
                    if tick < REWIND { continue; }
                    let frame = (
                        digest(&w),
                        bits(p),
                        bits(v),
                        player.ground_state(),
                        capture(&player),
                    );
                    if replay {
                        assert_eq!(frame, trace[(tick - REWIND) as usize], "seed={seed} tick={tick}");
                    } else {
                        trace.push(frame);
                    }
                }
            }
        }
    }

    #[test]
    fn hostile_inputs_preserve_controller_and_world() {
        use PhysicsError::{InvalidHandle, InvalidParameter, NonFinite};
        let mut w = World::new();
        let platform = body(&mut w, Body::kinematic_at(-V::Y * 0.25), half(2., 0.25));
        sync(&mut w);
        let mut player = Player::new(Settings::default(), V::Y * 0.82).unwrap();
        let mut commands = Commands::default();
        player
            .update(DT, GRAVITY, &w.query_view().unwrap(), &mut commands)
            .unwrap();
        assert_eq!(player.ground_body(), Some(platform));
        let before = capture(&player);
        let world_before = digest(&w);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(player.set_linear_velocity(V::splat(bad)), Err(NonFinite));
            assert_eq!(player.set_relative_velocity(V::splat(bad)), Err(NonFinite));
            assert_eq!(capture(&player), before);
        }
        for (dt, gravity, error) in [
            (0., GRAVITY, InvalidParameter),
            (-DT, GRAVITY, InvalidParameter),
            (f32::NAN, GRAVITY, NonFinite),
            (DT, V::splat(f32::NAN), NonFinite),
        ] {
            assert_eq!(
                player.update(dt, gravity, &w.query_view().unwrap(), &mut commands),
                Err(error)
            );
            assert_eq!(capture(&player), before);
        }
        assert_eq!(
            Player::new(
                Settings {
                    mass: -1.,
                    ..Default::default()
                },
                V::ZERO
            )
            .err(),
            Some(InvalidParameter)
        );
        flush(&mut w, &mut commands);
        assert_eq!(digest(&w), world_before);
        w.destroy_body(platform).unwrap();
        sync(&mut w);
        let view = w.query_view().unwrap();
        // Lost support detaches, whereas a configured proxy is a required handle.
        player.update_ground_velocity(&view).unwrap();
        assert_eq!(player.ground_body(), None);
        assert!(player.linear_velocity().is_finite());
        let mut proxy = Player::new(
            Settings {
                enable_inner_body: Some(platform),
                ..Default::default()
            },
            V::ZERO,
        )
        .unwrap();
        let saved = capture(&proxy);
        let state = digest(&w);
        assert_eq!(
            proxy.update(DT, GRAVITY, &view, &mut commands),
            Err(InvalidHandle)
        );
        assert_eq!(capture(&proxy), saved);
        assert_eq!(
            w.set_kinematic_target(platform, V::ZERO, Rotation::IDENTITY),
            Err(InvalidHandle)
        );
        assert_eq!(digest(&w), state);
    }
}
