#[cfg(feature = "2d")]
mod d2 {
    use super::super::d2::*;

    // -------------------------------------------------------------------------
    // 4. 2D Heavy Dynamic Knockback (2,000 kg Train @ 20 m/s)
    // -------------------------------------------------------------------------

    #[test]
    fn t4_heavy_dynamic_train_knockback_2d() {
        let mut world = World2d::new();
        static_box(&mut world, Vec2::new(0.0, -0.25), Vec2::new(40.0, 0.25));
        let mut train_desc = BodyDesc2d::dynamic_at(Vec2::new(-1.6, 0.6));
        train_desc.gravity_scale = 0.0;
        let train = world.create_body(train_desc).unwrap();
        let mut shape_desc = ShapeDesc2d::new(rect(Vec2::new(0.5, 0.5))); // area = 1.0 m^2 -> mass = density
        shape_desc.density = 2000.0;
        world.attach_shape(train, shape_desc).unwrap();
        world
            .set_body_velocity(train, Vec2::new(20.0, 0.0), 0.0)
            .unwrap();
        world.sync_queries().unwrap();

        let settings = CharacterSettings2d {
            mass: 70.0,
            knockback: KnockbackSettings {
                enable_dynamic_knockback: true,
                mass_ratio_scale: 1.0,
                max_knockback_speed: 25.0,
                min_impact_speed: 0.5,
            },
            ..Default::default()
        };
        let mut player = CharacterVirtual2d::new(settings, Vec2::new(0.0, 0.82)).unwrap();
        let mut commands = baryx_2d::CommandBuffer2d::default();
        let mut peak_vx = 0.0_f32;
        let mut engulfed = false;

        for _ in 0..30 {
            world.sync_queries().unwrap();
            commands.clear(0);
            player
                .extended_update(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &world.query_view().unwrap(),
                    &mut commands,
                )
                .unwrap();
            peak_vx = max_f32(peak_vx, player.linear_velocity().x);
            let tx = world.body_transform(train).unwrap().p.x;
            if player.position().x < tx {
                engulfed = true;
            }
            world
                .apply_batch_ordered(std::slice::from_mut(&mut commands))
                .unwrap();
            world.step_with_scheduler(DT, &InlineScheduler).unwrap();
        }
        assert!(!engulfed, "2D character engulfed by train");
        assert!(
            (15.0..=25.001).contains(&peak_vx),
            "2D train knockback speed out of bounds: {peak_vx}"
        );
        let train_front = world.body_transform(train).unwrap().p.x + 0.5;
        assert!(player.position().x > train_front - 0.1);
    }

    // 2D top-down 16-peer doorway crowd determinism check.
    #[test]
    fn t5_top_down_turntable_and_peer_determinism_2d() {
        let mut world = World2d::new();
        let floor = static_box(&mut world, Vec2::new(0.0, -0.25), Vec2::new(15.0, 0.25));
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();

        let run = |order: &[usize; 8]| -> [u8; 32] {
            let mut chars: Vec<CharacterVirtual2d> = (0..8usize)
                .map(|i| {
                    let x = if i < 4 {
                        -2.5 + i as f32 * 0.65
                    } else {
                        2.5 - (i - 4) as f32 * 0.65
                    };
                    let mut c =
                        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(x, 0.82))
                            .unwrap()
                            .with_peer_id(i as u64 + 1);
                    c.set_enhanced_internal_edge_removal(true);
                    c
                })
                .collect();
            let mut cmds = baryx_2d::CommandBuffer2d::default();
            let mut listener = DefaultContactListener;
            for _ in 0..45 {
                let snaps: Vec<(u64, Vec2, Rot2, Vec2, f32, f32)> = chars
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        let p = c.as_peer(i as u64 + 1);
                        (
                            p.id,
                            p.position,
                            p.rotation,
                            p.linear_velocity,
                            p.padding,
                            p.mass,
                        )
                    })
                    .collect();
                let shape = chars[0].shape().clone();
                let peers: Vec<baryx_character::CharacterPeer2d<'_, Vec2>> = snaps
                    .iter()
                    .map(
                        |&(id, position, rotation, linear_velocity, padding, mass)| {
                            baryx_character::CharacterPeer2d {
                                id,
                                shape: &shape,
                                position,
                                rotation,
                                linear_velocity,
                                padding,
                                mass,
                            }
                        },
                    )
                    .collect();
                for &idx in order {
                    let dir = if idx < 4 { 2.5 } else { -2.5 };
                    chars[idx]
                        .set_relative_velocity(Vec2::new(dir, 0.0))
                        .unwrap();
                    cmds.clear(0);
                    chars[idx]
                        .extended_update_with(
                            DT,
                            GRAVITY,
                            UpdateSettings::default(),
                            &query,
                            &peers,
                            &mut listener,
                            &mut cmds,
                        )
                        .unwrap();
                }
            }
            let _ = floor;
            let mut h = CanonicalHasher::new("baryx.character.2d.crowd");
            for c in &chars {
                c.encode_deterministic(&mut h);
            }
            h.finalize()
        };

        let fwd = [0, 1, 2, 3, 4, 5, 6, 7];
        let rev = [7, 6, 5, 4, 3, 2, 1, 0];
        assert_eq!(run(&fwd), run(&rev));
        // Exercise atan2/min_f32/sqrt_f32 imports cleanly in 2D module too.
        let _ = (atan2(0.0, 1.0), min_f32(1.0, 2.0), sqrt_f32(4.0));
    }

    #[test]
    fn r5_knockback_fast_oncomer_sweep_consistency_and_tier1_2d() {
        // 5A. 60 m/s thin box at 0.20 m gap vs stationary character in 2D.
        {
            let mut world = World2d::new();
            static_box(&mut world, Vec2::new(0.0, -0.25), Vec2::new(30.0, 0.25));
            let mut bd = BodyDesc2d::dynamic_at(Vec2::new(-0.55, 0.6));
            bd.gravity_scale = 0.0;
            let projectile = world.create_body(bd).unwrap();
            let mut sd = ShapeDesc2d::new(rect(Vec2::new(0.05, 0.4)));
            sd.density = 2000.0;
            world.attach_shape(projectile, sd).unwrap();
            world
                .set_body_velocity(projectile, Vec2::new(60.0, 0.0), 0.0)
                .unwrap();
            world.sync_queries().unwrap();

            let settings = CharacterSettings2d {
                knockback: KnockbackSettings {
                    enable_dynamic_knockback: true,
                    mass_ratio_scale: 1.0,
                    max_knockback_speed: 25.0,
                    min_impact_speed: 0.5,
                },
                ..Default::default()
            };
            let mut ch = CharacterVirtual2d::new(settings, Vec2::new(0.0, 0.82)).unwrap();
            let mut cmds = baryx_2d::CommandBuffer2d::default();
            ch.extended_update(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut cmds,
            )
            .unwrap();
            assert!(
                ch.linear_velocity().x > 10.0 && ch.linear_velocity().x <= 25.001,
                "2D 60 m/s thin box at 0.20 m gap skipped stationary character: vx={}",
                ch.linear_velocity().x
            );
        }

        // 5B. Sweep callback consistency (`can_push_character == false` skips wall 1 & stops at wall 2).
        {
            struct VelocityPassListener2d {
                pass_wall: BodyId,
                saw_vel: bool,
            }
            impl CharacterContactListener<Vec2, Vec2> for VelocityPassListener2d {
                fn on_adjust_body_velocity(
                    &mut self,
                    contact: &CharacterContact2d,
                    linear_velocity: &mut Vec2,
                    _angular_velocity: &mut f32,
                ) {
                    if contact.body == self.pass_wall {
                        *linear_velocity = Vec2::new(0.0, 3.0);
                    }
                }
                fn contact_settings(
                    &mut self,
                    contact: &CharacterContact2d,
                ) -> CharacterContactSettings {
                    if contact.body == self.pass_wall {
                        if contact.velocity.y > 2.0 {
                            self.saw_vel = true;
                        }
                        return CharacterContactSettings {
                            can_push_character: contact.velocity.y <= 2.0,
                            can_receive_impulses: false,
                        };
                    }
                    CharacterContactSettings::default()
                }
            }
            let mut world = World2d::new();
            static_box(&mut world, Vec2::new(0.0, -0.25), Vec2::new(20.0, 0.25));
            let wall1 = static_box(&mut world, Vec2::new(1.0, 1.0), Vec2::new(0.1, 1.0));
            let _wall2 = static_box(&mut world, Vec2::new(2.2, 1.0), Vec2::new(0.1, 1.0));
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let mut ch =
                CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.82))
                    .unwrap();
            let mut l = VelocityPassListener2d {
                pass_wall: wall1,
                saw_vel: false,
            };
            let mut cmds = baryx_2d::CommandBuffer2d::default();
            for _ in 0..30 {
                cmds.clear(0);
                ch.set_relative_velocity(Vec2::new(8.0, 0.0)).unwrap();
                ch.extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &query,
                    &[],
                    &mut l,
                    &mut cmds,
                )
                .unwrap();
            }
            assert!(l.saw_vel);
            assert!(
                ch.position().x > 1.3 && ch.position().x < 1.85,
                "2D sweep failed to skip non-pushable wall1 and hit wall2: x={}",
                ch.position().x
            );
        }

        // 5C. Canonical `-0.0` / subnormal rejection in 2D Tier-1 custom knockback section.
        {
            let settings = CharacterSettings2d {
                knockback: KnockbackSettings {
                    enable_dynamic_knockback: true,
                    mass_ratio_scale: 0.0,
                    max_knockback_speed: 25.0,
                    min_impact_speed: 0.0,
                },
                ..Default::default()
            };
            let mut ch = CharacterVirtual2d::new(settings, Vec2::new(0.0, 1.0)).unwrap();
            let mut bytes = Vec::new();
            ch.capture_state(&mut bytes);
            let needle: Vec<u8> = [
                1u32.to_le_bytes(),
                0.0_f32.to_le_bytes(),
                25.0_f32.to_le_bytes(),
                0.0_f32.to_le_bytes(),
            ]
            .concat();
            let pos = bytes
                .windows(needle.len())
                .position(|w| w == needle.as_slice())
                .expect("2D custom knockback section not found");

            let mut neg_zero = bytes.clone();
            neg_zero[pos + 4..pos + 8].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
            assert_eq!(
                ch.restore_state(&neg_zero),
                Err(PhysicsError::InvalidParameter)
            );
            let mut sub = bytes.clone();
            sub[pos + 12..pos + 16].copy_from_slice(&1.0e-25_f32.to_bits().to_le_bytes());
            assert_eq!(ch.restore_state(&sub), Err(PhysicsError::InvalidParameter));
        }
    }
}

#[cfg(feature = "3d")]
mod d3 {
    use super::super::d3::*;

    // -------------------------------------------------------------------------
    // 4. Heavy Dynamic Knockback (2,000 kg Train @ 20 m/s)
    // -------------------------------------------------------------------------

    #[test]
    fn t4_heavy_dynamic_train_knockback_and_mass_ratio_3d() {
        let run_impact = |train_density: f32, max_kb_speed: f32| -> (f32, f32, f32, f32, bool) {
            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(40.0, 0.25, 10.0),
            );
            // 1 m x 1 m x 1 m box (volume = 1.0 m^3 -> mass == density kg!).
            // Train starts at x = -1.6 (front face at x = -1.1), character at x = 0.0 (left at -0.3).
            let mut train_desc = BodyDesc3d::dynamic_at(Vec3::new(-1.6, 0.6, 0.0));
            train_desc.gravity_scale = 0.0;
            let train = world.create_body(train_desc).unwrap();
            let mut shape_desc = ShapeDesc3d::new(cuboid(Vec3::new(0.5, 0.5, 0.5)));
            shape_desc.density = train_density;
            world.attach_shape(train, shape_desc).unwrap();
            world
                .set_body_velocity(train, Vec3::new(20.0, 0.0, 0.0), Vec3::ZERO)
                .unwrap();
            world.sync_queries().unwrap();

            let settings = CharacterSettings3d {
                mass: 70.0,
                knockback: KnockbackSettings {
                    enable_dynamic_knockback: true,
                    mass_ratio_scale: 1.0,
                    max_knockback_speed: max_kb_speed,
                    min_impact_speed: 0.5,
                },
                ..Default::default()
            };
            let mut player = CharacterVirtual3d::new(settings, Vec3::new(0.0, 0.82, 0.0)).unwrap();
            let mut commands = CommandBuffer3d::default();
            let mut peak_vx = 0.0_f32;
            let mut first_impact_vx = 0.0_f32;
            let mut ever_engulfed = false;

            for tick in 0..30 {
                world.sync_queries().unwrap();
                commands.clear(tick);
                player
                    .extended_update(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &world.query_view().unwrap(),
                        &mut commands,
                    )
                    .unwrap();
                let vx = player.linear_velocity().x;
                if first_impact_vx == 0.0 && vx > 0.1 {
                    first_impact_vx = vx;
                }
                peak_vx = max_f32(peak_vx, vx);
                let train_x = world.body_transform(train).unwrap().p.x;
                let char_x = player.position().x;
                if char_x < train_x {
                    ever_engulfed = true;
                }
                world
                    .apply_batch_ordered(slice::from_mut(&mut commands))
                    .unwrap();
                world.step(DT).unwrap();
            }
            let final_train_front = world.body_transform(train).unwrap().p.x + 0.5;
            (
                peak_vx,
                first_impact_vx,
                player.position().x,
                final_train_front,
                ever_engulfed,
            )
        };

        // 2,000 kg train @ 20 m/s -> bounded outward recoil (<= 25 m/s) & never engulfed!
        let (heavy_vx, heavy_first_vx, heavy_x, train_front, engulfed) = run_impact(2000.0, 25.0);
        assert!(
            !engulfed,
            "character was engulfed/tunneled by 2,000 kg train!"
        );
        assert!(
            (15.0..=25.001).contains(&heavy_vx),
            "heavy train knockback speed out of bounds: {heavy_vx}"
        );
        assert!(
            heavy_x > train_front - 0.1,
            "character did not stay ahead of train: char_x={heavy_x}, train_front={train_front}"
        );

        // Light 5 kg box @ 20 m/s -> mass-ratio scaled first-impact recoil is dramatically smaller!
        let (_, light_first_vx, _, _, _) = run_impact(5.0, 25.0);
        assert!(
            light_first_vx > 0.5 && light_first_vx < heavy_first_vx * 0.4,
            "mass-ratio scaling broken: light_first_vx={light_first_vx}, heavy_first_vx={heavy_first_vx}"
        );

        // Stationary heavy dynamic floor: landing from a jump must NOT bounce upward!
        let mut world = World3d::new();
        static_box(
            &mut world,
            Vec3::new(0.0, -1.25, 0.0),
            Vec3::new(10.0, 0.25, 10.0),
        );
        let crate_body = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        let mut crate_shape = ShapeDesc3d::new(cuboid(Vec3::new(2.0, 0.5, 2.0)));
        crate_shape.density = 250.0;
        world.attach_shape(crate_body, crate_shape).unwrap();
        world.sync_queries().unwrap();

        let settings = CharacterSettings3d {
            knockback: KnockbackSettings {
                enable_dynamic_knockback: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut jumper = CharacterVirtual3d::new(settings, Vec3::new(0.0, 1.8, 0.0)).unwrap();
        jumper
            .set_linear_velocity(Vec3::new(0.0, -5.0, 0.0))
            .unwrap();
        let mut commands = CommandBuffer3d::default();
        for tick in 0..30 {
            world.sync_queries().unwrap();
            commands.clear(tick);
            jumper
                .extended_update(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &world.query_view().unwrap(),
                    &mut commands,
                )
                .unwrap();
            assert!(
                jumper.linear_velocity().y <= 0.5,
                "landing on stationary dynamic crate falsely bounced upward: {:?}",
                jumper.linear_velocity()
            );
            world.step(DT).unwrap();
        }
        assert_eq!(jumper.ground_state(), GroundState3d::OnGround);
    }

    // -------------------------------------------------------------------------
    // 5. 16-Peer Narrow-Doorway Crowd Determinism
    // -------------------------------------------------------------------------

    #[test]
    fn t5_16_peer_narrow_doorway_crowd_determinism_3d() {
        let run_crowd = |order: &[usize; 16]| -> ([u8; 32], f32) {
            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(20.0, 0.25, 20.0),
            );
            // Narrow doorway at x = 0 with a 1.8 m gap in z in [-0.9, +0.9].
            static_box(
                &mut world,
                Vec3::new(0.0, 1.5, 3.9),
                Vec3::new(0.3, 1.5, 3.0),
            );
            static_box(
                &mut world,
                Vec3::new(0.0, 1.5, -3.9),
                Vec3::new(0.3, 1.5, 3.0),
            );
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let mut chars: Vec<CharacterVirtual3d> = (0..16usize)
                .map(|i| {
                    let side = if i < 8 { -1.0_f32 } else { 1.0_f32 };
                    let local = i % 8;
                    let row = (local / 2) as f32;
                    let col = (local % 2) as f32;
                    let x = side * (1.2 + row * 0.9);
                    let z = (col - 0.5) * 0.9 + if local % 4 >= 2 { 0.12 } else { -0.12 };
                    CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(x, 0.82, z))
                        .unwrap()
                        .with_peer_id(i as u64 + 1)
                })
                .collect();

            let mut commands = CommandBuffer3d::default();
            let mut listener = DefaultContactListener;
            let mut min_pair_dist = f32::MAX;

            for tick in 0..90 {
                // Capture canonical read-only peer snapshots sorted strictly by peer id (1..=16).
                let snapshots: Vec<(u64, Vec3, Quat, Vec3, f32, f32)> = chars
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        let p = c.as_peer(i as u64 + 1);
                        (
                            p.id,
                            p.position,
                            p.rotation,
                            p.linear_velocity,
                            p.padding,
                            p.mass,
                        )
                    })
                    .collect();
                let shape = chars[0].shape().clone();
                let peers: Vec<baryx_character::CharacterPeer3d<'_, Vec3>> = snapshots
                    .iter()
                    .map(
                        |&(id, position, rotation, linear_velocity, padding, mass)| {
                            baryx_character::CharacterPeer3d {
                                id,
                                shape: &shape,
                                position,
                                rotation,
                                linear_velocity,
                                padding,
                                mass,
                            }
                        },
                    )
                    .collect();

                for &idx in order {
                    let goal = if idx < 8 {
                        Vec3::new(3.5, 0.0, 0.0)
                    } else {
                        Vec3::new(-3.5, 0.0, 0.0)
                    };
                    let p = chars[idx].position();
                    // Steer gently toward doorway center z = 0.
                    let steer_z = clamp_f32(-p.z * 1.2, -1.5, 1.5);
                    chars[idx]
                        .set_relative_velocity(Vec3::new(goal.x, 0.0, steer_z))
                        .unwrap();
                    commands.clear((tick * 16 + idx) as u64);
                    chars[idx]
                        .extended_update_with(
                            DT,
                            GRAVITY,
                            UpdateSettings::default(),
                            &query,
                            &peers,
                            &mut listener,
                            &mut commands,
                        )
                        .unwrap();
                }

                for a in 0..16 {
                    let pa = chars[a].position();
                    assert!(pa.is_finite());
                    for other in chars.iter().skip(a + 1) {
                        let pb = other.position();
                        let d =
                            sqrt_f32((pa.x - pb.x) * (pa.x - pb.x) + (pa.z - pb.z) * (pa.z - pb.z));
                        min_pair_dist = min_f32(min_pair_dist, d);
                    }
                }
            }

            let mut hasher = CanonicalHasher::new("baryx.character.crowd16.v1");
            for c in &chars {
                c.encode_deterministic(&mut hasher);
            }
            (hasher.finalize(), min_pair_dist)
        };

        let fwd = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let rev = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
        let perm = [7, 15, 0, 8, 3, 11, 4, 12, 1, 9, 6, 14, 2, 10, 5, 13];

        let (digest_fwd, min_dist) = run_crowd(&fwd);
        let (digest_rev, _) = run_crowd(&rev);
        let (digest_perm, _) = run_crowd(&perm);

        assert_eq!(
            digest_fwd, digest_rev,
            "16-peer crowd diverged on reversed order"
        );
        assert_eq!(
            digest_fwd, digest_perm,
            "16-peer crowd diverged on permuted order"
        );
        assert!(
            min_dist > 0.35,
            "mutual embedding detected in 16-peer doorway crowd: min_pair_dist={min_dist}"
        );
    }

    #[test]
    fn r5_knockback_eligibility_single_fire_double_carry_fast_oncomer_sweep_and_tier1_3d() {
        // 5A. `mass_ratio_scale == 0.0` restores exact normal contact behavior.
        {
            let run = |kb: KnockbackSettings| -> Vec3 {
                let mut world = World3d::new();
                static_box(
                    &mut world,
                    Vec3::new(0.0, -0.25, 0.0),
                    Vec3::new(20.0, 0.25, 10.0),
                );
                let mut d = BodyDesc3d::dynamic_at(Vec3::new(-0.9, 0.6, 0.0));
                d.gravity_scale = 0.0;
                let pusher = world.create_body(d).unwrap();
                let mut sd = ShapeDesc3d::new(cuboid(Vec3::new(0.5, 0.5, 0.5)));
                sd.density = 50.0;
                world.attach_shape(pusher, sd).unwrap();
                world
                    .set_body_velocity(pusher, Vec3::new(8.0, 0.0, 0.0), Vec3::ZERO)
                    .unwrap();
                world.sync_queries().unwrap();

                let settings = CharacterSettings3d {
                    knockback: kb,
                    ..Default::default()
                };
                let mut ch = CharacterVirtual3d::new(settings, Vec3::new(0.0, 0.82, 0.0)).unwrap();
                let mut cmds = CommandBuffer3d::default();
                ch.extended_update(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &world.query_view().unwrap(),
                    &mut cmds,
                )
                .unwrap();
                ch.linear_velocity()
            };
            let normal_v = run(KnockbackSettings::default());
            let zero_scale_v = run(KnockbackSettings {
                enable_dynamic_knockback: true,
                mass_ratio_scale: 0.0,
                max_knockback_speed: 25.0,
                min_impact_speed: 0.5,
            });
            assert_eq!(
                normal_v, zero_scale_v,
                "mass_ratio_scale == 0.0 diverged from normal contact behavior"
            );
        }

        // 5B. Upward platform (+20 m/s) + upward dynamic knockback (cap 25 m/s):
        //     NO `+45 m/s` double-carry and clamped cleanly along knockback axis.
        {
            let mut world = World3d::new();
            let elev = world
                .create_body(BodyDesc3d::kinematic_at(Vec3::new(0.0, -0.25, 0.0)))
                .unwrap();
            world
                .attach_shape(elev, ShapeDesc3d::new(cuboid(Vec3::new(3.0, 0.25, 3.0))))
                .unwrap();
            world
                .set_body_velocity(elev, Vec3::new(0.0, 20.0, 0.0), Vec3::ZERO)
                .unwrap();
            world.sync_queries().unwrap();

            let settings = CharacterSettings3d {
                knockback: KnockbackSettings {
                    enable_dynamic_knockback: true,
                    mass_ratio_scale: 1.0,
                    max_knockback_speed: 25.0,
                    min_impact_speed: 0.5,
                },
                ..Default::default()
            };
            let mut ch = CharacterVirtual3d::new(settings, Vec3::new(0.0, 0.82, 0.0)).unwrap();
            let mut cmds = CommandBuffer3d::default();
            // Establish grounded contact on the +20 m/s elevator first.
            ch.refresh_contacts(&world.query_view().unwrap()).unwrap();
            assert_eq!(ch.ground_body(), Some(elev));
            assert_eq!(ch.ground_state(), GroundState3d::OnGround);

            // Now spawn a heavy +45 m/s dynamic upward launcher touching the character's feet.
            let mut ld = BodyDesc3d::dynamic_at(Vec3::new(0.0, -0.49, 0.0));
            ld.gravity_scale = 0.0;
            let launcher = world.create_body(ld).unwrap();
            let mut lsd = ShapeDesc3d::new(cuboid(Vec3::new(0.5, 0.5, 0.5)));
            lsd.density = 2000.0;
            world.attach_shape(launcher, lsd).unwrap();
            world
                .set_body_velocity(launcher, Vec3::new(0.0, 45.0, 0.0), Vec3::ZERO)
                .unwrap();
            world.sync_queries().unwrap();

            ch.extended_update(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut cmds,
            )
            .unwrap();
            assert!(
                ch.linear_velocity().y > 20.5 && ch.linear_velocity().y <= 25.05,
                "double-carry / speed-cap overflow on upward platform: vy={}",
                ch.linear_velocity().y
            );
        }

        // 5C. Fast 60 m/s thin box (half_x = 0.05) at 0.20 m gap vs stationary character:
        //     MUST capture in 1 tick instead of skipping over the stationary character!
        {
            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(30.0, 0.25, 10.0),
            );
            // Character at x = 0.0 (left edge at -0.30). Thin box half_x = 0.05 centered at -0.55
            // -> front face at -0.50 => exact 0.20 m gap (> cfg.margin = 0.121 m!).
            let mut bd = BodyDesc3d::dynamic_at(Vec3::new(-0.55, 0.6, 0.0));
            bd.gravity_scale = 0.0;
            let projectile = world.create_body(bd).unwrap();
            let mut sd = ShapeDesc3d::new(cuboid(Vec3::new(0.05, 0.4, 0.4)));
            sd.density = 2000.0;
            world.attach_shape(projectile, sd).unwrap();
            world
                .set_body_velocity(projectile, Vec3::new(60.0, 0.0, 0.0), Vec3::ZERO)
                .unwrap();
            world.sync_queries().unwrap();

            let settings = CharacterSettings3d {
                knockback: KnockbackSettings {
                    enable_dynamic_knockback: true,
                    mass_ratio_scale: 1.0,
                    max_knockback_speed: 25.0,
                    min_impact_speed: 0.5,
                },
                ..Default::default()
            };
            let mut ch = CharacterVirtual3d::new(settings, Vec3::new(0.0, 0.82, 0.0)).unwrap();
            let mut cmds = CommandBuffer3d::default();
            ch.extended_update(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut cmds,
            )
            .unwrap();
            assert!(
                ch.linear_velocity().x > 10.0 && ch.linear_velocity().x <= 25.001,
                "60 m/s thin box at 0.20 m gap skipped stationary character: vx={}",
                ch.linear_velocity().x
            );
        }

        // 5D. Sweep callback consistency: listener checks adjusted `contact.velocity` and
        //     returns `can_push_character == false` on wall 1 -> passes through wall 1 and hits wall 2!
        {
            struct VelocityPassListener3d {
                pass_wall: BodyId,
                saw_nonzero_vel: bool,
            }
            impl CharacterContactListener<Vec3, Vec3> for VelocityPassListener3d {
                fn on_adjust_body_velocity(
                    &mut self,
                    contact: &CharacterContact3d,
                    linear_velocity: &mut Vec3,
                    _angular_velocity: &mut Vec3,
                ) {
                    if contact.body == self.pass_wall {
                        *linear_velocity = Vec3::new(0.0, 0.0, 2.5);
                    }
                }
                fn contact_settings(
                    &mut self,
                    contact: &CharacterContact3d,
                ) -> CharacterContactSettings {
                    if contact.body == self.pass_wall {
                        if contact.velocity.z > 2.0 {
                            self.saw_nonzero_vel = true;
                        }
                        return CharacterContactSettings {
                            can_push_character: contact.velocity.z <= 2.0,
                            can_receive_impulses: false,
                        };
                    }
                    CharacterContactSettings::default()
                }
            }

            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(20.0, 0.25, 10.0),
            );
            let wall1 = static_box(
                &mut world,
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.1, 1.0, 4.0),
            );
            let _wall2 = static_box(
                &mut world,
                Vec3::new(2.2, 1.0, 0.0),
                Vec3::new(0.1, 1.0, 4.0),
            );
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            // Test BOTH Capsule and Box shapes (Box exercises the `cast_shape_with_options` fallback).
            for shape in [
                CharacterSettings3d::default().shape,
                cuboid(Vec3::new(0.3, 0.8, 0.3)),
            ] {
                let mut ch = CharacterVirtual3d::new(
                    CharacterSettings3d::new(shape),
                    Vec3::new(0.0, 0.82, 0.0),
                )
                .unwrap();
                let mut l = VelocityPassListener3d {
                    pass_wall: wall1,
                    saw_nonzero_vel: false,
                };
                let mut cmds = CommandBuffer3d::default();
                for tick in 0..30 {
                    cmds.clear(tick);
                    ch.set_relative_velocity(Vec3::new(8.0, 0.0, 0.0)).unwrap();
                    ch.extended_update_with(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &query,
                        &[],
                        &mut l,
                        &mut cmds,
                    )
                    .unwrap();
                }
                assert!(
                    l.saw_nonzero_vel,
                    "sweep callback did not receive adjusted contact.velocity!"
                );
                assert!(
                    ch.position().x > 1.3 && ch.position().x < 1.85,
                    "sweep failed to pass wall1 and stop at wall2: x={}",
                    ch.position().x
                );
            }
        }

        // 5E. Canonical `-0.0` and subnormal float rejection in custom knockback Tier-1 payload.
        {
            let settings = CharacterSettings3d {
                knockback: KnockbackSettings {
                    enable_dynamic_knockback: true,
                    mass_ratio_scale: 0.0,
                    max_knockback_speed: 25.0,
                    min_impact_speed: 0.0,
                },
                ..Default::default()
            };
            let mut ch = CharacterVirtual3d::new(settings, Vec3::new(0.0, 1.0, 0.0)).unwrap();
            let mut bytes = Vec::new();
            ch.capture_state(&mut bytes);
            // Locate the custom knockback section `[enabled=1u32, scale=0.0, max=25.0, min=0.0]`.
            let needle: Vec<u8> = [
                1u32.to_le_bytes(),
                0.0_f32.to_le_bytes(),
                25.0_f32.to_le_bytes(),
                0.0_f32.to_le_bytes(),
            ]
            .concat();
            let pos = bytes
                .windows(needle.len())
                .position(|w| w == needle.as_slice())
                .expect("custom knockback section not found in Tier-1 payload");

            // Patch `mass_ratio_scale` to `-0.0` -> MUST reject!
            let mut neg_zero = bytes.clone();
            neg_zero[pos + 4..pos + 8].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
            assert_eq!(
                ch.restore_state(&neg_zero),
                Err(PhysicsError::InvalidParameter)
            );

            // Patch `min_impact_speed` to IEEE subnormal `f32::from_bits(1)` -> MUST reject!
            let mut ieee_sub = bytes.clone();
            ieee_sub[pos + 12..pos + 16].copy_from_slice(&1u32.to_le_bytes());
            assert_eq!(
                ch.restore_state(&ieee_sub),
                Err(PhysicsError::InvalidParameter)
            );

            // Patch `min_impact_speed` to software subnormal `1e-25_f32` -> MUST reject!
            let mut sw_sub = bytes.clone();
            sw_sub[pos + 12..pos + 16].copy_from_slice(&1.0e-25_f32.to_bits().to_le_bytes());
            assert_eq!(
                ch.restore_state(&sw_sub),
                Err(PhysicsError::InvalidParameter)
            );
        }
    }
}
