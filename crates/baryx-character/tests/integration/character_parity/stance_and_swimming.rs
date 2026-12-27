#[cfg(feature = "2d")]
mod d2 {
    use super::super::d2::*;

    // -------------------------------------------------------------------------
    // 5. 2D Stance Clearance, Ledge Probe, Swimming & SIMD/Rollback Parity
    // -------------------------------------------------------------------------

    #[test]
    fn t6_stance_ledge_swimming_and_simd_rollback_2d() {
        // Stance clearance & ledge probe.
        let mut world = World2d::new();
        static_box(&mut world, Vec2::new(0.0, -0.25), Vec2::new(20.0, 0.25));
        static_box(&mut world, Vec2::new(-6.0, 1.5), Vec2::new(4.0, 0.25)); // deep tunnel
        static_box(&mut world, Vec2::new(-0.9, 1.5), Vec2::new(1.1, 0.25)); // lip ends at x = 0.20
        let open_ledge = static_box(&mut world, Vec2::new(4.0, 0.5), Vec2::new(1.0, 0.5)); // x in [3, 5], top y = 1.0
        let blocked_ledge = static_box(&mut world, Vec2::new(8.0, 0.5), Vec2::new(1.0, 0.5)); // x in [7, 9], top y = 1.0
        static_box(&mut world, Vec2::new(8.0, 2.15), Vec2::new(1.5, 0.25)); // low ceiling above ledge
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();

        let crouch = Shape2d::Capsule(Capsule2d {
            a: Vec2::new(0.0, -0.2),
            b: Vec2::new(0.0, 0.2),
            radius: 0.3,
        });
        let stand = Shape2d::Capsule(Capsule2d {
            a: Vec2::new(0.0, -0.5),
            b: Vec2::new(0.0, 0.5),
            radius: 0.3,
        });
        let mut player =
            CharacterVirtual2d::new(CharacterSettings2d::new(crouch), Vec2::new(-6.0, 0.52))
                .unwrap();
        let stand_id = player.register_shape(stand).unwrap();

        // Low tunnel rejects stand-up.
        assert_eq!(
            player
                .try_switch_shape_with_offset(stand_id, 0.6, 0.005, &query)
                .unwrap(),
            None
        );
        // Overhead lip succeeds via lateral clearance offset.
        player.set_position(Vec2::new(0.10, 0.52)).unwrap();
        let off = player
            .try_switch_shape_with_offset(stand_id, 0.6, 0.005, &query)
            .unwrap()
            .expect("2D offset stance swap failed");
        assert!(off.x > 0.2 && off.length() <= 0.601);
        assert_eq!(player.shape_id(), stand_id);

        // Open ledge probe succeeds.
        player.set_position(Vec2::new(2.55, 0.82)).unwrap();
        let hit = player
            .probe_ledge(Vec2::X, LedgeProbeSettings::default(), &query)
            .unwrap()
            .expect("2D open ledge hit");
        assert_eq!(hit.body, open_ledge);
        assert!(hit.clearance_ok);
        assert!(abs_f32(hit.ledge_point.y - 1.0) < 0.03);

        // Blocked ceiling ledge rejected by default, clearance_ok == false when unchecked.
        player.set_position(Vec2::new(6.55, 0.82)).unwrap();
        assert_eq!(
            player
                .probe_ledge(Vec2::X, LedgeProbeSettings::default(), &query)
                .unwrap(),
            None
        );
        let bhit = player
            .probe_ledge(
                Vec2::X,
                LedgeProbeSettings {
                    require_clearance: false,
                    ..Default::default()
                },
                &query,
            )
            .unwrap()
            .expect("2D blocked ledge geometry");
        assert_eq!(bhit.body, blocked_ledge);
        assert!(!bhit.clearance_ok);

        // 2D swimming / Archimedes buoyancy.
        let mut pool = World2d::new();
        static_box(&mut pool, Vec2::new(0.0, -5.25), Vec2::new(20.0, 0.25));
        pool.sync_queries().unwrap();
        let pool_q = pool.query_view().unwrap();
        let mut water = BuoyancySurface2d::try_new(Vec2::new(0.0, 2.0), Vec2::Y, 1000.0).unwrap();
        water.fluid_velocity = Vec2::new(1.5, 0.0);
        water.linear_drag = 0.5;
        let swim_cfg = SwimmingSettings {
            body_density: Some(550.0),
            linear_drag: 2.0,
            quadratic_drag: 0.8,
            ..Default::default()
        };
        let mut swimmer =
            CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.2)).unwrap();
        let mut cmds = baryx_2d::CommandBuffer2d::default();
        let mut last = swimmer.sample_swimming_state(&water, swim_cfg).unwrap();
        assert!(last.head_submerged);
        for _ in 0..300 {
            cmds.clear(0);
            last = swimmer
                .apply_buoyancy(DT, GRAVITY, &water, swim_cfg)
                .unwrap();
            swimmer
                .extended_update(DT, GRAVITY, UpdateSettings::default(), &pool_q, &mut cmds)
                .unwrap();
        }
        assert!(
            abs_f32(last.submerged_fraction - 0.55) < 0.02,
            "2D buoyancy equilibrium mismatch: {}",
            last.submerged_fraction
        );
        assert!(last.is_swimming && !last.head_submerged);
        assert!(abs_f32(swimmer.linear_velocity().x - 1.5) < 0.15);

        // 2D SIMD parity + participant rollback parity for new Wave 3 settings.
        let run_2d = |mode: SimdMode| -> [u8; 32] {
            let mut w = World2d::try_with_config(
                GRAVITY,
                SolverConfig {
                    simd_mode: mode,
                    ..Default::default()
                },
            )
            .unwrap();
            static_box(&mut w, Vec2::new(0.0, -0.25), Vec2::new(20.0, 0.25));
            let mut td = BodyDesc2d::dynamic_at(Vec2::new(-1.8, 0.6));
            td.gravity_scale = 0.0;
            let train = w.create_body(td).unwrap();
            let mut sd = ShapeDesc2d::new(rect(Vec2::new(0.5, 0.5)));
            sd.density = 1500.0;
            w.attach_shape(train, sd).unwrap();
            w.set_body_velocity(train, Vec2::new(15.0, 0.0), 0.0)
                .unwrap();
            w.sync_queries().unwrap();

            let mut c = CharacterVirtual2d::new(
                CharacterSettings2d {
                    enhanced_internal_edge_removal: true,
                    knockback: KnockbackSettings {
                        enable_dynamic_knockback: true,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                Vec2::new(0.0, 0.82),
            )
            .unwrap();
            let mut buf = baryx_2d::CommandBuffer2d::default();
            let mut snap = World2dSnapshot::default();
            let mut checkpoint = Vec::new();
            for tick in 0..20 {
                w.sync_queries().unwrap();
                buf.clear(0);
                c.extended_update(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &w.query_view().unwrap(),
                    &mut buf,
                )
                .unwrap();
                w.apply_batch_ordered(std::slice::from_mut(&mut buf))
                    .unwrap();
                w.step_with_scheduler(DT, &InlineScheduler).unwrap();
                if tick == 9 {
                    w.capture_snapshot(&mut snap);
                    c.capture_state(&mut checkpoint);
                }
            }
            let d1 = w.canonical_digest(DigestMode::ExactInternal).unwrap();
            w.restore_snapshot(&snap).unwrap();
            c.restore_state(&checkpoint).unwrap();
            assert!(c.enhanced_internal_edge_removal());
            assert!(c.knockback_settings().enable_dynamic_knockback);
            for _ in 10..20 {
                w.sync_queries().unwrap();
                buf.clear(0);
                c.extended_update(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &w.query_view().unwrap(),
                    &mut buf,
                )
                .unwrap();
                w.apply_batch_ordered(std::slice::from_mut(&mut buf))
                    .unwrap();
                w.step_with_scheduler(DT, &InlineScheduler).unwrap();
            }
            let d2 = w.canonical_digest(DigestMode::ExactInternal).unwrap();
            assert_eq!(d1, d2, "2D rollback diverged");
            let mut h = CanonicalHasher::new("baryx.character.2d.matrix");
            for word in d1.as_chunks::<4>().0 {
                h.push_u32(u32::from_le_bytes(*word));
            }
            c.encode_deterministic(&mut h);
            h.finalize()
        };

        let s = run_2d(SimdMode::Scalar4);
        assert_eq!(run_2d(SimdMode::Wide4), s);
        assert_eq!(run_2d(SimdMode::Auto), s);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(run_2d(SimdMode::Avx2), s);
    }

    #[test]
    fn r2_buoyancy_wading_grounded_dt_validation_and_offcenter_2d() {
        let mut world = World2d::new();
        static_box(&mut world, Vec2::new(0.0, -0.25), Vec2::new(10.0, 0.25));
        static_box(&mut world, Vec2::new(2.0, 0.10), Vec2::new(1.0, 0.10));
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();

        let shallow_water =
            BuoyancySurface2d::try_new(Vec2::new(0.0, 0.021), Vec2::Y, 1000.0).unwrap();
        let swim_cfg = SwimmingSettings {
            body_density: Some(600.0),
            ..Default::default()
        };
        let mut wader =
            CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.2, 0.82)).unwrap();
        // 2D `dt` validation matches 3D `(1e-8..=1e3)`.
        assert!(
            wader
                .apply_buoyancy(0.0, GRAVITY, &shallow_water, swim_cfg)
                .is_err()
        );
        assert!(
            wader
                .apply_buoyancy(1e-10, GRAVITY, &shallow_water, swim_cfg)
                .is_err()
        );
        assert!(
            wader
                .apply_buoyancy(1e4, GRAVITY, &shallow_water, swim_cfg)
                .is_err()
        );
        assert!(
            wader
                .apply_buoyancy(f32::NAN, GRAVITY, &shallow_water, swim_cfg)
                .is_err()
        );

        wader.refresh_contacts(&query).unwrap();
        let mut cmds = baryx_2d::CommandBuffer2d::default();
        let mut wet_ticks = 0usize;
        for tick in 0..45 {
            cmds.clear(0);
            wader.set_relative_velocity(Vec2::new(3.0, 0.0)).unwrap();
            let st = wader
                .apply_buoyancy(DT, GRAVITY, &shallow_water, swim_cfg)
                .unwrap();
            wader
                .extended_update(DT, GRAVITY, UpdateSettings::default(), &query, &mut cmds)
                .unwrap();
            if st.submerged_fraction > 0.0 {
                wet_ticks += 1;
                assert_eq!(
                    wader.ground_state(),
                    GroundState2d::OnGround,
                    "2D 1 mm wading detached OnGround at wet tick {tick}: pos={:?} vel={:?} sub={}",
                    wader.position(),
                    wader.linear_velocity(),
                    st.submerged_fraction
                );
            }
        }
        assert!(wet_ticks >= 8, "expected multiple submerged wading ticks");
        assert_eq!(wader.ground_state(), GroundState2d::OnGround);
        assert!(
            wader.position().x > 1.2 && wader.position().y > 0.98,
            "2D walk_stairs failed in 1 mm water: pos={:?}",
            wader.position()
        );

        // Moving kinematic platform carry in 1 mm shallow water (2D).
        {
            let mut mworld = World2d::new();
            let plat = mworld
                .create_body(BodyDesc2d::kinematic_at(Vec2::new(0.0, -0.25)))
                .unwrap();
            mworld
                .attach_shape(plat, ShapeDesc2d::new(rect(Vec2::new(3.0, 0.25))))
                .unwrap();
            mworld
                .set_body_velocity(plat, Vec2::new(3.0, 0.0), 0.0)
                .unwrap();
            mworld.sync_queries().unwrap();
            let mut rider =
                CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.82))
                    .unwrap();
            rider
                .refresh_contacts(&mworld.query_view().unwrap())
                .unwrap();
            assert_eq!(rider.ground_body(), Some(plat));
            let x0 = rider.position().x;
            for tick in 0..20 {
                mworld.sync_queries().unwrap();
                cmds.clear(0);
                rider.set_relative_velocity(Vec2::ZERO).unwrap();
                let st = rider
                    .apply_buoyancy(DT, GRAVITY, &shallow_water, swim_cfg)
                    .unwrap();
                assert!(st.submerged_fraction > 0.0);
                rider
                    .extended_update(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &mworld.query_view().unwrap(),
                        &mut cmds,
                    )
                    .unwrap();
                assert_eq!(
                    rider.ground_state(),
                    GroundState2d::OnGround,
                    "2D moving platform wading detached at tick {tick}"
                );
                mworld.step_with_scheduler(DT, &InlineScheduler).unwrap();
            }
            assert!(
                abs_f32((rider.position().x - x0) - 3.0 * (20.0 * DT)) < 0.05,
                "2D moving platform carry lost in 1 mm water: dx={}",
                rider.position().x - x0
            );
        }

        // Deep buoyant water lifts off cleanly.
        let deep_water = BuoyancySurface2d::try_new(Vec2::new(0.0, 3.0), Vec2::Y, 1000.0).unwrap();
        let mut floater =
            CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(-3.0, 0.82)).unwrap();
        floater.refresh_contacts(&query).unwrap();
        for _ in 0..15 {
            cmds.clear(0);
            floater
                .apply_buoyancy(DT, GRAVITY, &deep_water, swim_cfg)
                .unwrap();
            floater
                .extended_update(DT, GRAVITY, UpdateSettings::default(), &query, &mut cmds)
                .unwrap();
        }
        assert_eq!(floater.ground_state(), GroundState2d::InAir);
        assert!(floater.position().y > 0.95);

        // Off-center circle (1, 0) on tilted 2D water plane.
        let off_circle = Shape2d::Circle(Circle2d {
            center: Vec2::new(1.0, 0.0),
            radius: 0.5,
        });
        let c = CharacterVirtual2d::new(CharacterSettings2d::new(off_circle), Vec2::ZERO).unwrap();
        let tilted = BuoyancySurface2d::try_new(
            Vec2::new(0.5, 0.35),
            Vec2::new(1.0, 1.0).normalize_or_zero(),
            1000.0,
        )
        .unwrap();
        assert!(
            !c.sample_swimming_state(&tilted, SwimmingSettings::default())
                .unwrap()
                .head_submerged
        );

        #[cfg(feature = "f64-world")]
        {
            let huge = DVec2::new(0.0, 1.0e16);
            let sw =
                baryx_character::CharacterVirtual2dF64::new(CharacterSettings2d::default(), huge)
                    .unwrap();
            let surf = BuoyancySurface2dF64::try_new(huge, Vec2::Y, 1000.0).unwrap();
            assert!(
                !sw.sample_swimming_state(&surf, SwimmingSettings::default())
                    .unwrap()
                    .head_submerged,
                "2D f64 head submersion lost precision at y = 1e16!"
            );
        }
    }

    #[test]
    fn r6_stance_switch_and_ledge_probe_one_way_edge_cases_2d() {
        // 6A. Shifted-center circle (+1 m) cannot teleport across thin wall at x = 0.50.
        {
            let mut world = World2d::new();
            static_box(&mut world, Vec2::new(0.0, -0.25), Vec2::new(15.0, 0.25));
            static_box(&mut world, Vec2::new(0.50, 1.0), Vec2::new(0.05, 1.0));
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let c0 = Shape2d::Circle(Circle2d {
                center: Vec2::ZERO,
                radius: 0.3,
            });
            let c_shifted = Shape2d::Circle(Circle2d {
                center: Vec2::new(1.0, 0.0),
                radius: 0.3,
            });
            let mut ch =
                CharacterVirtual2d::new(CharacterSettings2d::new(c0), Vec2::new(0.0, 0.32))
                    .unwrap();
            let sid = ch.register_shape(c_shifted).unwrap();
            assert_eq!(
                ch.try_switch_shape_with_offset(sid, 0.2, 0.005, &query)
                    .unwrap(),
                None
            );
        }

        // 6B. 2D `probe_ledge`: thin high ceiling, exact max height, knife-edge rejection,
        //     and one-way / ignored_surface consistency in `probe_sphere`.
        {
            let mut world = World2d::new();
            static_box(&mut world, Vec2::new(0.0, -0.25), Vec2::new(25.0, 0.25));
            // Ledge at x in [1, 3], top y = 0.80 under thin ceiling y in [1.70, 1.75].
            let under_ceil = static_box(&mut world, Vec2::new(2.0, 0.40), Vec2::new(1.0, 0.40));
            static_box(&mut world, Vec2::new(1.5, 1.725), Vec2::new(2.5, 0.025));
            // 0.12 m knife ledge at x in [8.0, 8.12], top y = 0.90.
            static_box(&mut world, Vec2::new(8.06, 0.45), Vec2::new(0.06, 0.45));
            // One-way platform ledge top at x in [14.0, 16.0], y in [0.9, 1.0], with solid front wall.
            static_box(&mut world, Vec2::new(14.05, 0.45), Vec2::new(0.05, 0.45));
            let ow_top_body = world
                .create_body(BodyDesc2d::static_at(Vec2::new(15.0, 0.95)))
                .unwrap();
            let ow_top_shape = world
                .attach_shape(ow_top_body, ShapeDesc2d::new(rect(Vec2::new(1.0, 0.05))))
                .unwrap();
            // Overhead one-way platform above the character at x in [12, 16], y in [1.65, 1.75]:
            // upward ceiling probe must pass through it from underneath!
            let ow_ceil_body = world
                .create_body(BodyDesc2d::static_at(Vec2::new(14.0, 1.70)))
                .unwrap();
            let ow_ceil_shape = world
                .attach_shape(ow_ceil_body, ShapeDesc2d::new(rect(Vec2::new(2.0, 0.05))))
                .unwrap();
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            // Thin high ceiling at y = 1.70 does not hide reachable ledge at y = 0.80.
            let short = Shape2d::Capsule(Capsule2d {
                a: Vec2::new(0.0, -0.15),
                b: Vec2::new(0.0, 0.15),
                radius: 0.25,
            });
            let mut short_ch =
                CharacterVirtual2d::new(CharacterSettings2d::new(short), Vec2::new(0.55, 0.42))
                    .unwrap();
            let hit = short_ch
                .probe_ledge(Vec2::X, LedgeProbeSettings::default(), &query)
                .unwrap()
                .expect("2D thin ceiling blocked reachable ledge at y=0.80!");
            assert_eq!(hit.body, under_ceil);
            assert!(hit.clearance_ok);

            // 0.12 m knife ledge rejected for 0.40 m-radius character.
            let wide = Shape2d::Capsule(Capsule2d {
                a: Vec2::new(0.0, -0.4),
                b: Vec2::new(0.0, 0.4),
                radius: 0.4,
            });
            let mut wide_ch =
                CharacterVirtual2d::new(CharacterSettings2d::new(wide), Vec2::new(7.45, 0.82))
                    .unwrap();
            assert_eq!(
                wide_ch
                    .probe_ledge(
                        Vec2::X,
                        LedgeProbeSettings {
                            top_inset: 0.05,
                            ..Default::default()
                        },
                        &query
                    )
                    .unwrap(),
                None
            );

            // One-way ledge top + overhead one-way platform:
            // When `ow_ceil_shape` is registered as one-way, upward ceiling probe ignores it,
            // and downward probe lands on `ow_top_shape`. When `ow_top_shape` is dropped through
            // (`ignored_surface`), `probe_ledge` skips `ow_top_shape` consistently!
            let mut ow = OneWaySurfaces2d::default();
            ow.insert(
                ow_top_shape,
                OneWaySurface2d {
                    normal: Vec2::Y,
                    tolerance: 0.05,
                },
                Rot2::IDENTITY,
            )
            .unwrap();
            ow.insert(
                ow_ceil_shape,
                OneWaySurface2d {
                    normal: Vec2::Y,
                    tolerance: 0.05,
                },
                Rot2::IDENTITY,
            )
            .unwrap();
            let mut ow_ch =
                CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(13.55, 0.82))
                    .unwrap()
                    .with_one_way_surfaces(ow);
            let ow_hit = ow_ch
                .probe_ledge(
                    Vec2::X,
                    LedgeProbeSettings {
                        max_ledge_height: 1.5,
                        ..Default::default()
                    },
                    &query,
                )
                .unwrap()
                .expect("2D probe_ledge failed on valid one-way ledge top!");
            assert_eq!(ow_hit.body, ow_top_body);

            // Stand on `ow_top_body`, trigger `request_drop_through`, verify ignored surface
            // is recorded cleanly, and verify a downward-facing one-way surface (`normal = -Y`)
            // is rejected by 2D `probe_down` / `probe_sphere`.
            ow_ch.set_position(Vec2::new(15.0, 1.82)).unwrap();
            ow_ch.refresh_contacts(&query).unwrap();
            assert_eq!(ow_ch.ground_body(), Some(ow_top_body));
            assert!(ow_ch.request_drop_through());
            let mut inv_ow = OneWaySurfaces2d::default();
            inv_ow
                .insert(
                    ow_top_shape,
                    OneWaySurface2d {
                        normal: -Vec2::Y,
                        tolerance: 0.05,
                    },
                    Rot2::IDENTITY,
                )
                .unwrap();
            inv_ow
                .insert(
                    ow_ceil_shape,
                    OneWaySurface2d {
                        normal: Vec2::Y,
                        tolerance: 0.05,
                    },
                    Rot2::IDENTITY,
                )
                .unwrap();
            let mut inv_ch =
                CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(13.55, 0.82))
                    .unwrap()
                    .with_one_way_surfaces(inv_ow);
            assert_eq!(
                inv_ch
                    .probe_ledge(
                        Vec2::X,
                        LedgeProbeSettings {
                            max_ledge_height: 1.5,
                            ..Default::default()
                        },
                        &query,
                    )
                    .unwrap(),
                None,
                "2D probe_down ignored one-way surface direction rule!"
            );
        }
    }
}

#[cfg(feature = "3d")]
mod d3 {
    use super::super::d3::*;

    // -------------------------------------------------------------------------
    // 6. Stance Clearance, Ledge Probe & Swimming (3D)
    // -------------------------------------------------------------------------

    #[test]
    fn t6_stance_clearance_ledge_probe_and_swimming_3d() {
        // 6A. Multi-stance clearance transition (`try_switch_shape_with_offset`).
        {
            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(20.0, 0.25, 20.0),
            );
            // Low tunnel roof spanning x in [-10, -2] at y in [1.25, 1.75] (height 1.25 m).
            static_box(
                &mut world,
                Vec3::new(-6.0, 1.5, 0.0),
                Vec3::new(4.0, 0.25, 4.0),
            );
            // Overhead lip ending at x = 0.20 (spanning x in [-2.0, 0.20], y in [1.25, 1.75]).
            static_box(
                &mut world,
                Vec3::new(-0.9, 1.5, 0.0),
                Vec3::new(1.1, 0.25, 4.0),
            );
            // Thin wall at x = 5.20 blocking escape from ceiling lip at x in [3.0, 5.20].
            static_box(
                &mut world,
                Vec3::new(4.1, 1.5, 0.0),
                Vec3::new(1.1, 0.25, 4.0),
            );
            static_box(
                &mut world,
                Vec3::new(5.25, 0.75, 0.0),
                Vec3::new(0.05, 0.75, 4.0),
            );
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let crouch_shape = Shape3d::Capsule(Capsule3d {
                a: Vec3::new(0.0, -0.2, 0.0),
                b: Vec3::new(0.0, 0.2, 0.0),
                radius: 0.3,
            }); // total height 1.0 m
            let stand_shape = Shape3d::Capsule(Capsule3d {
                a: Vec3::new(0.0, -0.5, 0.0),
                b: Vec3::new(0.0, 0.5, 0.0),
                radius: 0.3,
            }); // total height 1.6 m

            let mut settings = CharacterSettings3d::new(crouch_shape);
            settings.character_padding = 0.02;
            let mut player = CharacterVirtual3d::new(settings, Vec3::new(-6.0, 0.52, 0.0)).unwrap();
            let stand_id = player.register_shape(stand_shape).unwrap();
            let crouch_id = player.shape_id();

            // Inside deep low tunnel: rejected cleanly with zero state mutation.
            let before = player.position();
            assert_eq!(
                player
                    .try_switch_shape_with_offset(stand_id, 0.6, 0.005, &query)
                    .unwrap(),
                None
            );
            assert_eq!(player.shape_id(), crouch_id);
            assert_eq!(player.position(), before);

            // Near overhead lip (lip ends at x = 0.20, capsule center at x = 0.10):
            // Centered stand-up fails, offset search steps out to +X and succeeds!
            player.set_position(Vec3::new(0.10, 0.52, 0.0)).unwrap();
            assert!(!player.set_shape(stand_id, &query).unwrap());
            let offset = player
                .try_switch_shape_with_offset(stand_id, 0.6, 0.005, &query)
                .unwrap()
                .expect("expected offset stance transition past overhead lip");
            assert!(
                offset.x > 0.2 && offset.length() <= 0.601,
                "offset={offset:?}"
            );
            assert_eq!(player.shape_id(), stand_id);

            // Behind a thin wall (x = 5.20): must NOT tunnel through wall to stand up!
            let mut walled = CharacterVirtual3d::new(
                CharacterSettings3d::new(Shape3d::Capsule(Capsule3d {
                    a: Vec3::new(0.0, -0.2, 0.0),
                    b: Vec3::new(0.0, 0.2, 0.0),
                    radius: 0.3,
                })),
                Vec3::new(4.85, 0.52, 0.0),
            )
            .unwrap();
            let stand_id2 = walled
                .register_shape(Shape3d::Capsule(Capsule3d {
                    a: Vec3::new(0.0, -0.5, 0.0),
                    b: Vec3::new(0.0, 0.5, 0.0),
                    radius: 0.3,
                }))
                .unwrap();
            assert_eq!(
                walled
                    .try_switch_shape_with_offset(stand_id2, 0.6, 0.005, &query)
                    .unwrap(),
                None
            );
            assert!(walled.position().x < 5.0);
        }

        // 6B. Ledge / mantle probe (`probe_ledge`).
        {
            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(10.0, 0.25, 10.0),
            );
            // Open climbable ledge: front wall at x = 1.0, top at y = 1.0.
            let open_ledge = static_box(
                &mut world,
                Vec3::new(2.0, 0.5, 0.0),
                Vec3::new(1.0, 0.5, 2.0),
            );
            // Blocked-ceiling ledge on -X side: front wall at x = -1.0, top at y = 1.0,
            // with low overhang ceiling at y in [1.9, 2.4] (only 0.9 m headroom for 1.6 m capsule).
            let blocked_ledge = static_box(
                &mut world,
                Vec3::new(-2.0, 0.5, 0.0),
                Vec3::new(1.0, 0.5, 2.0),
            );
            static_box(
                &mut world,
                Vec3::new(-2.0, 2.15, 0.0),
                Vec3::new(1.5, 0.25, 2.5),
            );
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let mut player =
                CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.55, 0.82, 0.0))
                    .unwrap();
            let hit = player
                .probe_ledge(Vec3::X, LedgeProbeSettings::default(), &query)
                .unwrap()
                .expect("expected climbable open ledge hit");
            assert_eq!(hit.body, open_ledge);
            assert!(hit.clearance_ok);
            assert!(
                abs_f32(hit.ledge_point.y - 1.0) < 0.03,
                "ledge_point={:?}",
                hit.ledge_point
            );
            assert!(hit.ledge_normal.y > 0.99);
            assert!(hit.wall_normal.x < -0.99);
            assert!(
                hit.stand_position.x > 1.2 && hit.stand_position.y > 1.75,
                "stand_position={:?}",
                hit.stand_position
            );

            // Blocked ceiling on -X ledge: rejected by default (`require_clearance = true`),
            // and reports `clearance_ok = false` when `require_clearance = false`.
            player.set_position(Vec3::new(-0.55, 0.82, 0.0)).unwrap();
            assert_eq!(
                player
                    .probe_ledge(-Vec3::X, LedgeProbeSettings::default(), &query)
                    .unwrap(),
                None
            );
            let blocked_hit = player
                .probe_ledge(
                    -Vec3::X,
                    LedgeProbeSettings {
                        require_clearance: false,
                        ..Default::default()
                    },
                    &query,
                )
                .unwrap()
                .expect("expected ledge geometry with clearance_ok = false");
            assert_eq!(blocked_hit.body, blocked_ledge);
            assert!(!blocked_hit.clearance_ok);
        }

        // 6C. Swimming / Archimedes buoyancy (`apply_buoyancy` + `sample_swimming_state`).
        {
            let mut world = World3d::new();
            // Deep pool floor at y = -5.0.
            static_box(
                &mut world,
                Vec3::new(0.0, -5.25, 0.0),
                Vec3::new(30.0, 0.25, 30.0),
            );
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let mut surface =
                BuoyancySurface3d::try_new(Vec3::new(0.0, 2.0, 0.0), Vec3::Y, 1000.0).unwrap();
            surface.fluid_velocity = Vec3::new(1.5, 0.0, 0.0);
            surface.linear_drag = 0.5;

            let swim_cfg = SwimmingSettings {
                swim_submersion_threshold: 0.45,
                head_height_fraction: 0.85,
                linear_drag: 2.0,
                quadratic_drag: 0.8,
                buoyancy_scale: 1.0,
                body_density: Some(600.0), // Exact Archimedes equilibrium: 600 / 1000 = 0.60!
            };

            // Drop character deep underwater so head is initially submerged and buoyancy lifts it.
            let mut swimmer =
                CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.2, 0.0))
                    .unwrap();
            let initial = swimmer.sample_swimming_state(&surface, swim_cfg).unwrap();
            assert!(initial.submerged_fraction > 0.99);
            assert!(initial.is_swimming);
            assert!(initial.head_submerged);
            assert_eq!(initial.fluid_velocity, surface.fluid_velocity);

            let mut commands = CommandBuffer3d::default();
            let mut last = initial;
            for tick in 0..420 {
                commands.clear(tick);
                last = swimmer
                    .apply_buoyancy(DT, GRAVITY, &surface, swim_cfg)
                    .unwrap();
                swimmer
                    .extended_update(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &query,
                        &mut commands,
                    )
                    .unwrap();
            }
            assert!(
                abs_f32(last.submerged_fraction - 0.60) < 0.02,
                "3D buoyancy did not reach Archimedes equilibrium 0.60: got {}",
                last.submerged_fraction
            );
            assert!(last.is_swimming);
            assert!(
                !last.head_submerged,
                "head should clear surface at 60% submersion"
            );
            assert!(
                abs_f32(swimmer.linear_velocity().x - 1.5) < 0.15,
                "fluid current drift mismatch: vx={}",
                swimmer.linear_velocity().x
            );
            assert!(
                abs_f32(swimmer.linear_velocity().y) < 0.05,
                "vertical velocity not settled at equilibrium: vy={}",
                swimmer.linear_velocity().y
            );
        }
    }

    #[test]
    fn r2_buoyancy_wading_grounded_head_f64_and_offcenter_sphere_3d() {
        // 2A. Wading in 1 mm of water keeps OnGround, walk_stairs, stick_to_floor, and moving
        //     platform carry intact, while deep buoyant water lifts off cleanly.
        {
            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(10.0, 0.25, 5.0),
            );
            // 0.20 m stair step at x in [1.0, 3.0].
            static_box(
                &mut world,
                Vec3::new(2.0, 0.10, 0.0),
                Vec3::new(1.0, 0.10, 5.0),
            );
            // Moving kinematic platform at z = 6.0 moving +X at 3.0 m/s.
            let plat = world
                .create_body(BodyDesc3d::kinematic_at(Vec3::new(0.0, -0.25, 6.0)))
                .unwrap();
            world
                .attach_shape(plat, ShapeDesc3d::new(cuboid(Vec3::new(3.0, 0.25, 2.0))))
                .unwrap();
            world
                .set_body_velocity(plat, Vec3::new(3.0, 0.0, 0.0), Vec3::ZERO)
                .unwrap();
            world.sync_queries().unwrap();

            // 1 mm puddle above resting feet (feet at y = 0.02, water surface at y = 0.021).
            let shallow_water =
                BuoyancySurface3d::try_new(Vec3::new(0.0, 0.021, 0.0), Vec3::Y, 1000.0).unwrap();
            let swim_cfg = SwimmingSettings {
                body_density: Some(600.0),
                ..Default::default()
            };
            let mut wader =
                CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.2, 0.82, 0.0))
                    .unwrap();
            let mut cmds = CommandBuffer3d::default();
            wader
                .refresh_contacts(&world.query_view().unwrap())
                .unwrap();
            assert_eq!(wader.ground_state(), GroundState3d::OnGround);

            // Walk across shallow 1 mm puddle AND climb the 0.20 m stair step.
            for tick in 0..45 {
                cmds.clear(tick);
                wader
                    .set_relative_velocity(Vec3::new(3.0, 0.0, 0.0))
                    .unwrap();
                let st = wader
                    .apply_buoyancy(DT, GRAVITY, &shallow_water, swim_cfg)
                    .unwrap();
                if wader.position().y < 0.85 {
                    assert!(st.submerged_fraction > 0.0);
                }
                wader
                    .extended_update(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &world.query_view().unwrap(),
                        &mut cmds,
                    )
                    .unwrap();
                assert_eq!(
                    wader.ground_state(),
                    GroundState3d::OnGround,
                    "1 mm wading detached OnGround at tick {tick}, pos={:?}",
                    wader.position()
                );
            }
            assert!(
                wader.position().x > 1.2 && wader.position().y > 0.98,
                "walk_stairs failed while wading in 1 mm water: pos={:?}",
                wader.position()
            );

            // Moving platform carry in 1 mm shallow water.
            let mut rider =
                CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.82, 6.0))
                    .unwrap();
            rider
                .refresh_contacts(&world.query_view().unwrap())
                .unwrap();
            assert_eq!(rider.ground_body(), Some(plat));
            let x0 = rider.position().x;
            for tick in 0..20 {
                world.sync_queries().unwrap();
                cmds.clear(100 + tick);
                rider.set_relative_velocity(Vec3::ZERO).unwrap();
                let st = rider
                    .apply_buoyancy(DT, GRAVITY, &shallow_water, swim_cfg)
                    .unwrap();
                assert!(st.submerged_fraction > 0.0);
                rider
                    .extended_update(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &world.query_view().unwrap(),
                        &mut cmds,
                    )
                    .unwrap();
                assert_eq!(rider.ground_state(), GroundState3d::OnGround);
                world.step(DT).unwrap();
            }
            assert!(
                abs_f32((rider.position().x - x0) - 3.0 * (20.0 * DT)) < 0.05,
                "moving platform carry lost in 1 mm water: dx={}",
                rider.position().x - x0
            );

            // Deep buoyant water (a_buoy > g) MUST detach OnGround and lift off cleanly.
            let deep_water =
                BuoyancySurface3d::try_new(Vec3::new(0.0, 3.0, 0.0), Vec3::Y, 1000.0).unwrap();
            let mut floater =
                CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-4.0, 0.82, 0.0))
                    .unwrap();
            floater
                .refresh_contacts(&world.query_view().unwrap())
                .unwrap();
            assert_eq!(floater.ground_state(), GroundState3d::OnGround);
            for tick in 0..15 {
                cmds.clear(200 + tick);
                floater
                    .apply_buoyancy(DT, GRAVITY, &deep_water, swim_cfg)
                    .unwrap();
                floater
                    .extended_update(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &world.query_view().unwrap(),
                        &mut cmds,
                    )
                    .unwrap();
            }
            assert_eq!(floater.ground_state(), GroundState3d::InAir);
            assert!(
                floater.position().y > 0.95,
                "deep buoyant water failed to lift grounded character: y={}",
                floater.position().y
            );
        }

        // 2B. Off-center sphere (1, 0, 0) on a tilted water plane reports true head submersion.
        {
            let off_sphere = Shape3d::Sphere(Sphere3d {
                center: Vec3::new(1.0, 0.0, 0.0),
                radius: 0.5,
            });
            let c =
                CharacterVirtual3d::new(CharacterSettings3d::new(off_sphere), Vec3::ZERO).unwrap();
            let tilted_n = Vec3::new(1.0, 1.0, 0.0).normalize_or_zero();
            // Plane passing through (0.5, 0.35, 0): origin (0, 0.35, 0) is underwater,
            // while true head point (1.0, 0.35, 0) is strictly above water!
            let surf =
                BuoyancySurface3d::try_new(Vec3::new(0.5, 0.35, 0.0), tilted_n, 1000.0).unwrap();
            let st = c
                .sample_swimming_state(&surf, SwimmingSettings::default())
                .unwrap();
            assert!(
                !st.head_submerged,
                "off-center sphere head sampled at origin instead of sphere center!"
            );
            // Flip plane normal to (-1, 1, 0): now true head point (1.0, 0.35, 0) IS submerged!
            let flipped = BuoyancySurface3d::try_new(
                Vec3::new(0.5, 0.35, 0.0),
                Vec3::new(-1.0, 1.0, 0.0).normalize_or_zero(),
                1000.0,
            )
            .unwrap();
            let st2 = c
                .sample_swimming_state(&flipped, SwimmingSettings::default())
                .unwrap();
            assert!(
                st2.head_submerged,
                "off-center sphere head failed to report submerged on flipped tilted plane!"
            );
        }

        // 2C. f64 head submersion at 1e16 (fixes `1e16 + 0.5 - 1e16 == 0.0`).
        #[cfg(feature = "f64-world")]
        {
            let huge = DVec3::new(0.0, 1.0e16, 0.0);
            let swimmer =
                baryx_character::CharacterVirtual3dF64::new(CharacterSettings3d::default(), huge)
                    .unwrap();
            let surf = BuoyancySurface3dF64::try_new(huge, Vec3::Y, 1000.0).unwrap();
            let st = swimmer
                .sample_swimming_state(&surf, SwimmingSettings::default())
                .unwrap();
            assert!(
                !st.head_submerged,
                "f64 head submersion lost precision at y = 1e16!"
            );
        }
    }

    #[test]
    fn r6_stance_switch_shifted_center_long_offset_and_ledge_probe_edge_cases_3d() {
        // 6A. Shifted local center (+1 m) CANNOT teleport across thin wall at x = 0.50!
        {
            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(15.0, 0.25, 10.0),
            );
            // Thin wall at x = 0.50 (x in [0.45, 0.55]).
            static_box(
                &mut world,
                Vec3::new(0.50, 1.0, 0.0),
                Vec3::new(0.05, 1.0, 4.0),
            );
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let s0 = Shape3d::Sphere(Sphere3d {
                center: Vec3::ZERO,
                radius: 0.3,
            });
            let s_shifted = Shape3d::Sphere(Sphere3d {
                center: Vec3::new(1.0, 0.0, 0.0),
                radius: 0.3,
            });
            let mut ch =
                CharacterVirtual3d::new(CharacterSettings3d::new(s0), Vec3::new(0.0, 0.32, 0.0))
                    .unwrap();
            let shifted_id = ch.register_shape(s_shifted).unwrap();
            assert_eq!(
                ch.try_switch_shape_with_offset(shifted_id, 0.2, 0.005, &query)
                    .unwrap(),
                None,
                "shifted-center shape teleported across thin wall!"
            );

            // Long `max_offset` (25 m) against a thin wall at the far edge must use world-meter
            // `cfg.tolerance`, NOT 0.001 * 25 m = 2.5 cm clip.
            let mut long_world = World3d::new();
            static_box(
                &mut long_world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(40.0, 0.25, 10.0),
            );
            // Low roof covering x in [-30, 30] except past x = 25.0, WITH a 1 cm thin wall at x = 24.985!
            static_box(
                &mut long_world,
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::new(24.98, 0.25, 4.0),
            );
            static_box(
                &mut long_world,
                Vec3::new(24.99, 0.75, 0.0),
                Vec3::new(0.005, 0.75, 4.0),
            );
            // Also block -X, +Z, -Z with walls right around origin so only +X 25 m offset could escape.
            static_box(
                &mut long_world,
                Vec3::new(-1.0, 0.75, 0.0),
                Vec3::new(0.1, 0.75, 4.0),
            );
            static_box(
                &mut long_world,
                Vec3::new(12.0, 0.75, 1.0),
                Vec3::new(15.0, 0.75, 0.1),
            );
            static_box(
                &mut long_world,
                Vec3::new(12.0, 0.75, -1.0),
                Vec3::new(15.0, 0.75, 0.1),
            );
            long_world.sync_queries().unwrap();
            let lq = long_world.query_view().unwrap();
            let crouch = Shape3d::Capsule(Capsule3d {
                a: Vec3::new(0.0, -0.2, 0.0),
                b: Vec3::new(0.0, 0.2, 0.0),
                radius: 0.3,
            });
            let stand = Shape3d::Capsule(Capsule3d {
                a: Vec3::new(0.0, -0.5, 0.0),
                b: Vec3::new(0.0, 0.5, 0.0),
                radius: 0.3,
            });
            let mut lch = CharacterVirtual3d::new(
                CharacterSettings3d::new(crouch),
                Vec3::new(0.0, 0.52, 0.0),
            )
            .unwrap();
            let sid = lch.register_shape(stand).unwrap();
            assert_eq!(
                lch.try_switch_shape_with_offset(sid, 25.0, 0.005, &lq)
                    .unwrap(),
                None,
                "long max_offset clipped through 1 cm thin wall!"
            );
        }

        // 6B. `probe_ledge`: thin high ceiling at y = 1.7 above reachable ledge at y = 0.8,
        //     exact `max_ledge_height`, horizontal `shape_offset`, knife-edge rejection, and uphill ledge!
        {
            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(20.0, 0.25, 20.0),
            );
            // Reachable ledge at x in [1.0, 3.0], top at y = 0.80, with thin ceiling at y in [1.70, 1.75].
            let under_ceil_ledge = static_box(
                &mut world,
                Vec3::new(2.0, 0.40, 0.0),
                Vec3::new(1.0, 0.40, 2.0),
            );
            static_box(
                &mut world,
                Vec3::new(1.5, 1.725, 0.0),
                Vec3::new(2.5, 0.025, 2.0),
            );
            // Ledge at EXACT `max_ledge_height` = 1.50 (feet at y = 0.02 -> top at y = 1.52) at z = 6.0.
            let exact_max_ledge = static_box(
                &mut world,
                Vec3::new(2.0, 0.76, 6.0),
                Vec3::new(1.0, 0.76, 1.5),
            );
            // 0.12 m-wide knife ledge at z = -6.0 (x in [1.0, 1.12], top at y = 0.90).
            static_box(
                &mut world,
                Vec3::new(1.06, 0.45, -6.0),
                Vec3::new(0.06, 0.45, 1.5),
            );
            // Uphill 25-deg sloped ledge at z = 12.0: vertical front wall at x = 1.0 up to y = 0.80,
            // with 25-deg sloped ramp top rising from (1.0, 0.80) toward +X.
            static_box(
                &mut world,
                Vec3::new(1.05, 0.40, 12.0),
                Vec3::new(0.05, 0.40, 1.5),
            );
            let slope = 25.0_f32.to_radians();
            let dir_s = Vec3::new(cos(slope), sin(slope), 0.0);
            let norm_s = Vec3::new(-sin(slope), cos(slope), 0.0);
            let ramp_center = Vec3::new(1.0, 0.80, 12.0) + dir_s * 1.2 - norm_s * 0.1;
            let uphill_ledge = static_box_rot(
                &mut world,
                ramp_center,
                Quat::from_axis_angle(Vec3::Z, slope),
                Vec3::new(1.2, 0.1, 1.5),
            );
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            // Short character (height 0.8 m: bottom = -0.4, top = +0.4) standing at y = 0.42 (feet 0.02, top 0.82).
            // Ledge top at 0.80 => standing top = 1.62 < ceiling 1.70 (reachable!).
            let short_shape = Shape3d::Capsule(Capsule3d {
                a: Vec3::new(0.0, -0.15, 0.0),
                b: Vec3::new(0.0, 0.15, 0.0),
                radius: 0.25,
            });
            let mut short_ch = CharacterVirtual3d::new(
                CharacterSettings3d::new(short_shape),
                Vec3::new(0.55, 0.42, 0.0),
            )
            .unwrap();
            let ceil_hit = short_ch
                .probe_ledge(Vec3::X, LedgeProbeSettings::default(), &query)
                .unwrap()
                .expect("thin ceiling at y=1.7 blocked reachable ledge at y=0.8!");
            assert_eq!(ceil_hit.body, under_ceil_ledge);
            assert!(ceil_hit.clearance_ok);
            assert!(abs_f32(ceil_hit.ledge_point.y - 0.80) < 0.03);

            // Exact `max_ledge_height = 1.50` (feet at 0.02 -> ledge at 1.52 => height == 1.50).
            let mut ch =
                CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.55, 0.82, 6.0))
                    .unwrap();
            let exact_hit = ch
                .probe_ledge(
                    Vec3::X,
                    LedgeProbeSettings {
                        max_ledge_height: 1.50,
                        ..Default::default()
                    },
                    &query,
                )
                .unwrap()
                .expect("ledge at exact max_ledge_height was skipped!");
            assert_eq!(exact_hit.body, exact_max_ledge);
            assert!(exact_hit.clearance_ok);

            // Horizontal `cfg.shape_offset = (+0.5, 0, 0)`: character origin at x = 0.05 puts
            // collision shape at x = 0.55 (same distance from wall x = 1.0!).
            // `stand_position.x + shape_offset.x` MUST land at `1.0 + stand_inset` (~1.32), NOT ~1.82!
            let off_settings = CharacterSettings3d {
                shape_offset: Vec3::new(0.5, 0.0, 0.0),
                ..Default::default()
            };
            let mut off_ch =
                CharacterVirtual3d::new(off_settings, Vec3::new(0.05, 0.82, 6.0)).unwrap();
            let off_hit = off_ch
                .probe_ledge(
                    Vec3::X,
                    LedgeProbeSettings {
                        max_ledge_height: 1.50,
                        ..Default::default()
                    },
                    &query,
                )
                .unwrap()
                .expect("probe_ledge failed with horizontal shape_offset!");
            assert!(off_hit.clearance_ok);
            let shape_land_x = off_hit.stand_position.x + 0.5;
            assert!(
                abs_f32(shape_land_x - 1.32) < 0.05,
                "horizontal shape_offset double-shifted stand_position: stand_x={}, shape_land_x={shape_land_x}",
                off_hit.stand_position.x
            );

            // 0.12 m-wide knife ledge for 0.40 m-radius character MUST be rejected!
            let wide_shape = Shape3d::Capsule(Capsule3d {
                a: Vec3::new(0.0, -0.4, 0.0),
                b: Vec3::new(0.0, 0.4, 0.0),
                radius: 0.4,
            });
            let mut wide_ch = CharacterVirtual3d::new(
                CharacterSettings3d::new(wide_shape),
                Vec3::new(0.45, 0.82, -6.0),
            )
            .unwrap();
            assert_eq!(
                wide_ch
                    .probe_ledge(
                        Vec3::X,
                        LedgeProbeSettings {
                            top_inset: 0.05,
                            ..Default::default()
                        },
                        &query
                    )
                    .unwrap(),
                None,
                "0.12 m knife ledge was falsely accepted for 0.4 m-radius character!"
            );

            // Uphill 25-deg sloped ledge: MUST succeed with `clearance_ok == true` and elevated `stand_position.y`.
            let mut up_ch = CharacterVirtual3d::new(
                CharacterSettings3d::default(),
                Vec3::new(0.55, 0.82, 12.0),
            )
            .unwrap();
            let up_hit = up_ch
                .probe_ledge(
                    Vec3::X,
                    LedgeProbeSettings {
                        top_inset: 0.05,
                        ..Default::default()
                    },
                    &query,
                )
                .unwrap()
                .expect("uphill 25-deg sloped ledge was rejected!");
            assert_eq!(up_hit.body, uphill_ledge);
            assert!(up_hit.clearance_ok);
            // At stand_x = 1.32, ramp surface is y = 0.80 + 0.32 * tan(25 deg) = 0.949;
            // capsule center y >= 0.949 + 0.80 = 1.749.
            assert!(
                up_hit.stand_position.y > 1.74,
                "uphill sloped ledge stand_position.y too low: {:?}",
                up_hit.stand_position
            );
        }
    }
}
