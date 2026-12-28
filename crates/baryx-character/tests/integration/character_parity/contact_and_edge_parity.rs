#[cfg(feature = "2d")]
mod d2 {
    use super::super::d2::*;

    // -------------------------------------------------------------------------
    // 1. 2D Conveyor + Top-Down Turntable (`on_adjust_body_velocity`)
    // -------------------------------------------------------------------------

    struct BeltListener2d {
        belt: BodyId,
        vel: Vec2,
        omega: f32,
    }

    impl CharacterContactListener<Vec2, Vec2> for BeltListener2d {
        fn on_adjust_body_velocity(
            &mut self,
            contact: &CharacterContact2d,
            linear_velocity: &mut Vec2,
            angular_velocity: &mut f32,
        ) {
            if contact.body == self.belt {
                *linear_velocity = (*linear_velocity + self.vel).flush_subnormal();
                *angular_velocity += self.omega;
            }
        }
    }

    #[test]
    fn t1_conveyor_on_adjust_body_velocity_2d() {
        let mut world = World2d::new();
        let belt = static_box(&mut world, Vec2::new(15.0, -0.25), Vec2::new(20.0, 0.25));
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();

        let mut player =
            CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.82)).unwrap();
        let mut listener = BeltListener2d {
            belt,
            vel: Vec2::new(4.0, 0.0),
            omega: 0.0,
        };
        let mut commands = baryx_2d::CommandBuffer2d::default();
        player
            .refresh_contacts_with(&query, &[], &mut listener)
            .unwrap();
        let x0 = player.position().x;
        for _ in 0..300 {
            commands.clear(0);
            player.set_relative_velocity(Vec2::ZERO).unwrap();
            player
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &query,
                    &[],
                    &mut listener,
                    &mut commands,
                )
                .unwrap();
            assert_eq!(player.ground_state(), GroundState2d::OnGround);
        }
        assert!(
            abs_f32((player.position().x - x0) - 20.0) < 0.05,
            "2D conveyor slip: {}",
            player.position().x - x0
        );
        // Jump inherits conveyor velocity.
        commands.clear(0);
        player.set_relative_velocity(Vec2::new(0.0, 5.0)).unwrap();
        player
            .extended_update_with(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &query,
                &[],
                &mut listener,
                &mut commands,
            )
            .unwrap();
        assert_eq!(player.ground_state(), GroundState2d::InAir);
        assert!(abs_f32(player.linear_velocity().x - 4.0) < 0.05);
        assert_eq!(world.body_velocity(belt), Some((Vec2::ZERO, 0.0)));
    }

    // -------------------------------------------------------------------------
    // 2. 2D Steep-Slope Clamp & Wall-Slide Hold (`on_contact_solve`)
    // -------------------------------------------------------------------------

    struct SolveClampListener2d {
        wall: BodyId,
        clamp_hits: u32,
    }

    impl CharacterContactListener<Vec2, Vec2> for SolveClampListener2d {
        fn on_contact_solve(
            &mut self,
            contact: &CharacterContact2d,
            _character_velocity: Vec2,
            new_character_velocity: &mut Vec2,
        ) {
            if contact.body == self.wall && new_character_velocity.y < 0.0 {
                new_character_velocity.y = 0.0;
                self.clamp_hits += 1;
            }
        }
    }

    #[test]
    fn t2_wall_cling_on_contact_solve_2d() {
        let mut world = World2d::new();
        static_box(&mut world, Vec2::new(0.0, -0.25), Vec2::new(20.0, 0.25));
        let wall = static_box(&mut world, Vec2::new(1.25, 3.0), Vec2::new(0.25, 3.0));
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();

        let mut player =
            CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.69, 2.5)).unwrap();
        let mut listener = SolveClampListener2d {
            wall,
            clamp_hits: 0,
        };
        let mut commands = baryx_2d::CommandBuffer2d::default();
        let y0 = player.position().y;
        player.set_linear_velocity(Vec2::new(0.5, 0.0)).unwrap();

        for _ in 0..60 {
            commands.clear(0);
            player
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &query,
                    &[],
                    &mut listener,
                    &mut commands,
                )
                .unwrap();
        }
        assert!(listener.clamp_hits >= 50);
        assert!(
            abs_f32(player.position().y - y0) < 0.08,
            "2D wall-cling dropped: y0={y0}, y={}",
            player.position().y
        );
    }

    // -------------------------------------------------------------------------
    // 3. 2D Wedge / 50 Stairs / Dense Sloped Seam (`enhanced_internal_edge_removal`)
    // -------------------------------------------------------------------------

    #[test]
    fn t3_wedge_50_stairs_and_dense_seam_torture_2d() {
        // 3A. 15-degree sharp ceiling-floor wedge.
        {
            let mut world = World2d::new();
            static_box(&mut world, Vec2::new(0.0, -0.25), Vec2::new(20.0, 0.25));
            let angle = -15.0_f32.to_radians();
            static_box_rot(&mut world, Vec2::new(4.0, 1.4), angle, Vec2::new(4.0, 0.15));
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let settings = CharacterSettings2d {
                enhanced_internal_edge_removal: true,
                ..Default::default()
            };
            let mut player = CharacterVirtual2d::new(settings, Vec2::new(0.0, 0.82)).unwrap();
            let mut commands = baryx_2d::CommandBuffer2d::default();
            for _ in 0..120 {
                commands.clear(0);
                player.set_relative_velocity(Vec2::new(12.0, 0.0)).unwrap();
                player
                    .extended_update(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &query,
                        &mut commands,
                    )
                    .unwrap();
                assert!(player.position().is_finite() && player.linear_velocity().is_finite());
                assert!(player.linear_velocity().length() < 15.0);
                assert!(
                    player.position().x < 4.5,
                    "tunneled into 2D 15-degree wedge"
                );
            }
        }

        // 3B. 50 varied steps.
        {
            let mut world = World2d::new();
            static_box(&mut world, Vec2::new(-2.0, -0.25), Vec2::new(3.0, 0.25));
            let mut cx = 1.0_f32;
            let mut cy = 0.0_f32;
            for i in 0..50usize {
                let h = 0.08 + ((i * 7) % 5) as f32 * 0.06;
                let tread = 0.28 + ((i * 3) % 4) as f32 * 0.06;
                cy += h;
                static_box(
                    &mut world,
                    Vec2::new(cx + tread * 0.5, cy * 0.5),
                    Vec2::new(tread * 0.5, cy * 0.5),
                );
                cx += tread;
            }
            static_box(
                &mut world,
                Vec2::new(cx + 15.0, cy * 0.5),
                Vec2::new(15.0, cy * 0.5),
            );
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let settings = CharacterSettings2d {
                enhanced_internal_edge_removal: true,
                ..Default::default()
            };
            let mut player = CharacterVirtual2d::new(settings, Vec2::new(0.0, 0.82)).unwrap();
            let mut commands = baryx_2d::CommandBuffer2d::default();
            for _ in 0..420 {
                commands.clear(0);
                player.set_relative_velocity(Vec2::new(5.0, 0.0)).unwrap();
                player
                    .extended_update(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &query,
                        &mut commands,
                    )
                    .unwrap();
                assert!(player.linear_velocity().length() < 15.0);
                if player.position().x > cx + 1.0 {
                    break;
                }
            }
            assert!(
                player.position().x > cx + 0.5 && player.position().y >= cy + 0.78,
                "2D 50 steps summit mismatch: pos={:?}, target=({cx}, {cy})",
                player.position()
            );
        }

        // 3C. Dense multi-slab coplanar 25-degree sloped seam (30 segments).
        {
            let mut world = World2d::new();
            static_box(&mut world, Vec2::new(-2.0, -0.25), Vec2::new(2.0, 0.25));
            let slope = 25.0_f32.to_radians();
            let dir = Vec2::new(cos(slope), sin(slope));
            let normal = Vec2::new(-sin(slope), cos(slope));
            let seg_len = 0.5_f32;
            let thick = 0.2_f32;
            for i in 0..30 {
                let center_along = (i as f32 + 0.5) * seg_len;
                let center = dir * center_along - normal * thick;
                static_box_rot(&mut world, center, slope, Vec2::new(seg_len * 0.5, thick));
            }
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let settings = CharacterSettings2d {
                enhanced_internal_edge_removal: true,
                ..Default::default()
            };
            let mut player = CharacterVirtual2d::new(settings, Vec2::new(-0.8, 0.82)).unwrap();
            let mut commands = baryx_2d::CommandBuffer2d::default();
            let mut prev_x = player.position().x;
            let mut prev_y = player.position().y;
            let mut max_dy = 0.0_f32;
            for tick in 0..110 {
                commands.clear(0);
                player.set_relative_velocity(Vec2::new(8.0, 0.0)).unwrap();
                player
                    .extended_update(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &query,
                        &mut commands,
                    )
                    .unwrap();
                let p = player.position();
                if p.x > 0.6 && p.x < 12.0 {
                    assert_eq!(
                        player.ground_state(),
                        GroundState2d::OnGround,
                        "seam pop at tick {tick}"
                    );
                    assert!(p.x - prev_x > 0.05, "2D seam catch at tick {tick}");
                    max_dy = max_f32(max_dy, abs_f32(p.y - prev_y));
                }
                prev_x = p.x;
                prev_y = p.y;
            }
            assert!(player.position().x > 10.0);
            assert!(max_dy < 0.15, "2D ghost-normal spike: max_dy={max_dy}");
        }
    }

    #[cfg(feature = "f64-world")]
    #[test]
    fn t7_f64_world_50km_parity_2d() {
        let origin = DVec2::new(50_000.0, 0.0);
        let at = |v: Vec2| DVec2::new(origin.x + f64::from(v.x), origin.y + f64::from(v.y));

        let mut world = World2dF64::new();
        let floor = world
            .create_body_f64(at(Vec2::new(0.0, -0.25)), BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        world
            .attach_shape(floor, ShapeDesc2d::new(rect(Vec2::new(20.0, 0.25))))
            .unwrap();
        let ledge = world
            .create_body_f64(at(Vec2::new(2.0, 0.5)), BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        world
            .attach_shape(ledge, ShapeDesc2d::new(rect(Vec2::new(1.0, 0.5))))
            .unwrap();
        world.rebase_local_origin(origin).unwrap();
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();

        let mut player = baryx_character::CharacterVirtual2dF64::new(
            CharacterSettings2d::default(),
            at(Vec2::new(0.55, 0.82)),
        )
        .unwrap();
        let hit = player
            .probe_ledge(Vec2::X, LedgeProbeSettings::default(), &query)
            .unwrap()
            .expect("2D f64 ledge hit at 50 km");
        assert_eq!(hit.body, ledge);
        assert!(hit.clearance_ok);
        assert!(abs_f32((hit.ledge_point.y - 1.0) as f32) < 0.03);

        // 2D f64 swimming at 50 km.
        let mut water =
            BuoyancySurface2dF64::try_new(at(Vec2::new(0.0, 2.0)), Vec2::Y, 1000.0).unwrap();
        water.linear_drag = 0.5;
        let swim_cfg = SwimmingSettings {
            body_density: Some(550.0),
            linear_drag: 2.0,
            quadratic_drag: 0.8,
            ..Default::default()
        };
        let mut swimmer = baryx_character::CharacterVirtual2dF64::new(
            CharacterSettings2d::default(),
            at(Vec2::new(-5.0, 1.0)),
        )
        .unwrap();
        let mut cmds = baryx_2d::CommandBuffer2d::default();
        let mut last = swimmer.sample_swimming_state(&water, swim_cfg).unwrap();
        for _ in 0..360 {
            cmds.clear(0);
            last = swimmer
                .apply_buoyancy(DT, GRAVITY, &water, swim_cfg)
                .unwrap();
            swimmer
                .extended_update(DT, GRAVITY, UpdateSettings::default(), &query, &mut cmds)
                .unwrap();
        }
        assert!(
            abs_f32(last.submerged_fraction - 0.55) < 0.02,
            "2D f64 50 km buoyancy mismatch: {}",
            last.submerged_fraction
        );
    }
}

#[cfg(feature = "3d")]
mod d3 {
    use super::super::d3::*;

    // -------------------------------------------------------------------------
    // 1. Turntable + Conveyor Belt (`on_adjust_body_velocity`)
    // -------------------------------------------------------------------------

    struct TurntableConveyorListener3d {
        turntable: BodyId,
        conveyor: BodyId,
        omega_y: f32,
        belt_vel: Vec3,
    }

    impl CharacterContactListener<Vec3, Vec3> for TurntableConveyorListener3d {
        fn on_adjust_body_velocity(
            &mut self,
            contact: &CharacterContact3d,
            linear_velocity: &mut Vec3,
            angular_velocity: &mut Vec3,
        ) {
            if contact.body == self.turntable {
                *angular_velocity = Vec3::new(0.0, self.omega_y, 0.0);
            } else if contact.body == self.conveyor {
                *linear_velocity = (*linear_velocity + self.belt_vel).flush_subnormal();
            }
        }
    }

    #[test]
    fn t1_turntable_and_conveyor_on_adjust_body_velocity_3d() {
        let mut world = World3d::new();
        // Static turntable centered at origin (rigid body stays strictly static!).
        let turntable = static_box(
            &mut world,
            Vec3::new(0.0, -0.25, 0.0),
            Vec3::new(5.0, 0.25, 5.0),
        );
        // Separate static linear conveyor belt at x in [10, 40].
        let conveyor = static_box(
            &mut world,
            Vec3::new(25.0, -0.25, 0.0),
            Vec3::new(15.0, 0.25, 3.0),
        );
        world.sync_queries().unwrap();

        let radius_start = 3.0_f32;
        let omega = 2.0_f32;
        let mut player = CharacterVirtual3d::new(
            CharacterSettings3d::default(),
            Vec3::new(radius_start, 0.82, 0.0),
        )
        .unwrap();
        let mut listener = TurntableConveyorListener3d {
            turntable,
            conveyor,
            omega_y: omega,
            belt_vel: Vec3::new(4.0, 0.0, 0.0),
        };
        let mut commands = CommandBuffer3d::default();
        let query = world.query_view().unwrap();

        // Settle onto turntable.
        player
            .refresh_contacts_with(&query, &[], &mut listener)
            .unwrap();
        assert_eq!(player.ground_state(), GroundState3d::OnGround);
        assert_eq!(player.ground_body(), Some(turntable));

        let mut cumulative_angle = 0.0_f32;
        let mut prev_angle = atan2(player.position().z, player.position().x);
        for tick in 0..300 {
            commands.clear(tick);
            player.set_relative_velocity(Vec3::ZERO).unwrap();
            player
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &query,
                    &[],
                    &mut listener,
                    &mut commands,
                )
                .unwrap();
            assert_eq!(
                player.ground_state(),
                GroundState3d::OnGround,
                "lost ground on turntable at tick {tick}"
            );
            let p = player.position();
            let r = sqrt_f32(p.x * p.x + p.z * p.z);
            assert!(
                abs_f32(r - radius_start) < 2.0e-3,
                "turntable radial drift at tick {tick}: r={r}, expected={radius_start}"
            );
            let angle = atan2(p.z, p.x);
            let mut dtheta = angle - prev_angle;
            while dtheta > PI {
                dtheta -= TAU;
            }
            while dtheta < -PI {
                dtheta += TAU;
            }
            cumulative_angle += dtheta;
            prev_angle = angle;
        }
        // Rigid body itself was never mutated.
        assert_eq!(
            world.body_velocity(turntable),
            Some((Vec3::ZERO, Vec3::ZERO))
        );
        // 300 ticks * (1/60) s * 2 rad/s = 10.0 rad (right-hand rule around +Y rotates +X toward -Z, so -10 rad in atan2(z, x)).
        assert!(
            abs_f32(abs_f32(cumulative_angle) - 10.0) < 0.05,
            "turntable total angle mismatch: {cumulative_angle}"
        );

        // Jump off turntable edge and verify inherited tangential velocity = omega x r.
        let p_before_jump = player.position();
        let expected_tangent =
            Vec3::new(0.0, omega, 0.0).cross(Vec3::new(p_before_jump.x, 0.0, p_before_jump.z));
        commands.clear(300);
        player
            .set_relative_velocity(Vec3::new(0.0, 5.0, 0.0))
            .unwrap();
        player
            .extended_update_with(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &query,
                &[],
                &mut listener,
                &mut commands,
            )
            .unwrap();
        assert_eq!(player.ground_state(), GroundState3d::InAir);
        let jump_vel = player.linear_velocity();
        let horiz_err = Vec3::new(
            jump_vel.x - expected_tangent.x,
            0.0,
            jump_vel.z - expected_tangent.z,
        )
        .length();
        assert!(
            horiz_err < 0.15,
            "turntable jump did not inherit tangential velocity: got={jump_vel:?}, expected_tangent={expected_tangent:?}"
        );

        // Linear conveyor test for 300 ticks (4 m/s * 5 s = 20 m, zero slip) + jump inheritance.
        player.set_position(Vec3::new(12.0, 0.82, 0.0)).unwrap();
        player.set_linear_velocity(Vec3::ZERO).unwrap();
        player
            .refresh_contacts_with(&query, &[], &mut listener)
            .unwrap();
        let x0 = player.position().x;
        for tick in 0..300 {
            commands.clear(400 + tick);
            player.set_relative_velocity(Vec3::ZERO).unwrap();
            player
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &query,
                    &[],
                    &mut listener,
                    &mut commands,
                )
                .unwrap();
            assert_eq!(player.ground_state(), GroundState3d::OnGround);
        }
        let traveled = player.position().x - x0;
        assert!(
            abs_f32(traveled - 20.0) < 0.05,
            "conveyor slip detected: traveled={traveled}, expected=20.0"
        );
        commands.clear(701);
        player
            .set_relative_velocity(Vec3::new(0.0, 5.0, 0.0))
            .unwrap();
        player
            .extended_update_with(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &query,
                &[],
                &mut listener,
                &mut commands,
            )
            .unwrap();
        assert_eq!(player.ground_state(), GroundState3d::InAir);
        assert!(
            abs_f32(player.linear_velocity().x - 4.0) < 0.05,
            "conveyor jump did not inherit belt velocity: {:?}",
            player.linear_velocity()
        );
    }

    // -------------------------------------------------------------------------
    // 2. Wall-Run & Steep-Slope Clamp (`on_contact_solve`)
    // -------------------------------------------------------------------------

    struct WallRunAndSlopeClampListener3d {
        wall_run_wall: BodyId,
        steep_ramp: BodyId,
        wall_run_ticks: u32,
        slope_clamp_hits: u32,
    }

    impl CharacterContactListener<Vec3, Vec3> for WallRunAndSlopeClampListener3d {
        fn on_contact_solve(
            &mut self,
            contact: &CharacterContact3d,
            _character_velocity: Vec3,
            new_character_velocity: &mut Vec3,
        ) {
            if contact.body == self.wall_run_wall && abs_f32(contact.normal.y) < 0.25 {
                // Wall-run adhesion: suppress downward gravity fall while running along +Z.
                if new_character_velocity.z > 1.0 && new_character_velocity.y < 0.0 {
                    new_character_velocity.y = 0.0;
                    self.wall_run_ticks += 1;
                }
            } else if contact.body == self.steep_ramp {
                // Steep-slope uphill clamp: kill any upward boost when striking steep slope.
                if new_character_velocity.y > 0.0 {
                    new_character_velocity.y = 0.0;
                    self.slope_clamp_hits += 1;
                }
            }
        }
    }

    #[test]
    fn t2_wall_run_and_steep_slope_clamp_on_contact_solve_3d() {
        let mut world = World3d::new();
        static_box(
            &mut world,
            Vec3::new(0.0, -0.25, 0.0),
            Vec3::new(20.0, 0.25, 20.0),
        );
        // Vertical wall at x = 1.0 running along Z.
        let wall = static_box(
            &mut world,
            Vec3::new(1.25, 3.0, 5.0),
            Vec3::new(0.25, 3.0, 10.0),
        );
        // 60-degree steep ramp at x = -4.0.
        let ramp_angle = 60.0_f32.to_radians();
        let steep_ramp = static_box_rot(
            &mut world,
            Vec3::new(-4.0, 1.5, 0.0),
            Quat::from_axis_angle(Vec3::Z, -ramp_angle),
            Vec3::new(2.5, 0.2, 2.5),
        );
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();

        // Part A: Wall-run along vertical wall for 60 ticks without falling.
        let mut runner =
            CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.69, 2.5, 0.0))
                .unwrap();
        let mut listener = WallRunAndSlopeClampListener3d {
            wall_run_wall: wall,
            steep_ramp,
            wall_run_ticks: 0,
            slope_clamp_hits: 0,
        };
        let mut commands = CommandBuffer3d::default();
        let start_y = runner.position().y;
        runner
            .set_linear_velocity(Vec3::new(0.5, 0.0, 5.0))
            .unwrap();

        for tick in 0..60 {
            commands.clear(tick);
            runner
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &query,
                    &[],
                    &mut listener,
                    &mut commands,
                )
                .unwrap();
        }
        assert!(
            listener.wall_run_ticks >= 50,
            "expected sustained wall-run callbacks, got {}",
            listener.wall_run_ticks
        );
        assert!(
            runner.position().z > 4.5,
            "wall-runner failed to advance along +Z: {:?}",
            runner.position()
        );
        assert!(
            abs_f32(runner.position().y - start_y) < 0.08,
            "wall-runner dropped vertically: start_y={start_y}, end_y={}",
            runner.position().y
        );

        // Jump away from wall (-X): cleanly detaches and falls under gravity.
        runner
            .set_linear_velocity(Vec3::new(-4.0, 0.0, 3.0))
            .unwrap();
        for tick in 60..90 {
            commands.clear(tick);
            runner
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &query,
                    &[],
                    &mut listener,
                    &mut commands,
                )
                .unwrap();
        }
        assert!(runner.position().x < 0.0, "failed to jump away from wall");
        assert!(
            runner.position().y < start_y - 0.5,
            "failed to fall after detaching"
        );

        // Part B: Steep-slope uphill clamp comparison (default vs listener clamp).
        let start_pos = Vec3::new(-2.4, 1.4, 0.0);
        let boost_vel = Vec3::new(-6.0, 4.0, 0.0);
        let mut unclamped =
            CharacterVirtual3d::new(CharacterSettings3d::default(), start_pos).unwrap();
        let mut clamped =
            CharacterVirtual3d::new(CharacterSettings3d::default(), start_pos).unwrap();
        unclamped.set_linear_velocity(boost_vel).unwrap();
        clamped.set_linear_velocity(boost_vel).unwrap();
        let mut default_listener = DefaultContactListener;
        for tick in 0..20 {
            commands.clear(200 + tick);
            unclamped
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &query,
                    &[],
                    &mut default_listener,
                    &mut commands,
                )
                .unwrap();
            commands.clear(300 + tick);
            clamped
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &query,
                    &[],
                    &mut listener,
                    &mut commands,
                )
                .unwrap();
        }
        assert!(
            listener.slope_clamp_hits > 0,
            "expected steep-slope clamp callbacks"
        );
        assert!(
            clamped.position().y < unclamped.position().y - 0.1,
            "steep-slope clamp failed to suppress uphill boost: clamped_y={}, unclamped_y={}",
            clamped.position().y,
            unclamped.position().y
        );
    }

    // -------------------------------------------------------------------------
    // 3. Wedge / Stairs / Seam Torture (`enhanced_internal_edge_removal`)
    // -------------------------------------------------------------------------

    fn build_tessellated_ramp_mesh(
        rows: usize,
        cols: usize,
        length: f32,
        width: f32,
        slope_rad: f32,
    ) -> Shape3d {
        let mut verts = Vec::with_capacity((rows + 1) * (cols + 1));
        let mut tris = Vec::with_capacity(rows * cols * 2);
        let c = cos(slope_rad);
        let s = sin(slope_rad);
        for r in 0..=rows {
            let t = r as f32 / rows as f32;
            let dist = t * length;
            let x = dist * c;
            let y = dist * s;
            for col in 0..=cols {
                let u = col as f32 / cols as f32;
                let z = (u - 0.5) * width;
                verts.push(Vec3::new(x, y, z));
            }
        }
        let stride = (cols + 1) as u32;
        for r in 0..rows as u32 {
            for col in 0..cols as u32 {
                let i0 = r * stride + col;
                let i1 = i0 + 1;
                let i2 = (r + 1) * stride + col;
                let i3 = i2 + 1;
                // Winding with outward +Y/+normal pointing up-left.
                tris.push([i0, i1, i2]);
                tris.push([i1, i3, i2]);
            }
        }
        Shape3d::TriMesh(TriMesh3d::try_new(verts, tris).unwrap().into())
    }

    #[test]
    fn t3_wedge_50_stairs_and_dense_seam_torture_3d() {
        // 3A. High-speed sprint into 15-degree sharp wedge: 0 tunneling, 0 explosion.
        {
            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(20.0, 0.25, 20.0),
            );
            let half_angle = 7.5_f32.to_radians();
            // Two walls converging at x = 6.0, z = 0.0 forming a 15-degree acute funnel.
            let wall_len = 6.0_f32;
            let center_x = 6.0 - wall_len * 0.5 * cos(half_angle);
            let center_z = wall_len * 0.5 * sin(half_angle) + 0.1;
            static_box_rot(
                &mut world,
                Vec3::new(center_x, 1.2, center_z),
                Quat::from_axis_angle(Vec3::Y, half_angle),
                Vec3::new(wall_len * 0.5, 1.5, 0.1),
            );
            static_box_rot(
                &mut world,
                Vec3::new(center_x, 1.2, -center_z),
                Quat::from_axis_angle(Vec3::Y, -half_angle),
                Vec3::new(wall_len * 0.5, 1.5, 0.1),
            );
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let settings = CharacterSettings3d {
                enhanced_internal_edge_removal: true,
                ..Default::default()
            };
            let mut player = CharacterVirtual3d::new(settings, Vec3::new(1.5, 0.82, 0.0)).unwrap();
            let mut commands = CommandBuffer3d::default();
            for tick in 0..120 {
                commands.clear(tick);
                player
                    .set_relative_velocity(Vec3::new(12.0, 0.0, 0.0))
                    .unwrap();
                player
                    .extended_update(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &query,
                        &mut commands,
                    )
                    .unwrap();
                let p = player.position();
                let v = player.linear_velocity();
                assert!(
                    p.is_finite() && v.is_finite(),
                    "non-finite state at tick {tick}"
                );
                assert!(
                    p.x < 5.6,
                    "tunneled into 15-degree sharp wedge apex: x={}",
                    p.x
                );
                assert!(v.length() < 15.0, "velocity explosion in wedge: {v:?}");
            }
        }

        // 3B. 50 varied steps staircase: climbs cleanly to top with 0 velocity explosions.
        {
            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(-3.0, -0.25, 0.0),
                Vec3::new(4.0, 0.25, 3.0),
            );
            let mut cursor_x = 1.0_f32;
            let mut cursor_y = 0.0_f32;
            for i in 0..50usize {
                let step_h = 0.08 + ((i * 7) % 5) as f32 * 0.06; // 0.08..0.32 m
                let tread = 0.28 + ((i * 3) % 4) as f32 * 0.06; // 0.28..0.46 m
                cursor_y += step_h;
                let half_h = cursor_y * 0.5;
                static_box(
                    &mut world,
                    Vec3::new(cursor_x + tread * 0.5, half_h, 0.0),
                    Vec3::new(tread * 0.5, half_h, 2.5),
                );
                cursor_x += tread;
            }
            // Wide top landing so sprinting stops cleanly on the summit instead of running off a cliff.
            static_box(
                &mut world,
                Vec3::new(cursor_x + 15.0, cursor_y * 0.5, 0.0),
                Vec3::new(15.0, cursor_y * 0.5, 2.5),
            );
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let settings = CharacterSettings3d {
                enhanced_internal_edge_removal: true,
                ..Default::default()
            };
            let mut player = CharacterVirtual3d::new(settings, Vec3::new(0.0, 0.82, 0.0)).unwrap();
            let mut commands = CommandBuffer3d::default();
            for tick in 0..420 {
                commands.clear(tick);
                player
                    .set_relative_velocity(Vec3::new(5.0, 0.0, 0.0))
                    .unwrap();
                player
                    .extended_update(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &query,
                        &mut commands,
                    )
                    .unwrap();
                let v = player.linear_velocity();
                assert!(
                    v.is_finite() && v.length() < 15.0,
                    "stair velocity spike at tick {tick}: {v:?}"
                );
                if player.position().x > cursor_x + 1.0 {
                    break;
                }
            }
            assert!(
                player.position().x > cursor_x + 0.5,
                "did not finish 50 varied steps: x={}, target={cursor_x}",
                player.position().x
            );
            assert!(
                player.position().y >= cursor_y + 0.78,
                "did not reach top height of 50 steps: y={}, top={cursor_y}",
                player.position().y
            );
        }

        // 3C. Dense multi-triangle sloped seam (40x4 = 320 triangles, 25 deg ramp):
        //     0 ghost-normal vertical spikes, 0 tunneling, smooth monotonic climb.
        {
            let mut world = World3d::new();
            let slope = 25.0_f32.to_radians();
            static_box(
                &mut world,
                Vec3::new(-2.0, -0.25, 0.0),
                Vec3::new(2.0, 0.25, 4.0),
            );
            let ramp_body = world
                .create_body(BodyDesc3d::static_at(Vec3::ZERO))
                .unwrap();
            let ramp_mesh = build_tessellated_ramp_mesh(40, 4, 20.0, 6.0, slope);
            world
                .attach_shape(ramp_body, ShapeDesc3d::new(ramp_mesh))
                .unwrap();
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let settings = CharacterSettings3d {
                enhanced_internal_edge_removal: true,
                ..Default::default()
            };
            let mut player = CharacterVirtual3d::new(settings, Vec3::new(-1.0, 0.82, 0.0)).unwrap();
            let mut commands = CommandBuffer3d::default();
            let mut prev_x = player.position().x;
            let mut prev_y = player.position().y;
            let mut max_y_jump = 0.0_f32;

            for tick in 0..140 {
                commands.clear(tick);
                player
                    .set_relative_velocity(Vec3::new(8.0, 0.0, 0.0))
                    .unwrap();
                player
                    .extended_update(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &query,
                        &mut commands,
                    )
                    .unwrap();
                let p = player.position();
                let v = player.linear_velocity();
                assert!(p.is_finite() && v.is_finite());
                assert!(
                    v.length() < 12.0,
                    "velocity spike on tessellated seam at tick {tick}: {v:?}"
                );
                if p.x > 0.5 && p.x < 17.0 {
                    assert_eq!(
                        player.ground_state(),
                        GroundState3d::OnGround,
                        "ghost-normal bounce popped airborne on seam at tick {tick}, pos={p:?}"
                    );
                    let dx = p.x - prev_x;
                    let dy = p.y - prev_y;
                    assert!(dx > 0.05, "caught on mesh seam at tick {tick}: dx={dx}");
                    max_y_jump = max_f32(max_y_jump, abs_f32(dy));
                    // No tunneling below ramp plane: y_plane = x * tan(slope).
                    let plane_y = p.x * (sin(slope) / cos(slope));
                    assert!(
                        p.y >= plane_y + 0.5,
                        "tunneled through tessellated ramp at tick {tick}: p={p:?}, plane_y={plane_y}"
                    );
                }
                prev_x = p.x;
                prev_y = p.y;
            }
            assert!(
                player.position().x > 14.0,
                "did not traverse dense sloped seam: x={}",
                player.position().x
            );
            assert!(
                max_y_jump < 0.15,
                "ghost-normal vertical spike detected: max_y_jump={max_y_jump}"
            );
        }
    }

    // -------------------------------------------------------------------------
    // 7. Full Matrix: SIMD (W8 == W4 == Scalar), Workers (1..=16), Rollback, f64-world 50 km
    // -------------------------------------------------------------------------

    #[cfg(feature = "std")]
    #[test]
    fn t7_simd_worker_and_rollback_determinism_matrix_3d() {
        let run_scenario = |mode: SimdMode, workers: usize, do_rollback: bool| -> [u8; 32] {
            let cfg = SolverConfig {
                simd_mode: mode,
                ..Default::default()
            };
            let mut world = World3d::try_with_config(GRAVITY, cfg).unwrap();
            let floor = static_box(
                &mut world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(30.0, 0.25, 30.0),
            );
            // Tessellated sloped ramp.
            let ramp = world
                .create_body(BodyDesc3d::static_at(Vec3::new(3.0, 0.0, 0.0)))
                .unwrap();
            world
                .attach_shape(
                    ramp,
                    ShapeDesc3d::new(build_tessellated_ramp_mesh(
                        12,
                        2,
                        6.0,
                        4.0,
                        20.0_f32.to_radians(),
                    )),
                )
                .unwrap();
            // Heavy approaching dynamic pusher.
            let mut train_desc = BodyDesc3d::dynamic_at(Vec3::new(-3.0, 0.6, 0.0));
            train_desc.gravity_scale = 0.0;
            let train = world.create_body(train_desc).unwrap();
            let mut sd = ShapeDesc3d::new(cuboid(Vec3::new(0.5, 0.5, 0.5)));
            sd.density = 1500.0;
            world.attach_shape(train, sd).unwrap();
            world
                .set_body_velocity(train, Vec3::new(15.0, 0.0, 0.0), Vec3::ZERO)
                .unwrap();
            // Extra dynamic bodies to exercise multi-worker islands.
            for k in 0..8 {
                let b = world
                    .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                        -8.0 + k as f32 * 2.0,
                        1.5,
                        5.0 + (k % 3) as f32 * 1.5,
                    )))
                    .unwrap();
                world
                    .attach_shape(b, ShapeDesc3d::new(cuboid(Vec3::splat(0.35))))
                    .unwrap();
            }
            world.sync_queries().unwrap();

            let char_settings = CharacterSettings3d {
                enhanced_internal_edge_removal: true,
                knockback: KnockbackSettings {
                    enable_dynamic_knockback: true,
                    mass_ratio_scale: 1.0,
                    max_knockback_speed: 20.0,
                    min_impact_speed: 0.5,
                },
                ..Default::default()
            };
            let mut player =
                CharacterVirtual3d::new(char_settings, Vec3::new(0.0, 0.82, 0.0)).unwrap();
            let mut listener = TurntableConveyorListener3d {
                turntable: BodyId::NULL,
                conveyor: floor,
                omega_y: 0.0,
                belt_vel: Vec3::new(1.5, 0.0, 0.0),
            };
            let mut commands = CommandBuffer3d::default();
            let sched = ScopedThreadScheduler::new(workers);
            let mut snap = World3dSnapshot::default();

            let step_one = |tick: u64,
                            world: &mut World3d,
                            player: &mut CharacterVirtual3d,
                            listener: &mut TurntableConveyorListener3d,
                            commands: &mut CommandBuffer3d| {
                world.sync_queries().unwrap();
                commands.clear(tick);
                player
                    .extended_update_with(
                        DT,
                        GRAVITY,
                        UpdateSettings::default(),
                        &world.query_view().unwrap(),
                        &[],
                        listener,
                        commands,
                    )
                    .unwrap();
                world
                    .apply_batch_ordered(slice::from_mut(commands))
                    .unwrap();
                world.step_with_scheduler(DT, &sched).unwrap();
            };

            for tick in 0..25u64 {
                step_one(tick, &mut world, &mut player, &mut listener, &mut commands);
            }
            if do_rollback {
                world.capture_snapshot(&mut snap);
                let mut checkpoint = Vec::new();
                player.capture_state(&mut checkpoint);
                let mut bin = Vec::new();
                world.encode_binary_state(&mut bin).unwrap();
                for tick in 25..50u64 {
                    step_one(tick, &mut world, &mut player, &mut listener, &mut commands);
                }
                let digest_first = world.state_digest(DigestMode::ExactInternal).unwrap();
                world.restore_snapshot(&snap).unwrap();
                player.restore_state(&checkpoint).unwrap();
                assert!(player.enhanced_internal_edge_removal());
                assert!(player.knockback_settings().enable_dynamic_knockback);
                for tick in 25..50u64 {
                    step_one(tick, &mut world, &mut player, &mut listener, &mut commands);
                }
                let digest_replayed = world.state_digest(DigestMode::ExactInternal).unwrap();
                assert_eq!(digest_first, digest_replayed, "rollback digest diverged");
                // Binary decode roundtrip also reproduces the exact same digest.
                world.decode_binary_state(&bin).unwrap();
                player.restore_state(&checkpoint).unwrap();
                for tick in 25..50u64 {
                    step_one(tick, &mut world, &mut player, &mut listener, &mut commands);
                }
                assert_eq!(
                    digest_first,
                    world.state_digest(DigestMode::ExactInternal).unwrap(),
                    "binary decode replay diverged"
                );
                return digest_first;
            }
            for tick in 25..50u64 {
                step_one(tick, &mut world, &mut player, &mut listener, &mut commands);
            }
            world.state_digest(DigestMode::ExactInternal).unwrap()
        };

        let baseline = run_scenario(SimdMode::Scalar4, 1, true);
        #[allow(unused_mut)]
        let mut modes = vec![SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto];
        #[cfg(target_arch = "x86_64")]
        modes.push(SimdMode::Avx2);

        for mode in modes {
            for workers in [1usize, 2, 4, 8, 16] {
                let d = run_scenario(mode, workers, false);
                assert_eq!(
                    d, baseline,
                    "3D parity diverged for mode={mode:?}, workers={workers}"
                );
            }
        }
    }

    #[cfg(feature = "f64-world")]
    #[test]
    fn t7_f64_world_50km_parity_3d() {
        let origin = DVec3::new(50_000.0, 0.0, 50_000.0);
        let at = |v: Vec3| {
            DVec3::new(
                origin.x + f64::from(v.x),
                origin.y + f64::from(v.y),
                origin.z + f64::from(v.z),
            )
        };

        let mut world = World3dF64::new();
        let floor = world
            .create_body(BodyDesc3d::static_at(at(Vec3::new(0.0, -0.25, 0.0))))
            .unwrap();
        world
            .attach_shape(floor, ShapeDesc3d::new(cuboid(Vec3::new(20.0, 0.25, 20.0))))
            .unwrap();
        // Ledge at x = +1.0 relative to 50 km origin.
        let ledge = world
            .create_body(BodyDesc3d::static_at(at(Vec3::new(2.0, 0.5, 0.0))))
            .unwrap();
        world
            .attach_shape(ledge, ShapeDesc3d::new(cuboid(Vec3::new(1.0, 0.5, 2.0))))
            .unwrap();
        // Overhead lip at x in [-3.0, -0.8], y in [1.25, 1.75].
        let lip = world
            .create_body(BodyDesc3d::static_at(at(Vec3::new(-1.9, 1.5, 0.0))))
            .unwrap();
        world
            .attach_shape(lip, ShapeDesc3d::new(cuboid(Vec3::new(1.1, 0.25, 3.0))))
            .unwrap();
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();

        // 1. Ledge probe at 50 km.
        let mut player = baryx_character::CharacterVirtual3dF64::new(
            CharacterSettings3d::default(),
            at(Vec3::new(0.55, 0.82, 0.0)),
        )
        .unwrap();
        let hit = player
            .probe_ledge(Vec3::X, LedgeProbeSettings::default(), &query)
            .unwrap()
            .expect("expected ledge hit at 50 km");
        assert_eq!(hit.body, ledge);
        assert!(hit.clearance_ok);
        assert!(abs_f32((hit.ledge_point.y - 1.0) as f32) < 0.03);

        // 2. Stance offset clearance at 50 km.
        let crouch_shape = Shape3d::Capsule(Capsule3d {
            a: Vec3::new(0.0, -0.2, 0.0),
            b: Vec3::new(0.0, 0.2, 0.0),
            radius: 0.3,
        });
        let stand_shape = Shape3d::Capsule(Capsule3d {
            a: Vec3::new(0.0, -0.5, 0.0),
            b: Vec3::new(0.0, 0.5, 0.0),
            radius: 0.3,
        });
        let mut croucher = baryx_character::CharacterVirtual3dF64::new(
            CharacterSettings3d::new(crouch_shape),
            at(Vec3::new(-0.90, 0.52, 0.0)),
        )
        .unwrap();
        let stand_id = croucher.register_shape(stand_shape).unwrap();
        let off = croucher
            .try_switch_shape_with_offset(stand_id, 0.6, 0.005, &query)
            .unwrap()
            .expect("expected offset stance swap at 50 km");
        assert!(off.x > 0.2 && off.length() <= 0.601);

        // 3. Swimming buoyancy at 50 km matches exact Archimedes ratio 0.60.
        let mut water =
            BuoyancySurface3dF64::try_new(at(Vec3::new(0.0, 2.0, 0.0)), Vec3::Y, 1000.0).unwrap();
        water.linear_drag = 0.5;
        let swim_cfg = SwimmingSettings {
            body_density: Some(600.0),
            linear_drag: 2.0,
            quadratic_drag: 0.8,
            ..Default::default()
        };
        let mut swimmer = baryx_character::CharacterVirtual3dF64::new(
            CharacterSettings3d::default(),
            at(Vec3::new(0.0, 1.0, 5.0)),
        )
        .unwrap();
        let mut cmds = CommandBuffer3d::default();
        let mut last = swimmer.sample_swimming_state(&water, swim_cfg).unwrap();
        for tick in 0..240 {
            cmds.clear(tick);
            last = swimmer
                .apply_buoyancy(DT, GRAVITY, &water, swim_cfg)
                .unwrap();
            swimmer
                .extended_update(DT, GRAVITY, UpdateSettings::default(), &query, &mut cmds)
                .unwrap();
        }
        assert!(
            abs_f32(last.submerged_fraction - 0.60) < 0.02,
            "50 km f64-world buoyancy mismatch: {}",
            last.submerged_fraction
        );
    }
}
