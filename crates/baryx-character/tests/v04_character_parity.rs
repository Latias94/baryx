//! Wave 3 — Track 3B (`baryx-character`) Jolt `CharacterVirtual` parity, knockback,
//! enhanced internal edge removal, stance clearance, ledge probe, swimming/buoyancy,
//! 16-peer narrow-doorway crowd determinism, f64-world 50 km, SIMD, worker, and rollback tests.
#![forbid(unsafe_code)]

#[cfg(feature = "3d")]
mod d3_parity {
    use baryx_3d::{
        core::{scheduler::ScopedThreadScheduler, solver_sets::SolverConfig},
        foundation::{
            hash::CanonicalHasher,
            math::{abs_f32, atan2, clamp_f32, cos, max_f32, min_f32, sin, sqrt_f32},
            simd::SimdMode,
        },
        *,
    };
    use baryx_character::{
        CharacterContact3d, CharacterContactListener, CharacterContactSettings,
        CharacterSettings3d, CharacterVirtual3d, DefaultContactListener, GroundState3d,
        KnockbackSettings, LedgeProbeSettings, SwimmingSettings, UpdateSettings,
    };
    use std::f32::consts::{PI, TAU};
    use std::slice;

    const DT: f32 = 1.0 / 60.0;
    const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);

    fn cuboid(half: Vec3) -> Shape3d {
        Shape3d::Box(Box3d::try_new(half).unwrap())
    }

    fn static_box(world: &mut World3d, pos: Vec3, half: Vec3) -> BodyId {
        let body = world.create_body(BodyDesc3d::static_at(pos)).unwrap();
        world
            .attach_shape(body, ShapeDesc3d::new(cuboid(half)))
            .unwrap();
        body
    }

    fn static_box_rot(world: &mut World3d, pos: Vec3, rot: Quat, half: Vec3) -> BodyId {
        let mut desc = BodyDesc3d::static_at(pos);
        desc.rotation = rot;
        let body = world.create_body(desc).unwrap();
        world
            .attach_shape(body, ShapeDesc3d::new(cuboid(half)))
            .unwrap();
        body
    }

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

    // -------------------------------------------------------------------------
    // Wave 3 Audit Regressions (Groups 1..=6, 3D)
    // -------------------------------------------------------------------------

    #[test]
    fn r1_enhanced_edges_floor_vertical_curb_blocking_and_separated_gap_3d() {
        // 1A. Floor + vertical curb / wall MUST block cleanly with `enhanced_internal_edge_removal`.
        {
            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(10.0, 0.25, 10.0),
            );
            // Vertical curb resting directly on y = 0 at x in [1.0, 2.0], y in [0.0, 0.25].
            static_box(
                &mut world,
                Vec3::new(1.5, 0.125, 0.0),
                Vec3::new(0.5, 0.125, 4.0),
            );
            // Also a TriMesh L-corner (flat floor + vertical wall meeting at x = -1.0, y = 0.0).
            let corner_verts = vec![
                Vec3::new(-1.0, 0.0, -3.0),
                Vec3::new(-1.0, 0.0, 3.0),
                Vec3::new(0.0, 0.0, -3.0),
                Vec3::new(0.0, 0.0, 3.0),
                Vec3::new(-1.0, 2.0, -3.0),
                Vec3::new(-1.0, 2.0, 3.0),
            ];
            let corner_tris = vec![[0, 1, 2], [1, 3, 2], [0, 4, 1], [1, 4, 5]];
            let mesh_body = world
                .create_body(BodyDesc3d::static_at(Vec3::ZERO))
                .unwrap();
            world
                .attach_shape(
                    mesh_body,
                    ShapeDesc3d::new(Shape3d::TriMesh(
                        TriMesh3d::try_new(corner_verts, corner_tris)
                            .unwrap()
                            .into(),
                    )),
                )
                .unwrap();
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let settings = CharacterSettings3d {
                enhanced_internal_edge_removal: true,
                ..Default::default()
            };
            let no_stairs = UpdateSettings {
                walk_stairs: false,
                stick_to_floor: true,
            };
            let mut player =
                CharacterVirtual3d::new(settings.clone(), Vec3::new(0.4, 0.82, 0.0)).unwrap();
            let mut cmds = CommandBuffer3d::default();
            for tick in 0..40 {
                cmds.clear(tick);
                player
                    .set_relative_velocity(Vec3::new(5.0, 0.0, 0.0))
                    .unwrap();
                player
                    .extended_update(DT, GRAVITY, no_stairs, &query, &mut cmds)
                    .unwrap();
                assert!(
                    player.position().x < 0.75,
                    "vertical curb was erased at tick {tick}: pos={:?}",
                    player.position()
                );
            }

            // Walk into the TriMesh vertical wall at x = -1.0: must stay strictly x > -0.75.
            let mut player2 =
                CharacterVirtual3d::new(settings, Vec3::new(-0.4, 0.82, 0.0)).unwrap();
            for tick in 0..40 {
                cmds.clear(100 + tick);
                player2
                    .set_relative_velocity(Vec3::new(-5.0, 0.0, 0.0))
                    .unwrap();
                player2
                    .extended_update(DT, GRAVITY, no_stairs, &query, &mut cmds)
                    .unwrap();
                assert!(
                    player2.position().x > -0.75,
                    "TriMesh vertical wall meeting floor was erased at tick {tick}: pos={:?}",
                    player2.position()
                );
            }
        }

        // 1B. Two separated coplanar platforms with a real 0.8 m gap: character dropping into
        //     the gap while moving +X MUST be blocked by Platform 2's lip (never clips sideways).
        {
            let mut world = World3d::new();
            static_box(
                &mut world,
                Vec3::new(-2.5, -0.5, 0.0),
                Vec3::new(2.5, 0.5, 4.0),
            ); // x in [-5, 0], top y = 0
            static_box(
                &mut world,
                Vec3::new(3.3, -0.5, 0.0),
                Vec3::new(2.5, 0.5, 4.0),
            ); // x in [0.8, 5.8], top y = 0
            world.sync_queries().unwrap();
            let query = world.query_view().unwrap();

            let settings = CharacterSettings3d {
                enhanced_internal_edge_removal: true,
                ..Default::default()
            };
            // Positioned inside the gap, feet dropped 0.15 m below y = 0, moving toward Platform 2.
            let mut player = CharacterVirtual3d::new(settings, Vec3::new(0.42, 0.65, 0.0)).unwrap();
            let mut cmds = CommandBuffer3d::default();
            let no_stairs = UpdateSettings {
                walk_stairs: false,
                stick_to_floor: false,
            };
            for tick in 0..25 {
                cmds.clear(tick);
                player
                    .set_linear_velocity(Vec3::new(4.0, 0.0, 0.0))
                    .unwrap();
                player
                    .extended_update(DT, Vec3::ZERO, no_stairs, &query, &mut cmds)
                    .unwrap();
                assert!(
                    player.position().x < 0.55,
                    "separated platform lip across real gap was erased at tick {tick}: pos={:?}",
                    player.position()
                );
            }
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
    fn r3_adjust_body_velocity_zeroing_and_kinematic_turntable_composition_3d() {
        // 3A. Zeroing `*lin = 0; *ang = 0;` on a spinning kinematic platform yields exact 0 velocity.
        struct ZeroSpinListener3d(BodyId);
        impl CharacterContactListener<Vec3, Vec3> for ZeroSpinListener3d {
            fn on_adjust_body_velocity(
                &mut self,
                contact: &CharacterContact3d,
                linear_velocity: &mut Vec3,
                angular_velocity: &mut Vec3,
            ) {
                if contact.body == self.0 {
                    *linear_velocity = Vec3::ZERO;
                    *angular_velocity = Vec3::ZERO;
                }
            }
        }

        // 3B. Adding angular velocity on an ALREADY-ROTATING kinematic platform composes ONE arc.
        struct BoostSpinListener3d {
            body: BodyId,
            extra_omega: f32,
        }
        impl CharacterContactListener<Vec3, Vec3> for BoostSpinListener3d {
            fn on_adjust_body_velocity(
                &mut self,
                contact: &CharacterContact3d,
                _linear_velocity: &mut Vec3,
                angular_velocity: &mut Vec3,
            ) {
                if contact.body == self.body {
                    *angular_velocity = (*angular_velocity + Vec3::new(0.0, self.extra_omega, 0.0))
                        .flush_subnormal();
                }
            }
        }

        // 3C. Legacy `adjust_body_velocity` zeroing contact-point velocity still works cleanly.
        struct LegacyZeroListener3d(BodyId);
        impl CharacterContactListener<Vec3, Vec3> for LegacyZeroListener3d {
            fn adjust_body_velocity(&mut self, contact: &CharacterContact3d, velocity: &mut Vec3) {
                if contact.body == self.0 {
                    *velocity = Vec3::ZERO;
                }
            }
        }

        let mut world = World3d::new();
        let disk = world
            .create_body(BodyDesc3d::kinematic_at(Vec3::new(0.0, -0.25, 0.0)))
            .unwrap();
        world
            .attach_shape(
                disk,
                ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.25, 5.0).unwrap())),
            )
            .unwrap();
        world
            .set_body_velocity(disk, Vec3::ZERO, Vec3::new(0.0, 1.5, 0.0))
            .unwrap();
        world.sync_queries().unwrap();

        // Test 3A: zeroing spinning platform produces ZERO phantom `-raw_ang x r` drift!
        let mut frozen =
            CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(3.0, 0.82, 0.0))
                .unwrap();
        let mut zero_l = ZeroSpinListener3d(disk);
        let mut cmds = CommandBuffer3d::default();
        frozen
            .refresh_contacts_with(&world.query_view().unwrap(), &[], &mut zero_l)
            .unwrap();
        assert_eq!(frozen.ground_velocity(), Vec3::ZERO);
        for tick in 0..30 {
            cmds.clear(tick);
            frozen.set_relative_velocity(Vec3::ZERO).unwrap();
            frozen
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &world.query_view().unwrap(),
                    &[],
                    &mut zero_l,
                    &mut cmds,
                )
                .unwrap();
            assert!(
                (frozen.position() - Vec3::new(3.0, 0.82, 0.0)).length() < 1e-3,
                "zeroed spinning platform drifted (phantom -raw_ang x r?): pos={:?}",
                frozen.position()
            );
        }

        // Test 3C: legacy `adjust_body_velocity` setting `*vel = 0` also zeroes contact velocity.
        let mut legacy =
            CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(3.0, 0.82, 0.0))
                .unwrap();
        let mut legacy_l = LegacyZeroListener3d(disk);
        legacy
            .refresh_contacts_with(&world.query_view().unwrap(), &[], &mut legacy_l)
            .unwrap();
        assert!(
            legacy.ground_velocity().length() < 1e-5,
            "legacy adjust_body_velocity zeroing broke: {:?}",
            legacy.ground_velocity()
        );

        // Test 3B: composing +1.5 rad/s onto kinematic 1.5 rad/s disk => single 3.0 rad/s arc.
        let mut rider =
            CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(3.0, 0.82, 0.0))
                .unwrap();
        let mut boost_l = BoostSpinListener3d {
            body: disk,
            extra_omega: 1.5,
        };
        rider
            .refresh_contacts_with(&world.query_view().unwrap(), &[], &mut boost_l)
            .unwrap();
        let mut total_angle = 0.0_f32;
        let mut prev_angle = atan2(rider.position().z, rider.position().x);
        for tick in 0..180 {
            world.sync_queries().unwrap();
            cmds.clear(100 + tick);
            rider.set_relative_velocity(Vec3::ZERO).unwrap();
            rider
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &world.query_view().unwrap(),
                    &[],
                    &mut boost_l,
                    &mut cmds,
                )
                .unwrap();
            let p = rider.position();
            let r = sqrt_f32(p.x * p.x + p.z * p.z);
            assert!(
                abs_f32(r - 3.0) < 2.0e-3,
                "composed turntable radial drift at tick {tick}: r={r}"
            );
            let a = atan2(p.z, p.x);
            let mut da = a - prev_angle;
            while da > PI {
                da -= TAU;
            }
            while da < -PI {
                da += TAU;
            }
            total_angle += da;
            prev_angle = a;
            world.step(DT).unwrap();
        }
        // 180 ticks * (1/60) * 3.0 rad/s = 9.0 rad!
        assert!(
            abs_f32(abs_f32(total_angle) - 9.0) < 0.05,
            "composed turntable total angle mismatch: {total_angle}"
        );
        // Jump inherits the composed finite rotation chord at the rider origin.
        let p_jump = rider.position();
        let expected_v =
            (Quat::from_axis_angle(Vec3::Y, 3. * DT).rotate(p_jump) - p_jump) * (1. / DT);
        world.sync_queries().unwrap();
        cmds.clear(500);
        rider
            .set_relative_velocity(Vec3::new(0.0, 5.0, 0.0))
            .unwrap();
        rider
            .extended_update_with(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &[],
                &mut boost_l,
                &mut cmds,
            )
            .unwrap();
        let jv = rider.linear_velocity();
        let err = Vec3::new(jv.x - expected_v.x, 0.0, jv.z - expected_v.z).length();
        assert!(
            err < 0.002,
            "composed turntable jump velocity mismatch: got={jv:?}, expected={expected_v:?}"
        );
    }

    #[test]
    fn r4_contact_solve_nan_rejection_and_steep_slope_override_timing_3d() {
        struct NanSolveListener3d;
        impl CharacterContactListener<Vec3, Vec3> for NanSolveListener3d {
            fn on_contact_solve(
                &mut self,
                _contact: &CharacterContact3d,
                _character_velocity: Vec3,
                new_character_velocity: &mut Vec3,
            ) {
                *new_character_velocity = Vec3::splat(f32::NAN);
            }
        }

        // Listener that overrides velocity on a 60-deg steep slope to wall-run uphill along the
        // steep slope tangent (must NOT be immediately wiped out by `apply_two_stage_steep_cancel`).
        struct SteepClimbOverride3d {
            ramp: BodyId,
            calls: u32,
        }
        impl CharacterContactListener<Vec3, Vec3> for SteepClimbOverride3d {
            fn on_contact_solve(
                &mut self,
                contact: &CharacterContact3d,
                _character_velocity: Vec3,
                new_character_velocity: &mut Vec3,
            ) {
                if contact.body == self.ramp {
                    // Project desired uphill vector (+3, +5.2, 0) onto the slope plane tangent.
                    let n = contact.surface_normal;
                    let target = Vec3::new(2.0, 3.5, 0.0);
                    *new_character_velocity = (target - n * target.dot(n)).flush_subnormal();
                    self.calls += 1;
                }
            }
        }

        let mut world = World3d::new();
        static_box(
            &mut world,
            Vec3::new(0.0, -0.25, 0.0),
            Vec3::new(15.0, 0.25, 15.0),
        );
        // 60-deg steep ramp rising toward +X (normal = (-sin 60, cos 60, 0)).
        let ramp_angle = 60.0_f32.to_radians();
        let ramp = static_box_rot(
            &mut world,
            Vec3::new(2.0, 1.5, 0.0),
            Quat::from_axis_angle(Vec3::Z, ramp_angle),
            Vec3::new(3.0, 0.2, 3.0),
        );
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();

        // 4A. NaN from `on_contact_solve` MUST return `Err(PhysicsError::NonFinite)`.
        let mut p_nan =
            CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 0.82, 0.0))
                .unwrap();
        let mut cmds = CommandBuffer3d::default();
        p_nan
            .set_linear_velocity(Vec3::new(0.0, -1.0, 0.0))
            .unwrap();
        let err = p_nan
            .extended_update_with(
                DT,
                GRAVITY,
                UpdateSettings::default(),
                &query,
                &[],
                &mut NanSolveListener3d,
                &mut cmds,
            )
            .unwrap_err();
        assert_eq!(err, PhysicsError::NonFinite);
        assert!(p_nan.position().is_finite() && p_nan.linear_velocity().is_finite());

        // 4B. Steep-slope uphill override is honored rather than wiped out by steep cancellation.
        let mut climber =
            CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.45, 0.82, 0.0))
                .unwrap();
        let mut override_l = SteepClimbOverride3d { ramp, calls: 0 };
        let start_x = climber.position().x;
        let start_y = climber.position().y;
        for tick in 0..35 {
            cmds.clear(tick);
            climber
                .set_linear_velocity(Vec3::new(3.0, 0.0, 0.0))
                .unwrap();
            climber
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings {
                        walk_stairs: false,
                        stick_to_floor: false,
                    },
                    &query,
                    &[],
                    &mut override_l,
                    &mut cmds,
                )
                .unwrap();
        }
        assert!(override_l.calls > 5, "expected steep-slope solve callbacks");
        assert!(
            climber.position().x > start_x + 0.5 && climber.position().y > start_y + 0.6,
            "steep-slope on_contact_solve override was wiped out: start=({start_x},{start_y}), end={:?}",
            climber.position()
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

#[cfg(feature = "2d")]
mod d2_parity {
    use baryx_2d::{
        core::{scheduler::InlineScheduler, solver_sets::SolverConfig},
        foundation::{
            hash::CanonicalHasher,
            math::{Rot2, Vec2, abs_f32, atan2, cos, max_f32, min_f32, sin, sqrt_f32},
            simd::SimdMode,
        },
        geom::{Box2d, Capsule2d, Circle2d, Shape2d},
        *,
    };
    use baryx_character::{
        CharacterContact2d, CharacterContactListener, CharacterContactSettings,
        CharacterSettings2d, CharacterVirtual2d, DefaultContactListener, GroundState2d,
        KnockbackSettings, LedgeProbeSettings, OneWaySurfaces2d, SwimmingSettings, UpdateSettings,
    };

    const DT: f32 = 1.0 / 60.0;
    const GRAVITY: Vec2 = Vec2::new(0.0, -9.81);

    fn rect(half: Vec2) -> Shape2d {
        Shape2d::Box(Box2d::try_new(half).unwrap())
    }

    fn static_box(world: &mut World2d, pos: Vec2, half: Vec2) -> BodyId {
        let b = world.create_body(BodyDesc2d::static_at(pos)).unwrap();
        world.attach_shape(b, ShapeDesc2d::new(rect(half))).unwrap();
        b
    }

    fn static_box_rot(world: &mut World2d, pos: Vec2, angle: f32, half: Vec2) -> BodyId {
        let mut desc = BodyDesc2d::static_at(pos);
        desc.rotation = Rot2::from_radians(angle);
        let b = world.create_body(desc).unwrap();
        world.attach_shape(b, ShapeDesc2d::new(rect(half))).unwrap();
        b
    }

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
        world.shift_origin(origin).unwrap();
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

    // -------------------------------------------------------------------------
    // Wave 3 Audit Regressions (Groups 1..=6, 2D)
    // -------------------------------------------------------------------------

    #[test]
    fn r1_enhanced_edges_floor_curb_gap_and_2d_sweep_parity_2d() {
        // 1A. Floor (x in [-6.5, 3.5]) + vertical curb blocking with enhanced_internal_edge_removal.
        let mut world = World2d::new();
        static_box(&mut world, Vec2::new(-1.5, -0.25), Vec2::new(5.0, 0.25));
        static_box(&mut world, Vec2::new(1.5, 0.125), Vec2::new(0.5, 0.125));
        // Separated platforms with real 0.8 m gap: x in [5, 7] and x in [7.8, 10], top y = 0.
        static_box(&mut world, Vec2::new(6.0, -0.5), Vec2::new(1.0, 0.5));
        static_box(&mut world, Vec2::new(8.9, -0.5), Vec2::new(1.1, 0.5));
        // One-way platform over coplanar floor at x in [-6, -2], y = 1.5.
        let ow_body = world
            .create_body(BodyDesc2d::static_at(Vec2::new(-4.0, 1.4)))
            .unwrap();
        let ow_shape = world
            .attach_shape(ow_body, ShapeDesc2d::new(rect(Vec2::new(2.0, 0.1))))
            .unwrap();
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();

        let settings = CharacterSettings2d {
            enhanced_internal_edge_removal: true,
            ..Default::default()
        };
        let no_stairs = UpdateSettings {
            walk_stairs: false,
            stick_to_floor: true,
        };
        let mut ch = CharacterVirtual2d::new(settings.clone(), Vec2::new(0.4, 0.82)).unwrap();
        let mut cmds = baryx_2d::CommandBuffer2d::default();
        for tick in 0..40 {
            cmds.clear(0);
            ch.set_relative_velocity(Vec2::new(5.0, 0.0)).unwrap();
            ch.extended_update(DT, GRAVITY, no_stairs, &query, &mut cmds)
                .unwrap();
            assert!(
                ch.position().x < 0.75,
                "2D vertical curb was erased at tick {tick}: pos={:?}",
                ch.position()
            );
        }

        // Separated gap blocking in 2D.
        let mut gap_ch = CharacterVirtual2d::new(settings.clone(), Vec2::new(7.42, 0.65)).unwrap();
        for tick in 0..25 {
            cmds.clear(0);
            gap_ch.set_linear_velocity(Vec2::new(4.0, 0.0)).unwrap();
            gap_ch
                .extended_update(
                    DT,
                    Vec2::ZERO,
                    UpdateSettings {
                        walk_stairs: false,
                        stick_to_floor: false,
                    },
                    &query,
                    &mut cmds,
                )
                .unwrap();
            assert!(
                gap_ch.position().x < 7.55,
                "2D separated platform lip was erased at tick {tick}: pos={:?}",
                gap_ch.position()
            );
        }

        // 2D sweep `grazes_support` preserves one-way passage rules (jump up through one-way platform).
        let mut ow = OneWaySurfaces2d::default();
        ow.insert(
            ow_shape,
            OneWaySurface2d {
                normal: Vec2::Y,
                tolerance: 0.05,
            },
            Rot2::IDENTITY,
        )
        .unwrap();
        let mut ow_ch = CharacterVirtual2d::new(settings, Vec2::new(-4.0, 0.82))
            .unwrap()
            .with_one_way_surfaces(ow);
        ow_ch.refresh_contacts(&query).unwrap();
        ow_ch.set_relative_velocity(Vec2::new(0.0, 7.5)).unwrap();
        for _ in 0..25 {
            cmds.clear(0);
            ow_ch
                .extended_update(DT, GRAVITY, UpdateSettings::default(), &query, &mut cmds)
                .unwrap();
        }
        assert!(
            ow_ch.position().y > 2.0,
            "2D one-way jump-through broke with enhanced edges: y={}",
            ow_ch.position().y
        );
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
    fn r3_turntable_nonzero_omega_and_zeroing_2d() {
        struct ZeroSpinListener2d(BodyId);
        impl CharacterContactListener<Vec2, Vec2> for ZeroSpinListener2d {
            fn on_adjust_body_velocity(
                &mut self,
                contact: &CharacterContact2d,
                linear_velocity: &mut Vec2,
                angular_velocity: &mut f32,
            ) {
                if contact.body == self.0 {
                    *linear_velocity = Vec2::ZERO;
                    *angular_velocity = 0.0;
                }
            }
        }

        struct BoostSpinListener2d {
            body: BodyId,
            extra_omega: f32,
        }
        impl CharacterContactListener<Vec2, Vec2> for BoostSpinListener2d {
            fn on_adjust_body_velocity(
                &mut self,
                contact: &CharacterContact2d,
                _linear_velocity: &mut Vec2,
                angular_velocity: &mut f32,
            ) {
                if contact.body == self.body {
                    *angular_velocity += self.extra_omega;
                }
            }
        }

        let mut world = World2d::new();
        // Kinematic platform centered at (0, -2.0) rotating at omega = 0.3 rad/s around +Z.
        let wheel = world
            .create_body(BodyDesc2d::kinematic_at(Vec2::new(0.0, -2.0)))
            .unwrap();
        world
            .attach_shape(
                wheel,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d {
                    center: Vec2::ZERO,
                    radius: 2.0,
                })),
            )
            .unwrap();
        world.set_body_velocity(wheel, Vec2::ZERO, 0.3).unwrap();
        world.sync_queries().unwrap();

        // 1. Zeroing `*lin = 0; *ang = 0;` yields exact 0 velocity (no phantom -omega x r!).
        let mut frozen =
            CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.82)).unwrap();
        let mut zero_l = ZeroSpinListener2d(wheel);
        let mut cmds = baryx_2d::CommandBuffer2d::default();
        frozen
            .refresh_contacts_with(&world.query_view().unwrap(), &[], &mut zero_l)
            .unwrap();
        assert_eq!(frozen.ground_velocity(), Vec2::ZERO);
        for _ in 0..10 {
            cmds.clear(0);
            frozen.set_relative_velocity(Vec2::ZERO).unwrap();
            frozen
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &world.query_view().unwrap(),
                    &[],
                    &mut zero_l,
                    &mut cmds,
                )
                .unwrap();
        }
        assert!(
            (frozen.position() - Vec2::new(0.0, 0.82)).length() < 5e-3,
            "2D zeroed spinning platform drifted: pos={:?}",
            frozen.position()
        );

        // 2. Composing non-zero omega (+0.3 + 0.3 = 0.6 rad/s CCW around (0, -2.0)):
        //    at top (arm = (0, 2.82)), CCW moves character in -X by ~2.82 * 0.6 * dt per tick!
        let mut rider =
            CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.82)).unwrap();
        let mut boost_l = BoostSpinListener2d {
            body: wheel,
            extra_omega: 0.3,
        };
        rider
            .refresh_contacts_with(&world.query_view().unwrap(), &[], &mut boost_l)
            .unwrap();
        // Verify contact velocity matches total omega 0.6 * (-arm.y, arm.x) = (-1.2, 0.0) at witness (0, 0)!
        assert!(
            abs_f32(rider.ground_velocity().x - (-1.2)) < 0.05,
            "2D composed omega contact velocity mismatch: {:?}",
            rider.ground_velocity()
        );
        for _ in 0..15 {
            world.sync_queries().unwrap();
            cmds.clear(0);
            rider.set_relative_velocity(Vec2::ZERO).unwrap();
            rider
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &world.query_view().unwrap(),
                    &[],
                    &mut boost_l,
                    &mut cmds,
                )
                .unwrap();
            world.step_with_scheduler(DT, &InlineScheduler).unwrap();
        }
        // Single combined 0.6 rad/s CCW arc from top moves character left (-X) cleanly!
        assert!(
            rider.position().x < -0.35,
            "2D non-zero omega turntable did not carry character along arc: pos={:?}",
            rider.position()
        );
    }

    #[test]
    fn r4_contact_solve_nan_rejection_and_steep_override_2d() {
        struct NanSolve2d;
        impl CharacterContactListener<Vec2, Vec2> for NanSolve2d {
            fn on_contact_solve(
                &mut self,
                _contact: &CharacterContact2d,
                _character_velocity: Vec2,
                new_character_velocity: &mut Vec2,
            ) {
                *new_character_velocity = Vec2::splat(f32::NAN);
            }
        }
        struct SteepClimb2d {
            ramp: BodyId,
            calls: u32,
        }
        impl CharacterContactListener<Vec2, Vec2> for SteepClimb2d {
            fn on_contact_solve(
                &mut self,
                contact: &CharacterContact2d,
                _character_velocity: Vec2,
                new_character_velocity: &mut Vec2,
            ) {
                if contact.body == self.ramp {
                    let n = contact.surface_normal;
                    let target = Vec2::new(2.0, 3.5);
                    *new_character_velocity = (target - n * target.dot(n)).flush_subnormal();
                    self.calls += 1;
                }
            }
        }

        let mut world = World2d::new();
        static_box(&mut world, Vec2::new(0.0, -0.25), Vec2::new(15.0, 0.25));
        let ramp = static_box_rot(
            &mut world,
            Vec2::new(2.0, 1.5),
            60.0_f32.to_radians(),
            Vec2::new(3.0, 0.2),
        );
        world.sync_queries().unwrap();
        let query = world.query_view().unwrap();

        let mut p_nan =
            CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 0.82)).unwrap();
        let mut cmds = baryx_2d::CommandBuffer2d::default();
        p_nan.set_linear_velocity(Vec2::new(0.0, -1.0)).unwrap();
        assert_eq!(
            p_nan
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings::default(),
                    &query,
                    &[],
                    &mut NanSolve2d,
                    &mut cmds,
                )
                .unwrap_err(),
            PhysicsError::NonFinite
        );

        let mut climber =
            CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.45, 0.82)).unwrap();
        let mut l = SteepClimb2d { ramp, calls: 0 };
        let start = climber.position();
        for _ in 0..35 {
            cmds.clear(0);
            climber.set_linear_velocity(Vec2::new(3.0, 0.0)).unwrap();
            climber
                .extended_update_with(
                    DT,
                    GRAVITY,
                    UpdateSettings {
                        walk_stairs: false,
                        stick_to_floor: false,
                    },
                    &query,
                    &[],
                    &mut l,
                    &mut cmds,
                )
                .unwrap();
        }
        assert!(l.calls > 5);
        assert!(
            climber.position().x > start.x + 0.5 && climber.position().y > start.y + 0.6,
            "2D steep-slope override wiped out: start={start:?}, end={:?}",
            climber.position()
        );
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
