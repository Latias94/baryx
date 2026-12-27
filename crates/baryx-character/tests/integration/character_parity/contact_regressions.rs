#[cfg(feature = "2d")]
mod d2 {
    use super::super::d2::*;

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
}

#[cfg(feature = "3d")]
mod d3 {
    use super::super::d3::*;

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
}
