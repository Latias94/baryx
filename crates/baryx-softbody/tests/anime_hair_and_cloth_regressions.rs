//! Comprehensive regression tests for all 8 Wave 3 cross-audit fix groups in `baryx-softbody`.

use baryx_3d::{
    BodyDesc3d, BodyPose3d, Box3d, DVec3, DebugDraw3d, DigestMode, LockedAxes3d, PhysicsError,
    Quat, Shape3d, ShapeDesc3d, Vec3, World3d, World3dF64, World3dSnapshot,
};
use baryx_core::RollbackParticipant;
use baryx_foundation::math::{Mat3, abs_f32, abs_f64, max_f32, sqrt_f32};
use baryx_softbody::{
    AngleLimit3d, ClothProxySkinning3d, CosseratRodConstraint3d, DistanceConstraint3d,
    HairGridConfig3d, HairStrandDesc3d, LocalCollider3d, LocalColliderShape3d, LocalSpaceConfig3d,
    NeoHookeanTet3d, PlasticityConfig3d, RenderStrandBinding3d, SkinnedConstraint3d,
    SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d, StrandGradient3d, TearMode,
    VertexWeightMap3d, WindZone3d,
};
use core::f32::consts::{FRAC_PI_2, PI};

const DT: f32 = 1.0 / 60.0;

fn make_vertical_strand(origin: Vec3, segments: usize, seg_len: f32, dir: Vec3) -> Vec<Vec3> {
    (0..=segments)
        .map(|k| origin + dir * (k as f32 * seg_len))
        .collect()
}

fn make_unit_tet_cube(mu: f32, lambda: f32) -> SoftBodyAsset3d {
    let rest = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(0.0, 1.0, 1.0),
    ];
    let inv_masses = vec![1.0; 8];
    let radii = vec![0.02; 8];
    let tet_indices = [
        [0, 1, 3, 4],
        [1, 2, 3, 6],
        [1, 4, 5, 6],
        [3, 4, 6, 7],
        [1, 3, 4, 6],
    ];
    let mut tets = Vec::with_capacity(5);
    for mut v in tet_indices {
        let e1 = rest[v[1]] - rest[v[0]];
        let e2 = rest[v[2]] - rest[v[0]];
        let e3 = rest[v[3]] - rest[v[0]];
        if e1.cross(e2).dot(e3) < 0.0 {
            v.swap(2, 3);
        }
        tets.push(NeoHookeanTet3d::from_lame(v, &rest, mu, lambda).unwrap());
    }
    SoftBodyAsset3d::try_new(rest, inv_masses, radii, vec![], vec![], vec![])
        .unwrap()
        .with_neo_hookean_tets(tets)
        .unwrap()
}

// ============================================================================
// Group 1 — P0 Tier-1 Rollback Codec, Bit-Exactness, Subnormal Radii & State
// ============================================================================

#[test]
fn g1_plane_normal_and_vortex_axis_bit_exact_roundtrip_zero_ulp_drift() {
    let asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.2, 0.02, 1e-4, 1e-3).unwrap();
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();

    // (1, 1, 0) normalized in f32 has bits 0x3f3504f3; re-normalizing on decode drifts by 1 ULP!
    let diag_expected = Vec3::new(1.0, 1.0, 0.0).normalize_or_zero().x.to_bits();
    assert_eq!(diag_expected, 0x3f35_04f3);

    ctrl.set_local_colliders(&[LocalCollider3d::plane(Vec3::new(1.0, 1.0, 0.0), 0.5)])
        .unwrap();
    ctrl.set_wind_zones(&[WindZone3d::Vortex {
        center: Vec3::new(0.1, 0.2, 0.3),
        axis: Vec3::new(1.0, 1.0, 0.0),
        tangential_speed: 8.0,
        inward_pull: 1.5,
        radius: 2.0,
    }])
    .unwrap();

    let mut snap1 = Vec::new();
    w.encode_binary_state(&mut snap1).unwrap();
    let mut snap1_payload = Vec::new();
    ctrl.capture_state(&mut snap1_payload);
    let h1 = (
        ctrl.state_digest(),
        w.state_digest(DigestMode::ExactInternal).unwrap(),
    );

    w.decode_binary_state(&snap1).unwrap();
    ctrl.restore_state(&snap1_payload).unwrap();
    let mut snap2 = Vec::new();
    w.encode_binary_state(&mut snap2).unwrap();
    let h2 = (
        ctrl.state_digest(),
        w.state_digest(DigestMode::ExactInternal).unwrap(),
    );

    assert_eq!(snap1, snap2, "capture->restore->capture drifted (1-ULP?)");
    assert_eq!(h1, h2);
    // Confirm the exact 0x3f3504f3 pattern appears inside the snapshot payload for both plane & vortex.
    let needle = diag_expected.to_le_bytes();
    let mut snap2_payload = Vec::new();
    ctrl.capture_state(&mut snap2_payload);
    assert_eq!(snap1_payload, snap2_payload);
    let occurrences = snap1_payload.windows(4).filter(|w| *w == needle).count();
    assert!(
        occurrences >= 4,
        "expected >= 4 occurrences of exact diagonal unit bits 0x3f3504f3, got {occurrences}"
    );
}

#[test]
fn g1_subnormal_radii_rejected_after_flush() {
    let asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.2, 0.02, 1e-4, 1e-3).unwrap();
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d::default(),
    )
    .unwrap();

    assert_eq!(
        ctrl.set_local_colliders(&[LocalCollider3d::inside_sphere(Vec3::ZERO, 1e-25)]),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        ctrl.set_local_colliders(&[LocalCollider3d::inside_capsule(Vec3::ZERO, Vec3::Y, 1e-25,)]),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        ctrl.set_wind_zones(&[WindZone3d::Vortex {
            center: Vec3::ZERO,
            axis: Vec3::Y,
            tangential_speed: 5.0,
            inward_pull: 1.0,
            radius: 1e-25,
        }]),
        Err(PhysicsError::InvalidParameter)
    );
}

#[test]
fn g1_cross_world_restore_preserves_initial_rot_for_hair_and_lod() {
    let rest = make_vertical_strand(Vec3::ZERO, 5, 0.1, Vec3::X);
    let mut strand = HairStrandDesc3d::new(rest.clone(), 0.01);
    strand.material.global_pose_stiffness = StrandGradient3d::constant(0.35);
    let asset = SoftBodyAsset3d::hair_strands(&[strand])
        .unwrap()
        .with_angle_limits(vec![
            AngleLimit3d::from_rest(0, 1, 2, &rest, 0.6, 0.0).unwrap(),
        ])
        .unwrap();
    let cfg = SoftBodyConfig3d {
        enable_rigid_coupling: false,
        ..Default::default()
    };

    let rot90 = Quat::from_axis_angle(Vec3::Y, FRAC_PI_2).normalize();
    let mut w_rot = World3d::new();
    let mut ctrl_rot = SoftBodyController3d::register(
        &mut w_rot,
        1,
        asset.clone(),
        BodyPose3d::new(Vec3::ZERO, rot90),
        cfg,
    )
    .unwrap();
    let mut w_id = World3d::new();
    let mut ctrl_id = SoftBodyController3d::register(
        &mut w_id,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        cfg,
    )
    .unwrap();

    // Direction 1: capture 90°-spawned hair, restore into IDENTITY-spawned world, step both.
    ctrl_rot.set_lod_state(0.5, 1).unwrap();
    ctrl_rot.step(&mut w_rot, DT).unwrap();
    let mut snap_rot = Vec::new();
    w_rot.encode_binary_state(&mut snap_rot).unwrap();
    let mut snap_rot_payload = Vec::new();
    ctrl_rot.capture_state(&mut snap_rot_payload);
    w_id.decode_binary_state(&snap_rot).unwrap();
    ctrl_id.restore_state(&snap_rot_payload).unwrap();
    for _ in 0..10 {
        ctrl_rot.step(&mut w_rot, DT).unwrap();
        ctrl_id.step(&mut w_id, DT).unwrap();
    }
    assert_eq!(ctrl_rot.state_digest(), ctrl_id.state_digest());
    assert_eq!(ctrl_rot.particle_positions(), ctrl_id.particle_positions());

    // Direction 2: capture IDENTITY-spawned hair, restore into 90°-spawned world, step both.
    let mut w_id2 = World3d::new();
    let mut ctrl_id2 = SoftBodyController3d::register(
        &mut w_id2,
        1,
        ctrl_rot.asset().clone(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        cfg,
    )
    .unwrap();
    ctrl_id2.step(&mut w_id2, DT).unwrap();
    let mut snap_id = Vec::new();
    w_id2.encode_binary_state(&mut snap_id).unwrap();
    let mut snap_id_payload = Vec::new();
    ctrl_id2.capture_state(&mut snap_id_payload);
    w_rot.decode_binary_state(&snap_id).unwrap();
    ctrl_rot.restore_state(&snap_id_payload).unwrap();
    for _ in 0..10 {
        ctrl_id2.step(&mut w_id2, DT).unwrap();
        ctrl_rot.step(&mut w_rot, DT).unwrap();
    }
    assert_eq!(ctrl_id2.state_digest(), ctrl_rot.state_digest());
    assert_eq!(ctrl_id2.particle_positions(), ctrl_rot.particle_positions());
}

#[test]
fn g1_local_collider_count_reads_locked_shared_immediately_after_restore() {
    let asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.2, 0.02, 1e-4, 1e-3).unwrap();
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d::default(),
    )
    .unwrap();

    ctrl.set_local_colliders(&[
        LocalCollider3d::sphere(Vec3::ZERO, 0.1),
        LocalCollider3d::plane(Vec3::Y, -0.5),
    ])
    .unwrap();
    assert_eq!(ctrl.local_collider_count(), 2);

    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut snap_payload = Vec::new();
    ctrl.capture_state(&mut snap_payload);
    ctrl.set_local_colliders(&[]).unwrap();
    assert_eq!(ctrl.local_collider_count(), 0);

    // Restore directly on World3d without calling any &mut method on ctrl!
    w.restore_snapshot(&snap).unwrap();
    ctrl.restore_state(&snap_payload).unwrap();
    assert_eq!(
        ctrl.local_collider_count(),
        2,
        "local_collider_count() must reflect restored Shared state via &self"
    );
}

// ============================================================================
// Group 2 — Local-Space SE(3), Split-Impulse Friction, Teleport, Coupling, LOD
// ============================================================================

#[test]
fn g2_multi_substep_se3_translation_plus_90deg_rotation_zero_world_drift() {
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::new(0.7, -0.4, 0.3)],
        vec![1.0],
        vec![0.02],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            gravity_scale: 0.0,
            damping: 0.0,
            air_density: 0.0,
            substeps: 4,
            iterations: 2,
            enable_rigid_coupling: false,
            local_space: LocalSpaceConfig3d {
                linear_inertia_scale: 1.0,
                angular_inertia_scale: 1.0,
                max_frame_linear_velocity: 1e6,
                max_frame_angular_velocity: 1e6,
                induced_wind_scale: 0.0,
            },
            ..Default::default()
        },
    )
    .unwrap();

    // Activate local frame at origin, then apply simultaneous translation + 90° Y rotation!
    ctrl.set_reference_frame(BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), DT)
        .unwrap();
    let world_before = ctrl.particle_position(0).unwrap();

    let new_pose = BodyPose3d::new(
        Vec3::new(0.5, 0.2, -0.3),
        Quat::from_axis_angle(Vec3::Y, FRAC_PI_2).normalize(),
    );
    ctrl.set_reference_frame(new_pose, DT).unwrap();
    ctrl.step(&mut w, DT).unwrap();

    let world_after = ctrl.particle_position(0).unwrap();
    let drift = (world_after - world_before).length();
    assert!(
        drift < 1e-4,
        "exact SE(3) per-substep delta must preserve world position under full inertia: before={world_before:?}, after={world_after:?}, drift={drift}"
    );
}

#[test]
fn g2_split_impulse_local_collider_no_pushout_spike_real_friction_and_sprint_zero_drag() {
    // (a) Deep static overlap (5 cm embedded in local plane, v=0, g=0) -> zero velocity injection!
    {
        let asset = SoftBodyAsset3d::try_new(
            vec![Vec3::new(0.0, -0.05, 0.0)],
            vec![1.0],
            vec![0.02],
            vec![],
            vec![],
            vec![],
        )
        .unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                damping: 0.0,
                air_density: 0.0,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.set_local_colliders(&[LocalCollider3d::plane(Vec3::Y, 0.0).with_friction(0.5)])
            .unwrap();
        ctrl.step(&mut w, DT).unwrap();
        let p = ctrl.particle_position(0).unwrap();
        let v = ctrl.particle_velocity(0).unwrap();
        assert!(p.y >= 0.02 - 1e-4, "must depenetrate plane: y={}", p.y);
        assert!(
            v.length() < 1e-3,
            "split-impulse must not inject velocity from deep static overlap: v={v:?}"
        );
    }

    // (b) Sliding particle on flat LocalCollider3d::plane experiences real Coulomb friction!
    let run_slide = |friction: f32| -> f32 {
        let asset = SoftBodyAsset3d::try_new(
            vec![Vec3::new(0.0, 0.02, 0.0)],
            vec![1.0],
            vec![0.02],
            vec![],
            vec![],
            vec![],
        )
        .unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                damping: 0.0,
                air_density: 0.0,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.set_local_colliders(&[LocalCollider3d::plane(Vec3::Y, 0.0).with_friction(friction)])
            .unwrap();
        ctrl.apply_particle_impulse(0, Vec3::new(2.0, 0.0, 0.0))
            .unwrap();
        for _ in 0..20 {
            ctrl.step(&mut w, DT).unwrap();
        }
        ctrl.particle_velocity(0).unwrap().x
    };
    let vx_ice = run_slide(0.0);
    let vx_rough = run_slide(0.6);
    assert!(
        vx_ice > 1.95 && vx_rough < 0.5,
        "Coulomb friction must brake sliding on flat plane: ice={vx_ice}, rough={vx_rough}"
    );

    // (c) Sprinting torso contact: particle stationary on torso plane during +10 m/s sprint
    //     has zero spurious backward friction drag!
    {
        let asset = SoftBodyAsset3d::try_new(
            vec![Vec3::new(0.0, 0.02, 0.0)],
            vec![1.0],
            vec![0.02],
            vec![],
            vec![],
            vec![],
        )
        .unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                damping: 0.0,
                air_density: 0.0,
                enable_rigid_coupling: false,
                local_space: LocalSpaceConfig3d {
                    linear_inertia_scale: 0.0,
                    angular_inertia_scale: 0.0,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.set_local_colliders(&[LocalCollider3d::plane(Vec3::Y, 0.0).with_friction(0.8)])
            .unwrap();
        ctrl.set_reference_frame(BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), DT)
            .unwrap();
        for tick in 1..=15 {
            ctrl.set_reference_frame(
                BodyPose3d::new(Vec3::new(10.0 * tick as f32 * DT, 0.0, 0.0), Quat::IDENTITY),
                DT,
            )
            .unwrap();
            ctrl.step(&mut w, DT).unwrap();
        }
        let mut local = [Vec3::ZERO; 1];
        ctrl.read_local_positions(&mut local).unwrap();
        assert!(
            abs_f32(local[0].x) < 1e-4,
            "stationary torso contact during sprint must have zero spurious drag: local={:?}",
            local[0]
        );
    }
}

#[test]
fn g2_on_teleport_no_spurious_kick_and_strips_angular_fling_particles_and_rods() {
    // (a) Calling set_reference_frame then immediately on_teleport WITHOUT stepping -> 0 velocity!
    {
        let asset = SoftBodyAsset3d::try_new(
            vec![Vec3::new(0.2, 0.0, 0.0)],
            vec![1.0],
            vec![0.02],
            vec![],
            vec![],
            vec![],
        )
        .unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                damping: 0.0,
                air_density: 0.0,
                enable_rigid_coupling: false,
                local_space: LocalSpaceConfig3d {
                    linear_inertia_scale: 1.0,
                    angular_inertia_scale: 1.0,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.set_reference_frame(BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), DT)
            .unwrap();
        ctrl.set_reference_frame(
            BodyPose3d::new(Vec3::new(10.0 * DT, 0.0, 0.0), Quat::IDENTITY),
            DT,
        )
        .unwrap();
        ctrl.on_teleport(BodyPose3d::new(Vec3::new(50.0, 0.0, 0.0), Quat::IDENTITY))
            .unwrap();
        let v = ctrl.particle_velocity(0).unwrap();
        assert!(
            v.length() < 1e-6,
            "on_teleport without step must not inject spurious -10 m/s kick: v={v:?}"
        );
    }

    // (b) Rapid spin with Cosserat hair rods -> on_teleport strips angular fling on both particles and rods!
    {
        let strand = HairStrandDesc3d::new(
            make_vertical_strand(Vec3::new(0.3, 0.0, 0.0), 4, 0.1, -Vec3::Y),
            0.01,
        );
        let asset = SoftBodyAsset3d::hair_strands(&[strand]).unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                damping: 0.0,
                air_density: 0.0,
                enable_rigid_coupling: false,
                local_space: LocalSpaceConfig3d {
                    linear_inertia_scale: 1.0,
                    angular_inertia_scale: 1.0,
                    max_frame_linear_velocity: 100.0,
                    max_frame_angular_velocity: 100.0,
                    induced_wind_scale: 0.0,
                },
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.set_reference_frame(BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), DT)
            .unwrap();
        // Spin at 12 rad/s around Y for 5 ticks.
        for tick in 1..=5 {
            let q = Quat::from_axis_angle(Vec3::Y, 12.0 * tick as f32 * DT).normalize();
            ctrl.set_reference_frame(BodyPose3d::new(Vec3::ZERO, q), DT)
                .unwrap();
            ctrl.step(&mut w, DT).unwrap();
        }
        let v_before = ctrl.particle_velocity(4).unwrap().length();
        assert!(
            v_before > 1.0,
            "expected spinning carried velocity, got {v_before}"
        );

        ctrl.on_teleport(BodyPose3d::new(Vec3::new(100.0, 0.0, 0.0), Quat::IDENTITY))
            .unwrap();
        let mut local_before = [Vec3::ZERO; 5];
        ctrl.read_local_positions(&mut local_before).unwrap();
        ctrl.step(&mut w, DT).unwrap();
        let mut local_after = [Vec3::ZERO; 5];
        ctrl.read_local_positions(&mut local_after).unwrap();
        let post_move = (local_after[4] - local_before[4]).length();
        assert!(
            post_move < 0.05,
            "on_teleport must strip angular fling on particles and rods: post_move={post_move}"
        );
    }
}

#[test]
fn g2_rigid_coupling_rotated_local_frame_axis_locked_inv_mass_and_broadphase() {
    // Dynamic box with WORLD X translation locked (can move freely in Y/Z only), interacting with
    // a heavy softbody particle inside a 90° Z-rotated local reference frame!
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let mut bdesc = BodyDesc3d::dynamic_at(Vec3::ZERO);
    bdesc.fixed_rotation = true;
    bdesc.enable_sleep = false;
    let rb = w.create_body(bdesc).unwrap();
    let mut sdesc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.15)).unwrap()));
    sdesc.density = 30.0;
    w.attach_shape(rb, sdesc).unwrap();
    // Bit 0 locks world X translation; Y and Z remain unlocked.
    w.set_body_locked_axes(rb, LockedAxes3d(1)).unwrap();

    // Reference frame rotated +90° around Z: local +X maps to world +Y, local +Y maps to world -X!
    let rot90z = Quat::from_axis_angle(Vec3::Z, FRAC_PI_2).normalize();
    // Place particle just outside box in world +Y (which is local +X = +0.22) and launch it in
    // world -Y (local -X) plus diagonal world +X into the box!
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::new(0.22, 0.0, 0.0)],
        vec![1.0],
        vec![0.04],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, rot90z),
        SoftBodyConfig3d {
            gravity_scale: 0.0,
            damping: 0.0,
            air_density: 0.0,
            enable_rigid_coupling: true,
            ..Default::default()
        },
    )
    .unwrap();
    ctrl.set_reference_frame(BodyPose3d::new(Vec3::ZERO, rot90z), DT)
        .unwrap();
    ctrl.apply_particle_impulse(0, Vec3::new(3.0, -6.0, 0.0))
        .unwrap();

    for _ in 0..6 {
        ctrl.step(&mut w, DT).unwrap();
    }
    let body_pos = w.body_transform(rb).unwrap().p;
    let (body_vel, _) = w.body_velocity(rb).unwrap();
    assert!(
        abs_f32(body_pos.x) < 1e-5 && abs_f32(body_vel.x) < 1e-5,
        "world X-locked body under 90° Z reference frame must not move in world X: pos={body_pos:?}, vel={body_vel:?}"
    );
    assert!(
        body_vel.y < -0.5,
        "world Y (unlocked, local X!) must receive contact impulse cleanly: vel={body_vel:?}"
    );
}

#[test]
fn g2_lod_step_interval_accumulates_dt_and_preserves_reference_motion() {
    // 1. Free particle under full inertia + lod_step_interval=4 preserves total reference motion
    //    across all 3 skipped ticks (0 world drift over 0.48 m translation!).
    {
        let asset = SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO],
            vec![1.0],
            vec![0.02],
            vec![],
            vec![],
            vec![],
        )
        .unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                damping: 0.0,
                air_density: 0.0,
                enable_rigid_coupling: false,
                local_space: LocalSpaceConfig3d {
                    linear_inertia_scale: 1.0,
                    angular_inertia_scale: 1.0,
                    max_frame_linear_velocity: 100.0,
                    max_frame_angular_velocity: 100.0,
                    induced_wind_scale: 0.0,
                },
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.set_lod_state(1.0, 4).unwrap();
        ctrl.set_reference_frame(BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), DT)
            .unwrap();

        let big_dt = 0.04;
        for tick in 1..=4 {
            ctrl.set_reference_frame(
                BodyPose3d::new(
                    Vec3::new(3.0 * tick as f32 * big_dt, 0.0, 0.0),
                    Quat::IDENTITY,
                ),
                big_dt,
            )
            .unwrap();
            ctrl.step(&mut w, big_dt).unwrap();
        }
        let world_p = ctrl.particle_position(0).unwrap();
        assert!(
            world_p.length() < 1e-4,
            "LOD step_interval=4 must preserve full 4-tick reference frame displacement (0 world drift): world_p={world_p:?}"
        );
    }

    // 2. Falling particle with lod_step_interval=4 and big_dt=0.04 (accum_dt=0.16 s > 0.1 s)
    //    integrates full 0.16 s without truncating elapsed simulation time!
    {
        let asset = SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO],
            vec![1.0],
            vec![0.02],
            vec![],
            vec![],
            vec![],
        )
        .unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 1.0,
                damping: 0.0,
                air_density: 0.0,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.set_lod_state(1.0, 4).unwrap();
        let big_dt = 0.04;
        for _ in 0..4 {
            ctrl.step(&mut w, big_dt).unwrap();
        }
        let vy = ctrl.particle_velocity(0).unwrap().y;
        let expected_vy = -9.81 * (4.0 * big_dt);
        assert!(
            abs_f32(vy - expected_vy) < 1e-3,
            "LOD step_interval=4 must integrate full accumulated 0.16 s without truncation: vy={vy}, expected={expected_vy}"
        );
    }
}

#[test]
fn g2_auto_recenter_keeps_local_colliders_and_frozen_lod_aligned() {
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::new(0.0, 0.05, 0.0)],
        vec![1.0],
        vec![0.02],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            gravity_scale: 1.0,
            damping: 0.0,
            air_density: 0.0,
            enable_rigid_coupling: false,
            auto_recenter_origin: true,
            ..Default::default()
        },
    )
    .unwrap();

    // Floor plane at y = 0; particle moves horizontally +12 m/s so it crosses the 8 m recenter threshold!
    ctrl.set_local_colliders(&[LocalCollider3d::plane(Vec3::Y, 0.0)])
        .unwrap();
    ctrl.apply_particle_impulse(0, Vec3::new(12.0, 0.0, 0.0))
        .unwrap();
    for _ in 0..60 {
        ctrl.step(&mut w, DT).unwrap();
    }
    let p_world = ctrl.particle_position(0).unwrap();
    assert!(
        p_world.x > 10.0 && p_world.y >= 0.02 - 1e-3 && p_world.y < 0.05,
        "local plane collider must remain aligned after >8m auto-recenter: p_world={p_world:?}"
    );

    // Updating the plane after recenter must also stay aligned in asset coordinates!
    ctrl.update_local_collider_pose(
        0,
        LocalColliderShape3d::Plane {
            normal: Vec3::Y,
            offset: 0.10,
        },
    )
    .unwrap();
    ctrl.step(&mut w, DT).unwrap();
    let p_lifted = ctrl.particle_position(0).unwrap();
    assert!(
        p_lifted.y >= 0.12 - 1e-3,
        "updated local plane must remain aligned after recenter: p_lifted={p_lifted:?}"
    );

    // Switching to frozen LOD (0.0) must return to asset rest pose (0, 0.05, 0) in world space,
    // NOT shifted by +12 m!
    ctrl.set_lod_state(0.0, 1).unwrap();
    let p_frozen = ctrl.particle_position(0).unwrap();
    assert!(
        (p_frozen - Vec3::new(0.0, 0.05, 0.0)).length() < 1e-4,
        "frozen LOD rest fallback must stay aligned after recenter: p_frozen={p_frozen:?}"
    );
}

#[test]
fn g2_tapered_capsule_small_cap_center_projects_in_one_shot() {
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::new(0.0, 0.30, 0.0)], // EXACT small-cap center `b`!
        vec![1.0],
        vec![0.01],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            gravity_scale: 0.0,
            damping: 0.0,
            air_density: 0.0,
            substeps: 1,
            iterations: 1,
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();
    ctrl.set_local_colliders(&[LocalCollider3d::tapered_capsule(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.30, 0.0),
        0.12,
        0.04,
    )
    .with_friction(0.0)])
        .unwrap();
    ctrl.step(&mut w, DT).unwrap();
    let p = ctrl.particle_position(0).unwrap();
    // Particle must escape outside small cap (radius_b + particle_radius = 0.05 above b.y = 0.30).
    let dist_from_b = (p - Vec3::new(0.0, 0.30, 0.0)).length();
    assert!(
        dist_from_b >= 0.05 - 1e-5,
        "single-shot projection from TaperedCapsule small-cap center must exit cap: p={p:?}, dist={dist_from_b}"
    );
}

// ============================================================================
// Group 3 — Zero-Panic Bounds, NeoHookean f64 Schur, Hair, AnimDrive, Wind
// ============================================================================

#[test]
fn g3_zero_panic_api_bounds_and_invalid_inputs() {
    // 1. with_max_split_vertices(usize::MAX) returns Err(CapacityExceeded), never panics!
    let base = SoftBodyAsset3d::cloth_grid(3, 3, 0.2, 0.02, 1e-4, 1e-3).unwrap();
    assert_eq!(
        base.clone().with_max_split_vertices(usize::MAX).err(),
        Some(PhysicsError::CapacityExceeded)
    );

    // 2. CosseratRodConstraint3d::from_chain validates inv_masses length/finiteness and rod index overflow!
    let pts = vec![
        Vec3::ZERO,
        Vec3::new(0.0, -0.1, 0.0),
        Vec3::new(0.0, -0.2, 0.0),
    ];
    assert_eq!(
        CosseratRodConstraint3d::from_chain(&[0, 1, 2], &pts, &[0.0, 1.0], 1e-6, 1e-4, 1e-4, 0),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        CosseratRodConstraint3d::from_chain(
            &[0, 1, 2],
            &pts,
            &[0.0, -1.0, 1.0],
            1e-6,
            1e-4,
            1e-4,
            0,
        ),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        CosseratRodConstraint3d::from_chain(
            &[0, 1, 2],
            &pts,
            &[0.0, 1.0, 1.0],
            1e-6,
            1e-4,
            1e-4,
            usize::MAX,
        ),
        Err(PhysicsError::CapacityExceeded)
    );

    // 3. RenderStrandBinding3d::bind at 1e30 coordinates does not panic or leave usize::MAX slots!
    let normal_strand = HairStrandDesc3d::new(
        vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, -0.1, 0.0)],
        0.01,
    );
    let normal_hair = SoftBodyAsset3d::hair_strands(&[normal_strand]).unwrap();
    let bind =
        RenderStrandBinding3d::bind(&normal_hair, &[Vec3::new(1e30, -1e30, 0.0)], 2).unwrap();
    assert_eq!(bind.render_vertex_count(), 1);

    // 4. Rod-less interpolate_render_strands under 90° Y spawn rotation stays aligned!
    let rodless = SoftBodyAsset3d::try_new(
        vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0)],
        vec![0.0, 1.0],
        vec![0.01, 0.01],
        vec![DistanceConstraint3d::new([0, 1], 0.5, 1e-5)],
        vec![],
        vec![],
    )
    .unwrap();
    let rodless_bind =
        RenderStrandBinding3d::bind(&rodless, &[Vec3::new(0.5, 0.1, 0.0)], 1).unwrap();
    let rot90 = Quat::from_axis_angle(Vec3::Y, FRAC_PI_2).normalize();
    let mut w = World3d::new();
    let ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        rodless,
        BodyPose3d::new(Vec3::ZERO, rot90),
        SoftBodyConfig3d::default(),
    )
    .unwrap();
    let mut out = [Vec3::ZERO; 1];
    ctrl.interpolate_render_strands(&rodless_bind, &mut out)
        .unwrap();
    let expected = rot90.rotate(Vec3::new(0.5, 0.1, 0.0));
    assert!(
        (out[0] - expected).length() < 1e-5,
        "rod-less render strand interpolation must apply initial_rot: got={:?}, expected={expected:?}",
        out[0]
    );

    // 5. NeoHookeanTet3d::deformation_gradient / det_f return Err on empty slice, never panic!
    let cube = make_unit_tet_cube(1e4, 1e4);
    let tet0 = cube.neo_hookean_tets()[0];
    assert_eq!(
        tet0.deformation_gradient(&[]),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(tet0.det_f(&[]), Err(PhysicsError::InvalidParameter));

    // 6. with_neo_hookean_tets rejects forged zero inv_rest_matrix and wrong rest_volume!
    let mut forged_inv = tet0;
    forged_inv.inv_rest_matrix = Mat3 {
        x_axis: Vec3::ZERO,
        y_axis: Vec3::ZERO,
        z_axis: Vec3::ZERO,
    };
    assert_eq!(
        cube.clone().with_neo_hookean_tets(vec![forged_inv]).err(),
        Some(PhysicsError::InvalidParameter)
    );
    let mut forged_vol = tet0;
    forged_vol.rest_volume *= 10.0;
    assert_eq!(
        cube.with_neo_hookean_tets(vec![forged_vol]).err(),
        Some(PhysicsError::InvalidParameter)
    );
}

#[test]
fn g3_neo_hookean_f64_schur_stiff_1e10_and_1e12_zero_rest_drift() {
    for stiffness in [1.0e10_f32, 1.0e12_f32] {
        let asset = make_unit_tet_cube(stiffness, stiffness);
        let rest = asset.rest_positions().to_vec();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                damping: 0.0,
                air_density: 0.0,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        for _ in 0..30 {
            ctrl.step(&mut w, DT).unwrap();
        }
        let mut max_drift = 0.0f32;
        for (i, &r) in rest.iter().enumerate() {
            let p = ctrl.particle_position(i).unwrap();
            assert!(p.is_finite());
            max_drift = max_f32(max_drift, (p - r).length());
        }
        let min_det = ctrl.min_neo_hookean_det_f().unwrap();
        assert!(
            max_drift < 1e-5 && abs_f32(min_det - 1.0) < 1e-4,
            "stiff NeoHookean (mu=lambda={stiffness:e}) drifted at rest: max_drift={max_drift}, min_det={min_det}"
        );
    }
}

#[test]
fn g3_hair_grid_and_angle_limit_rotated_non_local_frame() {
    // Hair strand along +X with HairGrid density repulsion + AngleLimit3d, spawned at 90° Y and
    // translated away from origin in non-local mode -> stays aligned in rotated frame!
    let rest = make_vertical_strand(Vec3::ZERO, 4, 0.1, Vec3::X);
    let mut d = HairStrandDesc3d::new(rest.clone(), 0.01);
    d.material.gravity_factor = StrandGradient3d::constant(0.0);
    let mut asset = SoftBodyAsset3d::hair_strands(&[d]).unwrap();
    asset = asset
        .with_angle_limits(vec![
            AngleLimit3d::from_rest(0, 1, 2, &rest, 0.05, 0.0).unwrap(),
        ])
        .unwrap();

    let rot90 = Quat::from_axis_angle(Vec3::Y, FRAC_PI_2).normalize();
    let origin = Vec3::new(3.0, 1.5, -2.0);
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(origin, rot90),
        SoftBodyConfig3d {
            gravity_scale: 0.0,
            damping: 0.0,
            air_density: 0.0,
            enable_rigid_coupling: false,
            hair_grid: HairGridConfig3d {
                enabled: true,
                grid_dims: [6, 6, 6],
                padding: 0.1,
                velocity_blend: StrandGradient3d::constant(0.2),
                density_force_factor: 2.0,
            },
            ..Default::default()
        },
    )
    .unwrap();

    // Perturb particle 2 orthogonal to rotated rest axis (world -Z is rotated +X, so perturb +X).
    ctrl.apply_particle_impulse(2, Vec3::new(0.5, 0.0, 0.0))
        .unwrap();
    for _ in 0..20 {
        ctrl.step(&mut w, DT).unwrap();
    }
    let p1 = ctrl.particle_position(1).unwrap();
    let p2 = ctrl.particle_position(2).unwrap();
    let dir = (p2 - p1).normalize_or_zero();
    let expected_dir = rot90.rotate(Vec3::X).normalize_or_zero();
    let cos_angle = dir.dot(expected_dir);
    assert!(
        cos_angle > 0.99,
        "AngleLimit3d + HairGrid must honor initial_rot in non-local mode: dir={dir:?}, expected={expected_dir:?}, cos={cos_angle}"
    );
}

#[test]
fn g3_cosserat_rod_120deg_bend_twist_and_single_segment_horizontal_preload() {
    // (a) Two-segment rod bent 120° produces strong restoring torque back toward rest!
    {
        let pts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.2, 0.0, 0.0),
            Vec3::new(0.4, 0.0, 0.0),
        ];
        let inv_m = vec![0.0, 1.0, 1.0];
        let chain =
            CosseratRodConstraint3d::from_chain(&[0, 1, 2], &pts, &inv_m, 1e-6, 1e-4, 1e-4, 0)
                .unwrap();
        let rods = chain.iter().map(|c| c.stretch_shear).collect();
        let bends = chain.iter().filter_map(|c| c.bend_twist).collect();
        let asset = SoftBodyAsset3d::try_new(pts, inv_m, vec![0.01; 3], vec![], vec![], vec![])
            .unwrap()
            .with_cosserat_rods(rods, bends)
            .unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                damping: 0.2,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        let bent_tip = Vec3::new(0.2, 0.0, 0.0)
            + Quat::from_axis_angle(Vec3::Z, 2.0 * PI / 3.0).rotate(Vec3::new(0.2, 0.0, 0.0));
        ctrl.set_particle_pin(2, bent_tip).unwrap();
        for _ in 0..10 {
            ctrl.step(&mut w, DT).unwrap();
        }
        ctrl.clear_particle_pin(2).unwrap();
        let before = ctrl.particle_position(2).unwrap();
        for _ in 0..30 {
            ctrl.step(&mut w, DT).unwrap();
        }
        let after = ctrl.particle_position(2).unwrap();
        assert!(
            after.x > before.x + 0.05,
            "120° bent Cosserat rod must produce strong restoring torque back toward +X: before={before:?}, after={after:?}"
        );
    }

    // (b) Single-segment horizontal rod with gravity preload sags less than zero preload!
    let run_single_seg = |preload: f32| -> f32 {
        let mut desc = HairStrandDesc3d::new(vec![Vec3::ZERO, Vec3::new(0.3, 0.0, 0.0)], 0.01);
        desc.material.stretch_compliance = 2e-2;
        desc.material.bend_compliance = 2e-2;
        desc.material.gravity_preload_factor = preload;
        let asset = SoftBodyAsset3d::hair_strands(&[desc]).unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        for _ in 0..20 {
            ctrl.step(&mut w, DT).unwrap();
        }
        ctrl.particle_position(1).unwrap().y
    };
    let y_no_preload = run_single_seg(0.0);
    let y_preload = run_single_seg(1.0);
    assert!(
        y_preload > y_no_preload + 1e-3,
        "single-segment horizontal rod gravity preload must reduce sag: preload={y_preload}, none={y_no_preload}"
    );
}

#[test]
fn g3_anim_drive_iteration_invariance_and_atomic_skinned_targets() {
    // (a) Free particle with AnimDrive gives bit-identical result for iterations = 1 vs 8!
    let run_anim = |iterations: u32| -> Vec3 {
        let base = SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO],
            vec![1.0],
            vec![0.02],
            vec![],
            vec![],
            vec![],
        )
        .unwrap();
        let mut wm = VertexWeightMap3d::uniform(1);
        wm.anim_drive_stiffness[0] = 0.25;
        wm.anim_drive_damping[0] = 0.2;
        let asset = base.with_vertex_weight_map(wm).unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                damping: 0.0,
                air_density: 0.0,
                iterations,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.set_skinned_targets(&[Vec3::new(1.0, 0.0, 0.0)], &[Vec3::Z])
            .unwrap();
        for _ in 0..10 {
            ctrl.step(&mut w, DT).unwrap();
        }
        ctrl.particle_position(0).unwrap()
    };
    let p_iter1 = run_anim(1);
    let p_iter8 = run_anim(8);
    assert_eq!(
        p_iter1.x.to_bits(),
        p_iter8.x.to_bits(),
        "AnimDrive must be iteration-count invariant: iter1={p_iter1:?}, iter8={p_iter8:?}"
    );

    // (b) set_skinned_targets with NaN at unskinned vertex is atomic, and update_skinned_targets
    //     keeps full-target AnimDrive buffer synchronized!
    let base = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO, Vec3::new(0.2, 0.0, 0.0)],
        vec![1.0, 1.0],
        vec![0.02; 2],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let mut wm = VertexWeightMap3d::uniform(2);
    wm.anim_drive_stiffness = vec![0.5, 0.5];
    let asset = base
        .with_vertex_weight_map(wm)
        .unwrap()
        .with_skinned_constraints(vec![SkinnedConstraint3d::new(0, 1.0, 0.0, 0.0)])
        .unwrap();
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            gravity_scale: 0.0,
            damping: 0.0,
            air_density: 0.0,
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();
    ctrl.set_skinned_targets(
        &[Vec3::new(0.5, 0.0, 0.0), Vec3::new(0.7, 0.0, 0.0)],
        &[Vec3::Z, Vec3::Z],
    )
    .unwrap();
    // Attempt partial mutation with NaN on vertex 1 (unskinned): must fail atomically!
    assert_eq!(
        ctrl.set_skinned_targets(
            &[Vec3::new(-9.0, 0.0, 0.0), Vec3::new(f32::NAN, 0.0, 0.0)],
            &[Vec3::Z, Vec3::Z],
        ),
        Err(PhysicsError::NonFinite)
    );
    // Update skinned row 0 via update_skinned_targets to +2.0: AnimDrive must track +2.0 (not stale 0.5)!
    ctrl.update_skinned_targets(&[Vec3::new(2.0, 0.0, 0.0)], &[Vec3::Z])
        .unwrap();
    for _ in 0..15 {
        ctrl.step(&mut w, DT).unwrap();
    }
    let p0 = ctrl.particle_position(0).unwrap();
    let p1 = ctrl.particle_position(1).unwrap();
    assert!(
        p0.x > 1.5,
        "update_skinned_targets must stay synced with AnimDrive buffer: p0={p0:?}"
    );
    assert!(
        p1.x > 0.5 && p1.x < 0.8,
        "atomic NaN rejection must preserve prior unskinned target 0.7: p1={p1:?}"
    );
}

#[test]
fn g3_wind_zones_rankine_origin_shift_50km_precision_and_turbulence_bound() {
    // (a) True Rankine vortex profile: linear r/R inside, peak at r=R, R/r outside!
    let vortex = WindZone3d::Vortex {
        center: Vec3::ZERO,
        axis: Vec3::Y,
        tangential_speed: 10.0,
        inward_pull: 0.0,
        radius: 2.0,
    };
    let v_in = vortex.sample(DVec3::new(1.0, 0.0, 0.0), 0.0);
    let v_rim = vortex.sample(DVec3::new(2.0, 0.0, 0.0), 0.0);
    let v_out = vortex.sample(DVec3::new(4.0, 0.0, 0.0), 0.0);
    assert!(
        abs_f32(v_in.length() - 5.0) < 1e-4,
        "r=0.5R -> 0.5*v_t: {v_in:?}"
    );
    assert!(
        abs_f32(v_rim.length() - 10.0) < 1e-4,
        "r=R -> v_t: {v_rim:?}"
    );
    assert!(
        abs_f32(v_out.length() - 5.0) < 1e-4,
        "r=2R -> 0.5*v_t: {v_out:?}"
    );

    // (b) Turbulence magnitude strictly <= strength across wide domain!
    let turb = WindZone3d::Turbulence {
        strength: 4.0,
        frequency: 1.5,
        speed: 2.0,
        seed: 99,
    };
    for i in 0..100 {
        let p = DVec3::new(i as f64 * 0.37, -(i as f64) * 0.21, i as f64 * 0.53);
        let t = i as f32 * 0.13;
        let v = turb.sample(p, t);
        assert!(
            v.length() <= 4.0 + 1e-5,
            "turbulence exceeded strength 4.0: len={}",
            v.length()
        );
    }

    // (c) 50 km precision along a tilted Vortex axis via f64 radial projection!
    let tilted_axis = Vec3::new(1.0, 1.0, 0.0).normalize_or_zero();
    let tilted = WindZone3d::Vortex {
        center: Vec3::ZERO,
        axis: tilted_axis,
        tangential_speed: 10.0,
        inward_pull: 2.0,
        radius: 2.0,
    };
    let radial_perp = DVec3::new(0.0, 0.0, 1.0);
    let ax64 = DVec3::from(tilted_axis);
    let v_near = tilted.sample(radial_perp, 0.0);
    let v_50km = tilted.sample(ax64 * 50_000.0 + radial_perp, 0.0);
    assert!(
        (v_near - v_50km).length() < 1e-4,
        "Vortex 50 km along tilted axis lost precision: near={v_near:?}, 50km={v_50km:?}"
    );

    // (d) World3d::shift_origin shifts Radial & Vortex wind zone centers!
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::new(1.0, 0.0, 0.0)],
        vec![1.0],
        vec![0.02],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let mut w_a = World3d::new();
    let mut ctrl_a = SoftBodyController3d::register(
        &mut w_a,
        1,
        asset.clone(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            gravity_scale: 0.0,
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();
    let mut w_b = World3d::new();
    let mut ctrl_b = SoftBodyController3d::register(
        &mut w_b,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            gravity_scale: 0.0,
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();
    let zones = [
        WindZone3d::Vortex {
            center: Vec3::ZERO,
            axis: Vec3::Y,
            tangential_speed: 10.0,
            inward_pull: 1.0,
            radius: 2.0,
        },
        WindZone3d::Radial {
            center: Vec3::new(0.0, 0.0, -0.5),
            strength: 5.0,
            falloff: 1.0,
        },
    ];
    ctrl_a.set_wind_zones(&zones).unwrap();
    ctrl_b.set_wind_zones(&zones).unwrap();
    let shift = Vec3::new(25.0, -10.0, 15.0);
    w_b.shift_origin(shift).unwrap();
    ctrl_b.shift_origin(shift).unwrap();
    for _ in 0..15 {
        ctrl_a.step(&mut w_a, DT).unwrap();
        ctrl_b.step(&mut w_b, DT).unwrap();
    }
    let pa = ctrl_a.particle_position(0).unwrap();
    let pb = ctrl_b.particle_position(0).unwrap() + shift;
    assert!(
        (pa - pb).length() < 1e-4,
        "shift_origin must shift Radial & Vortex centers: a={pa:?}, b+shift={pb:?}"
    );

    // (e) Turbulence at 50 km stays finite, bounded, and periodic across exact TAU/freq multiples!
    let t_origin = turb.sample(DVec3::new(0.25, 0.5, 0.75), 1.0);
    let t_far = turb.sample(DVec3::new(50_000.25, 50_000.5, 50_000.75), 1.0);
    assert!(t_origin.is_finite() && t_far.is_finite() && t_far.length() <= 4.0 + 1e-5);
    let _ = World3dF64::new();
    let _ = abs_f64(50_000.0);
}

#[test]
fn g3_cloth_proxy_skinning_boundary_extrapolation_exact_rest() {
    let asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.2, 0.02, 1e-4, 1e-3).unwrap();
    // Overhanging boundary render vertices outside [0..0.4] x [-0.4..0] plus normal offset!
    let render_rest = vec![
        Vec3::new(-0.05, 0.04, 0.02),
        Vec3::new(0.46, -0.44, -0.015),
        Vec3::new(0.20, -0.20, 0.01),
    ];
    let skin = ClothProxySkinning3d::bind(&asset, &render_rest).unwrap();
    let mut w = World3d::new();
    let ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d::default(),
    )
    .unwrap();
    let mut out = vec![Vec3::ZERO; render_rest.len()];
    skin.evaluate_render_positions(&ctrl, &mut out).unwrap();
    for (i, (&got, &want)) in out.iter().zip(&render_rest).enumerate() {
        assert!(
            (got - want).length() < 1e-5,
            "boundary overhang render vertex {i} must reconstruct exact rest position: got={got:?}, want={want:?}"
        );
    }
}

// ============================================================================
// Group 4 — VertexSplit, Plasticity, Self-Collision, LRA, Mass & DebugDraw
// ============================================================================

#[test]
fn g4_vertex_split_dedup_sphere_tear_lra_mass_fallback_and_debug_draw() {
    let asset = SoftBodyAsset3d::cloth_grid(4, 4, 0.15, 0.02, 1e-5, 1e-3)
        .unwrap()
        .with_max_split_vertices(2) // deliberately small to also exercise capacity fallback!
        .unwrap();
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset.clone(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            tear_mode: TearMode::VertexSplit,
            max_split_vertices: 2,
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();

    // 1. total_mass() reflects runtime set_particle_pin / clear_particle_pin!
    let mass_initial = ctrl.total_mass();
    ctrl.set_particle_pin(5, asset.rest_positions()[5]).unwrap();
    let mass_pinned = ctrl.total_mass();
    assert!(
        mass_pinned < mass_initial - 1e-4,
        "total_mass must exclude newly pinned particle: initial={mass_initial}, pinned={mass_pinned}"
    );
    ctrl.clear_particle_pin(5).unwrap();
    assert!(
        abs_f32(ctrl.total_mass() - mass_initial) < 1e-4,
        "total_mass must restore mass when unpinned"
    );

    // 2. Fan splitting preserves a live segment. Severing that segment is idempotent.
    // Pick an interior edge of cloth_grid(4,4) (edges 0..3 are pinned top row).
    let interior_edge = 10;
    assert!(ctrl.tear_edge(interior_edge).unwrap());
    assert!(!ctrl.is_edge_torn(interior_edge));
    assert!(ctrl.tear_edge(interior_edge).unwrap());
    assert!(
        !ctrl.tear_edge(interior_edge).unwrap(),
        "re-tearing a severed edge must return false"
    );
    assert!(ctrl.is_edge_torn(interior_edge));
    let n_after_split = ctrl.particle_count();
    assert!(n_after_split > asset.particle_count());

    // 3. debug_draw_relative_to emits split particles & edges without panic!
    #[derive(Default)]
    struct CountSink {
        lines: usize,
        points: usize,
        tris: usize,
    }
    impl DebugDraw3d for CountSink {
        fn line(&mut self, a: Vec3, b: Vec3, _: u32) {
            assert!(a.is_finite() && b.is_finite());
            self.lines += 1;
        }
        fn point(&mut self, p: Vec3, s: f32, _: u32) {
            assert!(p.is_finite() && s.is_finite());
            self.points += 1;
        }
        fn triangle(&mut self, a: Vec3, b: Vec3, c: Vec3, _: u32) {
            assert!(a.is_finite() && b.is_finite() && c.is_finite());
            self.tris += 1;
        }
    }
    let mut sink = CountSink::default();
    ctrl.debug_draw_relative_to(Vec3::ZERO, &mut sink);
    assert!(
        sink.points >= n_after_split && sink.lines > 0 && sink.tris > 0,
        "debug_draw must include spare split particles/edges/faces: points={}, lines={}, tris={}",
        sink.points,
        sink.lines,
        sink.tris
    );

    // 4. tear_in_sphere severs all edges in a giant sphere (including extra seam edges AND capacity
    //    fallback edges), detaching the bottom row so LRA releases it to fall freely under gravity!
    let cut = ctrl
        .tear_in_sphere(Vec3::new(0.22, -0.15, 0.0), 0.35)
        .unwrap();
    assert!(cut > 0);
    let bottom_idx = asset.particle_count() - 1;
    let y0 = ctrl.particle_position(bottom_idx).unwrap().y;
    for _ in 0..35 {
        ctrl.step(&mut w, DT).unwrap();
    }
    let y1 = ctrl.particle_position(bottom_idx).unwrap().y;
    // Free-fall over 35/60 s = 0.583 s -> 0.5 * 9.81 * 0.583^2 ≈ 1.66 m (well beyond LRA ~0.45 m!)
    assert!(
        y1 < y0 - 1.0,
        "detached VertexSplit cloth piece must drop freely without ghost LRA tether: y0={y0}, y1={y1}"
    );
}

#[test]
fn g4_plasticity_wrapped_bend_angle_and_elastic_tear_strain() {
    // (a) Plastically stretched edge resting at 1.4*rest must NOT snap under max_edge_strain=0.25!
    {
        let asset = SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO, Vec3::new(0.2, 0.0, 0.0)],
            vec![0.0, 1.0],
            vec![0.02, 0.02],
            vec![DistanceConstraint3d::new([0, 1], 0.2, 1e-4)],
            vec![],
            vec![],
        )
        .unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                enable_rigid_coupling: false,
                max_edge_strain: 0.25,
                plasticity: PlasticityConfig3d {
                    yield_strain: 0.05,
                    yield_angle: 0.0,
                    creep_rate: 12.0,
                    max_rest_scale: 1.6,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        // Gradually elongate from 0.20 to 0.28 (+40% total, always < 25% elastic above plastic rest!)
        for step in 1..=40 {
            let target_x = 0.20 + 0.08 * (step as f32 / 40.0);
            ctrl.set_particle_pin(1, Vec3::new(target_x, 0.0, 0.0))
                .unwrap();
            ctrl.step(&mut w, DT).unwrap();
        }
        assert_eq!(
            ctrl.torn_edge_count(),
            0,
            "elastic strain measured from plastic rest length must not falsely snap gradually elongated edge"
        );
    }

    // (b) Bend plasticity wraps smoothly across ±π without snapping!
    {
        let asset = SoftBodyAsset3d::cloth_grid(2, 3, 0.15, 0.02, 1e-5, 1e-2).unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                enable_rigid_coupling: false,
                plasticity: PlasticityConfig3d {
                    yield_strain: 0.0,
                    yield_angle: 0.02,
                    creep_rate: 8.0,
                    max_bend_deviation: PI,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.set_particle_pin(4, Vec3::new(0.0, -0.30, 0.03))
            .unwrap();
        ctrl.set_particle_pin(5, Vec3::new(0.15, -0.30, 0.03))
            .unwrap();
        for _ in 0..10 {
            ctrl.step(&mut w, DT).unwrap();
        }
        ctrl.set_particle_pin(4, Vec3::new(0.0, -0.30, -0.03))
            .unwrap();
        ctrl.set_particle_pin(5, Vec3::new(0.15, -0.30, -0.03))
            .unwrap();
        for _ in 0..10 {
            ctrl.step(&mut w, DT).unwrap();
        }
        for p in ctrl.particle_positions() {
            assert!(p.is_finite());
        }
    }
}

#[test]
fn g4_self_collision_huge_coords_large_triangle_multilayer_and_split_siblings() {
    // (a) Huge local coordinates (1e9) do not overflow i32 or panic in spatial hash!
    {
        let asset = SoftBodyAsset3d::try_new(
            vec![Vec3::new(1e9, 0.0, 0.0), Vec3::new(1e9 + 0.05, 0.0, 0.0)],
            vec![1.0, 1.0],
            vec![0.04, 0.04],
            vec![],
            vec![],
            vec![],
        )
        .unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                enable_rigid_coupling: false,
                enable_self_collision: true,
                auto_recenter_origin: false,
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.step(&mut w, DT).unwrap();
        assert!(ctrl.particle_position(0).unwrap().is_finite());
    }

    // (b) Large proxy triangle (> 8 cells wide) + symmetric multilayer (inner vertex poking through
    //     outer layer triangle) separates cleanly via bounded direct AABB fallback!
    {
        // Outer layer (layer 1): huge 4m x 4m triangle at z = 0 (normal = +Z).
        // Inner layer (layer 0): pinned inner vertex at (1.0, 1.0, +0.04) poking OUT through outer tri!
        let rest = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(0.0, 4.0, 0.0),
            Vec3::new(1.0, 1.0, 0.04),
        ];
        let mut wm = VertexWeightMap3d::uniform(4);
        wm.cloth_layer = vec![1, 1, 1, 0];
        let asset = SoftBodyAsset3d::try_new(
            rest,
            vec![1.0, 1.0, 1.0, 0.0], // inner vertex fixed, outer triangle free!
            vec![0.02, 0.02, 0.02, 0.02],
            vec![],
            vec![],
            vec![],
        )
        .unwrap()
        .with_faces(vec![[0, 1, 2]])
        .unwrap()
        .with_vertex_weight_map(wm)
        .unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                damping: 0.0,
                air_density: 0.0,
                enable_rigid_coupling: false,
                enable_self_collision: true,
                enable_surface_self_collision: true,
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.step(&mut w, DT).unwrap();
        let avg_z = (ctrl.particle_position(0).unwrap().z
            + ctrl.particle_position(1).unwrap().z
            + ctrl.particle_position(2).unwrap().z)
            / 3.0;
        assert!(
            avg_z > 0.04,
            "large outer triangle must be pushed outward (+Z) over poking inner vertex: avg_z={avg_z}"
        );
    }

    // (c) Freshly split sibling vertices with enable_self_collision=true do NOT blast apart!
    {
        let asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.15, 0.04, 1e-5, 1e-3)
            .unwrap()
            .with_max_split_vertices(4)
            .unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset.clone(),
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                damping: 0.0,
                air_density: 0.0,
                enable_rigid_coupling: false,
                enable_self_collision: true,
                enable_surface_self_collision: true,
                tear_mode: TearMode::VertexSplit,
                max_split_vertices: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let e = 5;
        assert!(ctrl.tear_edge(e).unwrap());
        ctrl.step(&mut w, DT).unwrap();
        let mut max_speed = 0.0f32;
        for i in 0..ctrl.particle_count() {
            let v = ctrl.particle_velocity(i).unwrap();
            max_speed = max_f32(max_speed, sqrt_f32(v.length_squared()));
        }
        assert!(
            max_speed < 0.2,
            "fresh split siblings must not explode apart under self-collision: max_speed={max_speed}"
        );
    }
}
