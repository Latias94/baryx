//! Wave 5A soft-body animation, rollback, contact and material regressions.
#![forbid(unsafe_code)]
use baryx_3d::*;
use baryx_core::RollbackParticipant;
use baryx_foundation::math::{exp, powf};
use baryx_softbody::*;

const DT: f32 = 1.0 / 60.0;
fn config() -> SoftBodyConfig3d {
    SoftBodyConfig3d {
        gravity_scale: 0.,
        damping: 0.,
        aerodynamic_drag: 0.,
        aerodynamic_lift: 0.,
        collision_margin: 0.,
        enable_rigid_coupling: false,
        substeps: 1,
        iterations: 4,
        ..Default::default()
    }
}

fn register(w: &mut World3d, asset: SoftBodyAsset3d, c: SoftBodyConfig3d) -> SoftBodyController3d {
    SoftBodyController3d::register(w, 1, asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), c)
        .unwrap()
}

fn points(p: Vec<Vec3>) -> SoftBodyAsset3d {
    let n = p.len();
    SoftBodyAsset3d::try_new(p, vec![1.; n], vec![0.01; n], vec![], vec![], vec![]).unwrap()
}

fn binding(rest: &[Vec3], inv: Transform3) -> SkeletonBinding3d {
    SkeletonBinding3d::new(
        rest,
        vec![inv],
        vec![
            SkinInfluence3d {
                joints: [0; 4],
                weights: [1., 0., 0., 0.]
            };
            rest.len()
        ],
        vec![BoneProxyBinding3d {
            bone: 0,
            local_shape: LocalCollider3d::sphere(Vec3::Y * 5., 0.1).shape,
            group_mask: 1,
            friction: 0.,
        }],
    )
    .unwrap()
}

#[test]
fn canonical_inputs_survive_cached_reference_patch_restore_and_origin_shift() {
    fn trace(t: f32) -> [u8; 32] {
        let mut w = World3d::new();
        let mut c = register(&mut w, points(vec![Vec3::Y]), config());
        let pose = BodyPose3d::new(Vec3::new(1., t, -0.), Quat::from_xyzw(t, -0., -t, 1.));
        c.set_local_space_config(LocalSpaceConfig3d {
            linear_inertia_scale: t,
            angular_inertia_scale: t,
            max_frame_linear_velocity: t,
            max_frame_angular_velocity: t,
            induced_wind_scale: t,
        })
        .unwrap();
        c.set_reference_frame(pose, DT).unwrap();
        c.set_reference_frame(pose, DT).unwrap();
        assert_eq!(c.reference_frame().unwrap().q.x.to_bits(), 0);
        c.set_skinned_max_distance_multiplier(t).unwrap();
        c.set_wind(Vec3::new(t, -t, -0.)).unwrap();
        c.set_lod_state(1., 3).unwrap();
        c.step(&mut w, DT).unwrap();
        c.set_lod_state(t, 2).unwrap();
        assert_eq!(c.lod_state().blend.to_bits(), 0);
        let mut snapshot = Snapshot::default();
        w.capture_snapshot(&mut snapshot);
        let mut snapshot_payload = Vec::new();
        c.capture_state(&mut snapshot_payload);
        let run = |w: &mut World3d, c: &mut SoftBodyController3d| {
            w.shift_origin(Vec3::Z).unwrap();
            c.shift_origin(Vec3::Z).unwrap();
            c.on_teleport(pose).unwrap();
            c.step(w, DT).unwrap();
            c.state_digest()
        };
        let result = run(&mut w, &mut c);
        w.restore_snapshot(&snapshot).unwrap();
        c.restore_state(&snapshot_payload).unwrap();
        assert_eq!(result, run(&mut w, &mut c));
        result
    }
    assert_eq!(trace(1e-25), trace(0.));
}

#[test]
fn normalized_palette_and_render_matrix_accept_roundoff() {
    let pose = Transform3 {
        p: Vec3::X,
        q: Quat::from_xyzw(0., 0., 0.7073896, 0.7073896),
    };
    let scaled = Transform3 {
        q: Quat::from_xyzw(0., 0., 0., 1.0008),
        ..pose
    };
    write_bone_skin_matrices(&[scaled], &[scaled], &mut [SkinMatrix3d::default()]).unwrap();
    let mut b = binding(&[Vec3::X], pose);
    b.update_bone_transforms(&[pose], DT).unwrap();
    let mut m = [SkinMatrix3d::default()];
    write_bone_skin_matrices(&[pose], &[pose], &mut m).unwrap();
    assert!((m[0].rows[1][3] - 1.).abs() < 1e-6);
    assert!((b.skinned_targets()[0] - Vec3::Y).length() < 2e-6);
}

fn animated_trace(mode: SimdMode, stiffness: f32) -> [u8; 32] {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: mode,
            ..Default::default()
        },
    )
    .unwrap();
    let rest = vec![
        Vec3::X * 0.1,
        Vec3::X * 0.1 - Vec3::Y * 0.1,
        Vec3::X * 0.1 - Vec3::Y * 0.2,
    ];
    let mut strand = HairStrandDesc3d::new(rest.clone(), 0.01);
    strand.material.global_pose_stiffness = StrandGradient3d::constant(stiffness);
    let mut c = register(
        &mut w,
        SoftBodyAsset3d::hair_strands(&[strand]).unwrap(),
        SoftBodyConfig3d {
            substeps: 4,
            iterations: 8,
            ..config()
        },
    );
    let mut b = binding(&rest, Transform3::IDENTITY);
    b.update_bone_transforms(&[Transform3::IDENTITY], DT)
        .unwrap();
    c.apply_skeleton_binding(&b).unwrap();
    c.step(&mut w, DT).unwrap();
    let head = Transform3 {
        p: Vec3::Z * 0.1,
        q: Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2),
    };
    b.update_bone_transforms(&[head], DT).unwrap();
    c.apply_skeleton_binding(&b).unwrap();
    let mut snap = Snapshot::default();
    w.capture_snapshot(&mut snap);
    let mut snap_payload = Vec::new();
    c.capture_state(&mut snap_payload);
    let saved = b.capture_snapshot();
    let run = |w: &mut World3d, c: &mut SoftBodyController3d, b: &mut SkeletonBinding3d| {
        c.step(w, DT).unwrap();
        assert!((c.particle_position(0).unwrap() - head.transform_point(rest[0])).length() < 1e-6);
        for _ in 0..45 {
            b.update_bone_transforms(&[head], DT).unwrap();
            c.apply_skeleton_binding(b).unwrap();
            c.step(w, DT).unwrap();
        }
        let p = c.particle_positions();
        assert!((p[1] - p[0]).normalize_or_zero().x > 0.93, "{p:?}");
        c.state_digest()
    };
    let expected = run(&mut w, &mut c, &mut b);
    c.set_lod_state(0., 1).unwrap();
    let mut rotations = [Quat::IDENTITY; 2];
    c.read_rod_rotations(&mut rotations).unwrap();
    assert!(rotations.iter().all(|q| q.rotate(Vec3::Z).x > 0.9999));
    b.reset();
    assert!(!b.is_initialized());
    assert_eq!(b.skinned_targets(), rest);
    b.restore_snapshot(&saved).unwrap();
    assert_eq!(saved, b.clone().capture_snapshot());
    w.restore_snapshot(&snap).unwrap();
    c.restore_state(&snap_payload).unwrap();
    assert_eq!(expected, run(&mut w, &mut c, &mut b));
    expected
}

#[test]
fn live_head_rotation_and_rollback_across_backends() {
    for k in [0., 0.8] {
        let scalar = animated_trace(SimdMode::Scalar4, k);
        for m in [
            SimdMode::Wide4,
            SimdMode::Auto,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(scalar, animated_trace(m, k));
        }
    }
}

#[test]
fn collar_tracks_bones_but_manual_and_body_pins_remain_independent() {
    let mut w = World3d::new();
    let a = SoftBodyAsset3d::cloth_grid(3, 2, 0.1, 0.01, 1e-3, 1e-3).unwrap();
    let mut b = binding(a.rest_positions(), Transform3::IDENTITY);
    let mut c = register(
        &mut w,
        a,
        SoftBodyConfig3d {
            substeps: 4,
            enable_rigid_coupling: true,
            ..config()
        },
    );
    let pin = Vec3::new(0.1, 0.01, 0.);
    let body = w.create_body(BodyDesc3d::kinematic_at(pin)).unwrap();
    c.attach_particle_to_body(1, body, Vec3::ZERO).unwrap();
    c.set_particle_pin(4, -Vec3::Y).unwrap();
    for step in 0..4 {
        let p = Vec3::Z * (step as f32 * 0.02);
        b.update_bone_transforms(
            &[Transform3 {
                p,
                ..Transform3::IDENTITY
            }],
            DT,
        )
        .unwrap();
        c.apply_skeleton_binding(&b).unwrap();
        c.step(&mut w, DT).unwrap();
        let x = c.particle_positions();
        assert!((x[0] - p).length() < 1e-6);
        assert!((x[1] - pin).length() < 1e-5);
        assert_eq!(x[4], -Vec3::Y);
    }
}

#[test]
fn isotropic_compression_rebounds_across_poisson_ratios() {
    for (nu, j) in [(0.05, 0.10), (0.30, 0.02), (0.40, 0.004), (0.3, 1e-12)] {
        let rest = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
        let tet = NeoHookeanTet3d::from_youngs_poisson([0, 1, 2, 3], &rest, 50000., nu).unwrap();
        let mut w = World3d::new();
        let mut c = register(
            &mut w,
            points(rest.clone())
                .with_neo_hookean_tets(vec![tet])
                .unwrap(),
            SoftBodyConfig3d {
                damping: 4.,
                substeps: 4,
                ..config()
            },
        );
        for (i, p) in rest.iter().enumerate() {
            c.set_particle_pin(i, *p * powf(j, 1. / 3.)).unwrap();
            c.clear_particle_pin(i).unwrap();
        }
        for _ in 0..90 {
            c.step(&mut w, DT).unwrap();
            let det = c.min_neo_hookean_det_f().unwrap();
            assert!(det > j * 0.5, "nu={nu}, J={det}");
        }
        let det = c.min_neo_hookean_det_f().unwrap();
        assert!((det - 1.).abs() < 0.02, "nu={nu}, J={det}");
    }
}

#[test]
fn small_cap_voronoi_region_uses_both_endpoints() {
    let p = Vec3::new(1e-8, 1., 0.);
    for shape in [
        LocalCollider3d::tapered_capsule(Vec3::ZERO, Vec3::Y, 0.75, 0.02),
        LocalCollider3d::tapered_capsule(Vec3::Y, Vec3::ZERO, 0.02, 0.75),
    ] {
        let (n, d, _) = shape.shape.evaluate_contact(p, 0.01).unwrap();
        assert!((n.y - 0.73).abs() < 1e-6 && n.x > 0.65, "{n:?}");
        let q = p + n * d;
        assert!((shape.shape.signed_distance(q) - 0.01).abs() < 2e-7);
        let mut w = World3d::new();
        let mut c = register(&mut w, points(vec![p]), config());
        c.set_local_colliders(&[shape]).unwrap();
        c.step(&mut w, DT).unwrap();
        assert!((c.particle_position(0).unwrap() - q).length() < 2e-7);
    }
}

#[test]
fn moving_limb_uses_original_sweep_even_after_torso_pushout() {
    for reverse in [false, true] {
        let torso = LocalCollider3d::plane(Vec3::Y, 0.2);
        let limb = |x| LocalCollider3d::sphere(Vec3::X * x, 0.04);
        let pair = |x| {
            if reverse {
                [limb(x), torso]
            } else {
                [torso, limb(x)]
            }
        };
        let mut w = World3d::new();
        let mut c = register(&mut w, points(vec![Vec3::ZERO]), config());
        c.set_local_colliders(&pair(-1.)).unwrap();
        c.set_local_colliders(&pair(1.)).unwrap();
        c.step(&mut w, DT).unwrap();
        let p = c.particle_position(0).unwrap();
        assert!(p.x >= 1.04999 && p.y >= 0.20999, "{p:?}");
    }
}

#[test]
fn simultaneous_contacts_get_a_second_clearance_pass() {
    let mut w = World3d::new();
    let mut c = register(&mut w, points(vec![Vec3::ZERO]), config());
    let planes = [
        LocalCollider3d::plane(Vec3::X, 0.),
        LocalCollider3d::plane(Vec3::new(-0.1, 1., 0.).normalize_or_zero(), 0.),
    ];
    c.set_local_colliders(&planes).unwrap();
    c.step(&mut w, DT).unwrap();
    let p = c.particle_position(0).unwrap();
    for plane in planes {
        assert!(plane.shape.signed_distance(p) > 0.00998, "{p:?}");
    }
}

#[test]
fn teleport_commits_collider_skin_and_animation_histories() {
    let mut w = World3d::new();
    let mut map = VertexWeightMap3d::uniform(2);
    map.anim_drive_damping.fill(1.);
    let a = points(vec![Vec3::ZERO, Vec3::Y])
        .with_vertex_weight_map(map)
        .unwrap()
        .with_skinned_constraints(vec![SkinnedConstraint3d::new(1, 0., 0., 0.)])
        .unwrap();
    let mut c = register(
        &mut w,
        a,
        SoftBodyConfig3d {
            substeps: 4,
            ..config()
        },
    );
    for sign in [-1., 1.] {
        c.set_local_colliders(&[LocalCollider3d::sphere(Vec3::X * sign, 0.1)])
            .unwrap();
        c.set_skinned_targets(&[Vec3::X * sign, Vec3::Y + Vec3::Z * (sign - 1.)], &[])
            .unwrap();
    }
    c.on_teleport(BodyPose3d::new(Vec3::X * 20., Quat::IDENTITY))
        .unwrap();
    c.step(&mut w, DT).unwrap();
    assert_eq!(
        c.particle_positions(),
        [Vec3::X * 20., Vec3::X * 20. + Vec3::Y]
    );
    assert_eq!(c.particle_velocities(), [Vec3::ZERO; 2]);
}

#[test]
fn vrm_continuous_drag_is_independent_of_substeps_and_controller_damping() {
    let params = VrmSpringBoneParams3d {
        stiffness: 60.,
        drag_force: 0.4,
        gravity_power: 0.,
        gravity_dir: Vec3::Y,
        hit_radius: 0.01,
        collider_mask: u32::MAX,
    };
    let k = params
        .to_hair_material(DT)
        .unwrap()
        .global_pose_stiffness
        .sample(1.);
    assert!((k - (1. - exp(-1.))).abs() < 1e-6);
    for substeps in [1, 4, 8] {
        let mut strand = HairStrandDesc3d::new(vec![Vec3::ZERO, Vec3::Y], 1.);
        strand.pin_root = false;
        strand.material = VrmSpringBoneParams3d {
            stiffness: 0.,
            ..params
        }
        .to_hair_material(DT)
        .unwrap();
        let mut w = World3d::new();
        let mut c = register(
            &mut w,
            SoftBodyAsset3d::hair_strands(&[strand]).unwrap(),
            SoftBodyConfig3d {
                substeps,
                ..config()
            },
        );
        for i in 0..2 {
            c.apply_particle_impulse(i, Vec3::X).unwrap();
        }
        c.step(&mut w, DT).unwrap();
        for v in c.particle_velocities() {
            assert!((v.x - 0.6).abs() < 2e-5, "{substeps} {v:?}");
        }
    }
}

#[test]
fn uv_sliver_cannot_dominate_a_larger_world_triangle() {
    let a = points(vec![
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        -Vec3::X * 0.01,
        -Vec3::Y * 0.01,
    ])
    .with_faces(vec![[0, 1, 2], [0, 3, 4]])
    .unwrap();
    let mut w = World3d::new();
    let c = register(&mut w, a, config());
    let mut scratch = RenderReadbackScratch3d::new(&c).unwrap();
    let mut out = [RenderVertex3d::default(); 5];
    let uv = [[0., 0.], [1., 0.], [0., 1.], [0., 1.], [1e-18, 0.]];
    c.write_render_vertices(Vec3::ZERO, Some(&uv), &mut out, &mut scratch)
        .unwrap();
    assert!(out.iter().all(|v| v.tangent.iter().all(|t| t.is_finite())));
    assert!(out[0].tangent[0] > 0.99999);
}

#[test]
fn runtime_unpin_splits_conservatively_and_spare_wind_replays() {
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO, Vec3::X, -Vec3::X],
        vec![0., 1., 1.],
        vec![0.01; 3],
        vec![
            DistanceConstraint3d::new([0, 1], 1., 0.),
            DistanceConstraint3d::new([0, 2], 1., 0.),
        ],
        vec![],
        vec![],
    )
    .unwrap();
    let mut w = World3d::new();
    let mut c = register(
        &mut w,
        asset,
        SoftBodyConfig3d {
            tear_mode: TearMode::VertexSplit,
            max_split_vertices: 6,
            aerodynamic_drag: 1.,
            ..config()
        },
    );
    c.clear_particle_pin(0).unwrap();
    let mass = c.total_mass();
    c.set_wind(Vec3::Y * 10.).unwrap();
    let mut snap = Snapshot::default();
    w.capture_snapshot(&mut snap);
    let mut snap_payload = Vec::new();
    c.capture_state(&mut snap_payload);
    let run = |w: &mut World3d, c: &mut SoftBodyController3d| {
        c.step(w, DT).unwrap();
        assert!(c.tear_edge(0).unwrap());
        assert_eq!(c.split_vertex_count(), 1);
        assert_eq!(mass, c.total_mass());
        c.step(w, DT).unwrap();
        assert!(c.particle_velocities().iter().all(|v| v.y > 0.));
        c.state_digest()
    };
    let digest = run(&mut w, &mut c);
    w.restore_snapshot(&snap).unwrap();
    c.restore_state(&snap_payload).unwrap();
    assert_eq!(run(&mut w, &mut c), digest);
}

#[test]
fn surface_only_separates_three_layers_in_reverse_index_order() {
    let mut rest = vec![];
    let mut map = VertexWeightMap3d::uniform(9);
    for layer in (0..3).rev() {
        for v in [Vec3::ZERO, Vec3::X, Vec3::Y] {
            map.cloth_layer[rest.len()] = layer;
            rest.push(v - Vec3::Z * (f32::from(layer) * 0.001));
        }
    }
    let asset = points(rest)
        .with_faces(vec![[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        .unwrap()
        .with_vertex_weight_map(map)
        .unwrap();
    let mut w = World3d::new();
    let mut c = register(
        &mut w,
        asset,
        SoftBodyConfig3d {
            enable_surface_self_collision: true,
            ..config()
        },
    );
    c.step(&mut w, DT).unwrap();
    let x = c.particle_positions();
    for i in 0..6 {
        assert!(x[i].z - x[i + 3].z > 0.019, "{x:?}");
    }
}

fn sphere(w: &mut World3d, desc: BodyDesc3d, r: f32) -> BodyId {
    let id = w.create_body(desc).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()));
    shape.density = 500.;
    w.attach_shape(id, shape).unwrap();
    id
}

#[test]
fn world_contact_has_priority_over_hard_hair_cone() {
    let mut w = World3d::new();
    let center = Vec3::Y + Vec3::X * 0.025;
    sphere(&mut w, BodyDesc3d::static_at(center), 0.1);
    let mut d = HairStrandDesc3d::new(vec![Vec3::ZERO, Vec3::Y], 0.01);
    d.material.angle_limit = Some(0.02);
    let mut c = register(
        &mut w,
        SoftBodyAsset3d::hair_strands(&[d]).unwrap(),
        SoftBodyConfig3d {
            enable_rigid_coupling: true,
            ..config()
        },
    );
    c.step(&mut w, DT).unwrap();
    assert!(!c.manifold().is_empty());
    let p = c.particle_position(1).unwrap();
    assert!((p - center).length() >= 0.108 - 1e-6, "{p:?}");
}

#[test]
fn head_on_cone_repair_preserves_pivot_length_and_clears_overlapping_proxies() {
    for axis in [Vec3::Y, Vec3::X] {
        let mut w = World3d::new();
        let mut d = HairStrandDesc3d::new(vec![Vec3::ZERO, axis, axis * 2.], 0.01);
        d.material.angle_limit = Some(0.01);
        let mut map = VertexWeightMap3d::uniform(3);
        map.collider_mask = [0, 0, 1].to_vec();
        let a = SoftBodyAsset3d::hair_strands(&[d])
            .unwrap()
            .with_vertex_weight_map(map)
            .unwrap();
        let mut c = register(&mut w, a, config());
        let proxies = [
            LocalCollider3d::plane(-axis, -2.004),
            LocalCollider3d::plane(-axis, -2.),
            LocalCollider3d::plane(Vec3::Z, 0.01),
        ];
        c.set_local_colliders(&proxies).unwrap();
        c.step(&mut w, DT).unwrap();
        let p = c.particle_positions();
        assert!(
            (p[1].length() - 1.).abs() < 1e-5 && (p[1] - axis).length() > 1e-4,
            "{p:?}"
        );
        assert!(((p[2] - p[1]).length() - 1.).abs() < 0.02);
        for proxy in proxies {
            assert!(proxy.shape.signed_distance(p[2]) >= 0.008 - 1e-6, "{p:?}");
        }
        let a = p[1].normalize_or_zero();
        let b = (p[2] - p[1]).normalize_or_zero();
        assert!(a.dot(b) > 0.9992);
    }
}

#[test]
fn rigid_broadphase_includes_animation_and_strand_gravity_in_both_frames() {
    for local in [false, true] {
        for animate in [false, true] {
            let mut w = World3d::new();
            w.set_gravity(Vec3::ZERO).unwrap();
            let asset = if animate {
                let mut map = VertexWeightMap3d::uniform(1);
                map.anim_drive_stiffness[0] = 1.;
                points(vec![Vec3::ZERO])
                    .with_vertex_weight_map(map)
                    .unwrap()
            } else {
                let mut d = HairStrandDesc3d::new(vec![Vec3::ZERO, Vec3::Y], 1.);
                d.pin_root = false;
                d.material.gravity_override = Some(Vec3::X * (1. / (DT * DT)));
                d.material.gravity_factor = StrandGradient3d::constant(1.);
                SoftBodyAsset3d::hair_strands(&[d]).unwrap()
            };
            let mut c = register(
                &mut w,
                asset,
                SoftBodyConfig3d {
                    enable_rigid_coupling: true,
                    gravity_scale: 1.,
                    ..config()
                },
            );
            if local {
                c.set_reference_frame(BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), DT)
                    .unwrap();
            }
            if animate {
                c.set_skinned_targets(&[Vec3::X], &[]).unwrap();
            }
            sphere(&mut w, BodyDesc3d::static_at(Vec3::X * 1.05), 0.1);
            c.step(&mut w, DT).unwrap();
            assert!(!c.manifold().is_empty(), "{local} {animate}");
            assert!(c.particle_position(0).unwrap().x < 0.95);
        }
    }
}

#[test]
fn face_ccd_catches_a_fast_sphere_across_multiple_substeps() {
    for local in [false, true] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let a = points(vec![-Vec3::X - Vec3::Y, Vec3::X - Vec3::Y, Vec3::Y])
            .with_faces(vec![[0, 1, 2]])
            .unwrap();
        let mut c = register(
            &mut w,
            a,
            SoftBodyConfig3d {
                enable_rigid_coupling: true,
                substeps: 8,
                ..config()
            },
        );
        if local {
            c.set_reference_frame(BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), DT)
                .unwrap();
        }
        let mut desc = BodyDesc3d::dynamic_at(-Vec3::Z * 0.12);
        desc.linear_velocity = Vec3::Z * 40.;
        let id = sphere(&mut w, desc, 0.05);
        c.step(&mut w, DT).unwrap();
        assert!(w.body_velocity(id).unwrap().0.z < 10.);
        assert!(c.particle_velocities().iter().all(|v| v.z > 0.));
        assert_eq!(c.manifold().len(), 1);
    }
}

#[test]
fn pin_impulse_wakes_face_ccd_and_pullback_survives_pose_resync() {
    for sleeping in [false, true] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let center = -Vec3::Z * 0.12;
        // The fourth particle is a handle at the sphere COM. Its final position
        // includes the contact pullback, while the host only receives impulses.
        let a = points(vec![-Vec3::X - Vec3::Y, Vec3::X - Vec3::Y, Vec3::Y, center])
            .with_faces(vec![[0, 1, 2]])
            .unwrap();
        let mut c = register(
            &mut w,
            a,
            SoftBodyConfig3d {
                enable_rigid_coupling: true,
                substeps: 8,
                ..config()
            },
        );
        let id = sphere(&mut w, BodyDesc3d::dynamic_at(center), 0.05);
        if sleeping {
            w.set_body_sleeping(id, true).unwrap();
        }
        c.attach_particle_to_body(3, id, Vec3::ZERO).unwrap();
        c.apply_particle_impulse(3, Vec3::Z * 40.).unwrap();
        c.step(&mut w, DT).unwrap();
        assert!(c.particle_velocities()[0].z > 0. && !c.manifold().is_empty());
        let predicted = center + w.body_velocity(id).unwrap().0 * DT;
        let handle = c.particle_position(3).unwrap();
        assert!(predicted.z - handle.z > 0.001, "{predicted:?} {handle:?}");
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[test]
fn compressed_tet_recovery_matches_wide_parallel_scatter() {
    fn trace(mode: SimdMode, pool: &dyn TaskScheduler) -> [u8; 32] {
        let mut rest = Vec::new();
        let mut tets = Vec::new();
        // A single color with a tail, large enough for parallel dispatch.
        for i in 0..35 {
            let base = rest.len();
            let origin = Vec3::X * (i as f32 * 2.);
            rest.extend([origin, origin + Vec3::X, origin + Vec3::Y, origin + Vec3::Z]);
            tets.push(
                NeoHookeanTet3d::from_youngs_poisson(
                    [base, base + 1, base + 2, base + 3],
                    &rest,
                    50000.,
                    0.3,
                )
                .unwrap(),
            );
        }
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let mut c = register(
            &mut w,
            points(rest.clone()).with_neo_hookean_tets(tets).unwrap(),
            config(),
        );
        for (i, p) in rest.iter().enumerate() {
            let origin = rest[i / 4 * 4];
            let stretch = if (i / 4) % 2 == 0 { 0.25 } else { 0.96 };
            c.set_particle_pin(i, origin + (*p - origin) * stretch)
                .unwrap();
            c.clear_particle_pin(i).unwrap();
        }
        for _ in 0..3 {
            c.step_with_scheduler(&mut w, DT, pool).unwrap();
        }
        c.state_digest()
    }
    let reference = trace(SimdMode::Scalar4, &InlineScheduler);
    let pool = ResidentThreadPool::new(3);
    for mode in [
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        assert_eq!(trace(mode, &pool), reference);
    }
}

#[test]
fn manual_collar_pin_survives_binding_restore_and_mode_switch() {
    let mut w = World3d::new();
    let asset = SoftBodyAsset3d::cloth_grid(3, 2, 0.1, 0.01, 1e-3, 1e-3).unwrap();
    let rest = asset.rest_positions().to_vec();
    let mut bones = binding(&rest, Transform3::IDENTITY);
    let mut c = register(
        &mut w,
        asset,
        SoftBodyConfig3d {
            substeps: 4,
            ..config()
        },
    );
    c.set_particle_pin(0, rest[0]).unwrap();
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut snapshot_payload = Vec::new();
    c.capture_state(&mut snapshot_payload);
    c.clear_particle_pin(0).unwrap();
    w.restore_snapshot(&snapshot).unwrap();
    c.restore_state(&snapshot_payload).unwrap();
    for dz in [0.02, 0.04] {
        bones
            .update_bone_transforms(
                &[Transform3 {
                    p: Vec3::Z * dz,
                    ..Transform3::IDENTITY
                }],
                DT,
            )
            .unwrap();
        c.apply_skeleton_binding(&bones).unwrap();
        if dz == 0.02 {
            c.set_particle_pin(1, rest[1] - Vec3::Y * 0.01).unwrap();
        }
        c.step(&mut w, DT).unwrap();
        assert_eq!(c.particle_position(0).unwrap(), rest[0]);
        assert_eq!(c.particle_position(1).unwrap(), rest[1] - Vec3::Y * 0.01);
        assert_eq!(c.particle_position(2).unwrap(), rest[2] + Vec3::Z * dz);
    }
    let last = c.particle_position(2).unwrap();
    c.set_skinned_targets(&rest, &[]).unwrap();
    c.step(&mut w, DT).unwrap();
    assert_eq!(c.particle_position(2).unwrap(), last);
}

#[test]
fn cleared_sweep_does_not_transfer_limb_velocity() {
    let mut w = World3d::new();
    let mut c = register(&mut w, points(vec![Vec3::ZERO]), config());
    for x in [-1., 1.] {
        c.set_local_colliders(&[
            LocalCollider3d::plane(Vec3::X, 1.5),
            LocalCollider3d::sphere(Vec3::X * x, 0.04),
        ])
        .unwrap();
    }
    c.step(&mut w, DT).unwrap();
    assert!(c.particle_position(0).unwrap().x > 1.5);
    assert_eq!(c.particle_velocity(0).unwrap(), Vec3::ZERO);
}
