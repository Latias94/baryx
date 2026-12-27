//! External measurements of soft-body responses in SI units.
#![forbid(unsafe_code)]
use ::core::f32::consts::{PI, TAU};
use baryx_3d::*;
use baryx_core::RollbackParticipant;
use baryx_foundation::math::{abs_f32, atan2, build_orthonormal_basis, cos, sin};
use baryx_softbody::*;

const DT: f32 = 1.0 / 60.0;

fn config() -> SoftBodyConfig3d {
    SoftBodyConfig3d {
        substeps: 1,
        iterations: 1,
        damping: 0.0,
        gravity_scale: 0.0,
        enable_rigid_coupling: false,
        air_density: 0.0,
        ..Default::default()
    }
}

fn pose() -> BodyPose3d {
    BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY)
}

fn setup(asset: SoftBodyAsset3d, c: SoftBodyConfig3d) -> (World3d, SoftBodyController3d) {
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let ctrl = SoftBodyController3d::register(&mut world, 1, asset, pose(), c).unwrap();
    (world, ctrl)
}

fn points(x: Vec<Vec3>, w: Vec<f32>, r: f32) -> SoftBodyAsset3d {
    let n = x.len();
    SoftBodyAsset3d::try_new(x, w, vec![r; n], vec![], vec![], vec![]).unwrap()
}

#[track_caller]
fn relative(value: f32, reference: f32, tolerance: f32) {
    assert!(
        abs_f32(value / reference - 1.0) < tolerance,
        "got {value}, expected {reference} within {tolerance}"
    );
}

#[test]
fn neo_hookean_analytical_bulk_and_youngs_modulus_dt_and_iter_invariance() {
    const L: f32 = 0.37;
    const M: f32 = 0.043;
    const E: f32 = 35000.0;
    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
    let rest = vec![Vec3::ZERO, Vec3::X * L, Vec3::Y * L, Vec3::Z * L];
    for nu in [0.05, 0.25, 0.42] {
        let tet = NeoHookeanTet3d::from_youngs_poisson([0, 1, 2, 3], &rest, E, nu).unwrap();
        let asset = points(rest.clone(), vec![0.0, 1.0 / M, 1.0 / M, 1.0 / M], 0.001)
            .with_neo_hookean_tets(vec![tet])
            .unwrap();
        for hydro in [false, true] {
            let mut baseline = None;
            for (dt, iterations) in [(DT, 1), (DT, 4), (DT * 0.5, 4)] {
                let (mut world, mut ctrl) = setup(
                    asset.clone(),
                    SoftBodyConfig3d {
                        iterations,
                        ..config()
                    },
                );
                // Uniform nominal stress gives nodal force V0 * P * grad(N_i).
                // The fixed origin supplies the balancing reaction. Lateral axes are free.
                let stress = if hydro { -70.0 } else { 70.0 };
                for _ in 0..48 {
                    for (k, axis) in axes.into_iter().enumerate() {
                        if hydro || k == 0 {
                            ctrl.apply_particle_impulse(k + 1, axis * (dt * stress * L * L / 6.0))
                                .unwrap();
                        }
                    }
                    ctrl.step(&mut world, dt).unwrap();
                }
                assert!(ctrl.particle_velocities().iter().all(|v| v.length() < 1e-4));
                let x = ctrl.particle_positions();
                let strain = (x[1].x - L) / L;
                let transverse = ((x[2].y - L) + (x[3].z - L)) / (2.0 * L);
                let expected = if hydro {
                    stress * (1.0 - 2.0 * nu) / E
                } else {
                    stress / E
                };
                relative(strain, expected, 0.05);
                if hydro {
                    relative(
                        stress / (tet.det_f(x).unwrap() - 1.0),
                        E / (3.0 * (1.0 - 2.0 * nu)),
                        0.05,
                    );
                } else {
                    relative(stress / strain, E, 0.05);
                    relative(-transverse / strain, nu, 0.05);
                }
                let (axial, lateral) = *baseline.get_or_insert((strain, transverse));
                relative(strain, axial, 0.03);
                relative(transverse, lateral, 0.03);
            }
        }
    }
}

fn plate() -> SoftBodyAsset3d {
    points(
        vec![Vec3::ZERO, Vec3::X, (Vec3::Y - Vec3::Z).normalize_or_zero()],
        vec![1.0; 3],
        0.005,
    )
    .with_faces(vec![[0, 1, 2]])
    .unwrap()
}
#[test]
fn aerodynamic_lift_sign_and_1d_strand_refinement_invariance() {
    for local in [false, true] {
        let (mut world, mut c) = setup(
            plate(),
            SoftBodyConfig3d {
                aerodynamic_drag: 0.0,
                aerodynamic_lift: 0.8,
                air_density: 1.225,
                ..config()
            },
        );
        if local {
            c.set_reference_frame(pose(), DT).unwrap();
        }
        c.set_wind(Vec3::Z * 5.0).unwrap();
        c.step(&mut world, DT).unwrap();
        let lift = c.particle_velocities().iter().map(|v| v.y).sum::<f32>() / DT;
        relative(lift, 0.5 * 1.225 * 0.8 * 0.5 * 25.0 * 0.5, 0.01);
    }
    let force = |n: usize| {
        let m = 0.035 / (n + 1) as f32;
        let mut d = HairStrandDesc3d::new(
            (0..=n)
                .map(|i| -Vec3::Y * (0.45 * i as f32 / n as f32))
                .collect(),
            m,
        );
        d.pin_root = false;
        d.material.radius = StrandGradient3d::constant(0.012);
        let (mut world, mut c) = setup(
            SoftBodyAsset3d::hair_strands(&[d]).unwrap(),
            SoftBodyConfig3d {
                air_density: 1.225,
                ..config()
            },
        );
        c.set_wind(Vec3::X * 4.5 + Vec3::Y * 2.0).unwrap();
        c.step(&mut world, DT).unwrap();
        let f = c
            .particle_velocities()
            .iter()
            .copied()
            .fold(Vec3::ZERO, |a, b| a + b)
            * (m / DT);
        relative(f.x, 0.5 * 1.225 * 0.024 * 0.45 * 4.5 * 4.5, 0.01);
        assert!(abs_f32(f.y) < 1e-4);
        f.x
    };
    relative(force(5), force(10), 0.15);
}

#[test]
fn se3_transform_invariance_arbitrary_pose_and_rotated_gravity() {
    let run = |p: BodyPose3d, before: bool| {
        let mut world = World3d::new();
        world.set_gravity(p.q.rotate(-Vec3::Y * 9.81)).unwrap();
        let mut c = SoftBodyController3d::register(
            &mut world,
            1,
            plate(),
            p,
            SoftBodyConfig3d {
                air_density: 1.225,
                gravity_scale: 1.0,
                ..config()
            },
        )
        .unwrap();
        let cols = [LocalCollider3d::sphere(Vec3::new(0.96, 0.0, 0.0), 0.11)];
        if before {
            c.set_local_colliders(&cols).unwrap();
        }
        c.set_reference_frame(p, DT).unwrap();
        if !before {
            c.set_local_colliders(&cols).unwrap();
        }
        c.set_wind(p.q.rotate(Vec3::Z * 3.5)).unwrap();
        for _ in 0..8 {
            c.step(&mut world, DT).unwrap();
        }
        let mut x = [Vec3::ZERO; 3];
        c.read_local_positions(&mut x).unwrap();
        assert!(x[1].x > 1.06 && x[0].y < -0.05);
        x
    };
    let reference = run(pose(), false);
    let q = Quat::from_axis_angle(
        Vec3::new(0.3, 0.8, -0.5).normalize_or_zero(),
        137.0 * PI / 180.0,
    );
    for before in [true, false] {
        let x = run(BodyPose3d::new(Vec3::new(13.7, -4.2, 8.9), q), before);
        for (p, r) in x.into_iter().zip(reference) {
            assert!((p - r).length() < 2e-5, "{p:?} vs {r:?}");
        }
    }
}

#[test]
fn local_space_wind_galilean_invariance_and_no_double_count() {
    for faces in [true, false] {
        let mut reference = None;
        for k in [0.0, 0.5, 1.0] {
            for wind in [12.3, 0.0] {
                let asset = if faces {
                    plate()
                } else {
                    points(vec![Vec3::ZERO], vec![1.0], 0.01)
                };
                let (mut world, mut c) = setup(
                    asset,
                    SoftBodyConfig3d {
                        air_density: 1.225,
                        aerodynamic_lift: 0.0,
                        local_space: LocalSpaceConfig3d {
                            linear_inertia_scale: k,
                            induced_wind_scale: 1.0,
                            ..Default::default()
                        },
                        ..config()
                    },
                );
                c.set_reference_frame(pose(), DT).unwrap();
                // Seed the stored inertial component of a particle at rest in a steady sprint.
                let carried = Vec3::Z * (k * 12.3);
                for i in 0..c.particle_count() {
                    c.apply_particle_impulse(i, carried).unwrap();
                }
                c.set_wind(Vec3::Z * wind).unwrap();
                c.set_reference_frame(BodyPose3d::new(Vec3::Z * (12.3 * DT), Quat::IDENTITY), DT)
                    .unwrap();
                c.step(&mut world, DT).unwrap();
                let dv = c.particle_velocity(0).unwrap() - carried;
                if wind > 0.0 {
                    assert!(dv.length() < 1e-4, "{k} {dv:?}");
                } else {
                    assert!(dv.z < -0.01);
                    relative(dv.z, *reference.get_or_insert(dv.z), 0.001);
                }
            }
        }
    }
}

#[test]
fn face_ccd_departing_sphere_zero_impulse_and_local_collider_iter_invariance() {
    let rest = vec![-Vec3::X - Vec3::Y, Vec3::X - Vec3::Y, Vec3::Y];
    let asset = points(rest.clone(), vec![1.0; 3], 0.01)
        .with_faces(vec![[0, 1, 2]])
        .unwrap();
    let (mut w, mut c) = setup(
        asset,
        SoftBodyConfig3d {
            enable_rigid_coupling: true,
            ..config()
        },
    );
    let mut b = BodyDesc3d::dynamic_at(Vec3::Z * 0.03);
    b.linear_velocity = Vec3::Z * 10.0;
    let id = w.create_body(b).unwrap();
    w.attach_shape(
        id,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap())),
    )
    .unwrap();
    c.step(&mut w, DT).unwrap();
    assert_eq!(c.particle_positions(), rest);
    assert_eq!(c.particle_velocities(), [Vec3::ZERO; 3]);
    relative(w.body_velocity(id).unwrap().0.z, 10.0, 1e-5);
    let slide = |iterations| {
        let x = vec![Vec3::new(0.0, -0.3, 0.0), Vec3::new(0.0, 0.1, 0.0)];
        let asset = SoftBodyAsset3d::try_new(
            x,
            vec![0.0, 1.0],
            vec![0.01; 2],
            vec![DistanceConstraint3d::new([0, 1], 0.4, 0.0)],
            vec![],
            vec![],
        )
        .unwrap();
        let (mut w, mut c) = setup(
            asset,
            SoftBodyConfig3d {
                iterations,
                ..config()
            },
        );
        let mut sphere = LocalCollider3d::sphere(Vec3::new(0.08, 0.04, 0.0), 0.10);
        sphere.friction = 0.25;
        c.set_local_colliders(&[sphere]).unwrap();
        c.apply_particle_impulse(1, Vec3::X * 0.6 + Vec3::Z)
            .unwrap();
        c.step(&mut w, DT).unwrap();
        assert!(
            sphere
                .shape
                .signed_distance(c.particle_position(1).unwrap())
                > 0.009
        );
        let v = c.particle_velocity(1).unwrap();
        assert!(v.z > 0.2 && v.z < 0.99, "{v:?}");
        v
    };
    let a = slide(2);
    let b = slide(8);
    assert!((a - b).length() < 0.05 * a.length());
}

fn check_sleeve() {
    const N: usize = 12;
    let mut x = Vec::new();
    let mut faces = Vec::new();
    let mut wm = VertexWeightMap3d::uniform(4 * N);
    for (layer, r) in [0.030, 0.042].into_iter().enumerate() {
        for row in 0..2 {
            for i in 0..N {
                let a = TAU * i as f32 / N as f32;
                wm.cloth_layer[x.len()] = layer as u8;
                x.push(Vec3::new(r * cos(a), -0.05 * row as f32, r * sin(a)));
                if row == 0 {
                    let u = 2 * layer * N + i;
                    let v = 2 * layer * N + (i + 1) % N;
                    faces.extend([[u, v, u + N], [v, v + N, u + N]]);
                }
            }
        }
    }
    // The far side is only 72 mm away. Its opposite normal must reject back recovery.
    let asset = points(x.clone(), vec![1.0; 4 * N], 0.006)
        .with_faces(faces)
        .unwrap()
        .with_vertex_weight_map(wm)
        .unwrap();
    let (mut w, mut c) = setup(
        asset,
        SoftBodyConfig3d {
            enable_self_collision: true,
            enable_surface_self_collision: true,
            ..config()
        },
    );
    for _ in 0..4 {
        c.step(&mut w, DT).unwrap();
        for (i, p) in c.particle_positions().iter().enumerate() {
            assert!(
                (*p - x[i]).length() < 0.002,
                "cross-arm displacement {i}: {p:?}"
            );
        }
        assert!(c.particle_velocities().iter().all(|v| v.length() < 1e-6));
    }
    // Force a real overlap and verify that separating it produces no kinetic energy.
    let v = 2 * N;
    c.set_particle_pin(v, Vec3::X * 0.034).unwrap();
    c.clear_particle_pin(v).unwrap();
    c.step(&mut w, DT).unwrap();
    assert!(c.particle_position(v).unwrap().x > 0.037);
    assert!(c.particle_velocities().iter().all(|v| v.length() < 1e-6));
}

#[test]
fn narrow_multilayer_sleeve_and_curved_diagonal_strand_monotonic_ke_decay() {
    check_sleeve();
    let parent = Vec3::new(0.3, 0.8, -0.5).normalize_or_zero();
    let axis = build_orthonormal_basis(parent).0;
    let child = (parent + axis * 0.7).normalize_or_zero();
    let expected = Quat::from_axis_angle(axis, PI).rotate(child);
    for len in [0.1, 0.2] {
        let rest = vec![-parent * len, Vec3::ZERO, child * len];
        for iterations in 1..=8 {
            for compliance in [0.0, 0.01] {
                let lim = AngleLimit3d::from_rest(0, 1, 2, &rest, 0.12, compliance).unwrap();
                let asset = points(rest.clone(), vec![0.0, 0.0, 1.0], 0.005)
                    .with_angle_limits(vec![lim])
                    .unwrap();
                let (mut w, mut c) = setup(
                    asset,
                    SoftBodyConfig3d {
                        iterations,
                        ..config()
                    },
                );
                c.set_particle_pin(0, parent * len).unwrap();
                let dir = Quat::from_axis_angle(parent.cross(axis).normalize_or_zero(), 0.52)
                    .rotate(expected);
                c.set_particle_pin(2, dir * len).unwrap();
                c.clear_particle_pin(2).unwrap();
                c.step(&mut w, DT).unwrap();
                let end = c.particle_position(2).unwrap();
                relative(end.length(), len, 0.001);
                let angle = atan2(expected.cross(end).length(), expected.dot(end));
                relative(
                    angle,
                    0.52 - 0.40 / (1.0 + compliance * len * len / (DT * DT)),
                    0.001,
                );
            }
        }
    }
    // Compare the released anchor against an otherwise identical free strand. Translation
    // isolates dissipation from reversible conversion between elastic and kinetic energy.
    let run = |pin_root: bool| {
        let mut d =
            HairStrandDesc3d::new(vec![Vec3::ZERO, parent * 0.1, (parent + child) * 0.1], 0.02);
        d.pin_root = pin_root;
        d.material.enable_lra = false;
        let (mut w, mut c) = setup(
            SoftBodyAsset3d::hair_strands(&[d]).unwrap(),
            SoftBodyConfig3d {
                damping: 4.0,
                iterations: 4,
                substeps: 4,
                ..config()
            },
        );
        if pin_root {
            c.clear_particle_pin(0).unwrap();
        }
        for i in 0..3 {
            c.apply_particle_impulse(i, axis * 0.02).unwrap();
        }
        let mut ke = 0.031;
        for _ in 0..12 {
            c.step(&mut w, DT).unwrap();
            let next = c
                .particle_velocities()
                .iter()
                .map(|v| v.length_squared() * 0.01)
                .sum::<f32>();
            assert!(next > 0.0 && next < ke);
            ke = next;
        }
        c.apply_particle_impulse(2, axis * 0.025).unwrap();
        for _ in 0..20 {
            c.step(&mut w, DT).unwrap();
        }
        let mut q = [Quat::IDENTITY; 2];
        c.read_rod_rotations(&mut q).unwrap();
        q
    };
    let free = run(false);
    let released = run(true);
    assert!((free[0].rotate(Vec3::Z) - parent).length() > 0.1);
    for (q, r) in free.into_iter().zip(released) {
        assert!(abs_f32(q.dot(r)) > 0.99999);
    }
}

fn fan() -> SoftBodyAsset3d {
    // Cutting toward +X moves the right triangle to spare 4. The two sides
    // share vertex 2 and now have independent copies of the vertical edge.
    SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO, Vec3::X, Vec3::Y, -Vec3::X],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.01; 4],
        (1..=3)
            .map(|i| DistanceConstraint3d::new([0, i], 1.0, 100.0))
            .collect(),
        vec![],
        vec![],
    )
    .unwrap()
    .with_faces(vec![[0, 1, 2], [0, 2, 3]])
    .unwrap()
    .with_max_split_vertices(2)
    .unwrap()
}

fn split(asset: SoftBodyAsset3d, config: SoftBodyConfig3d) -> (World3d, SoftBodyController3d) {
    let (w, mut c) = setup(
        asset,
        SoftBodyConfig3d {
            tear_mode: TearMode::VertexSplit,
            max_split_vertices: 2,
            ..config
        },
    );
    assert!(c.tear_edge(0).unwrap());
    assert!(!c.is_edge_torn(0));
    let mut faces = [[0; 3]; 2];
    assert_eq!(c.read_active_faces(&mut faces).unwrap(), 2);
    assert_eq!(faces, [[4, 1, 2], [0, 2, 3]]);
    (w, c)
}
#[test]
fn vertex_split_surviving_edge_cuttable_and_plastic_seam_symmetry() {
    for mode in 0..3 {
        let (mut w, mut c) = split(
            fan(),
            SoftBodyConfig3d {
                max_edge_strain: 0.15,
                ..config()
            },
        );
        match mode {
            0 => assert!(c.tear_edge(0).unwrap()),
            1 => assert_eq!(c.tear_in_sphere(Vec3::X * 0.6, 0.01).unwrap(), 1),
            _ => {
                c.set_particle_pin(1, Vec3::X * 1.3).unwrap();
                c.step(&mut w, DT).unwrap();
                assert_eq!(c.tear_events()[0].vertices, [4, 1]);
            }
        }
        assert!(c.is_edge_torn(0));
        assert!(!c.tear_edge(0).unwrap());
    }
    let (mut w, mut c) = split(
        fan(),
        SoftBodyConfig3d {
            plasticity: PlasticityConfig3d {
                yield_strain: 0.05,
                creep_rate: 60.0,
                ..Default::default()
            },
            ..config()
        },
    );
    c.set_particle_pin(2, Vec3::Y * 1.26).unwrap();
    c.step(&mut w, DT).unwrap();
    for edge in [1, 3] {
        relative(c.edge_rest_length(edge).unwrap(), 1.2, 1e-4);
    }
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut snap_payload = Vec::new();
    c.capture_state(&mut snap_payload);
    c.reset_plasticity();
    assert_eq!(c.edge_rest_length(3).unwrap(), 1.0);
    w.restore_snapshot(&snap).unwrap();
    c.restore_state(&snap_payload).unwrap();
    relative(c.edge_rest_length(3).unwrap(), 1.2, 1e-4);
    let (mut w, mut c) = split(
        fan()
            .with_lra_constraints(vec![LraConstraint3d::new(1, 0, 1.0)])
            .unwrap(),
        config(),
    );
    c.set_particle_pin(1, Vec3::X * 1.3).unwrap();
    c.step(&mut w, DT).unwrap();
    relative(c.particle_position(4).unwrap().x, 0.3, 0.001);
    // Both halves are still connected via the duplicated seam. Sever the
    // right half's anchor and ensure it can then move beyond the LRA radius.
    assert!(c.tear_edge(0).unwrap());
    c.set_particle_pin(1, Vec3::X * 2.0).unwrap();
    c.step(&mut w, DT).unwrap();
    assert!((c.particle_position(4).unwrap() - Vec3::X * 2.0).length() > 1.2);
    for drive in [true, false] {
        let mut map = VertexWeightMap3d::uniform(4);
        map.anim_drive_stiffness[0] = if drive { 0.5 } else { 0.0 };
        map.anim_drive_damping[0] = if drive { 1.0 } else { 0.0 };
        let asset = fan()
            .with_vertex_weight_map(map)
            .unwrap()
            .with_skinned_constraints(vec![SkinnedConstraint3d::new(
                0,
                if drive { 1.0 } else { 0.0 },
                0.0,
                0.0,
            )])
            .unwrap();
        let (mut w, mut c) = split(asset, config());
        c.set_skinned_targets(&[Vec3::Z * 0.2, Vec3::X, Vec3::Y, -Vec3::X], &[])
            .unwrap();
        c.step(&mut w, DT).unwrap();
        for i in [0, 4] {
            relative(
                c.particle_position(i).unwrap().z,
                if drive { 0.1 } else { 0.2 },
                0.001,
            );
            if drive {
                assert!(c.particle_velocity(i).unwrap().length() < 1e-5);
            }
        }
    }
}

#[test]
fn lod_spin_teleport_and_bishop_blending() {
    // A 240 degree sweep would alias to -120 degrees in a single skipped interval.
    let (mut w, mut c) = setup(
        points(vec![Vec3::X], vec![1.0], 0.005),
        SoftBodyConfig3d {
            local_space: LocalSpaceConfig3d {
                angular_inertia_scale: 0.5,
                max_frame_angular_velocity: 100.0,
                ..Default::default()
            },
            ..config()
        },
    );
    c.set_lod_state(1.0, 4).unwrap();
    c.set_reference_frame(pose(), DT).unwrap();
    for tick in 1..=4 {
        c.set_reference_frame(
            BodyPose3d::new(
                Vec3::ZERO,
                Quat::from_axis_angle(Vec3::Z, tick as f32 * PI / 3.0),
            ),
            DT,
        )
        .unwrap();
        c.step(&mut w, DT).unwrap();
    }
    let expected = Quat::from_axis_angle(Vec3::Z, 2.0 * PI / 3.0).rotate(Vec3::X);
    assert!((c.particle_position(0).unwrap() - expected).length() < 1e-5);
    c.step(&mut w, DT).unwrap();
    c.on_teleport(pose()).unwrap();
    let start = c.particle_position(0).unwrap();
    c.apply_particle_impulse(0, Vec3::Z).unwrap();
    for _ in 0..3 {
        c.step(&mut w, DT).unwrap();
        assert_eq!(start, c.particle_position(0).unwrap());
    }
    c.step(&mut w, DT).unwrap();
    relative(c.particle_position(0).unwrap().z, 4.0 * DT, 1e-5);

    let d = HairStrandDesc3d::new(vec![Vec3::ZERO, -Vec3::Y * 0.2], 0.02);
    let asset = SoftBodyAsset3d::hair_strands(&[d]).unwrap();
    let bishop = asset.rod_stretch_shear_constraints()[0].bishop;
    let rest_tip = asset.rest_positions()[1];
    let binding = RenderStrandBinding3d::bind(&asset, &[rest_tip + Vec3::X * 0.02], 1).unwrap();
    let (mut w, mut c) = setup(asset, config());
    c.apply_particle_impulse(1, Vec3::X * 0.2).unwrap();
    c.step(&mut w, DT).unwrap();
    let mut rotations = [Quat::IDENTITY];
    c.read_rod_rotations(&mut rotations).unwrap();
    let sim = rotations[0];
    assert!(abs_f32(sim.dot(bishop)) < 0.9999);
    c.set_lod_state(0.5, 1).unwrap();
    c.read_rod_rotations(&mut rotations).unwrap();
    let halfway = bishop.slerp(sim, 0.5);
    assert!(abs_f32(rotations[0].dot(halfway)) > 0.999999);
    let mut render = [Vec3::ZERO];
    c.interpolate_render_strands(&binding, &mut render).unwrap();
    let offset = halfway.rotate(bishop.inv_rotate(Vec3::X * 0.02));
    assert!((render[0] - c.particle_position(1).unwrap() - offset).length() < 1e-5);
}

#[test]
fn radial_wind_samples_substep_pose_and_spawn_has_no_impulse() {
    let (mut w, mut c) = setup(
        points(vec![Vec3::ZERO], vec![1.0], 0.005),
        SoftBodyConfig3d {
            substeps: 2,
            air_density: 1.0,
            local_space: LocalSpaceConfig3d {
                linear_inertia_scale: 0.0,
                angular_inertia_scale: 0.0,
                ..Default::default()
            },
            ..config()
        },
    );
    // Enable full inertia during activation to expose any spurious spawn displacement.
    c.set_local_space_config(LocalSpaceConfig3d::default())
        .unwrap();
    let p = Vec3::new(5.0, 3.0, 0.0);
    c.set_reference_frame(BodyPose3d::new(p, Quat::IDENTITY), DT)
        .unwrap();
    c.step(&mut w, DT).unwrap();
    assert_eq!(c.particle_velocity(0).unwrap(), Vec3::ZERO);
    assert_eq!(c.particle_position(0).unwrap(), p);
    c.set_local_space_config(LocalSpaceConfig3d {
        linear_inertia_scale: 0.0,
        angular_inertia_scale: 0.0,
        ..Default::default()
    })
    .unwrap();
    c.set_wind_zones(&[WindZone3d::Radial {
        center: p + Vec3::X * 0.1 - Vec3::Y * 0.01,
        strength: 6.0,
        falloff: 10000.0,
    }])
    .unwrap();
    c.set_reference_frame(BodyPose3d::new(p + Vec3::X * 0.2, Quat::IDENTITY), DT)
        .unwrap();
    c.step(&mut w, DT).unwrap();
    relative(
        c.particle_velocity(0).unwrap().y,
        0.1 * 3.0 * 3.0 * DT * 0.5,
        0.01,
    );
}

#[test]
fn degenerate_hinge_rotated_coincidence_and_hard_chain_lengths() {
    let rest = [Vec3::ZERO, Vec3::X, Vec3::Y * 1e8, Vec3::Z * 1e-11];
    for vertices in [[0, 1, 2, 3], [0, 1, 3, 2]] {
        assert!(DihedralBendConstraint3d::from_rest(vertices, &rest, 0.0).is_err());
    }
    let a = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO, Vec3::X],
        vec![0.0, 1.0],
        vec![0.0; 2],
        vec![DistanceConstraint3d::new([0, 1], 1.0, 0.0)],
        vec![],
        vec![],
    )
    .unwrap();
    let mut w = World3d::new();
    let q = Quat::from_axis_angle(Vec3::Z, PI * 0.5);
    let mut c =
        SoftBodyController3d::register(&mut w, 1, a, BodyPose3d::new(Vec3::ZERO, q), config())
            .unwrap();
    c.set_particle_pin(1, Vec3::ZERO).unwrap();
    c.clear_particle_pin(1).unwrap();
    c.step(&mut w, DT).unwrap();
    assert!((c.particle_position(1).unwrap() - Vec3::Y).length() < 1e-5);

    let mut desc = HairStrandDesc3d::new(vec![Vec3::ZERO, Vec3::X * 0.1, Vec3::X * 0.2], 0.02);
    desc.material.angle_limit = Some(0.08);
    desc.material.enable_lra = false;
    let (mut w, mut c) = setup(
        SoftBodyAsset3d::hair_strands(&[desc]).unwrap(),
        SoftBodyConfig3d {
            iterations: 8,
            substeps: 4,
            ..config()
        },
    );
    for _ in 0..10 {
        c.apply_particle_impulse(2, Vec3::Y * 0.05).unwrap();
        c.step(&mut w, DT).unwrap();
        let mut prev = Vec3::X;
        for pair in c.particle_positions().windows(2) {
            let edge = pair[1] - pair[0];
            relative(edge.length(), 0.1, 0.01);
            let dir = edge.normalize_or_zero();
            assert!(prev.dot(dir) >= cos(0.0801));
            prev = dir;
        }
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[test]
fn neo_hookean_parallel_color_with_partial_simd_tail() {
    // Fill all sixteen worker stripes and leave one lane in the last batch.
    let mut rest = Vec::new();
    let mut weights = Vec::new();
    let mut tets = Vec::new();
    for i in 0..257 {
        let p = Vec3::X * (i % 16) as f32 + Vec3::Z * (i / 16) as f32;
        let k = rest.len();
        rest.extend([
            p,
            p + Vec3::X * 0.37,
            p + Vec3::Y * 0.37,
            p + Vec3::Z * 0.37,
        ]);
        weights.extend([0.0, 21.0, 23.0, 25.0]);
        tets.push(
            NeoHookeanTet3d::from_youngs_poisson(
                [k, k + 1, k + 2, k + 3],
                &rest,
                35000.0,
                0.05 + 0.001 * i as f32,
            )
            .unwrap(),
        );
    }
    let a = points(rest, weights, 0.001)
        .with_neo_hookean_tets(tets)
        .unwrap();
    let trace = |mode, pool: &dyn TaskScheduler| {
        let mut w = World3d::try_with_config(
            Vec3::new(1.0, -9.81, 0.4),
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let mut c = SoftBodyController3d::register(
            &mut w,
            1,
            a.clone(),
            pose(),
            SoftBodyConfig3d {
                gravity_scale: 1.0,
                iterations: 4,
                ..config()
            },
        )
        .unwrap();
        c.step_with_scheduler(&mut w, DT, pool).unwrap();
        assert!(c.min_neo_hookean_det_f().unwrap() < 0.99999);
        c.state_digest()
    };
    let expected = trace(SimdMode::Scalar4, &InlineScheduler);
    for n in 1..=16 {
        let pool = ResidentThreadPool::new(n);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            assert_eq!(trace(mode, &pool), expected, "{mode:?}, workers={n}");
        }
    }
}
