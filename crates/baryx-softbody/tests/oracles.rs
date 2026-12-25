//! Analytical checks in SI units.
#![forbid(unsafe_code)]
use baryx_3d::*;
use baryx_foundation::math::{max_f32, min_f32};
use baryx_softbody::*;

const DT: f32 = 1. / 60.;

fn sheet(
    w: &mut World3d,
    a: SoftBodyAsset3d,
    p: Vec3,
    c: SoftBodyConfig3d,
) -> SoftBodyController3d {
    SoftBodyController3d::register(w, 1, a, BodyPose3d::new(p, Quat::IDENTITY), c).unwrap()
}

#[test]
fn torn_chain_lra_requires_the_original_anchor_component() {
    let a = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO, Vec3::X, Vec3::X * 2.],
        vec![0., 1., 0.],
        vec![0.; 3],
        vec![
            DistanceConstraint3d::new([0, 1], 1., 0.),
            DistanceConstraint3d::new([1, 2], 1., 0.),
        ],
        vec![],
        vec![],
    )
    .unwrap()
    .with_generated_lra(LraDistanceMode::Geodesic, 1.)
    .unwrap();
    assert_eq!(a.lra_constraints(), &[LraConstraint3d::new(0, 1, 1.)]);
    let mut w = World3d::new();
    let mut s = sheet(
        &mut w,
        a,
        Vec3::ZERO,
        SoftBodyConfig3d {
            substeps: 1,
            gravity_scale: 0.,
            ..Default::default()
        },
    );
    assert!(s.tear_edge(0).unwrap());
    s.set_particle_pin(2, Vec3::X * 12.).unwrap();
    s.step(&mut w, DT).unwrap();
    assert_eq!(s.particle_position(1).unwrap(), Vec3::X * 11.);
}

#[test]
fn independent_explicit_tether_survives_pin_changes_and_unrelated_tears() {
    for edges in [vec![], vec![DistanceConstraint3d::new([1, 2], 1., 0.)]] {
        let a = SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO, Vec3::X, Vec3::X * 2.],
            vec![1.; 3],
            vec![0.; 3],
            edges,
            vec![],
            vec![],
        )
        .unwrap()
        .with_lra_constraints(vec![LraConstraint3d::new(0, 1, 1.)])
        .unwrap();
        let mut w = World3d::new();
        let mut s = sheet(
            &mut w,
            a,
            Vec3::ZERO,
            SoftBodyConfig3d {
                substeps: 1,
                gravity_scale: 0.,
                ..Default::default()
            },
        );
        if !s.asset().distance_constraints().is_empty() {
            assert!(s.tear_edge(0).unwrap());
        }
        s.set_particle_pin(0, Vec3::ZERO).unwrap();
        s.set_particle_pin(1, Vec3::X * 5.).unwrap();
        s.clear_particle_pin(1).unwrap();
        s.step(&mut w, DT).unwrap();
        assert_eq!(s.particle_position(1).unwrap(), Vec3::X);
    }
}

#[test]
fn self_collision_resumes_only_after_the_last_incident_edge_or_face_is_gone() {
    let separation = |a: SoftBodyAsset3d, cuts: &[usize]| {
        let mut w = World3d::new();
        let mut s = sheet(
            &mut w,
            a,
            Vec3::ZERO,
            SoftBodyConfig3d {
                substeps: 1,
                iterations: 1,
                gravity_scale: 0.,
                enable_self_collision: true,
                ..Default::default()
            },
        );
        for &edge in cuts {
            assert!(s.tear_edge(edge).unwrap());
        }
        s.step(&mut w, DT).unwrap();
        (s.particle_position(1).unwrap() - s.particle_position(0).unwrap()).length()
    };
    let edge = DistanceConstraint3d::new([0, 1], 0.5, 0.);
    let pair = |edges| {
        SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO, Vec3::X * 0.5],
            vec![1.; 2],
            vec![0.5; 2],
            edges,
            vec![],
            vec![],
        )
        .unwrap()
    };
    assert_eq!(separation(pair(vec![edge]), &[]), 0.5);
    assert_eq!(separation(pair(vec![edge]), &[0]), 1.);
    assert_eq!(separation(pair(vec![edge, edge]), &[0]), 0.5);
    assert_eq!(separation(pair(vec![edge, edge]), &[0, 1]), 1.);

    // The overlapping pair shares two faces but has no direct distance constraint.
    let faces = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO, Vec3::X * 0.5, Vec3::Y, -Vec3::Y],
        vec![1.; 4],
        vec![0.5, 0.5, 0., 0.],
        vec![
            DistanceConstraint3d::new([0, 2], 1., 0.),
            DistanceConstraint3d::new([0, 3], 1., 0.),
        ],
        vec![],
        vec![],
    )
    .unwrap()
    .with_faces(vec![[0, 1, 2], [0, 3, 1]])
    .unwrap();
    assert_eq!(separation(faces.clone(), &[0]), 0.5);
    assert_eq!(separation(faces, &[0, 1]), 1.);
}

#[test]
fn auto_tear_uses_finite_lengths_and_strict_reported_strain() {
    // Independent edges share a SIMD batch, including the overflowing squared lengths.
    let cases = [
        (0.011, 0.0143),
        // Slightly above the threshold in f64 but indistinguishable in the f32 event.
        (0.007, 0.0091),
        (2e19, 2e19),
        (5e-20, 2e19),
    ];
    let a = SoftBodyAsset3d::try_new(
        cases
            .iter()
            .flat_map(|&(rest, _)| [Vec3::ZERO, Vec3::X * rest])
            .collect(),
        [0., 1.].repeat(cases.len()),
        vec![0.; 2 * cases.len()],
        cases
            .iter()
            .enumerate()
            .map(|(i, &(rest, _))| DistanceConstraint3d::new([2 * i, 2 * i + 1], rest, 0.))
            .collect(),
        vec![],
        vec![],
    )
    .unwrap();
    for simd_mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let mut s = sheet(
            &mut w,
            a.clone(),
            Vec3::ZERO,
            SoftBodyConfig3d {
                max_edge_strain: 0.3,
                enable_rigid_coupling: false,
                auto_recenter_origin: false,
                ..Default::default()
            },
        );
        for (i, &(_, len)) in cases.iter().enumerate() {
            s.set_particle_pin(2 * i + 1, Vec3::X * len).unwrap();
        }
        s.step(&mut w, DT).unwrap();
        assert_eq!(s.torn_edge_count(), 1);
        assert_eq!(
            s.tear_events(),
            &[SoftBodyTearEvent {
                edge_index: 3,
                vertices: [6, 7],
                strain: f32::MAX,
            }]
        );
        // Releasing the long, unstretched edge must also leave the XPBD correction finite.
        s.clear_particle_pin(5).unwrap();
        s.step(&mut w, DT).unwrap();
        assert_eq!(s.particle_position(5).unwrap(), Vec3::X * 2e19);
        assert!(!s.is_edge_torn(2) && s.tear_events().is_empty());
    }
}

#[test]
fn hanging_mass_first_update_and_equilibrium() {
    let mut prior = 1.;
    for alpha in [0.005, 0.001, 0.0001, 0.] {
        let mut w = World3d::new();
        w.set_gravity(-Vec3::Y * 10.).unwrap();
        let a = SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO, -Vec3::Y],
            vec![0., 0.5],
            vec![0.; 2],
            vec![DistanceConstraint3d::new([0, 1], 1., alpha)],
            vec![],
            vec![],
        )
        .unwrap();
        let mut s = sheet(
            &mut w,
            a,
            Vec3::ZERO,
            SoftBodyConfig3d {
                substeps: 1,
                iterations: 1,
                damping: 0.,
                ..Default::default()
            },
        );
        s.step(&mut w, DT).unwrap();
        let first = -s.particle_positions()[1].y - 1.;
        let expected = 10. * DT * DT * alpha / (alpha + 0.5 * DT * DT);
        assert!((first - expected).abs() < 1e-6);
        for _ in 0..900 {
            s.step(&mut w, DT).unwrap();
        }
        let stretch = -s.particle_positions()[1].y - 1.;
        println!(
            "alpha={alpha}, first={first}, equilibrium={stretch}, error={}",
            (stretch - 20. * alpha).abs()
        );
        assert!((stretch - 20. * alpha).abs() < 2e-5 && stretch < prior);
        prior = stretch;
    }
}

#[test]
fn hanging_drape_bounds_every_edge() {
    let mut w = World3d::new();
    let a = SoftBodyAsset3d::cloth_grid(9, 9, 0.12, 0.02, 1e-6, 0.002).unwrap();
    let edges = a.distance_constraints().to_vec();
    let mut s = sheet(&mut w, a, Vec3::Y, Default::default());
    s.set_wind(Vec3::Z * 2.).unwrap();
    let mut peak = 0f32;
    for _ in 0..120 {
        s.step(&mut w, DT).unwrap();
        let x = s.particle_positions();
        assert!(x.iter().all(|p| p.is_finite()));
        for e in &edges {
            let [i, j] = e.vertices;
            peak = max_f32(peak, ((x[i] - x[j]).length() / e.rest_length - 1.).abs());
        }
    }
    println!("peak drape strain={peak}");
    assert!(peak < 0.02);
    assert!(s.particle_positions()[76].z > 0.01);
}

#[test]
fn cube_drop_bounces_without_inversion() {
    let mut w = World3d::new();
    let floor = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(5., 0.5, 5.)).unwrap(),
        )),
    )
    .unwrap();
    let a = SoftBodyAsset3d::tetrahedral_box(2, 2, 2, 0.2, 0.1, 1e-6, 1e-10).unwrap();
    let tets = a.volume_constraints().to_vec();
    assert_eq!(tets.len(), 48);
    let rest: f32 = tets.iter().map(|t| t.rest_volume).sum();
    assert!((rest - 0.064).abs() < 1e-6);
    let mut s = sheet(
        &mut w,
        a,
        Vec3::Y * 0.6,
        SoftBodyConfig3d {
            restitution: 0.65,
            substeps: 8,
            iterations: 4,
            ..Default::default()
        },
    );
    let (mut peak, mut bounce, mut min) = (0f32, 0f32, 1f32);
    for _ in 0..70 {
        s.step(&mut w, DT).unwrap();
        let x = s.particle_positions();
        let mut total = 0.;
        for tet in &tets {
            let [a, b, c, d] = tet.vertices.map(|i| x[i]);
            let v = (b - a).cross(c - a).dot(d - a) / 6.;
            assert!(v > 0.);
            total += v;
        }
        peak = max_f32(peak, (total / rest - 1.).abs());
        min = min_f32(min, x[0].y);
        bounce = max_f32(
            bounce,
            s.particle_velocities().iter().map(|v| v.y).sum::<f32>() / 27.,
        );
    }
    println!("peak volume error={peak}, rebound={bounce}, min={min}");
    assert!(peak < 0.005 && bounce > 0.5 && min > 0.07 && min < 0.1);
}

#[test]
fn malformed_assets_and_high_valence_colors() {
    assert!(SoftBodyAsset3d::cloth_grid(usize::MAX, 2, 1., 1., 0., 0.).is_err());
    assert!(SoftBodyAsset3d::tetrahedral_box(1, 1, 1, 1., 0., 0., 0.).is_err());
    let mesh = |e| {
        SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO, Vec3::X],
            vec![0., 1.],
            vec![0.; 2],
            e,
            vec![],
            vec![],
        )
    };
    for bad in [
        DistanceConstraint3d::new([0, 2], 1., 0.),
        DistanceConstraint3d::new([0, 1], 1., -1.),
        DistanceConstraint3d::new([0, 0], 1., 0.),
        DistanceConstraint3d::new([0, 1], f32::NAN, 0.),
    ] {
        assert!(mesh(vec![bad]).is_err());
    }
    let m = mesh(vec![DistanceConstraint3d::new([0, 1], 1., 0.); 130]).unwrap();
    assert_eq!(m.constraint_batches()[0].len(), 130);
}

#[test]
fn collapsed_and_inverted_tetrahedra_recover_orientation() {
    for collapse in [false, true] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let a = SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z],
            vec![1.; 4],
            vec![0.; 4],
            vec![],
            vec![],
            vec![VolumeConstraint3d::new([0, 1, 2, 3], 1. / 6., 0.)],
        )
        .unwrap();
        let mut s = sheet(
            &mut w,
            a,
            Vec3::ZERO,
            SoftBodyConfig3d {
                substeps: 1,
                iterations: 6,
                ..Default::default()
            },
        );
        if collapse {
            for i in 0..4 {
                s.set_particle_pin(i, Vec3::ZERO).unwrap();
                s.clear_particle_pin(i).unwrap();
            }
        } else {
            s.set_particle_pin(3, -Vec3::Z).unwrap();
            s.clear_particle_pin(3).unwrap();
        }
        s.step(&mut w, DT).unwrap();
        let x = s.particle_positions();
        let volume = (x[1] - x[0]).cross(x[2] - x[0]).dot(x[3] - x[0]);
        assert!(
            (volume - 1.).abs() < 0.001,
            "collapse={collapse}, 6V={volume}"
        );
    }
}

#[test]
fn coincident_particles_separate_and_bounds_include_radii() {
    let mut w = World3d::new();
    let a = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO; 2],
        vec![1.; 2],
        vec![0.1; 2],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let mut s = sheet(
        &mut w,
        a,
        Vec3::ZERO,
        SoftBodyConfig3d {
            enable_self_collision: true,
            substeps: 1,
            ..Default::default()
        },
    );
    s.step(&mut w, DT).unwrap();
    let x = s.particle_positions();
    assert!(((x[1] - x[0]).length() - 0.2).abs() < 1e-6);
    let bounds = s.world_aabb();
    assert!(bounds.min.x <= -0.2 && bounds.max.x >= 0.2);
}

#[test]
fn coincident_distance_constraint_uses_rest_direction() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO, Vec3::ZERO],
        vec![1.; 2],
        vec![0.; 2],
        vec![DistanceConstraint3d::new([0, 1], 1., 0.)],
        vec![],
        vec![],
    )
    .unwrap();
    let mut s = sheet(
        &mut w,
        asset,
        Vec3::ZERO,
        SoftBodyConfig3d {
            substeps: 1,
            iterations: 1,
            ..Default::default()
        },
    );
    s.step(&mut w, DT).unwrap();
    let delta = s.particle_positions()[1] - s.particle_positions()[0];
    assert!(delta.is_finite() && (delta.length() - 1.).abs() < 1e-6);
}

#[test]
fn very_large_compliance_stays_finite_for_all_constraint_families() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z],
        vec![1.; 4],
        vec![0.; 4],
        vec![DistanceConstraint3d::new([0, 1], 1., 1e30)],
        vec![BendingConstraint3d::new([0, 1, 2, 3], 0., 1e30)],
        vec![VolumeConstraint3d::new([0, 1, 2, 3], 1. / 6., 1e30)],
    )
    .unwrap();
    let mut s = sheet(
        &mut w,
        asset,
        Vec3::ZERO,
        SoftBodyConfig3d {
            substeps: 1,
            iterations: 1,
            ..Default::default()
        },
    );
    s.step(&mut w, 1e-5).unwrap();
    assert!(s.particle_positions().iter().all(|p| p.is_finite()));
}

#[test]
fn one_iteration_inverted_tetrahedron_recovers_orientation_with_high_compliance() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z],
        vec![1.; 4],
        vec![0.; 4],
        vec![],
        vec![],
        vec![VolumeConstraint3d::new([0, 1, 2, 3], 1. / 6., 1e30)],
    )
    .unwrap();
    let mut s = sheet(
        &mut w,
        asset,
        Vec3::ZERO,
        SoftBodyConfig3d {
            substeps: 1,
            iterations: 1,
            ..Default::default()
        },
    );
    s.set_particle_pin(3, -Vec3::Z).unwrap();
    s.clear_particle_pin(3).unwrap();
    s.step(&mut w, DT).unwrap();
    let x = s.particle_positions();
    let volume = (x[1] - x[0]).cross(x[2] - x[0]).dot(x[3] - x[0]);
    assert!(volume > 0.);
}

#[test]
fn slack_chain_settles_to_a_symmetric_catenary() {
    let mut w = World3d::new();
    let n = 17;
    let x = (0..n).map(|i| Vec3::X * (i as f32 * 0.1)).collect();
    let mut masses = vec![10.; n];
    masses[0] = 0.;
    masses[n - 1] = 0.;
    let edges = (0..n - 1)
        .map(|i| DistanceConstraint3d::new([i, i + 1], 0.1, 0.))
        .collect();
    let a = SoftBodyAsset3d::try_new(x, masses, vec![0.01; n], edges, vec![], vec![]).unwrap();
    let mut s = sheet(
        &mut w,
        a,
        Vec3::ZERO,
        SoftBodyConfig3d {
            damping: 4.,
            iterations: 8,
            ..Default::default()
        },
    );
    s.set_particle_pin(n - 1, Vec3::X * 1.4).unwrap();
    for _ in 0..240 {
        s.step(&mut w, DT).unwrap();
    }
    let x = s.particle_positions();
    let mut peak = 0.;
    for pair in x.windows(2) {
        peak = max_f32(peak, ((pair[1] - pair[0]).length() * 10. - 1.).abs());
    }
    let sag = -x[8].y;
    println!("catenary sag={sag}, max strain={peak}");
    assert!(peak < 0.02 && (x[8].x - 0.7).abs() < 0.005 && (sag - 0.34).abs() < 0.015);
}
