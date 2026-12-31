use baryx_3d::*;
use baryx_softbody::*;

const DT: f32 = 1. / 60.;

fn body(asset: SoftBodyAsset3d, self_collision: bool) -> SoftBodyController3d {
    SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1,
            iterations: 1,
            enable_rigid_coupling: false,
            enable_self_collision: self_collision,
            auto_recenter_origin: false,
            air_density: 0.,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn hanging_5k_geodesic_tethers_bound_peak_stretch_in_one_iteration() {
    let grid = SoftBodyAsset3d::cloth_grid(50, 100, 0.05, 0.01, 1e-5, 0.01).unwrap();
    assert!(grid.lra_constraints().is_empty());
    // A hem a thousand times heavier than the fabric above it.
    let mut weights = grid.inverse_masses().to_vec();
    weights[4950..].fill(0.1);
    let asset = SoftBodyAsset3d::try_new(
        grid.rest_positions().to_vec(),
        weights,
        grid.collision_radii().to_vec(),
        grid.distance_constraints().to_vec(),
        grid.bending_constraints().to_vec(),
        vec![],
    )
    .unwrap()
    .with_faces(grid.faces().to_vec())
    .unwrap()
    .with_default_geodesic_lra()
    .unwrap();
    assert_eq!(asset.lra_constraints().len(), 4950);
    let mut cloth = body(asset, false);
    let mut world = World3d::new();
    world.set_gravity(-Vec3::Y * 9.81).unwrap();
    let mut peak = 0.0_f32;
    for _ in 0..16 {
        cloth.step(&mut world, DT).unwrap();
        let x = cloth.particle_positions();
        for i in 50..5000 {
            let rest = (i / 50) as f32 * 0.05;
            let ratio = (x[i] - x[i % 50]).length() / rest;
            assert!(ratio.is_finite());
            peak = baryx_foundation::math::max_f32(peak, ratio - 1.);
        }
    }
    assert!(
        (0.0199..=0.02001).contains(&peak),
        "peak anchor stretch {peak}"
    );
}

#[test]
fn anisotropic_preset_uses_graph_distance_and_respects_free_sheets() {
    let grid = |pins: &[usize]| {
        SoftBodyAsset3d::cloth_anisotropic(3, 2, 1., 2., 1., 0., 0., 0., 0., 0., Some(pins))
            .unwrap()
    };
    let cloth = grid(&[0]);
    assert!(cloth.lra_constraints().is_empty());
    let tethered = cloth.with_default_geodesic_lra().unwrap();
    let far = tethered
        .lra_constraints()
        .iter()
        .find(|r| r.vertex == 5)
        .unwrap();
    let diagonal = Vec3::new(1., 2., 0.).length();
    assert_eq!(far.max_distance, (1. + diagonal) * 1.02);
    assert!(
        grid(&[])
            .with_default_geodesic_lra()
            .unwrap()
            .lra_constraints()
            .is_empty()
    );
}

fn clusters(size: usize, groups: usize) -> Vec<Vec3> {
    let n = size * groups;
    let rest = (0..n)
        .map(|i| Vec3::new((i / size) as f32, (i % size) as f32 * 0.0005, 0.))
        .collect();
    let asset =
        SoftBodyAsset3d::try_new(rest, vec![1.; n], vec![0.04; n], vec![], vec![], vec![]).unwrap();
    let mut cloud = body(asset, true);
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    cloud.step(&mut world, DT).unwrap();
    cloud.particle_positions().to_vec()
}

#[test]
fn pair_and_color_overflow_replay_the_complete_direct_pass() {
    // Twelve overlapping samples per group exceed four pairs per particle.
    // A 66-sample clique exhausts the first vertex's color mask first.
    for (size, groups) in [(12, 100), (66, 16)] {
        let reference = clusters(size, 1);
        assert!(reference[0].y < -0.01);
        for group in clusters(size, groups).chunks_exact(size) {
            for (p, expected) in group.iter().zip(&reference) {
                assert_eq!(p.y.to_bits(), expected.y.to_bits());
            }
        }
    }
}

#[test]
fn contact_dispatch_depends_on_mesh_size_and_matching_size() {
    use ::core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use baryx_core::scheduler::TaskKind;

    struct Probe(AtomicUsize);
    impl TaskScheduler for Probe {
        fn worker_count(&self) -> usize {
            16
        }
        fn scope_workers(&self, kind: TaskKind, count: usize, job: &(dyn Fn(usize) + Send + Sync)) {
            assert_eq!(kind, TaskKind::SolverGang);
            self.0.fetch_max(count, Relaxed);
            for worker in (0..count).rev() {
                job(worker);
            }
        }
    }
    // Isolate self-collision from distance/bending dispatch with disjoint pairs.
    for (n, expected) in [(9 * 9, 0), (15 * 15, 0), (5000, 16)] {
        let probe = Probe(AtomicUsize::new(0));
        let rest = (0..n)
            .map(|i| Vec3::new((i / 2) as f32 * 0.25, (i % 2) as f32 * 0.05, 0.))
            .collect();
        let asset =
            SoftBodyAsset3d::try_new(rest, vec![1.; n], vec![0.04; n], vec![], vec![], vec![])
                .unwrap();
        let mut cloud = body(asset, true);
        let mut world = World3d::new();
        cloud.prepare_step(&mut world, DT, &probe).unwrap();
        assert_eq!(probe.0.load(Relaxed), expected);
        for [a, b] in cloud.particle_positions().as_chunks::<2>().0 {
            assert!(baryx_foundation::math::abs_f32(b.y - a.y - 0.08) < 1e-6);
        }
    }
}
