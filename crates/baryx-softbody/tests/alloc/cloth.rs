use super::{COUNTER, MEASURE};
use baryx_3d::*;
use baryx_core::RollbackParticipant;
use baryx_softbody::*;

const DT: f32 = 1.0 / 60.0;

fn controller(asset: SoftBodyAsset3d, config: SoftBodyConfig3d) -> SoftBodyController3d {
    SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            enable_self_collision: true,
            enable_rigid_coupling: false,
            substeps: 1,
            gravity_scale: 0.,
            ..config
        },
    )
    .unwrap()
}

// Four accordion panels. Interior samples start 30 mm inside each other's
// 80 mm contact diameter and the middle two panels participate in two colors.
fn folded_sheet() -> SoftBodyController3d {
    let grid = SoftBodyAsset3d::cloth_grid(50, 100, 0.1, 1., 0.01, 0.01).unwrap();
    let rest = (0..5000)
        .map(|i| {
            let layer = i / 1250;
            let row = i / 50 % 25;
            let y = if layer % 2 == 0 { row } else { 24 - row };
            Vec3::new(
                (i % 50) as f32 * 0.1,
                -(y as f32) * 0.1,
                layer as f32 * 0.05,
            )
        })
        .collect();
    let asset = SoftBodyAsset3d::try_new(
        rest,
        vec![1.; 5000],
        grid.collision_radii().to_vec(),
        grid.distance_constraints().to_vec(),
        vec![],
        vec![],
    )
    .unwrap()
    .with_faces(grid.faces().to_vec())
    .unwrap();
    controller(
        asset,
        SoftBodyConfig3d {
            iterations: 4,
            ..Default::default()
        },
    )
}

#[test]
fn folded_5k_across_widths_and_workers() {
    let _guard = MEASURE.lock().unwrap();
    let mut sheet = folded_sheet();
    let mut snapshot = Vec::new();
    sheet.capture_state(&mut snapshot);
    let mut run = |mode, pool: &dyn TaskScheduler| {
        let mut world = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        sheet.restore_state(&snapshot).unwrap();
        sheet.prepare_step(&mut world, DT, pool).unwrap();
        let digest = sheet.state_digest();
        let x = sheet.particle_positions();
        let mut worst = 0.0f32;
        for layer in 0..3 {
            for row in 0..25 {
                for col in 0..50 {
                    let i = layer * 1250 + row * 50 + col;
                    let j = (layer + 1) * 1250 + (24 - row) * 50 + col;
                    if j - i > 50 {
                        // omit the structural edge across each crease
                        worst = baryx_foundation::math::max_f32(worst, 0.08 - (x[j].z - x[i].z));
                    }
                }
            }
        }
        assert!(worst < 0.005, "residual penetration {worst} m");
        digest
    };
    let reference = run(SimdMode::Scalar4, &InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        assert_eq!(pool.worker_count(), workers);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
            #[cfg(not(target_arch = "x86_64"))]
            SimdMode::Auto,
        ] {
            assert_eq!(
                run(mode, &pool),
                reference,
                "{mode:?} with {workers} workers"
            );
        }
    }
}

#[test]
fn folded_5k_parallel_replay_reuses_storage() {
    let _guard = MEASURE.lock().unwrap();
    let mut sheet = folded_sheet();
    let pool = ResidentThreadPool::new(4);
    let mut world = World3d::new();
    let mut state = Vec::new();
    let mut after = Vec::new();
    sheet.capture_state(&mut state);
    let mut snap = World3dSnapshot::default();
    world.capture_snapshot(&mut snap);
    let mut replay = || {
        world.restore_snapshot(&snap).unwrap();
        sheet.restore_state(&state).unwrap();
        sheet.step_with_scheduler(&mut world, DT, &pool).unwrap();
        sheet.capture_state(&mut after);
        sheet.state_digest()
    };
    let expected = replay();
    let before = COUNTER.counts();
    for _ in 0..3 {
        assert_eq!(replay(), expected);
    }
    assert_eq!(COUNTER.counts(), before);
}

#[test]
fn progressive_seam_cuts_remove_exclusions_and_tethers_on_replay() {
    let _guard = MEASURE.lock().unwrap();
    // Splitting the fan creates edge 3 (4,2), a copy of edge 1 (0,2).
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO, Vec3::X, Vec3::Y, -Vec3::X],
        vec![1., 0., 0., 0.],
        vec![0.1; 4],
        (1..=3)
            .map(|v| DistanceConstraint3d::new([0, v], 1., 100.))
            .collect(),
        vec![],
        vec![],
    )
    .unwrap()
    .with_faces(vec![[0, 1, 2], [0, 2, 3]])
    .unwrap()
    .with_lra_constraints(vec![LraConstraint3d::new(2, 0, 1.)])
    .unwrap();
    let mut fan = controller(
        asset,
        SoftBodyConfig3d {
            tear_mode: TearMode::VertexSplit,
            max_split_vertices: 1,
            iterations: 1,
            ..Default::default()
        },
    );
    let mut world = World3d::new();
    assert!(fan.tear_edge(0).unwrap());
    assert_eq!(fan.split_vertex_count(), 1);
    fan.step(&mut world, DT).unwrap();
    // Remove the right face. Only the duplicate edge now prevents separation.
    assert!(fan.tear_edge(0).unwrap());
    assert!(fan.is_face_torn(0));
    fan.set_particle_pin(2, Vec3::Y * 0.05).unwrap();
    fan.step(&mut world, DT).unwrap();
    let mut snap = World3dSnapshot::default();
    world.capture_snapshot(&mut snap);
    let mut bytes = Vec::new();
    fan.capture_state(&mut bytes);
    let before = COUNTER.counts();
    let mut branch = || {
        for _ in 0..3 {
            fan.step(&mut world, DT).unwrap();
            assert!(fan.particle_position(4).unwrap().length() < 0.001);
        }
        assert!(fan.tear_edge(3).unwrap());
        assert!(fan.is_edge_torn(3));
        fan.step(&mut world, DT).unwrap();
        assert!(fan.particle_position(4).unwrap().y < -0.149);
        assert!(fan.particle_position(0).unwrap().length() < 0.001);
        fan.set_particle_pin(2, Vec3::Y * 2.).unwrap();
        for _ in 0..3 {
            fan.step(&mut world, DT).unwrap();
        }
        assert!(fan.particle_position(4).unwrap().y < 0.);
        assert!(fan.particle_position(0).unwrap().y >= 0.999);
        let digest = fan.state_digest();
        world.restore_snapshot(&snap).unwrap();
        fan.restore_state(&bytes).unwrap();
        digest
    };
    let reference = branch();
    assert_eq!(branch(), reference);
    assert_eq!(COUNTER.counts(), before);
}
