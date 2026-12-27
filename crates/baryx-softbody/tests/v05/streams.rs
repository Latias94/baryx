//! Stream consistency across rollback, topology changes, precision and scheduling.
use super::*;
use baryx_core::RollbackParticipant;

#[test]
fn render_adjacency_tracks_tear_and_rollback() {
    let mut w = World3d::new();
    let a = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z],
        vec![1.; 4],
        vec![0.01; 4],
        vec![DistanceConstraint3d::new(
            [1, 2],
            baryx_foundation::math::sqrt_f32(2.0),
            0.,
        )],
        vec![],
        vec![],
    )
    .unwrap()
    .with_faces(vec![[0, 1, 2], [0, 2, 3]])
    .unwrap();
    let mut c = register(&mut w, a);
    let mut s = RenderReadbackScratch3d::new(&c).unwrap();
    let mut out = [RenderVertex3d::default(); 4];
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut snapshot_payload = Vec::new();
    c.capture_state(&mut snapshot_payload);
    let first = c
        .write_render_vertices(Vec3::ZERO, None, &mut out, &mut s)
        .unwrap();
    assert!(out[0].normal[0] > 0.7 && out[0].normal[2] > 0.7);
    let expected = out;
    assert!(c.tear_edge(0).unwrap());
    let cut = c
        .write_render_vertices(Vec3::ZERO, None, &mut out, &mut s)
        .unwrap();
    assert_eq!(cut.topology_epoch, first.topology_epoch + 1);
    assert_eq!(out[0].normal, [1., 0., 0., 0.]);
    assert_eq!(out[1].normal, [0., 1., 0., 0.]);
    w.restore_snapshot(&snapshot).unwrap();
    c.restore_state(&snapshot_payload).unwrap();
    let restored = c
        .write_render_vertices(Vec3::ZERO, None, &mut out, &mut s)
        .unwrap();
    assert_eq!(restored.topology_epoch, cut.topology_epoch + 1);
    assert_eq!(out, expected);
}

#[test]
fn sparse_rows_use_reverse_lookup_for_both_live_reads_and_freeze() {
    let a = particles(vec![Vec3::ZERO, Vec3::X, Vec3::Y])
        .with_skinned_constraints(vec![
            SkinnedConstraint3d::new(2, 0., 0., 0.),
            SkinnedConstraint3d::new(0, 0., 0., 0.),
        ])
        .unwrap();
    assert_eq!(a.skinned_row(1), None);
    let mut w = World3d::new();
    let mut c = register(&mut w, a);
    c.update_skinned_targets(&[Vec3::Z, -Vec3::X], &[]).unwrap();
    c.set_lod_state(0., 1).unwrap();
    let expected = [-Vec3::X, Vec3::X, Vec3::Z];
    assert_eq!(c.particle_positions(), expected);
    c.step(&mut w, DT).unwrap();
    c.set_lod_state(1., 1).unwrap();
    assert_eq!(c.particle_positions(), expected);
}

#[cfg(feature = "f64-world")]
#[test]
fn render_subtracts_far_origin_before_rounding() {
    let mut w = World3dF64::new();
    let origin = DVec3::new(1e10, 1e10, -1e10);
    let c = SoftBodyController3dF64::register(
        &mut w,
        1,
        particles(vec![Vec3::X * 0.125]),
        BodyPose3d::new(origin, Quat::IDENTITY),
        Default::default(),
    )
    .unwrap();
    let mut s = RenderReadbackScratch3d::new(&c).unwrap();
    let mut out = [RenderVertex3d::default()];
    c.write_render_vertices(origin, None, &mut out, &mut s)
        .unwrap();
    assert_eq!(out[0].position, [0.125, 0., 0., 1.]);
}

#[cfg(all(feature = "std", feature = "bytemuck", not(target_arch = "wasm32")))]
#[test]
fn swept_cloth_and_render_bytes_match_across_host_widths_and_workers() {
    fn trace(mode: SimdMode, pool: &dyn TaskScheduler) -> ([u8; 32], Vec<u8>) {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let a = SoftBodyAsset3d::cloth_grid(13, 9, 0.04, 0.02, 1e-5, 0.001).unwrap();
        let uv: Vec<_> = a.rest_positions().iter().map(|p| [p.x, -p.y]).collect();
        let mut c = register(&mut w, a);
        let shape = |z| {
            LocalCollider3d::tapered_capsule(
                Vec3::new(0.2, -0.1, z),
                Vec3::new(0.2, -0.35, z),
                0.045,
                0.025,
            )
        };
        c.set_local_colliders(&[shape(-0.3)]).unwrap();
        c.update_local_collider_pose(0, shape(0.3).shape).unwrap();
        c.step_with_scheduler(&mut w, DT, pool).unwrap();
        assert!(c.particle_position(5 + 13 * 5).unwrap().z > 0.3);
        let mut s = RenderReadbackScratch3d::new(&c).unwrap();
        let mut out = vec![RenderVertex3d::default(); uv.len()];
        c.write_render_vertices(Vec3::ZERO, Some(&uv), &mut out, &mut s)
            .unwrap();
        (c.state_digest(), bytemuck::cast_slice(&out).to_vec())
    }
    let reference = trace(SimdMode::Scalar4, &InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            let actual = trace(mode, &pool);
            assert_eq!(actual.0, reference.0, "{workers} workers, {mode:?}");
            assert!(
                actual.1 == reference.1,
                "render stream, {workers} workers, {mode:?}"
            );
        }
    }
}
