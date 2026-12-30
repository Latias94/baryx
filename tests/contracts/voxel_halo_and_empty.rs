//! Public-API contract tests for `VoxelGrid3d` boundary halos, legal empty/sealed chunks,
//! compact `BARYXWLD` v1 voxel encoding, and v0.7 `f64-world` convenience aliases.

use crate::DT;
use baryx::d3::{
    Aabb3, BinaryLimits, BodyDesc3d, Box3d, DVec3, DigestMode, QueryFilter3d, Ray3d, ScaledShape3d,
    Shape3d, ShapeDesc3d, Sphere3d, Vec3, VoxelBoundaryHalo3d, VoxelGrid3d, World3d,
    World3dSnapshot, prepare_static_chunk_voxels,
};
use std::sync::Arc;

#[test]
fn voxel_boundary_halo_eliminates_cross_chunk_seam_snags() {
    let mut world = World3d::new();
    let dims = [16, 2, 16];
    let solid_slab = vec![0xFFu8; (16 * 2 * 16) / 8];

    // Left chunk at x in [0, 16] has +X neighbor (face 1) completely solid.
    let mut left_halo = VoxelBoundaryHalo3d::try_empty(dims).unwrap();
    for z in 0..16 {
        for y in 0..2 {
            left_halo.set_face_solid(1, y, z, true).unwrap();
        }
    }
    let left_grid = Arc::new(
        VoxelGrid3d::try_new_with_boundary_halo(
            dims,
            Vec3::ONE,
            solid_slab.clone(),
            None,
            Some(left_halo),
        )
        .unwrap(),
    );
    // Right chunk at x in [16, 32] has -X neighbor (face 0) completely solid.
    let mut right_halo = VoxelBoundaryHalo3d::try_empty(dims).unwrap();
    for z in 0..16 {
        for y in 0..2 {
            right_halo.set_face_solid(0, y, z, true).unwrap();
        }
    }
    let right_grid = Arc::new(
        VoxelGrid3d::try_new_with_boundary_halo(
            dims,
            Vec3::ONE,
            solid_slab,
            None,
            Some(right_halo),
        )
        .unwrap(),
    );

    // Internal vertical seam faces are culled and top edges along x=16 are flat (-1).
    for z in 0..16 {
        assert!(left_grid.face_triangle(15, 1, z, 1, 0).is_none());
        assert!(right_grid.face_triangle(0, 1, z, 0, 0).is_none());
        let left_top_0 = left_grid.edge_angles(15, 1, z, 3, 0).unwrap();
        let left_top_1 = left_grid.edge_angles(15, 1, z, 3, 1).unwrap();
        assert!(
            left_top_0
                .iter()
                .chain(&left_top_1)
                .all(|&a| a == -1 || a > 0),
            "unexpected concave edge on flat top seam"
        );
        // On an interior z cell (z=8), every edge of both top triangles is flat (-1).
        if z == 8 {
            assert_eq!(left_top_0, [-1, -1, -1]);
            assert_eq!(left_top_1, [-1, -1, -1]);
            assert_eq!(right_grid.edge_angles(0, 1, z, 3, 0).unwrap(), [-1, -1, -1]);
            assert_eq!(right_grid.edge_angles(0, 1, z, 3, 1).unwrap(), [-1, -1, -1]);
        }
    }

    let left_body = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(left_body, ShapeDesc3d::new(Shape3d::Voxels(left_grid)))
        .unwrap();
    let right_body = world
        .create_body(BodyDesc3d::static_at(Vec3::new(16.0, 0.0, 0.0)))
        .unwrap();
    world
        .attach_shape(right_body, ShapeDesc3d::new(Shape3d::Voxels(right_grid)))
        .unwrap();

    // Slide a frictionless box cleanly across the chunk seam at x = 16 without vertical snagging.
    let mut slider_desc = BodyDesc3d::dynamic_at(Vec3::new(13.0, 2.5, 8.0));
    slider_desc.linear_velocity = Vec3::new(8.0, 0.0, 0.0);
    slider_desc.linear_damping = 0.0;
    slider_desc.fixed_rotation = true;
    let slider = world.create_body(slider_desc).unwrap();
    let mut box_shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    box_shape.friction = 0.0;
    box_shape.restitution = 0.0;
    world.attach_shape(slider, box_shape).unwrap();

    let mut max_vy = 0.0_f32;
    for _ in 0..45 {
        world.step(DT).unwrap();
        let (v, _) = world.body_velocity(slider).unwrap();
        max_vy = baryx::math::max_f32(max_vy, v.y.abs());
    }
    let end = world.body_transform(slider).unwrap().p;
    assert!(
        end.x > 18.0,
        "box should have crossed x=16 seam, got x={}",
        end.x
    );
    assert!(
        max_vy < 0.05,
        "chunk seam with boundary halo should not kick slider vertically: max |vy|={max_vy}"
    );
}

#[test]
fn voxel_binary_encoding_skips_absent_materials_and_roundtrips_empty_and_haloed_chunks() {
    // 1. Measure incremental wire size of a 16x16x16 no-material voxel chunk (2nd distinct chunk
    //    vs 1st chunk isolates exact shape payload + shape descriptor overhead).
    let mut one_chunk = World3d::new();
    let host = one_chunk
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let chunk16_a =
        Arc::new(VoxelGrid3d::try_new([16, 16, 16], Vec3::ONE, vec![0xAA; 512], None).unwrap());
    one_chunk
        .attach_shape(host, ShapeDesc3d::new(Shape3d::Voxels(chunk16_a)))
        .unwrap();
    let mut one_wire = Vec::new();
    one_chunk.encode_binary_state(&mut one_wire).unwrap();

    let chunk16_b =
        Arc::new(VoxelGrid3d::try_new([16, 16, 16], Vec3::ONE, vec![0x55; 512], None).unwrap());
    one_chunk
        .attach_shape(host, ShapeDesc3d::new(Shape3d::Voxels(chunk16_b)))
        .unwrap();
    let mut two_wire = Vec::new();
    one_chunk.encode_binary_state(&mut two_wire).unwrap();
    let delta_bytes = two_wire.len().saturating_sub(one_wire.len());
    assert!(
        delta_bytes < 700,
        "16^3 no-material voxel chunk increment should be ~600 B (was ~8.8 KiB), got {delta_bytes} B"
    );

    // 2. Round-trip empty, buried-sealed, mirrored+12-edge-haloed, and material voxel chunks.
    let mut rich = World3d::new();
    let body = rich.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();

    let empty_vg = Arc::new(VoxelGrid3d::try_new([4, 4, 4], Vec3::ONE, vec![0; 8], None).unwrap());
    assert!(empty_vg.is_empty());
    assert!(!empty_vg.has_exposed_surface());
    rich.attach_shape(body, ShapeDesc3d::new(Shape3d::Voxels(empty_vg)))
        .unwrap();

    let sealed_halo =
        VoxelBoundaryHalo3d::try_from_faces([2, 2, 2], core::array::from_fn(|_| vec![0x0F]))
            .unwrap();
    let buried_vg = Arc::new(
        VoxelGrid3d::try_new_with_boundary_halo(
            [2, 2, 2],
            Vec3::ONE,
            vec![0xFF],
            None,
            Some(sealed_halo),
        )
        .unwrap(),
    );
    assert!(!buried_vg.has_exposed_surface());
    rich.attach_shape(body, ShapeDesc3d::new(Shape3d::Voxels(buried_vg)))
        .unwrap();

    let mut edge_halo = VoxelBoundaryHalo3d::try_empty_with_edges([2, 1, 2]).unwrap();
    edge_halo.set_face_solid(1, 0, 1, true).unwrap();
    edge_halo.set_edge_solid(11, 1, true).unwrap();
    let mirrored_vg = Arc::new(
        VoxelGrid3d::try_new_with_boundary_halo(
            [2, 1, 2],
            Vec3::ONE,
            vec![0x0F],
            None,
            Some(edge_halo),
        )
        .unwrap(),
    );
    let scaled_vg = Arc::new(
        ScaledShape3d::try_new(Shape3d::Voxels(mirrored_vg), Vec3::new(-1.0, 2.0, 1.0)).unwrap(),
    );
    rich.attach_shape(body, ShapeDesc3d::new(Shape3d::Scaled(scaled_vg)))
        .unwrap();

    let mat_vg = Arc::new(
        VoxelGrid3d::try_new([2, 2, 2], Vec3::splat(0.5), vec![0x0F], Some(vec![7; 8])).unwrap(),
    );
    rich.attach_shape(body, ShapeDesc3d::new(Shape3d::Voxels(mat_vg)))
        .unwrap();

    let mut wire = Vec::new();
    rich.encode_binary_state(&mut wire).unwrap();
    let mut restored = World3d::new();
    restored.decode_binary_state(&wire).unwrap();
    assert_eq!(
        rich.state_digest(DigestMode::ExactInternal).unwrap(),
        restored.state_digest(DigestMode::ExactInternal).unwrap()
    );

    // 3. Verify 50 distinct 16^3 no-material chunks fit cleanly within max_vertices = 50 * 512.
    let mut many = World3d::new();
    let terrain = many.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    for i in 0..50usize {
        let mut occ = vec![0u8; 512];
        occ[i] = 1;
        let vg = Arc::new(VoxelGrid3d::try_new([16, 16, 16], Vec3::ONE, occ, None).unwrap());
        many.attach_shape(terrain, ShapeDesc3d::new(Shape3d::Voxels(vg)))
            .unwrap();
    }
    let mut many_wire = Vec::new();
    many.encode_binary_state(&mut many_wire).unwrap();
    let exact = BinaryLimits {
        max_vertices: 50 * 512,
        ..BinaryLimits::default()
    };
    World3d::new()
        .decode_binary_state_with_limits(&many_wire, exact)
        .unwrap();
}

#[test]
fn voxel_runtime_mine_to_empty_refill_rollback_and_empty_streaming_chunk() {
    let mut world = World3d::new();
    let chunk_body = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let vg = Arc::new(VoxelGrid3d::try_new([1, 1, 1], Vec3::ONE, vec![1], None).unwrap());
    let shape_id = world
        .attach_shape(chunk_body, ShapeDesc3d::new(Shape3d::Voxels(vg)))
        .unwrap();

    // Place a sleeping ball resting on top of cell [0, 0, 0] (top face y = 1.0).
    let mut ball_desc = BodyDesc3d::dynamic_at(Vec3::new(0.5, 1.5, 0.5));
    ball_desc.start_asleep = true;
    let ball = world.create_body(ball_desc).unwrap();
    world
        .attach_shape(
            ball,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    world.sync_queries().unwrap();

    let probe = Ray3d {
        origin: Vec3::new(0.5, 4.0, 0.5),
        dir: -Vec3::Y,
        max_t: 10.0,
    };
    let only_chunk = QueryFilter3d::ALL.exclude_bodies(core::slice::from_ref(&ball));
    assert!(world.cast_ray(probe, only_chunk).unwrap().is_some());

    let mut snap_solid = World3dSnapshot::default();
    world.capture_snapshot(&mut snap_solid);
    let digest_solid = world.state_digest(DigestMode::ExactInternal).unwrap();

    // Mine the last solid cell -> legal empty state, shape_id stays live, ball wakes and falls.
    world
        .modify_voxel_cells(shape_id, &[([0, 0, 0], false)])
        .unwrap();
    let Shape3d::Voxels(after_empty) = &world.shape(shape_id).unwrap().shape else {
        panic!("expected voxel shape");
    };
    assert!(after_empty.is_empty());
    assert_eq!(after_empty.local_aabb(), Aabb3::EMPTY);
    assert!(world.cast_ray(probe, only_chunk).unwrap().is_none());
    assert_eq!(world.is_body_awake(ball), Some(true));

    let mut snap_empty = World3dSnapshot::default();
    world.capture_snapshot(&mut snap_empty);
    let digest_empty = world.state_digest(DigestMode::ExactInternal).unwrap();

    // Step 15 frames (0.25 s -> ~0.306 m free fall) and verify the ball falls freely through the mined-out chunk.
    for _ in 0..15 {
        world.step(DT).unwrap();
    }
    assert!(world.body_transform(ball).unwrap().p.y < 1.25);

    // Refill in place with the same ShapeId -> proxy re-inserted and raycast hits again.
    world
        .modify_voxel_cells(shape_id, &[([0, 0, 0], true)])
        .unwrap();
    assert!(world.cast_ray(probe, only_chunk).unwrap().is_some());

    // Seal all 6 faces of the [1, 1, 1] chunk with a boundary halo -> zero exposed surface, proxy removed, ray misses.
    let sealed =
        VoxelBoundaryHalo3d::try_from_faces([1, 1, 1], core::array::from_fn(|_| vec![1])).unwrap();
    world
        .set_voxel_boundary_halo(shape_id, Some(sealed))
        .unwrap();
    assert!(world.cast_ray(probe, only_chunk).unwrap().is_none());

    // Roll back to empty snapshot, then back to solid snapshot -> exact 0-bit digest parity.
    world.restore_snapshot(&snap_empty).unwrap();
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        digest_empty
    );
    assert!(world.cast_ray(probe, only_chunk).unwrap().is_none());

    world.restore_snapshot(&snap_solid).unwrap();
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        digest_solid
    );
    assert!(world.cast_ray(probe, only_chunk).unwrap().is_some());

    // Streaming: preparing, mounting, shifting origin, and encoding an empty voxel chunk works.
    let empty_chunk = VoxelGrid3d::try_new([4, 4, 4], Vec3::ONE, vec![0; 8], None).unwrap();
    let blob = prepare_static_chunk_voxels(empty_chunk, DVec3::new(100.0, 0.0, 0.0)).unwrap();
    world.queue_static_chunk_mount(0, 77, 1, blob).unwrap();
    world.commit_static_chunks().unwrap();
    world.shift_origin(Vec3::new(10.0, 0.0, 0.0)).unwrap();
    let mut wire = Vec::new();
    world.encode_binary_state(&mut wire).unwrap();
    let mut decoded = World3d::new();
    decoded.decode_binary_state(&wire).unwrap();
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        decoded.state_digest(DigestMode::ExactInternal).unwrap()
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn f64_world_convenience_aliases_compile_and_execute() {
    use baryx::d2::{
        ExplosionDamageSample2dF64, ExplosionDesc2dF64, ExplosionScratch2dF64, World2dF64,
    };
    use baryx::d3::{
        ReadOnlyQuerySnapshot3dF64, World3dF64, WorldRayHit3dF64, WorldStep3dF64,
        WorldStepExecutor3dF64,
    };

    let mut w3 = World3dF64::new();
    let b3 = w3
        .create_body(BodyDesc3d::dynamic_at(DVec3::new(10_000.0, 2.0, 0.0)))
        .unwrap();
    w3.attach_shape(
        b3,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w3.sync_queries().unwrap();
    let snap: ReadOnlyQuerySnapshot3dF64 = w3.capture_query_snapshot();
    let hit: Option<WorldRayHit3dF64> = snap
        .cast_ray_f64(
            DVec3::new(10_000.0, 5.0, 0.0),
            -Vec3::Y,
            10.0,
            QueryFilter3d::ALL,
        )
        .unwrap();
    assert!(hit.is_some());
    {
        let mut step: WorldStep3dF64<'_> = w3.begin_step(DT).unwrap();
        assert!(core::mem::size_of::<WorldStepExecutor3dF64<'_>>() > 0);
        while step.continue_step().unwrap() {}
        step.finish_step().unwrap();
    }

    let mut w2 = World2dF64::new();
    let mut scratch = ExplosionScratch2dF64::default();
    assert!(core::mem::size_of::<ExplosionDamageSample2dF64>() > 0);
    let _ = w2
        .explode_with_scratch(
            ExplosionDesc2dF64::new(baryx::d2::DVec2::ZERO, 2.0, 1.0, 5.0),
            &mut scratch,
        )
        .unwrap();

    #[cfg(all(feature = "ragdoll", feature = "articulation"))]
    {
        assert!(core::mem::size_of::<baryx::ragdoll::ArticulatedRagdoll3dF64>() > 0);
    }
}
