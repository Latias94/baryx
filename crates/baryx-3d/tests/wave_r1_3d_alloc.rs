//! Steady-state zero-allocation gate for Wave R1-3D spatial queries (raycast, cast_control,
//! bounded project_point on TriMesh/HeightField/Voxels, cast_shape_with_options, collide_shape_with_options).
#![cfg(feature = "std")]
#![forbid(unsafe_code)]

use baryx_3d::core::disjoint::CountingSystem;
use baryx_3d::*;
use std::sync::Arc;

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

#[test]
fn wave_r1_3d_spatial_queries_zero_alloc_steady_state() {
    let mut world = World3d::new();
    let unit = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    for iz in 0..10 {
        for ix in 0..10 {
            let b = world
                .create_body(BodyDesc3d::static_at(Vec3::new(
                    ix as f32 * 2.0,
                    0.0,
                    iz as f32 * 2.0,
                )))
                .unwrap();
            world.attach_shape(b, unit.clone()).unwrap();
        }
    }
    // Add a 1,000-triangle mesh, a heightfield, and a voxel grid.
    let mut verts = Vec::new();
    for iz in 0..=25 {
        for ix in 0..=20 {
            verts.push(Vec3::new(ix as f32 - 30.0, 0.0, iz as f32));
        }
    }
    let mut tris = Vec::new();
    for iz in 0..25 {
        for ix in 0..20 {
            let a = (iz * 21 + ix) as u32;
            let b = a + 21;
            tris.push([a, b, b + 1]);
            tris.push([a, b + 1, a + 1]);
        }
    }
    let mesh = Arc::new(TriMesh3d::try_new(verts, tris).unwrap());
    let bm = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(bm, ShapeDesc3d::new(Shape3d::TriMesh(mesh)))
        .unwrap();

    let hf = Arc::new(
        HeightField3d::try_new(16, 16, Vec3::splat(1.0), vec![0.0; 256], None, None).unwrap(),
    );
    let bh = world
        .create_body(BodyDesc3d::static_at(Vec3::new(30.0, 0.0, 0.0)))
        .unwrap();
    world
        .attach_shape(bh, ShapeDesc3d::new(Shape3d::HeightField(hf)))
        .unwrap();

    let vox =
        Arc::new(VoxelGrid3d::try_new([8, 2, 8], Vec3::splat(1.0), vec![0xFF; 16], None).unwrap());
    let bv = world
        .create_body(BodyDesc3d::static_at(Vec3::new(60.0, 0.0, 0.0)))
        .unwrap();
    world
        .attach_shape(bv, ShapeDesc3d::new(Shape3d::Voxels(vox)))
        .unwrap();

    let view = world.sync_queries().unwrap();

    let cap = Shape3d::Capsule(Capsule3d::try_vertical(0.4, 0.25).unwrap());
    let opts = ShapeQueryOptions3d {
        extra_convex_radius: 0.05,
        active_edge_movement_direction: Some(Vec3::X),
        back_face_mode: Some(BackFaceMode::IgnoreBackFaces),
    };
    let mut scratch = ContactCollector3d::default();
    let mut out = Vec::with_capacity(16);

    // Warm up scratch buffers once before measuring.
    view.collide_shape_with_options(
        &cap,
        BodyPose3d::new(Vec3::new(-20.0, 0.6, 10.0), Quat::IDENTITY),
        0.02,
        QueryFilter3d::ALL,
        opts,
        &mut scratch,
        &mut out,
    )
    .unwrap();
    assert!(!out.is_empty());

    let before = COUNTER.counts();
    for _ in 0..8 {
        let h1 = view
            .cast_ray(
                Ray3d {
                    origin: Vec3::new(-2.0, 0.0, 0.0),
                    dir: Vec3::X,
                    max_t: 40.0,
                },
                QueryFilter3d::ALL,
            )
            .unwrap();
        assert!(h1.is_some());

        let mut stopped = 0usize;
        view.cast_ray_with_control(
            Ray3d {
                origin: Vec3::new(-2.0, 0.0, 0.0),
                dir: Vec3::X,
                max_t: 40.0,
            },
            QueryFilter3d::ALL,
            |_| {
                stopped += 1;
                CastControl3d::Stop
            },
        )
        .unwrap();
        assert_eq!(stopped, 1);

        for q in [
            Vec3::new(-20.3, 1.5, 12.7),
            Vec3::new(37.4, 1.5, 6.2),
            Vec3::new(63.1, 3.2, 4.4),
            Vec3::new(8.2, 1.4, 8.2),
        ] {
            let p = view.project_point(q, 20.0, QueryFilter3d::ALL).unwrap();
            assert!(p.is_some());
        }

        let sweep = view
            .cast_shape_with_options(
                &cap,
                BodyPose3d::new(Vec3::new(4.0, 3.0, 4.0), Quat::IDENTITY),
                -Vec3::Y * 4.0,
                QueryFilter3d::ALL,
                opts,
            )
            .unwrap();
        assert!(sweep.is_some());

        view.collide_shape_with_options(
            &cap,
            BodyPose3d::new(Vec3::new(-20.0, 0.6, 10.0), Quat::IDENTITY),
            0.02,
            QueryFilter3d::ALL,
            opts,
            &mut scratch,
            &mut out,
        )
        .unwrap();
        assert!(!out.is_empty());
    }
    assert_eq!(
        COUNTER.counts(),
        before,
        "steady-state Wave R1-3D spatial queries allocated unexpectedly"
    );
}
