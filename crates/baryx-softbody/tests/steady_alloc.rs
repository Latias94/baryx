//! Count allocations in a dedicated test process with a warmed host and snapshot ring.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]
use baryx_3d::{core::disjoint::CountingSystem, *};
use baryx_softbody::*;

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

#[test]
fn step_capture_restore_reuse_storage() {
    let mut w = World3d::new();
    w.reserve_rollback_capacity(8, 8, 16, 12).unwrap();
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
    let mut desc = BodyDesc3d::dynamic_at(Vec3::new(0.8, 0.1, 0.));
    desc.enable_sleep = false;
    let id = w.create_body(desc).unwrap();
    w.attach_shape(
        id,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.04).unwrap())),
    )
    .unwrap();
    let mut add = |id, asset, p| {
        SoftBodyController3d::register(
            &mut w,
            id,
            asset,
            BodyPose3d::new(p, Quat::IDENTITY),
            Default::default(),
        )
        .unwrap()
    };
    let mut sheet = add(
        1,
        SoftBodyAsset3d::cloth_grid(9, 9, 0.1, 0.02, 1e-5, 0.001).unwrap(),
        Vec3::Y * 0.9,
    );
    sheet.attach_particle_to_body(80, id, Vec3::ZERO).unwrap();
    let mut cube = add(
        2,
        SoftBodyAsset3d::tetrahedral_box(2, 2, 2, 0.1, 0.1, 1e-5, 1e-10).unwrap(),
        Vec3::new(2., 0.041, 0.),
    );
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(4).unwrap();
    let pool = ResidentThreadPool::new(4);
    let mut cube_pos = vec![Vec3::ZERO; cube.particle_count()];
    let mut sheet_vel = vec![Vec3::ZERO; sheet.particle_count()];
    let mut sheet_rel = vec![Vec3::ZERO; sheet.particle_count()];
    let mut tick = |parallel: bool| {
        let dt = 1. / 60.;
        cube.prepare_step(&mut w, dt, &InlineScheduler).unwrap();
        if parallel {
            sheet.step_with_scheduler(&mut w, dt, &pool).unwrap();
        } else {
            sheet.step(&mut w, dt).unwrap();
        }
        let index = w.step_index();
        w.capture_snapshot(ring.capture_slot_for_step(index));
        w.restore_snapshot(ring.find_step(index).unwrap()).unwrap();
        assert_eq!(cube.read_positions(&mut cube_pos).unwrap(), cube_pos.len());
        assert!(cube_pos[0].y >= 0.04);
        let bounds = cube.world_aabb();
        assert!(bounds.min.is_finite() && bounds.max.y > bounds.min.y);
        assert_eq!(
            sheet.read_velocities(&mut sheet_vel).unwrap(),
            sheet_vel.len()
        );
        assert!(sheet_vel[80].is_finite());
        assert_eq!(
            sheet
                .read_positions_relative_to(Vec3::Y * 0.9, &mut sheet_rel)
                .unwrap(),
            sheet_rel.len()
        );
        assert!(cube.particle_positions()[0].y >= 0.04);
        assert!(sheet.particle_velocities()[80].is_finite());
    };
    for parallel in [false, true] {
        for _ in 0..32 {
            tick(parallel);
        }
        let before = COUNTER.counts();
        for _ in 0..100 {
            tick(parallel);
        }
        let after = COUNTER.counts();
        assert_eq!(before, after, "parallel={parallel}");
    }

    // Verify zero-allocation debug_draw_relative_to across cloth, tetrahedral cube, and skinned backstop.
    let mut w_skin = World3d::new();
    let skinned_asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.15, 0.02, 1e-5, 0.001)
        .unwrap()
        .with_skinned_constraints(vec![
            SkinnedConstraint3d::new(0, 0.0, 0.0, 0.0),
            SkinnedConstraint3d::new(4, 0.25, 0.05, 0.2),
        ])
        .unwrap();
    let rest_skin = skinned_asset.rest_positions().to_vec();
    let mut skinned = SoftBodyController3d::register(
        &mut w_skin,
        3,
        skinned_asset,
        BodyPose3d::new(Vec3::new(-2.0, 1.0, 0.0), Quat::IDENTITY),
        Default::default(),
    )
    .unwrap();
    skinned
        .update_skinned_targets(
            &[
                Vec3::new(-2.0, 1.0, 0.0) + rest_skin[0],
                Vec3::new(-2.0, 1.0, 0.0) + rest_skin[4],
            ],
            &[Vec3::Z, Vec3::Z],
        )
        .unwrap();
    skinned.step(&mut w_skin, 1.0 / 60.0).unwrap();

    #[derive(Default)]
    struct SbSink {
        lines: usize,
        points: usize,
    }
    impl DebugDraw3d for SbSink {
        fn line(&mut self, a: Vec3, b: Vec3, _: u32) {
            assert!(a.is_finite() && b.is_finite());
            self.lines += 1;
        }
        fn point(&mut self, p: Vec3, size: f32, _: u32) {
            assert!(p.is_finite() && size.is_finite());
            self.points += 1;
        }
    }
    let mut sink = SbSink::default();
    let before_draw = COUNTER.counts();
    for _ in 0..16 {
        sheet.debug_draw_relative_to(Vec3::Y * 0.9, &mut sink);
        cube.debug_draw_relative_to(Vec3::ZERO, &mut sink);
        skinned.debug_draw_relative_to(Vec3::ZERO, &mut sink);
    }
    assert_eq!(COUNTER.counts(), before_draw);
    assert!(sink.lines > 0 && sink.points > 0);
}
