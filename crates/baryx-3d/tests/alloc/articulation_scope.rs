use baryx_3d::*;

const DT: f32 = 1. / 120.;
fn scene(mode: SimdMode) -> World3d {
    let mut w = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            simd_mode: mode,
            enable_sleeping: false,
            substeps: 2,
            extra_solver_iterations: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let sphere = || ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE));
    let tree = w
        .create_articulation(ArticulationTree::new(base, Transform3::IDENTITY).unwrap())
        .unwrap();
    let link = w.articulation_link(tree, 0).unwrap();
    w.attach_articulation_shape(link, sphere()).unwrap();
    let floor = w.create_body(BodyDesc3d::static_at(-Vec3::Y)).unwrap();
    w.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(256., 0.5, 3.)).unwrap(),
        )),
    )
    .unwrap();
    // One coupled rigid on the floating root and enough distant stacks for two local groups.
    let top = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    w.attach_shape(top, sphere()).unwrap();
    for i in 0..65 {
        for y in [0., 1.] {
            let id = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                    64. + 2. * i as f32,
                    y,
                    0.,
                )))
                .unwrap();
            w.attach_shape(id, sphere()).unwrap();
        }
    }
    w
}
#[test]
fn awake_link_preserves_parallel_stack_groups_and_plan_across_workers() {
    crate::measure();
    let mut reference = None;
    for n in 1..=16 {
        let pool = ResidentThreadPool::new(n);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let mut w = scene(mode);
            for _ in 0..3 {
                w.step_with_scheduler(DT, &pool).unwrap();
            }
            assert_eq!(w.step_profile().island_groups, 2);
            assert!(w.step_profile().reused_solver_plan);
            let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
            assert_eq!(
                digest,
                *reference.get_or_insert(digest),
                "{mode:?} workers={n}"
            );
        }
    }
}
#[test]
fn warmed_mixed_stack_response_and_rollback_are_allocation_free() {
    crate::measure();
    let pool = ResidentThreadPool::new(4);
    let mut w = scene(SimdMode::Auto);
    let mut snap = World3dSnapshot::default();
    for i in 0..12 {
        let before = crate::ALLOC.counts();
        w.step_with_scheduler(DT, &pool).unwrap();
        w.capture_snapshot(&mut snap);
        w.restore_snapshot(&snap).unwrap();
        w.step_with_scheduler(DT, &pool).unwrap();
        if i >= 6 {
            assert_eq!(before, crate::ALLOC.counts(), "cycle {i}");
        }
    }
}
