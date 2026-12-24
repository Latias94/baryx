//! Keep the allocator audit isolated from other test threads in this process.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]
use baryx_3d::core::disjoint::CountingSystem;
use baryx_3d::*;
use foundation::hash::StageDigest;

#[global_allocator]
static ALLOC: CountingSystem = CountingSystem::new();
const DT: f32 = 1. / 60.;

fn cube(half: Vec3) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()))
}
fn scene(mode: SimdMode, pyramid: bool) -> World3d {
    let mut w = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            simd_mode: mode,
            enable_sleeping: false,
            enable_warm_starting: true,
            enable_determinism_log: true,
            min_parallel_color_constraints: 2,
            ..Default::default()
        },
    )
    .unwrap();
    w.reserve_rollback_capacity(200, 200, 512, 4).unwrap();
    let floor = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    let mut ground = cube(Vec3::new(32., 0.5, 12.));
    ground.enable_hit_events = true;
    w.attach_shape(floor, ground).unwrap();
    let mut add = |pos, fall| {
        let mut d = BodyDesc3d::dynamic_at(pos);
        if fall {
            d.linear_velocity = -Vec3::Y * 2.;
        }
        let id = w.create_body(d).unwrap();
        w.attach_shape(id, cube(Vec3::splat(0.5))).unwrap();
    };
    // More than one dense range and narrow block, with a partial final block.
    for x in 0..12 {
        for y in 0..12 {
            add(Vec3::new(x as f32 * 1.5, y as f32 + 0.5, 0.), false);
        }
    }
    if pyramid {
        for row in 0..6 {
            for col in 0..6 - row {
                add(
                    Vec3::new((col as f32 + row as f32 * 0.5) * 1.1, row as f32 + 0.5, 4.),
                    true,
                );
            }
        }
    }
    w
}

type Frame = ([u8; 32], Vec<StageDigest>);
fn tick(w: &mut World3d, pool: &ResidentThreadPool) -> Frame {
    w.step_with_scheduler(DT, pool).unwrap();
    assert!(w.events().quarantined.is_empty());
    (
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        w.last_determinism_log().entries().to_vec(),
    )
}
fn replay(mode: SimdMode, workers: usize) -> Vec<Frame> {
    let mut w = scene(mode, true);
    let pool = ResidentThreadPool::new(workers);
    let mut snap = World3dSnapshot::default();
    let mut frames = Vec::new();
    let mut reused = false;
    for i in 0..8 {
        if i == 4 {
            w.capture_snapshot(&mut snap);
        }
        frames.push(tick(&mut w, &pool));
        if i == 0 {
            assert!(!w.step_profile().reused_solver_plan);
            assert!(
                w.events()
                    .contacts
                    .iter()
                    .any(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
            );
        }
        reused |= w.step_profile().reused_solver_plan;
    }
    assert!(reused);
    w.restore_snapshot(&snap).unwrap();
    for (i, expected) in frames[4..].iter().enumerate() {
        assert_eq!(&tick(&mut w, &pool), expected, "replay {i}");
        if i == 0 {
            assert!(!w.step_profile().reused_solver_plan);
        }
    }
    frames
}
fn allocation_audit(mode: SimdMode) {
    let pool = ResidentThreadPool::new(4);
    let mut w = scene(mode, false);
    let mut snap = World3dSnapshot::default();
    for _ in 0..4 {
        w.step_with_scheduler(DT, &pool).unwrap();
        w.capture_snapshot(&mut snap);
        w.restore_snapshot(&snap).unwrap();
        w.step_with_scheduler(DT, &pool).unwrap();
    }
    for _ in 0..3 {
        let before = ALLOC.counts();
        w.step_with_scheduler(DT, &pool).unwrap();
        assert!(w.step_profile().reused_solver_plan);
        assert_eq!(before, ALLOC.counts(), "cached step");
        w.capture_snapshot(&mut snap);
        assert_eq!(before, ALLOC.counts(), "capture");
        w.restore_snapshot(&snap).unwrap();
        assert_eq!(before, ALLOC.counts(), "restore");
        w.step_with_scheduler(DT, &pool).unwrap();
        assert!(!w.step_profile().reused_solver_plan);
        assert_eq!(before, ALLOC.counts(), "rebuilt step");
    }
}
// An unchanged candidate list crosses the block boundary while the touching
// predicates change. Replacing a middle body then forces a dense swap and
// handle reuse without changing the number of live contacts.
fn transitions_and_swap(workers: usize) -> Vec<Frame> {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            enable_determinism_log: true,
            min_parallel_color_constraints: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let pool = ResidentThreadPool::new(workers);
    let floor = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    w.attach_shape(floor, cube(Vec3::new(150., 0.5, 3.)))
        .unwrap();
    let mut ids = Vec::new();
    for i in 0..134 {
        let away = i % 2 == 0;
        let mut desc = BodyDesc3d::dynamic_at(Vec3::new(
            i as f32 * 2. - 133.,
            if away { 0.5 } else { 0.501 },
            0.,
        ));
        desc.linear_velocity = Vec3::Y * if away { 0.06 } else { -0.12 };
        let id = w.create_body(desc).unwrap();
        w.attach_shape(id, cube(Vec3::splat(0.5))).unwrap();
        ids.push(id);
    }
    let mut frames = vec![tick(&mut w, &pool), tick(&mut w, &pool)];
    assert!(w.step_profile().reused_solver_plan);
    for kind in [ContactEventKind::End, ContactEventKind::Begin] {
        assert_eq!(
            w.events()
                .contacts
                .iter()
                .filter(|e| e.kind == kind)
                .count(),
            67,
            "{kind:?}"
        );
    }
    let pos = w.body_transform(ids[4]).unwrap().p;
    w.destroy_body(ids[4]).unwrap();
    let new = w.create_body(BodyDesc3d::dynamic_at(pos)).unwrap();
    assert_ne!(ids[4], new);
    w.attach_shape(new, cube(Vec3::splat(0.5))).unwrap();
    frames.push(tick(&mut w, &pool));
    assert!(!w.step_profile().reused_solver_plan);
    assert_eq!(w.step_profile().active, 134);
    frames.push(tick(&mut w, &pool));
    assert!(w.step_profile().reused_solver_plan);
    frames
}

// One dynamic support exhausts the dynamic colors. Overflow must gather
// freshly committed lane-zero velocities for each subsequent contact.
fn overflow(mode: SimdMode) -> Vec<Frame> {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: mode,
            enable_sleeping: false,
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap();
    let base = w
        .create_body(BodyDesc3d::dynamic_at(-Vec3::Y * 0.5))
        .unwrap();
    w.attach_shape(base, cube(Vec3::new(32., 0.5, 3.))).unwrap();
    for i in 0..31 {
        let mut d = BodyDesc3d::dynamic_at(Vec3::new(i as f32 * 2. - 30., 0.5, 0.));
        d.linear_velocity = -Vec3::Y * (1. + i as f32 * 0.01);
        let body = w.create_body(d).unwrap();
        w.attach_shape(body, cube(Vec3::splat(0.5))).unwrap();
    }
    let pool = ResidentThreadPool::new(2);
    let first = tick(&mut w, &pool);
    assert!(w.step_profile().overflow > 0);
    vec![first, tick(&mut w, &pool)]
}

#[test]
fn stacked_pipeline_parity_rollback_and_allocations() {
    assert_eq!(transitions_and_swap(1), transitions_and_swap(8));
    let serial = overflow(SimdMode::Scalar4);
    let reference = replay(SimdMode::Scalar4, 1);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        for workers in [1, 2, 4, 8] {
            assert_eq!(replay(mode, workers), reference, "{mode:?} {workers}");
        }
        assert_eq!(overflow(mode), serial);
        allocation_audit(mode);
    }
}
