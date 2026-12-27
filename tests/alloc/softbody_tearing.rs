//! Public tearing, deterministic replay and allocation contracts.

use baryx_3d::*;
use baryx_softbody::*;

const DT: f32 = 1.0 / 60.0;
const GAP: Vec3 = Vec3::new(0.625, -0.875, 1.0);

fn curtain() -> SoftBodyAsset3d {
    SoftBodyAsset3d::cloth_grid(7, 8, 0.25, 0.1, 1e-5, 0.01)
        .unwrap()
        .with_generated_lra(LraDistanceMode::Geodesic, 1.0)
        .unwrap()
}

fn controller(asset: SoftBodyAsset3d, strain: f32) -> SoftBodyController3d {
    SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            max_edge_strain: strain,
            ..Default::default()
        },
    )
    .unwrap()
}

fn cut(s: &mut SoftBodyController3d) {
    let edge = s
        .asset()
        .distance_constraints()
        .iter()
        .position(|e| e.vertices == [21, 28])
        .unwrap();
    assert!(s.tear_edge(edge).unwrap());
    assert!(!s.tear_edge(edge).unwrap());
    assert!(s.is_edge_torn(edge));
    // The two crossed diagonals meet at each odd sample, verticals at even samples.
    for k in 0..=12 {
        let center = Vec3::new(k as f32 * 0.125, GAP.y, 0.0);
        let expected = if k == 0 { 0 } else { 1 + k % 2 };
        assert_eq!(s.tear_in_sphere(center, 0.01).unwrap(), expected);
    }
    assert_eq!(s.torn_edge_count(), 19);
    assert_eq!(s.torn_face_count(), 12);
}

#[derive(Default)]
struct Draw<'a> {
    controller: Option<&'a SoftBodyController3d>,
    lines: usize,
    faces: usize,
    points: usize,
}
impl Draw<'_> {
    fn query_controller(&self) {
        if let Some(s) = self.controller {
            assert!(s.torn_edge_count() > 0 && s.torn_face_count() > 0);
            let _ = (s.is_edge_torn(0), s.is_face_torn(0));
            assert!(s.particle_position(0).unwrap().is_finite());
            s.cast_ray(GAP, -Vec3::Z, 2.).unwrap();
        }
    }
}
impl DebugDraw3d for Draw<'_> {
    fn line(&mut self, a: Vec3, b: Vec3, _: u32) {
        self.query_controller();
        assert!(a.is_finite() && b.is_finite());
        self.lines += 1;
    }
    fn point(&mut self, p: Vec3, _: f32, _: u32) {
        self.query_controller();
        assert!(p.is_finite());
        self.points += 1;
    }
    fn triangle(&mut self, _: Vec3, _: Vec3, _: Vec3, _: u32) {
        self.query_controller();
        self.faces += 1;
    }
}

#[test]
fn debug_draw_callbacks_can_query_the_same_controller() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut s = controller(curtain(), 0.);
    cut(&mut s);
    let mut draw = Draw {
        controller: Some(&s),
        ..Default::default()
    };
    s.debug_draw_relative_to(Vec3::X, &mut draw);
    assert_eq!(draw.points, s.particle_count());
    assert_eq!(draw.faces, s.asset().faces().len() - s.torn_face_count());
    assert!(draw.lines > 64 && draw.faces > 64);
}

#[test]
fn geodesic_curtain_detaches_and_rays_and_debug_draw_see_the_hole() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut w = World3d::new();
    let mut s = controller(curtain(), 0.0);
    let mut before = Draw::default();
    s.debug_draw(&mut before);
    let face = s.cast_ray(GAP, -Vec3::Z, 2.).unwrap().unwrap().face_index;
    cut(&mut s);
    assert!(s.is_face_torn(face));
    assert!(s.cast_ray(GAP, -Vec3::Z, 2.).unwrap().is_none());
    assert!(
        s.cast_ray(GAP + Vec3::Y * 0.5, -Vec3::Z, 2.)
            .unwrap()
            .is_some()
    );
    let mut after = Draw::default();
    s.debug_draw_relative_to(Vec3::X, &mut after);
    assert_eq!(before.faces, s.asset().faces().len());
    assert_eq!(after.faces + 12, before.faces);
    assert!(after.lines + 19 < before.lines); // Attached hinges disappear too.
    for _ in 0..45 {
        s.step(&mut w, DT).unwrap();
    }
    for i in 28..56 {
        assert!(s.particle_position(i).unwrap().y < -3.0);
    }
    assert!(s.particle_position(24).unwrap().y >= -0.751);
    assert!(s.tear_events().is_empty());
}

#[test]
fn invalid_cuts_and_strain_are_transactional_and_configuration_is_fingerprinted() {
    let _guard = crate::MEASURE.lock().unwrap();
    let pose = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
    for max_edge_strain in [-1., f32::INFINITY, f32::NAN] {
        assert!(
            SoftBodyController3d::new(
                curtain(),
                pose,
                SoftBodyConfig3d {
                    max_edge_strain,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    let mut s = controller(curtain(), 0.0);
    let digest = s.state_digest();
    assert!(!s.is_edge_torn(usize::MAX) && !s.is_face_torn(usize::MAX));
    assert_eq!(s.tear_edge(usize::MAX), Err(PhysicsError::InvalidParameter));
    for radius in [-1., f32::INFINITY, f32::NAN] {
        assert!(s.tear_in_sphere(GAP, radius).is_err());
    }
    assert!(s.tear_in_sphere(Vec3::splat(f32::NAN), 1.).is_err());
    assert_eq!(s.state_digest(), digest);
    let mut bytes = Vec::new();
    s.capture_state(&mut bytes);
    let mut other = controller(curtain(), 0.1);
    assert!(other.validate_state(&bytes).is_err());
    assert!(other.restore_state(&bytes).is_err());
}

fn digests(w: &World3d, s: &SoftBodyController3d) -> [[u8; 32]; 2] {
    [
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        s.state_digest(),
    ]
}

fn pull(s: &mut SoftBodyController3d) {
    s.set_particle_pin(0, Vec3::new(-0.8, 0.4, 0.2)).unwrap();
    s.apply_particle_impulse(s.particle_count() - 1, Vec3::Z * 3.)
        .unwrap();
}

#[test]
fn restore_then_replay_matches_every_digest_and_event() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut w = World3d::new();
    let mut s = controller(curtain(), 0.15);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut saved = Vec::new();
    s.capture_state(&mut saved);
    let run = |w: &mut World3d, s: &mut SoftBodyController3d| {
        cut(s);
        pull(s);
        let mut trace = Vec::new();
        for _ in 0..24 {
            s.step(w, DT).unwrap();
            trace.push((digests(w, s), s.tear_events().to_vec()));
        }
        assert!(!trace[0].1.is_empty());
        assert!(s.particle_position(28).unwrap().y < -1.5);
        trace
    };
    let expected = run(&mut w, &mut s);
    w.restore_snapshot(&snap).unwrap();
    s.restore_state(&saved).unwrap();
    assert_eq!((s.torn_edge_count(), s.torn_face_count()), (0, 0));
    assert!(s.cast_ray(GAP, -Vec3::Z, 2.).unwrap().is_some());
    assert_eq!(expected, run(&mut w, &mut s));
}

#[test]
fn baryxwld_mid_tear_preserves_masks_and_continuation() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut w = World3d::new();
    let mut s = controller(curtain(), 0.15);
    cut(&mut s);
    pull(&mut s);
    s.step(&mut w, DT).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut other = World3d::new();
    let mut t = controller(curtain(), 0.15);
    other.decode_binary_state(&bytes).unwrap();
    let mut saved = Vec::new();
    s.capture_state(&mut saved);
    t.validate_state(&saved).unwrap();
    t.restore_state(&saved).unwrap();
    assert_eq!(digests(&w, &s), digests(&other, &t));
    for i in 0..s.asset().distance_constraints().len() {
        assert_eq!(s.is_edge_torn(i), t.is_edge_torn(i));
    }
    for i in 0..s.asset().faces().len() {
        assert_eq!(s.is_face_torn(i), t.is_face_torn(i));
    }
    for _ in 0..16 {
        s.step(&mut w, DT).unwrap();
        t.step(&mut other, DT).unwrap();
        assert_eq!(digests(&w, &s), digests(&other, &t));
        assert_eq!(s.tear_events(), t.tear_events());
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[test]
fn auto_tear_trace_matches_across_simd_and_workers() {
    let _guard = crate::MEASURE.lock().unwrap();
    use baryx_core::scheduler::TaskKind;
    use baryx_foundation::simd::SimdLevel;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    struct RecordingScheduler<'a> {
        pool: &'a dyn TaskScheduler,
        max_active_workers: AtomicUsize,
    }
    impl TaskScheduler for RecordingScheduler<'_> {
        fn worker_count(&self) -> usize {
            self.pool.worker_count()
        }
        fn scope_workers(&self, kind: TaskKind, count: usize, f: &(dyn Fn(usize) + Send + Sync)) {
            let seen = AtomicUsize::new(0);
            self.pool.scope_workers(kind, count, &|worker| {
                f(worker);
                seen.fetch_or(1 << worker, Relaxed);
            });
            if kind == TaskKind::SolverGang {
                let active = seen.load(Relaxed).count_ones() as usize;
                assert_eq!(active, count);
                self.max_active_workers.fetch_max(active, Relaxed);
            }
        }
    }

    // A distance color needs more than 15 * 32 rows to dispatch all 16 workers.
    let asset = SoftBodyAsset3d::cloth_grid(33, 32, 0.125, 0.1, 0.001, 0.005).unwrap();
    assert!(
        asset.constraint_batches()[0]
            .iter()
            .any(|batch| batch.len() > 15 * 32)
    );
    let trace = |mode, scheduler: &dyn TaskScheduler| {
        let mut w = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(w.provenance().simd_level, SimdLevel::resolve(mode));
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(miri)))]
        if mode == SimdMode::Auto && std::is_x86_feature_detected!("avx2") {
            assert_eq!(w.provenance().simd_level, SimdLevel::Avx2);
        }
        let recording = RecordingScheduler {
            pool: scheduler,
            max_active_workers: AtomicUsize::new(0),
        };
        let mut s = controller(asset.clone(), 0.08);
        pull(&mut s);
        let mut trace = Vec::new();
        let mut total = 0;
        for _ in 0..4 {
            // Count only soft-body colors. A rigid solver gang cannot satisfy this assertion.
            s.prepare_step(&mut w, DT, &recording).unwrap();
            w.step_with_scheduler(DT, scheduler).unwrap();
            assert!(s.particle_positions().iter().all(|p| p.is_finite()));
            assert!(s.particle_velocities().iter().all(|v| v.is_finite()));
            let events = s.tear_events();
            assert!(events.windows(2).all(|p| p[0].edge_index < p[1].edge_index));
            for event in events {
                assert!(s.is_edge_torn(event.edge_index));
                assert_eq!(
                    event.vertices,
                    s.asset().distance_constraints()[event.edge_index].vertices
                );
                assert!(event.strain.is_finite() && event.strain > 0.08);
            }
            total += events.len();
            assert_eq!(s.torn_edge_count(), total);
            trace.push((digests(&w, &s), events.to_vec()));
        }
        assert!(total > 2 && s.torn_face_count() > 0);
        if scheduler.worker_count() > 1 {
            assert_eq!(
                recording.max_active_workers.load(Relaxed),
                scheduler.worker_count()
            );
        }
        trace
    };
    let reference = trace(SimdMode::Scalar4, &InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        assert_eq!(pool.worker_count(), workers);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            assert_eq!(trace(mode, &pool), reference, "{workers} workers {mode:?}");
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn zero_radius_cut_preserves_sub_f32_offsets_at_far_origin() {
    let _guard = crate::MEASURE.lock().unwrap();
    let origin = DVec3::new(1e8, 0., 0.);
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::X, Vec3::X + Vec3::Y],
        vec![1.; 2],
        vec![0.; 2],
        vec![DistanceConstraint3d::new([0, 1], 1., 0.)],
        vec![],
        vec![],
    )
    .unwrap();
    let mut s = SoftBodyController3dF64::new(
        asset,
        BodyPose3d::new(origin, Quat::IDENTITY),
        Default::default(),
    )
    .unwrap();
    let hit = origin + DVec3::new(1., 0.5, 0.);
    let miss = hit + DVec3::X * (1. / (1u32 << 25) as f64);
    assert_eq!(s.tear_in_sphere(miss, 0.).unwrap(), 0);
    assert_eq!(s.tear_in_sphere(hit, 0.).unwrap(), 1);
}

#[cfg(feature = "f64-world")]
#[test]
fn far_origin_sphere_cuts_only_the_two_crossed_diagonals() {
    let _guard = crate::MEASURE.lock().unwrap();
    let origin = DVec3::new(1e10, -1e10, 1e10);
    let mut s = SoftBodyController3dF64::new(
        curtain(),
        BodyPose3d::new(origin, Quat::IDENTITY),
        Default::default(),
    )
    .unwrap();
    let center = origin.offset(GAP - Vec3::Z);
    assert_eq!(s.tear_in_sphere(center, 0.).unwrap(), 2);
    assert_eq!(s.torn_face_count(), 2);
    assert_eq!(s.tear_in_sphere(center, 0.).unwrap(), 0);
    assert!(
        s.cast_ray(origin.offset(GAP), -Vec3::Z, 2.)
            .unwrap()
            .is_none()
    );
}

#[cfg(feature = "std")]
use crate::COUNTER;

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[test]
fn steady_state_tear_allocations() {
    let _guard = crate::MEASURE.lock().unwrap();
    // The counter covers every thread. Isolate this test under parallel libtest too.
    if std::env::var_os("NEXTEST").is_none() && std::env::var_os("BARYX_TEAR_ALLOC_CHILD").is_none()
    {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env("BARYX_TEAR_ALLOC_CHILD", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let mut w = World3d::new();
    w.reserve_rollback_capacity(8, 8, 16, 12).unwrap();
    let mut s = SoftBodyController3d::new(
        curtain(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            max_edge_strain: 0.15,
            enable_self_collision: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut start = World3dSnapshot::default();
    let mut torn = World3dSnapshot::default();
    w.capture_snapshot(&mut start);
    let mut initial = Vec::new();
    let mut ripped = Vec::new();
    s.capture_state(&mut initial);
    let mut cycle = || {
        w.restore_snapshot(&start).unwrap();
        s.restore_state(&initial).unwrap();
        cut(&mut s);
        pull(&mut s);
        s.prepare_step(&mut w, DT, &InlineScheduler).unwrap();
        assert!(!s.tear_events().is_empty());
        w.step(DT).unwrap();
        w.capture_snapshot(&mut torn);
        ripped.clear();
        s.capture_state(&mut ripped);
        s.step(&mut w, DT).unwrap();
        w.restore_snapshot(&torn).unwrap();
        s.restore_state(&ripped).unwrap();
        s.cast_ray(GAP, -Vec3::Z, 2.).unwrap();
        let mut draw = Draw {
            controller: Some(&s),
            ..Default::default()
        };
        s.debug_draw(&mut draw);
        s.debug_draw_relative_to(Vec3::X, &mut draw);
        assert!(draw.faces > 0 && draw.lines > 0 && draw.points > 0);
    };
    for _ in 0..4 {
        cycle();
    }
    let before = COUNTER.counts();
    for _ in 0..20 {
        cycle();
    }
    assert_eq!(COUNTER.counts(), before);
}
