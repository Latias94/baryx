//! Independent cold rebuilds, canonical color logs and scheduler coverage.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]
use baryx_3d::*;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
#[global_allocator]
static ALLOC: core::disjoint::CountingSystem = core::disjoint::CountingSystem::new();
static MEASURE: Mutex<()> = Mutex::new(());
const DT: f32 = 1. / 60.;
const MODES: &[SimdMode] = &[
    SimdMode::Scalar4,
    SimdMode::Wide4,
    #[cfg(target_arch = "x86_64")]
    SimdMode::Avx2,
];
fn world(mode: SimdMode, sleep: bool) -> World3d {
    World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: mode,
            enable_sleeping: sleep,
            enable_determinism_log: true,
            substeps: 2,
            min_parallel_color_constraints: 1,
            ..Default::default()
        },
    )
    .unwrap()
}
fn add(w: &mut World3d, d: BodyDesc3d, shape: Shape3d) -> (BodyId, ShapeId) {
    let id = w.create_body(d).unwrap();
    let mut shape = ShapeDesc3d::new(shape);
    shape.enable_hit_events = true;
    (id, w.attach_shape(id, shape).unwrap())
}
fn cube(h: Vec3) -> Shape3d {
    Shape3d::Box(Box3d::try_new(h).unwrap())
}
fn ball() -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())
}
fn digest(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}
fn cold(w: &mut World3d) -> World3d {
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut fresh = world(w.config().simd_mode, false);
    fresh.restore_snapshot(&snap).unwrap();
    fresh.clear_triangle_cache();
    fresh
}
// Move one sphere along a single mesh. Keeping both handles alive forces
// promotion and demotion of the same pair, including its old warm loads.
fn rings() -> Shape3d {
    let mut v = Vec::new();
    let mut indices = Vec::new();
    for (level, n) in [1, 2, 4, 8].into_iter().enumerate() {
        for i in 0..n {
            let normal = Quat::from_axis_angle(Vec3::Y, i as f32 * std::f32::consts::FRAC_PI_4)
                .rotate(Vec3::X);
            let u = Vec3::Y * 0.3;
            let t = normal.cross(u);
            let p = Vec3::Y * (level as f32 * 3.) - normal * 0.499;
            let k = v.len() as u32;
            v.extend([p - u - t, p + u - t, p + t]);
            indices.push([k, k + 1, k + 2]);
        }
    }
    Shape3d::TriMesh(TriMesh3d::try_new(v, indices).unwrap().into())
}
fn manifold_bits(w: &World3d) -> Vec<u32> {
    fn vector(v: Vec3) -> [u32; 3] {
        [v.x, v.y, v.z].map(f32::to_bits)
    }
    let mut bits = Vec::new();
    let mut last = None;
    let mut ordinal = 0;
    w.visit_contact_manifolds(|a, b, m| {
        if last != Some((a, b)) {
            last = Some((a, b));
            ordinal = 0;
        }
        // Sleeping manifolds remain inspectable, but only active pairs expose reports.
        if let Some(j) = w.contact_impulse(a, b, ordinal) {
            bits.push(1);
            bits.extend(j.point_loads.map(f32::to_bits));
            bits.extend([j.load.to_bits(), j.twist.to_bits()]);
            for v in [j.normal, j.friction, j.rolling] {
                bits.extend(vector(v));
            }
        } else {
            assert!(w.config().enable_sleeping && w.manifold_count(a, b) == 0);
            bits.push(0);
        }
        ordinal += 1;
        for id in [a, b] {
            bits.extend([id.raw() as u32, (id.raw() >> 32) as u32]);
        }
        bits.push(u32::from(m.point_count));
        bits.extend(m.subshape_materials.map(u32::from));
        bits.extend(vector(m.normal));
        bits.extend(vector(m.friction_impulse));
        bits.push(m.twist_impulse.to_bits());
        bits.extend(vector(m.rolling_impulse));
        for p in m.points() {
            bits.extend([
                p.subshape_a,
                p.subshape_b,
                p.feature_id.0,
                p.separation.to_bits(),
                p.normal_impulse.to_bits(),
            ]);
            bits.extend(vector(p.local_anchor_a));
            bits.extend(vector(p.local_anchor_b));
            bits.extend(vector(p.point));
        }
    });
    bits
}

fn assert_same(a: &World3d, b: &World3d, tick: usize) {
    let digest = |w: &World3d| w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        digest(a),
        digest(b),
        "tick {tick} {:?}",
        b.config().simd_mode
    );
    let (ea, eb) = (a.events(), b.events());
    assert_eq!(ea.contacts, eb.contacts, "tick {tick}");
    let hits = |events: &StepEvents| {
        events
            .contacts
            .iter()
            .filter_map(|e| match e.kind {
                ContactEventKind::Hit {
                    normal_impulse,
                    approach_speed,
                } => Some([normal_impulse.to_bits(), approach_speed.to_bits()]),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(hits(ea), hits(eb), "tick {tick}");
    assert_eq!(ea.sensors, eb.sensors, "tick {tick}");
    for events in [ea, eb] {
        assert!(
            events.quarantined.is_empty() && events.broken_joints.is_empty(),
            "tick {tick}"
        );
    }
    assert_eq!(manifold_bits(a), manifold_bits(b), "tick {tick}");
}

fn small(w: &mut World3d, p: Vec3, i: usize) {
    let mut d = BodyDesc3d::dynamic_at(p);
    d.angular_velocity = Vec3::new(0.03, 0.1, -0.04);
    d.extra_substeps = (i % 2) as u32;
    d.is_bullet = i == 0;
    let (a, _) = add(w, d, cube(Vec3::new(0.32, 0.5, 0.38)));
    let (b, _) = add(
        w,
        BodyDesc3d::dynamic_at(p + Vec3::Y),
        cube(Vec3::new(0.35, 0.5, 0.4)),
    );
    let frame = JointFrame3d {
        local_anchor_a: Vec3::Y * 0.55,
        local_anchor_b: -Vec3::Y * 0.45,
        ..Default::default()
    };
    let mut joint = if i.is_multiple_of(2) {
        JointDesc3d::spherical(a, b, frame)
    } else {
        JointDesc3d::fixed(a, b, frame)
    };
    joint.collide_connected = true;
    w.create_joint(joint).unwrap();
}
#[test]
fn g10_continuous_snapshot_wire_and_cold() {
    let _guard = MEASURE.lock().unwrap_or_else(|e| e.into_inner());
    for &mode in MODES {
        let mut live = world(mode, false);
        let (_, mesh) = add(&mut live, BodyDesc3d::static_at(Vec3::ZERO), rings());
        let (_, sphere) = add(&mut live, BodyDesc3d::dynamic_at(Vec3::Y * 9.), ball());
        small(&mut live, Vec3::X * 4., 0);
        small(&mut live, Vec3::X * 7., 1);
        let (_, floor) = add(
            &mut live,
            BodyDesc3d::static_at(Vec3::X * 10.),
            cube(Vec3::splat(0.5)),
        );
        let (_, rest) = add(
            &mut live,
            BodyDesc3d::dynamic_at(Vec3::X * 10. + Vec3::Y),
            cube(Vec3::splat(0.5)),
        );
        let mut falling = BodyDesc3d::dynamic_at(Vec3::X * 10. + Vec3::Y * 2.4);
        falling.linear_velocity = -Vec3::Y * 4.;
        add(&mut live, falling, ball());
        for _ in 0..2 {
            live.step(DT).unwrap();
        }
        assert_eq!(live.manifold_count(mesh, sphere), 8);
        assert_eq!(live.manifold_count(floor, rest), 1);
        let mut snap = World3dSnapshot::default();
        live.capture_snapshot(&mut snap);
        let mut restored = world(mode, false);
        restored.restore_snapshot(&snap).unwrap();
        let mut bytes = Vec::new();
        live.encode_binary_state(&mut bytes).unwrap();
        assert!(bytes.starts_with(b"BARYXWLD"));
        let mut wire = world(mode, false);
        wire.decode_binary_state(&bytes).unwrap();
        let mut rebuilt = cold(&mut live);
        let mut hit = false;
        let mut recycled = false;
        for tick in 0..16 {
            rebuilt = cold(&mut rebuilt);
            live.step(DT).unwrap();
            recycled |= live.step_profile().recycled_boxes > 0;
            hit |= live
                .events()
                .contacts
                .iter()
                .any(|e| matches!(e.kind, ContactEventKind::Hit { .. }));
            for fork in [&mut restored, &mut wire, &mut rebuilt] {
                fork.step(DT).unwrap();
                assert_same(&live, fork, tick);
            }
            assert_eq!(rebuilt.step_profile().recycled_boxes, 0);
            assert_eq!(rebuilt.step_profile().refreshed_slabs, 0);
        }
        assert!(hit && recycled);
    }
}

#[test]
fn g12_live_slab_transitions_match_cold_and_stop_allocating() {
    let _guard = MEASURE.lock().unwrap_or_else(|e| e.into_inner());
    let mut w = world(SimdMode::Auto, false);
    let (_, a) = add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), rings());
    let (id, b) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), ball());
    for cycle in 0..3 {
        for level in [0, 1, 2, 3, 2, 1, 0] {
            w.sync_body_transform(id, Vec3::Y * (level as f32 * 3.), Quat::IDENTITY, false)
                .unwrap();
            w.set_body_linear_velocity(id, Vec3::X * 0.001).unwrap();
            for tick in 0..3 {
                let mut reference = cold(&mut w);
                reference.step(DT).unwrap();
                let before = ALLOC.counts();
                w.step(DT).unwrap();
                if cycle >= 2 {
                    assert_eq!(ALLOC.counts(), before, "level {level} tick {tick}");
                }
                assert_eq!(w.manifold_count(a, b), 1 << level);
                assert_eq!(reference.step_profile().refreshed_slabs, 0);
                if tick > 0 && level > 0 {
                    assert_eq!(w.step_profile().refreshed_slabs, 1);
                }
                assert_same(&w, &reference, tick);
            }
        }
    }
}

fn churn(mode: SimdMode, n: usize) -> Vec<([u8; 32], [u8; 32])> {
    let pool = ResidentThreadPool::new(n);
    let mut w = world(mode, true);
    add(
        &mut w,
        BodyDesc3d::static_at(-Vec3::Y),
        cube(Vec3::new(80., 1., 3.)),
    );
    let spawn = |w: &mut World3d, i| {
        add(
            w,
            BodyDesc3d::dynamic_at(Vec3::new(i as f32 * 2., 0.5, 0.)),
            ball(),
        )
        .0
    };
    let ids: Vec<_> = (0..18).map(|i| spawn(&mut w, i)).collect();
    small(&mut w, Vec3::new(40., 0.5, 0.), 1);
    let mut snap = World3dSnapshot::default();
    let mut extra = None;
    let mut frames = Vec::new();
    let mut incremental = 0;
    for tick in 0..120 {
        match tick % 20 {
            1 => extra = Some(spawn(&mut w, 24)),
            3 => w.destroy_body(extra.take().unwrap()).unwrap(),
            5 => {
                w.set_body_sleeping(ids[14], true).unwrap();
                assert_eq!(w.is_body_awake(ids[14]), Some(false));
            }
            6 => w.wake_body(ids[14]).unwrap(),
            8 => w.capture_snapshot(&mut snap),
            9 => {
                w.destroy_body(ids[5]).unwrap();
                spawn(&mut w, 5);
            }
            11 => w.restore_snapshot(&snap).unwrap(),
            13 | 16 => w
                .sync_body_transform(
                    ids[16],
                    Vec3::new(32., if tick % 20 == 13 { 2. } else { 0.5 }, 0.),
                    Quat::IDENTITY,
                    false,
                )
                .unwrap(),
            _ => {}
        }
        let mut full = cold(&mut w);
        full.step(DT).unwrap();
        w.step_with_scheduler(DT, &pool).unwrap();
        let colors = |w: &World3d| {
            w.last_determinism_log()
                .entries()
                .iter()
                .find(|e| e.stage == foundation::hash::DeterminismStage::IslandsAndColoring)
                .unwrap()
                .digest
        };
        assert_eq!(full.step_profile().reused_color_rows, 0);
        let p = w.step_profile();
        if !p.reused_solver_plan && p.reused_color_rows > 0 && p.reused_color_rows < p.active {
            incremental += 1;
        }
        assert_eq!(
            colors(&w),
            colors(&full),
            "color masks and ordered rows, tick {tick}"
        );
        assert_same(&w, &full, tick);
        frames.push((colors(&w), digest(&w)));
    }
    assert!(incremental >= 6, "no dirty prefix reuse");
    frames
}
#[test]
fn g11_incremental_colors_equal_fresh_graph_for_120_ticks() {
    let _guard = MEASURE.lock().unwrap_or_else(|e| e.into_inner());
    let expected = churn(SimdMode::Scalar4, 1);
    for &mode in MODES {
        for n in [1, 8] {
            assert_eq!(churn(mode, n), expected);
        }
    }
}
fn hybrid(mode: SimdMode) -> World3d {
    let mut w = world(mode, false);
    add(
        &mut w,
        BodyDesc3d::static_at(-Vec3::Y),
        cube(Vec3::new(400., 1., 2.)),
    );
    for i in 0..100 {
        small(&mut w, Vec3::new(i as f32 * 3., 0.5, 0.), i);
    }
    // 13 rows form one 91-body contact component, disjoint from the pairs.
    for row in 0..13 {
        for x in 0..13 - row {
            let p = Vec3::new(-30. + x as f32 + 0.5 * row as f32, 0.5 + row as f32, 0.);
            add(&mut w, BodyDesc3d::dynamic_at(p), cube(Vec3::splat(0.5)));
        }
    }
    w
}
fn trace(mode: SimdMode, n: usize) -> Vec<[u8; 32]> {
    let pool = ResidentThreadPool::new(n);
    let mut w = hybrid(mode);
    let mut frames = Vec::new();
    for tick in 0..13 {
        if tick == 9 {
            // Exercise load propagation through the large island after measuring
            // the warmed, fixed-topology portion of the same run.
            w.set_gravity(-Vec3::Y * 9.81).unwrap();
        }
        let before = ALLOC.counts();
        w.step_with_scheduler(DT, &pool).unwrap();
        if (6..9).contains(&tick) {
            assert_eq!(ALLOC.counts(), before, "{mode:?} x {n} tick {tick}");
        }
        assert_eq!(w.step_profile().island_groups, 2);
        assert!(w.events().quarantined.is_empty());
        assert!(w.step_profile().active >= 300);
        if tick >= 9 {
            let mut loaded = 0;
            w.visit_contact_manifolds(|_, _, m| {
                if m.points()
                    .iter()
                    .any(|p| p.point.x < -10. && p.normal_impulse > 0.)
                {
                    loaded += 1;
                }
            });
            assert!(loaded > 10, "large island never carried a load");
        }
        frames.push(digest(&w));
    }
    frames
}
#[test]
fn hybrid_groups_and_large_pyramid_are_bit_exact_and_allocation_free() {
    let _guard = MEASURE.lock().unwrap_or_else(|e| e.into_inner());
    let expected = trace(SimdMode::Scalar4, 1);
    for &mode in MODES {
        for n in [1, 2, 4, 8, 16] {
            assert_eq!(trace(mode, n), expected, "{mode:?} x {n}");
        }
    }
}
struct Recording {
    pool: ResidentThreadPool,
    trees: AtomicUsize,
    splits: AtomicUsize,
}
impl TaskScheduler for Recording {
    fn worker_count(&self) -> usize {
        self.pool.worker_count()
    }
    fn resident_pool(&self) -> Option<&ResidentThreadPool> {
        Some(&self.pool)
    }
    fn scope_workers(&self, kind: TaskKind, count: usize, f: &(dyn Fn(usize) + Send + Sync)) {
        if count > 1 {
            match kind {
                TaskKind::TreeRebuild => {
                    self.trees.fetch_add(1, Ordering::Relaxed);
                }
                TaskKind::IslandSplit => {
                    self.splits.fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
        }
        self.pool.scope_workers(kind, count, f);
    }
}
#[test]
fn scheduler_observes_parallel_publish_and_large_color_split() {
    let _guard = MEASURE.lock().unwrap_or_else(|e| e.into_inner());
    let scheduler = Recording {
        pool: ResidentThreadPool::new(8),
        trees: AtomicUsize::new(0),
        splits: AtomicUsize::new(0),
    };
    let mut w = hybrid(SimdMode::Wide4);
    w.step_with_scheduler(DT, &scheduler).unwrap();
    assert!(
        scheduler.trees.load(Ordering::Relaxed) >= 3,
        "layer commit, self and cross queries"
    );
    assert!(scheduler.splits.load(Ordering::Relaxed) > 0);
}
