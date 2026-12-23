use super::*;
fn mixed(mode: SimdMode, scheduler: &dyn TaskScheduler) -> [[u8; 32]; 6] {
    let mut w = world(-Vec3::Y * 9.81, mode);
    let mut c = *w.config();
    c.simd_mode = mode;
    c.min_parallel_color_constraints = 2;
    w.set_config(c).unwrap();
    let ground = floor(&mut w).0;
    let mut ids = vec![];
    for i in 0..37 {
        let x = i as f32 - 18.;
        let mut d = BodyDesc3d::dynamic_at(Vec3::new(x, 0.5, 0.));
        d.linear_velocity = Vec3::new(0.1, -2., 0.03);
        d.angular_velocity = Vec3::Y * 0.1;
        let mut sh = if i % 3 == 0 { ball() } else { unit() };
        sh.rolling_resistance = 0.02;
        sh.twist_resistance = 0.01;
        sh.restitution = 0.1;
        let (b, _) = add(&mut w, d, sh);
        ids.push(b);
    }
    for i in 1..ids.len() {
        let f = JointFrame3d {
            local_anchor_a: Vec3::X * i as f32,
            ..Default::default()
        };
        w.create_joint(JointDesc3d::spherical(ids[0], ids[i], f))
            .unwrap();
    }
    for &b in &ids[1..] {
        let f = JointFrame3d {
            local_anchor_a: pos(&w, b) - pos(&w, ground),
            ..Default::default()
        };
        let mut d = JointDesc3d::spherical(ground, b, f);
        d.collide_connected = true;
        w.create_joint(d).unwrap();
    }
    for _ in 0..9 {
        w.create_joint(JointDesc3d::fixed(
            ground,
            ids[0],
            JointFrame3d {
                local_anchor_a: pos(&w, ids[0]) - pos(&w, ground),
                ..Default::default()
            },
        ))
        .unwrap();
    }
    let p = Vec3::Y * 5.;
    let (_, a) = add(
        &mut w,
        BodyDesc3d::static_at(p),
        ShapeDesc3d::new(planes(8)),
    );
    let (_, b) = add(&mut w, BodyDesc3d::dynamic_at(p), ball());
    // Cross the dense finalization cutoff and leave non-divisible tails
    // for every worker count, including the 16-worker run.
    for i in 0..2051 {
        let p = Vec3::new((i % 64) as f32 * 2., 50., (i / 64) as f32 * 2.);
        let mut d = BodyDesc3d::dynamic_at(p);
        d.angular_velocity = Vec3::new(0.01, 0.02, 0.03);
        add(&mut w, d, unit());
    }
    let mut history = [[0; 32]; 6];
    for (i, state) in history.iter_mut().enumerate() {
        w.step_with_scheduler(DT, scheduler).unwrap();
        assert!(w.events().quarantined.is_empty());
        if i == 0 {
            assert_eq!(w.manifold_count(a, b), 8);
        }
        *state = digest(&w);
    }
    history
}

pub(super) fn verify(workers: bool) {
    let oracle = mixed(SimdMode::Scalar4, &InlineScheduler);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, WIDE] {
        let provenance = world(Vec3::ZERO, mode).provenance();
        let measured = mixed(mode, &InlineScheduler);
        println!(
            "backend={:?} ticks={} final_digest={:02x?}",
            provenance.simd_level,
            measured.len(),
            measured[5]
        );
        assert_eq!(measured, oracle);
        if workers {
            for n in 1..=16 {
                let pool = ResidentThreadPool::new(n);
                assert_eq!(pool.worker_count(), n);
                assert_eq!(mixed(mode, &pool), oracle, "{mode:?} {n}T");
            }
        }
    }
}
fn setup(mode: SimdMode) -> (World3d, BodyId) {
    let mut w = world(-Vec3::Y * 9.81, mode);
    floor(&mut w);
    let (id, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.5), unit());
    add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 1.5), unit());
    (w, id)
}
fn advance(w: &mut World3d, id: BodyId, input: Vec3) {
    w.apply_impulse(id, input).unwrap();
    w.step(DT).unwrap();
    assert!(w.events().quarantined.is_empty());
}
pub(super) fn replay(mode: SimdMode) {
    let (mut w, id) = setup(mode);
    let (mut reference, other) = setup(mode);
    let mut ring = RollbackRing::<World3dSnapshot>::with_capacity(16);
    let mut oracle = vec![digest(&reference)];
    let mut inputs = vec![Vec3::ZERO; 10000];
    w.capture_snapshot(ring.capture_slot_for_step(0));
    let mut start = 0;
    let mut sequence = 0;
    while start < 10000 {
        let end = (start + 3 + sequence % 15).min(10000);
        let back = (1 + sequence % 8).min(end - start);
        inputs[end - back] = Vec3::new(if sequence % 2 == 0 { 0.08 } else { -0.08 }, 0.15, 0.03);
        for (t, &input) in inputs.iter().enumerate().take(end).skip(start) {
            advance(&mut reference, other, input);
            oracle.push(digest(&reference));
            advance(&mut w, id, Vec3::ZERO);
            w.capture_snapshot(ring.capture_slot_for_step(t as u64 + 1));
            if t < end - back {
                assert_eq!(digest(&w), oracle[t + 1]);
            }
        }
        // Correct the prediction, rewind again during replay, then finish the branch.
        let t = end - back;
        let mid = t + back / 2;
        for (from, to) in [(t, mid), (t, end), (end - (1 + sequence % 8).min(end), end)] {
            w.restore_snapshot(ring.find_step(from as u64).unwrap())
                .unwrap();
            ring.truncate_after(from as u64);
            assert_eq!(digest(&w), oracle[from]);
            for k in from..to {
                advance(&mut w, id, inputs[k]);
                assert_eq!(digest(&w), oracle[k + 1], "tick {k}");
                w.capture_snapshot(ring.capture_slot_for_step(k as u64 + 1));
            }
        }
        start = end;
        sequence += 1;
    }
    println!("ticks={} corrections={sequence}", w.step_index());
}
