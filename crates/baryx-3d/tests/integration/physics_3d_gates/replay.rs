use super::*;
#[test]
fn nested_ring() {
    let mut w = world(-Vec3::Y * 9.81);
    floor(&mut w);
    let (id, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 1.2), unit());
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(16).unwrap();
    let mut oracle = vec![];
    for i in 0..80 {
        w.capture_snapshot(ring.capture_slot_for_step(i));
        oracle.push(digest(&w));
        if i % 11 == 10 {
            for back in [5, 8, 3] {
                let t = i - back;
                w.restore_snapshot(ring.find_step(t).unwrap()).unwrap();
                ring.truncate_after(t);
                for k in t..i {
                    assert_eq!(digest(&w), oracle[k as usize], "{k}");
                    tick(&mut w, 1);
                    w.capture_snapshot(ring.capture_slot_for_step(k + 1));
                }
                assert_eq!(digest(&w), oracle[i as usize]);
            }
        }
        tick(&mut w, 1);
    }
    assert!(pos(&w, id).is_finite());
}
#[cfg(feature = "std")]
fn mixed(mode: SimdMode, scheduler: &dyn TaskScheduler) -> [u8; 32] {
    let mut w = world(-Vec3::Y * 9.81);
    let mut c = *w.config();
    c.simd_mode = mode;
    c.min_parallel_color_constraints = 2;
    w.set_config(c).unwrap();
    let ground = floor(&mut w);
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
    for i in 0..2 {
        w.step_with_scheduler(DT, scheduler).unwrap();
        if i == 0 {
            assert_eq!(w.manifold_count(a, b), 8);
        }
    }
    digest(&w)
}
#[cfg(feature = "std")]
#[test]
fn simd_and_thread_count_parity() {
    let reference = mixed(SimdMode::Scalar4, &InlineScheduler);
    for m in [
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        assert_eq!(mixed(m, &InlineScheduler), reference);
    }
    for n in 1..=16 {
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            mixed(SimdMode::Avx2, &ResidentThreadPool::new(n)),
            reference
        );
        assert_eq!(
            mixed(SimdMode::Auto, &ResidentThreadPool::new(n)),
            reference,
            "resident {n}"
        );
        assert_eq!(
            mixed(SimdMode::Wide4, &ScopedThreadScheduler::new(n)),
            reference,
            "scoped {n}"
        );
    }
}
#[test]
fn pooled_sleep_rewind_and_generation_reuse() {
    let mut w = World3d::new();
    w.reserve_rollback_capacity(10, 10, 20, 4).unwrap();
    floor(&mut w);
    let (id, sh) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.5), unit());
    let mut snap = World3dSnapshot::default();
    tick(&mut w, 45);
    assert_eq!(w.is_body_awake(id), Some(false));
    w.capture_snapshot(&mut snap);
    let h = digest(&w);
    w.apply_impulse(id, Vec3::Y).unwrap();
    tick(&mut w, 4);
    let expected = digest(&w);
    w.destroy_body(id).unwrap();
    let (_, new_sh) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 4.), unit());
    assert_eq!(sh.index, new_sh.index);
    assert_ne!(sh, new_sh);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), h);
    assert!(w.shape(new_sh).is_none());
    w.apply_impulse(id, Vec3::Y).unwrap();
    tick(&mut w, 4);
    assert_eq!(digest(&w), expected);
}
#[test]
fn soak_nested_replay() {
    let mut w = world(Vec3::ZERO);
    let (id, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), unit());
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(16).unwrap();
    let mut oracle = Vec::new();
    let run = |w: &mut World3d, i: u64| {
        let impulse = Vec3::new((i % 7) as f32 - 3., 0.5, -0.25) * 0.01;
        w.apply_impulse_at_point(id, impulse, pos(w, id) + Vec3::Y * 0.5)
            .unwrap();
        w.step(DT).unwrap();
    };
    let mut next = 8;
    let mut rng = 17u64;
    for i in 0..10000 {
        w.capture_snapshot(ring.capture_slot_for_step(i));
        oracle.push(digest(&w));
        if i == next {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            next += 3 + rng % 15;
            for back in [1 + (rng >> 24) % 8, 1 + (rng >> 32) % 8] {
                let t = i - back;
                w.restore_snapshot(ring.find_step(t).unwrap()).unwrap();
                ring.truncate_after(t);
                for k in t..i {
                    assert_eq!(digest(&w), oracle[k as usize]);
                    run(&mut w, k);
                    w.capture_snapshot(ring.capture_slot_for_step(k + 1));
                }
                assert_eq!(digest(&w), oracle[i as usize]);
            }
        }
        run(&mut w, i);
    }
}
