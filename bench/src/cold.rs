use super::*;
use std::time::Instant;
struct Cold {
    w: World3d,
    sleeping: Vec<(BodyId, ShapeId)>,
    ground: ShapeId,
}
fn scene(cold: usize, awake: usize, churn: bool, mode: SimdMode, s: &dyn TaskScheduler) -> Cold {
    let mut w = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            simd_mode: mode,
            ..Default::default()
        },
    )
    .unwrap();
    let (_, ground) = floor(&mut w);
    let mut sleeping = Vec::with_capacity(cold);
    for i in 0..cold + awake {
        let k = i / 10;
        let p = Vec3::new(
            (k % 100) as f32 * 2. - 100.,
            (i % 10) as f32 + 0.5,
            (k / 100) as f32 * 2.,
        );
        let mut d = BodyDesc3d::dynamic_at(p);
        d.enable_sleep = i < cold;
        let pair = add(&mut w, d, unit());
        if i < cold {
            sleeping.push(pair);
            if churn && i % 10 == 0 && i % 100 != 0 {
                w.create_joint(JointDesc3d::spherical(
                    sleeping[i - 10].0,
                    pair.0,
                    JointFrame3d {
                        local_anchor_a: Vec3::X,
                        local_anchor_b: -Vec3::X,
                        ..Default::default()
                    },
                ))
                .unwrap();
            }
        }
    }
    for _ in 0..120 {
        w.step_with_scheduler(DT, s).unwrap();
        assert!(w.events().quarantined.is_empty());
        if w.awake_dynamic_body_count() == awake {
            break;
        }
    }
    assert_eq!(w.awake_dynamic_body_count(), awake);
    assert!(
        sleeping
            .iter()
            .all(|&(id, _)| w.is_body_awake(id) == Some(false))
    );
    Cold {
        w,
        sleeping,
        ground,
    }
}
fn latency(w: &mut World3d, s: &dyn TaskScheduler, warm: usize, n: usize, profile: bool) -> bool {
    let mut ring = RollbackRing::<World3dSnapshot>::with_capacity(16);
    let mut capture = Vec::with_capacity(n);
    let mut restore = Vec::with_capacity(n);
    let mut replay = Vec::with_capacity(n);
    let mut samples = arena::Profile::default();
    let mut ok = true;
    for i in 0..warm + n {
        let tick = w.step_index();
        let t = Instant::now();
        w.capture_snapshot(ring.capture_slot_for_step(tick));
        let c = t.elapsed().as_secs_f64() * 1e3;
        w.step_with_scheduler(DT, s).unwrap();
        ok &= w.events().quarantined.is_empty();
        let t = Instant::now();
        w.restore_snapshot(ring.find_step(tick).unwrap()).unwrap();
        let r = t.elapsed().as_secs_f64() * 1e3;
        for _ in 0..8 {
            w.step_with_scheduler(DT, s).unwrap();
            ok &= w.events().quarantined.is_empty();
            w.capture_snapshot(ring.capture_slot_for_step(w.step_index()));
        }
        let total = t.elapsed().as_secs_f64() * 1e3;
        if i >= warm {
            capture.push(c);
            restore.push(r);
            replay.push(total);
            if profile {
                samples.add(w.step_profile());
            }
        }
    }
    if profile {
        println!("phase_sample=last_replay_step");
        samples.report();
    }
    for (label, times, bar) in [
        ("capture", capture.as_mut_slice(), 0.5),
        ("restore", restore.as_mut_slice(), 0.5),
        ("restore+8", replay.as_mut_slice(), 12.),
    ] {
        print!("{label} ");
        ok &= stats(times, s.worker_count()).1 <= bar;
    }
    ok && w.awake_dynamic_body_count() == 490
}
pub(super) fn run(g: &str, opt: Options, mode: SimdMode, s: &dyn TaskScheduler) -> bool {
    let (warm, n) = if opt.full || opt.soak {
        (300, 1800)
    } else {
        (10, 90)
    };
    let mut ok = true;
    let mut base = 0.;
    let mut bytes = 0;
    let sizes: &[usize] = match g {
        "b4" => &[0, 5000, 20000, 50000],
        "d4" | "d5" => &[4410],
        "d6" => &[5000, 50000],
        _ => &[50000],
    };
    for &cold in sizes {
        let awake = if cold == 4410 { 490 } else { 200 };
        let Cold {
            mut w,
            sleeping,
            ground,
        } = scene(cold, awake, g == "b5", mode, s);
        println!(
            "{g} {:?} awake={awake} sleeping={cold}",
            w.provenance().simd_level
        );
        if opt.profile {
            w.set_profile_clock(Some(arena::clock));
        }
        if g == "d5" {
            ok &= latency(&mut w, s, warm, n, opt.profile);
            continue;
        }
        let mut samples = arena::Profile::default();
        let builds = w.broadphase_rebuilds();
        let mut times = Vec::with_capacity(n);
        let mut slot = World3dSnapshot::default();
        let mut peak = 0;
        let mut publish = 0;
        let mut republish = 0;
        let mut wakes = 0;
        for t in 0..warm + n {
            let wake = g == "b5" && t % 30 == 0;
            let start = (t / 30 * 100) % 50000;
            if wake {
                ok &= sleeping[start..start + 100]
                    .iter()
                    .all(|p| w.is_body_awake(p.0) == Some(false));
            }
            let before = Instant::now();
            if wake {
                w.wake_body(sleeping[start].0).unwrap();
                wakes += 1;
            }
            let cost = before.elapsed();
            if wake {
                ok &= sleeping[start..start + 100]
                    .iter()
                    .all(|p| w.is_body_awake(p.0) == Some(true));
            }
            let now = Instant::now();
            w.step_with_scheduler(DT, s).unwrap();
            let mut elapsed = now.elapsed() + cost;
            if g.starts_with('d') {
                let now = Instant::now();
                w.capture_snapshot(&mut slot);
                elapsed = now.elapsed();
                peak = peak.max(slot.estimated_tier1_bytes());
            }
            if t >= warm {
                times.push(elapsed.as_secs_f64() * 1000.);
                if opt.profile {
                    samples.add(w.step_profile());
                }
                publish = publish.max(w.step_profile().nanos[0]);
                republish = republish.max(w.step_profile().nanos[8]);
            }
            ok &= w.events().quarantined.is_empty()
                && !w
                    .events()
                    .contacts
                    .iter()
                    .any(|e| e.kind == ContactEventKind::End);
            if g == "b5" {
                for i in start..start + 100 {
                    let (id, shape) = sleeping[i];
                    if w.is_body_awake(id) == Some(true) {
                        let other = if i % 10 == 0 {
                            ground
                        } else {
                            sleeping[i - 1].1
                        };
                        ok &= w.manifold_count(other, shape) == 1;
                    }
                }
            } else {
                ok &= w.awake_dynamic_body_count() == awake;
            }
        }
        let end = w.broadphase_rebuilds();
        println!(
            "full_builds awake={} inactive={}",
            end.0 - builds.0,
            end.1 - builds.1
        );
        if g == "b3" || g == "b4" {
            ok &= builds == end;
        }
        let (p50, p99) = stats(&mut times, s.worker_count());
        if opt.profile {
            samples.report();
            println!(
                "wakes={wakes} peak_publish_ms={} peak_republish_ms={}",
                publish as f64 / 1e6,
                republish as f64 / 1e6
            );
        }
        if peak > 0 {
            println!("slot_bytes={peak} ring_bytes={}", peak * 16);
        }
        ok &= match g {
            "b3" => s.worker_count() != 1 || (p50 <= 0.5 && p99 <= 1.),
            "b4" => {
                if cold == 5000 {
                    base = p99;
                }
                cold != 50000 || p99 <= 1.25 * base + 0.05
            }
            "b5" => p99 <= 2.,
            "d4" => peak <= 750000 && peak * 16 <= 12000000,
            "d6" => {
                if cold == 5000 {
                    bytes = peak;
                }
                bytes.abs_diff(peak) <= 16384
            }
            _ => unreachable!(),
        };
    }
    ok
}
