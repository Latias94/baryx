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
fn latency(
    w: &mut World3d,
    s: &dyn TaskScheduler,
    warm: usize,
    n: usize,
    profile: bool,
) -> Outcome {
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(16).unwrap();
    let mut capture = Vec::with_capacity(n);
    let mut restore = Vec::with_capacity(n);
    let mut replay = Vec::with_capacity(n);
    let mut samples = arena::Profile::default();
    let mut ok = true;
    let mut perf = true;
    let mut cpu = None;
    for i in 0..warm + n {
        if i == warm {
            cpu = cpu_ms();
        }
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
    report_cpu(cpu, n);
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
        perf &= stats(
            times,
            if label == "restore+8" {
                s.worker_count()
            } else {
                1
            },
        )
        .1 <= bar;
    }
    Outcome::timed(ok && w.awake_dynamic_body_count() == 490, Some(perf))
}
pub(super) fn run(g: &str, opt: Options, mode: SimdMode, s: &dyn TaskScheduler) -> Outcome {
    let (warm, n) = if opt.full || opt.soak {
        (300, 1800)
    } else {
        (10, 90)
    };
    let mut ok = true;
    let mut perf = None;
    let mut base = 0.;
    let mut bytes = 0;
    let mut isolation = true;
    let mut touches = None;
    let sizes: &[usize] = match g {
        "b4" => &[0, 5000, 20000, 50000],
        "d4" | "d5" => &[4410],
        "b3" | "d6" => &[5000, 50000],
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
            return latency(&mut w, s, warm, n, opt.profile);
        }
        let mut samples = arena::Profile::default();
        let builds = w.broadphase_rebuilds();
        let mut times = Vec::with_capacity(n);
        let check_cold = matches!(g, "b3" | "d6");
        let mut baseline = World3dSnapshot::default();
        if check_cold {
            w.capture_snapshot(&mut baseline);
        }
        let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(16).unwrap();
        let scans = w.cold_directory_scans();
        let mut churn = 0;
        let mut peak_touches = 0;
        let mut peak = 0;
        let mut publish = 0;
        let mut republish = 0;
        let mut wakes = 0;
        let mut cpu = None;
        for t in 0..warm + n {
            if t == warm {
                cpu = cpu_ms();
            }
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
            if check_cold || g == "d4" {
                let tick = w.step_index();
                let slot = ring.capture_slot_for_step(tick);
                let now = Instant::now();
                w.capture_snapshot(slot);
                if g.starts_with('d') {
                    elapsed = now.elapsed();
                    peak = peak.max(slot.estimated_tier1_bytes());
                }
                if check_cold {
                    churn += usize::from(!slot.shares_cold_roots(&baseline));
                    peak_touches = peak_touches.max(w.step_profile().inactive_touches);
                    if t >= 16 {
                        isolation &= ring.find_step(tick - 16).is_none()
                            && ring
                                .find_step(tick - 15)
                                .is_some_and(|old| old.shares_cold_roots(&baseline));
                    }
                }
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
        report_cpu(cpu, n);
        let end = w.broadphase_rebuilds();
        println!(
            "full_builds awake={} inactive={}",
            end.0 - builds.0,
            end.1 - builds.1
        );
        if check_cold {
            let scans = w.cold_directory_scans() - scans;
            println!(
                "cold_scans={scans} directory_churn={churn} peak_inactive_touches={peak_touches} ring_overwrites={}",
                warm + n - 16
            );
            isolation &= scans == 0
                && churn == 0
                && builds == end
                && peak_touches <= awake
                && peak_touches == *touches.get_or_insert(peak_touches);
        }
        if g == "b3" || g == "b4" {
            ok &= builds == end;
        }
        let (p50, p99) = stats(
            &mut times,
            if g.starts_with('d') {
                1
            } else {
                s.worker_count()
            },
        );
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
        if g == "b3" {
            perf = b3_perf(cold, s.worker_count(), p50, p99).or(perf);
            continue;
        }
        *perf.get_or_insert(true) &= match g {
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
    Outcome {
        physical: Some(ok),
        perf,
        coverage: matches!(g, "b3" | "d6").then_some(isolation),
    }
}

fn b3_perf(cold: usize, workers: usize, p50: f64, p99: f64) -> Option<bool> {
    (cold == 50_000 && workers == 1).then_some(p50 <= 0.5 && p99 <= 1.)
}
#[test]
fn b3_only_gates_the_full_single_thread_scene() {
    assert_eq!(b3_perf(5_000, 1, 1., 2.), None);
    assert_eq!(b3_perf(50_000, 8, 1., 2.), None);
    assert_eq!(b3_perf(50_000, 1, 0.5, 1.), Some(true));
    assert_eq!(b3_perf(50_000, 1, 0.51, 1.), Some(false));
    assert_eq!(b3_perf(50_000, 1, 0.5, 1.01), Some(false));
}
