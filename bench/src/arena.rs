use super::*;
use baryx::foundation::math::Vec2;
use std::sync::OnceLock;
use std::time::Instant;
pub(super) fn clock() -> u64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    BASE.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

#[derive(Default)]
pub(super) struct Profile {
    phase: [u64; 10],
    box_time: u64,
    box_pairs: usize,
    splits: usize,
    links: usize,
    counts: [usize; 4],
    samples: usize,
}
impl Profile {
    pub(super) fn add(&mut self, p: &StepProfile3d) {
        self.samples += 1;
        self.box_time += p.box_nanos;
        self.box_pairs += p.box_pairs;
        self.splits += p.splits;
        self.links += p.links;
        for (v, x) in self.phase.iter_mut().zip(p.nanos) {
            *v += x;
        }
        for (v, x) in self
            .counts
            .iter_mut()
            .zip([p.candidates, p.tight, p.active, p.overflow])
        {
            *v += x;
        }
    }
    pub(super) fn report(&self) {
        let n = self.samples;
        println!(
            "mean_box_worker_ms={:.5} box_pairs={} mean_splits={:.3} mean_linked_edges={}",
            self.box_time as f64 / n as f64 / 1e6,
            self.box_pairs / n,
            self.splits as f64 / n as f64,
            self.links / n
        );
        print!("mean_ms");
        for (k, v) in StepProfile3d::PHASES.iter().zip(self.phase) {
            print!(" {k}={:.4}", v as f64 / n as f64 / 1e6)
        }
        println!(
            " mean_candidates/tight/active/overflow={:?}",
            self.counts.map(|v| v / n)
        );
    }
}

#[derive(Default)]
struct Scene {
    w: World3d,
    bodies: Vec<BodyId>,
    tops: Vec<(BodyId, Vec3)>,
    joints: Vec<(BodyId, BodyId, Vec3)>,
}
fn build(g: &str, mode: SimdMode) -> Scene {
    let mut a = Scene {
        w: world(-Vec3::Y * 9.81, mode),
        ..Default::default()
    };
    if g != "b6" {
        floor(&mut a.w);
    }
    match g {
        "b1" => {
            for i in 0..16 {
                for x in 0..21 - i {
                    for z in 0..35 - 2 * i {
                        let p = Vec3::new(
                            (x as f32 - 10. + i as f32 * 0.5) * 1.05,
                            i as f32 + 0.5,
                            (z as f32 - 17. + i as f32) * 1.05,
                        );
                        a.bodies
                            .push(add(&mut a.w, BodyDesc3d::dynamic_at(p), unit()).0);
                    }
                }
            }
        }
        "b2" => {
            for x in 0..10 {
                for z in 0..10 {
                    for i in 0..50 {
                        let p = Vec3::new(x as f32 * 2., i as f32 + 0.5, z as f32 * 2.);
                        let id = add(&mut a.w, BodyDesc3d::dynamic_at(p), unit()).0;
                        a.bodies.push(id);
                        if i == 49 {
                            a.tops.push((id, p));
                        }
                    }
                }
            }
        }
        "b6" => {
            for y in 0..100 {
                for x in 0..100 {
                    let p = Vec3::new(x as f32, -(y as f32), 0.);
                    let mut d = if y == 0 {
                        BodyDesc3d::static_at(p)
                    } else {
                        BodyDesc3d::dynamic_at(p)
                    };
                    // Match the 10-substep component in tools/solver-lab/src/gates.rs.
                    if y == 1 && x == 0 {
                        d.extra_substeps = 6;
                    }
                    let mut shape = sphere(0.4);
                    shape.density = shape.shape.compute_mass_properties(1.).inv_mass;
                    let id = add(&mut a.w, d, shape).0;
                    for (yes, offset, r) in
                        [(x > 0, 1, Vec3::X * 0.5), (y > 0, 100, -Vec3::Y * 0.5)]
                    {
                        if yes {
                            let other = a.bodies[a.bodies.len() - offset];
                            let mut j = JointDesc3d::spherical(
                                other,
                                id,
                                JointFrame3d {
                                    local_anchor_a: r,
                                    local_anchor_b: -r,
                                    ..Default::default()
                                },
                            );
                            j.hertz = 75.;
                            j.zeta = 2.;
                            a.w.create_joint(j).unwrap();
                            a.joints.push((other, id, r));
                        }
                    }
                    a.bodies.push(id);
                }
            }
        }
        _ => unreachable!(),
    }
    assert_eq!(a.bodies.len(), if g == "b6" { 10000 } else { 5000 });
    assert_eq!(a.joints.len(), if g == "b6" { 19800 } else { 0 });
    a
}

pub(super) fn throughput(g: &str, opt: Options, mode: SimdMode, s: &dyn TaskScheduler) -> bool {
    let mut a = build(g, mode);
    let w = &mut a.w;
    println!(
        "substeps={} component_extra={} extra_iterations={}",
        w.config().substeps,
        if g == "b6" { 6 } else { 0 },
        w.config().extra_solver_iterations
    );
    if opt.profile {
        w.set_profile_clock(Some(clock))
    }
    let mut samples = Profile::default();
    let mut times = Vec::with_capacity(3300);
    let (warm, n): (usize, usize) = if opt.full || opt.soak {
        (300, 3300)
    } else {
        (8, 32)
    };
    let (mut pen, mut drift, mut max, mut rms, mut prior) = (0f32, 0f32, 0f32, 0f64, 0f64);
    let mut ok = true;
    let mut compression = 0f32;
    for t in 0..warm + n {
        let start = Instant::now();
        w.step_with_scheduler(DT, s).unwrap();
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let p = w.step_profile();
        if t >= warm {
            times.push(elapsed);
            if opt.profile {
                samples.add(p);
            }
        }
        ok &= w.events().quarantined.is_empty()
            && p.penetration.is_finite()
            && a.bodies.iter().all(|&b| finite(w, b));
        if opt.profile && (t == 0 || (t + 1) % 600 == 0) {
            if g == "b1" {
                let top = a.bodies[a.bodies.len() - 30..]
                    .iter()
                    .map(|&id| pos(w, id).y)
                    .fold(f32::MAX, baryx::foundation::math::min_f32);
                print!("lowest_top_m={top:.4} ");
            }
            println!(
                "tick={} pen_m={} active={} last_ms={elapsed:.3}",
                t + 1,
                p.penetration,
                p.active
            );
        }
        let tail = t + 600 >= warm + n;
        if tail {
            pen = max_f32(pen, p.penetration);
            for (id, origin) in &mut a.tops {
                let p = pos(w, *id);
                if t == (warm + n).saturating_sub(600) {
                    compression = max_f32(compression, (origin.y - p.y).abs());
                    origin.y = p.y;
                }
                let d = p - *origin;
                drift = max_f32(drift, Vec2::new(d.x, d.z).length() + d.y.abs());
            }
        }
        if !a.joints.is_empty() {
            let mut sum = 0.;
            for &(i, j, r) in &a.joints {
                let (a, b) = (w.body_transform(i).unwrap(), w.body_transform(j).unwrap());
                let e = ((b.p - a.p) - (a.q.rotate(r) + b.q.rotate(r))).length();
                ok &= e.is_finite();
                sum += f64::from(e).powi(2);
                if tail {
                    max = max_f32(max, e);
                }
            }
            let err = (sum / a.joints.len() as f64).sqrt();
            if tail {
                rms = max_f64(rms, err)
            } else if t + 1200 >= warm + n {
                prior = max_f64(prior, err)
            }
        }
    }
    if opt.profile {
        samples.report();
    }
    ok &= match g {
        "b1" => pen <= 0.01,
        "b2" => pen <= 0.01 && drift <= 0.1,
        _ => rms <= 0.01 && max <= 0.05 && (!(opt.full || opt.soak) || rms <= prior + 0.0005),
    };
    let stats = stats(&mut times, s.worker_count());
    let speed = s.worker_count() != 8
        || match g {
            "b1" => stats.0 <= 8. && stats.1 <= 12.,
            "b2" => stats.1 <= 12.,
            _ => stats.1 <= 16.67,
        };
    println!(
        "{g} {:?} ticks={} pen_m={pen:.7} drift_m={drift:.7} initial_compression_m={compression:.7} rms_m={rms:.7} max_m={max:.7} prior_rms_m={prior:.7} verdict={:?} speed={speed}",
        w.provenance().simd_level,
        w.step_index(),
        verdict(ok)
    );
    ok && speed
}
