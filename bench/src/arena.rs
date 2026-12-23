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
    initial: Vec<Vec3>,
    ground: Option<BodyId>,
    joints: Vec<(BodyId, BodyId, Vec3)>,
}
fn build(g: &str, mode: SimdMode) -> Scene {
    let mut a = Scene {
        w: world(-Vec3::Y * 9.81, mode),
        ..Default::default()
    };
    if g != "b6" {
        a.ground = Some(floor(&mut a.w).0);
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
                        let id = add(&mut a.w, BodyDesc3d::dynamic_at(p), unit()).0;
                        a.bodies.push(id);
                        a.initial.push(p);
                        if i == 15 {
                            a.tops.push((id, p));
                        }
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
                        a.initial.push(p);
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

// Sweep fresh AABBs from the committed poses, including newly overlapping pairs.
fn final_penetration(w: &World3d, ground: BodyId, bodies: &[BodyId], mode: SimdMode) -> f32 {
    let floor = cube(Vec3::new(256., 0.5, 256.)).shape;
    let block = unit().shape;
    let mut items: Vec<_> = std::iter::once(ground)
        .chain(bodies.iter().copied())
        .map(|id| {
            let pose = w.body_transform(id).unwrap();
            let tr = Transform3 {
                p: pose.p,
                q: pose.q,
            };
            let shape = if id == ground { &floor } else { &block };
            (shape.compute_aabb(tr), id, tr, shape)
        })
        .collect();
    items.sort_unstable_by(|a, b| a.0.min.x.total_cmp(&b.0.min.x));
    let mut peak = 0.;
    for (i, a) in items.iter().enumerate() {
        for b in &items[i + 1..] {
            if b.0.min.x > a.0.max.x {
                break;
            }
            if !a.0.intersects(b.0) {
                continue;
            }
            let (a, b) = if a.1 < b.1 { (a, b) } else { (b, a) };
            let m = geom::collide_shapes_3d(
                a.3,
                Transform3 {
                    p: Vec3::ZERO,
                    ..a.2
                },
                b.3,
                Transform3 {
                    p: b.2.p - a.2.p,
                    ..b.2
                },
                0.,
                mode,
            );
            for p in m.points() {
                if !p.separation.is_finite() {
                    return f32::INFINITY;
                }
                peak = max_f32(peak, -p.separation);
            }
        }
    }
    peak
}

pub(super) fn throughput(g: &str, opt: Options, mode: SimdMode, s: &dyn TaskScheduler) -> Outcome {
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
    let mut baseline_drift = 0.;
    let mut settlement = 0f32;
    let mut min_top = f32::INFINITY;
    let mut spread = Vec3::ZERO;
    let mut horizontal = 0.;
    let mut first = None;
    let mut origins = Vec::with_capacity(a.tops.len());
    let tail_start = (warm + n).saturating_sub(600);
    let mut cpu = None;
    for t in 0..warm + n {
        if t == warm {
            cpu = cpu_ms();
        }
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
        if p.penetration > 0.01 {
            first.get_or_insert(t + 1);
        }
        for (id, initial) in a.bodies.iter().zip(&a.initial) {
            let d = pos(w, *id) - *initial;
            spread = spread.max(d.abs());
            horizontal = max_f32(horizontal, Vec2::new(d.x, d.z).length());
        }
        for &(id, initial) in &a.tops {
            let current = pos(w, id);
            min_top = baryx::foundation::math::min_f32(min_top, current.y);
            if t == tail_start {
                settlement = max_f32(settlement, (initial.y - current.y).abs());
                origins.push(current);
            }
        }
        if opt.profile && (t == 0 || (t + 1) % 600 == 0) {
            if !a.tops.is_empty() {
                print!("min_top_y_m={min_top:.5} ");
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
            for (&(id, initial), &origin) in a.tops.iter().zip(&origins) {
                let (base, tail) = top_drift(pos(w, id), initial, origin);
                baseline_drift = max_f32(baseline_drift, base);
                drift = max_f32(drift, tail);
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
    report_cpu(cpu, n);
    if opt.profile {
        samples.report();
    }
    if let Some(ground) = a.ground {
        let post = final_penetration(w, ground, &a.bodies, mode);
        if post > 0.01 {
            first.get_or_insert(warm + n);
        }
        let exceed = first.map_or_else(|| "none".to_owned(), |t| t.to_string());
        let drop = a.tops[0].1.y - min_top;
        println!(
            "tops={} tail_start_tick={} initial_settlement_m={settlement:.7} baseline_drift_m={baseline_drift:.7} tail_drift_m={drift:.7} min_top_y_m={min_top:.7} max_top_drop_m={drop:.7} spread_x_m={:.7} spread_z_m={:.7} max_horizontal_spread_m={horizontal:.7} first_exceed_tick={exceed} tail_pre_integration_pen_m={pen:.8} final_post_integration_pen_m={post:.8}",
            a.tops.len(),
            tail_start + 1,
            spread.x,
            spread.z
        );
        ok &= post <= 0.01 && origins.len() == a.tops.len();
    }
    ok &= match g {
        "b1" => pen <= 0.01,
        "b2" => pen <= 0.01 && drift <= 0.1 && baseline_drift <= 0.1,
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
        "{g} ticks={} rms_m={rms:.7} max_m={max:.7} prior_rms_m={prior:.7}",
        w.step_index()
    );
    Outcome::timed(ok, (s.worker_count() == 8).then_some(speed))
}

fn top_drift(p: Vec3, initial: Vec3, tail: Vec3) -> (f32, f32) {
    let distance =
        |from: Vec3| Vec2::new(p.x - from.x, p.z - from.z).length() + (p.y - tail.y).abs();
    (distance(initial), distance(tail))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn b2_preserves_initial_horizontal_and_both_tail_checks() {
        let initial = Vec3::Y;
        let tail = Vec3::X * 0.12;
        let (base, local) = top_drift(tail, initial, tail);
        assert!(base > 0.1 && local == 0.);
        let (base, local) = top_drift(Vec3::Y * 0.02, initial, tail);
        assert!(base < 0.1 && local > 0.1);
    }
    #[test]
    fn final_check_discovers_new_pairs_and_floor_overlap() {
        let mut w = world(Vec3::ZERO, SimdMode::Scalar4);
        let ground = floor(&mut w).0;
        let a = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y), unit()).0;
        let b = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 3.), unit()).0;
        w.step(DT).unwrap();
        assert_eq!(
            final_penetration(&w, ground, &[a, b], SimdMode::Scalar4),
            0.
        );
        w.set_body_transform(b, Vec3::Y * 1.75, Quat::IDENTITY)
            .unwrap();
        assert_eq!(
            final_penetration(&w, ground, &[a, b], SimdMode::Scalar4),
            0.25
        );
        w.set_body_transform(a, Vec3::Y * 0.375, Quat::IDENTITY)
            .unwrap();
        assert_eq!(
            final_penetration(&w, ground, &[a, b], SimdMode::Scalar4),
            0.125
        );
    }
}
