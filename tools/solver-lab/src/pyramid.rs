//! B1 at z=0. Keep the initial support graph and local witnesses so every
//! experiment sees identical contacts without a narrowphase or feature churn.
use crate::{body::*, contact::*, world::*};
use baryx_foundation::math::*;

#[derive(Debug, Default)]
struct Stats {
    pen_m: f32,
    spread_x: f32,
    spread_z: f32,
    top_y_drop: f32,
    mirror: f32,
}

fn scene(layers: usize, reverse: bool, sweep: Sweep, drift: Drift, cap: f32) -> World {
    let mut w = World {
        drift,
        ..World::default()
    };
    w.bodies.push(BodySim3d::new(Vec3::ZERO, 0., Vec3::ZERO));
    for y in 0..layers {
        let width = 21 - y;
        for x in 0..width {
            let p = Vec3::new((x as f32 - 10. + y as f32 * 0.5) * 1.05, y as f32 + 0.5, 0.);
            let i = w.bodies.len();
            w.bodies.push(BodySim3d::cuboid(p, 1., Vec3::splat(0.5)));
            let supports = if y == 0 {
                0..=0
            } else {
                i - width - 1..=i - width
            };
            for j in supports {
                let a = w.bodies[j].position;
                let (lo, hi) = if j == 0 {
                    (p.x - 0.5, p.x + 0.5)
                } else {
                    (max_f32(p.x, a.x) - 0.5, min_f32(p.x, a.x) + 0.5)
                };
                // Same bit order as aligned_faces for a +Y patch (Z then X).
                let mut anchors = [0, 1, 2, 3].map(|k| {
                    let q = Vec3::new(
                        if k & 2 == 0 { lo } else { hi },
                        p.y - 0.5,
                        if k & 1 == 0 { -0.5 } else { 0.5 },
                    );
                    [q - a, q - p]
                });
                if reverse {
                    anchors.reverse();
                }
                let mut c = Contact::new([j, i], Vec3::Y, &anchors).unwrap();
                c.friction = 0.6;
                c.sweep = sweep;
                c.static_cap = cap;
                w.contacts.push(c);
            }
        }
    }
    assert_eq!(w.contacts.len(), 21 + 2 * (w.bodies.len() - 22));
    assert_eq!(w.bodies.len() - 1, if layers == 2 { 41 } else { 216 });
    w
}

// Track peak absolute displacements over the entire minute, including settling.
// The short stack also checks a second, independently stepped world every tick.
fn run(layers: usize, sweep: Sweep, drift: Drift, cap: f32, iterations: u32) -> Stats {
    let mut w = scene(layers, false, sweep, drift, cap);
    w.bodies[1].iterations = iterations;
    let mut reversed = (layers == 2).then(|| {
        let mut other = scene(layers, true, sweep, drift, cap);
        other.bodies[1].iterations = iterations;
        other
    });
    let initial: Vec<_> = w.bodies.iter().map(|b| b.position).collect();
    let mut stats = Stats::default();
    for tick in 0..3600 {
        w.step().unwrap();
        if let Some(other) = &mut reversed {
            other.step().unwrap();
            for (a, b) in w.bodies.iter().zip(&other.bodies) {
                assert_eq!(a.position, b.position, "tick {tick}");
                assert_eq!(a.rotation, b.rotation, "tick {tick}");
                assert_eq!(a.state.lin_vel, b.state.lin_vel, "tick {tick}");
                assert_eq!(a.state.ang_vel, b.state.ang_vel, "tick {tick}");
            }
        }
        let mut start = 1;
        for y in 0..layers {
            let width = 21 - y;
            for x in 0..width {
                let i = start + x;
                let body = &w.bodies[i];
                let p = body.position;
                assert!(
                    p.is_finite()
                        && body.rotation.is_finite()
                        && body.state.lin_vel.is_finite()
                        && body.state.ang_vel.is_finite()
                );
                let d = p - initial[i];
                stats.spread_x = max_f32(stats.spread_x, abs_f32(d.x));
                stats.spread_z = max_f32(stats.spread_z, abs_f32(d.z));
                if y + 1 == layers {
                    stats.top_y_drop = max_f32(stats.top_y_drop, -d.y);
                }
                let q = w.bodies[start + width - 1 - x].position;
                stats.mirror = max_f32(stats.mirror, (p - Vec3::new(-q.x, q.y, q.z)).length());
            }
            start += width;
        }
        if tick >= 3000 {
            for c in &w.contacts {
                stats.pen_m = max_f32(stats.pen_m, c.penetration(&w.bodies).unwrap());
            }
        }
    }
    eprintln!("layers={layers} iterations={iterations} {sweep:?} {drift:?} {cap} {stats:?}");
    stats
}

#[test]
fn b1_eccentric_mirror_and_reversed_corners() {
    let s = run(2, Sweep::Paired, Drift::Com, 0.25, 1);
    // Sequential manifold traversal permits a small left-right residual.
    assert!(s.mirror <= 0.0005 && s.spread_x <= 0.0005 && s.spread_z == 0.);
    assert!(s.top_y_drop <= 0.0005 && s.pen_m <= 0.010);
}

#[test]
fn b1_pyramid_3600() {
    let s = run(16, Sweep::Paired, Drift::Com, 0.25, 1);
    assert!(s.pen_m <= 0.010);
    assert!(s.spread_x <= 0.010 && s.spread_z == 0. && s.top_y_drop <= 0.012);
}

#[test]
#[ignore = "release comparison with negative controls"]
fn b1_ablation() {
    for sweep in [Sweep::Forward, Sweep::Symmetric, Sweep::Paired] {
        for cap in [0.125, 0.25] {
            run(16, sweep, Drift::Com, cap, 1);
        }
    }
    for drift in [Drift::None, Drift::Push] {
        run(16, Sweep::Paired, drift, 0.25, 1);
    }
    for drift in [Drift::Com, Drift::Push] {
        run(16, Sweep::Paired, drift, 0.25, 2);
    }
}
