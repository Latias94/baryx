//! Persistent one-to-four point manifolds. The normal points from A to B.
use crate::{Softness, body::*};
use baryx_foundation::math::*;

/// Selects energy-bounded or unbounded per-point impact restitution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RestitutionMode {
    /// Two reverse PGS sweeps with separate Poisson allowances and no manifold energy bound.
    NaivePerPoint,
    /// Project the complete normal impulse onto the passive energy interval.
    #[default]
    EnergyBounded,
}

/// Signed separation using two inverse-rotated normals shared by all points.
pub fn separation(a: &BodyState3d, b: &BodyState3d, n: Vec3, ra: Vec3, rb: Vec3, base: f32) -> f32 {
    NormalFrame::new(a, b, n).gap(ra, rb, base)
}
struct NormalFrame {
    da: Vec3,
    db: Vec3,
    translation: f32,
}
impl NormalFrame {
    fn new(a: &BodyState3d, b: &BodyState3d, n: Vec3) -> Self {
        Self {
            da: a.delta_rot.inv_rotate(n),
            db: b.delta_rot.inv_rotate(n),
            translation: n.dot(b.delta_pos - a.delta_pos),
        }
    }
    fn gap(&self, ra: Vec3, rb: Vec3, base: f32) -> f32 {
        self.translation + (self.db.dot(rb) - self.da.dot(ra)) + base
    }
}

#[derive(Clone, Copy, Default)]
struct Point {
    local: [Vec3; 2],
    ra: Vec3,
    rb: Vec3,
    mass: f32,
    lambda: f32,
    incoming: f32,
}
impl Point {
    fn speed(&self, a: &BodySim3d, b: &BodySim3d, n: Vec3) -> f32 {
        n.dot(b.velocity_at(self.rb) - a.velocity_at(self.ra))
    }
    fn apply(&self, a: &mut BodySim3d, b: &mut BodySim3d, p: Vec3) {
        a.impulse(self.ra, -p);
        b.impulse(self.rb, p);
    }
}

/// Normal sweep for the scalar contact experiments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sweep {
    /// Point PGS in input order.
    Forward,
    /// Point PGS in both directions within each phase.
    Symmetric,
    /// Two successive two-point complementarity solves on a quadrilateral.
    Paired,
}

/// Solve K lambda >= rhs with nonnegative complementary impulses. Select a
/// single active row first when the other endpoint would require tension.
fn normal_block(k: SymMat2, rhs: Vec2) -> [f32; 2] {
    let both = crate::mass::solve_spd2(k).mul_vec2(rhs);
    let x_only = rhs.x * inv(k.xx);
    let y_only = rhs.y * inv(k.yy);
    let next = if rhs.x <= 0. && rhs.y <= 0. {
        [0., 0.]
    } else if x_only > 0. && k.xy * x_only > rhs.y {
        [x_only, 0.]
    } else if y_only > 0. && k.xy * y_only > rhs.x {
        [0., y_only]
    } else {
        [max_zero_f32(both.x), max_zero_f32(both.y)]
    };
    next.map(flush_subnormal_f32)
}

/// Scalar material and warm-start cache. Anchor pairs are body-local and feature ordered.
pub struct Contact {
    pub(crate) pair: [usize; 2],
    /// World unit normal, updated by the caller when the manifold changes.
    pub normal: Vec3,
    /// Sliding coefficient.
    pub friction: f32,
    /// Twist resistance length in meters.
    pub twist: f32,
    /// Rolling resistance length in meters.
    pub rolling: f32,
    /// Poisson coefficient in `[0, 1]`.
    pub restitution: f32,
    /// Select energy-bounded or unbounded per-point restitution.
    pub mode: RestitutionMode,
    /// Dynamic contact frequency in Hz. Static contacts request twice this value.
    pub hertz: f32,
    /// Damping ratio.
    pub zeta: f32,
    points: [Point; 4],
    count: usize,
    base: f32,
    soft: Softness,
    center: Point,
    tangent: Vec3,
    roll: Vec3,
    spin: f32,
    u: Vec3,
    v: Vec3,
    tangent_mass: SymMat2,
    roll_mass: SymMat2,
    spin_mass: f32,
    balanced: bool,
    /// Normal solve policy. The naive restitution control always uses point rows.
    pub sweep: Sweep,
    /// Maximum cycles per static contact substep. Dynamic rows retain 1/8.
    pub static_cap: f32,
    paired: bool,
    coupling: [f32; 2],
}
fn plane_mass(u: Vec3, v: Vec3, k: impl Fn(Vec3) -> Vec3) -> SymMat2 {
    let x = k(u);
    let y = k(v);
    crate::mass::solve_spd2(SymMat2 {
        xx: u.dot(x),
        xy: v.dot(x),
        yy: v.dot(y),
    })
}
fn project(x: Vec3, n: Vec3) -> Vec3 {
    (x - n * n.dot(x)).flush_subnormal()
}
fn inv(x: f32) -> f32 {
    if x > 0.0 { 1.0 / x } else { 0.0 }
}
fn torque(a: &mut BodySim3d, b: &mut BodySim3d, p: Vec3) {
    a.state.ang_vel -= a.inv_i.mul_vec3(p);
    b.state.ang_vel += b.inv_i.mul_vec3(p);
}
impl Contact {
    /// Builds a persistent manifold from one to four corresponding surface points.
    pub fn new(pair: [usize; 2], normal: Vec3, anchors: &[[Vec3; 2]]) -> Option<Self> {
        if !(1..=4).contains(&anchors.len())
            || !normal.is_finite()
            || abs_f32(normal.length_squared() - 1.0) > 1e-5
        {
            return None;
        }
        let mut points = [Point::default(); 4];
        for (p, &local) in points.iter_mut().zip(anchors) {
            p.local = local;
        }
        Some(Self {
            pair,
            normal,
            friction: 0.5,
            twist: 0.0,
            rolling: 0.0,
            restitution: 0.0,
            mode: RestitutionMode::default(),
            hertz: 30.0,
            zeta: 10.0,
            points,
            count: anchors.len(),
            base: 0.0,
            soft: Softness::RIGID,
            center: Point::default(),
            tangent: Vec3::ZERO,
            roll: Vec3::ZERO,
            spin: 0.0,
            u: Vec3::ZERO,
            v: Vec3::ZERO,
            tangent_mass: SymMat2::default(),
            roll_mass: SymMat2::default(),
            spin_mass: 0.0,
            balanced: false,
            sweep: Sweep::Paired,
            paired: false,
            static_cap: 0.25,
            coupling: [0.; 2],
        })
    }
    /// Frozen world-space lever arms of the separation-weighted friction centre.
    pub fn friction_center(&self) -> [Vec3; 2] {
        [self.center.ra, self.center.rb]
    }
    /// Compression impulse across the whole patch.
    pub fn compression(&self) -> f32 {
        self.points[..self.count].iter().map(|p| p.lambda).sum()
    }
    /// World-space sliding impulse retained for warm starting.
    pub fn sliding_impulse(&self) -> Vec3 {
        self.tangent
    }
    /// World-space rolling impulse, orthogonal to twist.
    pub fn rolling_impulse(&self) -> Vec3 {
        self.roll
    }
    /// Largest overlap of the current surface anchors, in meters.
    pub fn penetration(&self, bodies: &[BodySim3d]) -> Option<f32> {
        let [i, j] = self.pair;
        let a = bodies.get(i)?;
        let b = bodies.get(j)?;
        Some(self.points[..self.count].iter().fold(0.0, |d, p| {
            let gap = (b.position - a.position)
                + (b.rotation.rotate(p.local[1]) - a.rotation.rotate(p.local[0]));
            max_f32(d, -gap.dot(self.normal))
        }))
    }
    pub(crate) fn prepare(&mut self, a: &BodySim3d, b: &BodySim3d, h: f32) {
        let n = self.normal;
        self.base = n.dot(b.position - a.position);
        self.soft = if a.inv_mass == 0.0 || b.inv_mass == 0.0 {
            Softness::from_hertz_zeta_with_cap(self.hertz * 2., self.zeta, h, self.static_cap)
        } else {
            Softness::from_hertz_zeta(self.hertz, self.zeta, h)
        };
        let mut sum = 0.0;
        let mut ra = Vec3::ZERO;
        let mut rb = Vec3::ZERO;
        self.paired = self.mode == RestitutionMode::EnergyBounded
            && self.sweep == Sweep::Paired
            && self.count == 4;
        if self.paired {
            // The lab has no feature IDs. Recover the box corner order from
            // A's local tangent axes before any order-dependent accumulation.
            let d = a.rotation.inv_rotate(n).abs();
            let k = if d.x >= d.y && d.x >= d.z {
                0
            } else if d.y >= d.z {
                1
            } else {
                2
            };
            let component = |p: &Point, axis: usize| {
                let v = p.local[0];
                [v.x, v.y, v.z][axis % 3]
            };
            self.points.sort_unstable_by(|p, q| {
                let cmp = |axis| component(p, axis).total_cmp(&component(q, axis));
                cmp(k + 2).then(cmp(k + 1)).then(cmp(k))
            });
        }
        for p in &mut self.points[..self.count] {
            p.ra = a.rotation.rotate(p.local[0]);
            p.rb = b.rotation.rotate(p.local[1]);
            p.mass = inv(n.dot(response(a, b, p.ra, p.rb, n)));
            let gap = self.base + n.dot(p.rb - p.ra);
            // Continuous positive tail avoids a discontinuity when the last point lifts off.
            let weight = 1.0 / (1.0 + max_f32(0.0, gap) * 1000.0);
            sum += weight;
            ra += p.ra * weight;
            rb += p.rb * weight;
        }
        if self.paired {
            for (k, pair) in self.points.as_chunks::<2>().0.iter().enumerate() {
                let (p, q) = (pair[0], pair[1]);
                self.coupling[k] = a.inv_mass
                    + b.inv_mass
                    + p.ra.cross(n).dot(a.inv_i.mul_vec3(q.ra.cross(n)))
                    + p.rb.cross(n).dot(b.inv_i.mul_vec3(q.rb.cross(n)));
            }
        }
        ra = ra * (1.0 / sum);
        rb = rb * (1.0 / sum);
        self.center.ra = ra;
        self.center.rb = rb;
        (self.u, self.v) = build_orthonormal_basis(n);
        self.tangent_mass = plane_mass(self.u, self.v, |x| response(a, b, ra, rb, x));
        let k = a.inv_i + b.inv_i;
        self.roll_mass = plane_mass(self.u, self.v, |x| k.mul_vec3(x));
        self.spin_mass = inv(n.dot(k.mul_vec3(n)));
        self.tangent = project(self.tangent, n);
        self.roll = project(self.roll, n);
        self.balanced = self.count == 4
            && self.mode == RestitutionMode::EnergyBounded
            && a.inv_i.mul_vec3(ra.cross(n)) == Vec3::ZERO
            && b.inv_i.mul_vec3(rb.cross(n)) == Vec3::ZERO;
    }
    pub(crate) fn warm_normal(&mut self, a: &mut BodySim3d, b: &mut BodySim3d) {
        let pts = &mut self.points[..self.count];
        if self.restitution > 0.0 {
            for p in &mut *pts {
                p.incoming = p.speed(a, b, self.normal);
            }
        }
        if self.balanced && pts.iter().all(|p| p.lambda == pts[0].lambda) {
            self.center.apply(a, b, self.normal * (4.0 * pts[0].lambda));
        } else {
            for p in pts {
                p.apply(a, b, self.normal * p.lambda);
            }
        }
    }
    pub(crate) fn warm_friction(&self, a: &mut BodySim3d, b: &mut BodySim3d) {
        self.center.apply(a, b, self.tangent);
        torque(a, b, self.roll + self.normal * self.spin);
    }
    pub(crate) fn normals(&mut self, a: &mut BodySim3d, b: &mut BodySim3d, h: f32, push: bool) {
        let n = self.normal;
        let f = NormalFrame::new(&a.state, &b.state, n);
        let pts = &mut self.points[..self.count];
        let gap = |p: &Point| f.gap(p.ra, p.rb, self.base);
        let inv_mass = a.inv_mass + b.inv_mass;
        let softness = |d: f32| {
            if d > 0.0 {
                (d / h, Softness::RIGID)
            } else if push {
                (max_f32(-5.0, d * self.soft.bias_rate), self.soft)
            } else {
                (0.0, Softness::RIGID)
            }
        };
        let update = |v: f32, d: f32, m: f32, old: f32, multiplicity: f32| {
            let (bias, s) = softness(d);
            // Parallel contact springs use reduced translational mass per point.
            // For uniform compression the four compliances combine in parallel.
            let ratio = if self.mode == RestitutionMode::NaivePerPoint {
                1.0
            } else {
                m * inv_mass / multiplicity
            };
            let decay = s.impulse_scale * ratio;
            let scale = inv(s.mass_scale + decay);
            flush_subnormal_f32(max_f32(
                0.0,
                old - scale * (s.mass_scale * m * (v + bias) + decay * old),
            ))
        };
        // Uniform compression is an exact one-dimensional mode of a centred flat patch.
        // Solve it simultaneously so the singular checkerboard mode never receives torque.
        if self.balanced
            && pts.iter().all(|p| {
                p.lambda == pts[0].lambda
                    && gap(p) == gap(&pts[0])
                    && p.speed(a, b, n) == pts[0].speed(a, b, n)
            })
        {
            let old = 4.0 * pts[0].lambda;
            let next = update(pts[0].speed(a, b, n), gap(&pts[0]), inv(inv_mass), old, 4.0);
            self.center.apply(a, b, n * (next - old));
            for p in pts {
                p.lambda = next * 0.25;
            }
        } else if self.paired {
            for (pair, cross) in pts.as_chunks_mut::<2>().0.iter_mut().zip(self.coupling) {
                // Solve (K + diag(gamma)) lambda' >= K lambda - v - bias,
                // with complementary nonnegative impulses. The two endpoints
                // share a velocity snapshot; neither sees a partial update.
                let row = |p: &Point, other: f32| {
                    let (bias, s) = softness(gap(p));
                    let gamma = inv_mass * s.impulse_scale * inv(s.mass_scale);
                    let diag = inv(p.mass);
                    (
                        diag + gamma,
                        diag * p.lambda + cross * other - (p.speed(a, b, n) + bias),
                    )
                };
                let (x, r) = row(&pair[0], pair[1].lambda);
                let (y, s) = row(&pair[1], pair[0].lambda);
                let next = normal_block(
                    SymMat2 {
                        xx: x,
                        xy: cross,
                        yy: y,
                    },
                    Vec2::new(r, s),
                );
                let u = next[0] - pair[0].lambda;
                let v = next[1] - pair[1].lambda;
                let force = n * (u + v);
                a.state.lin_vel -= force * a.inv_mass;
                b.state.lin_vel += force * b.inv_mass;
                a.state.ang_vel -= a.inv_i.mul_vec3((pair[0].ra * u + pair[1].ra * v).cross(n));
                b.state.ang_vel += b.inv_i.mul_vec3((pair[0].rb * u + pair[1].rb * v).cross(n));
                pair[0].lambda = next[0];
                pair[1].lambda = next[1];
            }
        } else {
            let mut solve = |p: &mut Point| {
                let next = update(p.speed(a, b, n), gap(p), p.mass, p.lambda, 1.0);
                p.apply(a, b, n * (next - p.lambda));
                p.lambda = next;
            };
            pts.iter_mut().for_each(&mut solve);
            if self.sweep == Sweep::Symmetric {
                pts.iter_mut().rev().for_each(solve);
            }
        }
    }
    pub(crate) fn friction(&mut self, a: &mut BodySim3d, b: &mut BodySim3d) {
        let load = self.compression();
        let u = self.u;
        let v = self.v;
        let solve = |old: Vec3, speed: Vec3, m: SymMat2, cap: f32| {
            let plane = |p: Vec3| Vec2::new(u.dot(p), v.dot(p));
            let mut x = plane(old) - m.mul_vec2(plane(speed));
            let len = sqrt_f32(x.x * x.x + x.y * x.y);
            if len > cap {
                x = x * (cap / len);
            }
            (u * x.x + v * x.y).flush_subnormal()
        };
        let speed = b.velocity_at(self.center.rb) - a.velocity_at(self.center.ra);
        let t = solve(self.tangent, speed, self.tangent_mass, self.friction * load);
        self.center.apply(a, b, t - self.tangent);
        self.tangent = t;
        if self.twist == 0. && self.rolling == 0. && self.spin == 0. && self.roll == Vec3::ZERO {
            return;
        }
        let cap = self.twist * load;
        let spin = flush_subnormal_f32(clamp_f32(
            self.spin - self.spin_mass * self.normal.dot(b.state.ang_vel - a.state.ang_vel),
            -cap,
            cap,
        ));
        torque(a, b, self.normal * (spin - self.spin));
        self.spin = spin;
        let roll = solve(
            self.roll,
            b.state.ang_vel - a.state.ang_vel,
            self.roll_mass,
            self.rolling * load,
        );
        torque(a, b, roll - self.roll);
        self.roll = roll;
    }
    // The bias pass integrated free tangential motion. Complete the semi-implicit
    // COM drift with the final friction impulse (including the warm start) once.
    // This cannot change separation along this manifold's normal.
    pub(crate) fn finish_friction(&self, a: &mut BodySim3d, b: &mut BodySim3d, h: f32) {
        a.state.delta_pos -= self.tangent * (h * a.inv_mass);
        b.state.delta_pos += self.tangent * (h * b.inv_mass);
    }
    pub(crate) fn bounce(&self, a: &mut BodySim3d, b: &mut BodySim3d) {
        let e = self.restitution;
        let n = self.normal;
        let pts = &self.points[..self.count];
        if e <= 0.0 || !pts.iter().any(|p| p.incoming < -0.5 && p.lambda > 0.0) {
            return;
        }
        if self.mode == RestitutionMode::NaivePerPoint {
            let mut spent = [0.0; 4];
            for _ in 0..2 {
                for (i, p) in pts.iter().enumerate().rev() {
                    let d = p.mass * (-e * p.incoming - p.speed(a, b, n));
                    let next = clamp_f32(spent[i] + d, 0.0, e * p.lambda);
                    p.apply(a, b, n * (next - spent[i]));
                    spent[i] = next;
                }
            }
            return;
        }
        // Reconstruct the pre-normal state with the other constraints held fixed.
        // p = (1+e) lambda_c is the WHOLE impact delta. Testing only the rebound
        // against a fully compressed (stationary) state would forbid every bounce.
        let mut sum = 0.0;
        let mut ta = Vec3::ZERO;
        let mut tb = Vec3::ZERO;
        for p in pts {
            sum += p.lambda;
            ta += p.ra.cross(n) * p.lambda;
            tb += p.rb.cross(n) * p.lambda;
        }
        let dv = n * (sum * (a.inv_mass + b.inv_mass));
        let wa = a.inv_i.mul_vec3(ta);
        let wb = b.inv_i.mul_vec3(tb);
        let k = sum * n.dot(dv) + ta.dot(wa) + tb.dot(wb);
        let linear = sum * n.dot(b.state.lin_vel - a.state.lin_vel) + tb.dot(b.state.ang_vel)
            - ta.dot(a.state.ang_vel)
            - k;
        let alpha = energy_scale((1.0 + e) * linear, (1.0 + e) * (1.0 + e) * k);
        // Clamp outward-only: restitution must never pull a separating body back into compression.
        let delta = max_zero_f32((1.0 + e) * alpha - 1.0);
        if delta <= 0.0 {
            return;
        }
        a.state.lin_vel -= n * (delta * sum * a.inv_mass);
        b.state.lin_vel += n * (delta * sum * b.inv_mass);
        a.state.ang_vel -= wa * delta;
        b.state.ang_vel += wb * delta;
    }
}
/// Largest passive fraction of an impulse with work coefficients pᵀv and pᵀKp.
pub fn energy_scale(linear: f32, quadratic: f32) -> f32 {
    if linear >= 0.0 {
        0.0
    } else if quadratic > 0.0 {
        clamp_f32(-2.0 * linear / quadratic, 0.0, 1.0)
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tangent_mass_retains_the_unlocked_axis() {
        let m = plane_mass(Vec3::X, Vec3::Z, |p| Vec3::Z * (2. * p.z));
        assert_eq!(m.mul_vec2(Vec2::new(4., 6.)), Vec2::new(0., 3.));
    }

    #[test]
    fn two_point_complementarity_including_redundant_rows() {
        let k = SymMat2 {
            xx: 2.,
            xy: 1.,
            yy: 2.,
        };
        for (rhs, expected) in [
            (Vec2::new(-1., -1.), [0., 0.]),
            (Vec2::new(2., 0.), [1., 0.]),
            (Vec2::new(0., 2.), [0., 1.]),
            (Vec2::new(3., 3.), [1., 1.]),
        ] {
            assert_eq!(normal_block(k, rhs), expected);
        }
        let duplicate = SymMat2 {
            xx: 1.,
            xy: 1.,
            yy: 1.,
        };
        assert_eq!(normal_block(duplicate, Vec2::new(2., 2.)), [1., 1.]);
        assert_eq!(normal_block(duplicate, Vec2::new(1., 2.)), [0., 2.]);
    }

    #[test]
    fn energy_bounded_bounce_never_applies_attractive_impulse_when_already_separating() {
        let mut floor = BodySim3d::new(Vec3::ZERO, 0.0, Vec3::ZERO);
        let mut cube = BodySim3d::cuboid(Vec3::Y * 0.5, 1.0, Vec3::splat(0.5));
        let mut c = Contact::new([0, 1], Vec3::Y, &[[Vec3::ZERO, -Vec3::Y * 0.5]]).unwrap();
        c.restitution = 0.5;
        c.prepare(&floor, &cube, 1.0 / 240.0);
        c.points[0].incoming = -2.0;
        c.points[0].lambda = 0.2;
        // Simulate external push leaving the body already separating (`v_y > 0`).
        cube.state.lin_vel = Vec3::Y * 5.0;
        c.bounce(&mut floor, &mut cube);
        assert!(
            cube.state.lin_vel.y >= 5.0,
            "restitution must never pull a separating body inward: {}",
            cube.state.lin_vel.y
        );
    }
}

#[cfg(test)]
mod compound {
    use super::*;

    #[test]
    fn four_child_manifolds_share_velocities_and_are_passive_in_either_order() {
        fn solve(mask: usize) -> Vec<u32> {
            let mut a = BodySim3d::cuboid(Vec3::ZERO, 2., Vec3::ONE);
            let mut b = BodySim3d::cuboid(Vec3::Y, 1., Vec3::ONE);
            b.state.lin_vel = Vec3::new(0.5, -3., 0.25);
            let initial = a.energy() + b.energy();
            let h = 1. / 240.;
            let mut patches = Vec::new();
            for i in 0..4 {
                let center = Vec3::new(
                    if i & 1 == 0 { -0.6 } else { 0.6 },
                    0.,
                    if i < 2 { -0.6 } else { 0.6 },
                );
                let mut anchors = [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z].map(|offset| {
                    let p = center + offset * 0.15;
                    [p + Vec3::Y * 0.5, p - Vec3::Y * 0.5]
                });
                let mut scales = [0.75 + i as f32 * 0.0625, 1.];
                let mut n = Vec3::Y;
                let mut ids = [0, 1];
                if mask & (1 << i) != 0 {
                    ids.reverse();
                    n = -n;
                    scales.reverse();
                    for p in &mut anchors {
                        p.reverse();
                    }
                }
                let mut c = Contact::new(ids, n, &anchors).unwrap();
                c.friction = 0.1 + 0.15 * i as f32;
                c.twist = 0.03;
                c.rolling = 0.02;
                if c.pair[0] == 1 {
                    c.pair.reverse();
                    c.normal = -c.normal;
                    for p in &mut c.points {
                        p.local.reverse();
                    }
                    scales.reverse();
                }
                let mut left = a.clone();
                let mut right = b.clone();
                left.inv_mass *= scales[0];
                right.inv_mass *= scales[1];
                c.prepare(&left, &right, h);
                patches.push((c, left, right));
            }
            let mut trace = Vec::new();
            for _ in 0..32 {
                for (c, left, right) in &mut patches {
                    left.state = a.state;
                    right.state = b.state;
                    c.normals(left, right, h, false);
                    c.friction(left, right);
                    a.state = left.state;
                    b.state = right.state;
                    trace.push(c.compression().to_bits());
                }
                assert!(a.energy() + b.energy() <= initial);
                for v in [
                    a.state.lin_vel,
                    a.state.ang_vel,
                    b.state.lin_vel,
                    b.state.ang_vel,
                ] {
                    trace.extend([v.x, v.y, v.z].map(f32::to_bits));
                }
            }
            assert!((a.state.lin_vel - b.state.lin_vel).y.abs() < 0.001);
            trace
        }
        let reference = solve(0);
        for mask in 1..16 {
            assert_eq!(solve(mask), reference);
        }
    }
}
