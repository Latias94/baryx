//! Generalized coordinates on the solver grid, shared by all fixtures of a tree.
use super::*;

#[derive(Default)]
pub(crate) struct ArticulationSweep {
    pub(crate) origin: DVec3,
    roots: Vec<Transform3>,
    centers: Vec<DVec3>,
    root_error: f32,
    joints: Vec<(JointState, Option<f32>)>,
    frames: Vec<Transform3>,
    grid: Vec<Transform3>,
    parts: usize,
    bounds: Vec<ArcBound>,
    pub(crate) stop: Option<f32>,
}

// Bounds on angular speed, angular acceleration and pivot acceleration
// over a normalized substep. Parent angular velocity rotates each child axis.
#[derive(Default, Clone, Copy)]
struct ArcBound {
    spin: f32,
    alpha: f32,
    accel: f32,
    max_accel: f32,
    max_curve: f32,
}
fn interpolate(a: Quat, b: Quat, t: f32) -> Checked<Quat> {
    if t == 0. || a == b {
        return Ok(a);
    }
    if t == 1. {
        return Ok(b);
    }
    rotation(exp(log(b * a.conjugate()) * t)? * a)
}

// World axes relative to the pivot. Keep eccentricity separate from translation.
fn com_offset(links: &[Link], states: &[State]) -> DVec3 {
    let mut moment = DVec3::ZERO;
    let mut mass = 0.;
    let pivot = DVec3::from(states[0].world.p);
    for (l, s) in links.iter().zip(states) {
        let m = l.inertia.0[3][3];
        moment += (DVec3::from(s.world.p) - pivot).offset(s.world.q.rotate(l.com)) * m;
        mass += m;
    }
    moment / mass
}

impl ArticulationSweep {
    pub(crate) fn record(
        &mut self,
        tree: &ArticulationTree,
        origin: DVec3,
        first: bool,
    ) -> Checked<()> {
        if first {
            self.origin = origin;
            self.centers.clear();
            self.root_error = 0.;
            self.roots.clear();
            self.joints.clear();
            self.frames.clear();
            self.grid.clear();
            self.parts = 1;
            self.stop = None;
            self.bounds.clear();
            self.bounds.resize(tree.states.len(), ArcBound::default());
        }
        self.roots
            .try_reserve(1)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.joints
            .try_reserve(tree.states.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        if tree.is_floating() {
            self.centers
                .try_reserve(1)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            self.centers
                .push(com_offset(&tree.links, &tree.states).offset(tree.states[0].world.p));
        }
        self.roots.push(tree.states[0].world);
        self.joints.extend(
            tree.states
                .iter()
                .map(|s| s.joint)
                .zip(tree.soft_twist_branch.iter().copied()),
        );
        self.frames.extend(tree.states.iter().map(|s| s.world));
        if !first {
            let n = tree.link_count();
            let k = self.steps();
            let (mut sum, mut mass) = (0., 0.);
            for (i, l) in tree.links.iter().enumerate() {
                let local = |j: usize| {
                    if i == 0 {
                        Ok(self.roots[j])
                    } else {
                        State {
                            joint: self.joints[j * n + i].0,
                            ..Default::default()
                        }
                        .local_pose(l)
                    }
                };
                let (a, b) = (local(k - 1)?, local(k)?);
                let angle = if a.q == b.q {
                    0.
                } else {
                    log(b.q * a.q.conjugate()).length()
                };
                let parent = if i == 0 {
                    ArcBound::default()
                } else {
                    self.bounds[l.parent]
                };
                let bound = &mut self.bounds[i];
                bound.spin = parent.spin + angle;
                bound.alpha = parent.alpha + parent.spin * angle;
                bound.accel = parent.accel
                    + (parent.spin * parent.spin + parent.alpha)
                        * max_f32(a.p.length(), b.p.length())
                    + 2. * parent.spin * (b.p - a.p).length();
                let curve = bound.spin * bound.spin + bound.alpha;
                bound.max_accel = max_f32(bound.max_accel, bound.accel);
                bound.max_curve = max_f32(bound.max_curve, curve);
                if tree.is_floating() {
                    let m = l.inertia.0[3][3];
                    sum += m * f64::from(bound.accel + curve * l.com.length());
                    mass += m;
                }
            }
            if tree.is_floating() {
                self.root_error = max_f32(self.root_error, finite((0.125 * sum / mass) as f32)?);
            }
        }
        Ok(())
    }

    pub(crate) fn steps(&self) -> usize {
        self.roots.len().saturating_sub(1)
    }

    fn frame(&self, tree: &ArticulationTree, i: usize, time: f32) -> Checked<State> {
        let mut s = tree.states[i];
        if self.steps() == 0 {
            return Ok(s);
        }
        let u = time * self.steps() as f32;
        let k = (u as usize).min(self.steps() - 1);
        let t = u - k as f32;
        if i == 0 {
            let (a, b) = (self.roots[k], self.roots[k + 1]);
            s.world.q = interpolate(a.q, b.q, t)?;
            s.world.p = if t == 0. {
                a.p
            } else if t == 1. {
                b.p
            } else {
                a.p + (b.p - a.p) * t
            };
        } else {
            let n = tree.states.len();
            let (a, b) = (self.joints[k * n + i].0, self.joints[(k + 1) * n + i].0);
            s.joint.position = if t == 1. {
                b.position
            } else {
                a.position + (b.position - a.position) * t
            };
            s.joint.orientation = interpolate(a.orientation, b.orientation, t)?;
        }
        Ok(s)
    }

    pub(crate) fn chord_error(&self, i: usize, radius: f32) -> Checked<f32> {
        let b = self.bounds[i];
        finite(self.root_error + 0.125 * (b.max_accel + radius * b.max_curve))
    }
    // Evaluate all links together once per sample. A floating root follows
    // the interpolated system COM, including every descendant's eccentricity.
    fn evaluate(&self, tree: &ArticulationTree, time: f32, out: &mut [Transform3]) -> Checked<()> {
        let u = time * self.steps() as f32;
        let k = (u as usize).min(self.steps() - 1);
        let t = u - k as f32;
        let n = tree.link_count();
        if t == 0. || t == 1. {
            let start = (k + usize::from(t == 1.)) * n;
            out.copy_from_slice(&self.frames[start..start + n]);
            return Ok(());
        }
        out[0] = self.frame(tree, 0, time)?.world;
        let floating = tree.is_floating();
        if floating {
            out[0].p = Vec3::ZERO;
        }
        for (i, l) in tree.links.iter().enumerate().skip(1) {
            out[i] = pose(out[l.parent] * self.frame(tree, i, time)?.local_pose(l)?)?;
        }
        if floating {
            let mut moment = DVec3::ZERO;
            let mut mass = 0.;
            for (l, p) in tree.links.iter().zip(out.iter()) {
                let m = l.inertia.0[3][3];
                moment += DVec3::from(p.p).offset(p.q.rotate(l.com)) * m;
                mass += m;
            }
            let center = self.centers[k] + (self.centers[k + 1] - self.centers[k]) * f64::from(t);
            let offset = vector(center.sub_to_f32(moment / mass))?;
            for p in out {
                p.p = vector(p.p + offset)?;
            }
        }
        Ok(())
    }
    pub(crate) fn prepare_grid(&mut self, tree: &ArticulationTree, parts: usize) -> Checked<()> {
        self.parts = parts;
        if parts == 1 || self.steps() == 0 {
            return Ok(());
        }
        let count = self.steps() * parts;
        let n = tree.link_count();
        let mut grid = core::mem::take(&mut self.grid);
        let len = (count + 1)
            .checked_mul(n)
            .ok_or(PhysicsError::CapacityExceeded)?;
        grid.try_reserve(len)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        grid.resize(len, Transform3::IDENTITY);
        for (i, sample) in grid.chunks_exact_mut(n).enumerate() {
            self.evaluate(tree, i as f32 / count as f32, sample)?;
        }
        self.grid = grid;
        Ok(())
    }
    pub(crate) fn pivot(
        &self,
        tree: &ArticulationTree,
        i: usize,
        time: f32,
    ) -> Checked<Transform3> {
        if self.steps() == 0 {
            return tree.link_world_pose(i);
        }
        if self.stop.is_some_and(|stop| time >= stop) {
            return tree.link_world_pose(i);
        }
        let grid = if self.parts == 1 {
            &self.frames
        } else {
            &self.grid
        };
        let count = self.steps() * self.parts;
        let u = time * count as f32;
        let k = (u as usize).min(count - 1);
        let t = u - k as f32;
        let n = tree.link_count();
        let (a, b) = (grid[k * n + i], grid[(k + 1) * n + i]);
        if t == 0. {
            return Ok(a);
        }
        if t == 1. {
            return Ok(b);
        }
        Ok(Transform3 {
            p: a.p + (b.p - a.p) * t,
            q: interpolate(a.q, b.q, t)?,
        })
    }
    pub(crate) fn commit_at(&self, tree: &mut ArticulationTree, time: f32) -> Checked<()> {
        if self.steps() == 0 || self.stop.is_some() {
            return Ok(());
        }
        let u = time * self.steps() as f32;
        let k = (u as usize).min(self.steps() - 1);
        for (i, link) in tree.links.iter().enumerate() {
            let mut s = self.frame(tree, i, time)?;
            if i == 0 {
                s.world.p = Vec3::ZERO;
                s.v = tree
                    .link_velocity(0)?
                    .rotate(s.world.q.conjugate())
                    .checked()?;
            } else {
                s.joint.velocity = tree.states[i].joint.velocity;
                s.refresh(link, tree.next[link.parent])?;
            }
            // Unwrap the interpolated orientation against the preceding sample.
            let sample = u as usize * tree.link_count() + i;
            let branch = self.joints[sample].1;
            tree.next_soft_twist_branch[i] =
                if u == (u as usize) as f32 {
                    branch
                } else {
                    init_soft_twist_branch(link.joint, s.joint.orientation, tree.soft_limits[i])
                        .map(|raw| {
                            finite(branch.map_or(raw, |prev| {
                                unwrap_twist_f64(prev.into(), raw.into()) as f32
                            }))
                        })
                        .transpose()?
                };
            tree.next[i] = s;
        }
        let offset = if tree.is_floating() {
            let center =
                self.centers[k] + (self.centers[k + 1] - self.centers[k]) * f64::from(u - k as f32);
            vector(center.sub_to_f32(com_offset(&tree.links, &tree.next)))?
        } else {
            self.frame(tree, 0, time)?.world.p
        };
        for s in &mut tree.next {
            s.world.p = vector(s.world.p + offset)?;
        }
        if tree.is_floating() {
            let mut target = tree.momentum_about(tree.states[0].world.p);
            let dc = com_offset(&tree.links, &tree.next) - com_offset(&tree.links, &tree.states);
            let shift = dc.cross(DVec3::new(target[3], target[4], target[5]));
            target[0] += shift.x;
            target[1] += shift.y;
            target[2] += shift.z;
            tree.balance_about_root(target, None)?;
        }
        core::mem::swap(&mut tree.states, &mut tree.next);
        core::mem::swap(
            &mut tree.soft_twist_branch,
            &mut tree.next_soft_twist_branch,
        );
        tree.ab_cache_valid = false;
        Ok(())
    }
}
