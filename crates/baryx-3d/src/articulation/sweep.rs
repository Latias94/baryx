//! Generalized coordinates on the solver grid, shared by all fixtures of a tree.
use super::*;

#[derive(Default)]
pub(crate) struct ArticulationSweep {
    pub(crate) origin: DVec3,
    roots: Vec<Transform3>,
    centers: Vec<DVec3>,
    root_error: f32,
    joints: Vec<JointState>,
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
        self.joints.extend(tree.states.iter().map(|s| s.joint));
        if !first && tree.is_floating() {
            // The pivot moves opposite the mass-weighted sum of the COM arcs.
            let mut sum = 0.;
            let mut mass = 0.;
            for (i, l) in tree.links.iter().enumerate() {
                let m = l.inertia.0[3][3];
                sum += m * f64::from(self.arc_error(tree, i, l.com.length())?);
                mass += m;
            }
            self.root_error = finite((sum / mass) as f32)?;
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
            } else if tree.is_floating() {
                let center =
                    self.centers[k] + (self.centers[k + 1] - self.centers[k]) * f64::from(t);
                let mut moment = DVec3::ZERO;
                let mut mass = 0.;
                for (j, link) in tree.links.iter().enumerate() {
                    let m = link.inertia.0[3][3];
                    let local = self.relative_pose(tree, j, time)?.transform_point(link.com);
                    moment += DVec3::from(s.world.q.rotate(local)) * m;
                    mass += m;
                }
                vector(center.sub_to_f32(moment / mass))?
            } else {
                a.p + (b.p - a.p) * t
            };
        } else {
            let n = tree.states.len();
            let (a, b) = (self.joints[k * n + i], self.joints[(k + 1) * n + i]);
            s.joint.position = if t == 1. {
                b.position
            } else {
                a.position + (b.position - a.position) * t
            };
            s.joint.orientation = interpolate(a.orientation, b.orientation, t)?;
        }
        Ok(s)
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
        pose(self.frame(tree, 0, time)?.world * self.relative_pose(tree, i, time)?)
    }

    fn relative_pose(
        &self,
        tree: &ArticulationTree,
        mut i: usize,
        time: f32,
    ) -> Checked<Transform3> {
        let mut offset = Transform3::IDENTITY;
        while i != 0 {
            let link = &tree.links[i];
            offset = self.frame(tree, i, time)?.local_pose(link)? * offset;
            i = link.parent;
        }
        Ok(offset)
    }

    // Bound the pivot's deviation from its chord by max |p''| / 8 on [0,1].
    // For one hinge this is R theta^2 / 8 >= R (1 - cos(theta/2)).
    // Walking outward from the fixture also accounts for moving joint offsets
    // and the cross term between each parent rotation and descendant motion.
    pub(crate) fn chord_error(&self, tree: &ArticulationTree, i: usize) -> Checked<f32> {
        finite(self.root_error + self.arc_error(tree, i, 0.)?)
    }

    fn arc_error(&self, tree: &ArticulationTree, mut i: usize, mut radius: f32) -> Checked<f32> {
        let k = self.steps();
        if k == 0 {
            return Ok(0.);
        }
        let n = tree.states.len();
        let (mut speed, mut accel) = (0., 0.);
        loop {
            let (a, b) = if i == 0 {
                (self.roots[k - 1], self.roots[k])
            } else {
                let local = |j| {
                    State {
                        joint: self.joints[j * n + i],
                        ..Default::default()
                    }
                    .local_pose(&tree.links[i])
                };
                (local(k - 1)?, local(k)?)
            };
            let angle = if a.q == b.q {
                0.
            } else {
                log(b.q * a.q.conjugate()).length()
            };
            accel += angle * (angle * radius + 2. * speed);
            if i == 0 {
                break;
            }
            speed += angle * radius + (b.p - a.p).length();
            radius += max_f32(a.p.length(), b.p.length());
            i = tree.links[i].parent;
        }
        finite(accel * 0.125)
    }
}

impl ArticulationTree {
    // Preserve joint rates and world momentum about the system COM while
    // evaluating a collision at TOI and then restoring the committed geometry.
    pub(crate) fn set_ccd_pose(
        &mut self,
        sample: Option<(&ArticulationSweep, f32)>,
    ) -> Checked<()> {
        for (i, link) in self.links.iter().enumerate() {
            let mut s = match sample {
                Some((path, t)) => path.frame(self, i, t)?,
                None => self.checkpoint[i],
            };
            if i == 0 {
                s.v = self
                    .link_velocity(0)?
                    .rotate(s.world.q.conjugate())
                    .checked()?;
            } else {
                s.joint.velocity = self.states[i].joint.velocity;
                let parent = self.next[link.parent];
                if sample.is_some() {
                    s.refresh(link, parent)?;
                } else {
                    // Restore checkpoint geometry bit for bit, including its spatial transform.
                    s.refresh_velocity(link, parent.v)?;
                }
            }
            self.next[i] = s;
        }
        if self.is_floating() {
            // L_com = L_root - c x P. Convert back using the new eccentricity.
            let mut target = self.momentum_about(self.states[0].world.p);
            let dc = com_offset(&self.links, &self.next) - com_offset(&self.links, &self.states);
            let shift = dc.cross(DVec3::new(target[3], target[4], target[5]));
            target[0] += shift.x;
            target[1] += shift.y;
            target[2] += shift.z;
            self.balance_about_root(target, None)?;
        }
        core::mem::swap(&mut self.states, &mut self.next);
        self.ab_cache_valid = false;
        Ok(())
    }
}
