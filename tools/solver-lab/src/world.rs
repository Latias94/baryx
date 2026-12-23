//! Single-threaded integration of one connected component, with sleeping disabled.
use crate::{body::*, contact::Contact, joints::*};
use baryx_foundation::math::*;

/// Friction timing controls for comparing pose drift.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Drift {
    /// Relaxation followed by the existing centre-of-mass correction.
    #[default]
    Com,
    /// Relaxation only, without the correction.
    None,
    /// Warm and solve friction during push, integrating both velocities,
    /// then refine the same impulse during relaxation.
    Push,
}

/// Isolated island. Use separate instances for disconnected components.
pub struct World {
    /// Dense body slots, stable for the lifetime of attached constraints.
    pub bodies: Vec<BodySim3d>,
    /// Persistent manifolds. Dynamic pairs are processed before ground contacts.
    pub contacts: Vec<Contact>,
    /// Ordered joint list.
    pub joints: Vec<Joint>,
    /// World acceleration in m/s².
    pub gravity: Vec3,
    /// Local spin integrator.
    pub gyro: GyroMode,
    /// Friction timing for all contacts in the island.
    pub drift: Drift,
}
impl Default for World {
    fn default() -> Self {
        Self {
            bodies: vec![],
            contacts: vec![],
            joints: vec![],
            gravity: Vec3::Y * (-9.81),
            gyro: GyroMode::default(),
            drift: Drift::default(),
        }
    }
}
fn pair(bodies: &mut [BodySim3d], [i, j]: [usize; 2]) -> (&mut BodySim3d, &mut BodySim3d) {
    let [a, b] = bodies
        .get_disjoint_mut([i, j])
        .expect("constraint requires two distinct live body indices");
    (a, b)
}
/// Rejected constraint referencing identical or missing bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidPair(pub [usize; 2]);

impl World {
    /// Advances one 60 Hz tick. A component uses its largest substep and sweep requests.
    pub fn step(&mut self) -> Result<(), InvalidPair> {
        let len = self.bodies.len();
        for [i, j] in self
            .joints
            .iter()
            .map(|x| x.pair)
            .chain(self.contacts.iter().map(|x| x.pair))
        {
            if i == j || i >= len || j >= len {
                return Err(InvalidPair([i, j]));
            }
        }
        let mut steps = 4;
        let mut iterations = 1;
        for b in &mut self.bodies {
            b.prepare();
            steps = steps.max(b.substeps);
            iterations = iterations.max(b.iterations);
        }
        let h = 1.0 / (60.0 * steps as f32);
        for j in &mut self.joints {
            let (a, b) = pair(&mut self.bodies, j.pair);
            j.prepare(a, b, h);
        }
        // Stable partition, performed only when insertion order needs repair.
        let is_ground = |c: &Contact| c.pair.iter().any(|&i| self.bodies[i].inv_mass == 0.0);
        if !self.contacts.is_sorted_by_key(is_ground) {
            self.contacts.sort_by_key(is_ground);
        }
        for c in &mut self.contacts {
            let (a, b) = pair(&mut self.bodies, c.pair);
            c.prepare(a, b, h);
        }
        for _ in 0..steps {
            for b in &mut self.bodies {
                b.velocities(self.gravity, h, self.gyro);
            }
            for c in &mut self.contacts {
                let (a, b) = pair(&mut self.bodies, c.pair);
                c.warm_normal(a, b);
                if self.drift == Drift::Push {
                    c.warm_friction(a, b);
                }
            }
            for j in &mut self.joints {
                let (a, b) = pair(&mut self.bodies, j.pair);
                j.solve(a, b, h, Phase::Warm);
            }
            for _ in 0..iterations {
                for c in &mut self.contacts {
                    let (a, b) = pair(&mut self.bodies, c.pair);
                    c.normals(a, b, h, true);
                    if self.drift == Drift::Push {
                        c.friction(a, b);
                    }
                }
                for j in &mut self.joints {
                    let (a, b) = pair(&mut self.bodies, j.pair);
                    j.solve(a, b, h, Phase::Push);
                }
            }
            for b in &mut self.bodies {
                b.positions(h);
            }
            if self.drift != Drift::Push {
                for c in &self.contacts {
                    let (a, b) = pair(&mut self.bodies, c.pair);
                    c.warm_friction(a, b);
                }
            }
            for _ in 0..iterations {
                for c in &mut self.contacts {
                    let (a, b) = pair(&mut self.bodies, c.pair);
                    c.normals(a, b, h, false);
                    c.friction(a, b);
                }
                for j in &mut self.joints {
                    let (a, b) = pair(&mut self.bodies, j.pair);
                    j.solve(a, b, h, Phase::Relax);
                }
            }
            for c in &self.contacts {
                let (a, b) = pair(&mut self.bodies, c.pair);
                if self.drift == Drift::Com {
                    c.finish_friction(a, b, h);
                }
                c.bounce(a, b);
            }
        }
        for b in &mut self.bodies {
            b.finish();
        }
        Ok(())
    }
}
