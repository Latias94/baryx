use crate::{
    Result, SoftBodyAsset3d, SoftBodyConfig3d,
    constraints::{bending, distance, volume},
    coupling::Coupling,
    state::{Frame, Pin},
};
use alloc::{vec, vec::Vec};
use baryx_3d::{TaskScheduler, Vec3, World3dCore, WorldPos3};
use baryx_foundation::simd::{SimdLevel, dispatch_simd};

#[allow(clippy::too_many_arguments)]
pub(crate) fn project(
    x: &mut [Vec3],
    w: &[f32],
    ids: [usize; 4],
    g: [Vec3; 4],
    c: f32,
    compliance: f32,
    hh: f32,
    lambda: &mut f32,
) {
    let mut sum = 0.;
    for (i, n) in ids.into_iter().zip(g) {
        sum += w[i] * n.length_squared();
    }
    if sum <= 1e-30 {
        return;
    }
    let dl = (-c * hh - compliance * *lambda) / (sum * hh + compliance);
    *lambda += dl;
    for (i, n) in ids.into_iter().zip(g) {
        x[i] += n * (dl * w[i]);
    }
}

pub(crate) struct Solver<P> {
    weights: Vec<f32>,
    released: f32,
    out: Vec<distance::Output>,
    coupling: Coupling<P>,
}

impl<P: WorldPos3> Solver<P> {
    pub fn new(a: &SoftBodyAsset3d, c: SoftBodyConfig3d) -> Result<Self> {
        Ok(Self {
            weights: vec![0.; a.particle_count()],
            released: a.weights.iter().copied().find(|&w| w > 0.).unwrap_or(1.),
            out: distance::scratch(a),
            coupling: Coupling::new(a, c)?,
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &mut self,
        world: &mut World3dCore<P>,
        a: &SoftBodyAsset3d,
        c: SoftBodyConfig3d,
        f: &mut Frame<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Result {
        let level = SimdLevel::resolve(world.config().simd_mode);
        let h = dt / c.substeps as f32;
        let hh = h * h;
        let acceleration = world.gravity() * c.gravity_scale + f.wind;
        for (i, w) in self.weights.iter_mut().enumerate() {
            *w = match f.pins[i] {
                Pin::Fixed(_) => 0.,
                _ if a.weights[i] == 0. => self.released,
                _ => a.weights[i],
            };
        }
        let w = &self.weights;
        for step in 1..=c.substeps {
            f.previous.copy_from_slice(&f.x);
            for i in 0..f.x.len() {
                if let Pin::Fixed(p) = f.pins[i] {
                    f.x[i] = p;
                } else {
                    f.velocity[i] =
                        (f.velocity[i] + acceleration * h) * (1. / (1. + c.damping * h));
                    f.x[i] += f.velocity[i] * h;
                }
            }
            for l in &mut f.lambda {
                l.fill(0.);
            }
            for _ in 0..c.iterations {
                dispatch_simd(
                    level,
                    distance::Pass {
                        asset: a,
                        x: &mut f.x,
                        weights: w,
                        lambda: &mut f.lambda[0],
                        hh,
                        out: &self.out,
                        scheduler,
                    },
                );
                for &id in a.colors[1].iter().flatten() {
                    bending::solve(
                        &mut f.x,
                        w,
                        a.bends[id],
                        a.coefficients[id],
                        hh,
                        &mut f.lambda[1][id],
                    );
                }
                for &id in a.colors[2].iter().flatten() {
                    volume::solve(
                        &mut f.x,
                        w,
                        &a.rest,
                        a.volumes[id],
                        hh,
                        &mut f.lambda[2][id],
                    );
                }
                if c.enable_self_collision {
                    self_contacts(a, &mut f.x, w);
                }
            }
            self.coupling.solve(world, a, c, f, w, dt, step)?;
            for i in 0..f.x.len() {
                f.x[i] = f.x[i].flush_subnormal();
                f.velocity[i] = ((f.x[i] - f.previous[i]) * (1. / h)).flush_subnormal();
            }
            f.validate()?;
        }
        Ok(())
    }
}

fn self_contacts(a: &SoftBodyAsset3d, x: &mut [Vec3], w: &[f32]) {
    for i in 0..x.len() {
        for j in i + 1..x.len() {
            let r = x[j] - x[i];
            let d = a.radii[i] + a.radii[j];
            let sum = w[i] + w[j];
            if sum > 0. && r.length_squared() < d * d {
                let len = r.length();
                let n = if len > 1e-20 { r * (1. / len) } else { Vec3::X };
                let p = n * ((d - len) / sum);
                x[i] -= p * w[i];
                x[j] += p * w[j];
            }
        }
    }
}
