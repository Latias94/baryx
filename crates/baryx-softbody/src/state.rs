use crate::{Result, SoftBodyAsset3d, finite};
use alloc::{vec, vec::Vec};
use baryx_3d::{BodyId, BodyPose3d, Vec3, WorldPos3};

#[derive(Clone, Copy, Default)]
pub(crate) enum Pin {
    #[default]
    Free,
    Fixed(Vec3),
    Body(BodyId, Vec3),
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Contact {
    pub body: BodyId,
    pub witness: Vec3,
    pub impulse: Vec3,
}

// World-space quantities share one translation. Rebase it exactly once, even
// for historical positions, fixed pins and last-contact witnesses.
#[derive(Clone)]
pub(crate) struct Frame<P> {
    pub origin: P,
    pub tick: Option<u64>,
    pub wind: Vec3,
    pub x: Vec<Vec3>,
    pub previous: Vec<Vec3>,
    pub velocity: Vec<Vec3>,
    pub pins: Vec<Pin>,
    pub contacts: Vec<Contact>,
    pub lambda: [Vec<f32>; 3],
}

impl<P: WorldPos3> Frame<P> {
    pub fn new(a: &SoftBodyAsset3d, pose: BodyPose3d<P>) -> Result<Self> {
        let q = pose.q.normalize();
        let n = a.particle_count();
        let x: Vec<_> = a
            .rest
            .iter()
            .map(|&p| q.rotate(p).flush_subnormal())
            .collect();
        let pins = x
            .iter()
            .zip(&a.weights)
            .map(|(&p, &w)| if w == 0. { Pin::Fixed(p) } else { Pin::Free })
            .collect();
        let frame = Self {
            origin: pose.p,
            tick: None,
            wind: Vec3::ZERO,
            previous: x.clone(),
            x,
            velocity: vec![Vec3::ZERO; n],
            pins,
            contacts: vec![Contact::default(); n],
            lambda: [
                vec![0.; a.distances.len()],
                vec![0.; a.bends.len()],
                vec![0.; a.volumes.len()],
            ],
        };
        frame.validate()?;
        Ok(frame)
    }

    pub fn validate(&self) -> Result {
        let point = |p: Vec3| p.is_finite() && self.origin.add_f32(p).to_dvec3().is_finite();
        finite(
            self.origin.to_dvec3().is_finite()
                && self.wind.is_finite()
                && self.x.iter().chain(&self.previous).all(|&p| point(p))
                && self.velocity.iter().all(|v| v.is_finite())
                && self.pins.iter().all(|p| match *p {
                    Pin::Free => true,
                    Pin::Fixed(p) => point(p),
                    Pin::Body(_, a) => a.is_finite(),
                })
                && self
                    .contacts
                    .iter()
                    .all(|c| point(c.witness) && c.impulse.is_finite())
                && self.lambda.iter().flatten().all(|v| v.is_finite()),
        )
    }
}
