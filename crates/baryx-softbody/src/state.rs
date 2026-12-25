use crate::{Result, SoftBodyAsset3d, finite};
use alloc::{vec, vec::Vec};
use baryx_3d::{BodyId, BodyPose3d, Vec3, WorldPos3};

#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) enum Pin {
    #[default]
    Free,
    Fixed(Vec3),
    Body(BodyId, Vec3),
}

/// Persistent cross-tick simulation state encoded into Tier-1 rollback snapshots.
///
/// Transient per-substep scratch (`previous`, `lambda`, `contacts`) is deliberately excluded
/// from this frame and lives on [`crate::solver::Solver`], cutting wire size by >2x while
/// keeping rollback and `BARYXWLD` continuation 100% bit-identical.
#[derive(Clone)]
pub(crate) struct Frame<P> {
    pub origin: P,
    pub tick: Option<u64>,
    pub wind: Vec3,
    pub last_gravity: Vec3,
    pub sleep_timer: f32,
    pub skinned_scale: f32,
    pub sleeping: bool,
    pub skinned_initialized: bool,
    pub skinned_has_prev: bool,
    pub x: Vec<Vec3>,
    pub velocity: Vec<Vec3>,
    pub pins: Vec<Pin>,
    pub skinned_curr: Vec<Vec3>,
    pub skinned_prev: Vec<Vec3>,
    pub skinned_normals: Vec<Vec3>,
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
            .map(|(&p, &w)| if w == 0.0 { Pin::Fixed(p) } else { Pin::Free })
            .collect();
        let skin_n = a.skinned.len();
        let skinned_curr: Vec<Vec3> = a.skinned.iter().map(|s| x[s.vertex]).collect();
        let skinned_prev = skinned_curr.clone();
        let skinned_normals = vec![Vec3::ZERO; skin_n];
        let frame = Self {
            origin: pose.p,
            tick: None,
            wind: Vec3::ZERO,
            last_gravity: Vec3::ZERO,
            sleep_timer: 0.0,
            skinned_scale: 1.0,
            sleeping: false,
            skinned_initialized: false,
            skinned_has_prev: false,
            x,
            velocity: vec![Vec3::ZERO; n],
            pins,
            skinned_curr,
            skinned_prev,
            skinned_normals,
        };
        frame.validate()?;
        Ok(frame)
    }

    pub fn wake(&mut self) {
        self.sleeping = false;
        self.sleep_timer = 0.0;
    }

    /// Shifts `origin` by `delta` and rebases ALL local-space positions and histories by `-delta`,
    /// leaving `Pin::Body` body-local anchors untouched.
    pub fn recenter_local(&mut self, delta: Vec3) {
        self.origin = self.origin.add_f32(delta);
        for p in &mut self.x {
            *p = (*p - delta).flush_subnormal();
        }
        for pin in &mut self.pins {
            if let Pin::Fixed(p) = pin {
                *p = (*p - delta).flush_subnormal();
            }
        }
        for p in &mut self.skinned_curr {
            *p = (*p - delta).flush_subnormal();
        }
        for p in &mut self.skinned_prev {
            *p = (*p - delta).flush_subnormal();
        }
    }

    pub fn validate(&self) -> Result {
        let point = |p: Vec3| p.is_finite() && self.origin.add_f32(p).to_dvec3().is_finite();
        finite(
            self.origin.to_dvec3().is_finite()
                && self.wind.is_finite()
                && self.last_gravity.is_finite()
                && self.sleep_timer.is_finite()
                && self.sleep_timer >= 0.0
                && self.skinned_scale.is_finite()
                && self.skinned_scale >= 0.0
                && self.x.iter().all(|&p| point(p))
                && self.velocity.iter().all(|v| v.is_finite())
                && self.pins.iter().all(|p| match *p {
                    Pin::Free => true,
                    Pin::Fixed(p) => point(p),
                    Pin::Body(_, a) => a.is_finite(),
                })
                && self.skinned_curr.iter().all(|&p| point(p))
                && self.skinned_prev.iter().all(|&p| point(p))
                && self.skinned_normals.iter().all(|n| n.is_finite()),
        )
    }
}
