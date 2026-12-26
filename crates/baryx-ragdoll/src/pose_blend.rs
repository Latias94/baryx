use crate::{
    BoneControl3d, SkeletonMapper,
    math::{Res, check, finite, transform},
};
use alloc::{vec, vec::Vec};
use baryx_3d::Transform3;
use baryx_foundation::math::{flush_subnormal_f32, max_f32, min_f32};

/// Independent visual and solver weights in render-bone order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneBlend3d {
    /// Visual physics contribution in `[0, 1]`.
    pub physics_weight: f32,
    /// Joint stiffness multiplier in `[0, 1]`.
    pub drive_weight: f32,
    /// Joint damping multiplier in `[0, 1]`.
    pub damping_weight: f32,
    /// Linear recovery in weight units per second. Zero holds the mask.
    pub recovery_rate: f32,
}
impl Default for BoneBlend3d {
    fn default() -> Self {
        Self {
            physics_weight: 0.,
            drive_weight: 1.,
            damping_weight: 1.,
            recovery_rate: 0.,
        }
    }
}
impl BoneBlend3d {
    fn validate(self) -> Res {
        let weights = [self.physics_weight, self.drive_weight, self.damping_weight];
        finite(weights.into_iter().all(f32::is_finite) && self.recovery_rate.is_finite())?;
        check(weights.into_iter().all(|x| (0.0..=1.).contains(&x)) && self.recovery_rate >= 0.)
    }
}

/// Copy the mixer alongside external animation state for rollback.
#[derive(Clone, Debug)]
pub struct PoseMixer3d {
    target: Vec<BoneBlend3d>,
    current: Vec<BoneBlend3d>,
    scratch: Vec<Transform3>,
}
impl PoseMixer3d {
    /// Initialize current and resting weights. Scratch fits any mapped subset.
    pub fn new(target: &[BoneBlend3d]) -> Res<Self> {
        for b in target {
            b.validate()?;
        }
        Ok(Self {
            target: target.to_vec(),
            current: target.to_vec(),
            scratch: vec![Transform3::IDENTITY; target.len()],
        })
    }
    /// Current weights after hit masks and recovery.
    pub fn weights(&self) -> &[BoneBlend3d] {
        &self.current
    }
    /// Replace the resting and current blend for one bone.
    pub fn set_target(&mut self, index: usize, blend: BoneBlend3d) -> Res {
        check(index < self.current.len())?;
        blend.validate()?;
        self.target[index] = blend;
        self.current[index] = blend;
        Ok(())
    }
    /// Set transient weights only on the selected bones. Invalid masks are atomic.
    pub fn apply_hit_impulse_mask(
        &mut self,
        bone_indices: &[usize],
        physics_weight: f32,
        drive_weight: f32,
        recovery_rate: f32,
    ) -> Res {
        let mask = BoneBlend3d {
            physics_weight,
            drive_weight,
            recovery_rate,
            ..Default::default()
        };
        mask.validate()?;
        check(bone_indices.iter().all(|&i| i < self.current.len()))?;
        for &i in bone_indices {
            self.current[i] = BoneBlend3d {
                damping_weight: self.current[i].damping_weight,
                ..mask
            };
        }
        Ok(())
    }
    /// Move toward authored weights without overshoot.
    pub fn step_recovery(&mut self, dt: f32) -> Res {
        finite(dt.is_finite())?;
        check(dt >= 0.)?;
        for (b, t) in self.current.iter_mut().zip(&self.target) {
            let delta = b.recovery_rate * dt;
            let approach = |v: f32, goal: f32| {
                flush_subnormal_f32(if v < goal {
                    min_f32(v + delta, goal)
                } else {
                    max_f32(v - delta, goal)
                })
            };
            b.physics_weight = approach(b.physics_weight, t.physics_weight);
            b.drive_weight = approach(b.drive_weight, t.drive_weight);
            if b.physics_weight == t.physics_weight && b.drive_weight == t.drive_weight {
                *b = *t;
            }
        }
        Ok(())
    }
    /// Write stiffness and damping into existing physics-order control settings.
    pub fn write_drive_weights(&self, mapper: &SkeletonMapper, out: &mut [BoneControl3d]) -> Res {
        check(mapper.render_count == self.current.len() && out.len() == mapper.bindings.len())?;
        for (dst, &(i, _)) in out.iter_mut().zip(&mapper.bindings) {
            dst.stiffness_scale = self.current[i].drive_weight;
            dst.damping_scale = self.current[i].damping_weight;
        }
        Ok(())
    }
    /// Mix corresponding parent-local poses, preserving zero-weight animation exactly.
    pub fn mix_parent_space_poses(
        &self,
        anim_local: &[Transform3],
        physics_local: &[Transform3],
        out_local: &mut [Transform3],
    ) -> Res {
        let n = self.current.len();
        check(anim_local.len() == n && physics_local.len() == n && out_local.len() == n)?;
        for i in 0..n {
            out_local[i] = mix(
                anim_local[i],
                physics_local[i],
                self.current[i].physics_weight,
            )?;
        }
        Ok(())
    }
    /// Supply world transforms from either ragdoll backend's
    /// `read_world_poses_relative_to` using the animation's origin.
    pub fn mix_world_poses_via_mapper(
        &mut self,
        mapper: &SkeletonMapper,
        animation: &[Transform3],
        physics: &[Transform3],
        out: &mut [Transform3],
    ) -> Res {
        let n = self.current.len();
        check(mapper.render_count == n && animation.len() == n && out.len() == n)?;
        self.scratch.copy_from_slice(animation);
        mapper.physics_to_render(physics, &mut self.scratch)?;
        out.copy_from_slice(animation);
        for &(i, _) in &mapper.bindings {
            out[i] = mix(
                animation[i],
                self.scratch[i],
                self.current[i].physics_weight,
            )?;
        }
        Ok(())
    }
}
fn mix(a: Transform3, b: Transform3, t: f32) -> Res<Transform3> {
    if t == 0. {
        transform(a)?;
        return Ok(a);
    }
    let b = transform(b)?;
    if t == 1. {
        return Ok(b);
    }
    let a = transform(a)?;
    transform(Transform3 {
        p: a.p.lerp(b.p, t),
        q: a.q.slerp(b.q, t),
    })
}
