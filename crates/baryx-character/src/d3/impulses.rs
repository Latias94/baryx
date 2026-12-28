//! Deferred articulation writes for the read-only character update.
use super::{CharacterVirtual3d, geometry::link_id};
use crate::{
    motion::{DeferredPush, Push, Scratch},
    state::{Result, finite},
};
use alloc::vec::Vec;
use baryx_3d::{ArticulationLinkId, PhysicsError, Vec3, World3dCore, WorldPos3};
use baryx_foundation::fp_guard::DeterministicFpGuard;

#[derive(Default)]
pub(super) struct LinkPushes<P> {
    pending: Vec<DeferredPush<Vec3, P>>,
    pub(super) weight: Option<Push<Vec3, P>>,
    inverse_mass: f32,
    budget: f32,
    solved: Vec<(ArticulationLinkId, P, Vec3)>,
}

impl<P> LinkPushes<P> {
    pub(super) fn clear(&mut self) {
        self.pending.clear();
        self.weight = None;
        self.solved.clear();
    }
    pub(super) fn stage(&mut self, scratch: &mut Scratch<Vec3, P>, inverse_mass: f32) {
        self.clear();
        core::mem::swap(&mut self.pending, &mut scratch.deferred);
        self.inverse_mass = inverse_mass;
        self.budget = scratch.remaining_budget;
    }
}

// The top-left block maps linear impulse at this witness to point velocity.
fn response<P: WorldPos3>(
    world: &mut World3dCore<P>,
    link: ArticulationLinkId,
    point: P,
    normal: Vec3,
) -> Result<f32> {
    let matrix = world.articulation_link_spatial_response(link, point)?;
    let n = [normal.x, normal.y, normal.z].map(f64::from);
    let mut inv = 0.;
    for i in 0..3 {
        for j in 0..3 {
            inv += n[i] * matrix[i][j] * n[j];
        }
    }
    finite((inv as f32).is_finite())?;
    Ok(inv as f32)
}

/// Consume link reactions from the last successful 3D update, once per tick.
///
/// Call after dropping the query view, alongside the rigid command buffer and
/// before stepping, changing topology, or capturing rollback state. Process
/// multiple controllers in stable host order. A subsequent update replaces the
/// pending reactions and restoring the controller discards them.
///
/// # Errors
/// Returns a physics error for stale colliders or invalid spatial responses.
pub fn apply_character_link_impulses_3d<P: WorldPos3>(
    player: &mut CharacterVirtual3d<P>,
    world: &mut World3dCore<P>,
) -> Result {
    let _fp = DeterministicFpGuard::enter();
    let batch = &mut player.link_pushes;
    batch.solved.clear();
    // Evaluate every candidate against the same pre-impulse velocities. A link
    // with several colliders receives only its strongest lateral reaction.
    if batch.budget > 0. {
        batch
            .pending
            .sort_unstable_by_key(|p| (link_id(world, p.body), p.body, p.order));
        let mut pending = batch.pending.as_slice();
        while let Some(first) = pending.first() {
            let link = link_id(world, first.body).ok_or(PhysicsError::InvalidHandle)?;
            let end = pending.partition_point(|p| link_id(world, p.body) == Some(link));
            let (group, rest) = pending.split_at(end);
            pending = rest;
            let mut best = None;
            let mut magnitude = 0.;
            for p in group {
                let inv = response(world, link, p.point, p.normal)?;
                if inv <= 0. {
                    continue;
                }
                let mut j = -p.normal * (p.speed / (inv + batch.inverse_mass));
                let down = j.dot(p.down);
                if down > 0. {
                    j -= p.down * down;
                }
                let length = j.length();
                finite(length.is_finite())?;
                if length > magnitude {
                    best = Some((link, p.point, j));
                    magnitude = length;
                }
            }
            if let Some(push) = best {
                batch.solved.push(push);
            }
        }
    }
    let total: f32 = batch.solved.iter().map(|(_, _, j)| j.length()).sum();
    let scale = if total > batch.budget {
        batch.budget / total
    } else {
        1.
    };
    let weight = if let Some(push) = batch.weight {
        let link = link_id(world, push.body).ok_or(PhysicsError::InvalidHandle)?;
        (response(world, link, push.point, push.impulse.normalize_or_zero())? > 0.).then_some((
            link,
            push.point,
            push.impulse,
        ))
    } else {
        None
    };
    batch.pending.clear();
    batch.weight = None;
    for (link, point, j) in batch
        .solved
        .drain(..)
        .map(|(id, p, j)| (id, p, j * scale))
        .chain(weight)
    {
        let j = j.flush_subnormal();
        if j != Vec3::ZERO {
            // This API wakes the owning tree only after a successful write.
            world.apply_articulation_link_impulse(link, point, j, Vec3::ZERO)?;
        }
    }
    Ok(())
}
