//! Optional v0.4 binary tail section (`V04A`).
//!
//! Omitted completely when all shapes use default combine rules, no joint has a unified
//! [`JointSpring2d`], and no registry-backed [`CustomConstraint2d`] blocks are active — keeping
//! all v0.3 golden frames byte-for-byte identical.

use super::*;
use crate::joint::JointSpring2d;
use crate::world::custom::{Custom2d, CustomConstraintRegistry2d};
use baryx_core::CoefficientCombineRule;

pub(super) const TAG: u32 = u32::from_le_bytes(*b"V04A");

pub(super) fn has_v04_payload(world: &World2d) -> bool {
    world.shapes.iter().any(|s| {
        s.alive
            && (s.friction_combine_rule != CoefficientCombineRule::DEFAULT_FRICTION
                || s.restitution_combine_rule != CoefficientCombineRule::DEFAULT_RESTITUTION)
    }) || world.joints.iter().any(|j| j.alive && j.spring.is_some())
        || world.custom.has_state()
}

pub(super) fn encode(
    world: &World2d,
    out: &mut Vec<u8>,
    registry: &CustomConstraintRegistry2d,
) -> Result<(), PhysicsError> {
    if !has_v04_payload(world) {
        return Ok(());
    }
    let mut bytes = Vec::new();
    let mut w = BinaryWriter::new(&mut bytes);

    // 1. Non-default shape material combine rules.
    let combine_iter = world.shapes.iter().enumerate().filter(|(_, s)| {
        s.alive
            && (s.friction_combine_rule != CoefficientCombineRule::DEFAULT_FRICTION
                || s.restitution_combine_rule != CoefficientCombineRule::DEFAULT_RESTITUTION)
    });
    write_len(&mut w, combine_iter.clone().count())?;
    for (idx, s) in combine_iter {
        w.u32(idx as u32)?;
        w.u8(s.friction_combine_rule as u8)?;
        w.u8(s.restitution_combine_rule as u8)?;
    }

    // 2. Unified JointSpring2d overlays and their warm-start impulses.
    let spring_iter = world
        .joints
        .iter()
        .enumerate()
        .filter(|(_, j)| j.alive && j.spring.is_some());
    write_len(&mut w, spring_iter.clone().count())?;
    for (idx, j) in spring_iter {
        let sp = j.spring.unwrap();
        w.u32(idx as u32)?;
        w.finite_f32(sp.hertz)?;
        w.finite_f32(sp.damping_ratio)?;
        w.finite_f32(sp.target)?;
        w.u8(sp.max_effort.is_some() as u8)?;
        if let Some(m) = sp.max_effort {
            w.finite_f32(m)?;
        }
        w.finite_f32(j.spring_impulse)?;
    }

    // 3. Registry-backed CustomConstraint2d blocks and monotonic ID counter.
    let has_custom = world.custom.has_state();
    w.u8(has_custom as u8)?;
    if has_custom {
        world.custom.encode_binary(&mut w, registry)?;
    }

    append_section(out, TAG, 1, &bytes)
}

pub(super) fn decode(
    bytes: &[u8],
    world: &mut World2d,
    limits: BinaryLimits,
    registry: &CustomConstraintRegistry2d,
) -> Result<(), PhysicsError> {
    let mut r = BinaryReader::new(bytes);

    let combine_count = count(&mut r, world.shape_ids.live_count(), 6)?;
    let mut prev_shape: Option<u32> = None;
    for _ in 0..combine_count {
        let idx = r.u32()?;
        if prev_shape.is_some_and(|p| p >= idx) {
            return Err(PhysicsError::BinaryMalformed);
        }
        prev_shape = Some(idx);
        let fric = CoefficientCombineRule::from_u8(r.u8()?).ok_or(PhysicsError::BinaryMalformed)?;
        let rest = CoefficientCombineRule::from_u8(r.u8()?).ok_or(PhysicsError::BinaryMalformed)?;
        if fric == CoefficientCombineRule::DEFAULT_FRICTION
            && rest == CoefficientCombineRule::DEFAULT_RESTITUTION
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        let s = world
            .shapes
            .get_mut(idx as usize)
            .filter(|s| s.alive)
            .ok_or(PhysicsError::InvalidHandle)?;
        s.friction_combine_rule = fric;
        s.restitution_combine_rule = rest;
    }

    let spring_count = count(&mut r, world.joint_ids.live_count(), 21)?;
    let mut prev_joint: Option<u32> = None;
    for _ in 0..spring_count {
        let idx = r.u32()?;
        if prev_joint.is_some_and(|p| p >= idx) {
            return Err(PhysicsError::BinaryMalformed);
        }
        prev_joint = Some(idx);
        let hertz = r.finite_f32()?;
        let damping_ratio = r.finite_f32()?;
        let target = r.finite_f32()?;
        let max_effort = if read_bool(&mut r)? {
            Some(r.finite_f32()?)
        } else {
            None
        };
        let spring_impulse = r.finite_f32()?;
        let j = world
            .joints
            .get_mut(idx as usize)
            .filter(|j| j.alive)
            .ok_or(PhysicsError::InvalidHandle)?;
        let is_distance = match j.desc.kind {
            JointKind2d::Revolute { .. } | JointKind2d::Prismatic { .. } => false,
            JointKind2d::Distance { .. } => true,
            _ => return Err(PhysicsError::InvalidParameter),
        };
        let sp = JointSpring2d {
            hertz,
            damping_ratio,
            target,
            max_effort,
        };
        sp.validate(is_distance)?;
        j.spring = Some(sp);
        j.spring_impulse = spring_impulse;
    }

    let has_custom = read_bool(&mut r)?;
    if combine_count == 0 && spring_count == 0 && !has_custom {
        return Err(PhysicsError::BinaryMalformed);
    }
    if has_custom {
        world.custom = Custom2d::decode_binary(&mut r, limits, registry, world)?;
        if !world.custom.has_state() {
            return Err(PhysicsError::BinaryMalformed);
        }
    }

    finish(&r)
}
