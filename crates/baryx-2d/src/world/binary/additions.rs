//! Optional v1 tail. Worlds without these records retain their original frame.
use super::*;
use PhysicsError::{BinaryMalformed, InvalidHandle};
use baryx_core::events::JointBrokenEvent;
pub(super) const TAG: u32 = u32::from_le_bytes(*b"JCP2");
pub(super) fn encode(world: &World2d, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
    let limits = world
        .joints
        .iter()
        .enumerate()
        .filter(|(_, j)| j.alive && j.desc.descriptor.breakable());
    let n = limits.clone().count();
    let options = world.joints.iter().enumerate().filter(|(_, j)| {
        j.alive && (j.desc.limit_spring.is_some() || j.desc.break_impulse.is_some())
    });
    let extra = options.clone().count();
    if n == 0 && extra == 0 && world.compounds.0.is_empty() && world.broken_joints().is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::new();
    let mut w = BinaryWriter::new(&mut bytes);
    write_len(&mut w, n)?;
    for (i, j) in limits {
        w.u32(i as u32)?;
        for x in [j.desc.break_force, j.desc.break_torque] {
            w.u32(x.unwrap_or(0.).to_bits())?;
        }
    }
    write_len(&mut w, world.compounds.0.len())?;
    for b in &world.compounds.0 {
        w.u64(b.handle.body.raw())?;
        w.u32(b.handle.ordinal)?;
        pool(&mut w, &b.ids)?;
        for id in b.shapes.iter().flatten() {
            w.u64(id.raw())?;
        }
    }
    write_len(&mut w, world.broken_joints().len())?;
    for e in world.broken_joints() {
        w.u64(e.joint_id.raw())?;
        w.u64(e.body_a.raw())?;
        w.u64(e.body_b.raw())?;
        w.finite_f32(e.force)?;
        w.finite_f32(e.torque)?;
    }
    // Optional, strictly slot-ordered suffix. Unconfigured worlds keep their bytes.
    if extra != 0 {
        write_len(&mut w, extra)?;
        for (i, j) in options {
            w.u32(i as u32)?;
            w.u32(j.desc.break_impulse.unwrap_or(0.).to_bits())?;
            w.u8(j.desc.limit_spring.is_some() as u8)?;
            if let Some(sp) = j.desc.limit_spring {
                w.finite_f32(sp.hertz)?;
                w.finite_f32(sp.damping_ratio)?;
            }
        }
    }
    append_section(out, TAG, 1, &bytes)
}
pub(super) fn decode(
    bytes: &[u8],
    world: &mut World2d,
    budget: &BinaryBudget,
) -> Result<(), PhysicsError> {
    let limits = budget.limits();
    let mut r = BinaryReader::new(bytes);
    let n = count(&mut r, world.joint_ids.live_count(), 12)?;
    let mut prev = None;
    for _ in 0..n {
        let i = r.u32()?;
        if prev.is_some_and(|x| x >= i) {
            return Err(BinaryMalformed);
        }
        prev = Some(i);
        let j = world
            .joints
            .get_mut(i as usize)
            .filter(|j| j.alive)
            .ok_or(InvalidHandle)?;
        for target in [
            &mut j.desc.descriptor.break_force,
            &mut j.desc.descriptor.break_torque,
        ] {
            let bits = r.u32()?;
            *target = (bits != 0).then(|| f32::from_bits(bits));
        }
        j.desc.validate_limits()?;
        if !j.desc.descriptor.breakable() {
            return Err(BinaryMalformed);
        }
    }
    // Empty bindings have no physical slots. Bound their metadata separately.
    let max_bindings = limits.max_bodies.saturating_add(limits.max_shapes);
    let bindings = count(&mut r, max_bindings, 28)?;
    let mut seen = alloc::vec![false;world.shapes.len()];
    // A reused fixture slot can leave retired generations in several bindings.
    // Charge all child pools to one budget before reserving their storage.
    let mut budget = limits.max_shapes.saturating_mul(4).max(64);
    for _ in 0..bindings {
        let body = body_handle(r.u64()?);
        let ordinal = r.u32()?;
        let handle = CompoundHandle2d { body, ordinal };
        let list = &mut Arc::make_mut(&mut world.compounds).0;
        if !world.body_ids.is_valid(body.index, body.generation)
            || list.last().is_some_and(|b| b.handle >= handle)
            || list
                .last()
                .filter(|b| b.handle.body == body)
                .map_or(0, |b| b.handle.ordinal as u64 + 1)
                != ordinal as u64
        {
            return Err(InvalidHandle);
        }
        let (epoch, gens) = pool_data(&mut r, BinaryLimitKind::Shapes, budget)?;
        budget -= gens.len();
        let ids = baryx_foundation::id::IdPool::from_binary(epoch, &gens)?;
        let mut shapes = Vec::new();
        shapes
            .try_reserve_exact(gens.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for g in gens {
            if g & 1 == 0 {
                shapes.push(None);
                continue;
            }
            let id = shape_handle(r.u64()?);
            if !world.shape_ids.is_valid(id.index, id.generation)
                || world.shapes[id.index as usize].body_id != body
                || core::mem::replace(&mut seen[id.index as usize], true)
            {
                return Err(InvalidHandle);
            }
            shapes.push(Some(id));
        }
        list.push(compound::Binding {
            handle,
            ids,
            shapes,
        });
    }
    let events = count(&mut r, world.joints.len(), 32)?;
    if n == 0 && bindings == 0 && events == 0 && r.remaining() == 0 {
        return Err(BinaryMalformed);
    }
    for _ in 0..events {
        let bits = r.u64()?;
        let joint_id = JointId::from_raw((bits >> 32) as u32, bits as u32);
        let body_a = body_handle(r.u64()?);
        let body_b = body_handle(r.u64()?);
        let force = r.finite_f32()?;
        let torque = r.finite_f32()?;
        validate::historical(&world.joint_ids, joint_id.index, joint_id.generation)?;
        for b in [body_a, body_b] {
            validate::historical(&world.body_ids, b.index, b.generation)?;
        }
        if world
            .joint_ids
            .is_valid(joint_id.index, joint_id.generation)
            || body_a == body_b
            || force < 0.
            || torque < 0.
            || (force == 0. && torque == 0.)
            || world
                .broken_joints()
                .last()
                .is_some_and(|e| e.joint_id.index >= joint_id.index)
        {
            return Err(BinaryMalformed);
        }
        world.events.broken_joints.push(JointBrokenEvent {
            joint_id,
            body_a,
            body_b,
            force,
            torque,
        });
    }
    if r.remaining() != 0 {
        let extra = count(&mut r, world.joint_ids.live_count(), 9)?;
        if extra == 0 {
            return Err(BinaryMalformed);
        }
        let mut prev = None;
        for _ in 0..extra {
            let index = r.u32()?;
            if prev.is_some_and(|p| p >= index) {
                return Err(BinaryMalformed);
            }
            prev = Some(index);
            let j = world
                .joints
                .get_mut(index as usize)
                .filter(|j| j.alive)
                .ok_or(InvalidHandle)?;
            let bits = r.u32()?;
            j.desc.break_impulse = (bits != 0).then(|| f32::from_bits(bits));
            if read_bool(&mut r)? {
                j.desc.limit_spring =
                    Some(crate::LimitSpring2d::new(r.finite_f32()?, r.finite_f32()?));
            } else if bits == 0 {
                return Err(BinaryMalformed);
            }
            j.desc.validate_limits()?;
        }
    }
    finish(&r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_oversized_binding_and_child_counts_before_allocation() {
        let limits = BinaryLimits {
            max_bodies: 1,
            max_shapes: 1,
            ..Default::default()
        };
        let mut world = World2d::new();
        let body = world
            .create_body(BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        for (bindings, slots) in [(u64::MAX, 0), (3, 0), (1, u64::MAX), (1, 65)] {
            let mut bytes = Vec::new();
            let mut w = BinaryWriter::new(&mut bytes);
            w.u64(0).unwrap();
            w.u64(bindings).unwrap();
            w.u64(body.raw()).unwrap();
            w.u32(0).unwrap();
            w.u64(0).unwrap();
            w.u64(slots).unwrap();
            let error = if bindings > 2 {
                PhysicsError::CapacityExceeded
            } else {
                PhysicsError::BinaryLimitExceeded {
                    kind: BinaryLimitKind::Shapes,
                    limit: 64,
                    requested: slots as usize,
                }
            };
            assert_eq!(
                decode(&bytes, &mut world, &BinaryBudget::new(limits)),
                Err(error)
            );
        }
    }

    #[test]
    fn live_slots_cannot_alias_or_belong_to_another_body() {
        let mut world = World2d::new();
        let owner = world
            .create_body(BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        let other = world.create_body(BodyDesc2d::static_at(Vec2::Y)).unwrap();
        let shape = Shape2d::Circle(baryx_geom2d::Circle2d::try_new(1.).unwrap());
        let id = world.attach_shape(owner, ShapeDesc2d::new(shape)).unwrap();
        for (body, slots) in [(other, 1), (owner, 2)] {
            let mut bytes = Vec::new();
            let mut w = BinaryWriter::new(&mut bytes);
            w.u64(0).unwrap();
            w.u64(1).unwrap();
            w.u64(body.raw()).unwrap();
            w.u32(0).unwrap();
            w.u64(slots).unwrap();
            w.u64(slots).unwrap();
            for _ in 0..slots {
                w.u32(1).unwrap();
            }
            for _ in 0..slots {
                w.u64(id.raw()).unwrap();
            }
            w.u64(0).unwrap();
            assert_eq!(
                decode(
                    &bytes,
                    &mut world,
                    &BinaryBudget::new(BinaryLimits::default())
                ),
                Err(InvalidHandle)
            );
        }
    }

    #[test]
    fn retired_slot_budget_is_shared_across_bindings() {
        let limits = BinaryLimits {
            max_bodies: 1,
            max_shapes: 1,
            ..Default::default()
        };
        let mut world = World2d::new();
        let body = world
            .create_body(BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        let mut bytes = Vec::new();
        let mut w = BinaryWriter::new(&mut bytes);
        w.u64(0).unwrap();
        w.u64(2).unwrap();
        for ordinal in 0..2 {
            w.u64(body.raw()).unwrap();
            w.u32(ordinal).unwrap();
            w.u64(66).unwrap();
            w.u64(33).unwrap();
            for _ in 0..33 {
                w.u32(2).unwrap();
            }
        }
        w.u64(0).unwrap();
        assert_eq!(
            decode(&bytes, &mut world, &BinaryBudget::new(limits)),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Shapes,
                limit: 31,
                requested: 33
            })
        );
    }
}
