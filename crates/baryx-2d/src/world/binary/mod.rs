//! Transactional BARYXWLD v1 state framing for 2D worlds.

use super::*;
use alloc::vec::Vec;
use baryx_foundation::{
    binary::{
        BinaryBudget, BinaryLimits, BinaryReader, BinaryWriter, WorldKind, append_section,
        capability, decode_frame_with_budget, encode_frame,
    },
    error::{BinaryLimitKind, PhysicsError},
    math::{DVec2, Rot2, Transform2, Vec2},
    simd::SimdMode,
};

mod additions;
mod bodies;
mod constraints;
mod islands;
mod outputs;
mod shapes;
mod validate;

pub(super) fn finish(r: &BinaryReader<'_>) -> Result<(), PhysicsError> {
    if r.remaining() != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(())
}
// Check available wire bytes before reserving even when callers raise the limits.
pub(super) fn count(
    r: &mut BinaryReader<'_>,
    limit: usize,
    stride: usize,
) -> Result<usize, PhysicsError> {
    let n = read_len(r, limit)?;
    if n > r.remaining() / stride {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(n)
}

const META: u32 = u32::from_le_bytes(*b"META");
const BODIES: u32 = u32::from_le_bytes(*b"BODY");
const SHAPES: u32 = u32::from_le_bytes(*b"SHAP");
const CONSTRAINTS: u32 = u32::from_le_bytes(*b"CNST");
const ISLANDS: u32 = u32::from_le_bytes(*b"ISLS");
const OUTPUTS: u32 = u32::from_le_bytes(*b"OUTP");
const CUSTOM: u32 = u32::from_le_bytes(*b"CUST");
const SLEEP_DRIFT: u32 = u32::from_le_bytes(*b"SLP2");
const SUBSTEP_H: u32 = u32::from_le_bytes(*b"HST2");

#[inline]
fn canon_substep_h(h: f32) -> f32 {
    if h == 0.0 { 0.0 } else { h }
}

// Omit zero windows to preserve the v1 byte stream and digest of legacy frames.
fn encode_sleep_drift(
    world: &World2dCore<impl WorldPos2>,
    out: &mut Vec<u8>,
    bytes: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    bytes.clear();
    let mut w = BinaryWriter::new(bytes);
    for (i, b) in world.bodies.iter().enumerate() {
        if b.sleep_drift != [Vec2::ZERO; 2] {
            w.u32(i as u32)?;
            write_vec2(&mut w, b.sleep_drift[0])?;
            write_vec2(&mut w, b.sleep_drift[1])?;
        }
    }
    if !bytes.is_empty() {
        append_section(out, SLEEP_DRIFT, 1, bytes)?;
    }
    Ok(())
}
fn decode_sleep_drift(
    bytes: &[u8],
    world: &mut World2dCore<impl WorldPos2>,
) -> Result<(), PhysicsError> {
    let mut r = BinaryReader::new(bytes);
    let mut next = 0;
    if bytes.is_empty() {
        return Err(PhysicsError::BinaryMalformed);
    }
    while r.remaining() != 0 {
        let i = r.u32()? as usize;
        let drift = [read_vec2(&mut r)?, read_vec2(&mut r)?];
        let b = world
            .bodies
            .get_mut(i)
            .ok_or(PhysicsError::BinaryMalformed)?;
        if i < next
            || !b.awake
            || b.sleep_time <= 0.
            || drift == [Vec2::ZERO; 2]
            || !world
                .body_slots
                .get(i)
                .is_some_and(|s| s.is_alive() && s.body_type() == BodyType::Dynamic)
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        b.sleep_drift = drift;
        next = i + 1;
    }
    Ok(())
}

fn encode_substep_h(
    world: &World2dCore<impl WorldPos2>,
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    let default_bits = canon_substep_h(world.prev_substep_h).to_bits();
    let active: Vec<(u32, f32)> = world
        .contacts
        .iter()
        .filter(|c| !c.retired)
        .enumerate()
        .filter_map(|(i, c)| {
            let h = canon_substep_h(c.last_h);
            (h > 0.0 && h.to_bits() != default_bits).then_some((i as u32, h))
        })
        .collect();
    let sleeping: Vec<(u32, f32)> = world
        .sleeping_contacts
        .iter()
        .filter(|c| !c.retired)
        .enumerate()
        .filter_map(|(i, c)| {
            let h = canon_substep_h(c.last_h);
            (h > 0.0 && h.to_bits() != default_bits).then_some((i as u32, h))
        })
        .collect();
    let joints: Vec<(u32, f32)> = world
        .joints
        .iter()
        .enumerate()
        .filter_map(|(i, j)| {
            if !j.alive {
                return None;
            }
            let h = canon_substep_h(j.last_h);
            (h > 0.0 && h.to_bits() != default_bits).then_some((i as u32, h))
        })
        .collect();
    if active.is_empty() && sleeping.is_empty() && joints.is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::new();
    let mut w = BinaryWriter::new(&mut bytes);
    for list in [&active, &sleeping, &joints] {
        write_len(&mut w, list.len())?;
        for &(idx, h) in list {
            w.u32(idx)?;
            w.finite_f32(h)?;
        }
    }
    append_section(out, SUBSTEP_H, 1, &bytes)
}

fn decode_substep_h(
    bytes: &[u8],
    world: &mut World2dCore<impl WorldPos2>,
) -> Result<(), PhysicsError> {
    let default_bits = canon_substep_h(world.prev_substep_h).to_bits();
    let mut r = BinaryReader::new(bytes);
    let mut total = 0usize;

    let read_list =
        |r: &mut BinaryReader<'_>, max: usize| -> Result<Vec<(u32, f32)>, PhysicsError> {
            let n = count(r, max, 8)?;
            let mut out = Vec::new();
            out.try_reserve_exact(n)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            let mut prev: Option<u32> = None;
            for _ in 0..n {
                let idx = r.u32()?;
                let h = canon_substep_h(r.finite_f32()?);
                if prev.is_some_and(|p| idx <= p)
                    || idx as usize >= max
                    || h <= 0.0
                    || h.to_bits() == default_bits
                {
                    return Err(PhysicsError::BinaryMalformed);
                }
                prev = Some(idx);
                out.push((idx, h));
            }
            Ok(out)
        };

    let active = read_list(&mut r, world.contacts.len())?;
    let sleeping = read_list(&mut r, world.sleeping_contacts.len())?;
    let joints = read_list(&mut r, world.joints.len())?;
    finish(&r)?;
    total += active.len() + sleeping.len() + joints.len();
    if total == 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    for (idx, h) in active {
        world.contacts[idx as usize].last_h = h;
    }
    for (idx, h) in sleeping {
        world.sleeping_contacts[idx as usize].last_h = h;
    }
    for (idx, h) in joints {
        let j = &mut world.joints[idx as usize];
        if !j.alive {
            return Err(PhysicsError::InvalidHandle);
        }
        j.last_h = h;
    }
    Ok(())
}

fn write_len(w: &mut BinaryWriter<'_>, len: usize) -> Result<(), PhysicsError> {
    w.u64(u64::try_from(len).map_err(|_| PhysicsError::CapacityExceeded)?)
}
pub(super) fn read_len(r: &mut BinaryReader<'_>, limit: usize) -> Result<usize, PhysicsError> {
    let len = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
    if len > limit {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok(len)
}
pub(super) fn read_bool(r: &mut BinaryReader<'_>) -> Result<bool, PhysicsError> {
    match r.u8()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(PhysicsError::BinaryMalformed),
    }
}
fn write_vec2(w: &mut BinaryWriter<'_>, v: Vec2) -> Result<(), PhysicsError> {
    w.finite_f32(v.x)?;
    w.finite_f32(v.y)
}
fn read_vec2(r: &mut BinaryReader<'_>) -> Result<Vec2, PhysicsError> {
    Ok(Vec2::new(r.finite_f32()?, r.finite_f32()?))
}
fn write_dvec2(w: &mut BinaryWriter<'_>, v: DVec2) -> Result<(), PhysicsError> {
    w.finite_f64(v.x)?;
    w.finite_f64(v.y)
}
fn read_dvec2(r: &mut BinaryReader<'_>) -> Result<DVec2, PhysicsError> {
    Ok(DVec2::new(r.finite_f64()?, r.finite_f64()?))
}
fn write_rot(w: &mut BinaryWriter<'_>, q: Rot2) -> Result<(), PhysicsError> {
    write_vec2(w, Vec2::new(q.cos, q.sin))
}
fn read_rot(r: &mut BinaryReader<'_>) -> Result<Rot2, PhysicsError> {
    let q = Rot2 {
        cos: r.finite_f32()?,
        sin: r.finite_f32()?,
    };
    if !(0.98..=1.02).contains(&(q.cos * q.cos + q.sin * q.sin)) {
        return Err(PhysicsError::InvalidParameter);
    }
    Ok(q)
}
fn write_transform(w: &mut BinaryWriter<'_>, t: Transform2) -> Result<(), PhysicsError> {
    write_vec2(w, t.p)?;
    write_rot(w, t.q)
}
fn read_transform(r: &mut BinaryReader<'_>) -> Result<Transform2, PhysicsError> {
    Ok(Transform2 {
        p: read_vec2(r)?,
        q: read_rot(r)?,
    })
}
fn body_handle(raw: u64) -> BodyId {
    BodyId::from_raw((raw >> 32) as u32, raw as u32)
}
fn shape_handle(raw: u64) -> ShapeId {
    ShapeId::from_raw((raw >> 32) as u32, raw as u32)
}

fn pool(w: &mut BinaryWriter<'_>, p: &baryx_foundation::id::IdPool) -> Result<(), PhysicsError> {
    w.u64(p.epoch())?;
    write_len(w, p.generations().len())?;
    for &g in p.generations() {
        w.u32(g)?;
    }
    Ok(())
}
fn pool_read(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
    kind: BinaryLimitKind,
) -> Result<IdPool, PhysicsError> {
    let epoch = r.u64()?;
    let count = r.budget_records(budget, kind, 4)?;
    let generations = read_pool_generations(r, epoch, count)?;
    IdPool::from_binary(epoch, &generations)
}
fn pool_data(
    r: &mut BinaryReader<'_>,
    kind: BinaryLimitKind,
    limit: usize,
) -> Result<(u64, Vec<u32>), PhysicsError> {
    let epoch = r.u64()?;
    let count = r.limited_records(kind, limit, 4)?;
    let generations = read_pool_generations(r, epoch, count)?;
    Ok((epoch, generations))
}
fn read_pool_generations(
    r: &mut BinaryReader<'_>,
    epoch: u64,
    count: usize,
) -> Result<Vec<u32>, PhysicsError> {
    if count > baryx_core::MAX_DENSE_SLOTS {
        return Err(PhysicsError::CapacityExceeded);
    }
    let mut generations = Vec::new();
    generations
        .try_reserve(count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..count {
        generations.push(r.u32()?);
    }
    // A retired slot consumed all 2^32 generations including its final free.
    let expected = generations
        .iter()
        .try_fold(0u64, |acc, &g| {
            acc.checked_add(if g == 0 { 1u64 << 32 } else { u64::from(g) })
        })
        .ok_or(PhysicsError::InvalidHandle)?;
    if epoch != expected {
        return Err(PhysicsError::InvalidHandle);
    }
    Ok(generations)
}
fn encode_meta(
    w: &World2dCore<impl WorldPos2>,
    out: &mut Vec<u8>,
    origin: Option<DVec2>,
    digest: [u8; 32],
) -> Result<(), PhysicsError> {
    let mut m = Vec::new();
    let mut mw = BinaryWriter::new(&mut m);
    mw.bytes(&digest)?;
    mw.u64(w.step_index)?;
    write_vec2(&mut mw, w.gravity)?;
    let mut config = Vec::new();
    // SIMD selection belongs to the host. Preserve the high cutoff bits separately.
    let high = baryx_core::binary::encode_world_solver_config(
        &mut config,
        SolverConfig {
            simd_mode: SimdMode::Auto,
            ..w.config
        },
    )?;
    mw.u32(config.len() as u32)?;
    mw.bytes(&config)?;
    mw.u64(w.body_ids.live_count() as u64)?;
    mw.u64(w.shape_ids.live_count() as u64)?;
    mw.u64(w.joint_ids.live_count() as u64)?;
    pool(&mut mw, &w.body_ids)?;
    pool(&mut mw, &w.shape_ids)?;
    pool(&mut mw, &w.joint_ids)?;
    mw.u8(origin.is_some() as u8)?;
    if let Some(o) = origin {
        write_dvec2(&mut mw, o)?;
    }
    mw.u32(high)?;
    if w.prev_substep_h > 0.0 {
        mw.finite_f32(w.prev_substep_h)?;
    }
    append_section(out, META, 1, &m)
}
fn section<'a>(
    r: &mut BinaryReader<'a>,
    tag: u32,
    budget: &BinaryBudget,
) -> Result<&'a [u8], PhysicsError> {
    if r.u32()? != tag || r.u16()? != 1 || r.u16()? != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    let len = read_len(r, budget.limits().max_total_bytes)?;
    r.bytes(len)
}
fn any_section<'a>(
    r: &mut BinaryReader<'a>,
    budget: &BinaryBudget,
) -> Result<(u32, &'a [u8]), PhysicsError> {
    let tag = r.u32()?;
    if r.u16()? != 1 || r.u16()? != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    let len = read_len(r, budget.limits().max_total_bytes)?;
    Ok((tag, r.bytes(len)?))
}

struct Staged<Pos: WorldPos2> {
    world: World2dCore<Pos>,
    digest: [u8; 32],
    #[cfg(feature = "f64-world")]
    origin: Option<DVec2>,
    #[cfg(feature = "f64-world")]
    positions: Vec<DVec2>,
    #[cfg(feature = "f64-world")]
    hybrid: outputs::Hybrid,
}
fn decode_into<Pos: WorldPos2>(
    receiver: &World2dCore<Pos>,
    bytes: &[u8],
    limits: BinaryLimits,
    expected: WorldKind,
    registry: &CustomConstraintRegistry2d,
) -> Result<Staged<Pos>, PhysicsError> {
    let _guard = DeterministicFpGuard::enter();
    let mut budget = BinaryBudget::new(limits);
    let frame = decode_frame_with_budget(bytes, expected, &mut budget)?;
    let known_caps = capability::CUSTOM_CONSTRAINTS;
    if (frame.required_capabilities & !known_caps) != 0 {
        return Err(PhysicsError::BinaryCapabilityMissing);
    }
    let mut sections = BinaryReader::new(frame.payload);
    let mut r = BinaryReader::new(section(&mut sections, META, &budget)?);
    let f64_world = expected == WorldKind::World2dF64;
    let digest: [u8; 32] = r
        .bytes(32)?
        .try_into()
        .map_err(|_| PhysicsError::BinaryMalformed)?;
    let tick = r.u64()?;
    let gravity = read_vec2(&mut r)?;
    let config_len = r.u32()? as usize;
    let raw = r.bytes(config_len)?;
    let mut config = baryx_core::binary::decode_solver_config(raw)?;
    let mut canonical = Vec::new();
    baryx_core::binary::encode_solver_config(&mut canonical, config)?;
    if raw != canonical {
        return Err(PhysicsError::BinaryMalformed);
    }
    let body_count = r.limited_len(BinaryLimitKind::Bodies, limits.max_bodies)?;
    let shape_count = r.limited_len(BinaryLimitKind::Shapes, limits.max_shapes)?;
    let joint_count = r.limited_len(BinaryLimitKind::Joints, limits.max_joints)?;
    let body_ids = pool_read(&mut r, &mut budget, BinaryLimitKind::Bodies)?;
    let shape_ids = pool_read(&mut r, &mut budget, BinaryLimitKind::Shapes)?;
    let joint_ids = pool_read(&mut r, &mut budget, BinaryLimitKind::Joints)?;
    let has_origin = read_bool(&mut r)?;
    let origin = if has_origin {
        Some(read_dvec2(&mut r)?)
    } else {
        None
    };
    if config.simd_mode != SimdMode::Auto {
        return Err(PhysicsError::BinaryMalformed);
    }
    config.simd_mode = receiver.config.simd_mode;
    let high = u64::from(r.u32()?);
    config.min_parallel_color_constraints =
        usize::try_from((high << 32) | config.min_parallel_color_constraints as u64)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
    let prev_substep_h = if r.remaining() == 4 {
        let h = r.finite_f32()?;
        if h <= 0.0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        h
    } else {
        0.0
    };
    if tick == u64::MAX || f64_world != has_origin || r.remaining() != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    if body_count != body_ids.live_count()
        || shape_count != shape_ids.live_count()
        || joint_count != joint_ids.live_count()
    {
        return Err(PhysicsError::BinaryMalformed);
    }

    let mut world = World2dCore::<Pos>::from_validated(gravity, config);
    world.step_index = tick;
    world.prev_substep_h = prev_substep_h;
    world.body_ids = body_ids;
    world.shape_ids = shape_ids;
    world.joint_ids = joint_ids;
    let (positions, hybrid) = restore_topology(&mut world, &mut sections, &mut budget, origin)?;
    // V1 carries one world-wide duration by default; optional HST2 overrides per-row durations.
    for c in world
        .contacts
        .iter_mut()
        .chain(&mut world.sleeping_contacts)
    {
        c.last_h = world.prev_substep_h;
    }
    for j in &mut world.joints {
        j.last_h = world.prev_substep_h;
    }
    let mut stage = 0u8; // 0 = before JCP2, 1 = after JCP2, 2 = after CUST, 3 = after HST2, 4 = after SLP2
    while sections.remaining() != 0 {
        let (tag, body) = any_section(&mut sections, &budget)?;
        if tag == additions::TAG && stage < 1 {
            additions::decode(body, &mut world, &budget)?;
            stage = 1;
        } else if tag == CUSTOM && stage < 2 {
            decode_custom(body, &mut world, &mut budget, registry)?;
            stage = 2;
        } else if tag == SUBSTEP_H && stage < 3 {
            decode_substep_h(body, &mut world)?;
            stage = 3;
        } else if tag == SLEEP_DRIFT && stage < 4 {
            decode_sleep_drift(body, &mut world)?;
            stage = 4;
        } else {
            return Err(PhysicsError::BinaryMalformed);
        }
    }
    finish(&sections)?;
    world.friction_combiner = receiver.friction_combiner.clone();
    world.restitution_combiner = receiver.restitution_combiner.clone();
    if frame.required_capabilities != capabilities(&world.custom) {
        return Err(PhysicsError::BinaryCapabilityMissing);
    }
    #[cfg(not(feature = "f64-world"))]
    let _ = (positions, hybrid);
    Ok(Staged {
        world,
        digest,
        #[cfg(feature = "f64-world")]
        origin,
        #[cfg(feature = "f64-world")]
        positions,
        #[cfg(feature = "f64-world")]
        hybrid,
    })
}
fn restore_topology(
    world: &mut World2dCore<impl WorldPos2>,
    sections: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
    origin: Option<DVec2>,
) -> Result<(Vec<DVec2>, outputs::Hybrid), PhysicsError> {
    let f64_world = origin.is_some();
    let positions = bodies::decode(section(sections, BODIES, budget)?, world, budget, f64_world)?;
    shapes::decode(section(sections, SHAPES, budget)?, world, budget)?;
    constraints::decode(section(sections, CONSTRAINTS, budget)?, world, budget)?;
    islands::decode(section(sections, ISLANDS, budget)?, world)?;
    validate::topology(world, origin, &positions)?;
    world.count_parked();
    world.pending_contact_wake = true;
    world.recompute_all_max_extents();
    for i in 0..world.bodies.len() {
        if !world.body_slots.get(i).is_some_and(|s| s.is_alive()) {
            world.bodies.remove(i);
        } else if world.bodies[i].sleep_next != u32::MAX && world.bodies[i].island_root == i as u32
        {
            world.bodies.park(i);
        }
    }
    world.sensor_count = world
        .shapes
        .iter()
        .filter(|s| s.alive && s.is_sensor)
        .count();
    world.one_way_count = world
        .shapes
        .iter()
        .filter(|s| s.alive && s.one_way.is_some())
        .count();
    world.sleeping_bvh_dirty = true;
    // Rebuild sorts active slots. Preserve the submitted order of pending edits.
    let unsorted = (!world.active.is_sorted()).then(|| world.active.clone());
    world.refresh_all_proxies();
    world.commit_query_epoch();
    if let Some(active) = unsorted {
        world.active = active;
        world.awake_bvh_dirty = true;
    }
    let hybrid = outputs::decode(
        section(sections, OUTPUTS, budget)?,
        world,
        f64_world,
        budget,
    )?;
    Ok((positions, hybrid))
}
fn decode_custom(
    bytes: &[u8],
    world: &mut World2dCore<impl WorldPos2>,
    budget: &mut BinaryBudget,
    registry: &CustomConstraintRegistry2d,
) -> Result<(), PhysicsError> {
    let mut r = BinaryReader::new(bytes);
    world.custom = custom::Custom2d::decode_binary(&mut r, budget, registry, world)?;
    world.custom.adopt_handles();
    if !world.custom.has_state() {
        return Err(PhysicsError::BinaryMalformed);
    }
    finish(&r)
}
fn capabilities(custom: &custom::Custom2d) -> u32 {
    let mut caps = 0u32;
    if custom.has_state() {
        caps |= capability::CUSTOM_CONSTRAINTS;
    }
    caps
}
fn encode_all(
    w: &World2dCore<impl WorldPos2>,
    out: &mut Vec<u8>,
    origin: Option<DVec2>,
    #[cfg(feature = "f64-world")] hybrid: Option<&World2dF64>,
    digest: [u8; 32],
    registry: &CustomConstraintRegistry2d,
) -> Result<(), PhysicsError> {
    let mut payload = Vec::new();
    encode_meta(w, &mut payload, origin, digest)?;
    let mut section = Vec::new();
    bodies::encode(w, &mut section, origin.is_some())?;
    append_section(&mut payload, BODIES, 1, &section)?;
    section.clear();
    shapes::encode(w, &mut section)?;
    append_section(&mut payload, SHAPES, 1, &section)?;
    section.clear();
    constraints::encode(w, &mut section)?;
    append_section(&mut payload, CONSTRAINTS, 1, &section)?;
    section.clear();
    islands::encode(w, &mut section)?;
    append_section(&mut payload, ISLANDS, 1, &section)?;
    section.clear();
    outputs::encode(
        w,
        &mut section,
        #[cfg(feature = "f64-world")]
        hybrid,
    )?;
    append_section(&mut payload, OUTPUTS, 1, &section)?;
    additions::encode(w, &mut payload)?;
    if w.custom.has_state() {
        section.clear();
        w.custom
            .encode_binary(&mut BinaryWriter::new(&mut section), registry)?;
        append_section(&mut payload, CUSTOM, 1, &section)?;
    }
    encode_substep_h(w, &mut payload)?;
    encode_sleep_drift(w, &mut payload, &mut section)?;
    encode_frame(
        out,
        if origin.is_some() {
            WorldKind::World2dF64
        } else {
            WorldKind::World2d
        },
        capabilities(&w.custom),
        &payload,
    )
}
impl World2d {
    /// Encodes a deterministic authenticated BARYXWLD v1 frame.
    /// SIMD dispatch is local to the receiving world.
    pub fn encode_binary_state(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
        self.encode_binary_state_with_registry(out, &CustomConstraintRegistry2d::new())
    }
    /// Encodes a deterministic authenticated BARYXWLD v1 frame, serializing any registered
    /// [`UserConstraint2d`] blocks through `registry`.
    pub fn encode_binary_state_with_registry(
        &self,
        out: &mut Vec<u8>,
        registry: &CustomConstraintRegistry2d,
    ) -> Result<(), PhysicsError> {
        encode_all(
            self,
            out,
            None,
            #[cfg(feature = "f64-world")]
            None,
            self.canonical_digest(DigestMode::ExactInternal)?,
            registry,
        )
    }
    /// Decodes a state frame using default defensive limits.
    pub fn decode_binary_state(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_limits(bytes, BinaryLimits::default())
    }
    /// Decodes trusted world data without resource ceilings. Wire and registry checks still apply.
    pub fn decode_binary_state_unchecked(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_limits(bytes, BinaryLimits::unbounded())
    }
    /// Decodes a state frame transactionally.
    pub fn decode_binary_state_with_limits(
        &mut self,
        bytes: &[u8],
        limits: BinaryLimits,
    ) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_registry_and_limits(
            bytes,
            &CustomConstraintRegistry2d::new(),
            limits,
        )
    }
    /// Decodes a state frame transactionally using `registry` for [`UserConstraint2d`] codecs
    /// and default defensive limits.
    pub fn decode_binary_state_with_registry(
        &mut self,
        bytes: &[u8],
        registry: &CustomConstraintRegistry2d,
    ) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_registry_and_limits(bytes, registry, BinaryLimits::default())
    }
    /// Decodes trusted world data without resource ceilings. Wire and registry checks still apply.
    pub fn decode_binary_state_with_registry_unchecked(
        &mut self,
        bytes: &[u8],
        registry: &CustomConstraintRegistry2d,
    ) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_registry_and_limits(
            bytes,
            registry,
            BinaryLimits::unbounded(),
        )
    }
    /// Decodes a state frame transactionally using `registry` for [`UserConstraint2d`] codecs
    /// and explicit defensive `limits`.
    pub fn decode_binary_state_with_registry_and_limits(
        &mut self,
        bytes: &[u8],
        registry: &CustomConstraintRegistry2d,
        limits: BinaryLimits,
    ) -> Result<(), PhysicsError> {
        let staged = decode_into(self, bytes, limits, WorldKind::World2d, registry)?;
        if staged.world.canonical_digest(DigestMode::ExactInternal)? != staged.digest {
            return Err(PhysicsError::BinaryMalformed);
        }
        *self = staged.world;
        Ok(())
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Encodes a deterministic authenticated BARYXWLD v1 frame with the authoritative origin.
    /// SIMD dispatch is local to the receiving world.
    pub fn encode_binary_state(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
        self.encode_binary_state_with_registry(out, &CustomConstraintRegistry2d::new())
    }
    /// Encodes a deterministic authenticated BARYXWLD v1 frame with the authoritative origin,
    /// serializing any registered [`UserConstraint2d`] blocks through `registry`.
    pub fn encode_binary_state_with_registry(
        &self,
        out: &mut Vec<u8>,
        registry: &CustomConstraintRegistry2d,
    ) -> Result<(), PhysicsError> {
        encode_all(
            self,
            out,
            Some(self.origin),
            Some(self),
            self.canonical_digest(DigestMode::ExactInternal)?,
            registry,
        )
    }
    /// Decodes a state frame using default defensive limits.
    pub fn decode_binary_state(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_limits(bytes, BinaryLimits::default())
    }
    /// Decodes trusted world data without resource ceilings. Wire and registry checks still apply.
    pub fn decode_binary_state_unchecked(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_limits(bytes, BinaryLimits::unbounded())
    }
    /// Decodes a state frame transactionally.
    pub fn decode_binary_state_with_limits(
        &mut self,
        bytes: &[u8],
        limits: BinaryLimits,
    ) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_registry_and_limits(
            bytes,
            &CustomConstraintRegistry2d::new(),
            limits,
        )
    }
    /// Decodes a state frame transactionally using `registry` for [`UserConstraint2d`] codecs
    /// and default defensive limits.
    pub fn decode_binary_state_with_registry(
        &mut self,
        bytes: &[u8],
        registry: &CustomConstraintRegistry2d,
    ) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_registry_and_limits(bytes, registry, BinaryLimits::default())
    }
    /// Decodes trusted world data without resource ceilings. Wire and registry checks still apply.
    pub fn decode_binary_state_with_registry_unchecked(
        &mut self,
        bytes: &[u8],
        registry: &CustomConstraintRegistry2d,
    ) -> Result<(), PhysicsError> {
        self.decode_binary_state_with_registry_and_limits(
            bytes,
            registry,
            BinaryLimits::unbounded(),
        )
    }
    /// Decodes a state frame transactionally using `registry` for [`UserConstraint2d`] codecs
    /// and explicit defensive `limits`.
    pub fn decode_binary_state_with_registry_and_limits(
        &mut self,
        bytes: &[u8],
        registry: &CustomConstraintRegistry2d,
        limits: BinaryLimits,
    ) -> Result<(), PhysicsError> {
        let decoded = decode_into(self, bytes, limits, WorldKind::World2dF64, registry)?;
        let origin = decoded.origin.ok_or(PhysicsError::BinaryMalformed)?;
        let mut staged = Self {
            origin,
            moves: decoded.hybrid.moves,
            ..decoded.world
        };
        for (i, p) in decoded.positions.into_iter().enumerate() {
            let mut previous = decoded.hybrid.previous.get(i).copied().unwrap_or(p);
            if previous == DVec2::ZERO
                && staged
                    .body_slots
                    .get(i)
                    .is_some_and(|s| s.body_type() == BodyType::Static)
                && staged.bodies[i].prev_transform.p == staged.bodies[i].transform.p
            {
                previous = p;
            }
            staged.bodies.history_mut(i).copy_from_slice(&[p, previous]);
        }
        if staged.canonical_digest(DigestMode::ExactInternal)? != decoded.digest {
            return Err(PhysicsError::BinaryMalformed);
        }
        *self = staged;
        Ok(())
    }
}

#[cfg(test)]
mod flat_v1_tests {
    use super::*;
    use crate::joint::JointSpring2d;
    use baryx_core::CoefficientCombineRule;

    #[test]
    fn pending_sleepers_are_explicit_and_checked() {
        let mut w = World2d::new();
        let sleeping = w
            .create_body(BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::Y * 2.3)
            })
            .unwrap();
        let awake = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
        let fixed = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let digest = w.canonical_digest(DigestMode::ExactInternal).unwrap();
        w.unstepped_start_asleep.clear();
        assert_ne!(
            digest,
            w.canonical_digest(DigestMode::ExactInternal).unwrap()
        );
        for list in [
            alloc::vec![sleeping.index, sleeping.index],
            alloc::vec![awake.index],
            alloc::vec![fixed.index],
            alloc::vec![u32::MAX],
        ] {
            w.unstepped_start_asleep = list;
            let mut bytes = Vec::new();
            bodies::encode(&w, &mut bytes, false).unwrap();
            let mut dst = World2d::new();
            dst.body_ids = w.body_ids.clone();
            assert_eq!(
                bodies::decode(
                    &bytes,
                    &mut dst,
                    &BinaryBudget::new(BinaryLimits::default()),
                    false
                ),
                Err(PhysicsError::BinaryMalformed)
            );
        }
    }

    #[test]
    fn disabled_motor_caches_are_invalid_on_the_wire() {
        for case in 0..4 {
            let mut w = World2d::new();
            let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
            let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
            let desc = match case {
                0 => JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO),
                1 => JointDesc2d::prismatic(a, b, Vec2::ZERO, Vec2::ZERO, Vec2::X),
                _ => JointDesc2d {
                    kind: JointKind2d::Motor {
                        linear_offset: Vec2::ZERO,
                        angular_offset: 0.,
                        max_force: 0.,
                        max_torque: 0.,
                        correction_factor: 0.4,
                    },
                    ..JointDesc2d::weld(a, b, Vec2::ZERO, Vec2::ZERO)
                },
            };
            w.create_joint(desc).unwrap();
            match case {
                0 | 1 => w.joints[0].motor_impulse = 0.72,
                2 => w.joints[0].linear_impulse.y = 0.31,
                _ => w.joints[0].angular_impulse = 0.93,
            }
            let mut bytes = Vec::new();
            constraints::encode(&w, &mut bytes).unwrap();
            let mut dst = World2d::new();
            dst.joint_ids = w.joint_ids.clone();
            assert_eq!(
                constraints::decode(
                    &bytes,
                    &mut dst,
                    &BinaryBudget::new(BinaryLimits::default())
                ),
                Err(PhysicsError::BinaryMalformed)
            );
        }
    }

    fn extract_section(frame_bytes: &[u8], target_tag: u32) -> Option<&[u8]> {
        let mut budget = BinaryBudget::new(BinaryLimits::default());
        let frame = decode_frame_with_budget(frame_bytes, WorldKind::World2d, &mut budget).ok()?;
        let mut r = BinaryReader::new(frame.payload);
        while r.remaining() > 0 {
            let (tag, body) = any_section(&mut r, &budget).ok()?;
            if tag == target_tag {
                return Some(body);
            }
        }
        None
    }

    fn circle_shape(radius: f32) -> ShapeDesc2d {
        ShapeDesc2d::new(Shape2d::Circle(
            baryx_geom2d::Circle2d::try_new(radius).unwrap(),
        ))
    }

    #[test]
    fn shape_combine_rules_and_joint_springs_live_flat_in_v1_sections() {
        let mut w_default = World2d::new();
        let a0 = w_default
            .create_body(BodyDesc2d::dynamic_at(Vec2::ZERO))
            .unwrap();
        let b0 = w_default
            .create_body(BodyDesc2d::dynamic_at(Vec2::X))
            .unwrap();
        w_default.attach_shape(a0, circle_shape(0.5)).unwrap();
        w_default
            .create_joint(JointDesc2d::revolute(a0, b0, Vec2::ZERO, Vec2::ZERO))
            .unwrap();
        let mut bytes_default = Vec::new();
        w_default.encode_binary_state(&mut bytes_default).unwrap();

        let mut w_custom = World2d::new();
        let a1 = w_custom
            .create_body(BodyDesc2d::dynamic_at(Vec2::ZERO))
            .unwrap();
        let b1 = w_custom
            .create_body(BodyDesc2d::dynamic_at(Vec2::X))
            .unwrap();
        let s1 = w_custom.attach_shape(a1, circle_shape(0.5)).unwrap();
        w_custom
            .set_shape_combine_rules(s1, CoefficientCombineRule::Max, CoefficientCombineRule::Min)
            .unwrap();
        let j1 = w_custom
            .create_joint(JointDesc2d::revolute(a1, b1, Vec2::ZERO, Vec2::ZERO))
            .unwrap();
        let mut bytes_rules = Vec::new();
        w_custom.encode_binary_state(&mut bytes_rules).unwrap();

        // Non-default combine rules take identical flat v1 wire length with no trailing section.
        assert_eq!(bytes_default.len(), bytes_rules.len());
        assert!(extract_section(&bytes_rules, CUSTOM).is_none());
        assert!(extract_section(&bytes_rules, u32::from_le_bytes(*b"V04A")).is_none());

        w_custom
            .set_joint_spring(
                j1,
                Some(JointSpring2d::new(5.0, 0.7, 0.25).with_max_effort(12.0)),
            )
            .unwrap();
        w_custom.step_default(1.0 / 60.0).unwrap();
        let mut bytes_spring = Vec::new();
        w_custom.encode_binary_state(&mut bytes_spring).unwrap();
        assert!(extract_section(&bytes_spring, CUSTOM).is_none());
        assert!(extract_section(&bytes_spring, u32::from_le_bytes(*b"V04A")).is_none());

        let mut restored = World2d::new();
        restored.decode_binary_state(&bytes_spring).unwrap();
        assert_eq!(
            w_custom
                .canonical_digest(DigestMode::ExactInternal)
                .unwrap(),
            restored
                .canonical_digest(DigestMode::ExactInternal)
                .unwrap()
        );
        assert_eq!(
            restored.shape_combine_rules(s1),
            Some((CoefficientCombineRule::Max, CoefficientCombineRule::Min))
        );
        assert_eq!(
            restored.joint_spring(j1),
            Some(JointSpring2d::new(5.0, 0.7, 0.25).with_max_effort(12.0))
        );
    }

    #[test]
    fn shape_decode_rejects_invalid_combine_rule_tags() {
        let mut w = World2d::new();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        w.attach_shape(b, circle_shape(0.5)).unwrap();
        let mut encoded = Vec::new();
        shapes::encode(&w, &mut encoded).unwrap();

        // Overwrite `friction_combine_rule` (located 18 bytes before end of a single shape record:
        // fric_rule(1) + rest_rule(1) + filter(8) + is_sensor(1) + hit(1) + user_data(8) = 20).
        let fric_offset = encoded.len() - 20;
        assert_eq!(
            encoded[fric_offset],
            CoefficientCombineRule::DEFAULT_FRICTION as u8
        );
        let mut bad_fric = encoded.clone();
        bad_fric[fric_offset] = 99;
        let mut dst = World2d::new();
        dst.shape_ids = w.shape_ids.clone();
        assert_eq!(
            shapes::decode(
                &bad_fric,
                &mut dst,
                &mut BinaryBudget::new(BinaryLimits::default()),
            ),
            Err(PhysicsError::BinaryMalformed)
        );

        let mut bad_rest = encoded;
        bad_rest[fric_offset + 1] = 255;
        let mut dst2 = World2d::new();
        dst2.shape_ids = w.shape_ids.clone();
        assert_eq!(
            shapes::decode(
                &bad_rest,
                &mut dst2,
                &mut BinaryBudget::new(BinaryLimits::default()),
            ),
            Err(PhysicsError::BinaryMalformed)
        );
    }

    #[test]
    fn joint_decode_validates_spring_bounds_kind_and_zero_impulse_when_none() {
        let mut w = World2d::new();
        let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
        w.create_joint(JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO))
            .unwrap();
        let mut encoded = Vec::new();
        constraints::encode(&w, &mut encoded).unwrap();

        // Layout after the single joint record: 6 trailing length words (6 * 8 = 48 bytes).
        // Right before those 48 bytes is `spring_impulse` (4 bytes) preceded by `has_spring` (1 byte).
        let impulse_offset = encoded.len() - 48 - 4;
        assert_eq!(encoded[impulse_offset - 1], 0);
        let mut bad_impulse = encoded.clone();
        bad_impulse[impulse_offset..impulse_offset + 4].copy_from_slice(&1.5f32.to_le_bytes());
        let mut dst = World2d::new();
        dst.joint_ids = w.joint_ids.clone();
        assert_eq!(
            constraints::decode(
                &bad_impulse,
                &mut dst,
                &BinaryBudget::new(BinaryLimits::default()),
            ),
            Err(PhysicsError::BinaryMalformed)
        );

        // Spring on unsupported joint kind (Weld) must be rejected.
        let mut w_weld = World2d::new();
        let wa = w_weld
            .create_body(BodyDesc2d::dynamic_at(Vec2::ZERO))
            .unwrap();
        let wb = w_weld.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
        w_weld
            .create_joint(JointDesc2d::weld(wa, wb, Vec2::ZERO, Vec2::ZERO))
            .unwrap();
        w_weld.joints[0].spring = Some(JointSpring2d::new(4.0, 0.5, 0.0));
        let mut weld_encoded = Vec::new();
        constraints::encode(&w_weld, &mut weld_encoded).unwrap();
        let mut dst_weld = World2d::new();
        dst_weld.joint_ids = w_weld.joint_ids.clone();
        assert_eq!(
            constraints::decode(
                &weld_encoded,
                &mut dst_weld,
                &BinaryBudget::new(BinaryLimits::default()),
            ),
            Err(PhysicsError::InvalidParameter)
        );

        // Negative distance spring target must be rejected.
        let mut w_dist = World2d::new();
        let da = w_dist
            .create_body(BodyDesc2d::dynamic_at(Vec2::ZERO))
            .unwrap();
        let db = w_dist.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
        w_dist
            .create_joint(JointDesc2d::distance(da, db, Vec2::ZERO, Vec2::ZERO, 1.0))
            .unwrap();
        w_dist.joints[0].spring = Some(JointSpring2d::new(4.0, 0.5, -1.0));
        let mut dist_encoded = Vec::new();
        constraints::encode(&w_dist, &mut dist_encoded).unwrap();
        let mut dst_dist = World2d::new();
        dst_dist.joint_ids = w_dist.joint_ids.clone();
        assert_eq!(
            constraints::decode(
                &dist_encoded,
                &mut dst_dist,
                &BinaryBudget::new(BinaryLimits::default()),
            ),
            Err(PhysicsError::InvalidParameter)
        );
    }

    #[test]
    fn decode_rejects_redundant_empty_cust_and_legacy_v04a_sections() {
        let w = World2d::new();
        let mut frame_bytes = Vec::new();
        w.encode_binary_state(&mut frame_bytes).unwrap();
        let mut budget = BinaryBudget::new(BinaryLimits::default());
        let frame =
            decode_frame_with_budget(&frame_bytes, WorldKind::World2d, &mut budget).unwrap();

        // Empty CUST section (`next = 0, blocks = 0`) is non-canonical and must be rejected.
        let mut empty_cust_body = Vec::new();
        {
            let mut bw = BinaryWriter::new(&mut empty_cust_body);
            bw.u64(0).unwrap();
            bw.u64(0).unwrap();
        }
        let mut payload_cust = frame.payload.to_vec();
        append_section(&mut payload_cust, CUSTOM, 1, &empty_cust_body).unwrap();
        let mut bad_cust_frame = Vec::new();
        encode_frame(&mut bad_cust_frame, WorldKind::World2d, 0, &payload_cust).unwrap();
        let mut dst = World2d::new();
        assert_eq!(
            dst.decode_binary_state(&bad_cust_frame),
            Err(PhysicsError::BinaryMalformed)
        );

        // Legacy V04A section tag must be rejected outright.
        let mut payload_v04a = frame.payload.to_vec();
        append_section(&mut payload_v04a, u32::from_le_bytes(*b"V04A"), 1, &[0]).unwrap();
        let mut bad_v04a_frame = Vec::new();
        encode_frame(&mut bad_v04a_frame, WorldKind::World2d, 0, &payload_v04a).unwrap();
        assert_eq!(
            dst.decode_binary_state(&bad_v04a_frame),
            Err(PhysicsError::BinaryMalformed)
        );
    }
}
