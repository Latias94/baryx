//! Optional solver settings and reported contact loads in base-record order.
use super::*;

pub(super) const TAG: u32 = u32::from_le_bytes(*b"SOL3");

pub(super) fn encode<P: WorldPos3>(s: &State<P>, payload: &mut Vec<u8>) -> Res {
    let sleeping = s.sets.sleeping_directory().iter().flatten();
    let bodies = s
        .cold
        .static_set
        .sims
        .iter()
        .chain(&s.cold.disabled_set.sims)
        .chain(s.awake_rows().map(|i| &s.sets.awake_set.sims[i]))
        .chain(sleeping.clone().flat_map(|slab| &slab.bodies));
    let joints = s
        .links
        .iter()
        .chain(sleeping.clone().flat_map(|slab| &slab.joints));
    let contacts = ::core::iter::once(&s.contacts).chain(sleeping.map(|slab| &slab.contacts));
    let bodies = bodies
        .enumerate()
        .filter(|(_, b)| b.motion != MotionLimits::default());
    let joints = joints
        .enumerate()
        .filter(|(_, j)| j.desc.break_impulse.is_some() || j.desc.limit_spring.is_some());
    let warm = contacts
        .clone()
        .flat_map(|c| c.live_pairs().flat_map(|p| c.warm(p)))
        .enumerate()
        .filter(|(_, w)| w.has_bounce_report());
    let counts = [
        bodies.clone().count(),
        joints.clone().count(),
        warm.clone().count(),
    ];
    let surfaces = contacts
        .flat_map(|c| c.live_pairs().flat_map(|p| c.warm(p)))
        .enumerate()
        .filter(|(_, w)| w.has_surface_ids());
    let surface_count = surfaces.clone().count();
    if counts == [0; 3] && surface_count == 0 {
        return Ok(());
    }
    let mut bytes = Vec::new();
    let w = &mut BinaryWriter::new(&mut bytes);
    w.u8(u8::from(surface_count != 0))?;
    for n in counts {
        w.u64(n as u64)?;
    }
    for (i, b) in bodies {
        w.u64(i as u64)?;
        w.u8(b.motion.gyro as u8 | (u8::from(b.motion.enhanced_edges) << 1))?;
        f32w(w, b.motion.linear)?;
        f32w(w, b.motion.angular)?;
    }
    for (i, j) in joints {
        w.u64(i as u64)?;
        f32w(w, j.desc.break_impulse.unwrap_or(0.))?;
        w.u8(j.desc.limit_spring.is_some() as u8)?;
        if let Some(spring) = j.desc.limit_spring {
            f32w(w, spring.hertz)?;
            f32w(w, spring.damping_ratio)?;
        }
    }
    for (i, warm) in warm {
        w.u64(i as u64)?;
        for n in warm.reported {
            f32w(w, n)?;
        }
    }
    // Optional sparse tail in the same flat awake/sleeping order as bounce reports.
    if surface_count != 0 {
        w.u64(surface_count as u64)?;
        for (index, patch) in surfaces {
            w.u64(index as u64)?;
            w.u16(patch.material_a)?;
            w.u16(patch.material_b)?;
            for i in 0..patch.count {
                w.u32(patch.subshape_a[i])?;
                w.u32(patch.subshape_b[i])?;
            }
        }
    }
    append_section(payload, TAG, 1, &bytes)
}

fn next_offset(r: &mut BinaryReader<'_>, previous: &mut usize) -> Res<usize> {
    let index = usize::try_from(r.u64()?).map_err(|_| PhysicsError::BinaryMalformed)?;
    let distance = index
        .checked_sub(*previous)
        .ok_or(PhysicsError::BinaryMalformed)?;
    *previous = index.checked_add(1).ok_or(PhysicsError::BinaryMalformed)?;
    Ok(distance)
}

pub(super) fn decode<P: WorldPos3>(bytes: &[u8], s: &mut State<P>) -> Res {
    let r = &mut BinaryReader::new(bytes);
    let has_surfaces = flag(r)?;
    let counts = [r.u64()?, r.u64()?, r.u64()?];
    check(counts != [0; 3] || has_surfaces)?;
    let static_set = Arc::make_mut(&mut s.cold.static_set);
    let disabled_set = Arc::make_mut(&mut s.cold.disabled_set);
    // Take the directory to borrow awake and sleeping storage independently.
    let mut sleepers = ::core::mem::take(s.sets.sleeping_directory_mut());
    let awake = &mut s.sets.awake_set.sims;
    let result = (|| {
        let sleep = Arc::make_mut(&mut sleepers);
        let mut bodies = static_set
            .sims
            .iter_mut()
            .chain(&mut disabled_set.sims)
            .chain(awake)
            .chain(
                sleep
                    .iter_mut()
                    .flatten()
                    .flat_map(|slab| &mut Arc::make_mut(slab).bodies),
            );
        let mut previous = 0;
        for _ in 0..counts[0] {
            let b = bodies
                .nth(next_offset(r, &mut previous)?)
                .ok_or(PhysicsError::BinaryMalformed)?;
            let flags = r.u8()?;
            check(flags <= 3)?;
            b.motion = MotionLimits {
                gyro: flags & 1 != 0,
                enhanced_edges: flags & 2 != 0,
                linear: f32r(r)?,
                angular: f32r(r)?,
            };
            check(
                b.motion.linear >= 0.
                    && b.motion.angular >= 0.
                    && b.motion != MotionLimits::default(),
            )?;
        }
        let mut joints = s.links.iter_mut().chain(
            sleep
                .iter_mut()
                .flatten()
                .flat_map(|slab| &mut Arc::make_mut(slab).joints),
        );
        previous = 0;
        for _ in 0..counts[1] {
            let joint = joints
                .nth(next_offset(r, &mut previous)?)
                .ok_or(PhysicsError::BinaryMalformed)?;
            let threshold = f32r(r)?;
            check(threshold >= 0.)?;
            joint.desc.break_impulse = (threshold > 0.).then_some(threshold);
            if flag(r)? {
                let spring = LimitSpring3d::new(f32r(r)?, f32r(r)?);
                spring.validate()?;
                joint.desc.limit_spring = Some(spring);
            }
            check(joint.desc.break_impulse.is_some() || joint.desc.limit_spring.is_some())?;
        }
        let mut reports = 0;
        let mut next = (counts[2] > 0).then(|| r.u64()).transpose()?;
        let mut index = 0;
        let contacts = ::core::iter::once(&mut s.contacts).chain(
            sleep
                .iter_mut()
                .flatten()
                .map(|slab| &mut Arc::make_mut(slab).contacts),
        );
        for contacts in contacts {
            for pair in 0..contacts.pairs.len() {
                for warm in contacts.warm_mut(pair) {
                    if next == Some(index) {
                        for n in &mut warm.reported {
                            *n = f32r(r)?;
                            check(*n >= 0.)?;
                        }
                        check(warm.reported != warm.lambda)?;
                        warm.bounced = true;
                        reports += 1;
                        next = (reports < counts[2]).then(|| r.u64()).transpose()?;
                        check(next.is_none_or(|n| n > index))?;
                    }
                    index += 1;
                }
            }
        }
        check(next.is_none())?;
        if !has_surfaces {
            return check(r.remaining() == 0);
        }
        let mut remaining = r.u64()?;
        check(remaining > 0)?;
        let mut next = r.u64()?;
        let mut index = 0;
        for c in ::core::iter::once(&mut s.contacts).chain(
            sleep
                .iter_mut()
                .flatten()
                .map(|slab| &mut Arc::make_mut(slab).contacts),
        ) {
            for pair in 0..c.pairs.len() {
                for patch in c.warm_mut(pair) {
                    if index == next {
                        patch.material_a = r.u16()?;
                        patch.material_b = r.u16()?;
                        for i in 0..patch.count {
                            patch.subshape_a[i] = r.u32()?;
                            patch.subshape_b[i] = r.u32()?;
                        }
                        check(patch.has_surface_ids())?;
                        remaining -= 1;
                        if remaining == 0 {
                            return check(r.remaining() == 0);
                        }
                        next = r.u64()?;
                        check(next > index)?;
                    }
                    index += 1;
                }
            }
        }
        Err(PhysicsError::BinaryMalformed)
    })();
    *s.sets.sleeping_directory_mut() = sleepers;
    result
}
