use super::*;
fn encode_body_sim<P: WorldPos3>(
    w: &mut BinaryWriter<'_>,
    b: &BodySim3d<P>,
) -> Result<(), PhysicsError> {
    idw(w, b.id.raw())?;
    posw(w, b.position)?;
    qw(w, b.rotation)?;
    v3w(w, b.center)?;
    f32w(w, b.inv_mass)?;
    sw(w, b.inertia)?;
    w.u8(b.head.is_some() as u8)?;
    if let Some(x) = b.head {
        idw(w, x.raw())?;
    }
    v3w(w, b.force)?;
    v3w(w, b.torque)?;
    w.u8(b.target.is_some() as u8)?;
    if let Some((p, q)) = b.target {
        posw(w, p)?;
        qw(w, q)?;
    }
    for x in [
        b.linear_damping,
        b.angular_damping,
        b.gravity_scale,
        b.sleep,
    ] {
        f32w(w, x)?;
    }
    w.u32(b.steps)?;
    w.u32(b.iters)
}
fn decode_body_sim<P: WorldPos3>(r: &mut BinaryReader<'_>) -> Result<BodySim3d<P>, PhysicsError> {
    let id = body(r)?;
    let position = posr(r)?;
    let rotation = qr(r)?;
    let center = v3r(r)?;
    let inv_mass = f32r(r)?;
    let inertia = sr(r)?;
    let head = flag(r)?.then(|| shape_id(r)).transpose()?;
    let force = v3r(r)?;
    let torque = v3r(r)?;
    let target = if flag(r)? {
        Some((posr(r)?, qr(r)?))
    } else {
        None
    };
    Ok(BodySim3d {
        id,
        position,
        rotation,
        center,
        inv_mass,
        inertia,
        head,
        force,
        torque,
        target,
        linear_damping: f32r(r)?,
        angular_damping: f32r(r)?,
        gravity_scale: f32r(r)?,
        sleep: f32r(r)?,
        sleep_drift: Default::default(),
        steps: r.u32()?,
        iters: r.u32()?,
        motion: MotionLimits::default(),
    })
}
fn encode_body_state(w: &mut BinaryWriter<'_>, s: &BodyState3d) -> Result<(), PhysicsError> {
    v3w(w, s.lin_vel)?;
    v3w(w, s.ang_vel)
}
fn decode_body_state(r: &mut BinaryReader<'_>) -> Res<BodyState3d> {
    Ok(BodyState3d {
        lin_vel: v3r(r)?,
        ang_vel: v3r(r)?,
        ..Default::default()
    })
}
fn encode_set<P: WorldPos3>(
    w: &mut BinaryWriter<'_>,
    set: &DenseBodySet<BodySim3d<P>>,
) -> Result<(), PhysicsError> {
    w.u64(set.body_indices.len() as u64)?;
    for (&i, b) in set.body_indices.iter().zip(&set.sims) {
        w.u32(i)?;
        encode_body_sim(w, b)?;
    }
    Ok(())
}
pub(super) fn encode_sets<P: WorldPos3>(
    w: &mut BinaryWriter<'_>,
    s: &State<P>,
) -> Result<(), PhysicsError> {
    encode_set(w, &s.cold.static_set)?;
    encode_set(w, &s.cold.disabled_set)?;
    w.u64(s.sets.awake_set.body_indices.len() as u64)?;
    for i in 0..s.sets.awake_set.body_indices.len() {
        w.u32(s.sets.awake_set.body_indices[i])?;
        encode_body_sim(w, &s.sets.awake_set.sims[i])?;
        encode_body_state(w, &s.sets.awake_set.states[i])?;
    }
    let dir = s.sets.sleeping_directory();
    w.u64(dir.len() as u64)?;
    for slab in dir.iter() {
        w.u8(slab.is_some() as u8)?;
        if let Some(x) = slab {
            w.u64(x.bodies.len() as u64)?;
            for b in &x.bodies {
                encode_body_sim(w, b)?;
            }
            encode_contacts(w, &x.contacts)?;
            w.u64(x.joints.len() as u64)?;
            for j in &x.joints {
                encode_link(w, j)?;
            }
        }
    }
    Ok(())
}
fn decode_set<P: WorldPos3>(
    r: &mut BinaryReader<'_>,
    used_bodies: &mut usize,
    limit: usize,
) -> Result<DenseBodySet<BodySim3d<P>>, PhysicsError> {
    let n = cumulative_records(r, used_bodies, limit, BinaryLimitKind::Bodies, 138)?;
    let mut out = DenseBodySet::default();
    out.body_indices
        .try_reserve(n)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    out.sims
        .try_reserve(n)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..n {
        out.body_indices.push(r.u32()?);
        out.sims.push(decode_body_sim(r)?);
    }
    Ok(out)
}
type DecodedSets<P> = (
    DenseBodySet<BodySim3d<P>>,
    DenseBodySet<BodySim3d<P>>,
    AwakeBodySet<BodySim3d<P>, BodyState3d>,
    BinarySleepDirectory<P>,
);
pub(super) fn decode_sets<P: WorldPos3>(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
    decoded_joints: &mut usize,
    decoded_contacts: &mut usize,
) -> Res<DecodedSets<P>> {
    let l = budget.limits();
    let mut set_bodies = 0usize;
    let st = decode_set(r, &mut set_bodies, l.max_bodies)?;
    let dis = decode_set(r, &mut set_bodies, l.max_bodies)?;
    let n = cumulative_records(
        r,
        &mut set_bodies,
        l.max_bodies,
        BinaryLimitKind::Bodies,
        138,
    )?;
    let mut awake = AwakeBodySet::default();
    awake
        .body_indices
        .try_reserve(n)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    awake
        .sims
        .try_reserve(n)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    awake
        .states
        .try_reserve(n)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..n {
        awake.body_indices.push(r.u32()?);
        awake.sims.push(decode_body_sim(r)?);
        awake.states.push(decode_body_state(r)?);
    }
    let n = r.limited_records(BinaryLimitKind::Bodies, l.max_bodies, 1)?;
    let mut dir = vec_reserve(n)?;
    for _ in 0..n {
        if !flag(r)? {
            dir.push(None);
            continue;
        }
        let nb = cumulative_records(
            r,
            &mut set_bodies,
            l.max_bodies,
            BinaryLimitKind::Bodies,
            138,
        )?;
        let mut b = vec_reserve(nb)?;
        for _ in 0..nb {
            b.push(decode_body_sim(r)?);
        }
        let c = decode_contacts(r, budget, decoded_contacts)?;
        let nj = cumulative_records(
            r,
            decoded_joints,
            l.max_joints,
            BinaryLimitKind::Joints,
            155,
        )?;
        let mut j = vec_reserve(nj)?;
        for _ in 0..nj {
            j.push(decode_link(r)?);
        }
        dir.push(Some(Arc::new(SleepingIslandSlab3d {
            bodies: b,
            contacts: c,
            joints: j,
        })));
    }
    Ok((st, dis, awake, Arc::new(dir)))
}
