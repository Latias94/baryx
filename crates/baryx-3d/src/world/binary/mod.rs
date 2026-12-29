//! Transactional BARYXWLD v1 state framing for 3D worlds.
use super::*;
use alloc::{sync::Arc, vec::Vec};
use baryx_foundation::{
    binary::{
        BinaryBudget, BinaryLimits, BinaryReader, BinaryWriter, WorldKind, append_section,
        charge_limit, check_limit, decode_frame_with_budget, encode_frame,
    },
    error::{BinaryLimitKind, PhysicsError},
    fp_guard::DeterministicFpGuard,
    math::{DVec3, SymMat3},
};

const META: u32 = 0x4154_454d;
mod outputs;
const OUTPUTS: u32 = u32::from_le_bytes(*b"OUTP");
const SHAPETABLE: u32 = u32::from_le_bytes(*b"SHAP");
const STATE: u32 = u32::from_le_bytes(*b"STAT");
#[inline]
const fn world_kind<P: WorldPos3>() -> WorldKind {
    if P::DOUBLE {
        WorldKind::World3dF64
    } else {
        WorldKind::World3d
    }
}
type BinarySleepDirectory<P> = Arc<Vec<Option<Arc<SleepingIslandSlab3d<P>>>>>;

pub(super) fn flag(r: &mut BinaryReader<'_>) -> Res<bool> {
    match r.u8()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(PhysicsError::BinaryMalformed),
    }
}
pub(super) fn count(r: &mut BinaryReader<'_>, limit: usize) -> Result<usize, PhysicsError> {
    let n = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
    if n > limit || n > r.remaining() {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok(n)
}
// Bound reservations by the minimum encoded record width, even when a
// caller supplies unusually permissive limits for large assets.
pub(super) fn records(r: &mut BinaryReader<'_>, limit: usize, width: usize) -> Res<usize> {
    let n = count(r, limit)?;
    if n > r.remaining() / width {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(n)
}
pub(super) fn vec_reserve<T>(n: usize) -> Result<Vec<T>, PhysicsError> {
    let mut v = Vec::new();
    v.try_reserve(n)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    Ok(v)
}
pub(super) fn pool(w: &mut BinaryWriter<'_>, p: &IdPool) -> Result<(), PhysicsError> {
    w.u64(p.epoch())?;
    w.u64(p.generations().len() as u64)?;
    for &g in p.generations() {
        w.u32(g)?;
    }
    Ok(())
}
pub(super) fn cumulative_records(
    r: &mut BinaryReader<'_>,
    used: &mut usize,
    limit: usize,
    kind: BinaryLimitKind,
    width: usize,
) -> Res<usize> {
    let wire = r.u64()?;
    let n = usize::try_from(wire).unwrap_or(usize::MAX);
    charge_limit(used, n, limit, kind)?;
    let n = usize::try_from(wire).map_err(|_| PhysicsError::CapacityExceeded)?;
    if n > r.remaining() / width {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(n)
}
pub(super) fn pool_read(
    r: &mut BinaryReader<'_>,
    kind: BinaryLimitKind,
    limit: usize,
) -> Result<IdPool, PhysicsError> {
    let epoch = r.u64()?;
    let n = r.limited_records(kind, limit, 4)?;
    pool_read_body(r, epoch, n)
}
pub(super) fn pool_read_budget(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
    kind: BinaryLimitKind,
) -> Result<IdPool, PhysicsError> {
    let epoch = r.u64()?;
    let n = r.budget_records(budget, kind, 4)?;
    pool_read_body(r, epoch, n)
}
pub(super) fn pool_read_cumulative(
    r: &mut BinaryReader<'_>,
    used: &mut usize,
    limit: usize,
    kind: BinaryLimitKind,
) -> Result<IdPool, PhysicsError> {
    let epoch = r.u64()?;
    let n = cumulative_records(r, used, limit, kind, 4)?;
    pool_read_body(r, epoch, n)
}
fn pool_read_body(r: &mut BinaryReader<'_>, epoch: u64, n: usize) -> Result<IdPool, PhysicsError> {
    let mut g = vec_reserve(n)?;
    for _ in 0..n {
        g.push(r.u32()?);
    }
    // Each allocation/free advances one generation and the branch epoch.
    // A retired slot consumed all 2^32 generations.
    let expected = g
        .iter()
        .try_fold(0u64, |acc, &v| {
            acc.checked_add(if v == 0 { 1u64 << 32 } else { u64::from(v) })
        })
        .ok_or(BAD)?;
    check(epoch == expected)?;
    IdPool::from_binary(epoch, &g)
}
fn idw(w: &mut BinaryWriter<'_>, id: u64) -> Result<(), PhysicsError> {
    w.u64(id)
}
fn idr(r: &mut BinaryReader<'_>) -> Result<u64, PhysicsError> {
    r.u64()
}
pub(super) fn body(r: &mut BinaryReader<'_>) -> Result<BodyId, PhysicsError> {
    let x = idr(r)?;
    Ok(BodyId::from_raw((x >> 32) as u32, x as u32))
}
pub(super) fn shape_id(r: &mut BinaryReader<'_>) -> Result<ShapeId, PhysicsError> {
    let x = idr(r)?;
    Ok(ShapeId::from_raw((x >> 32) as u32, x as u32))
}
fn joint_id(r: &mut BinaryReader<'_>) -> Result<JointId, PhysicsError> {
    let x = idr(r)?;
    Ok(JointId::from_raw((x >> 32) as u32, x as u32))
}
fn f32w(w: &mut BinaryWriter<'_>, x: f32) -> Result<(), PhysicsError> {
    w.finite_f32(x)
}
fn f32r(r: &mut BinaryReader<'_>) -> Result<f32, PhysicsError> {
    r.finite_f32()
}
pub(super) fn v3w(w: &mut BinaryWriter<'_>, v: Vec3) -> Result<(), PhysicsError> {
    f32w(w, v.x)?;
    f32w(w, v.y)?;
    f32w(w, v.z)
}
pub(super) fn v3r(r: &mut BinaryReader<'_>) -> Result<Vec3, PhysicsError> {
    Ok(Vec3::new(f32r(r)?, f32r(r)?, f32r(r)?))
}
fn d3w(w: &mut BinaryWriter<'_>, v: DVec3) -> Result<(), PhysicsError> {
    w.finite_f64(v.x)?;
    w.finite_f64(v.y)?;
    w.finite_f64(v.z)
}
fn d3r(r: &mut BinaryReader<'_>) -> Result<DVec3, PhysicsError> {
    Ok(DVec3::new(
        r.finite_f64()?,
        r.finite_f64()?,
        r.finite_f64()?,
    ))
}
pub(super) fn qw(w: &mut BinaryWriter<'_>, q: Quat) -> Result<(), PhysicsError> {
    for x in [q.x, q.y, q.z, q.w] {
        f32w(w, x)?;
    }
    Ok(())
}
pub(super) fn qr(r: &mut BinaryReader<'_>) -> Result<Quat, PhysicsError> {
    let q = Quat::from_xyzw(f32r(r)?, f32r(r)?, f32r(r)?, f32r(r)?);
    let norm_sq = q.dot(q);
    if !norm_sq.is_finite() || !(0.98..=1.02).contains(&norm_sq) {
        return Err(PhysicsError::BinaryMalformed);
    }
    rotation(q)?;
    Ok(q)
}
pub(super) fn tfw(w: &mut BinaryWriter<'_>, t: Transform3) -> Result<(), PhysicsError> {
    v3w(w, t.p)?;
    qw(w, t.q)
}
pub(super) fn tfr(r: &mut BinaryReader<'_>) -> Result<Transform3, PhysicsError> {
    Ok(Transform3 {
        p: v3r(r)?,
        q: qr(r)?,
    })
}
fn sw(w: &mut BinaryWriter<'_>, s: SymMat3) -> Result<(), PhysicsError> {
    for x in [s.xx, s.xy, s.xz, s.yy, s.yz, s.zz] {
        f32w(w, x)?;
    }
    Ok(())
}
fn sr(r: &mut BinaryReader<'_>) -> Result<SymMat3, PhysicsError> {
    Ok(SymMat3 {
        xx: f32r(r)?,
        xy: f32r(r)?,
        xz: f32r(r)?,
        yy: f32r(r)?,
        yz: f32r(r)?,
        zz: f32r(r)?,
    })
}
pub(super) fn posw<P: WorldPos3>(w: &mut BinaryWriter<'_>, p: P) -> Result<(), PhysicsError> {
    d3w(w, p.to_dvec3())
}
pub(super) fn posr<P: WorldPos3>(r: &mut BinaryReader<'_>) -> Result<P, PhysicsError> {
    let raw = d3r(r)?;
    let value = P::from_dvec3(raw);
    finite(valid_pos(value))?;
    check(value.to_dvec3() == raw)?;
    Ok(value)
}

fn encode_state3<P: WorldPos3>(
    w: &mut BinaryWriter<'_>,
    s: &State<P>,
    table: &mut ShapeTable,
) -> Result<(), PhysicsError> {
    w.u64(s.tick)?;
    v3w(w, s.gravity)?;
    let mut c = Vec::new();
    let high = baryx_core::binary::encode_world_solver_config(
        &mut c,
        SolverConfig {
            simd_mode: SimdMode::Auto,
            ..s.config
        },
    )?;
    w.u64(c.len() as u64)?;
    w.bytes(&c)?;
    // The shared v1 config stores the low word of this usize.
    w.u32(high)?;
    pool(w, &s.ids.body)?;
    pool(w, &s.ids.shape)?;
    pool(w, &s.ids.joint)?;
    pool(w, &s.chunks.ids)?;
    w.u64(s.slots.len() as u64)?;
    for i in 0..s.slots.len() {
        let x = *s.slots.get(i).ok_or(PhysicsError::BinaryMalformed)?;
        for v in [x.set_index, x.local_index, x.type_and_flags, x.shape_count] {
            w.u32(v)?;
        }
    }
    w.u64(s.users.len() as u64)?;
    for i in 0..s.users.len() {
        w.u64(*s.users.get(i).ok_or(PhysicsError::BinaryMalformed)?)?;
    }
    w.u64(s.shapes.len() as u64)?;
    for i in 0..s.shapes.len() {
        let x = s.shapes.get(i).ok_or(PhysicsError::BinaryMalformed)?;
        idw(w, x.id.raw())?;
        idw(w, x.owner.raw())?;
        w.u8(x.next.is_some() as u8)?;
        if let Some(n) = x.next {
            idw(w, n.raw())?;
        }
        w.u8(x.desc.is_some() as u8)?;
        if let Some(d) = &x.desc {
            encode_desc(w, d, table)?;
        }
        w.u8(match x.proxy_owner {
            ProxyOwner::Disabled => 0,
            ProxyOwner::Awake => 1,
            ProxyOwner::Static | ProxyOwner::Sleeping => 2,
        })?;
    }
    encode_sets(w, s)?;
    encode_links(w, &s.links)?;
    encode_contacts(w, &s.contacts)?;
    encode_pending(w, &s.pending)?;
    w.u64(s.sensors.prev.len() as u64)?;
    for e in &s.sensors.prev {
        for id in [
            e.sensor_shape.raw(),
            e.visitor_shape.raw(),
            e.sensor_body.raw(),
            e.visitor_body.raw(),
        ] {
            w.u64(id)?;
        }
    }
    w.u64(s.ids.overrides.len() as u64)?;
    for &(id, (center, inv, inertia)) in &s.ids.overrides {
        idw(w, id.raw())?;
        v3w(w, center)?;
        f32w(w, inv)?;
        sw(w, inertia)?;
    }
    outputs::write_moves(w, &s.pending_moves)?;
    encode_paths(w, &s.paths)?;
    Ok(())
}
fn decode_state3<P: WorldPos3>(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
    table: &[Shape3d],
) -> Result<Box<State<P>>, PhysicsError> {
    let l = budget.limits();
    let tick = r.u64()?;
    let gravity = v3r(r)?;
    let n = count(r, 4096)?;
    let config_bytes = r.bytes(n)?;
    let mut config = baryx_core::binary::decode_solver_config(config_bytes)?;
    let mut canonical = Vec::new();
    baryx_core::binary::encode_solver_config(&mut canonical, config)?;
    check(config_bytes == canonical && config.simd_mode == SimdMode::Auto)?;
    check(config.contact_hertz > 0.)?;
    let high = u64::from(r.u32()?) << 32;
    config.min_parallel_color_constraints =
        usize::try_from(high | config.min_parallel_color_constraints as u64)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
    let body_ids = pool_read_budget(r, budget, BinaryLimitKind::Bodies)?;
    let shape_ids = pool_read_budget(r, budget, BinaryLimitKind::Shapes)?;
    let joint_ids = pool_read_budget(r, budget, BinaryLimitKind::Joints)?;
    let chunk_ids = pool_read(r, BinaryLimitKind::Bodies, l.max_bodies)?;
    let nb = r.limited_records(BinaryLimitKind::Bodies, l.max_bodies, 16)?;
    let mut slots = PagedCowVec::new();
    slots.try_resize_default(nb)?;
    for i in 0..nb {
        let x = BodySlot {
            set_index: r.u32()?,
            local_index: r.u32()?,
            type_and_flags: r.u32()?,
            shape_count: r.u32()?,
        };
        *slots.get_mut(i).ok_or(PhysicsError::BinaryMalformed)? = x;
    }
    let nu = r.limited_records(BinaryLimitKind::Bodies, l.max_bodies, 8)?;
    let mut users = PagedCowVec::new();
    users.try_resize_default(nu)?;
    for i in 0..nu {
        *users.get_mut(i).ok_or(PhysicsError::BinaryMalformed)? = r.u64()?;
    }
    let ns = r.limited_records(BinaryLimitKind::Shapes, l.max_shapes, 19)?;
    let mut shapes = PagedCowVec::new();
    shapes.try_resize_default(ns)?;
    for i in 0..ns {
        let id = shape_id(r)?;
        let owner = body(r)?;
        let next = if flag(r)? { Some(shape_id(r)?) } else { None };
        let desc = if flag(r)? {
            Some(decode_desc(r, budget, table)?)
        } else {
            None
        };
        let po = match r.u8()? {
            0 => ProxyOwner::Disabled,
            1 => ProxyOwner::Awake,
            2 if slots
                .get(owner.index as usize)
                .is_some_and(|s| s.set_index == SET_STATIC) =>
            {
                ProxyOwner::Static
            }
            2 => ProxyOwner::Sleeping,
            _ => return Err(PhysicsError::BinaryMalformed),
        };
        *shapes.get_mut(i).ok_or(PhysicsError::BinaryMalformed)? = ShapeSlot3d {
            sqrt_friction: desc.as_ref().map_or(0., |d| sqrt_f32(d.friction)),
            desc,
            id,
            owner,
            next,
            proxy_owner: po,
        };
    }
    let mut decoded_joints = 0usize;
    let mut decoded_contacts = 0usize;
    let (static_set, disabled_set, awake_set, sleeping) =
        decode_sets(r, budget, &mut decoded_joints, &mut decoded_contacts)?;
    let links = decode_links(r, budget, &mut decoded_joints)?;
    let contacts = decode_contacts(r, budget, &mut decoded_contacts)?;
    let pending = decode_pending(r, l)?;
    let mut sensors = sensors::SensorTable::default();
    for i in 0..ns {
        let sh = shapes.get(i).ok_or(BAD)?;
        if sh.desc.as_ref().is_some_and(|d| d.is_sensor) {
            sensors.ids.push(sh.id);
        }
    }
    sensors.ids.sort_unstable();
    for _ in 0..records(r, l.max_total_bytes / 32, 32)? {
        sensors.prev.push(SensorEvent {
            sensor_shape: shape_id(r)?,
            visitor_shape: shape_id(r)?,
            sensor_body: body(r)?,
            visitor_body: body(r)?,
            entered: true,
        });
    }
    check(
        sensors
            .prev
            .windows(2)
            .all(|w| sensors::key(&w[0]) < sensors::key(&w[1])),
    )?;
    let mut continuous = vec_reserve(awake_set.sims.len())?;
    for b in &awake_set.sims {
        let slot = slots.get(b.id.index as usize).ok_or(BAD)?;
        if slot.body_type() == BodyType::Kinematic || slot.flags() & body_flags::IS_BULLET != 0 {
            continuous.push(b.id);
        }
    }
    continuous.sort_unstable();
    let n = r.limited_records(BinaryLimitKind::Bodies, l.max_bodies, 48)?;
    let mut overrides = vec_reserve(n)?;
    for _ in 0..n {
        let id = body(r)?;
        let center = v3r(r)?;
        let inv = f32r(r)?;
        let inertia = sr(r)?;
        check(
            body_ids.is_valid(id.index, id.generation)
                && inv > 0.
                && inertia.is_positive_definite_f64()
                && finite_tensor(inertia.inverse_or_zero()),
        )?;
        overrides.push((id, (center, inv, inertia)));
    }
    check(overrides.windows(2).all(|p| p[0].0 < p[1].0))?;
    let pending_moves = outputs::read_moves(r, l)?;
    let paths = Arc::new(decode_paths(r, budget)?);
    let mut sets = Sets::default();
    sets.awake_set = awake_set;
    sets.replace_sleeping_directory(sleeping);
    let cold = ColdSets {
        static_set: Arc::new(static_set),
        disabled_set: Arc::new(disabled_set),
        disabled_publisher: None,
    };
    let ids = Arc::new(Ids {
        planes: Vec::new(),
        overrides,
        compounds: Default::default(),
        body: body_ids,
        shape: shape_ids,
        joint: joint_ids,
    });
    Ok(Box::new(State {
        tick,
        gravity,
        config,
        ignored: Default::default(),
        pending_moves,
        ids,
        slots,
        shapes,
        users,
        sets,
        cold,
        continuous,
        custom: Default::default(),
        passage: Default::default(),
        materials: Arc::new(Vec::new()),
        chunks: Arc::new(Chunks {
            revision: 0,
            ids: chunk_ids,
            entries: Vec::new(),
            tree: Default::default(),
        }),
        paths,
        queue: Vec::new(),
        watermark: None,
        links,
        contacts,
        pending,
        sensors,
        #[cfg(feature = "articulation")]
        trees: Default::default(),
    }))
}
const MATERIALS: u32 = u32::from_le_bytes(*b"MATL");
const SLEEP_DRIFT: u32 = u32::from_le_bytes(*b"SLP3");
type Sections<'a> = (
    &'a [u8],
    &'a [u8],
    &'a [u8],
    &'a [u8],
    Option<&'a [u8]>,
    Option<&'a [u8]>,
    Option<&'a [u8]>,
);
fn section<'a>(r: &mut BinaryReader<'a>) -> Res<(u32, &'a [u8])> {
    let tag = r.u32()?;
    if (r.u16()?, r.u16()?) != (1, 0) {
        return Err(PhysicsError::BinaryMalformed);
    }
    let n = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
    Ok((tag, r.bytes(n)?))
}
fn sections(payload: &[u8]) -> Res<Sections<'_>> {
    let mut r = BinaryReader::new(payload);
    let mut required = |expected| {
        let (tag, body) = section(&mut r)?;
        if tag != expected {
            return Err(PhysicsError::BinaryMalformed);
        }
        Ok(body)
    };
    let m = required(META)?;
    let s = required(STATE)?;
    let t = required(SHAPETABLE)?;
    let o = required(OUTPUTS)?;
    let mut optional = [None; 3];
    let mut next = 0;
    while r.remaining() != 0 {
        let (tag, body) = section(&mut r)?;
        let index = match tag {
            solver_options::TAG => 0,
            SLEEP_DRIFT => 1,
            MATERIALS => 2,
            _ => return Err(PhysicsError::BinaryMalformed),
        };
        if index < next || body.is_empty() {
            return Err(PhysicsError::BinaryMalformed);
        }
        optional[index] = Some(body);
        next = index + 1;
    }
    let [options, drift, materials] = optional;
    Ok((m, s, o, t, options, drift, materials))
}
fn encode_meta<P: WorldPos3>(w: &World3dCore<P>, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
    let mut x = BinaryWriter::new(out);
    x.bytes(&w.state_digest(DigestMode::ExactInternal)?)?;
    x.u8(w.limits.is_some() as u8)?;
    if let Some((a, b, c)) = w.limits {
        x.u64(a as u64)?;
        x.u64(b as u64)?;
        x.u64(c as u64)?;
        x.u64(w.pages as u64)?;
    }
    Ok(())
}
type Budget = (usize, usize, usize, usize);
fn decode_meta(r: &mut BinaryReader<'_>) -> Result<([u8; 32], Option<Budget>), PhysicsError> {
    let d = r
        .bytes(32)?
        .try_into()
        .map_err(|_| PhysicsError::BinaryMalformed)?;
    let lim = if flag(r)? {
        Some((
            usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?,
            usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?,
            usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?,
            usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?,
        ))
    } else {
        None
    };
    if r.remaining() != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok((d, lim))
}

mod shapes;
use shapes::*;
pub(super) use shapes::{ShapeTable, decode_desc, encode_desc};

mod constraints;
use constraints::*;
#[cfg(feature = "articulation")]
pub(super) use constraints::{decode_limit, encode_limit};

mod bodies;
use bodies::*;

mod streaming;
use streaming::*;

mod bindings;
mod solver_options;
mod validate;
use foundation::binary::capability;

fn encode_paths(w: &mut BinaryWriter<'_>, paths: &crate::path::PathRegistry) -> Res {
    pool(w, &paths.ids)?;
    w.u64(paths.entries.len() as u64)?;
    for entry in &paths.entries {
        w.u8(entry.is_some() as u8)?;
        if let Some(p) = entry {
            w.u8(p.is_loop() as u8)?;
            w.u64(p.points().len() as u64)?;
            for pt in p.points() {
                v3w(w, pt.position)?;
                v3w(w, pt.tangent)?;
                v3w(w, pt.normal)?;
            }
        }
    }
    Ok(())
}

fn decode_paths(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
) -> Res<crate::path::PathRegistry> {
    let l = budget.limits();
    let ids = pool_read_budget(r, budget, BinaryLimitKind::Joints)?;
    let n = r.limited_records(BinaryLimitKind::Joints, l.max_joints, 1)?;
    if n != ids.high_water_mark() {
        return Err(PhysicsError::BinaryMalformed);
    }
    let mut entries = vec_reserve(n)?;
    let mut live = 0usize;
    for i in 0..n {
        let present = flag(r)?;
        let generation = ids.generation_of(i as u32).unwrap_or(0);
        check(present == (generation & 1 == 1))?;
        if present {
            live += 1;
            let is_loop = flag(r)?;
            let pt_count = r.budget_records(budget, BinaryLimitKind::Vertices, 36)?;
            if pt_count > 65_536 {
                return Err(PhysicsError::CapacityExceeded);
            }
            let mut pts = vec_reserve(pt_count)?;
            for _ in 0..pt_count {
                pts.push(PathHermitePoint3d::new(v3r(r)?, v3r(r)?, v3r(r)?));
            }
            entries.push(Some(Arc::new(
                PathConstraintPathHermite3d::from_persisted_points(pts, is_loop)?,
            )));
        } else {
            entries.push(None);
        }
    }
    check(live == ids.live_count())?;
    Ok(crate::path::PathRegistry { ids, entries })
}

fn capabilities<P: WorldPos3>(s: &State<P>) -> u32 {
    let mut flags = 0;
    if !s.custom.is_empty() {
        flags |= capability::CUSTOM_CONSTRAINTS;
    }
    if s.chunks.ids.epoch() != 0 || !s.queue.is_empty() || s.watermark.is_some() {
        flags |= capability::STREAMING_CHUNKS;
    }
    #[cfg(feature = "articulation")]
    if s.trees.persisted() {
        flags |= capability::ARTICULATION;
    }
    flags
}
impl<P: WorldPos3> World3dCore<P> {
    /// Encode BARYXWLD v1. SIMD dispatch is local to each peer and encoded as Auto.
    pub fn encode_binary_state(&self, out: &mut Vec<u8>) -> Res {
        self.encode_binary_state_with_registry(out, &CustomConstraintRegistry3d::new())
    }
    /// Encode a complete world with explicit codecs for all live application blocks.
    pub fn encode_binary_state_with_registry(
        &self,
        out: &mut Vec<u8>,
        registry: &CustomConstraintRegistry3d,
    ) -> Res {
        let _guard = DeterministicFpGuard::enter();
        let caps = capabilities(&self.s);
        let mut meta = Vec::new();
        encode_meta(self, &mut meta)?;
        let mut state = Vec::new();
        let w = &mut BinaryWriter::new(&mut state);
        let mut table = ShapeTable::default();
        encode_state3(w, &self.s, &mut table)?;
        encode_stream(w, &self.s, &mut table)?;
        #[cfg(feature = "articulation")]
        if caps & capability::ARTICULATION != 0 {
            self.s.trees.encode(w, &self.s.passage, &mut table)?;
        }
        bindings::encode(w, &self.s)?;
        self.s.custom.encode(w, registry)?;
        baryx_core::binary::encode_shape_order(w, &self.s.shape_order_ranks())?;
        let mut payload = Vec::new();
        append_section(&mut payload, META, 1, &meta)?;
        append_section(&mut payload, STATE, 1, &state)?;
        append_section(&mut payload, SHAPETABLE, 1, &table.bytes()?)?;
        append_section(&mut payload, OUTPUTS, 1, &outputs::encode(self)?)?;
        solver_options::encode(&self.s, &mut payload)?;
        let mut drift = Vec::new();
        let w = &mut BinaryWriter::new(&mut drift);
        for (i, b) in self.s.sets.awake_set.sims.iter().enumerate() {
            if b.sleep_drift != [Vec3::ZERO; 3] {
                w.u64(i as u64)?;
                for d in b.sleep_drift {
                    v3w(w, d)?;
                }
            }
        }
        if !drift.is_empty() {
            append_section(&mut payload, SLEEP_DRIFT, 1, &drift)?;
        }
        if !self.s.materials.is_empty() {
            let mut bytes = Vec::new();
            let w = &mut BinaryWriter::new(&mut bytes);
            w.u64(self.s.materials.len() as u64)?;
            for &(id, m) in self.s.materials.iter() {
                w.u16(id)?;
                for v in m.coefficients() {
                    f32w(w, v)?;
                }
                w.u8(m.friction_rule as u8)?;
                w.u8(m.restitution_rule as u8)?;
                w.u64(m.user_data)?;
            }
            append_section(&mut payload, MATERIALS, 1, &bytes)?;
        }
        encode_frame(out, world_kind::<P>(), caps, &payload)
    }
    /// Atomically install a complete world under default defensive [`BinaryLimits`].
    ///
    /// # Errors
    /// See [`Self::decode_binary_state_with_registry_and_limits`].
    pub fn decode_binary_state(&mut self, bytes: &[u8]) -> Res {
        self.decode_binary_state_with_limits(bytes, crate::default_binary_limits_3d())
    }
    /// Decodes trusted world data without resource ceilings. Wire and registry checks still apply.
    ///
    /// # Errors
    /// See [`Self::decode_binary_state_with_registry_and_limits`].
    pub fn decode_binary_state_unchecked(&mut self, bytes: &[u8]) -> Res {
        self.decode_binary_state_with_limits(bytes, BinaryLimits::unbounded())
    }
    /// Decode without application constraints under explicit defensive [`BinaryLimits`].
    ///
    /// # Errors
    /// See [`Self::decode_binary_state_with_registry_and_limits`].
    pub fn decode_binary_state_with_limits(&mut self, bytes: &[u8], limits: BinaryLimits) -> Res {
        self.decode_binary_state_with_registry_and_limits(
            bytes,
            &CustomConstraintRegistry3d::new(),
            limits,
        )
    }
    /// Reconstruct application constraints from an independent receiver registry under default
    /// defensive [`BinaryLimits`].
    ///
    /// # Errors
    /// See [`Self::decode_binary_state_with_registry_and_limits`].
    pub fn decode_binary_state_with_registry(
        &mut self,
        bytes: &[u8],
        registry: &CustomConstraintRegistry3d,
    ) -> Res {
        self.decode_binary_state_with_registry_and_limits(
            bytes,
            registry,
            crate::default_binary_limits_3d(),
        )
    }
    /// Decodes trusted world data without resource ceilings. Wire and registry checks still apply.
    ///
    /// # Errors
    /// See [`Self::decode_binary_state_with_registry_and_limits`].
    pub fn decode_binary_state_with_registry_unchecked(
        &mut self,
        bytes: &[u8],
        registry: &CustomConstraintRegistry3d,
    ) -> Res {
        self.decode_binary_state_with_registry_and_limits(
            bytes,
            registry,
            BinaryLimits::unbounded(),
        )
    }
    /// Stage and verify the full frame before publication.
    ///
    /// # Errors
    /// - [`PhysicsError::BinaryLimitExceeded`] if cumulative byte, section, body, shape, joint,
    ///   vertex, triangle, or joint limits are exceeded.
    /// - [`PhysicsError::BinarySchema`] if the frame version or world precision marker does not
    ///   match this world type.
    /// - [`PhysicsError::BinaryChecksum`] if the BLAKE3 frame digest does not match.
    /// - [`PhysicsError::BinaryCapabilityMissing`] if required codecs, articulations, or
    ///   custom constraint codecs are not registered on the receiver.
    /// - [`PhysicsError::BinaryMalformed`], [`PhysicsError::NonFinite`],
    ///   [`PhysicsError::InvalidParameter`], [`PhysicsError::DegenerateShape`], or
    ///   [`PhysicsError::CapacityExceeded`] if the payload fails structural or physical validation.
    pub fn decode_binary_state_with_registry_and_limits(
        &mut self,
        bytes: &[u8],
        registry: &CustomConstraintRegistry3d,
        limits: BinaryLimits,
    ) -> Res {
        let _guard = DeterministicFpGuard::enter();
        let mut budget = BinaryBudget::new(limits);
        let frame = decode_frame_with_budget(bytes, world_kind::<P>(), &mut budget)?;
        let caps = frame.required_capabilities;
        let supported = capability::STREAMING_CHUNKS | capability::CUSTOM_CONSTRAINTS;
        #[cfg(feature = "articulation")]
        let supported = supported | capability::ARTICULATION;
        if caps & !supported != 0 {
            return Err(PhysicsError::BinaryCapabilityMissing);
        }
        let (meta, state, out, assets, options, drift, materials) = sections(frame.payload)?;
        let table = read_table(assets, &mut budget)?;
        let (digest, rollback_budget) = decode_meta(&mut BinaryReader::new(meta))?;
        let r = &mut BinaryReader::new(state);
        let mut s = decode_state3::<P>(r, &mut budget, &table)?;
        decode_stream(r, &mut budget, &mut s, &table)?;
        #[cfg(feature = "articulation")]
        if caps & capability::ARTICULATION != 0 {
            trees::Trees::decode(r, &mut budget, &mut s, &table)?;
        }
        bindings::decode(r, &mut budget, &mut s)?;
        s.custom = custom::Custom::decode(r, &mut budget, registry, &s)?;
        s.custom.adopt_handles();
        if let Some(bytes) = materials {
            let r = &mut BinaryReader::new(bytes);
            let count = records(r, usize::from(u16::MAX), 28)?;
            // Sub-shape material entries share the aggregate shape metadata budget.
            budget.charge(BinaryLimitKind::Shapes, count)?;
            let materials = Arc::make_mut(&mut s.materials);
            reserve(materials, count)?;
            if count == 0 {
                return Err(PhysicsError::BinaryMalformed);
            }
            let mut previous = 0;
            for _ in 0..count {
                let id = r.u16()?;
                if id <= previous {
                    return Err(PhysicsError::BinaryMalformed);
                }
                previous = id;
                let material = PhysicsMaterial3d {
                    friction: f32r(r)?,
                    restitution: f32r(r)?,
                    rolling_resistance: f32r(r)?,
                    twist_resistance: f32r(r)?,
                    friction_rule: CoefficientCombineRule::from_u8(r.u8()?)
                        .ok_or(PhysicsError::BinaryMalformed)?,
                    restitution_rule: CoefficientCombineRule::from_u8(r.u8()?)
                        .ok_or(PhysicsError::BinaryMalformed)?,
                    user_data: r.u64()?,
                }
                .normalized(id)?;
                materials.push((id, material));
            }
            if r.remaining() != 0 {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        decode_shape_order(r, &mut s)?;
        if r.remaining() != 0 || caps != capabilities(&s) {
            return Err(PhysicsError::BinaryMalformed);
        }
        if let Some(bytes) = options {
            solver_options::decode(bytes, &mut s)?;
        }
        if let Some(bytes) = drift {
            let r = &mut BinaryReader::new(bytes);
            let mut lower = 0;
            if bytes.is_empty() {
                return Err(PhysicsError::BinaryMalformed);
            }
            while r.remaining() > 0 {
                let i = usize::try_from(r.u64()?).map_err(|_| PhysicsError::BinaryMalformed)?;
                let b = s
                    .sets
                    .awake_set
                    .sims
                    .get_mut(i)
                    .ok_or(PhysicsError::BinaryMalformed)?;
                b.sleep_drift = [v3r(r)?, v3r(r)?, v3r(r)?];
                if i < lower || b.sleep <= 0. || b.sleep_drift == [Vec3::ZERO; 3] {
                    return Err(PhysicsError::BinaryMalformed);
                }
                lower = i + 1;
            }
        }
        s.config.simd_mode = self.s.config.simd_mode;
        let mut staged = Self {
            s,
            combiners: self.combiners,
            ..Self::new()
        };
        validate::restore(&mut staged, rollback_budget, limits)?;
        let endpoint = |id: ShapeId| -> Res<(BodyId, bool)> {
            #[cfg(feature = "articulation")]
            if id.generation & 1 == 0 {
                return Ok((staged.s.trees.collider_body(id).ok_or(BAD)?, false));
            }
            let shape = staged.s.shape(id)?;
            Ok((shape.owner, shape.data().is_sensor))
        };
        for e in &staged.s.sensors.prev {
            let (a, sensor) = endpoint(e.sensor_shape)?;
            let (b, visitor) = endpoint(e.visitor_shape)?;
            check(
                a == e.sensor_body
                    && b == e.visitor_body
                    && (sensor || (!visitor && e.sensor_shape < e.visitor_shape))
                    && (a != b || a.generation & 1 == 0),
            )?;
        }
        outputs::decode(out, &mut staged, limits)?;
        staged.s.sensors.decoded_output_tick = Some(staged.s.tick);
        if staged.state_digest(DigestMode::ExactInternal)? != digest {
            return Err(PhysicsError::BinaryMalformed);
        }
        *self = staged;
        Ok(())
    }
}

#[cfg(test)]
mod flat_v1_binary_tests {
    use super::*;

    #[test]
    fn optional_sections_require_ordered_unique_v1_headers() {
        let mut payload = Vec::new();
        for tag in [META, STATE, SHAPETABLE, OUTPUTS, SLEEP_DRIFT] {
            append_section(&mut payload, tag, 1, &[1]).unwrap();
        }
        assert!(sections(&payload).is_ok());
        for (tag, version) in [
            (SLEEP_DRIFT, 1),
            (solver_options::TAG, 1),
            (MATERIALS, 2),
            (0, 1),
        ] {
            let mut invalid = payload.clone();
            append_section(&mut invalid, tag, version, &[1]).unwrap();
            assert!(sections(&invalid).is_err());
        }
        assert!(sections(&payload[..payload.len() - 1]).is_err());
        payload[6] = 1;
        assert!(sections(&payload).is_err());
    }

    fn sample_path(pts: usize) -> Arc<PathConstraintPathHermite3d> {
        let mut points = Vec::with_capacity(pts);
        for i in 0..pts {
            points.push(PathHermitePoint3d::new(
                Vec3::new(i as f32, 0.0, 0.0),
                Vec3::X,
                Vec3::Y,
            ));
        }
        Arc::new(PathConstraintPathHermite3d::try_new(points, false).unwrap())
    }

    #[test]
    fn decode_paths_enforces_max_joints_cumulative_vertices_parity_and_trailing_none() {
        // Empty registry round-trips cleanly.
        let empty = World3d::new();
        let mut empty_encoded = Vec::new();
        encode_paths(&mut BinaryWriter::new(&mut empty_encoded), &empty.s.paths).unwrap();
        let mut er = BinaryReader::new(&empty_encoded);
        let mut empty_budget = BinaryBudget::new(BinaryLimits::default());
        let decoded_empty = decode_paths(&mut er, &mut empty_budget).unwrap();
        assert!(decoded_empty.is_empty());
        assert_eq!(er.remaining(), 0);

        let mut w = World3d::new();
        w.register_path(sample_path(3)).unwrap();
        w.register_path(sample_path(3)).unwrap();

        let mut encoded = Vec::new();
        encode_paths(&mut BinaryWriter::new(&mut encoded), &w.s.paths).unwrap();

        // 1. max_joints = 1 must reject 2 paths (no `.max(1024)` floor!).
        let low_joints = BinaryLimits {
            max_joints: 1,
            ..BinaryLimits::default()
        };
        assert_eq!(
            decode_paths(
                &mut BinaryReader::new(&encoded),
                &mut BinaryBudget::new(low_joints),
            )
            .err(),
            Some(PhysicsError::BinaryLimitExceeded {
                kind: baryx_foundation::BinaryLimitKind::Joints,
                limit: 1,
                requested: 2
            })
        );

        // 2. Cumulative total_path_points = 6 > max_vertices = 5 must reject even though each
        //    individual path has 3 <= 5 vertices.
        let low_verts = BinaryLimits {
            max_vertices: 5,
            ..BinaryLimits::default()
        };
        assert_eq!(
            decode_paths(
                &mut BinaryReader::new(&encoded),
                &mut BinaryBudget::new(low_verts),
            )
            .err(),
            Some(PhysicsError::BinaryLimitExceeded {
                kind: baryx_foundation::BinaryLimitKind::Vertices,
                limit: 5,
                requested: 6
            })
        );

        // 3. Trailing `None` entry (`n == ids.high_water_mark() + 1`) must be rejected.
        let mut padded = Vec::new();
        {
            let mut bw = BinaryWriter::new(&mut padded);
            pool(&mut bw, &w.s.paths.ids).unwrap();
            let hwm = w.s.paths.ids.high_water_mark();
            assert_eq!(hwm, 2);
            bw.u64((hwm + 1) as u64).unwrap();
            for entry in &w.s.paths.entries {
                bw.u8(entry.is_some() as u8).unwrap();
                if let Some(p) = entry {
                    bw.u8(p.is_loop() as u8).unwrap();
                    bw.u64(p.points().len() as u64).unwrap();
                    for pt in p.points() {
                        v3w(&mut bw, pt.position).unwrap();
                        v3w(&mut bw, pt.tangent).unwrap();
                        v3w(&mut bw, pt.normal).unwrap();
                    }
                }
            }
            // Spurious trailing `None` padding byte beyond `high_water_mark`.
            bw.u8(0).unwrap();
        }
        assert_eq!(
            decode_paths(
                &mut BinaryReader::new(&padded),
                &mut BinaryBudget::new(BinaryLimits::default()),
            )
            .err(),
            Some(PhysicsError::BinaryMalformed)
        );

        // 4. Loop path with < 2 points must be rejected.
        let mut single_pt = Vec::new();
        {
            let mut w1 = World3d::new();
            w1.register_path(sample_path(2)).unwrap();
            let mut bw = BinaryWriter::new(&mut single_pt);
            pool(&mut bw, &w1.s.paths.ids).unwrap();
            bw.u64(1).unwrap();
            bw.u8(1).unwrap();
            bw.u8(1).unwrap(); // is_loop = true
            bw.u64(1).unwrap(); // only 1 point (< 2)
            v3w(&mut bw, Vec3::ZERO).unwrap();
            v3w(&mut bw, Vec3::X).unwrap();
            v3w(&mut bw, Vec3::Y).unwrap();
        }
        assert_eq!(
            decode_paths(
                &mut BinaryReader::new(&single_pt),
                &mut BinaryBudget::new(BinaryLimits::default()),
            )
            .err(),
            Some(PhysicsError::InvalidParameter)
        );

        // 5. Generation parity mismatch (present == false for live odd generation) must be rejected.
        let mut bad_parity = Vec::new();
        {
            let mut w1 = World3d::new();
            w1.register_path(sample_path(2)).unwrap();
            let mut bw = BinaryWriter::new(&mut bad_parity);
            pool(&mut bw, &w1.s.paths.ids).unwrap();
            bw.u64(1).unwrap();
            bw.u8(0).unwrap(); // absent despite odd generation
        }
        assert!(
            decode_paths(
                &mut BinaryReader::new(&bad_parity),
                &mut BinaryBudget::new(BinaryLimits::default()),
            )
            .is_err()
        );
    }

    #[test]
    fn flat_v1_shape_combine_rules_keep_constant_size_and_reject_invalid_tags() {
        let mut w_def = World3d::new();
        let b0 = w_def.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
        w_def
            .attach_shape(
                b0,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
        let mut def_bytes = Vec::new();
        w_def.encode_binary_state(&mut def_bytes).unwrap();

        let mut w_custom = World3d::new();
        let b1 = w_custom
            .create_body(BodyDesc3d::dynamic_at(Vec3::Y))
            .unwrap();
        let mut desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        desc.friction_combine_rule = CoefficientCombineRule::Max;
        desc.restitution_combine_rule = CoefficientCombineRule::Min;
        w_custom.attach_shape(b1, desc.clone()).unwrap();
        let mut custom_bytes = Vec::new();
        w_custom.encode_binary_state(&mut custom_bytes).unwrap();

        assert_eq!(def_bytes.len(), custom_bytes.len());
        assert!(!custom_bytes.windows(4).any(|w| w == b"SV04"));

        let mut restored = World3d::new();
        restored.decode_binary_state(&custom_bytes).unwrap();
        assert_eq!(
            w_custom.state_digest(DigestMode::ExactInternal).unwrap(),
            restored.state_digest(DigestMode::ExactInternal).unwrap()
        );

        // Invalid combine-rule enum tag in `decode_desc` must return `BinaryMalformed`.
        let mut desc_bytes = Vec::new();
        let mut table = ShapeTable::default();
        encode_desc(&mut BinaryWriter::new(&mut desc_bytes), &desc, &mut table).unwrap();
        // Offset of friction_combine_rule = tfw(28) + 6 * f32(24) = 52.
        assert_eq!(desc_bytes[52], CoefficientCombineRule::Max as u8);
        assert_eq!(desc_bytes[53], CoefficientCombineRule::Min as u8);
        let mut bad_fric = desc_bytes.clone();
        bad_fric[52] = 77;
        assert_eq!(
            decode_desc(
                &mut BinaryReader::new(&bad_fric),
                &mut BinaryBudget::new(BinaryLimits::default()),
                &[]
            )
            .err(),
            Some(PhysicsError::BinaryMalformed)
        );
        let mut bad_rest = desc_bytes;
        bad_rest[53] = 200;
        assert_eq!(
            decode_desc(
                &mut BinaryReader::new(&bad_rest),
                &mut BinaryBudget::new(BinaryLimits::default()),
                &[]
            )
            .err(),
            Some(PhysicsError::BinaryMalformed)
        );
    }

    #[test]
    fn decode_sets_and_stream_enforce_cumulative_slab_and_chunk_leaf_limits() {
        // 1. Multiple sleeping slabs cannot amplify past `max_bodies` or `max_joints`.
        let mut w = World3d::new();
        let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(100.0, 0.5, 100.0)).unwrap(),
            )),
        )
        .unwrap();
        for i in 0..3 {
            let b = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(i as f32 * 10.0, 1.0, 0.0)))
                .unwrap();
            w.attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
            )
            .unwrap();
        }
        for _ in 0..240 {
            w.step(1.0 / 60.0).unwrap();
        }
        assert!(
            w.s.sets
                .sleeping_directory()
                .iter()
                .filter(|x| x.is_some())
                .count()
                >= 3
        );
        let mut sets_bytes = Vec::new();
        encode_sets(&mut BinaryWriter::new(&mut sets_bytes), &w.s).unwrap();
        // 1 static floor + 3 sleeping bodies in separate slabs = 4 cumulative bodies.
        let mut dj = 0usize;
        let mut dc = 0usize;
        let mut b_ok = BinaryBudget::new(BinaryLimits {
            max_bodies: 4,
            ..BinaryLimits::default()
        });
        assert!(
            decode_sets::<Vec3>(
                &mut BinaryReader::new(&sets_bytes),
                &mut b_ok,
                &mut dj,
                &mut dc
            )
            .is_ok()
        );

        let mut dj2 = 0usize;
        let mut dc2 = 0usize;
        let mut b_low = BinaryBudget::new(BinaryLimits {
            max_bodies: 3,
            ..BinaryLimits::default()
        });
        assert_eq!(
            decode_sets::<Vec3>(
                &mut BinaryReader::new(&sets_bytes),
                &mut b_low,
                &mut dj2,
                &mut dc2
            )
            .err(),
            Some(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Bodies,
                limit: 3,
                requested: 4,
            })
        );

        // 2. Hostile multi-chunk stream where 2 chunks each declare 3 leaves (6 total)
        //    must reject at `max_shapes = 5` BEFORE allocating.
        let mut stream_bytes = Vec::new();
        {
            let mut bw = BinaryWriter::new(&mut stream_bytes);
            bw.u64(0).unwrap(); // queue len = 0
            bw.u8(0).unwrap(); // watermark = None
            bw.u64(0).unwrap(); // revision = 0
            bw.u64(2).unwrap(); // 2 chunks
            for chunk_i in 0..2u32 {
                bw.u32(chunk_i).unwrap();
                bw.u32(1).unwrap();
                bw.u64(BodyId::from_raw(chunk_i, 1).raw()).unwrap();
                d3w(&mut bw, DVec3::ZERO).unwrap();
                bw.u64(3).unwrap(); // 3 leaves in this chunk
                for li in 0..3u32 {
                    bw.u32(li).unwrap();
                    bw.u64(u64::from(li)).unwrap();
                    v3w(&mut bw, Vec3::ZERO).unwrap();
                    v3w(&mut bw, Vec3::ONE).unwrap();
                    bw.u32(u32::MAX).unwrap();
                    bw.u32(u32::MAX).unwrap();
                }
                bw.u64(3).unwrap(); // mapped leaves = 3
                for li in 0..3u32 {
                    bw.u32(li).unwrap();
                    bw.u64(ShapeId::from_raw(chunk_i * 3 + li, 1).raw())
                        .unwrap();
                }
                bw.u8(0).unwrap(); // stream = None
            }
        }
        let mut target = World3d::new();
        let mut b_stream = BinaryBudget::new(BinaryLimits {
            max_shapes: 5,
            ..BinaryLimits::default()
        });
        assert_eq!(
            decode_stream(
                &mut BinaryReader::new(&stream_bytes),
                &mut b_stream,
                &mut target.s,
                &[]
            ),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Shapes,
                limit: 5,
                requested: 6,
            })
        );
    }

    #[test]
    fn waking_sleeping_islands_preserves_canonical_contact_and_joint_order() {
        let make = || {
            let mut w = World3d::new();
            let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
            w.attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::HalfSpace(
                    HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
                )),
            )
            .unwrap();
            let mut islands = [BodyId::NULL; 2];
            for (idx, x) in [-6.0f32, 6.0f32].into_iter().enumerate() {
                let a = w
                    .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, 0.5, 0.)))
                    .unwrap();
                let b = w
                    .create_body(BodyDesc3d::dynamic_at(Vec3::new(x + 1.1, 0.5, 0.)))
                    .unwrap();
                for body in [a, b] {
                    w.attach_shape(
                        body,
                        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
                    )
                    .unwrap();
                }
                w.create_joint(JointDesc3d::distance(
                    a,
                    b,
                    JointFrame3d::default(),
                    0.9,
                    1.3,
                ))
                .unwrap();
                islands[idx] = a;
            }
            for _ in 0..90 {
                w.step(1. / 60.).unwrap();
            }
            assert!(w.s.slot(islands[0]).unwrap().set_index >= FIRST_SLEEPING_SET);
            assert!(w.s.slot(islands[1]).unwrap().set_index >= FIRST_SLEEPING_SET);
            (w, islands)
        };
        let (mut ab, ids_ab) = make();
        ab.wake_body(ids_ab[0]).unwrap();
        ab.wake_body(ids_ab[1]).unwrap();
        let (mut ba, ids_ba) = make();
        ba.wake_body(ids_ba[1]).unwrap();
        ba.wake_body(ids_ba[0]).unwrap();
        assert_eq!(
            ab.state_digest(DigestMode::Semantic).unwrap(),
            ba.state_digest(DigestMode::Semantic).unwrap()
        );
        let keys_ab: Vec<_> = ab.s.contacts.live_pairs().map(|p| p.key).collect();
        let keys_ba: Vec<_> = ba.s.contacts.live_pairs().map(|p| p.key).collect();
        assert!(
            !keys_ab.is_empty() && keys_ab == keys_ba && keys_ab.windows(2).all(|w| w[0] < w[1])
        );
        let links_ab: Vec<_> = ab.s.links.iter().map(|l| l.id).collect();
        let links_ba: Vec<_> = ba.s.links.iter().map(|l| l.id).collect();
        assert!(links_ab.len() == 2 && links_ab == links_ba && links_ab[0] < links_ab[1]);
        for w in [&ab, &ba] {
            let mut bytes = Vec::new();
            w.encode_binary_state(&mut bytes).unwrap();
            let mut restored = World3d::new();
            restored.decode_binary_state(&bytes).unwrap();
            assert_eq!(
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                restored.state_digest(DigestMode::ExactInternal).unwrap()
            );
        }
    }

    #[test]
    fn ccd_impact_contacts_remain_sorted_for_immediate_binary_roundtrip() {
        let mut w = World3d::new();
        let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let floor_shape = w
            .attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::HalfSpace(
                    HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
                )),
            )
            .unwrap();
        // Existing resting pair has higher shape index than the fast bullet pair below.
        let mut bullet_desc = BodyDesc3d::dynamic_at(Vec3::new(0., 3.0, 0.));
        bullet_desc.is_bullet = true;
        bullet_desc.linear_velocity = Vec3::new(0., -300.0, 0.);
        let bullet = w.create_body(bullet_desc).unwrap();
        let bullet_shape = w
            .attach_shape(
                bullet,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap())),
            )
            .unwrap();
        let resting = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(10., 0.5, 0.)))
            .unwrap();
        let resting_shape = w
            .attach_shape(
                resting,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
            )
            .unwrap();
        w.step(1. / 60.).unwrap();
        let bullet_pair = PairKey::new(floor_shape.index, bullet_shape.index);
        let resting_pair = PairKey::new(floor_shape.index, resting_shape.index);
        assert!(bullet_pair < resting_pair);
        let live: Vec<_> = w.s.contacts.live_pairs().collect();
        assert!(live.windows(2).all(|pair| pair[0].key < pair[1].key));
        assert!(
            live.iter().any(|p| p.key == bullet_pair && p.touching),
            "expected touching CCD bullet-floor pair in live contacts"
        );
        assert!(
            live.iter().any(|p| p.key == resting_pair),
            "expected resting box-floor pair in live contacts"
        );
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut restored = World3d::new();
        restored.decode_binary_state(&bytes).unwrap();
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            restored.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }

    #[test]
    fn joint_creation_destruction_and_body_teardown_preserve_canonical_link_order() {
        let make = || {
            let mut w = World3d::new();
            let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
            w.attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::HalfSpace(
                    HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
                )),
            )
            .unwrap();
            let mut pairs = [(BodyId::NULL, BodyId::NULL); 3];
            let mut joints = [JointId::NULL; 3];
            for (idx, x) in [-12.0f32, 0.0, 12.0].into_iter().enumerate() {
                let a = w
                    .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, 0.5, 0.)))
                    .unwrap();
                let b = w
                    .create_body(BodyDesc3d::dynamic_at(Vec3::new(x + 1.1, 0.5, 0.)))
                    .unwrap();
                for body in [a, b] {
                    w.attach_shape(
                        body,
                        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
                    )
                    .unwrap();
                }
                joints[idx] = w
                    .create_joint(JointDesc3d::distance(
                        a,
                        b,
                        JointFrame3d::default(),
                        0.9,
                        1.3,
                    ))
                    .unwrap();
                pairs[idx] = (a, b);
            }
            for _ in 0..90 {
                w.step(1. / 60.).unwrap();
            }
            (w, pairs, joints)
        };

        // Comparing (wake C -> destroy A) against (destroy A -> wake C) after waking A and B.
        let (mut w1, p1, j1) = make();
        w1.wake_body(p1[0].0).unwrap();
        w1.wake_body(p1[1].0).unwrap();
        w1.wake_body(p1[2].0).unwrap();
        w1.destroy_joint(j1[0]).unwrap();

        let (mut w2, p2, j2) = make();
        w2.wake_body(p2[0].0).unwrap();
        w2.wake_body(p2[1].0).unwrap();
        w2.destroy_joint(j2[0]).unwrap();
        w2.wake_body(p2[2].0).unwrap();

        let links1: Vec<_> = w1.s.links.iter().map(|l| l.id).collect();
        let links2: Vec<_> = w2.s.links.iter().map(|l| l.id).collect();
        assert_eq!(links1, links2);
        assert!(links1.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(
            w1.state_digest(DigestMode::ExactInternal).unwrap(),
            w2.state_digest(DigestMode::ExactInternal).unwrap()
        );
        let (mut b1, mut b2) = (Vec::new(), Vec::new());
        w1.encode_binary_state(&mut b1).unwrap();
        w2.encode_binary_state(&mut b2).unwrap();
        assert_eq!(b1, b2);

        // Slot-reusing create_joint and destroy_body teardown also preserve ascending JointId order.
        let reused = w1
            .create_joint(JointDesc3d::distance(
                p1[0].0,
                p1[0].1,
                JointFrame3d::default(),
                0.9,
                1.3,
            ))
            .unwrap();
        assert_eq!(reused.index, j1[0].index);
        assert!(w1.s.links.windows(2).all(|w| w[0].id < w[1].id));
        w1.destroy_body(p1[1].0).unwrap();
        assert!(w1.s.links.windows(2).all(|w| w[0].id < w[1].id));
        let mut bytes = Vec::new();
        w1.encode_binary_state(&mut bytes).unwrap();
        let mut restored = World3d::new();
        restored.decode_binary_state(&bytes).unwrap();
        assert_eq!(
            w1.state_digest(DigestMode::ExactInternal).unwrap(),
            restored.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}
