use super::*;
pub(super) fn encode_shape(w: &mut BinaryWriter<'_>, s: &Shape3d) -> Result<(), PhysicsError> {
    match s {
        Shape3d::Sphere(x) => {
            w.u32(0)?;
            v3w(w, x.center)?;
            f32w(w, x.radius)?;
        }
        Shape3d::Box(x) => {
            w.u32(1)?;
            v3w(w, x.half_extents)?;
        }
        Shape3d::Cylinder(x) => {
            w.u32(2)?;
            f32w(w, x.radius)?;
            f32w(w, x.half_height)?;
        }
        Shape3d::Capsule(x) => {
            w.u32(3)?;
            v3w(w, x.a)?;
            v3w(w, x.b)?;
            f32w(w, x.radius)?;
        }
        Shape3d::ConvexHull(x) => {
            w.u32(4)?;
            f32w(w, x.radius())?;
            w.u64(x.vertices().len() as u64)?;
            for &p in x.vertices() {
                v3w(w, p)?;
            }
            let (indices, counts) = x.face_loops_flat();
            for list in [indices, counts] {
                w.u64(list.len() as u64)?;
                for i in list {
                    w.u16(i)?;
                }
            }
        }
        Shape3d::TriMesh(x) => {
            w.u32(5)?;
            let blob = CookedMeshBlob::cook(x);
            w.u64(blob.to_bytes().len() as u64)?;
            w.bytes(blob.to_bytes())?;
        }
        Shape3d::HeightField(x) => {
            w.u32(6)?;
            w.u32(x.rows())?;
            w.u32(x.cols())?;
            v3w(w, x.scale())?;
            w.u64(x.samples().len() as u64)?;
            for &v in x.samples() {
                f32w(w, v)?;
            }
            let n = (x.rows() - 1)
                .checked_mul(x.cols() - 1)
                .ok_or(PhysicsError::CapacityExceeded)? as usize;
            w.u64(n as u64)?;
            for z in 0..x.rows() - 1 {
                for a in 0..x.cols() - 1 {
                    w.u32(u32::from(x.cell_material(a, z)) | (u32::from(x.is_hole(a, z)) << 16))?;
                }
            }
        }
        Shape3d::Scaled(x) => {
            w.u32(7)?;
            v3w(w, x.scale())?;
            encode_shape(w, x.shape())?;
        }
        Shape3d::Voxels(x) => {
            w.u32(8)?;
            for n in x.dims() {
                w.u32(n)?;
            }
            v3w(w, x.voxel_size())?;
            w.u64(x.occupied().len() as u64)?;
            w.bytes(x.occupied())?;
            let n =
                (u64::from(x.dims()[0]) * u64::from(x.dims()[1]) * u64::from(x.dims()[2])) as usize;
            w.u64(n as u64)?;
            for z in 0..x.dims()[2] {
                for y in 0..x.dims()[1] {
                    for a in 0..x.dims()[0] {
                        w.u16(x.cell_material(a, y, z))?;
                    }
                }
            }
        }
        Shape3d::HalfSpace(x) => {
            w.u32(9)?;
            v3w(w, x.normal)?;
            f32w(w, x.offset)?;
        }
        Shape3d::TaperedCapsule(x) => {
            w.u32(10)?;
            v3w(w, x.a)?;
            v3w(w, x.b)?;
            f32w(w, x.radius_a)?;
            f32w(w, x.radius_b)?;
        }
        Shape3d::TaperedCylinder(x) => {
            w.u32(11)?;
            f32w(w, x.half_height)?;
            f32w(w, x.top_radius)?;
            f32w(w, x.bottom_radius)?;
            f32w(w, x.convex_radius)?;
        }
        Shape3d::OffsetCenterOfMass(x) => {
            w.u32(12)?;
            v3w(w, x.offset())?;
            encode_shape(w, x.inner())?;
        }
        Shape3d::Empty(x) => {
            w.u32(13)?;
            v3w(w, x.center_of_mass)?;
        }
    }
    Ok(())
}
pub(super) fn decode_shape(
    r: &mut BinaryReader<'_>,
    l: BinaryLimits,
) -> Result<Shape3d, PhysicsError> {
    decode_geometry(r, l, true, true)
}
fn decode_geometry(
    r: &mut BinaryReader<'_>,
    l: BinaryLimits,
    allow_scaled: bool,
    allow_offset_com: bool,
) -> Res<Shape3d> {
    let allow_signed = !allow_scaled;
    match r.u32()? {
        0 => Ok(Shape3d::Sphere(Sphere3d {
            center: v3r(r)?,
            radius: f32r(r)?,
        })),
        1 => Ok(Shape3d::Box(Box3d {
            half_extents: {
                let v = v3r(r)?;
                check(v == v.abs())?;
                v
            },
        })),
        2 => Ok(Shape3d::Cylinder(Cylinder3d {
            radius: f32r(r)?,
            half_height: f32r(r)?,
        })),
        3 => Ok(Shape3d::Capsule(Capsule3d {
            a: v3r(r)?,
            b: v3r(r)?,
            radius: f32r(r)?,
        })),
        4 => {
            let rad = f32r(r)?;
            let n = r.limited_records(BinaryLimitKind::Vertices, l.max_vertices, 12)?;
            let mut p = vec_reserve(n)?;
            for _ in 0..n {
                p.push(v3r(r)?);
            }
            let mut list = || -> Res<Vec<u16>> {
                let count = records(r, n.saturating_mul(6), 2)?;
                let mut values = vec_reserve(count)?;
                for _ in 0..count {
                    values.push(r.u16()?);
                }
                Ok(values)
            };
            Ok(Shape3d::ConvexHull(Arc::new(
                ConvexHull3d::from_verified_topology(&p, &list()?, &list()?, rad)?,
            )))
        }
        5 => {
            let len = count(r, l.max_total_bytes)?;
            let bytes = r.bytes(len)?;
            mesh_limits(bytes, l)?;
            let mesh = CookedMeshBlob::load_bytes(bytes)?;
            Ok(Shape3d::TriMesh(Arc::new(mesh)))
        }
        6 => {
            let rows = r.u32()?;
            let cols = r.u32()?;
            let scale = v3r(r)?;
            if !allow_signed && scale != scale.abs() {
                return Err(PhysicsError::InvalidParameter);
            }
            let ns = r.limited_records(BinaryLimitKind::Vertices, l.max_vertices, 4)?;
            let mut h = vec_reserve(ns)?;
            for _ in 0..ns {
                h.push(f32r(r)?);
            }
            let nc = r.limited_records(BinaryLimitKind::Triangles, l.max_triangles, 4)?;
            let hole_bytes = nc.div_ceil(8);
            let mut holes = vec_reserve(hole_bytes)?;
            holes.resize(hole_bytes, 0u8);
            let mut mats = vec_reserve(nc)?;
            for i in 0..nc {
                let x = r.u32()?;
                check(x < 1 << 17)?;
                if x >> 16 & 1 != 0 {
                    holes[i / 8] |= 1 << (i % 8);
                }
                mats.push((x & 0xffff) as u16);
            }
            let holes = holes.iter().any(|&x| x != 0).then_some(holes);
            let mut hf = HeightField3d::try_new(rows, cols, scale.abs(), h, holes, Some(mats))?;
            if scale != scale.abs() {
                hf = hf.scaled(Vec3::new(
                    scale.x.signum(),
                    scale.y.signum(),
                    scale.z.signum(),
                ))?;
            }
            Ok(Shape3d::HeightField(Arc::new(hf)))
        }
        7 if allow_scaled => {
            let scale = v3r(r)?;
            let baked = decode_geometry(r, l, false, allow_offset_com)?;
            Ok(Shape3d::Scaled(Arc::new(ScaledShape3d::from_baked(
                baked, scale,
            )?)))
        }
        8 => {
            let d = [r.u32()?, r.u32()?, r.u32()?];
            let size = v3r(r)?;
            if !allow_signed && size != size.abs() {
                return Err(PhysicsError::InvalidParameter);
            }
            let nb = r.limited_records(BinaryLimitKind::Vertices, l.max_vertices, 1)?;
            let raw_bits = r.bytes(nb)?;
            let mut bits = vec_reserve(raw_bits.len())?;
            bits.extend_from_slice(raw_bits);
            let nc = r.limited_records(BinaryLimitKind::Vertices, l.max_vertices, 2)?;
            let expected = d
                .into_iter()
                .try_fold(1usize, |a, x| a.checked_mul(x as usize))
                .ok_or(PhysicsError::CapacityExceeded)?;
            if nc != expected {
                return Err(PhysicsError::BinaryMalformed);
            }
            let mut m = vec_reserve(nc)?;
            for _ in 0..nc {
                m.push(r.u16()?);
            }
            let mats = m.iter().any(|&x| x != 0).then_some(m);
            let mut grid = VoxelGrid3d::try_new(d, size.abs(), bits, mats)?;
            if size != size.abs() {
                grid = grid.scaled(Vec3::new(size.x.signum(), size.y.signum(), size.z.signum()))?;
            }
            Ok(Shape3d::Voxels(Arc::new(grid)))
        }
        9 => Ok(Shape3d::HalfSpace(HalfSpace3d {
            normal: v3r(r)?,
            offset: f32r(r)?,
        })),
        10 => Ok(Shape3d::TaperedCapsule(TaperedCapsule3d {
            a: v3r(r)?,
            b: v3r(r)?,
            radius_a: f32r(r)?,
            radius_b: f32r(r)?,
        })),
        11 => Ok(Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(
            f32r(r)?,
            f32r(r)?,
            f32r(r)?,
            f32r(r)?,
        )?)),
        12 if allow_offset_com => {
            let offset = v3r(r)?;
            let inner = decode_geometry(r, l, allow_scaled, false)?;
            Ok(Shape3d::OffsetCenterOfMass(Arc::new(
                OffsetCenterOfMassShape3d::try_new(Arc::new(inner), offset)?,
            )))
        }
        13 => Ok(Shape3d::Empty(EmptyShape3d::try_new(v3r(r)?)?)),
        _ => Err(PhysicsError::BinaryMalformed),
    }
}
pub(in crate::world) fn encode_desc(
    w: &mut BinaryWriter<'_>,
    d: &ShapeDesc3d,
    table: &mut ShapeTable,
) -> Result<(), PhysicsError> {
    tfw(w, d.local_transform)?;
    for x in [
        d.twist_resistance,
        d.density,
        d.friction,
        d.restitution,
        d.rolling_resistance,
        d.tangent_speed,
    ] {
        f32w(w, x)?;
    }
    w.u8(d.friction_combine_rule as u8)?;
    w.u8(d.restitution_combine_rule as u8)?;
    w.u32(d.filter.memberships)?;
    w.u32(d.filter.filters)?;
    w.u8(d.is_sensor as u8)?;
    w.u8(d.enable_hit_events as u8)?;
    w.u64(d.user_data)?;
    table.write(w, &d.shape)
}
pub(in crate::world) fn decode_desc(
    r: &mut BinaryReader<'_>,
    l: BinaryLimits,
    table: &[Shape3d],
) -> Result<ShapeDesc3d, PhysicsError> {
    let local_transform = tfr(r)?;
    let twist_resistance = f32r(r)?;
    let density = f32r(r)?;
    let friction = f32r(r)?;
    let restitution = f32r(r)?;
    let rolling_resistance = f32r(r)?;
    let tangent_speed = f32r(r)?;
    let friction_combine_rule =
        CoefficientCombineRule::from_u8(r.u8()?).ok_or(PhysicsError::BinaryMalformed)?;
    let restitution_combine_rule =
        CoefficientCombineRule::from_u8(r.u8()?).ok_or(PhysicsError::BinaryMalformed)?;
    let filter = CollisionFilter {
        memberships: r.u32()?,
        filters: r.u32()?,
    };
    let is_sensor = flag(r)?;
    let enable_hit_events = flag(r)?;
    let user_data = r.u64()?;
    let shape = read_ref(r, l, table)?;
    let d = ShapeDesc3d {
        shape,
        local_transform,
        twist_resistance,
        density,
        friction,
        restitution,
        friction_combine_rule,
        restitution_combine_rule,
        rolling_resistance,
        tangent_speed,
        filter,
        is_sensor,
        enable_hit_events,
        user_data,
    };
    d.shape.validate()?;
    Ok(d)
}

// Preflight the BARYXMSH v1 section directory before the verified loader
// allocates its vertex, triangle, original-ID and ghost arrays.
fn mesh_limits(bytes: &[u8], l: BinaryLimits) -> Res {
    let mut r = BinaryReader::new(bytes);
    r.bytes(48)?;
    let n = r.u32()? as usize;
    check((7..=8).contains(&n))?;
    for (i, width) in [12, 12, 4, 12, 3, 128, 44, 36]
        .into_iter()
        .take(n)
        .enumerate()
    {
        r.bytes(8)?;
        let len = r.u32()? as usize;
        r.u32()?;
        let max = match i {
            0 => l.max_vertices,
            5 => l.max_triangles.saturating_mul(2),
            _ => l.max_triangles,
        };
        let kind = if i == 0 {
            BinaryLimitKind::Vertices
        } else {
            BinaryLimitKind::Triangles
        };
        check_limit(kind, len / width, max)?;
    }
    Ok(())
}

// Lookup only. IDs and bytes follow first encounter, independent of allocation order.
#[derive(Default)]
pub(in crate::world) struct ShapeTable {
    lookup: alloc::collections::BTreeMap<usize, u32>,
    data: Vec<u8>,
}
impl ShapeTable {
    pub(super) fn write(&mut self, w: &mut BinaryWriter<'_>, shape: &Shape3d) -> Res {
        let addr = match shape {
            Shape3d::ConvexHull(a) => Arc::as_ptr(a) as usize,
            Shape3d::TriMesh(a) => Arc::as_ptr(a) as usize,
            Shape3d::HeightField(a) => Arc::as_ptr(a) as usize,
            Shape3d::Voxels(a) => Arc::as_ptr(a) as usize,
            Shape3d::Scaled(a) => Arc::as_ptr(a) as usize,
            Shape3d::OffsetCenterOfMass(a) => Arc::as_ptr(a) as usize,
            _ => {
                w.u32(u32::MAX)?;
                return encode_shape(w, shape);
            }
        };
        let next = u32::try_from(self.lookup.len()).map_err(|_| BAD)?;
        let id = *self.lookup.entry(addr).or_insert(next);
        if id == next {
            encode_shape(&mut BinaryWriter::new(&mut self.data), shape)?;
        }
        w.u32(id)
    }
    pub(super) fn bytes(self) -> Res<Vec<u8>> {
        let mut out = Vec::new();
        let mut w = BinaryWriter::new(&mut out);
        w.u64(self.lookup.len() as u64)?;
        w.bytes(&self.data)?;
        Ok(out)
    }
}
pub(super) fn read_table(data: &[u8], l: BinaryLimits) -> Res<Vec<Shape3d>> {
    let r = &mut BinaryReader::new(data);
    let n = r.limited_records(BinaryLimitKind::Shapes, l.max_shapes, 16)?;
    let mut table = vec_reserve(n)?;
    for _ in 0..n {
        let shape = decode_shape(r, l)?;
        shape.validate()?;
        table.push(shape);
    }
    check(r.remaining() == 0)?;
    Ok(table)
}
pub(super) fn read_ref(
    r: &mut BinaryReader<'_>,
    l: BinaryLimits,
    table: &[Shape3d],
) -> Res<Shape3d> {
    match r.u32()? {
        u32::MAX => decode_shape(r, l),
        i => table.get(i as usize).cloned().ok_or(BAD),
    }
}
