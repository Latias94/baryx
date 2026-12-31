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
            w.u8(u8::from(
                x.back_face_mode() == geom::BackFaceMode::CollideWithBackFaces,
            ))?;
            let blob = CookedMeshBlob::cook(x);
            w.u64(blob.to_bytes().len() as u64)?;
            w.bytes(blob.to_bytes())?;
        }
        Shape3d::HeightField(x) => {
            w.u32(6)?;
            w.u8(u8::from(
                x.back_face_mode() == geom::BackFaceMode::CollideWithBackFaces,
            ))?;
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
            let has_materials = x.has_nonzero_materials();
            let halo = x.boundary_halo().filter(|h| !h.is_all_empty());
            let has_halo_edges = halo.is_some_and(VoxelBoundaryHalo3d::has_nonzero_edges);
            let flags = u8::from(x.back_face_mode() == geom::BackFaceMode::CollideWithBackFaces)
                | (u8::from(has_materials) << 1)
                | (u8::from(halo.is_some()) << 2)
                | (u8::from(has_halo_edges) << 3);
            w.u8(flags)?;
            for n in x.dims() {
                w.u32(n)?;
            }
            v3w(w, x.voxel_size())?;
            w.u64(x.occupied().len() as u64)?;
            w.bytes(x.occupied())?;
            if has_materials {
                let n = (u64::from(x.dims()[0]) * u64::from(x.dims()[1]) * u64::from(x.dims()[2]))
                    as usize;
                w.u64(n as u64)?;
                for z in 0..x.dims()[2] {
                    for y in 0..x.dims()[1] {
                        for a in 0..x.dims()[0] {
                            w.u16(x.cell_material(a, y, z))?;
                        }
                    }
                }
            }
            if let Some(h) = halo {
                for face in h.faces() {
                    w.bytes(face)?;
                }
                if has_halo_edges && let Some(edges) = h.edges() {
                    for edge in edges {
                        w.bytes(edge)?;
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
    budget: &mut BinaryBudget,
) -> Result<Shape3d, PhysicsError> {
    decode_geometry(r, budget, true, true)
}
fn decode_geometry(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
    allow_scaled: bool,
    allow_offset_com: bool,
) -> Res<Shape3d> {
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
            let n = r.budget_records(budget, BinaryLimitKind::Vertices, 12)?;
            let mut p = vec_reserve(n)?;
            for _ in 0..n {
                p.push(v3r(r)?);
            }
            let idx_count = records(r, n.saturating_mul(6), 2)?;
            let mut indices = vec_reserve(idx_count)?;
            for _ in 0..idx_count {
                indices.push(r.u16()?);
            }
            let f_count = records(r, n.saturating_mul(6), 2)?;
            let tri_count = idx_count
                .checked_sub(
                    f_count
                        .checked_mul(2)
                        .ok_or(PhysicsError::CapacityExceeded)?,
                )
                .ok_or(PhysicsError::BinaryMalformed)?
                .max(f_count);
            budget.charge(BinaryLimitKind::Triangles, tri_count)?;
            let mut counts = vec_reserve(f_count)?;
            for _ in 0..f_count {
                counts.push(r.u16()?);
            }
            Ok(Shape3d::ConvexHull(Arc::new(
                ConvexHull3d::from_verified_topology(&p, &indices, &counts, rad)?,
            )))
        }
        5 => {
            let mode = back_face_mode(r)?;
            let len = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
            check_limit(
                BinaryLimitKind::TotalBytes,
                len,
                budget.limits().max_total_bytes,
            )?;
            let bytes = r.bytes(len)?;
            let mesh = CookedMeshBlob::load_embedded_bytes_with_budget(bytes, budget)?;
            Ok(Shape3d::TriMesh(Arc::new(mesh.with_back_face_mode(mode))))
        }
        6 => {
            let mode = back_face_mode(r)?;
            let rows = r.u32()?;
            let cols = r.u32()?;
            let scale = v3r(r)?;
            let ns = r.budget_records(budget, BinaryLimitKind::Vertices, 4)?;
            let mut h = vec_reserve(ns)?;
            for _ in 0..ns {
                h.push(f32r(r)?);
            }
            let nc = r.budget_records(budget, BinaryLimitKind::Triangles, 4)?;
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
            Ok(Shape3d::HeightField(Arc::new(hf.with_back_face_mode(mode))))
        }
        7 if allow_scaled => {
            let scale = v3r(r)?;
            let baked = decode_geometry(r, budget, false, allow_offset_com)?;
            Ok(Shape3d::Scaled(Arc::new(ScaledShape3d::from_baked(
                baked, scale,
            )?)))
        }
        8 => {
            let flags = r.u8()?;
            if flags & !0x0f != 0 || (flags & 0x08 != 0 && flags & 0x04 == 0) {
                return Err(PhysicsError::BinaryMalformed);
            }
            let mode = if flags & 0x01 != 0 {
                geom::BackFaceMode::CollideWithBackFaces
            } else {
                geom::BackFaceMode::IgnoreBackFaces
            };
            let has_materials = flags & 0x02 != 0;
            let has_halo = flags & 0x04 != 0;
            let has_halo_edges = flags & 0x08 != 0;
            let d = [r.u32()?, r.u32()?, r.u32()?];
            if d.contains(&0) {
                return Err(PhysicsError::InvalidParameter);
            }
            let size = v3r(r)?;
            let expected = d
                .into_iter()
                .try_fold(1usize, |a, x| a.checked_mul(x as usize))
                .ok_or(PhysicsError::CapacityExceeded)?;
            let expected_bits = expected.div_ceil(8);
            let nb_u64 = r.u64()?;
            let nb = usize::try_from(nb_u64).map_err(|_| PhysicsError::CapacityExceeded)?;
            budget.charge(BinaryLimitKind::Vertices, nb)?;
            if nb != expected_bits || nb > r.remaining() {
                return Err(PhysicsError::BinaryMalformed);
            }
            let raw_bits = r.bytes(nb)?;
            let mut bits = vec_reserve(raw_bits.len())?;
            bits.extend_from_slice(raw_bits);
            let mats = if has_materials {
                let nc = r.budget_records(budget, BinaryLimitKind::Vertices, 2)?;
                if nc != expected {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let mut m = vec_reserve(nc)?;
                for _ in 0..nc {
                    m.push(r.u16()?);
                }
                m.iter().any(|&x| x != 0).then_some(m)
            } else {
                None
            };
            let halo = if has_halo {
                let mut face_lens = [0usize; 6];
                let mut total_halo_bytes = 0usize;
                for (f, slot) in face_lens.iter_mut().enumerate() {
                    let len = VoxelBoundaryHalo3d::face_byte_len(d, f as u8)
                        .ok_or(PhysicsError::CapacityExceeded)?;
                    *slot = len;
                    total_halo_bytes = total_halo_bytes
                        .checked_add(len)
                        .ok_or(PhysicsError::CapacityExceeded)?;
                }
                let mut edge_lens = [0usize; 12];
                if has_halo_edges {
                    for (e, slot) in edge_lens.iter_mut().enumerate() {
                        let len = VoxelBoundaryHalo3d::edge_byte_len(d, e as u8)
                            .ok_or(PhysicsError::CapacityExceeded)?;
                        *slot = len;
                        total_halo_bytes = total_halo_bytes
                            .checked_add(len)
                            .ok_or(PhysicsError::CapacityExceeded)?;
                    }
                }
                budget.charge(BinaryLimitKind::Vertices, total_halo_bytes)?;
                if total_halo_bytes > r.remaining() {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let mut faces: [Vec<u8>; 6] = ::core::array::from_fn(|_| Vec::new());
                for (f, &len) in face_lens.iter().enumerate() {
                    let raw = r.bytes(len)?;
                    let mut buf = vec_reserve(len)?;
                    buf.extend_from_slice(raw);
                    faces[f] = buf;
                }
                if has_halo_edges {
                    let mut edges: [Vec<u8>; 12] = ::core::array::from_fn(|_| Vec::new());
                    for (e, &len) in edge_lens.iter().enumerate() {
                        let raw = r.bytes(len)?;
                        let mut buf = vec_reserve(len)?;
                        buf.extend_from_slice(raw);
                        edges[e] = buf;
                    }
                    Some(VoxelBoundaryHalo3d::try_from_faces_and_edges(
                        d, faces, edges,
                    )?)
                } else {
                    Some(VoxelBoundaryHalo3d::try_from_faces(d, faces)?)
                }
            } else {
                None
            };
            let mut grid =
                VoxelGrid3d::try_new_with_boundary_halo(d, size.abs(), bits, mats, halo)?;
            if size != size.abs() {
                grid = grid.scaled(Vec3::new(size.x.signum(), size.y.signum(), size.z.signum()))?;
            }
            Ok(Shape3d::Voxels(Arc::new(grid.with_back_face_mode(mode))))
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
            let inner = decode_geometry(r, budget, allow_scaled, false)?;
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
    // Bit 7 announces a nonzero fallback ID. Untagged descriptors keep their v1 bytes.
    w.u8(d.enable_hit_events as u8
        | ((d.enable_contact_hooks as u8) << 1)
        | (u8::from(d.material_id != 0) << 7))?;
    if d.material_id != 0 {
        w.u16(d.material_id)?;
    }
    w.u64(d.user_data)?;
    table.write(w, &d.shape)
}
pub(in crate::world) fn decode_desc(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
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
    let flags = r.u8()?;
    check(flags & 0x7c == 0)?;
    let enable_hit_events = flags & 1 != 0;
    let enable_contact_hooks = flags & 2 != 0;
    let material_id = if flags & 0x80 != 0 {
        let id = r.u16()?;
        check(id != 0)?;
        id
    } else {
        0
    };
    let user_data = r.u64()?;
    let shape = read_ref(r, budget, table)?;
    let d = ShapeDesc3d {
        material_id,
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
        enable_contact_hooks,
        user_data,
    };
    d.shape.validate()?;
    Ok(d)
}

fn back_face_mode(r: &mut BinaryReader<'_>) -> Res<geom::BackFaceMode> {
    Ok(if flag(r)? {
        geom::BackFaceMode::CollideWithBackFaces
    } else {
        geom::BackFaceMode::IgnoreBackFaces
    })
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
pub(super) fn read_table(data: &[u8], budget: &mut BinaryBudget) -> Res<Vec<Shape3d>> {
    let r = &mut BinaryReader::new(data);
    let n = r.limited_records(BinaryLimitKind::Shapes, budget.limits().max_shapes, 16)?;
    let mut table = vec_reserve(n)?;
    for _ in 0..n {
        let shape = decode_shape(r, budget)?;
        shape.validate()?;
        table.push(shape);
    }
    check(r.remaining() == 0)?;
    Ok(table)
}
pub(super) fn read_ref(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
    table: &[Shape3d],
) -> Res<Shape3d> {
    match r.u32()? {
        u32::MAX => decode_shape(r, budget),
        i => table.get(i as usize).cloned().ok_or(BAD),
    }
}

pub(super) fn decode_shape_order<P: WorldPos3>(r: &mut BinaryReader<'_>, s: &mut State<P>) -> Res {
    let count = s.ids.shape.live_count();
    let mut ranks = Vec::new();
    let has_suffix =
        baryx_core::binary::decode_shape_order_suffix(r, count, s.ids.shape.epoch(), &mut ranks)?;
    let mut live = 0usize;
    for i in 0..s.shapes.len() {
        let id = s.by_index(i as u32).id;
        if id.is_null() {
            continue;
        }
        if id.index as usize != i {
            return Err(PhysicsError::BinaryMalformed);
        }
        let rank = if has_suffix {
            *ranks.get(live).ok_or(PhysicsError::BinaryMalformed)?
        } else {
            (live + 1) as u32
        };
        live += 1;
        s.sensors.attach(id, u64::from(rank));
    }
    if live != count || (live as u64) > s.ids.shape.epoch() {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(())
}

#[test]
fn reject_noncanonical_shape_order() {
    let mut w = World3d::new();
    let id = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    for _ in 0..2 {
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap())),
        )
        .unwrap();
    }
    for pair in [[1u32, 2], [2, 2], [0, 1], [3, 1]] {
        let mut bytes = alloc::vec![1];
        bytes.extend(pair.map(u32::to_le_bytes).concat());
        assert_eq!(
            decode_shape_order(&mut BinaryReader::new(&bytes), &mut w.s),
            Err(PhysicsError::BinaryMalformed)
        );
    }
}

#[test]
fn shape_order_rejects_more_records_than_live_handles_in_world_frame() {
    let mut w = World3d::new();
    let id = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    for _ in 0..3 {
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap())),
        )
        .unwrap();
    }
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let kind = world_kind::<Vec3>();
    let frame = decode_frame_with_budget(
        &bytes,
        kind,
        &mut BinaryBudget::new(BinaryLimits::default()),
    )
    .unwrap();
    let (meta, state, out, assets, ..) = sections(frame.payload).unwrap();
    let mut state = state.to_vec();
    // Tick, gravity, config length and data, cutoff high word, one body pool.
    let shape_pool = 8 + 12 + 8 + baryx_core::binary::SOLVER_CONFIG_WIRE_SIZE + 4 + 16 + 4;
    state[shape_pool..shape_pool + 8].copy_from_slice(&4u64.to_le_bytes());
    state[shape_pool + 24..shape_pool + 28].copy_from_slice(&2u32.to_le_bytes());
    *state.last_mut().unwrap() = 1; // Explicit dense shape ranks.
    state.extend_from_slice(&2u32.to_le_bytes());
    state.extend_from_slice(&1u32.to_le_bytes());
    let mut payload = Vec::new();
    for (tag, version, data) in [
        (META, 1, meta),
        (STATE, 1, &state[..]),
        (SHAPETABLE, 1, assets),
        (OUTPUTS, 1, out),
    ] {
        append_section(&mut payload, tag, version, data).unwrap();
    }
    let mut hostile = Vec::new();
    encode_frame(&mut hostile, kind, frame.required_capabilities, &payload).unwrap();
    assert_eq!(
        w.decode_binary_state(&hostile),
        Err(PhysicsError::BinaryMalformed)
    );
}
