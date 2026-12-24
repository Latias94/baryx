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
    }
    Ok(())
}
pub(super) fn decode_shape(
    r: &mut BinaryReader<'_>,
    l: BinaryLimits,
) -> Result<Shape3d, PhysicsError> {
    decode_geometry(r, l, None)
}
// ScaledShape3d exposes the baked geometry. Recover a preimage of each
// rounded product before cooking it once, including mirrored winding.
fn decode_geometry(r: &mut BinaryReader<'_>, l: BinaryLimits, scale: Option<Vec3>) -> Res<Shape3d> {
    let factor = scale.unwrap_or(Vec3::splat(1.));
    let mirrored = (factor.x < 0.) ^ (factor.y < 0.) ^ (factor.z < 0.);
    let point = |p: Vec3| Vec3::new(p.x / factor.x, p.y / factor.y, p.z / factor.z);
    let radius = |v: f32| v / factor.x.abs();
    match r.u32()? {
        0 => Ok(Shape3d::Sphere(Sphere3d {
            center: point(v3r(r)?),
            radius: radius(f32r(r)?),
        })),
        1 => Ok(Shape3d::Box(Box3d {
            half_extents: {
                let v = v3r(r)?;
                check(v == v.abs())?;
                point(v).abs()
            },
        })),
        2 => Ok(Shape3d::Cylinder(Cylinder3d {
            radius: radius(f32r(r)?),
            half_height: f32r(r)? / factor.y.abs(),
        })),
        3 => Ok(Shape3d::Capsule(Capsule3d {
            a: point(v3r(r)?),
            b: point(v3r(r)?),
            radius: radius(f32r(r)?),
        })),
        4 => {
            let rad = radius(f32r(r)?);
            let n = records(r, l.max_vertices, 12)?;
            let mut p = vec_reserve(n)?;
            for _ in 0..n {
                p.push(point(v3r(r)?));
            }
            if n == 8
                && rad == 0.
                && let Ok(h) = ConvexHull3d::from_box(p[7])
                && h.vertices() == p
            {
                return Ok(Shape3d::ConvexHull(Arc::new(h)));
            }
            Ok(Shape3d::ConvexHull(Arc::new(
                ConvexHull3d::try_from_points(&p, rad)?,
            )))
        }
        5 => {
            let len = count(r, l.max_total_bytes)?;
            let bytes = r.bytes(len)?;
            mesh_limits(bytes, l)?;
            let mesh = CookedMeshBlob::load_bytes(bytes)?;
            if scale.is_none() {
                return Ok(Shape3d::TriMesh(Arc::new(mesh)));
            }
            let v = mesh.vertices().iter().copied().map(point).collect();
            let g = mesh
                .ghost_halo()
                .iter()
                .map(|tri| {
                    let mut tri = tri.map(point);
                    if mirrored {
                        tri.swap(1, 2);
                    }
                    tri
                })
                .collect();
            // Restore input ordinals when the public scale constructor needs
            // to bake a new mesh. The cooker drops zero-area placeholder faces.
            let mut ix = vec_reserve(mesh.indices().len())?;
            for (i, &face) in mesh.indices().iter().enumerate() {
                let mut t = face;
                if mirrored {
                    t.swap(1, 2);
                }
                let original = mesh.original_subshape_id(i as u32).ok_or(BAD)? as usize;
                check(
                    original >= ix.len()
                        && original < l.max_triangles
                        && original < l.max_total_bytes / 12,
                )?;
                ix.try_reserve(original + 1 - ix.len())
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                ix.resize(original, [0; 3]);
                ix.push(t);
            }
            Ok(Shape3d::TriMesh(Arc::new(
                TriMesh3d::try_new_with_ghost_halo(v, ix, g)?,
            )))
        }
        6 => {
            let rows = r.u32()?;
            let cols = r.u32()?;
            let scale = point(v3r(r)?);
            let ns = records(r, l.max_vertices, 4)?;
            let mut h = vec_reserve(ns)?;
            for _ in 0..ns {
                h.push(f32r(r)?);
            }
            let nc = records(r, l.max_triangles, 4)?;
            let mut holes = vec![0u8; nc.div_ceil(8)];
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
            Ok(Shape3d::HeightField(Arc::new(HeightField3d::try_new(
                rows,
                cols,
                scale,
                h,
                holes,
                Some(mats),
            )?)))
        }
        7 if scale.is_none() => {
            let scale = v3r(r)?;
            check([scale.x, scale.y, scale.z].iter().all(|x| x.abs() >= 1e-4))?;
            Ok(Shape3d::Scaled(Arc::new(ScaledShape3d::try_new(
                decode_geometry(r, l, Some(scale))?,
                scale,
            )?)))
        }
        8 => {
            let d = [r.u32()?, r.u32()?, r.u32()?];
            let size = point(v3r(r)?);
            let nb = count(r, l.max_vertices)?;
            let bits = r.bytes(nb)?.to_vec();
            let nc = records(r, l.max_vertices, 2)?;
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
            a: point(v3r(r)?),
            b: point(v3r(r)?),
            radius_a: radius(f32r(r)?),
            radius_b: radius(f32r(r)?),
        })),
        _ => Err(PhysicsError::BinaryMalformed),
    }
}
pub(in crate::world) fn encode_desc(
    w: &mut BinaryWriter<'_>,
    d: &ShapeDesc3d,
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
    w.u32(d.filter.memberships)?;
    w.u32(d.filter.filters)?;
    w.u8(d.is_sensor as u8)?;
    w.u8(d.enable_hit_events as u8)?;
    w.u64(d.user_data)?;
    encode_shape(w, &d.shape)
}
pub(in crate::world) fn decode_desc(
    r: &mut BinaryReader<'_>,
    l: BinaryLimits,
) -> Result<ShapeDesc3d, PhysicsError> {
    let local_transform = tfr(r)?;
    let twist_resistance = f32r(r)?;
    let density = f32r(r)?;
    let friction = f32r(r)?;
    let restitution = f32r(r)?;
    let rolling_resistance = f32r(r)?;
    let tangent_speed = f32r(r)?;
    let filter = CollisionFilter {
        memberships: r.u32()?,
        filters: r.u32()?,
    };
    let is_sensor = flag(r)?;
    let enable_hit_events = flag(r)?;
    let user_data = r.u64()?;
    let shape = decode_shape(r, l)?;
    let d = ShapeDesc3d {
        shape,
        local_transform,
        twist_resistance,
        density,
        friction,
        restitution,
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
        if len / width > max {
            return Err(PhysicsError::CapacityExceeded);
        }
    }
    Ok(())
}
