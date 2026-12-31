//! Fuzz targets for untrusted `TriMesh3d` cooking/queries/splitting and `VoxelGrid3d` +
//! `VoxelBoundaryHalo3d` mutation/world-attachment pipelines.

use std::sync::Arc;

use baryx_3d::{
    BodyDesc3d, Box3d, Capsule3d, CookedMeshBlob, Cylinder3d, DigestMode, Quat, QueryFilter3d,
    Ray3d, ScaledShape3d, Shape3d, ShapeDesc3d, Sphere3d, Transform3, TriMesh3d, Vec3,
    VoxelBoundaryHalo3d, VoxelGrid3d, World3d,
};
use baryx_foundation::simd::SimdMode;
use baryx_geom3d::{
    BackFaceMode, Plane3, TriangleBvh3d, cast_shape_3d, collide_shape_trimesh_3d,
    collide_shapes_3d, raycast_shape_3d, split_mesh_by_plane_3d, try_project_point_3d,
};

use crate::{SeedRng, mutate_and_fuzz};

const OTHER_MODES: &[SimdMode] = &[
    SimdMode::Wide4,
    #[cfg(target_arch = "x86_64")]
    SimdMode::Avx2,
    SimdMode::Auto,
];

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn u16(&mut self) -> Option<u16> {
        let slice = self.data.get(self.pos..self.pos + 2)?;
        self.pos += 2;
        Some(u16::from_le_bytes([slice[0], slice[1]]))
    }

    fn raw_f32(&mut self) -> Option<f32> {
        let slice = self.data.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn small_f32(&mut self, scale: f32) -> f32 {
        match self.u8() {
            Some(b) => ((b as f32 / 255.0) * 2.0 - 1.0) * scale,
            None => 0.0,
        }
    }

    fn raw_vec3(&mut self) -> Option<Vec3> {
        Some(Vec3::new(self.raw_f32()?, self.raw_f32()?, self.raw_f32()?))
    }

    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let out = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(out)
    }
}

/// Fuzz target 9: hostile/degenerate `TriMesh3d` cooking, `CookedMeshBlob` roundtrip,
/// `TriangleBvh3d` raycasts, collision/sweep queries, scaling, and `split_mesh_by_plane_3d`.
pub fn fuzz_trimesh_cook(data: &[u8]) {
    let mut r = ByteReader::new(data);
    // Keep the expensive terrain path rare and independent of arbitrary index validity.
    if data.starts_with(b"AX") {
        return axial_grid(&data[2..]);
    }
    let Some(flags) = r.u8() else { return };
    let Some(v_raw) = r.u8() else { return };
    let Some(t_raw) = r.u8() else { return };
    let Some(scale_mode) = r.u8() else { return };

    // Keep counts bounded so libFuzzer stays well above 1k exec/s even on worst-case meshes.
    let v_count = (v_raw as usize) % 48;
    let t_count = (t_raw as usize) % 64;

    let mut verts = Vec::with_capacity(v_count);
    let use_raw_floats = (flags & 1) != 0;
    for _ in 0..v_count {
        if use_raw_floats {
            let Some(v) = r.raw_vec3() else { break };
            verts.push(v);
        } else {
            if r.remaining() < 3 {
                break;
            }
            verts.push(Vec3::new(
                r.small_f32(10.0),
                r.small_f32(10.0),
                r.small_f32(10.0),
            ));
        }
    }

    let mut indices = Vec::with_capacity(t_count);
    let allow_oob = (flags & 2) != 0;
    for _ in 0..t_count {
        let (Some(a), Some(b), Some(c)) = (r.u8(), r.u8(), r.u8()) else {
            break;
        };
        let map = |x: u8| -> u32 {
            if allow_oob || verts.is_empty() {
                u32::from(x)
            } else {
                u32::from(x) % (verts.len() as u32)
            }
        };
        indices.push([map(a), map(b), map(c)]);
    }

    // 1. Test `TriangleBvh3d` raw picking path with arbitrary f32 arrays.
    let f32_verts: Vec<[f32; 3]> = verts.iter().map(|v| [v.x, v.y, v.z]).collect();
    if let Ok(tbvh) = TriangleBvh3d::from_f32_arrays(&f32_verts, &indices) {
        let origin = Vec3::new(r.small_f32(12.0), r.small_f32(12.0), r.small_f32(12.0));
        let dir =
            Vec3::new(r.small_f32(1.0), r.small_f32(1.0), r.small_f32(1.0)).normalize_or_zero();
        let ray = Ray3d {
            origin,
            dir: if dir == Vec3::ZERO { -Vec3::Y } else { dir },
            max_t: 40.0,
        };
        for bf in [BackFaceMode::DoubleSided, BackFaceMode::Cull] {
            let h_s = tbvh.raycast_closest(ray, bf, SimdMode::Scalar4);
            for &mode in OTHER_MODES {
                assert_eq!(
                    h_s,
                    tbvh.raycast_closest(ray, bf, mode),
                    "TriangleBvh3d {mode:?}"
                );
            }
            if let Some(h) = h_s {
                assert!(h.t.is_finite() && h.precise_t.is_finite() && h.normal.is_finite());
            }
        }
    }

    // 2. Test `split_mesh_by_plane_3d` (both capped & uncapped) when indices are in bounds.
    if !verts.is_empty()
        && !indices.is_empty()
        && verts.iter().all(|v| v.is_finite())
        && indices
            .iter()
            .all(|tri| tri.iter().all(|&i| (i as usize) < verts.len()))
    {
        let n = Vec3::new(r.small_f32(1.0), r.small_f32(1.0), r.small_f32(1.0)).normalize_or_zero();
        if n != Vec3::ZERO {
            let plane = Plane3 {
                normal: n,
                offset: r.small_f32(5.0),
            };
            let (pos_m, neg_m) = split_mesh_by_plane_3d(&verts, &indices, plane, (flags & 4) != 0);
            for m in [&pos_m, &neg_m] {
                for v in &m.vertices {
                    assert!(
                        v.is_finite(),
                        "split_mesh_by_plane_3d produced non-finite vertex"
                    );
                }
                for tri in &m.indices {
                    for &idx in tri {
                        assert!((idx as usize) < m.vertices.len());
                    }
                }
            }
        }
    }

    // 3. Test `TriMesh3d::try_new`, cooking roundtrip, scaling, queries, and narrowphase.
    let mesh = match TriMesh3d::try_new(verts, indices) {
        Ok(m) => m,
        Err(_) => return,
    };
    let bf = if (flags & 8) != 0 {
        BackFaceMode::Cull
    } else {
        BackFaceMode::DoubleSided
    };
    let mesh = mesh.with_back_face_mode(bf);

    let blob = CookedMeshBlob::cook(&mesh);
    let loaded = CookedMeshBlob::load_bytes(blob.to_bytes())
        .expect("freshly cooked TriMesh3d blob must load cleanly");
    assert_eq!(loaded.indices(), mesh.indices());
    assert_eq!(loaded.vertices(), mesh.vertices());
    assert_eq!(loaded.back_face_mode(), BackFaceMode::CollideWithBackFaces);
    let loaded = blob
        .load_with_back_face_mode(bf)
        .expect("load_with_back_face_mode must succeed");
    assert_eq!(loaded.back_face_mode(), bf);

    // Exercise positive, mirrored negative, and hostile scales.
    let scale = match scale_mode % 5 {
        0 => Vec3::ONE,
        1 => Vec3::new(-1.0, 1.5, 0.75),
        2 => Vec3::new(-0.5, -0.5, -0.5),
        3 => Vec3::new(0.0, 1.0, 1.0),      // degenerate -> expect Err
        _ => Vec3::new(f32::NAN, 1.0, 1.0), // hostile -> expect Err
    };
    let mesh_arc = Arc::new(loaded);
    let shape_mesh = match ScaledShape3d::try_new(Shape3d::TriMesh(mesh_arc.clone()), scale) {
        Ok(sc) => Shape3d::Scaled(Arc::new(sc)),
        Err(_) => Shape3d::TriMesh(mesh_arc),
    };

    let q_origin = Vec3::new(r.small_f32(8.0), r.small_f32(8.0), r.small_f32(8.0));
    let q_dir = Vec3::new(r.small_f32(1.0), r.small_f32(1.0), r.small_f32(1.0)).normalize_or_zero();
    let ray = Ray3d {
        origin: q_origin,
        dir: if q_dir == Vec3::ZERO { -Vec3::Y } else { q_dir },
        max_t: 30.0,
    };
    let r_s = raycast_shape_3d(&shape_mesh, Transform3::IDENTITY, ray, SimdMode::Scalar4);
    for &mode in OTHER_MODES {
        assert_eq!(
            r_s,
            raycast_shape_3d(&shape_mesh, Transform3::IDENTITY, ray, mode),
            "mesh ray {mode:?}"
        );
    }

    let proj = try_project_point_3d(
        &shape_mesh,
        Transform3::IDENTITY,
        q_origin,
        SimdMode::Scalar4,
    );
    if let Some(p) = proj {
        assert!(p.point.is_finite() && p.distance.is_finite());
    }

    let probe = match (flags >> 4) % 4 {
        0 => Shape3d::Sphere(Sphere3d::try_new(0.35).unwrap()),
        1 => Shape3d::Box(Box3d::try_new(Vec3::new(0.3, 0.25, 0.35)).unwrap()),
        2 => Shape3d::Capsule(Capsule3d::try_vertical(0.3, 0.2).unwrap()),
        _ => Shape3d::Cylinder(Cylinder3d::try_new(0.3, 0.25).unwrap()),
    };
    let probe_tf = Transform3 {
        p: Vec3::new(r.small_f32(5.0), r.small_f32(5.0), r.small_f32(5.0)),
        q: Quat::from_axis_angle(Vec3::Y, r.small_f32(core::f32::consts::PI)),
    };
    let mut m_s = Vec::new();
    let mut m_w = Vec::new();
    collide_shape_trimesh_3d(
        &probe,
        probe_tf,
        &mesh,
        Transform3::IDENTITY,
        0.02,
        SimdMode::Scalar4,
        &mut m_s,
    );
    collide_shape_trimesh_3d(
        &probe,
        probe_tf,
        &mesh,
        Transform3::IDENTITY,
        0.02,
        SimdMode::Wide4,
        &mut m_w,
    );
    assert_eq!(
        m_s.len(),
        m_w.len(),
        "TriMesh3d Scalar4 vs Wide4 manifold count mismatch"
    );
    for (ms, mw) in m_s.iter().zip(&m_w) {
        assert_eq!(ms.point_count, mw.point_count);
        assert_eq!(ms.normal.x.to_bits(), mw.normal.x.to_bits());
        assert_eq!(ms.normal.y.to_bits(), mw.normal.y.to_bits());
        assert_eq!(ms.normal.z.to_bits(), mw.normal.z.to_bits());
        assert!(ms.normal.is_finite());
        for (ps, pw) in ms.points().iter().zip(mw.points()) {
            assert!(
                ps.separation.is_finite()
                    && ps.local_anchor_a.is_finite()
                    && ps.local_anchor_b.is_finite()
            );
            assert_eq!(ps.separation.to_bits(), pw.separation.to_bits());
            assert_eq!(ps.local_anchor_a.x.to_bits(), pw.local_anchor_a.x.to_bits());
            assert_eq!(ps.local_anchor_a.y.to_bits(), pw.local_anchor_a.y.to_bits());
            assert_eq!(ps.local_anchor_a.z.to_bits(), pw.local_anchor_a.z.to_bits());
            assert_eq!(ps.local_anchor_b.x.to_bits(), pw.local_anchor_b.x.to_bits());
            assert_eq!(ps.local_anchor_b.y.to_bits(), pw.local_anchor_b.y.to_bits());
            assert_eq!(ps.local_anchor_b.z.to_bits(), pw.local_anchor_b.z.to_bits());
        }
    }

    let cast = |mode| {
        cast_shape_3d(
            &probe,
            probe_tf,
            ray.dir * 10.,
            &shape_mesh,
            Transform3::IDENTITY,
            1.0,
            mode,
        )
    };
    let sweep = cast(SimdMode::Scalar4);
    for &mode in OTHER_MODES {
        assert_eq!(sweep, cast(mode), "mesh sweep {mode:?}");
    }
    if let Some(hit) = sweep {
        assert!(
            hit.fraction.is_finite()
                && hit.witness_query.is_finite()
                && hit.witness_target.is_finite()
        );
    }
}

/// Fuzz target 10: arbitrary `VoxelGrid3d` + `VoxelBoundaryHalo3d` (faces + 12 edges) +
/// incremental cell/halo edits + mirrored scaling + live `World3d` step/binary invariants.
pub fn fuzz_voxel_grid_ops(data: &[u8]) {
    let mut r = ByteReader::new(data);
    let Some(dx_raw) = r.u8() else { return };
    let Some(dy_raw) = r.u8() else { return };
    let Some(dz_raw) = r.u8() else { return };
    let Some(flags) = r.u8() else { return };

    // Allow 0 on occasion to exercise empty-dim validation, otherwise clamp to 1..=8 (max 512 cells).
    let dim = |b: u8| -> u32 { if b == 0 { 0 } else { u32::from((b % 8) + 1) } };
    let dims = [dim(dx_raw), dim(dy_raw), dim(dz_raw)];
    let voxel_size = match flags & 3 {
        0 => Vec3::ONE,
        1 => Vec3::new(0.5, 0.25, 1.0),
        2 => Vec3::new(0.0, 1.0, 1.0),      // invalid -> expect Err
        _ => Vec3::new(f32::NAN, 1.0, 1.0), // invalid -> expect Err
    };

    let total_cells = (dims[0] as usize)
        .saturating_mul(dims[1] as usize)
        .saturating_mul(dims[2] as usize);
    let occ_bytes = total_cells.div_ceil(8);
    let mut occ = vec![0u8; occ_bytes];
    if let Some(src) = r.bytes(occ_bytes.min(r.remaining())) {
        occ[..src.len()].copy_from_slice(src);
    }

    let materials = if (flags & 4) != 0 && total_cells > 0 {
        let mut mats = Vec::with_capacity(total_cells);
        for _ in 0..total_cells {
            mats.push(r.u16().unwrap_or(0) % 16);
        }
        Some(mats)
    } else {
        None
    };

    // Build optional boundary halo (with or without 12 diagonal edges).
    let halo = if (flags & 8) != 0 && dims[0] > 0 && dims[1] > 0 && dims[2] > 0 {
        let mut h = if (flags & 16) != 0 {
            VoxelBoundaryHalo3d::try_empty_with_edges(dims).unwrap()
        } else {
            VoxelBoundaryHalo3d::try_empty(dims).unwrap()
        };
        let mut face_edits = 0usize;
        while face_edits < 16 && r.remaining() >= 4 {
            let face = r.u8().unwrap() % 6;
            let u = u32::from(r.u8().unwrap());
            let v = u32::from(r.u8().unwrap());
            let solid = (r.u8().unwrap() & 1) != 0;
            let _ = h.set_face_solid(face, u, v, solid);
            face_edits += 1;
        }
        if (flags & 16) != 0 {
            for edge in 0..12u8 {
                let Some(coord) = r.u8() else { break };
                let _ = h.set_edge_solid(edge, u32::from(coord), (coord & 1) != 0);
            }
        }
        Some(h)
    } else {
        None
    };

    let mut grid =
        match VoxelGrid3d::try_new_with_boundary_halo(dims, voxel_size, occ, materials, halo) {
            Ok(g) => g,
            Err(_) => return,
        };

    // Structural voxel invariants: zero exposed surface => empty local AABB.
    if !grid.has_exposed_surface() {
        assert!(!grid.local_aabb().intersects(grid.local_aabb()));
    } else {
        assert!(grid.local_aabb().min.is_finite() && grid.local_aabb().max.is_finite());
    }

    // Apply in-place cell edits directly on the standalone grid first.
    let mut edits = Vec::new();
    let edit_count = r.u8().unwrap_or(0) as usize % 12;
    for _ in 0..edit_count {
        let (Some(x), Some(y), Some(z), Some(val)) = (r.u8(), r.u8(), r.u8(), r.u8()) else {
            break;
        };
        edits.push((
            [
                u32::from(x) % dims[0].max(1),
                u32::from(y) % dims[1].max(1),
                u32::from(z) % dims[2].max(1),
            ],
            (val & 1) != 0,
        ));
    }
    let _ = grid.try_modify_cells(&edits);
    if !grid.has_exposed_surface() {
        assert!(!grid.local_aabb().intersects(grid.local_aabb()));
    }

    // Test mirrored scaling & standalone collision/raycast parity.
    let grid_arc = Arc::new(grid);
    let shape = if (flags & 32) != 0 {
        match ScaledShape3d::try_new(Shape3d::Voxels(grid_arc.clone()), Vec3::new(-1.0, 1.0, 1.0)) {
            Ok(sc) => Shape3d::Scaled(Arc::new(sc)),
            Err(_) => Shape3d::Voxels(grid_arc.clone()),
        }
    } else {
        Shape3d::Voxels(grid_arc.clone())
    };
    let ray = Ray3d {
        origin: Vec3::new(r.small_f32(6.0), r.small_f32(6.0), r.small_f32(6.0)),
        dir: Vec3::new(0.6, -0.8, 0.0),
        max_t: 25.0,
    };
    let reference = raycast_shape_3d(&shape, Transform3::IDENTITY, ray, SimdMode::Scalar4);
    for &mode in OTHER_MODES {
        assert_eq!(
            reference,
            raycast_shape_3d(&shape, Transform3::IDENTITY, ray, mode)
        );
    }
    let ball = Shape3d::Sphere(Sphere3d::try_new(0.45).unwrap());
    let ball_tf = Transform3 {
        p: Vec3::new(
            (dims[0] as f32) * voxel_size.x * 0.5,
            (dims[1] as f32) * voxel_size.y + 0.3,
            (dims[2] as f32) * voxel_size.z * 0.5,
        ),
        q: Quat::IDENTITY,
    };
    let m_s = collide_shapes_3d(
        &ball,
        ball_tf,
        &shape,
        Transform3::IDENTITY,
        0.02,
        SimdMode::Scalar4,
    );
    let m_w = collide_shapes_3d(
        &ball,
        ball_tf,
        &shape,
        Transform3::IDENTITY,
        0.02,
        SimdMode::Wide4,
    );
    assert_eq!(m_s.point_count, m_w.point_count);
    assert_eq!(m_s.normal.x.to_bits(), m_w.normal.x.to_bits());
    assert_eq!(m_s.normal.y.to_bits(), m_w.normal.y.to_bits());
    assert_eq!(m_s.normal.z.to_bits(), m_w.normal.z.to_bits());
    for (ps, pw) in m_s.points().iter().zip(m_w.points()) {
        assert!(ps.separation.is_finite() && ps.local_anchor_a.is_finite());
        assert_eq!(ps.separation.to_bits(), pw.separation.to_bits());
        assert_eq!(ps.local_anchor_a.x.to_bits(), pw.local_anchor_a.x.to_bits());
        assert_eq!(ps.local_anchor_a.y.to_bits(), pw.local_anchor_a.y.to_bits());
        assert_eq!(ps.local_anchor_a.z.to_bits(), pw.local_anchor_a.z.to_bits());
    }

    // Mount into a live `World3d`, mutate cells/halo in-world, step, roundtrip binary, validate!
    let mut world = World3d::new();
    let host = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let sid = world
        .attach_shape(host, ShapeDesc3d::new(Shape3d::Voxels(grid_arc)))
        .unwrap();
    let dyn_b = world
        .create_body(BodyDesc3d::dynamic_at(ball_tf.p))
        .unwrap();
    world.attach_shape(dyn_b, ShapeDesc3d::new(ball)).unwrap();
    world.validate_invariants().unwrap();

    world.step(1.0 / 60.0).unwrap();
    world.validate_invariants().unwrap();

    // Mutate cells & halo live inside the world (including transitioning empty <-> non-empty!).
    if !edits.is_empty() {
        let flipped: Vec<_> = edits.iter().map(|&(c, v)| (c, !v)).collect();
        let next_halo = if (flags & 64) != 0 {
            Some(VoxelBoundaryHalo3d::try_empty_with_edges(dims).unwrap())
        } else {
            None
        };
        world
            .modify_voxel_cells_with_halo(sid, &flipped, next_halo)
            .expect("in-bounds live voxel cell edit must succeed");
        if let Some(Shape3d::Voxels(updated)) = world.shape(sid).map(|d| &d.shape) {
            for &(cell, expected) in &flipped {
                // Compare against the last write for `cell` in `flipped`.
                let final_val = flipped
                    .iter()
                    .rev()
                    .find(|&&(c, _)| c == cell)
                    .map(|&(_, v)| v)
                    .unwrap_or(expected);
                assert_eq!(updated.is_solid(cell[0], cell[1], cell[2]), final_val);
            }
        }
        world.validate_invariants().unwrap();
    }

    // Also test sealing/unsealing with `set_voxel_boundary_halo`.
    let mut seal = VoxelBoundaryHalo3d::try_empty(dims).unwrap();
    if (flags & 128) != 0 {
        for f in 0..6u8 {
            if let Some((du, dv)) = VoxelBoundaryHalo3d::face_dims(dims, f) {
                for u in 0..du {
                    for v in 0..dv {
                        seal.set_face_solid(f, u, v, true).unwrap();
                    }
                }
            }
        }
    }
    world
        .set_voxel_boundary_halo(sid, Some(seal))
        .expect("matching-dimension boundary halo update must succeed");
    world.validate_invariants().unwrap();

    world.sync_queries().unwrap();
    let _ = world.cast_ray(ray, QueryFilter3d::ALL);
    world.step(1.0 / 60.0).unwrap();
    world.validate_invariants().unwrap();

    let mut wire = Vec::new();
    world.encode_binary_state(&mut wire).unwrap();
    let expected = world.state_digest(DigestMode::ExactInternal).unwrap();
    let mut restored = World3d::new();
    restored.decode_binary_state(&wire).unwrap();
    restored.validate_invariants().unwrap();
    assert_eq!(
        restored.state_digest(DigestMode::ExactInternal).unwrap(),
        expected
    );
}

/// Deterministic seed harness for `trimesh_cook`.
pub fn run_seed_harness_trimesh_cook() {
    fuzz_trimesh_cook(b"AX\x81\x22\xff\x00");
    let mut rng = SeedRng(0x5EED_0009);
    let mut seed = vec![0u8; 320];
    // Structured cube/sliver seed + mutated random fuzzing.
    seed[0] = 0b0000_0100; // small_f32, in-bounds, cap_cut
    seed[1] = 12; // 12 verts
    seed[2] = 18; // 18 tris
    for b in &mut seed[4..] {
        *b = (rng.next_u64() & 0xFF) as u8;
    }
    mutate_and_fuzz(&seed, &mut rng, fuzz_trimesh_cook);

    // Pure random byte streams (including raw f32 NaN/Inf/subnormal and OOB indices).
    let mut buf = vec![0u8; 512];
    for _ in 0..crate::fuzz_iters(192) {
        rng.fill_bytes(&mut buf);
        fuzz_trimesh_cook(&buf);
    }
}

/// Deterministic seed harness for `voxel_grid_ops`.
pub fn run_seed_harness_voxel_grid_ops() {
    let mut rng = SeedRng(0x5EED_000A);
    let mut buf = vec![0u8; 512];
    for i in 0..crate::fuzz_iters(192) {
        rng.fill_bytes(&mut buf);
        if i % 4 == 0 {
            // Force valid small grid with halo + sealed transitions.
            buf[0] = 3;
            buf[1] = 3;
            buf[2] = 3;
            buf[3] = (buf[3] & !3) | (i as u8 & 1);
        }
        fuzz_voxel_grid_ops(&buf);
    }
}

// Four triangles per packet. A 64 x 32 grid reaches the 1024-packet axial table.
fn axial_grid(data: &[u8]) {
    let byte = |i: usize| data.get(i % data.len().max(1)).copied().unwrap_or(128);
    let mut vertices = Vec::with_capacity(65 * 33);
    let mut indices = Vec::with_capacity(4096);
    for z in 0..=32 {
        for x in 0..=64 {
            let i = z * 65 + x;
            vertices.push(Vec3::new(
                x as f32,
                f32::from(byte(i as usize)) / 1024.,
                z as f32,
            ));
            if x < 64 && z < 32 {
                indices.extend([[i, i + 65, i + 1], [i + 1, i + 65, i + 66]]);
            }
        }
    }
    let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
    assert_eq!(mesh.indices().len(), 4096);
    let terrain = Shape3d::TriMesh(Arc::new(mesh));
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap());
    let origin = Vec3::new(
        1. + f32::from(byte(0)) * 0.24,
        2.,
        1. + f32::from(byte(1)) * 0.115,
    );
    let query = |mode| {
        let ray = Ray3d {
            origin,
            dir: -Vec3::Y,
            max_t: 4.,
        };
        let pose = Transform3 {
            p: origin,
            q: Quat::IDENTITY,
        };
        (
            raycast_shape_3d(&terrain, Transform3::IDENTITY, ray, mode).unwrap(),
            cast_shape_3d(
                &sphere,
                pose,
                -Vec3::Y * 4.,
                &terrain,
                Transform3::IDENTITY,
                1.,
                mode,
            )
            .unwrap(),
        )
    };
    let expected = query(SimdMode::Scalar4);
    for &mode in OTHER_MODES {
        assert_eq!(expected, query(mode), "axial grid {mode:?}");
    }
}
