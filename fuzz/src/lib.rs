//! Shared panic-free fuzz entry points and deterministic seed-corpus harness for Baryx.

#![forbid(unsafe_code)]

// Compile the facade's actual command codecs and replay engine against the same
// two engine dependencies as the fuzz targets. The facade re-exports this core.
extern crate alloc;
extern crate self as baryx_core;
pub use baryx_2d::core::{
    CoefficientCombineRule, TransactionError, rollback, scheduler, solver_sets,
};
#[path = "../../src/recording/mod.rs"]
pub mod recording;

mod geom_cook;
mod stateful_world;

pub use geom_cook::{
    fuzz_trimesh_cook, fuzz_voxel_grid_ops, run_seed_harness_trimesh_cook,
    run_seed_harness_voxel_grid_ops,
};
pub use stateful_world::{
    fuzz_world2d_api_stateful, fuzz_world3d_api_stateful, run_seed_harness_world2d_api_stateful,
    run_seed_harness_world3d_api_stateful,
};

use std::io::Cursor;
use std::sync::Arc;

use baryx_2d::World2d;
use baryx_3d::{
    BodyDesc3d, Box3d, Capsule3d, ConvexHull3d, CookedMeshBlob, Cylinder3d, Quat, Shape3d,
    ShapeDesc3d, Sphere3d, Transform3, TriMesh3d, Vec3, World3d,
};
use baryx_foundation::{
    binary::{
        BinaryLimits, BodyDelta2d, BodyDelta3d, BodyDeltaFlags, ChunkedRecordingDecoder,
        DeltaFrame2d, DeltaFrame3d, DeltaLimits, DeltaPosition2d, DeltaPosition3d,
        DeltaQuantConfig, DeltaRotation3d, QuatPrecision, RecordingArchive, RecordingEncodeOptions,
        RecordingFrame, RecordingLimits, RecordingStepProfile, StreamChunkConfig,
        StreamingRecordingReader, StreamingRecordingWriter, WorldKind, compress_block,
        decode_delta_2d, decode_delta_3d, decode_delta_header, decode_recording,
        decode_recording_owned, decompress_block, encode_delta_2d, encode_delta_3d,
        encode_recording, encode_recording_with_options,
    },
    id::BodyId,
    math::{Rot2, Vec2},
    simd::SimdMode,
};
use baryx_geom3d::{closest_points, collide_convex_gjk_epa, collide_shapes_3d};
use baryx_vhacd::{CookedCompoundBlob, FillMode, VhacdParams, decompose_mesh};

/// Simple deterministic SplitMix64 generator for seed-corpus mutation outside `cargo-fuzz`.
#[derive(Copy, Clone, Debug)]
pub struct SeedRng(pub u64);

impl SeedRng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let w = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&w[..n]);
        }
    }
}

fn read_f32(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn read_vec3(bytes: &[u8]) -> Vec3 {
    Vec3::new(
        read_f32(&bytes[0..4]),
        read_f32(&bytes[4..8]),
        read_f32(&bytes[8..12]),
    )
}

/// Fuzz target 1: untrusted `BARYXWLD` binary decode for both 2D & 3D worlds.
pub fn fuzz_baryxwld_decode(data: &[u8]) {
    let mut w3 = World3d::new();
    if w3.decode_binary_state(data).is_ok() {
        w3.validate_invariants().unwrap();
        let mut re = Vec::new();
        let _ = w3.encode_binary_state(&mut re);
    }
    let mut w2 = World2d::new();
    if w2.decode_binary_state(data).is_ok() {
        w2.validate_invariants().unwrap();
        let mut re = Vec::new();
        let _ = w2.encode_binary_state(&mut re);
    }
}

/// Fuzz target 2: untrusted `BARYXMSH` cooked mesh verification & load.
pub fn fuzz_baryxmsh_decode(data: &[u8]) {
    if let Ok(mesh) = CookedMeshBlob::load_bytes(data) {
        assert!(!mesh.indices().is_empty());
        let recooked = CookedMeshBlob::cook(&mesh);
        let _ = CookedMeshBlob::load_bytes(recooked.to_bytes());
    }
}

/// Fuzz target 3: arbitrary / degenerate point clouds fed to `ConvexHull3d::try_from_points`.
pub fn fuzz_convex_hull_points(data: &[u8]) {
    if data.len() < 4 {
        return;
    }
    let raw_radius = read_f32(&data[0..4]);
    let radius = if raw_radius.is_finite() && (0.0..=10.0).contains(&raw_radius) {
        raw_radius
    } else {
        0.0
    };
    let mut pts = Vec::new();
    for chunk in data[4..].as_chunks::<12>().0.iter().take(128) {
        pts.push(read_vec3(chunk));
    }
    if let Ok(hull) = ConvexHull3d::try_from_points(&pts, radius) {
        assert!(hull.vertices().len() >= 4 && hull.faces().len() >= 4);
    }
}

/// Fuzz target 4: hostile triangle soups fed to `baryx_vhacd::decompose_mesh` (bounded resolution).
pub fn fuzz_vhacd_decompose(data: &[u8]) {
    if data.len() < 16 {
        return;
    }
    let fill_mode = match data[0] % 3 {
        0 => FillMode::FloodFill,
        1 => FillMode::SurfaceOnly,
        _ => FillMode::RaycastParity,
    };
    let shrink_wrap = (data[1] & 1) != 0;
    let v_count = ((data[2] as usize) % 24).max(3);
    let t_count = ((data[3] as usize) % 32).max(1);
    let rest = &data[4..];
    if rest.len() < v_count * 12 {
        return;
    }
    let mut verts = Vec::with_capacity(v_count);
    for i in 0..v_count {
        verts.push(read_vec3(&rest[i * 12..(i + 1) * 12]));
    }
    let idx_bytes = &rest[v_count * 12..];
    let mut tris = Vec::with_capacity(t_count);
    for chunk in idx_bytes.as_chunks::<3>().0.iter().take(t_count) {
        tris.push([
            (chunk[0] as usize % v_count) as u32,
            (chunk[1] as usize % v_count) as u32,
            (chunk[2] as usize % v_count) as u32,
        ]);
    }
    if tris.is_empty() {
        return;
    }
    let params = VhacdParams {
        resolution: 16,
        max_voxels: 16 * 16 * 16,
        max_convex_hulls: 4,
        max_recursion_depth: 3,
        fill_mode,
        shrink_wrap,
        ..Default::default()
    };
    let _ = decompose_mesh(&verts, &tris, &params);
}

/// Fuzz target 5: GJK/EPA & narrowphase on degenerate overlapping point clouds and primitives.
pub fn fuzz_gjk_epa_clouds(data: &[u8]) {
    if data.len() < 96 {
        return;
    }
    let mode = match data[0] % 2 {
        0 => SimdMode::Scalar4,
        _ => SimdMode::Wide4,
    };
    let pos_b = read_vec3(&data[4..16]);
    let q_raw = Quat::from_xyzw(
        read_f32(&data[16..20]),
        read_f32(&data[20..24]),
        read_f32(&data[24..28]),
        read_f32(&data[28..32]),
    );
    let q_b = q_raw.normalize();
    let tf_a = Transform3::IDENTITY;
    let tf_b = Transform3 { p: pos_b, q: q_b };

    let mut pts_a = Vec::new();
    let mut pts_b = Vec::new();
    for (i, chunk) in data[32..].as_chunks::<12>().0.iter().take(32).enumerate() {
        if i % 2 == 0 {
            pts_a.push(read_vec3(chunk));
        } else {
            pts_b.push(read_vec3(chunk));
        }
    }

    if let (Ok(ha), Ok(hb)) = (
        ConvexHull3d::try_from_points(&pts_a, 0.0),
        ConvexHull3d::try_from_points(&pts_b, 0.0),
    ) {
        let _ = closest_points(&ha, tf_a, &hb, tf_b);
        let _ = collide_convex_gjk_epa(&ha, tf_a, &hb, tf_b, 0.02);
        let sa = Shape3d::ConvexHull(Arc::new(ha));
        let sb = Shape3d::ConvexHull(Arc::new(hb));
        let m = collide_shapes_3d(&sa, tf_a, &sb, tf_b, 0.02, mode);
        for pt in m.points.iter().take(m.point_count as usize) {
            assert!(pt.separation.is_finite());
        }
    } else {
        // Fallback: stress primitives with arbitrary fuzz transforms.
        let sa = Shape3d::Cylinder(Cylinder3d::try_new(0.4, 0.25).unwrap());
        let sb = match data[1] % 3 {
            0 => Shape3d::Box(Box3d::try_new(Vec3::new(0.3, 0.2, 0.4)).unwrap()),
            1 => Shape3d::Capsule(Capsule3d::try_vertical(0.3, 0.15).unwrap()),
            _ => Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()),
        };
        let _ = collide_shapes_3d(&sa, tf_a, &sb, tf_b, 0.02, mode);
    }
}

/// Fuzz target 6: untrusted `BARYXREC` v1, `BXLZ` compressed blocks, and `BARYXSTR` v1 chunked streams.
pub fn fuzz_baryxrec_decode(data: &[u8]) {
    let limits = RecordingLimits {
        max_frames: 4096,
        max_total_bytes: 2 << 20,
        max_command_bytes: 256 << 10,
        binary_limits: BinaryLimits {
            max_total_bytes: 1 << 20,
            ..BinaryLimits::default()
        },
    };
    // Raw command seeds can mutate past the archive checksum. Also decode the
    // commands in authenticated frames and replay short, bounded sequences.
    if data.len() <= limits.max_command_bytes {
        if data.starts_with(b"BC2D") {
            let _ = recording::decode_commands_2d(data);
        }
        if data.starts_with(b"BC3D") {
            let _ = recording::decode_commands_3d(data);
        }
    }
    let _ = decode_recording(data, limits);
    if let Ok(decoded) = decode_recording_owned(data, limits) {
        macro_rules! replay {
            ($replayer:ident,$world:ident,$decode:ident) => {{
                let replay_limits = RecordingLimits {
                    max_frames: 8,
                    binary_limits: BinaryLimits {
                        max_bodies: 64,
                        max_shapes: 128,
                        ..limits.binary_limits
                    },
                    ..limits
                };
                if let Ok(player) =
                    recording::$replayer::from_bytes_with_limits(data, replay_limits)
                {
                    let mut world = $world::new();
                    for i in 0..player.frame_count() {
                        if let Some(bytes) = player.frame(i).unwrap().commands {
                            let _ = recording::$decode(bytes);
                        }
                        if player.restore_next_frame(i, &mut world).is_ok() {
                            world.validate_invariants().unwrap();
                        }
                    }
                }
            }};
        }
        match decoded.archive.world_kind {
            WorldKind::World2d => replay!(WorldReplayer2d, World2d, decode_commands_2d),
            WorldKind::World3d => replay!(WorldReplayer3d, World3d, decode_commands_3d),
            _ => {}
        }
        let mut re_raw = Vec::new();
        let _ = encode_recording(&decoded.archive, &mut re_raw);
        let mut re_comp = Vec::new();
        if encode_recording_with_options(
            &decoded.archive,
            RecordingEncodeOptions { compress: true },
            &mut re_comp,
        )
        .is_ok()
        {
            let round_limits = RecordingLimits {
                max_total_bytes: limits.max_total_bytes.max(re_comp.len()).max(re_raw.len()),
                ..limits
            };
            let round = decode_recording_owned(&re_comp, round_limits).unwrap();
            assert_eq!(round.archive, decoded.archive);
        }
    }
    let _ = ChunkedRecordingDecoder::decode_all(data, limits);
    if let Ok(mut reader) = StreamingRecordingReader::new(Cursor::new(data), limits) {
        while let Ok(Some(_)) = reader.next_frame() {}
    }
    let mut decompressed = Vec::new();
    let _ = decompress_block(data, 512 << 10, &mut decompressed);
}

/// Fuzz target 7: untrusted `BARYXDLT` v1 incremental delta bytes (2D & 3D) with canonical re-encode.
pub fn fuzz_baryxdlt_decode(data: &[u8]) {
    let limits = DeltaLimits {
        max_bodies: 4096,
        max_removed: 4096,
        max_total_bytes: 1 << 20,
    };
    let _ = decode_delta_header(data, limits);
    if let Ok(frame2) = decode_delta_2d(data, limits) {
        let mut re = Vec::new();
        encode_delta_2d(&frame2, &mut re).unwrap();
        assert_eq!(re.as_slice(), data);
    }
    if let Ok(frame3) = decode_delta_3d(data, limits) {
        let mut re = Vec::new();
        encode_delta_3d(&frame3, &mut re).unwrap();
        assert_eq!(re.as_slice(), data);
    }
}

/// Fuzz target 8: untrusted `BARYXVHC` v1 cooked compound convex decomposition cache blobs.
pub fn fuzz_baryxvhc_decode(data: &[u8]) {
    if let Ok(output) = CookedCompoundBlob::decode_bytes(data) {
        assert!(!output.hulls.is_empty());
        if let Ok(recooked) = CookedCompoundBlob::encode(&output) {
            let _ = recooked.decode();
        }
    }
}

pub(crate) fn fuzz_iters(default: usize) -> usize {
    std::env::var("BARYX_FUZZ_ITERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

pub(crate) fn mutate_and_fuzz(seed: &[u8], rng: &mut SeedRng, f: impl Fn(&[u8])) {
    f(&[]);
    f(seed);
    for i in 0..128 {
        let mut mutated = seed.to_vec();
        if i % 3 == 0 && !mutated.is_empty() {
            let cut = (rng.next_u64() as usize) % mutated.len();
            mutated.truncate(cut);
        } else if !mutated.is_empty() {
            for _ in 0..4 {
                let idx = (rng.next_u64() as usize) % mutated.len();
                mutated[idx] ^= (rng.next_u64() & 0xFF) as u8;
            }
        }
        f(&mutated);
    }
}

/// Generates valid mutated seed payloads for `baryxwld_decode` deterministic harness.
pub fn run_seed_harness_baryxwld() {
    let mut w = World3d::new();
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    w.attach_shape(
        b,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w.step(1.0 / 60.0).unwrap();
    let mut seed = Vec::new();
    w.encode_binary_state(&mut seed).unwrap();

    let mut rng = SeedRng(0x5EED_0001);
    mutate_and_fuzz(&seed, &mut rng, fuzz_baryxwld_decode);
    let mut planar = World2d::new();
    let id = planar
        .create_body(baryx_2d::BodyDesc2d::dynamic_at(Vec2::Y))
        .unwrap();
    planar
        .attach_shape(
            id,
            baryx_2d::ShapeDesc2d::new(baryx_2d::Shape2d::Circle(
                baryx_2d::Circle2d::try_new(0.5).unwrap(),
            )),
        )
        .unwrap();
    planar.step(1. / 60.).unwrap();
    seed.clear();
    planar.encode_binary_state(&mut seed).unwrap();
    mutate_and_fuzz(&seed, &mut rng, fuzz_baryxwld_decode);
}

/// Generates valid mutated seed payloads for `baryxmsh_decode` deterministic harness.
pub fn run_seed_harness_baryxmsh() {
    let mesh = TriMesh3d::try_new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ],
        vec![[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
    .unwrap();
    let blob = CookedMeshBlob::cook(&mesh);
    let seed = blob.to_bytes().to_vec();

    let mut rng = SeedRng(0x5EED_0002);
    mutate_and_fuzz(&seed, &mut rng, fuzz_baryxmsh_decode);
}

/// Deterministic seed harness for `convex_hull_points`.
pub fn run_seed_harness_convex_hull() {
    let mut rng = SeedRng(0x5EED_0003);
    let mut buf = vec![0u8; 512];
    for _ in 0..128 {
        rng.fill_bytes(&mut buf);
        fuzz_convex_hull_points(&buf);
    }
}

/// Deterministic seed harness for `vhacd_decompose`.
pub fn run_seed_harness_vhacd() {
    let mut rng = SeedRng(0x5EED_0004);
    let mut buf = vec![0u8; 384];
    for _ in 0..64 {
        rng.fill_bytes(&mut buf);
        fuzz_vhacd_decompose(&buf);
    }
}

/// Deterministic seed harness for `gjk_epa_clouds`.
pub fn run_seed_harness_gjk_epa() {
    let mut rng = SeedRng(0x5EED_0005);
    let mut buf = vec![0u8; 512];
    for _ in 0..128 {
        rng.fill_bytes(&mut buf);
        fuzz_gjk_epa_clouds(&buf);
    }
}

/// Deterministic seed harness for `baryxrec_decode` (minimal, full-featured, compressed, and chunked streaming v1).
pub fn run_seed_harness_baryxrec() {
    let profile = RecordingStepProfile {
        broadphase_us: 15,
        narrowphase_us: 25,
        solver_us: 60,
        total_us: 110,
        body_count: 8,
        awake_count: 6,
        sleeping_count: 2,
        contact_count: 10,
        joint_count: 2,
        custom_constraint_count: 0,
        max_penetration_m: 0.001,
        max_contact_impulse: 4.5,
    };
    let minimal = RecordingArchive {
        world_kind: WorldKind::World3d,
        fixed_dt: 1.0 / 60.0,
        label: "seed-minimal".into(),
        frames: vec![RecordingFrame {
            tick: 0,
            digest: [0x11; 32],
            world_state: Some(vec![1, 2, 3, 4]),
            note: Some("init".into()),
            commands: None,
            profile: None,
        }],
    };
    let full = RecordingArchive {
        world_kind: WorldKind::World2d,
        fixed_dt: 1.0 / 60.0,
        label: "seed-full".into(),
        frames: vec![
            RecordingFrame {
                tick: 0,
                digest: [0x22; 32],
                world_state: Some(vec![0xAA; 128]),
                note: Some("kf0".into()),
                commands: Some(vec![1, 2, 3, 4]),
                profile: Some(profile),
            },
            RecordingFrame {
                tick: 1,
                digest: [0x33; 32],
                world_state: None,
                note: None,
                commands: Some(vec![5, 6, 7, 8]),
                profile: Some(profile),
            },
        ],
    };

    let mut seed_minimal = Vec::new();
    encode_recording(&minimal, &mut seed_minimal).unwrap();
    let mut seed_comp = Vec::new();
    encode_recording_with_options(
        &full,
        RecordingEncodeOptions { compress: true },
        &mut seed_comp,
    )
    .unwrap();

    let mut stream_bytes = Vec::new();
    let mut sw = StreamingRecordingWriter::try_new(
        &mut stream_bytes,
        WorldKind::World2d,
        1.0 / 60.0,
        "seed-stream",
        StreamChunkConfig {
            frames_per_chunk: 1,
            max_chunk_bytes: 1 << 16,
            compress: true,
        },
    )
    .unwrap();
    for frame in full.frames {
        sw.write_frame(frame).unwrap();
    }
    sw.finish().unwrap();

    let mut bxlz_input = Vec::with_capacity(512);
    bxlz_input.extend_from_slice(&[0x42; 128]);
    for i in 0..192u8 {
        bxlz_input.push(i.wrapping_mul(17));
    }
    bxlz_input.extend_from_slice(&[0x42; 128]);
    let mut seed_bxlz = Vec::new();
    compress_block(&bxlz_input, &mut seed_bxlz).unwrap();

    let mut rng = SeedRng(0x5EED_0006);
    macro_rules! command_seed {
        ($world:ident,$rec:ident,$replay:ident,$cmd:ident,$apply:ident,$body:expr,$magic:expr) => {{
            let mut world = $world::new();
            let dt = 1. / 60.;
            let mut rec = recording::$rec::try_new(dt, "commands")
                .unwrap()
                .with_keyframe_interval(8);
            rec.record_keyframe(&world, None).unwrap();
            let commands = [recording::$cmd::CreateBody {
                desc: $body,
                shapes: Vec::new(),
            }];
            recording::$apply(&mut world, &commands).unwrap();
            world.step(dt).unwrap();
            rec.record_frame_with_commands(&world, &commands, None)
                .unwrap();
            let bytes = rec.to_bytes().unwrap();
            let replay = recording::$replay::from_bytes(&bytes).unwrap();
            let frame = replay.frame(1).unwrap();
            assert!(frame.world_state.is_none());
            let payload = frame.commands.unwrap();
            assert!(payload.starts_with($magic));
            assert_eq!(replay.restore_frame(1, &mut $world::new()).unwrap(), 1);
            mutate_and_fuzz(payload, &mut rng, fuzz_baryxrec_decode);
            mutate_and_fuzz(&bytes, &mut rng, fuzz_baryxrec_decode);
        }};
    }
    command_seed!(
        World2d,
        WorldRecorder2d,
        WorldReplayer2d,
        RecordedCommand2d,
        apply_commands_2d,
        baryx_2d::BodyDesc2d::dynamic_at(Vec2::Y),
        b"BC2D"
    );
    command_seed!(
        World3d,
        WorldRecorder3d,
        WorldReplayer3d,
        RecordedCommand3d,
        apply_commands_3d,
        BodyDesc3d::dynamic_at(Vec3::Y),
        b"BC3D"
    );
    mutate_and_fuzz(&seed_minimal, &mut rng, fuzz_baryxrec_decode);
    mutate_and_fuzz(&seed_comp, &mut rng, fuzz_baryxrec_decode);
    mutate_and_fuzz(&stream_bytes, &mut rng, fuzz_baryxrec_decode);
    mutate_and_fuzz(&seed_bxlz, &mut rng, fuzz_baryxrec_decode);
}

/// Deterministic seed harness for `baryxdlt_decode`.
pub fn run_seed_harness_baryxdlt() {
    let f2 = DeltaFrame2d {
        world_kind: WorldKind::World2d,
        quant: DeltaQuantConfig::default(),
        base_tick: 10,
        target_tick: 11,
        bodies: vec![BodyDelta2d {
            body_id: BodyId::from_raw(1, 1),
            position: Some(DeltaPosition2d::Relative([16, -32])),
            rotation: Some(Rot2::from_radians(0.5)),
            linear_velocity: Some(Vec2::new(1.25, -0.5)),
            angular_velocity: Some(0.25),
            flags: BodyDeltaFlags {
                went_to_sleep: false,
                woke_up: true,
                teleported: false,
            },
        }],
        removed_bodies: vec![BodyId::from_raw(4, 1)],
    };
    let f3 = DeltaFrame3d {
        world_kind: WorldKind::World3d,
        quant: DeltaQuantConfig {
            position_frac_bits: 16,
            velocity_frac_bits: 12,
            quat_precision: QuatPrecision::Bits64,
        },
        base_tick: 20,
        target_tick: 21,
        bodies: vec![BodyDelta3d {
            body_id: BodyId::from_raw(2, 1),
            position: Some(DeltaPosition3d::Absolute([1000, -2000, 3000])),
            rotation: Some(
                DeltaRotation3d::from_quat(
                    Quat::from_axis_angle(Vec3::Y, 0.75),
                    QuatPrecision::Bits64,
                )
                .unwrap(),
            ),
            linear_velocity: Some(Vec3::new(0.5, -1.0, 2.0)),
            angular_velocity: Some(Vec3::new(0.1, 0.2, 0.3)),
            flags: BodyDeltaFlags::default(),
        }],
        removed_bodies: vec![BodyId::from_raw(9, 1)],
    };

    let mut b2 = Vec::new();
    encode_delta_2d(&f2, &mut b2).unwrap();
    let mut b3 = Vec::new();
    encode_delta_3d(&f3, &mut b3).unwrap();

    let mut rng = SeedRng(0x5EED_0007);
    mutate_and_fuzz(&b2, &mut rng, fuzz_baryxdlt_decode);
    mutate_and_fuzz(&b3, &mut rng, fuzz_baryxdlt_decode);
}

/// Deterministic seed harness for `baryxvhc_decode`.
pub fn run_seed_harness_baryxvhc() {
    let verts = vec![
        Vec3::new(-1.0, -1.0, -1.0),
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(1.0, 1.0, -1.0),
        Vec3::new(-1.0, 1.0, -1.0),
        Vec3::new(-1.0, -1.0, 1.0),
        Vec3::new(1.0, -1.0, 1.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(-1.0, 1.0, 1.0),
    ];
    let tris = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    let params = VhacdParams {
        resolution: 16,
        max_voxels: 16 * 16 * 16,
        max_convex_hulls: 4,
        max_recursion_depth: 2,
        ..Default::default()
    };
    let out = decompose_mesh(&verts, &tris, &params).unwrap();
    let blob = CookedCompoundBlob::encode(&out).unwrap();

    let mut rng = SeedRng(0x5EED_0008);
    mutate_and_fuzz(blob.as_bytes(), &mut rng, fuzz_baryxvhc_decode);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_seed_harnesses_never_panic() {
        run_seed_harness_baryxwld();
        run_seed_harness_baryxmsh();
        run_seed_harness_convex_hull();
        run_seed_harness_vhacd();
        run_seed_harness_gjk_epa();
        run_seed_harness_baryxrec();
        run_seed_harness_baryxdlt();
        run_seed_harness_baryxvhc();
        run_seed_harness_trimesh_cook();
        run_seed_harness_voxel_grid_ops();
        run_seed_harness_world2d_api_stateful();
        run_seed_harness_world3d_api_stateful();
    }
}
