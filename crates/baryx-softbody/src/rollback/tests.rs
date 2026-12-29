use super::*;
use crate::{
    SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d, local_collider::LocalColliderState,
    state::mark_edge_torn,
};
use alloc::{sync::Arc, vec::Vec};
use baryx_3d::{BodyPose3d, PhysicsError, Quat, Vec3};
use baryx_core::RollbackParticipant;

// Offsets in the v1 payload, following the version, flags and fingerprint.
const PREFIX: usize = 36;
const HEADER_WORDS: usize = 18;
const PARTICLE_STRIDE: usize = 12;
const SKINNED_STRIDE: usize = 9;
const SPARE_PARTICLE_STRIDE: usize = 15;
const LOCAL_SPACE_WORDS: usize = 33;
const LOD_WORDS: usize = 4;
const FRAME_META_WORDS: usize = 7;
fn mask_offset(frame: &Frame<Vec3>) -> usize {
    HEADER_WORDS
        + frame.base_particles * PARTICLE_STRIDE
        + frame.skinned_curr.len() * SKINNED_STRIDE
}

fn cloth_pair(
    asset: &SoftBodyAsset3d,
    config: SoftBodyConfig3d,
) -> (Frame<Vec3>, SoftBodyController3d<Vec3>) {
    let pose = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
    (
        Frame::new(asset, pose, config).unwrap(),
        SoftBodyController3d::new(asset.clone(), pose, config).unwrap(),
    )
}

#[test]
fn noncanonical_wind_time_is_rejected_before_clearing_zones() {
    let asset = SoftBodyAsset3d::cloth_grid(2, 2, 1., 1., 0., 0.).unwrap();
    let mut controller = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d::default(),
    )
    .unwrap();
    controller.frame.wind_zone_count = 1;
    controller.frame.wind_time = 0.25;
    let mut wind = Vec::new();
    controller.capture_state(&mut wind);
    controller.validate_state(&wind).unwrap();
    let offset = wind.len() - 4 * (1 + 10);
    assert_eq!(wind[offset..offset + 4], 0.25f32.to_le_bytes());
    for time in [-1., -0., f32::from_bits(1), 1e-21] {
        wind[offset..offset + 4].copy_from_slice(&time.to_le_bytes());
        assert!(controller.validate_state(&wind).is_err());
        assert!(controller.restore_state(&wind).is_err());
        assert_eq!(controller.frame.wind_time, 0.25);
    }
    controller.clear_wind_zones();
    controller.capture_state(&mut wind);
    controller.restore_state(&wind).unwrap();
    let mut encoded = Vec::new();
    controller.capture_state(&mut encoded);
    assert_eq!(encoded, wind);
}

#[test]
fn forged_tail_bits_are_rejected_without_publishing() {
    let asset = Arc::new(SoftBodyAsset3d::cloth_grid(2, 2, 1., 1., 0., 0.).unwrap());
    let (mut frame, mut ext) = cloth_pair(&asset, Default::default());
    let base_words = mask_offset(&frame);
    let edges = base_words + 1;
    let bends = edges + frame.torn_edges.len();
    let faces = bends + frame.torn_bends.len();
    let mut clean = Vec::new();
    ext.capture_state(&mut clean);
    assert!(mark_edge_torn(&asset, &mut frame, 0));
    ext.frame.copy_from(&frame);
    let mut cut = Vec::new();
    ext.capture_state(&mut cut);
    assert!(clean.len() < cut.len());
    assert_eq!(frame.torn_bends, [1]); // Side of the face, not the hinge itself.
    assert_eq!(frame.torn_faces, [2]);
    // Noncanonical all-zero tear section (SEC_TEARS set with zero words) and trailing bytes
    // must be rejected without modifying live state.
    let mut zero_suffix = clean.clone();
    zero_suffix.resize(cut.len(), 0);
    assert_eq!(
        ext.restore_state(&zero_suffix),
        Err(PhysicsError::InvalidParameter)
    );
    let mask_off = PREFIX + base_words * 4;
    zero_suffix[mask_off..mask_off + 4].copy_from_slice(&SEC_TEARS.to_le_bytes());
    assert_eq!(
        ext.restore_state(&zero_suffix),
        Err(PhysicsError::InvalidParameter)
    );
    let mut unknown_bit = clean.clone();
    unknown_bit[mask_off..mask_off + 4].copy_from_slice(&(1u32 << 31).to_le_bytes());
    assert_eq!(
        ext.restore_state(&unknown_bit),
        Err(PhysicsError::InvalidParameter)
    );
    for offset in [edges, bends, faces] {
        let mut invalid = cut.clone();
        invalid[PREFIX + offset * 4 + 3] |= 0x80;
        assert_eq!(
            ext.restore_state(&invalid),
            Err(PhysicsError::InvalidParameter)
        );
        let mut actual = Vec::new();
        ext.capture_state(&mut actual);
        assert_eq!(actual, cut);
    }
    ext.restore_state(&clean).unwrap();
    assert_eq!(ext.torn_edge_count(), 0);
    ext.restore_state(&cut).unwrap();
    assert_eq!(ext.torn_face_count(), 1);
}

#[test]
fn inconsistent_tear_dependencies_are_rejected_without_publishing() {
    let asset = Arc::new(SoftBodyAsset3d::cloth_grid(3, 3, 1., 1., 0., 0.).unwrap());
    let (mut frame, mut ext) = cloth_pair(&asset, Default::default());
    let base_words = mask_offset(&frame);
    let edges = base_words + 1;
    let bends = edges + frame.torn_edges.len();
    let faces = bends + frame.torn_bends.len();
    let mut clean = Vec::new();
    ext.capture_state(&mut clean);
    assert!(mark_edge_torn(&asset, &mut frame, 0));
    ext.frame.copy_from(&frame);
    let mut cut = Vec::new();
    ext.capture_state(&mut cut);
    ext.restore_state(&clean).unwrap();
    for offset in [faces, bends] {
        // Flip every in-range bit independently, including missing and spurious tears.
        for bit in 0..8 {
            let mut forged = cut.clone();
            forged[PREFIX + 4 * offset] ^= 1 << bit;
            assert_eq!(
                ext.restore_state(&forged),
                Err(PhysicsError::InvalidParameter)
            );
            let mut live = Vec::new();
            ext.capture_state(&mut live);
            assert_eq!(live, clean);
        }
    }
    ext.restore_state(&cut).unwrap();
    assert_eq!(ext.torn_edge_count(), 1);
}

#[test]
fn single_section_tier1_roundtrips_and_local_space_33_word_layout() {
    use crate::{
        HairStrandDesc3d, LocalCollider3d, LocalSpaceConfig3d, PlasticityConfig3d, TearMode,
        WindZone3d, tearing::split_vertex_at_edge,
    };
    use baryx_3d::Vec3;

    let verify_single_section = |asset: Arc<SoftBodyAsset3d>,
                                 cfg: SoftBodyConfig3d,
                                 expected_mask: u32,
                                 mutate: &dyn Fn(&SoftBodyAsset3d, &mut Frame<Vec3>)|
     -> usize {
        let (mut frame, mut ext) = cloth_pair(&asset, cfg);
        let mut clean = Vec::new();
        ext.capture_state(&mut clean);

        mutate(&asset, &mut frame);
        frame.validate().unwrap();
        assert_eq!(
            frame.section_mask(&asset),
            expected_mask,
            "expected single section mask {expected_mask:#x}"
        );
        ext.frame.copy_from(&frame);

        let mut snap = Vec::new();
        ext.capture_state(&mut snap);
        let total_words = (snap.len() - PREFIX) / 4;
        let base_words = mask_offset(&frame);
        let payload_words = total_words - base_words - 1;

        // Restore back to clean, then restore single-section snapshot, then re-capture!
        ext.restore_state(&clean).unwrap();
        ext.restore_state(&snap).unwrap();
        let mut re = Vec::new();
        ext.capture_state(&mut re);
        assert_eq!(re, snap, "single-section mask {expected_mask:#x} drifted");
        payload_words
    };

    let cloth = Arc::new(
        SoftBodyAsset3d::cloth_grid(3, 3, 0.2, 0.02, 1e-4, 1e-3)
            .unwrap()
            .with_max_split_vertices(4)
            .unwrap(),
    );

    // 1. SEC_LOCAL_SPACE alone — must emit EXACTLY LOCAL_SPACE_WORDS (33) words!
    let ls_words = verify_single_section(
        cloth.clone(),
        SoftBodyConfig3d::default(),
        SEC_LOCAL_SPACE,
        &|_, f| {
            f.local_frame_active = true;
            f.ref_has_delta = true;
            f.local_space = LocalSpaceConfig3d {
                linear_inertia_scale: 0.4,
                angular_inertia_scale: 0.6,
                max_frame_linear_velocity: 12.0,
                max_frame_angular_velocity: 8.0,
                induced_wind_scale: 0.25,
            };
            f.ref_step_dt = 1.0 / 60.0;
            f.ref_pos = Vec3::new(1.0, 2.0, 3.0);
            f.ref_rot = Quat::from_axis_angle(Vec3::Y, 0.5).normalize();
            f.prev_ref_pos = Vec3::new(0.5, 2.0, 3.0);
            f.prev_ref_rot = Quat::IDENTITY;
            f.ref_lin_vel = Vec3::new(30.0, 0.0, 0.0);
            f.ref_ang_vel = Vec3::new(0.0, 1.5, 0.0);
        },
    );
    assert_eq!(ls_words, LOCAL_SPACE_WORDS);
    assert_eq!(LOCAL_SPACE_WORDS, 33);

    // 2. SEC_RODS alone
    let hair_desc = HairStrandDesc3d::new(
        (0..4)
            .map(|k| Vec3::new(0.0, -(k as f32) * 0.1, 0.0))
            .collect(),
        0.01,
    );
    let hair = Arc::new(SoftBodyAsset3d::hair_strands(&[hair_desc]).unwrap());
    let rod_words = verify_single_section(
        hair.clone(),
        SoftBodyConfig3d::default(),
        SEC_RODS,
        &|_, f| {
            f.rod_rotations[0] = Quat::from_axis_angle(Vec3::Z, 0.3).normalize();
            f.rod_ang_vel[0] = Vec3::new(0.1, -0.2, 0.3);
        },
    );
    assert_eq!(rod_words, hair.rods.len() * 7);

    // 3. SEC_LOCAL_COLLIDERS alone
    let col_words = verify_single_section(
        cloth.clone(),
        SoftBodyConfig3d::default(),
        SEC_LOCAL_COLLIDERS,
        &|_, f| {
            let c = LocalCollider3d::plane(Vec3::new(1.0, 1.0, 0.0), 0.25)
                .validated()
                .unwrap();
            f.local_colliders[0] = LocalColliderState {
                curr: c,
                prev_shape: c.shape,
            };
            f.local_collider_count = 1;
        },
    );
    assert_eq!(col_words, 1 + 20);

    // 4. SEC_WIND_ZONES alone
    let wz_words = verify_single_section(
        cloth.clone(),
        SoftBodyConfig3d::default(),
        SEC_WIND_ZONES,
        &|_, f| {
            f.wind_zones[0] = WindZone3d::Vortex {
                center: Vec3::new(0.2, 0.1, 0.0),
                axis: Vec3::new(1.0, 1.0, 0.0),
                tangential_speed: 6.0,
                inward_pull: 1.0,
                radius: 1.5,
            }
            .validated()
            .unwrap();
            f.wind_zone_count = 1;
            f.wind_time = 0.25;
        },
    );
    assert_eq!(wz_words, 2 + 10);

    // 5. SEC_LOD alone
    let lod_words = verify_single_section(
        cloth.clone(),
        SoftBodyConfig3d::default(),
        SEC_LOD,
        &|_, f| {
            f.lod_blend = 0.75;
            f.lod_step_interval = 4;
            f.lod_tick_accum = 2;
            f.lod_dt_accum = 2.0 / 60.0;
        },
    );
    assert_eq!(lod_words, LOD_WORDS);

    // 6. SEC_PLASTICITY alone
    let pl_cfg = SoftBodyConfig3d {
        plasticity: PlasticityConfig3d {
            yield_strain: 0.05,
            yield_angle: 0.1,
            creep_rate: 4.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let pl_words = verify_single_section(cloth.clone(), pl_cfg, SEC_PLASTICITY, &|_, f| {
        f.plastic_edge_rest[0] *= 1.15;
        if !f.plastic_bend_rest.is_empty() {
            f.plastic_bend_rest[0] += 0.2;
        }
    });
    assert_eq!(pl_words, 2 + cloth.distances.len() + cloth.bends.len());

    // 7. SEC_VERTEX_SPLIT (with any tears recorded via SEC_TEARS when hinges break)
    let vs_cfg = SoftBodyConfig3d {
        tear_mode: TearMode::VertexSplit,
        max_split_vertices: 4,
        ..Default::default()
    };
    let (mut vs_frame, mut vs_ext) = cloth_pair(&cloth, vs_cfg);
    let mut vs_clean = Vec::new();
    vs_ext.capture_state(&mut vs_clean);
    let mut vs_scratch = crate::tearing::VertexSplitScratch::new(
        cloth.particle_count() + vs_frame.split_capacity,
        cloth.faces.len(),
    );
    assert!(split_vertex_at_edge(
        &cloth,
        &mut vs_frame,
        &mut vs_scratch,
        4
    ));
    vs_frame.validate().unwrap();
    let vs_mask = vs_frame.section_mask(&cloth);
    assert_ne!(vs_mask & SEC_VERTEX_SPLIT, 0);
    assert_eq!(vs_mask & !(SEC_TEARS | SEC_VERTEX_SPLIT), 0);
    vs_ext.frame.copy_from(&vs_frame);
    let mut vs_snap = Vec::new();
    vs_ext.capture_state(&mut vs_snap);
    vs_ext.restore_state(&vs_clean).unwrap();
    vs_ext.restore_state(&vs_snap).unwrap();
    let mut vs_re = Vec::new();
    vs_ext.capture_state(&mut vs_re);
    assert_eq!(vs_re, vs_snap);

    // 8. SEC_ANIM_TARGETS alone
    let anim_words = verify_single_section(
        cloth.clone(),
        SoftBodyConfig3d::default(),
        SEC_ANIM_TARGETS,
        &|_, f| {
            f.anim_targets_active = true;
            f.anim_targets_has_prev = true;
            f.anim_targets_curr[0] = Vec3::new(0.0, 0.1, 0.2);
            f.anim_targets_prev[0] = Vec3::new(0.0, 0.05, 0.1);
        },
    );
    assert_eq!(anim_words, 1 + cloth.particle_count() * 6);

    // 9. SEC_FRAME_META alone (default config + non-identity initial_rot, no other section active)
    let meta_words = verify_single_section(
        cloth,
        SoftBodyConfig3d::default(),
        SEC_FRAME_META,
        &|_, f| {
            f.initial_rot =
                Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2).normalize();
        },
    );
    assert_eq!(meta_words, FRAME_META_WORDS);
}

#[test]
fn hostile_tier1_forgeries_are_rejected_without_publishing() {
    use crate::{TearMode, tearing::split_vertex_at_edge};
    use baryx_3d::Vec3;

    let patch_word = |bytes: &mut [u8], word_idx: usize, val: u32| {
        let off = PREFIX + word_idx * 4;
        bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };
    let read_word = |bytes: &mut [u8], word_idx: usize| -> u32 {
        let off = PREFIX + word_idx * 4;
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
    };

    let asset = Arc::new(
        SoftBodyAsset3d::cloth_grid(3, 3, 0.2, 0.02, 1e-4, 1e-3)
            .unwrap()
            .with_max_split_vertices(4)
            .unwrap(),
    );
    let cfg = SoftBodyConfig3d {
        tear_mode: TearMode::VertexSplit,
        max_split_vertices: 4,
        ..Default::default()
    };
    let (mut frame, mut ext) = cloth_pair(&asset, cfg);
    let base_words = mask_offset(&frame);
    let edges = base_words + 1;
    let bends = edges + frame.torn_edges.len();
    let faces = bends + frame.torn_bends.len();

    let mut clean = Vec::new();
    ext.capture_state(&mut clean);

    let assert_rejected = |ext: &mut SoftBodyController3d<Vec3>, forged: &[u8], baseline: &[u8]| {
        assert_eq!(
            ext.restore_state(forged),
            Err(PhysicsError::InvalidParameter),
            "hostile Tier-1 payload must be rejected"
        );
        let mut live = Vec::new();
        ext.capture_state(&mut live);
        assert_eq!(
            live, baseline,
            "rejected payload must not mutate live state"
        );
    };

    // A. SEC_LOCAL_SPACE forgeries: non-unit ref_rot/prev_ref_rot & ref_has_delta when inactive,
    //    AND forged torn_faces / torn_bends while torn_edges == 0 in a (!split_dirty) payload!
    frame.local_frame_active = true;
    frame.ref_has_delta = true;
    frame.ref_step_dt = 1.0 / 60.0;
    frame.ref_rot = Quat::IDENTITY;
    frame.prev_ref_rot = Quat::IDENTITY;
    ext.frame.copy_from(&frame);
    let mut ls_snap = Vec::new();
    ext.capture_state(&mut ls_snap);
    ext.restore_state(&clean).unwrap();

    let ls_start = base_words + 1;
    // 1. Non-unit ref_rot (offset +13..+17 inside SEC_LOCAL_SPACE: flags(1)+6 f32+ref_pos(6) = 13)
    let mut bad_ref_rot = ls_snap.clone();
    patch_word(&mut bad_ref_rot, ls_start + 13, 2.0f32.to_bits());
    assert_rejected(&mut ext, &bad_ref_rot, &clean);

    // 2. Non-unit prev_ref_rot (offset +23..+27: +13+4+6 = 23)
    let mut bad_prev_rot = ls_snap.clone();
    patch_word(&mut bad_prev_rot, ls_start + 23, 2.0f32.to_bits());
    assert_rejected(&mut ext, &bad_prev_rot, &clean);

    // 3. ref_has_delta=true while local_frame_active=false (ls_flags = 0b10)
    let mut bad_delta_flag = ls_snap.clone();
    patch_word(&mut bad_delta_flag, ls_start, 0b10);
    assert_rejected(&mut ext, &bad_delta_flag, &clean);

    // 4. Forged torn_faces & torn_bends while torn_edges is all-zeros in !split_dirty!
    let tear_words = faces + frame.torn_faces.len() - edges;
    for off in [faces, bends] {
        let mut forged_tear = Vec::with_capacity(ls_snap.len() + tear_words * 4);
        let split_byte = PREFIX + (base_words + 1) * 4;
        forged_tear.extend_from_slice(&ls_snap[..split_byte]);
        forged_tear.resize(split_byte + tear_words * 4, 0);
        forged_tear.extend_from_slice(&ls_snap[split_byte..]);
        patch_word(&mut forged_tear, base_words, SEC_TEARS | SEC_LOCAL_SPACE);
        patch_word(&mut forged_tear, off, 1);
        assert_rejected(&mut ext, &forged_tear, &clean);
    }

    // B. SEC_LOD forgeries: tick_accum >= interval, interval==1 with accum>0, frozen with accum>0
    let mut lod_frame =
        Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), cfg).unwrap();
    lod_frame.lod_blend = 0.5;
    lod_frame.lod_step_interval = 3;
    lod_frame.lod_tick_accum = 1;
    lod_frame.lod_dt_accum = 1.0 / 60.0;
    ext.frame.copy_from(&lod_frame);
    let mut lod_snap = Vec::new();
    ext.capture_state(&mut lod_snap);
    ext.restore_state(&clean).unwrap();

    let lod_start = base_words + 1;
    // 1. lod_tick_accum == lod_step_interval (3 >= 3)
    let mut bad_accum = lod_snap.clone();
    patch_word(&mut bad_accum, lod_start + 2, 3);
    assert_rejected(&mut ext, &bad_accum, &clean);

    // 2. lod_step_interval == 1 with non-zero tick_accum
    let mut bad_int1 = lod_snap.clone();
    patch_word(&mut bad_int1, lod_start + 1, 1);
    patch_word(&mut bad_int1, lod_start + 2, 1);
    assert_rejected(&mut ext, &bad_int1, &clean);

    // 3. lod_blend == 0.0 (frozen) with non-zero tick_accum / dt_accum
    let mut bad_frozen = lod_snap.clone();
    patch_word(&mut bad_frozen, lod_start, 0.0f32.to_bits());
    assert_rejected(&mut ext, &bad_frozen, &clean);

    // C. SEC_FRAME_META forgery: non-unit initial_rot
    let mut meta_frame =
        Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), cfg).unwrap();
    meta_frame.initial_rot =
        Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2).normalize();
    ext.frame.copy_from(&meta_frame);
    let mut meta_snap = Vec::new();
    ext.capture_state(&mut meta_snap);
    ext.restore_state(&clean).unwrap();

    let meta_start = base_words + 1;
    let mut bad_init_rot = meta_snap.clone();
    patch_word(&mut bad_init_rot, meta_start, 3.0f32.to_bits());
    assert_rejected(&mut ext, &bad_init_rot, &clean);

    // D. SEC_VERTEX_SPLIT forgeries: dyn_edge_rest <= 0, dyn_edge_comp < 0, duplicate vertices
    let mut vs_frame =
        Frame::new(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), cfg).unwrap();
    let mut scratch = crate::tearing::VertexSplitScratch::new(
        asset.particle_count() + vs_frame.split_capacity,
        asset.faces.len(),
    );
    assert!(split_vertex_at_edge(&asset, &mut vs_frame, &mut scratch, 4));
    assert!(vs_frame.active_edges > vs_frame.base_edges);
    ext.frame.copy_from(&vs_frame);
    let vs_start = base_words
        + 1
        + if vs_frame.section_mask(&asset) & SEC_TEARS != 0 {
            tear_words
        } else {
            0
        };
    let mut vs_snap = Vec::new();
    ext.capture_state(&mut vs_snap);
    ext.restore_state(&clean).unwrap();

    let active_p = read_word(&mut vs_snap, vs_start) as usize;
    let active_e = read_word(&mut vs_snap, vs_start + 1) as usize;
    let spare_p = active_p - vs_frame.base_particles;
    let faces_off = vs_start + 2 + spare_p * SPARE_PARTICLE_STRIDE + vs_frame.base_particles;
    let edges_off = faces_off + vs_frame.dyn_faces.len() * 3;
    let extra_params_off = edges_off + active_e * 2;
    let extra_torn_off = extra_params_off + (active_e - vs_frame.base_edges) * 2;
    let bends_off = extra_torn_off + vs_frame.dyn_extra_torn_edges.len();

    // 1. Duplicate vertex in dyn_faces ([v0, v0, v2])
    let mut dup_face = vs_snap.clone();
    let f0 = read_word(&mut dup_face, faces_off);
    patch_word(&mut dup_face, faces_off + 1, f0);
    assert_rejected(&mut ext, &dup_face, &clean);

    // 2. Duplicate vertex in dyn_edges ([e0, e0])
    let mut dup_edge = vs_snap.clone();
    let e0 = read_word(&mut dup_edge, edges_off);
    patch_word(&mut dup_edge, edges_off + 1, e0);
    assert_rejected(&mut ext, &dup_edge, &clean);

    // 3. dyn_edge_rest <= 0.0 on extra edge
    let mut zero_rest = vs_snap.clone();
    patch_word(&mut zero_rest, extra_params_off, 0.0f32.to_bits());
    assert_rejected(&mut ext, &zero_rest, &clean);

    // 4. dyn_edge_comp < 0.0 on extra edge
    let mut neg_comp = vs_snap.clone();
    patch_word(&mut neg_comp, extra_params_off + 1, (-1e-4f32).to_bits());
    assert_rejected(&mut ext, &neg_comp, &clean);

    // 5. Duplicate vertex in dyn_bends ([b0, b0, b2, b3])
    if !vs_frame.dyn_bends.is_empty() {
        let mut dup_bend = vs_snap.clone();
        let b0 = read_word(&mut dup_bend, bends_off);
        patch_word(&mut dup_bend, bends_off + 1, b0);
        assert_rejected(&mut ext, &dup_bend, &clean);
    }
}

#[test]
fn snapshot_header_and_fields_are_canonical_and_hash_exactly() {
    let asset = SoftBodyAsset3d::cloth_grid(2, 2, 1., 1., 0., 0.).unwrap();
    let mut controller = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d::default(),
    )
    .unwrap();
    controller
        .attach_particle_to_body(0, baryx_3d::BodyId::from_raw(7, 3), Vec3::Y)
        .unwrap();
    let mut bytes = Vec::new();
    controller.capture_state(&mut bytes);
    assert_eq!(&bytes[..4], &[1, 0, 0, 0]);
    let mut expected = CanonicalHasher::default();
    for b in bytes[4..].as_chunks::<4>().0 {
        expected.push_u32(u32::from_le_bytes(*b));
    }
    let mut actual = CanonicalHasher::default();
    controller.encode_deterministic(&mut actual);
    assert_eq!(actual.finalize(), expected.finalize());
    controller.restore_state(&bytes).unwrap();
    let pin = PREFIX + HEADER_WORDS * 4;
    for (offset, bits) in [
        (0, 2),
        (0, 1 << 16 | 1),
        (PREFIX + 24, 2),
        (PREFIX + 36, f32::NAN.to_bits()),
        (PREFIX + 36, 1),
        (pin, 3),
        (pin + 4, u32::MAX),
        (pin + 8, 0),
        (pin + 8, 2),
    ] {
        let mut bad = bytes.clone();
        bad[offset..offset + 4].copy_from_slice(&bits.to_le_bytes());
        assert!(controller.restore_state(&bad).is_err());
    }
    for i in 0..bytes.len() {
        assert!(controller.validate_state(&bytes[..i]).is_err());
    }
    for section in [
        SEC_LOCAL_COLLIDERS,
        SEC_WIND_ZONES,
        SEC_PLASTICITY,
        SEC_VERTEX_SPLIT,
    ] {
        let mut bad = bytes[..bytes.len() - 4].to_vec();
        bad.extend_from_slice(&section.to_le_bytes());
        bad.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(controller.restore_state(&bad).is_err());
    }
    let mut live = Vec::new();
    controller.capture_state(&mut live);
    assert_eq!(live, bytes);
}
