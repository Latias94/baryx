use super::*;

impl AsRef<SlotState> for SlotState {
    fn as_ref(&self) -> &SlotState {
        self
    }
}
impl AsMut<SlotState> for SlotState {
    fn as_mut(&mut self) -> &mut SlotState {
        self
    }
}
fn make_ext(slots_n: usize) -> PoolState<SlotState> {
    let targets = [Target::default(); 2];
    let poses = [BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY); 2];
    let mut slots = Vec::with_capacity(slots_n);
    for s in 0..slots_n {
        let jid = JointId::from_raw(s as u32, 1);
        slots.push(SlotState::new(&targets, &[jid], &poses).unwrap());
    }
    PoolState {
        slots,
        tick: None,
        topology: [7u8; 32],
        is_f64: false,
    }
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_slot_v1(
    out: &mut Vec<u8>,
    slot_mode: RagdollMode,
    bone_modes: [RagdollMode; 2],
    live_joint: JointId,
) {
    for w in slot_mode.words() {
        write_u32(out, w);
    }
    for _ in 0..2 {
        for w in target_words(Target::default()) {
            write_u32(out, w);
        }
    }
    for bm in bone_modes {
        for w in bm.words() {
            write_u32(out, w);
        }
    }
    write_u32(out, live_joint.index);
    write_u32(out, live_joint.generation);
    for w in encode_hit_reaction(HitReactionBlend3d::default()) {
        write_u32(out, w);
    }
    write_u32(out, 0); // control_mode = 0
}

fn build_v1_payload(
    ext: &PoolState<SlotState>,
    slot_mode: RagdollMode,
    bone_modes: [RagdollMode; 2],
    live_joint: JointId,
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut bindings = ext.binding_hasher();
    bindings.push_u64(live_joint.raw());
    out.extend_from_slice(&bindings.finalize());
    for w in tick_words(None) {
        write_u32(&mut out, w);
    }
    push_slot_v1(&mut out, slot_mode, bone_modes, live_joint);
    out
}

#[test]
fn restore_tier1_flat_v1_enforces_parked_parity_detachment_control_and_joint_uniqueness() {
    let mut ext = make_ext(1);
    let init_j = JointId::from_raw(0, 1);

    // 1. Flat v1 default parked payload round-trips identically with capture_tier1.
    let all_default = build_v1_payload(
        &ext,
        RagdollMode::Parked,
        [RagdollMode::Parked, RagdollMode::Parked],
        init_j,
    );
    let mut captured = Vec::new();
    ext.capture_tier1(&mut captured);
    assert_eq!(captured, all_default);
    ext.restore_tier1(&all_default).unwrap();

    // 2. Truncated payload (missing per-bone/joint/control flat tail) must be rejected.
    assert_eq!(
        ext.restore_tier1(&all_default[..all_default.len() - 4]),
        Err(PhysicsError::InvalidParameter)
    );

    // 3. Parked slot with a non-Parked bone mode must be rejected.
    let parked_mismatch = build_v1_payload(
        &ext,
        RagdollMode::Parked,
        [RagdollMode::Parked, RagdollMode::Dynamic],
        init_j,
    );
    assert_eq!(
        ext.restore_tier1(&parked_mismatch),
        Err(PhysicsError::InvalidParameter)
    );

    // 4. Live slot with a Parked bone mode must be rejected.
    let live_with_parked_bone = build_v1_payload(
        &ext,
        RagdollMode::Dynamic,
        [RagdollMode::Dynamic, RagdollMode::Parked],
        init_j,
    );
    assert_eq!(
        ext.restore_tier1(&live_with_parked_bone),
        Err(PhysicsError::InvalidParameter)
    );

    // 6. Even (dead) live joint generation must be rejected.
    let even_gen = build_v1_payload(
        &ext,
        RagdollMode::Dynamic,
        [RagdollMode::Dynamic, RagdollMode::Dynamic],
        JointId::from_raw(0, 2),
    );
    assert_eq!(
        ext.restore_tier1(&even_gen),
        Err(PhysicsError::InvalidParameter)
    );

    // 7. Non-canonical null (non-zero index, generation 0) must be rejected.
    let non_canonical_null = build_v1_payload(
        &ext,
        RagdollMode::Dynamic,
        [RagdollMode::Dynamic, RagdollMode::Dynamic],
        JointId::from_raw(5, 0),
    );
    assert_eq!(
        ext.restore_tier1(&non_canonical_null),
        Err(PhysicsError::InvalidParameter)
    );

    // 8. Valid detached payload succeeds and round-trips identically.
    let valid_detached = build_v1_payload(
        &ext,
        RagdollMode::Dynamic,
        [RagdollMode::Dynamic, RagdollMode::Dynamic],
        JointId::NULL,
    );
    ext.restore_tier1(&valid_detached).unwrap();
    captured.clear();
    ext.capture_tier1(&mut captured);
    assert_eq!(captured, valid_detached);

    // 9. Non-canonical control_mode == 1 with all-default control payload must be rejected.
    let mut bad_ctrl = all_default.clone();
    let ctrl_off = bad_ctrl.len() - 4;
    bad_ctrl[ctrl_off..].copy_from_slice(&1u32.to_le_bytes());
    // enabled=0, gravity_compensation=0, wc_count=0, has_bc=0, explicit=0, 2 default world_targets
    for _ in 0..5 {
        write_u32(&mut bad_ctrl, 0);
    }
    for _ in 0..2 {
        for w in encode_world_target(
            BodyPose3d::new(DVec3::ZERO, Quat::IDENTITY),
            Vec3::ZERO,
            Vec3::ZERO,
        ) {
            write_u32(&mut bad_ctrl, w);
        }
    }
    assert_eq!(
        ext.restore_tier1(&bad_ctrl),
        Err(PhysicsError::InvalidParameter)
    );

    // 10. Duplicate live joint index across two slots must be rejected.
    let mut ext2 = make_ext(2);
    let mut dup = Vec::new();
    let mut bindings = ext2.binding_hasher();
    for _ in 0..2 {
        bindings.push_u64(init_j.raw());
    }
    dup.extend_from_slice(&bindings.finalize());
    for w in tick_words(None) {
        write_u32(&mut dup, w);
    }
    for _ in 0..2 {
        // Both slots claim joint index 0!
        push_slot_v1(
            &mut dup,
            RagdollMode::Dynamic,
            [RagdollMode::Dynamic, RagdollMode::Dynamic],
            JointId::from_raw(0, 1),
        );
    }
    assert_eq!(
        ext2.restore_tier1(&dup),
        Err(PhysicsError::InvalidParameter)
    );
}
