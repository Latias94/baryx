//! Tier-1 identity, transaction boundaries and large world rebasing.
use baryx_3d::*;
use baryx_core::RollbackParticipant;
use baryx_softbody::*;

const DT: f32 = 1. / 60.;

fn make<P: WorldPos3 + 'static>(p: P) -> SoftBodyController3d<P> {
    let a = SoftBodyAsset3d::cloth_grid(5, 6, 0.125, 0.04, 1e-6, 0.001).unwrap();
    SoftBodyController3d::new(a, BodyPose3d::new(p, Quat::IDENTITY), Default::default()).unwrap()
}

fn replay<P: WorldPos3 + 'static>(p: P) {
    let mut w = World3dCore::new();
    let mut s = make(p);
    let id = w
        .create_body(BodyDesc3d::dynamic_at(
            p.add_f32(Vec3::new(0.5, -0.625, 0.)),
        ))
        .unwrap();
    w.attach_shape(
        id,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap())),
    )
    .unwrap();
    s.attach_particle_to_body(29, id, Vec3::ZERO).unwrap();
    s.set_wind(Vec3::Z * 2.).unwrap();
    for _ in 0..10 {
        s.step(&mut w, DT).unwrap();
    }
    let mut snapshot = Snapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut snapshot_payload = Vec::new();
    s.capture_state(&mut snapshot_payload);
    let sample = s.particle_positions().to_vec();
    let saved = s.state_digest();
    let run = |w: &mut World3dCore<P>, s: &mut SoftBodyController3d<P>| {
        for _ in 0..30 {
            s.step(w, DT).unwrap();
        }
        (
            s.state_digest(),
            w.state_digest(DigestMode::ExactInternal).unwrap(),
        )
    };
    let expected = run(&mut w, &mut s);
    s.clear_particle_pin(29).unwrap();
    s.set_particle_pin(1, p).unwrap();
    s.set_wind(Vec3::ZERO).unwrap();
    w.restore_snapshot(&snapshot).unwrap();
    s.restore_state(&snapshot_payload).unwrap();
    assert_eq!(s.state_digest(), saved);
    assert_eq!(s.particle_positions(), sample);
    assert_eq!(expected, run(&mut w, &mut s));
}

#[test]
fn snapshot_restores_pins_wind_and_reactions() {
    replay(Vec3::ZERO);
}

fn rebase<P: WorldPos3 + 'static>(delta: P) {
    let mut a = World3dCore::new();
    let mut b = World3dCore::new();
    let mut s = make(P::default());
    let mut t = make(delta);
    // Keep a nonzero contact witness in both snapshots. A fixed local
    // anchor must follow the shifted host without rebasing the local offset.
    for (world, sheet, origin) in [(&mut a, &mut s, P::default()), (&mut b, &mut t, delta)] {
        let pivot = world
            .create_body(BodyDesc3d::kinematic_at(
                origin.add_f32(Vec3::new(0.25, -0.625, 0.)),
            ))
            .unwrap();
        sheet
            .attach_particle_to_body(29, pivot, Vec3::X * 0.25)
            .unwrap();
        sheet.set_wind(Vec3::Z).unwrap();
    }
    for _ in 0..20 {
        s.step(&mut a, DT).unwrap();
        t.step(&mut b, DT).unwrap();
    }
    b.shift_origin(delta).unwrap();
    t.shift_origin(delta).unwrap();
    assert_eq!(s.state_digest(), t.state_digest());
    assert_eq!(s.particle_positions(), t.particle_positions());
    for _ in 0..20 {
        s.step(&mut a, DT).unwrap();
        t.step(&mut b, DT).unwrap();
        assert_eq!(s.state_digest(), t.state_digest());
    }
}

#[test]
fn floating_origin_preserves_all_local_history() {
    rebase(Vec3::X * 512.);
}

#[cfg(feature = "f64-world")]
#[test]
fn fifty_kilometre_replay_and_rebase() {
    let offset = DVec3::new(50000., 0., 0.);
    replay(offset);
    rebase(offset);
}

#[test]
fn failed_rigid_tick_restores_both_and_allows_retry() {
    let mut w = World3d::new();
    w.reserve_rollback_capacity(2, 2, 0, 2).unwrap();
    for b in [
        BodyDesc3d::static_at(Vec3::ZERO),
        BodyDesc3d::dynamic_at(Vec3::Y * 0.9),
    ] {
        let id = w.create_body(b).unwrap();
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    let mut s = make(Vec3::Y * 1.975);
    let saved = s.state_digest();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(s.step(&mut w, DT), Err(PhysicsError::CapacityExceeded));
    assert_eq!(saved, s.state_digest());
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    assert_eq!(w.step_index(), 0);
    w.reserve_rollback_capacity(2, 2, 4, 2).unwrap();
    s.step(&mut w, DT).unwrap();
    assert_eq!(w.step_index(), 1);
}

#[test]
fn shared_prepare_rejects_duplicates_and_stale_anchors() {
    let mut w = World3d::new();
    let mut s = make(Vec3::ZERO);
    let mut t = make(Vec3::X);
    s.attach_particle_to_body(5, BodyId::from_raw(999, 1), Vec3::ZERO)
        .unwrap();
    let before = s.state_digest();
    assert_eq!(s.step(&mut w, DT), Err(PhysicsError::InvalidHandle));
    assert_eq!(s.state_digest(), before);
    s.clear_particle_pin(5).unwrap();
    s.prepare_step(&mut w, DT, &InlineScheduler).unwrap();
    assert!(s.prepare_step(&mut w, DT, &InlineScheduler).is_err());
    t.prepare_step(&mut w, DT, &InlineScheduler).unwrap();
    assert_eq!(w.step_index(), 0);
    w.step(DT).unwrap();
    assert_eq!(w.step_index(), 1);
}

#[test]
fn incompatible_asset_and_settings_cannot_restore() {
    let source = make(Vec3::ZERO);
    let mut snapshot = Vec::new();
    source.capture_state(&mut snapshot);
    for (spacing, friction) in [(0.125, 0.6), (0.126, 0.4)] {
        let asset = SoftBodyAsset3d::cloth_grid(5, 6, spacing, 0.04, 1e-6, 0.001).unwrap();
        let mut t = SoftBodyController3d::new(
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                friction,
                ..Default::default()
            },
        )
        .unwrap();
        let old = t.state_digest();
        assert_eq!(
            t.restore_state(&snapshot),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(old, t.state_digest());
    }
}

#[test]
fn shared_readers_track_step_pin_restore_and_origin_shift() {
    let mut w = World3d::new();
    let mut s = make(Vec3::new(1.0, 2.0, -3.0));
    s.set_wind(Vec3::Z * 1.5).unwrap();
    for _ in 0..8 {
        s.step(&mut w, DT).unwrap();
    }
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut snap_payload = Vec::new();
    s.capture_state(&mut snap_payload);

    let n = s.particle_count();
    let mut pos_buf = vec![Vec3::ZERO; n];
    let mut vel_buf = vec![Vec3::ZERO; n];
    let mut rel_buf = vec![Vec3::ZERO; n];

    // Verify &self readers immediately after step.
    let ro: &SoftBodyController3d = &s;
    assert_eq!(ro.read_positions(&mut pos_buf).unwrap(), n);
    assert_eq!(ro.read_velocities(&mut vel_buf).unwrap(), n);
    assert_eq!(
        ro.read_positions_relative_to(Vec3::new(1.0, 2.0, -3.0), &mut rel_buf)
            .unwrap(),
        n
    );
    let aabb_saved = ro.world_aabb();
    assert_eq!(ro.particle_position(0).unwrap(), pos_buf[0]);
    assert_eq!(ro.particle_velocity(n - 1).unwrap(), vel_buf[n - 1]);
    assert_eq!(
        ro.particle_position(n).unwrap_err(),
        PhysicsError::InvalidParameter
    );
    assert_eq!(
        ro.read_positions(&mut pos_buf[..n - 1]).unwrap_err(),
        PhysicsError::InvalidParameter
    );
    assert_eq!(
        ro.read_positions_relative_to(Vec3::splat(f32::NAN), &mut rel_buf)
            .unwrap_err(),
        PhysicsError::NonFinite
    );

    let saved_pos = pos_buf.clone();
    let saved_vel = vel_buf.clone();
    let saved_rel = rel_buf.clone();
    assert_eq!(s.particle_positions(), saved_pos.as_slice());
    assert_eq!(s.particle_velocities(), saved_vel.as_slice());

    // Advance and pin, then restore snapshot and read via &self without any &mut s call.
    s.set_particle_pin(n - 1, Vec3::new(4.0, 5.0, 6.0)).unwrap();
    let ro_pin: &SoftBodyController3d = &s;
    assert_eq!(
        ro_pin.particle_position(n - 1).unwrap(),
        Vec3::new(4.0, 5.0, 6.0)
    );
    for _ in 0..10 {
        s.step(&mut w, DT).unwrap();
    }
    w.restore_snapshot(&snap).unwrap();
    s.restore_state(&snap_payload).unwrap();

    let ro: &SoftBodyController3d = &s;
    assert_eq!(ro.read_positions(&mut pos_buf).unwrap(), n);
    assert_eq!(ro.read_velocities(&mut vel_buf).unwrap(), n);
    assert_eq!(
        ro.read_positions_relative_to(Vec3::new(1.0, 2.0, -3.0), &mut rel_buf)
            .unwrap(),
        n
    );
    assert_eq!(pos_buf, saved_pos);
    assert_eq!(vel_buf, saved_vel);
    assert_eq!(rel_buf, saved_rel);
    assert_eq!(ro.world_aabb(), aabb_saved);

    // Shift origin on the world and verify &self reads immediately reflect the shift.
    let delta = Vec3::new(10.0, -4.0, 2.0);
    w.shift_origin(delta).unwrap();
    s.shift_origin(delta).unwrap();
    let ro: &SoftBodyController3d = &s;
    assert_eq!(ro.read_positions(&mut pos_buf).unwrap(), n);
    for (shifted, orig) in pos_buf.iter().zip(&saved_pos) {
        assert!((*shifted - (*orig - delta)).length() < 1e-5);
    }
    assert_eq!(
        ro.read_positions_relative_to(Vec3::new(1.0, 2.0, -3.0) - delta, &mut rel_buf)
            .unwrap(),
        n
    );
    assert_eq!(rel_buf, saved_rel);
    let shifted_aabb = ro.world_aabb();
    assert!((shifted_aabb.min - (aabb_saved.min - delta)).length() < 1e-5);
    assert!((shifted_aabb.max - (aabb_saved.max - delta)).length() < 1e-5);
    assert_eq!(s.particle_positions(), pos_buf.as_slice());
}

#[cfg(feature = "f64-world")]
#[test]
fn f64_relative_origin_reader_preserves_precision_at_fifty_kilometres() {
    let origin = DVec3::new(50_000.0, 25_000.0, -50_000.0);
    let mut local_world = World3d::new();
    let mut far_world = World3dF64::new();
    let mut local_soft = make(Vec3::ZERO);
    let mut far_soft: SoftBodyController3dF64 = make(origin);

    local_soft.set_wind(Vec3::Z * 1.25).unwrap();
    far_soft.set_wind(Vec3::Z * 1.25).unwrap();
    for _ in 0..15 {
        local_soft.step(&mut local_world, DT).unwrap();
        far_soft.step(&mut far_world, DT).unwrap();
    }

    let n = far_soft.particle_count();
    let mut local_rel = vec![Vec3::ZERO; n];
    let mut far_rel = vec![Vec3::ZERO; n];
    let ro_local: &SoftBodyController3d = &local_soft;
    let ro_far: &SoftBodyController3dF64 = &far_soft;
    assert_eq!(
        ro_local
            .read_positions_relative_to(Vec3::ZERO, &mut local_rel)
            .unwrap(),
        n
    );
    assert_eq!(
        ro_far
            .read_positions_relative_to(origin, &mut far_rel)
            .unwrap(),
        n
    );
    // Bit-exact match at 50 km because the origin is subtracted in f64 before narrowing.
    assert_eq!(far_rel, local_rel);

    // Snapshot restore + origin shift at 50 km also syncs &self reads immediately.
    let mut snap = World3dF64Snapshot::default();
    far_world.capture_snapshot(&mut snap);
    let mut snap_payload = Vec::new();
    far_soft.capture_state(&mut snap_payload);
    far_soft.step(&mut far_world, DT).unwrap();
    far_world.restore_snapshot(&snap).unwrap();
    far_soft.restore_state(&snap_payload).unwrap();
    let mut after_restore = vec![Vec3::ZERO; n];
    let ro_far: &SoftBodyController3dF64 = &far_soft;
    assert_eq!(
        ro_far
            .read_positions_relative_to(origin, &mut after_restore)
            .unwrap(),
        n
    );
    assert_eq!(after_restore, local_rel);

    let shift = DVec3::new(1000.0, -500.0, 250.0);
    far_world.shift_origin(shift).unwrap();
    far_soft.shift_origin(shift).unwrap();
    let mut after_shift = vec![Vec3::ZERO; n];
    let ro_far: &SoftBodyController3dF64 = &far_soft;
    assert_eq!(
        ro_far
            .read_positions_relative_to(origin - shift, &mut after_shift)
            .unwrap(),
        n
    );
    assert_eq!(after_shift, local_rel);
}

#[test]
fn manual_pin_mask_must_match_the_staged_frame() {
    let asset = SoftBodyAsset3d::cloth_grid(2, 2, 0.1, 0.01, 0., 0.).unwrap();
    let mut sheet = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        Default::default(),
    )
    .unwrap();
    sheet.clear_particle_pin(0).unwrap();
    let mut forged = Vec::new();
    sheet.capture_state(&mut forged);
    let mask = forged.len() - 4;
    forged[mask..].copy_from_slice(&(1u32 << 10).to_le_bytes());
    forged.extend_from_slice(&1u32.to_le_bytes());
    sheet.set_particle_pin(0, Vec3::Y).unwrap();
    let before = sheet.state_digest();
    assert_eq!(
        sheet.validate_state(&forged),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        sheet.restore_state(&forged),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(sheet.state_digest(), before);
    let mut valid = Vec::new();
    sheet.capture_state(&mut valid);
    assert_eq!(valid.len() % 4, 0);
    let tail = valid.len() - 4;
    for bits in [0u32, 1 << 31] {
        let mut malformed = valid.clone();
        malformed[tail..].copy_from_slice(&bits.to_le_bytes());
        assert_eq!(
            sheet.restore_state(&malformed),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(sheet.state_digest(), before);
    }
    assert!(sheet.restore_state(&valid[..tail]).is_err());
    assert_eq!(sheet.state_digest(), before);
    sheet.clear_particle_pin(0).unwrap();
    sheet.restore_state(&valid).unwrap();
    assert_eq!(sheet.state_digest(), before);
}

#[test]
fn cleared_wind_clock_survives_binary_replay() {
    let mut w = World3d::new();
    let mut a = make(Vec3::ZERO);
    let zones = [WindZone3d::Turbulence {
        strength: 4.,
        frequency: 1.5,
        speed: 2.,
        seed: 99,
    }];
    a.set_wind_zones(&zones).unwrap();
    for _ in 0..8 {
        a.step(&mut w, DT).unwrap();
    }
    a.clear_wind_zones();
    let mut bytes = Vec::new();
    a.capture_state(&mut bytes);
    let mut b = make(Vec3::ZERO);
    b.restore_state(&bytes).unwrap();
    for c in [&mut a, &mut b] {
        c.set_wind_zones(&zones).unwrap();
    }
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut other = World3d::new();
    other.restore_snapshot(&snapshot).unwrap();
    for _ in 0..20 {
        a.step(&mut w, DT).unwrap();
        b.step(&mut other, DT).unwrap();
    }
    assert_eq!(a.state_digest(), b.state_digest());
    assert_eq!(a.particle_positions(), b.particle_positions());
}

#[test]
fn soft_body_capture_replaces_one_snapshot_and_trait_appends() {
    let mut soft = make(Vec3::ZERO);
    let mut bytes = Vec::new();
    soft.capture_state(&mut bytes);
    let first = bytes.clone();
    assert!(!first.is_empty());
    soft.capture_state(&mut bytes);
    assert_eq!(bytes, first);
    soft.restore_state(&bytes).unwrap();
    RollbackParticipant::capture_state(&soft, &mut bytes);
    assert_eq!(
        bytes.split_at(first.len()),
        (first.as_slice(), first.as_slice())
    );
}
