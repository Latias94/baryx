//! Tier-1 identity, transaction boundaries and large world rebasing.
#![forbid(unsafe_code)]
use baryx_3d::*;
use baryx_softbody::*;

const DT: f32 = 1. / 60.;

fn make<P: WorldPos3 + 'static>(w: &mut World3dCore<P>, id: u32, p: P) -> SoftBodyController3d<P> {
    let a = SoftBodyAsset3d::cloth_grid(5, 6, 0.125, 0.04, 1e-6, 0.001).unwrap();
    SoftBodyController3d::register(
        w,
        id,
        a,
        BodyPose3d::new(p, Quat::IDENTITY),
        Default::default(),
    )
    .unwrap()
}

fn replay<P: WorldPos3 + 'static>(p: P) {
    let mut w = World3dCore::new();
    let mut s = make(&mut w, 1, p);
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
    let mut s = make(&mut a, 1, P::default());
    let mut t = make(&mut b, 1, delta);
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
    let mut s = make(&mut w, 1, Vec3::Y * 1.975);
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
    let mut s = make(&mut w, 1, Vec3::ZERO);
    let mut t = make(&mut w, 2, Vec3::X);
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
    let mut first = World3d::new();
    let _s = make(&mut first, 1, Vec3::ZERO);
    let mut snapshot = World3dSnapshot::default();
    first.capture_snapshot(&mut snapshot);
    for (spacing, friction) in [(0.125, 0.6), (0.126, 0.4)] {
        let mut other = World3d::new();
        let asset = SoftBodyAsset3d::cloth_grid(5, 6, spacing, 0.04, 1e-6, 0.001).unwrap();
        let t = SoftBodyController3d::register(
            &mut other,
            1,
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
            other.restore_snapshot(&snapshot),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(old, t.state_digest());
    }
}
