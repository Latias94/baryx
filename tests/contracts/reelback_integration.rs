//! Integration contract tests covering P0/P1/P2 rollback-host abstractions:
//! 1. `OverThresholdAction::RejectWithoutMutation` across 2D, 3D, Character, and Vehicle.
//! 2. Native `count_awake_candidate_pairs_up_to` (including 3D `HalfSpace`) and
//!    `validate_rollback_capacity`.
//! 3. `TransactionError` + reusable `SyncTransactionScratch2d/3d` with custom non-`PhysicsError`
//!    error types.
//! 4. O(1) `set_determinism_log_enabled` and 2D/3D binary checkpoint `DeterminismLog` exclusion.
//! 5. Typed `CharacterSnapshot2d/3d` + `encode_binary_state` / `decode_binary_state`.
//! 6. 2D `query_aabb`/`overlap_point` `Result` validation, generic `World2dCore<Pos: WorldPos2>`
//!    host roundtrip across `Vec2` and `DVec2`, and `VehicleController3d::reconcile_state_with_sleep`
//!    with `WheelReconcileTolerance`.

use crate::DT;
use baryx::{
    OverThresholdAction, TransactionError,
    d2::{self, World2d, World2dCore, WorldPos2},
    d3::{self, World3d},
};

#[test]
fn p0_reject_without_mutation_2d_and_3d_rigid_bodies() {
    let reject_policy = d2::ReconcilePolicy {
        on_exceed_threshold: OverThresholdAction::RejectWithoutMutation,
        ..Default::default()
    };

    // 2D rigid body + sleep variant.
    let mut w2 = World2d::new();
    let floor2 = w2
        .create_body(d2::BodyDesc2d::static_at(d2::Vec2::ZERO))
        .unwrap();
    let box2 = w2
        .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::new(0.0, 0.99)))
        .unwrap();
    for b in [floor2, box2] {
        w2.attach_shape(
            b,
            d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    w2.step(DT).unwrap();
    let pose2 = w2.body_transform(box2).unwrap();
    let digest2 = w2.state_digest(d2::DigestMode::ExactInternal).unwrap();
    let far2 = d2::Transform2 {
        p: pose2.p + d2::Vec2::new(2.0, 0.0),
        q: pose2.q,
    };
    assert_eq!(
        w2.reconcile_body_state(box2, far2, d2::Vec2::X, 1.0, reject_policy),
        Ok(d2::ReconcileOutcome::ExceededThreshold)
    );
    assert_eq!(
        w2.state_digest(d2::DigestMode::ExactInternal).unwrap(),
        digest2
    );
    assert_eq!(
        w2.reconcile_body_state_with_sleep(
            box2,
            far2,
            d2::Vec2::ZERO,
            0.0,
            reject_policy,
            Some(true),
        ),
        Ok(d2::ReconcileOutcome::ExceededThreshold)
    );
    assert_eq!(w2.is_body_awake(box2), Some(true));
    assert_eq!(
        w2.state_digest(d2::DigestMode::ExactInternal).unwrap(),
        digest2
    );

    // 3D rigid body + sleep variant.
    let mut w3 = World3d::new();
    let floor3 = w3
        .create_body(d3::BodyDesc3d::static_at(d3::Vec3::ZERO))
        .unwrap();
    let box3 = w3
        .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::new(0.0, 0.99, 0.0)))
        .unwrap();
    for b in [floor3, box3] {
        w3.attach_shape(
            b,
            d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    w3.step(DT).unwrap();
    let pose3 = w3.body_transform(box3).unwrap();
    let digest3 = w3.state_digest(d3::DigestMode::ExactInternal).unwrap();
    let far3 = d3::BodyPose3d::new(pose3.p + d3::Vec3::new(2.0, 0.0, 0.0), pose3.q);
    assert_eq!(
        w3.reconcile_body_state(box3, far3, d3::Vec3::X, d3::Vec3::Y, reject_policy),
        Ok(d3::ReconcileOutcome::ExceededThreshold)
    );
    assert_eq!(
        w3.state_digest(d3::DigestMode::ExactInternal).unwrap(),
        digest3
    );
    assert_eq!(
        w3.reconcile_body_state_with_sleep(
            box3,
            far3,
            d3::Vec3::ZERO,
            d3::Vec3::ZERO,
            reject_policy,
            Some(true),
        ),
        Ok(d3::ReconcileOutcome::ExceededThreshold)
    );
    assert_eq!(w3.is_body_awake(box3), Some(true));
    assert_eq!(
        w3.state_digest(d3::DigestMode::ExactInternal).unwrap(),
        digest3
    );
}

#[test]
fn p0_count_awake_candidate_pairs_and_validate_rollback_capacity_2d_and_3d() {
    // 2D overlapping awake boxes + sensor.
    let mut w2 = World2d::new();
    let ground2 = w2
        .create_body(d2::BodyDesc2d::static_at(d2::Vec2::ZERO))
        .unwrap();
    w2.attach_shape(
        ground2,
        d2::ShapeDesc2d::new(d2::Shape2d::Box(
            d2::Box2d::try_new(d2::Vec2::new(5.0, 0.5)).unwrap(),
        )),
    )
    .unwrap();
    let mut bodies2 = Vec::new();
    for i in 0..3 {
        let b = w2
            .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::new(
                i as f32 * 0.5,
                0.7,
            )))
            .unwrap();
        w2.attach_shape(
            b,
            d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
        bodies2.push(b);
    }
    w2.sync_queries().unwrap();
    let count2 = w2.count_awake_candidate_pairs_up_to(64).unwrap();
    assert!(
        count2 >= 5,
        "expected >= 5 overlapping pairs in 2D, got {count2}"
    );
    assert_eq!(
        w2.count_awake_candidate_pairs_up_to(count2 - 1),
        Err(d2::PhysicsError::CapacityExceeded)
    );
    assert!(w2.validate_rollback_capacity(8, 8, count2, 4).is_ok());
    assert_eq!(
        w2.validate_rollback_capacity(8, 8, count2 - 1, 4),
        Err(d2::PhysicsError::CapacityExceeded)
    );

    // 3D with solid HalfSpace plane (1 touching body + 1 far-away body that must NOT pair).
    let mut w3 = World3d::new();
    let plane_body = w3
        .create_body(d3::BodyDesc3d::static_at(d3::Vec3::ZERO))
        .unwrap();
    w3.attach_shape(
        plane_body,
        d3::ShapeDesc3d::new(d3::Shape3d::HalfSpace(
            d3::HalfSpace3d::try_new(d3::Vec3::Y, 0.0).unwrap(),
        )),
    )
    .unwrap();
    let near = w3
        .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::new(0.0, 0.4, 0.0)))
        .unwrap();
    let far = w3
        .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::new(0.0, 100.0, 0.0)))
        .unwrap();
    for b in [near, far] {
        w3.attach_shape(
            b,
            d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    w3.sync_queries().unwrap();
    assert_eq!(w3.count_awake_candidate_pairs_up_to(16), Ok(1));
    assert_eq!(
        w3.count_awake_candidate_pairs_up_to(0),
        Err(d3::PhysicsError::CapacityExceeded)
    );
    assert!(w3.validate_rollback_capacity(4, 4, 1, 4).is_ok());
    assert_eq!(
        w3.validate_rollback_capacity(4, 4, 0, 4),
        Err(d3::PhysicsError::CapacityExceeded)
    );
}

#[test]
fn kinematic_static_overlaps_match_rollback_budget_and_2d_enforces_hard_limits() {
    // 1. 3D: 1 static box + 2 non-overlapping kinematic boxes each overlapping the static box.
    //    Broadphase `ingest`/`detect` counts both Kinematic <-> Static pairs against `pairs`.
    let mut w3 = World3d::new();
    let static3 = w3
        .create_body(d3::BodyDesc3d::static_at(d3::Vec3::ZERO))
        .unwrap();
    w3.attach_shape(
        static3,
        d3::ShapeDesc3d::new(d3::Shape3d::Box(
            d3::Box3d::try_new(d3::Vec3::new(10.0, 0.5, 2.0)).unwrap(),
        )),
    )
    .unwrap();
    for x in [-4.0, 4.0] {
        let kin = w3
            .create_body(d3::BodyDesc3d::kinematic_at(d3::Vec3::new(x, 0.0, 0.0)))
            .unwrap();
        w3.attach_shape(
            kin,
            d3::ShapeDesc3d::new(d3::Shape3d::Box(
                d3::Box3d::try_new(d3::Vec3::splat(0.5)).unwrap(),
            )),
        )
        .unwrap();
    }
    w3.sync_queries().unwrap();
    assert_eq!(w3.count_awake_candidate_pairs_up_to(8), Ok(2));
    assert_eq!(
        w3.validate_rollback_capacity(4, 4, 1, 4),
        Err(d3::PhysicsError::CapacityExceeded)
    );
    w3.validate_rollback_capacity(4, 4, 2, 4).unwrap();
    w3.reserve_rollback_capacity(4, 4, 1, 4).unwrap();
    let before3 = w3.state_digest(d3::DigestMode::ExactInternal).unwrap();
    assert_eq!(w3.step(DT), Err(d3::PhysicsError::CapacityExceeded));
    assert_eq!(
        w3.state_digest(d3::DigestMode::ExactInternal).unwrap(),
        before3
    );
    w3.reserve_rollback_capacity(4, 4, 2, 4).unwrap();
    w3.step(DT).unwrap();
    w3.validate_invariants().unwrap();

    // 3D HalfSpace still follows the `(dynamic || is_sensor)` predicate for kinematic bodies.
    let mut w3_plane = World3d::new();
    let plane = w3_plane
        .create_body(d3::BodyDesc3d::static_at(d3::Vec3::ZERO))
        .unwrap();
    w3_plane
        .attach_shape(
            plane,
            d3::ShapeDesc3d::new(d3::Shape3d::HalfSpace(
                d3::HalfSpace3d::try_new(d3::Vec3::Y, 0.0).unwrap(),
            )),
        )
        .unwrap();
    let kin_plane = w3_plane
        .create_body(d3::BodyDesc3d::kinematic_at(d3::Vec3::new(0.0, 0.25, 0.0)))
        .unwrap();
    w3_plane
        .attach_shape(
            kin_plane,
            d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    w3_plane.sync_queries().unwrap();
    assert_eq!(w3_plane.count_awake_candidate_pairs_up_to(8), Ok(0));
    w3_plane.reserve_rollback_capacity(4, 4, 0, 2).unwrap();
    w3_plane.step(DT).unwrap();

    // 2. 2D: exact symmetric Kinematic <-> Static pair budget + hard bodies/shapes/pairs limits.
    let mut w2 = World2d::new();
    let static2 = w2
        .create_body(d2::BodyDesc2d::static_at(d2::Vec2::ZERO))
        .unwrap();
    w2.attach_shape(
        static2,
        d2::ShapeDesc2d::new(d2::Shape2d::Box(
            d2::Box2d::try_new(d2::Vec2::new(10.0, 0.5)).unwrap(),
        )),
    )
    .unwrap();
    let mut kin2 = Vec::new();
    for x in [-4.0, 4.0] {
        let k = w2
            .create_body(d2::BodyDesc2d::kinematic_at(d2::Vec2::new(x, 0.0)))
            .unwrap();
        w2.attach_shape(
            k,
            d2::ShapeDesc2d::new(d2::Shape2d::Box(
                d2::Box2d::try_new(d2::Vec2::splat(0.5)).unwrap(),
            )),
        )
        .unwrap();
        kin2.push(k);
    }
    w2.sync_queries().unwrap();
    assert_eq!(w2.count_awake_candidate_pairs_up_to(8), Ok(2));
    assert_eq!(
        w2.validate_rollback_capacity(3, 3, 1, 4),
        Err(d2::PhysicsError::CapacityExceeded)
    );
    w2.validate_rollback_capacity(3, 3, 2, 4).unwrap();

    // Hard body/shape/pair limits enforced atomically on World2d.
    w2.reserve_rollback_capacity(3, 3, 1, 4).unwrap();
    let before2 = w2.state_digest(d2::DigestMode::ExactInternal).unwrap();
    assert_eq!(
        w2.create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::Y * 5.0)),
        Err(d2::PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        w2.attach_shape(
            static2,
            d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.25).unwrap()))
        ),
        Err(d2::PhysicsError::CapacityExceeded)
    );
    let mut batch_out = Vec::new();
    let batch_shape = [d2::ShapeDesc2d::new(d2::Shape2d::Circle(
        d2::Circle2d::try_new(0.25).unwrap(),
    ))];
    assert_eq!(
        w2.create_bodies_batch(
            &[d2::BodyBatchItem2d {
                body: d2::BodyDesc2d::dynamic_at(d2::Vec2::Y * 6.0),
                shapes: &batch_shape,
                enabled: true,
            }],
            &mut batch_out,
        ),
        Err(d2::PhysicsError::CapacityExceeded)
    );
    assert!(batch_out.is_empty());
    assert_eq!(w2.step(DT), Err(d2::PhysicsError::CapacityExceeded));
    assert_eq!(
        w2.state_digest(d2::DigestMode::ExactInternal).unwrap(),
        before2
    );

    // Raising the pair limit allows stepping and single-body reconcile + sync_queries cleanly.
    w2.reserve_rollback_capacity(3, 3, 2, 4).unwrap();
    w2.step(DT).unwrap();
    let pose = w2.body_transform(kin2[0]).unwrap();
    w2.reconcile_body_state(
        kin2[0],
        d2::Transform2 {
            p: pose.p + d2::Vec2::new(0.01, 0.0),
            q: pose.q,
        },
        d2::Vec2::ZERO,
        0.0,
        d2::ReconcilePolicy::default(),
    )
    .unwrap();
    w2.sync_queries().unwrap();
    w2.validate_invariants().unwrap();
}

#[test]
fn p0_try_sync_transaction_distinguishes_custom_error_without_from_physics_error() {
    #[derive(Debug, PartialEq, Eq)]
    struct HostAbort(&'static str);

    // 2D
    let mut w2 = World2d::new();
    let b2 = w2
        .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::Y))
        .unwrap();
    w2.attach_shape(
        b2,
        d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w2.step(DT).unwrap();
    let before2 = w2.state_digest(d2::DigestMode::ExactInternal).unwrap();
    let moves2 = w2.moved_bodies().to_vec();
    let mut scratch2 = d2::SyncTransactionScratch2d::default();
    let err2 = w2.try_sync_transaction_with_scratch(&mut scratch2, |world| {
        world.step(DT).unwrap();
        Err::<(), _>(HostAbort("2d_rollback"))
    });
    assert_eq!(
        err2,
        Err(TransactionError::Operation(HostAbort("2d_rollback")))
    );
    assert_eq!(
        w2.state_digest(d2::DigestMode::ExactInternal).unwrap(),
        before2
    );
    assert_eq!(w2.moved_bodies(), moves2.as_slice());

    // 3D
    let mut w3 = World3d::new();
    let b3 = w3
        .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::Y))
        .unwrap();
    w3.attach_shape(
        b3,
        d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w3.step(DT).unwrap();
    let before3 = w3.state_digest(d3::DigestMode::ExactInternal).unwrap();
    let moves3 = w3.moved_bodies().to_vec();
    let mut scratch3 = d3::SyncTransactionScratch3d::default();
    let err3 = w3.try_sync_transaction_with_scratch(&mut scratch3, |world| {
        world.step(DT).unwrap();
        Err::<(), _>(HostAbort("3d_rollback"))
    });
    assert_eq!(
        err3,
        Err(TransactionError::Operation(HostAbort("3d_rollback")))
    );
    assert_eq!(
        w3.state_digest(d3::DigestMode::ExactInternal).unwrap(),
        before3
    );
    assert_eq!(w3.moved_bodies(), moves3.as_slice());
}

#[test]
fn p1_determinism_log_toggle_and_binary_exclusion_2d_and_3d() {
    // 2D
    let mut w2 = World2d::new();
    let b2 = w2
        .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::Y))
        .unwrap();
    w2.attach_shape(
        b2,
        d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w2.set_determinism_log_enabled(true);
    w2.step(DT).unwrap();
    assert!(!w2.last_determinism_log().entries().is_empty());
    assert_eq!(
        w2.last_determinism_log().entries()[0].step_index,
        w2.step_index()
    );
    let mut bytes2 = Vec::new();
    w2.encode_binary_state(&mut bytes2).unwrap();
    let mut restored2 = World2d::new();
    restored2.set_determinism_log_enabled(true);
    restored2.step(DT).unwrap();
    assert!(!restored2.last_determinism_log().entries().is_empty());
    restored2.decode_binary_state(&bytes2).unwrap();
    assert!(
        restored2.last_determinism_log().entries().is_empty(),
        "2D binary decode must clear transient DeterminismLog"
    );
    w2.set_determinism_log_enabled(false);
    w2.step(DT).unwrap();
    assert!(w2.last_determinism_log().entries().is_empty());

    // 3D
    let mut w3 = World3d::new();
    let b3 = w3
        .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::Y))
        .unwrap();
    w3.attach_shape(
        b3,
        d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w3.set_determinism_log_enabled(true);
    w3.step(DT).unwrap();
    assert!(!w3.last_determinism_log().entries().is_empty());
    assert_eq!(
        w3.last_determinism_log().entries()[0].step_index,
        w3.step_index()
    );
    let mut bytes3 = Vec::new();
    w3.encode_binary_state(&mut bytes3).unwrap();
    let mut restored3 = World3d::new();
    restored3.set_determinism_log_enabled(true);
    restored3.step(DT).unwrap();
    assert!(!restored3.last_determinism_log().entries().is_empty());
    restored3.decode_binary_state(&bytes3).unwrap();
    assert!(restored3.last_determinism_log().entries().is_empty());
    w3.set_determinism_log_enabled(false);
    w3.step(DT).unwrap();
    assert!(w3.last_determinism_log().entries().is_empty());
}

#[cfg(feature = "character")]
#[test]
fn p0_and_p1_character_reject_without_mutation_and_typed_snapshots_2d_and_3d() {
    use baryx::character::{
        CharacterSettings2d, CharacterSettings3d, CharacterSnapshot2d, CharacterSnapshot3d,
        CharacterVirtual2d, CharacterVirtual3d, GroundState, UpdateSettings,
    };
    let reject_policy = d2::ReconcilePolicy {
        on_exceed_threshold: OverThresholdAction::RejectWithoutMutation,
        ..Default::default()
    };

    // 2D character with ground contact + typed snapshot + binary alias.
    let mut w2 = World2d::new();
    let floor2 = w2
        .create_body(d2::BodyDesc2d::static_at(d2::Vec2::new(0.0, -0.5)))
        .unwrap();
    w2.attach_shape(
        floor2,
        d2::ShapeDesc2d::new(d2::Shape2d::Box(
            d2::Box2d::try_new(d2::Vec2::new(10.0, 0.5)).unwrap(),
        )),
    )
    .unwrap();
    w2.sync_queries().unwrap();
    let mut c2 =
        CharacterVirtual2d::new(CharacterSettings2d::default(), d2::Vec2::new(0.0, 0.85)).unwrap();
    let mut cmd2 = d2::CommandBuffer2d::default();
    for _ in 0..10 {
        let view = w2.query_view().unwrap();
        c2.extended_update(
            DT,
            d2::Vec2::new(0.0, -9.81),
            UpdateSettings::default(),
            &view,
            &mut cmd2,
        )
        .unwrap();
    }
    assert_eq!(c2.ground_state(), GroundState::OnGround);
    let digest2 = c2.state_digest();
    assert_eq!(
        c2.reconcile_state(
            c2.position() + d2::Vec2::new(3.0, 0.0),
            d2::Vec2::X,
            reject_policy
        ),
        Ok(d2::ReconcileOutcome::ExceededThreshold)
    );
    assert_eq!(c2.state_digest(), digest2);
    assert_eq!(c2.ground_state(), GroundState::OnGround);

    let mut snap2 = CharacterSnapshot2d::default();
    assert!(!snap2.is_valid());
    assert!(c2.restore_snapshot(&snap2).is_err());
    c2.capture_snapshot(&mut snap2);
    assert!(snap2.is_valid());
    let mut bin_capture = Vec::new();
    let mut bin_encode = Vec::new();
    c2.capture_state(&mut bin_capture);
    c2.encode_binary_state(&mut bin_encode);
    assert_eq!(bin_capture, bin_encode);
    c2.set_position(d2::Vec2::new(9.0, 9.0)).unwrap();
    assert_ne!(c2.state_digest(), digest2);
    c2.restore_snapshot(&snap2).unwrap();
    assert_eq!(c2.state_digest(), digest2);
    assert_eq!(c2.ground_state(), GroundState::OnGround);
    // Peer-id mismatch must reject without mutating.
    let mut other2 = CharacterVirtual2d::new(CharacterSettings2d::default(), d2::Vec2::ZERO)
        .unwrap()
        .with_peer_id(42);
    let other2_digest = other2.state_digest();
    assert!(other2.restore_snapshot(&snap2).is_err());
    assert_eq!(other2.state_digest(), other2_digest);
    c2.set_position(d2::Vec2::new(5.0, 5.0)).unwrap();
    c2.decode_binary_state(&bin_encode).unwrap();
    assert_eq!(c2.state_digest(), digest2);

    // 3D character with ground contact + typed snapshot + binary alias.
    let mut w3 = World3d::new();
    let floor3 = w3
        .create_body(d3::BodyDesc3d::static_at(d3::Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    w3.attach_shape(
        floor3,
        d3::ShapeDesc3d::new(d3::Shape3d::Box(
            d3::Box3d::try_new(d3::Vec3::new(10.0, 0.5, 10.0)).unwrap(),
        )),
    )
    .unwrap();
    w3.sync_queries().unwrap();
    let mut c3 = CharacterVirtual3d::new(
        CharacterSettings3d::default(),
        d3::Vec3::new(0.0, 0.85, 0.0),
    )
    .unwrap();
    let mut cmd3 = d3::CommandBuffer3d::default();
    for _ in 0..10 {
        let view = w3.query_view().unwrap();
        c3.extended_update(
            DT,
            d3::Vec3::new(0.0, -9.81, 0.0),
            UpdateSettings::default(),
            &view,
            &mut cmd3,
        )
        .unwrap();
    }
    assert_eq!(c3.ground_state(), GroundState::OnGround);
    let digest3 = c3.state_digest();
    assert_eq!(
        c3.reconcile_state(
            c3.position() + d3::Vec3::new(3.0, 0.0, 0.0),
            d3::Vec3::X,
            reject_policy,
        ),
        Ok(d3::ReconcileOutcome::ExceededThreshold)
    );
    assert_eq!(c3.state_digest(), digest3);
    assert_eq!(c3.ground_state(), GroundState::OnGround);

    let mut snap3 = CharacterSnapshot3d::default();
    assert!(c3.restore_snapshot(&snap3).is_err());
    c3.capture_snapshot(&mut snap3);
    assert!(snap3.is_valid());
    let mut bin3 = Vec::new();
    c3.encode_binary_state(&mut bin3);
    c3.set_position(d3::Vec3::new(9.0, 9.0, 9.0)).unwrap();
    c3.restore_snapshot(&snap3).unwrap();
    assert_eq!(c3.state_digest(), digest3);
    c3.set_position(d3::Vec3::new(4.0, 4.0, 4.0)).unwrap();
    c3.decode_binary_state(&bin3).unwrap();
    assert_eq!(c3.state_digest(), digest3);
}

#[cfg(feature = "vehicle")]
#[test]
fn p0_and_p2_vehicle_reconcile_reject_without_mutation_sleep_and_wheel_tolerance() {
    use baryx::vehicle::*;
    let mut world = World3d::new();
    let ground = world
        .create_body(d3::BodyDesc3d::static_at(d3::Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    world
        .attach_shape(
            ground,
            d3::ShapeDesc3d::new(d3::Shape3d::Box(
                d3::Box3d::try_new(d3::Vec3::new(20.0, 0.5, 20.0)).unwrap(),
            )),
        )
        .unwrap();
    let chassis = world
        .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::new(0.0, 0.8, 0.0)))
        .unwrap();
    let mut hull = d3::ShapeDesc3d::new(d3::Shape3d::Box(
        d3::Box3d::try_new(d3::Vec3::new(0.8, 0.2, 1.5)).unwrap(),
    ));
    hull.density = 500.0;
    world.attach_shape(chassis, hull).unwrap();
    let wheels = [(-0.8, 1.2), (0.8, 1.2), (-0.8, -1.2), (0.8, -1.2)]
        .map(|(x, z)| WheelDesc3d::new(d3::Vec3::new(x, 0.0, z)));
    let mut car =
        VehicleController3d::register(&mut world, 1, chassis, VehicleDesc3d::new(wheels.into()))
            .unwrap();
    for _ in 0..10 {
        car.step(&mut world, DT, VehicleInput::default()).unwrap();
    }

    let pose = world.body_transform(chassis).unwrap();
    let (lin, ang) = world.body_velocity(chassis).unwrap();
    let base_wheels: Vec<WheelCorrection3d> = (0..4)
        .map(|i| {
            let ws = car.wheel_state(&world, i).unwrap();
            WheelCorrection3d {
                spin_angle: ws.spin_angle,
                angular_velocity: ws.angular_velocity,
                compression: ws.compression,
            }
        })
        .collect();

    // 1. Over-threshold RejectWithoutMutation leaves BOTH world and vehicle frame untouched.
    let reject_policy = d3::ReconcilePolicy {
        on_exceed_threshold: OverThresholdAction::RejectWithoutMutation,
        ..Default::default()
    };
    let digest_before = world.state_digest(d3::DigestMode::ExactInternal).unwrap();
    let state_before = car.capture_state(&world).unwrap();
    let far_pose = d3::BodyPose3d::new(pose.p + d3::Vec3::new(5.0, 0.0, 0.0), pose.q);
    let mut mutated_wheels = base_wheels.clone();
    mutated_wheels[0].spin_angle += 1.2;
    mutated_wheels[0].angular_velocity += 8.0;
    assert_eq!(
        car.reconcile_state_with_sleep(
            &mut world,
            far_pose,
            lin,
            ang,
            &mutated_wheels,
            reject_policy,
            Some(true),
            WheelReconcileTolerance::DEFAULT_SOFT,
        ),
        Ok(d3::ReconcileOutcome::ExceededThreshold)
    );
    assert_eq!(
        world.state_digest(d3::DigestMode::ExactInternal).unwrap(),
        digest_before
    );
    assert_eq!(car.capture_state(&world).unwrap(), state_before);
    assert_eq!(world.is_body_awake(chassis), Some(true));

    // 2. Sub-tolerance wheel jitter (including TAU wrap-around on spin_angle) skips cleanly.
    let mut jittered_wheels = base_wheels.clone();
    jittered_wheels[0].spin_angle = base_wheels[0].spin_angle + core::f32::consts::TAU - 0.002;
    jittered_wheels[1].angular_velocity = base_wheels[1].angular_velocity + 0.01;
    jittered_wheels[2].compression = base_wheels[2].compression + 0.0005;
    assert_eq!(
        car.reconcile_state_with_sleep(
            &mut world,
            pose,
            lin,
            ang,
            &jittered_wheels,
            d3::ReconcilePolicy::default(),
            None,
            WheelReconcileTolerance::DEFAULT_SOFT,
        ),
        Ok(d3::ReconcileOutcome::Skipped)
    );
    assert_eq!(car.capture_state(&world).unwrap(), state_before);

    // 3. Above-tolerance wheel delta triggers SoftReconciled and updates wheel state.
    let mut big_wheel_delta = base_wheels.clone();
    big_wheel_delta[0].angular_velocity = base_wheels[0].angular_velocity + 1.5;
    assert_eq!(
        car.reconcile_state_with_sleep(
            &mut world,
            pose,
            lin,
            ang,
            &big_wheel_delta,
            d3::ReconcilePolicy::default(),
            None,
            WheelReconcileTolerance::DEFAULT_SOFT,
        ),
        Ok(d3::ReconcileOutcome::SoftReconciled)
    );
    assert!(
        (car.wheel_state(&world, 0).unwrap().angular_velocity
            - big_wheel_delta[0].angular_velocity)
            .abs()
            < 1e-5
    );

    // 4. Authoritative sleep: spinning wheels (> 0.17 rad/s) atomically reject sleep without
    //    mutating chassis or vehicle state; stopped wheels put the vehicle cleanly to sleep,
    //    and `Some(false)` wakes it back up.
    let before_failed_sleep_digest = world.state_digest(d3::DigestMode::ExactInternal).unwrap();
    let before_failed_sleep_car = car.capture_state(&world).unwrap();
    assert_eq!(
        car.reconcile_state_with_sleep(
            &mut world,
            pose,
            d3::Vec3::ZERO,
            d3::Vec3::ZERO,
            &big_wheel_delta,
            d3::ReconcilePolicy::default(),
            Some(true),
            WheelReconcileTolerance::DEFAULT_SOFT,
        ),
        Err(d3::PhysicsError::InvalidParameter)
    );
    assert_eq!(
        world.state_digest(d3::DigestMode::ExactInternal).unwrap(),
        before_failed_sleep_digest
    );
    assert_eq!(car.capture_state(&world).unwrap(), before_failed_sleep_car);

    let mut stopped_wheels = big_wheel_delta.clone();
    for w in &mut stopped_wheels {
        w.angular_velocity = 0.0;
    }
    assert_eq!(
        car.reconcile_state_with_sleep(
            &mut world,
            pose,
            d3::Vec3::ZERO,
            d3::Vec3::ZERO,
            &stopped_wheels,
            d3::ReconcilePolicy::default(),
            Some(true),
            WheelReconcileTolerance::DEFAULT_SOFT,
        ),
        Ok(d3::ReconcileOutcome::SoftReconciled)
    );
    assert_eq!(world.is_body_awake(chassis), Some(false));

    // 4b. While the chassis is ALREADY sleeping, authoritative_sleeping = Some(true) with
    //     spinning wheels MUST still reject atomically (under both tight and wide tolerances),
    //     whereas an over-threshold pose under RejectWithoutMutation still short-circuits cleanly.
    let sleeping_digest = world.state_digest(d3::DigestMode::ExactInternal).unwrap();
    let sleeping_car = car.capture_state(&world).unwrap();
    let mut spinning_wheels = stopped_wheels.clone();
    spinning_wheels[0].angular_velocity = 12.0;
    for tol in [
        WheelReconcileTolerance::DEFAULT_SOFT,
        WheelReconcileTolerance {
            spin_angle: 100.0,
            angular_velocity: 100.0,
            compression: 1.0,
        },
    ] {
        assert_eq!(
            car.reconcile_state_with_sleep(
                &mut world,
                pose,
                d3::Vec3::ZERO,
                d3::Vec3::ZERO,
                &spinning_wheels,
                d3::ReconcilePolicy::default(),
                Some(true),
                tol,
            ),
            Err(d3::PhysicsError::InvalidParameter),
            "spinning wheels must not be committed onto an already-sleeping chassis"
        );
        assert_eq!(
            world.state_digest(d3::DigestMode::ExactInternal).unwrap(),
            sleeping_digest
        );
        assert_eq!(car.capture_state(&world).unwrap(), sleeping_car);
        assert_eq!(world.is_body_awake(chassis), Some(false));
    }
    assert_eq!(
        car.reconcile_state_with_sleep(
            &mut world,
            far_pose,
            d3::Vec3::ZERO,
            d3::Vec3::ZERO,
            &spinning_wheels,
            reject_policy,
            Some(true),
            WheelReconcileTolerance::DEFAULT_SOFT,
        ),
        Ok(d3::ReconcileOutcome::ExceededThreshold)
    );
    assert_eq!(
        world.state_digest(d3::DigestMode::ExactInternal).unwrap(),
        sleeping_digest
    );
    assert_eq!(car.capture_state(&world).unwrap(), sleeping_car);

    assert_eq!(
        car.reconcile_state_with_sleep(
            &mut world,
            pose,
            d3::Vec3::ZERO,
            d3::Vec3::ZERO,
            &stopped_wheels,
            d3::ReconcilePolicy::default(),
            Some(false),
            WheelReconcileTolerance::DEFAULT_SOFT,
        ),
        Ok(d3::ReconcileOutcome::SoftReconciled)
    );
    assert_eq!(world.is_body_awake(chassis), Some(true));
    world.sync_queries().unwrap();
}

fn exercise_generic_2d_host<Pos: WorldPos2>(
    mut world: World2dCore<Pos>,
    shift_small: impl Fn(Pos::Transform) -> Pos::Transform,
    shift_far: impl Fn(Pos::Transform) -> Pos::Transform,
    query_point_of: impl Fn(Pos::Transform) -> Pos,
) {
    let body = world
        .create_body(d2::BodyDesc2d::dynamic_at(Pos::from_dvec2(
            world.local_origin().offset(d2::Vec2::Y),
        )))
        .unwrap();
    let shape = world
        .attach_shape(
            body,
            d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
    world.set_determinism_log_enabled(true);
    world.step(DT).unwrap();
    assert!(!world.last_determinism_log().entries().is_empty());
    assert!(!world.moved_bodies().is_empty());
    let mut moved_copy = Vec::new();
    world.copy_moved_bodies_into(&mut moved_copy);
    assert_eq!(moved_copy.as_slice(), world.moved_bodies());

    let mut snap = d2::World2dCoreSnapshot::<Pos>::default();
    world.capture_snapshot(&mut snap);
    let tf = world.body_transform(body).unwrap();
    assert_eq!(snap.body_transform(body), Some(tf));
    assert!(snap.body_change_flags(&world, body).is_empty());

    // Generic query_aabb + overlap_point validation & hits.
    let mut out = vec![shape];
    assert_eq!(
        world.query_aabb(
            d2::Aabb2::new(d2::Vec2::splat(f32::NAN), d2::Vec2::ONE),
            d2::QueryFilter2d::ALL,
            &mut out,
        ),
        Err(d2::PhysicsError::NonFinite)
    );
    assert_eq!(out, [shape], "invalid query must not clobber out");
    assert_eq!(
        world.query_aabb(
            d2::Aabb2::new(d2::Vec2::ONE, d2::Vec2::ZERO),
            d2::QueryFilter2d::ALL,
            &mut out,
        ),
        Err(d2::PhysicsError::InvalidParameter)
    );
    world
        .overlap_point(query_point_of(tf), d2::QueryFilter2d::ALL, &mut out)
        .unwrap();
    assert_eq!(out, [shape]);

    // Generic reject-without-mutation reconcile + soft reconcile + diff.
    let reject = d2::ReconcilePolicy {
        on_exceed_threshold: OverThresholdAction::RejectWithoutMutation,
        ..Default::default()
    };
    let digest_before = world.state_digest(d2::DigestMode::ExactInternal).unwrap();
    assert_eq!(
        world.reconcile_body_state_with_sleep(
            body,
            shift_far(tf),
            d2::Vec2::ZERO,
            0.0,
            reject,
            Some(true),
        ),
        Ok(d2::ReconcileOutcome::ExceededThreshold)
    );
    assert_eq!(
        world.state_digest(d2::DigestMode::ExactInternal).unwrap(),
        digest_before
    );
    assert_eq!(
        world.reconcile_body_state(body, shift_small(tf), d2::Vec2::ZERO, 0.0, reject),
        Ok(d2::ReconcileOutcome::SoftReconciled)
    );
    assert_eq!(
        snap.body_change_flags(&world, body),
        d2::BodyChangeFlags::POSE | d2::BodyChangeFlags::VELOCITY
    );

    // Generic binary roundtrip + capacity validation + scratch transaction.
    let mut bytes = Vec::new();
    world.encode_binary_state(&mut bytes).unwrap();
    let mut peer = World2dCore::<Pos>::new();
    peer.decode_binary_state(&bytes).unwrap();
    assert!(peer.last_determinism_log().entries().is_empty());
    assert!(d2::diff_world_state_2d(&world, &peer).is_none());
    let pairs = peer.count_awake_candidate_pairs_up_to(16).unwrap();
    peer.validate_rollback_capacity(4, 4, pairs, 4).unwrap();

    let mut tx_scratch = d2::SyncTransactionScratch2d::<Pos>::default();
    let peer_digest = peer.state_digest(d2::DigestMode::ExactInternal).unwrap();
    let tx_err = peer.try_sync_transaction_with_scratch(&mut tx_scratch, |w| {
        w.step(DT).unwrap();
        Err::<(), _>("abort")
    });
    assert_eq!(tx_err, Err(TransactionError::Operation("abort")));
    assert_eq!(
        peer.state_digest(d2::DigestMode::ExactInternal).unwrap(),
        peer_digest
    );
}

#[test]
fn p2_generic_world2d_core_host_parity_f32_and_f64() {
    exercise_generic_2d_host::<d2::Vec2>(
        World2d::new(),
        |tf| d2::Transform2 {
            p: tf.p + d2::Vec2::new(0.01, 0.0),
            q: tf.q,
        },
        |tf| d2::Transform2 {
            p: tf.p + d2::Vec2::new(5.0, 0.0),
            q: tf.q,
        },
        |tf| tf.p,
    );

    #[cfg(feature = "f64-world")]
    {
        let origin = d2::DVec2::new(100_000.0, -50_000.0);
        let world_f64 =
            d2::World2dF64::try_with_origin(origin, d2::Vec2::new(0.0, -9.81), Default::default())
                .unwrap();
        exercise_generic_2d_host::<d2::DVec2>(
            world_f64,
            |tf| d2::WorldTransform2F64 {
                p: tf.p.offset(d2::Vec2::new(0.01, 0.0)),
                q: tf.q,
            },
            |tf| d2::WorldTransform2F64 {
                p: tf.p.offset(d2::Vec2::new(5.0, 0.0)),
                q: tf.q,
            },
            |tf| tf.p,
        );
    }
}
