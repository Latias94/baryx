//! Dimension-agnostic 2D / 3D / `f64-world` shared runtime parity contract suite.
//!
//! Any shared runtime invariant verified here runs identically across `World2d`, `World2dF64`,
//! `World3d`, and `World3dF64` (plus `DeltaEncoder*`, `DeltaDecoder*`, `WorldRecorder*`,
//! `WorldReplayer*`, and `CharacterVirtual2d`/`3d`) so silent cross-dimension behavioral drift
//! fails CI immediately.

#![cfg(all(
    feature = "2d",
    feature = "3d",
    feature = "f64-world",
    feature = "character"
))]

use baryx::character::{
    CharacterSettings2d, CharacterSettings3d, CharacterVirtual2d, CharacterVirtual3d,
    UpdateSettings,
};
use baryx::d2::{
    BodyDesc2d, BodyId as BodyId2d, Circle2d, CollisionFilter as Filter2d, CommandBuffer2d,
    CoreCheckpoint2d, CoreCheckpoint2dF64, DVec2, DigestMode as DigestMode2d,
    InlineScheduler as InlineScheduler2d, PhysicsError, QueryFilter2d, Ray2d,
    ReconcileOutcome as ReconcileOutcome2d, ReconcilePolicy as ReconcilePolicy2d, Rot2, Shape2d,
    ShapeDesc2d, Transform2, Vec2, World2d, World2dF64, WorldTransform2F64,
};
use baryx::d3::{
    BodyDesc3d, BodyId as BodyId3d, BodyPose3d, CollisionFilter as Filter3d, CommandBuffer3d,
    CoreCheckpoint3d, DVec3, DigestMode as DigestMode3d, Quat, QueryFilter3d, Ray3d,
    ReconcileOutcome as ReconcileOutcome3d, ReconcilePolicy as ReconcilePolicy3d, Shape3d,
    ShapeDesc3d, Sphere3d, SymMat3, Vec3, World3d, World3dF64,
};
use baryx::delta::{
    DeltaDecoder2d, DeltaDecoder2dF64, DeltaDecoder3d, DeltaDecoder3dF64, DeltaEncoder2d,
    DeltaEncoder2dF64, DeltaEncoder3d, DeltaEncoder3dF64, DeltaFrame2d, DeltaFrame3d,
};
use baryx::recording::{
    WorldRecorder2d, WorldRecorder2dF64, WorldRecorder3d, WorldRecorder3dF64, WorldReplayer2d,
    WorldReplayer2dF64, WorldReplayer3d, WorldReplayer3dF64,
};

const DT: f32 = 1.0 / 60.0;

// ---------------------------------------------------------------------------
// 1. Degenerate / zero rotation rejection across all four worlds (atomic)
// ---------------------------------------------------------------------------

#[test]
fn parity_zero_rotation_rejected_atomically_across_all_worlds() {
    let zero_rot2 = Rot2 { cos: 0.0, sin: 0.0 };
    let zero_quat = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);

    // World2d
    let mut w2 = World2d::new();
    let mut d2 = BodyDesc2d::dynamic_at(Vec2::new(1.0, 2.0));
    d2.rotation = zero_rot2;
    assert_eq!(w2.create_body(d2), Err(PhysicsError::InvalidParameter));
    let b2 = w2.create_body(BodyDesc2d::dynamic_at(Vec2::Y)).unwrap();
    assert_eq!(
        w2.set_body_transform(
            b2,
            Transform2 {
                p: Vec2::X,
                q: zero_rot2
            }
        ),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w2.body_transform(b2).unwrap().p, Vec2::Y);

    // World2dF64
    let mut w2f = World2dF64::new();
    let mut d2f = BodyDesc2d::dynamic_at(Vec2::ZERO);
    d2f.rotation = zero_rot2;
    assert_eq!(
        w2f.create_body_f64(DVec2::new(10_000.0, 2.0), d2f),
        Err(PhysicsError::InvalidParameter)
    );
    let b2f = w2f
        .create_body_f64(
            DVec2::new(10_000.0, 1.0),
            BodyDesc2d::dynamic_at(Vec2::ZERO),
        )
        .unwrap();
    assert_eq!(
        w2f.set_body_transform(
            b2f,
            WorldTransform2F64 {
                p: DVec2::new(10_005.0, 1.0),
                q: zero_rot2,
            }
        ),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w2f.body_transform_f64(b2f).unwrap().p,
        DVec2::new(10_000.0, 1.0)
    );

    // World3d
    let mut w3 = World3d::new();
    let mut d3 = BodyDesc3d::dynamic_at(Vec3::Y);
    d3.rotation = zero_quat;
    assert_eq!(w3.create_body(d3), Err(PhysicsError::InvalidParameter));
    let b3 = w3.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    assert_eq!(
        w3.set_body_transform(b3, Vec3::X, zero_quat),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w3.body_transform(b3).unwrap().p, Vec3::Y);

    // World3dF64
    let mut w3f = World3dF64::new();
    let mut d3f = BodyDesc3d::<DVec3>::dynamic_at(DVec3::new(10_000.0, 2.0, 0.0));
    d3f.rotation = zero_quat;
    assert_eq!(w3f.create_body(d3f), Err(PhysicsError::InvalidParameter));
    let b3f = w3f
        .create_body(BodyDesc3d::<DVec3>::dynamic_at(DVec3::new(
            10_000.0, 1.0, 0.0,
        )))
        .unwrap();
    assert_eq!(
        w3f.set_body_transform(b3f, DVec3::new(10_005.0, 1.0, 0.0), zero_quat),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w3f.body_transform(b3f).unwrap().p,
        DVec3::new(10_000.0, 1.0, 0.0)
    );
}

// ---------------------------------------------------------------------------
// 2. Mass-override preservation across set_shape_sensor & set_shape_filter
// ---------------------------------------------------------------------------

#[test]
fn parity_mass_override_preserved_across_sensor_and_filter_edits() {
    let target_mass = 42.0_f32;
    let expected_inv_mass = 1.0 / target_mass;

    // World2d
    let mut w2 = World2d::new();
    let b2 = w2.create_body(BodyDesc2d::dynamic_at(Vec2::Y)).unwrap();
    let s2 = w2
        .attach_shape(
            b2,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
    w2.set_body_mass_properties(b2, target_mass, Vec2::ZERO, 12.0)
        .unwrap();
    w2.set_shape_filter(s2, Filter2d::new(0b10, 0b11)).unwrap();
    w2.set_shape_tangent_speed(s2, 1.5).unwrap();
    w2.sync_queries().unwrap();
    let inv2 = w2
        .query_view()
        .unwrap()
        .inverse_mass_at_point(b2, Vec2::Y, Vec2::Y)
        .unwrap();
    assert!((inv2 - expected_inv_mass).abs() < 1e-5);
    // Toggling sensor participation rebuilds fixture mass and clears manual override in both 2D & 3D.
    w2.set_shape_sensor(s2, true).unwrap();
    w2.set_shape_sensor(s2, false).unwrap();
    w2.sync_queries().unwrap();
    let rebuilt2 = w2
        .query_view()
        .unwrap()
        .inverse_mass_at_point(b2, Vec2::Y, Vec2::Y)
        .unwrap();
    assert!((rebuilt2 - expected_inv_mass).abs() > 1e-2);

    // World2dF64
    let mut w2f = World2dF64::new();
    let pos2f = DVec2::new(500.0, 1.0);
    let b2f = w2f
        .create_body_f64(pos2f, BodyDesc2d::dynamic_at(Vec2::ZERO))
        .unwrap();
    let s2f = w2f
        .attach_shape(
            b2f,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
    w2f.set_body_mass_properties(b2f, target_mass, Vec2::ZERO, 12.0)
        .unwrap();
    w2f.set_shape_filter(s2f, Filter2d::new(0b10, 0b11))
        .unwrap();
    w2f.set_shape_tangent_speed(s2f, 1.5).unwrap();
    w2f.sync_queries().unwrap();
    let inv2f = w2f
        .query_view()
        .unwrap()
        .inverse_mass_at_point(b2f, pos2f, Vec2::Y)
        .unwrap();
    assert!((inv2f - expected_inv_mass).abs() < 1e-5);
    w2f.set_shape_sensor(s2f, true).unwrap();
    w2f.set_shape_sensor(s2f, false).unwrap();
    w2f.sync_queries().unwrap();
    let rebuilt2f = w2f
        .query_view()
        .unwrap()
        .inverse_mass_at_point(b2f, pos2f, Vec2::Y)
        .unwrap();
    assert!((rebuilt2f - expected_inv_mass).abs() > 1e-2);

    // World3d
    let mut w3 = World3d::new();
    let b3 = w3.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    let s3 = w3
        .attach_shape(
            b3,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    w3.set_body_mass_properties(
        b3,
        target_mass,
        Vec3::ZERO,
        SymMat3::from_diagonal(Vec3::splat(12.0)),
    )
    .unwrap();
    w3.set_shape_filter(s3, Filter3d::new(0b10, 0b11)).unwrap();
    w3.set_shape_tangent_speed(s3, 1.5).unwrap();
    let inv3 = w3.inverse_mass_at_point(b3, Vec3::Y, Vec3::Y).unwrap();
    assert!((inv3 - expected_inv_mass).abs() < 1e-5);
    w3.set_shape_sensor(s3, true).unwrap();
    w3.set_shape_sensor(s3, false).unwrap();
    let rebuilt3 = w3.inverse_mass_at_point(b3, Vec3::Y, Vec3::Y).unwrap();
    assert!((rebuilt3 - expected_inv_mass).abs() > 1e-2);

    // World3dF64
    let mut w3f = World3dF64::new();
    let pos3f = DVec3::new(500.0, 1.0, 0.0);
    let b3f = w3f
        .create_body(BodyDesc3d::<DVec3>::dynamic_at(pos3f))
        .unwrap();
    let s3f = w3f
        .attach_shape(
            b3f,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    w3f.set_body_mass_properties(
        b3f,
        target_mass,
        Vec3::ZERO,
        SymMat3::from_diagonal(Vec3::splat(12.0)),
    )
    .unwrap();
    w3f.set_shape_filter(s3f, Filter3d::new(0b10, 0b11))
        .unwrap();
    w3f.set_shape_tangent_speed(s3f, 1.5).unwrap();
    let inv3f = w3f.inverse_mass_at_point(b3f, pos3f, Vec3::Y).unwrap();
    assert!((inv3f - expected_inv_mass).abs() < 1e-5);
    w3f.set_shape_sensor(s3f, true).unwrap();
    w3f.set_shape_sensor(s3f, false).unwrap();
    let rebuilt3f = w3f.inverse_mass_at_point(b3f, pos3f, Vec3::Y).unwrap();
    assert!((rebuilt3f - expected_inv_mass).abs() > 1e-2);
}

// ---------------------------------------------------------------------------
// 3. Sleeping reconcile preserves sleeping state under sub-threshold deltas
// ---------------------------------------------------------------------------

#[test]
fn parity_reconcile_sleeping_body_respects_policy_across_all_worlds() {
    // World2d
    let mut w2 = World2d::new();
    let mut d2 = BodyDesc2d::dynamic_at(Vec2::new(0.0, 2.0));
    d2.start_asleep = true;
    let b2 = w2.create_body(d2).unwrap();
    w2.attach_shape(
        b2,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w2.step_with_scheduler(DT, &InlineScheduler2d).unwrap();
    assert_eq!(w2.is_body_awake(b2), Some(false));
    let outcome2 = w2
        .reconcile_body_state(
            b2,
            Transform2 {
                p: Vec2::new(0.002, 2.0),
                q: Rot2::IDENTITY,
            },
            Vec2::ZERO,
            0.0,
            ReconcilePolicy2d::default(),
        )
        .unwrap();
    assert_eq!(outcome2, ReconcileOutcome2d::SoftReconciled);
    assert_eq!(w2.is_body_awake(b2), Some(false));

    // World2dF64
    let mut w2f = World2dF64::new();
    let mut d2f = BodyDesc2d::dynamic_at(Vec2::ZERO);
    d2f.start_asleep = true;
    let b2f = w2f.create_body_f64(DVec2::new(1000.0, 2.0), d2f).unwrap();
    w2f.attach_shape(
        b2f,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w2f.step_with_scheduler(DT, &InlineScheduler2d).unwrap();
    assert_eq!(w2f.is_body_awake(b2f), Some(false));
    let outcome2f = w2f
        .reconcile_body_state(
            b2f,
            WorldTransform2F64 {
                p: DVec2::new(1000.002, 2.0),
                q: Rot2::IDENTITY,
            },
            Vec2::ZERO,
            0.0,
            ReconcilePolicy2d::default(),
        )
        .unwrap();
    assert_eq!(outcome2f, ReconcileOutcome2d::SoftReconciled);
    assert_eq!(w2f.is_body_awake(b2f), Some(false));

    // World3d
    let mut w3 = World3d::new();
    let mut d3 = BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.0, 0.0));
    d3.start_asleep = true;
    let b3 = w3.create_body(d3).unwrap();
    w3.attach_shape(
        b3,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w3.step(DT).unwrap();
    assert_eq!(w3.is_body_awake(b3), Some(false));
    let outcome3 = w3
        .reconcile_body_state(
            b3,
            BodyPose3d::new(Vec3::new(0.002, 2.0, 0.0), Quat::IDENTITY),
            Vec3::ZERO,
            Vec3::ZERO,
            ReconcilePolicy3d::default(),
        )
        .unwrap();
    assert_eq!(outcome3, ReconcileOutcome3d::SoftReconciled);
    assert_eq!(w3.is_body_awake(b3), Some(false));

    // World3dF64
    let mut w3f = World3dF64::new();
    let mut d3f = BodyDesc3d::<DVec3>::dynamic_at(DVec3::new(1000.0, 2.0, 0.0));
    d3f.start_asleep = true;
    let b3f = w3f.create_body(d3f).unwrap();
    w3f.attach_shape(
        b3f,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w3f.step(DT).unwrap();
    assert_eq!(w3f.is_body_awake(b3f), Some(false));
    let outcome3f = w3f
        .reconcile_body_state(
            b3f,
            BodyPose3d::new(DVec3::new(1000.002, 2.0, 0.0), Quat::IDENTITY),
            Vec3::ZERO,
            Vec3::ZERO,
            ReconcilePolicy3d::default(),
        )
        .unwrap();
    assert_eq!(outcome3f, ReconcileOutcome3d::SoftReconciled);
    assert_eq!(w3f.is_body_awake(b3f), Some(false));
}

// ---------------------------------------------------------------------------
// 4. Zero-direction raycast returns an error without panicking in 2D & 3D
// ---------------------------------------------------------------------------

#[test]
fn parity_zero_direction_ray_handled_cleanly() {
    let mut w2 = World2d::new();
    let b2 = w2.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    w2.attach_shape(
        b2,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.0).unwrap())),
    )
    .unwrap();
    w2.sync_queries().unwrap();
    assert_eq!(
        w2.cast_ray(
            Ray2d {
                origin: Vec2::ZERO,
                dir: Vec2::ZERO,
                max_t: 10.0,
            },
            QueryFilter2d::ALL
        )
        .unwrap_err(),
        PhysicsError::InvalidParameter
    );

    let mut w3 = World3d::new();
    let b3 = w3.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w3.attach_shape(
        b3,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap())),
    )
    .unwrap();
    w3.sync_queries().unwrap();
    assert_eq!(
        w3.cast_ray(
            Ray3d {
                origin: Vec3::ZERO,
                dir: Vec3::ZERO,
                max_t: 10.0,
            },
            QueryFilter3d::ALL
        )
        .unwrap_err(),
        PhysicsError::InvalidParameter
    );
}

// ---------------------------------------------------------------------------
// 5. DeltaEncoder / DeltaDecoder parity: shift_origin + zero-alloc `_into`
// ---------------------------------------------------------------------------

#[test]
fn parity_delta_shift_origin_and_reusable_into_across_all_four_worlds() {
    // 2D f32
    {
        let mut src = World2d::new();
        let mut dst = World2d::new();
        let b_src: BodyId2d = src
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(2.0, 5.0)))
            .unwrap();
        let b_dst: BodyId2d = dst
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(2.0, 5.0)))
            .unwrap();
        assert_eq!(b_src, b_dst);
        for (w, b) in [(&mut src, b_src), (&mut dst, b_dst)] {
            w.attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
        }
        let mut enc = DeltaEncoder2d::new();
        let dec = DeltaDecoder2d::new();
        enc.sync_baseline(&src);
        let shift = Vec2::new(100.0, -50.0);
        src.shift_origin(shift).unwrap();
        dst.shift_origin(shift).unwrap();
        enc.shift_origin(shift).unwrap();

        let mut buf = Vec::new();
        let empty = enc.encode_delta(&src, &mut buf).unwrap();
        assert!(
            empty.bodies.is_empty(),
            "2D shift_origin should emit 0-body delta"
        );

        src.step_with_scheduler(DT, &InlineScheduler2d).unwrap();
        enc.encode_delta(&src, &mut buf).unwrap();
        let mut cp = CoreCheckpoint2d::default();
        let mut scratch = DeltaFrame2d::default();
        dec.apply_delta_with_checkpoint_into(&mut dst, &buf, &mut cp, &mut scratch)
            .unwrap();
        assert_eq!(scratch.bodies.len(), 1);
        assert!(
            (dst.body_transform(b_dst).unwrap().p - src.body_transform(b_src).unwrap().p).length()
                < 1e-3
        );
    }

    // 2D f64
    {
        let mut src = World2dF64::new();
        let mut dst = World2dF64::new();
        let start = DVec2::new(50_000.0, 5.0);
        let b_src = src
            .create_body_f64(start, BodyDesc2d::dynamic_at(Vec2::ZERO))
            .unwrap();
        let b_dst = dst
            .create_body_f64(start, BodyDesc2d::dynamic_at(Vec2::ZERO))
            .unwrap();
        assert_eq!(b_src, b_dst);
        for (w, b) in [(&mut src, b_src), (&mut dst, b_dst)] {
            w.attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
        }
        let mut enc = DeltaEncoder2dF64::new();
        let dec = DeltaDecoder2dF64::new();
        enc.sync_baseline(&src);
        let shift = DVec2::new(25_000.0, -10.0);
        let mut buf = Vec::new();
        src.rebase_local_origin(shift).unwrap();
        dst.rebase_local_origin(shift).unwrap();
        assert_eq!(src.body_transform(b_src).unwrap().p, start);
        assert!(enc.encode_delta(&src, &mut buf).unwrap().bodies.is_empty());
        src.shift_origin(shift).unwrap();
        dst.shift_origin(shift).unwrap();
        enc.shift_origin(shift).unwrap();
        assert_eq!(src.body_transform(b_src).unwrap().p, start - shift);
        assert!(enc.encode_delta(&src, &mut buf).unwrap().bodies.is_empty());

        src.step_with_scheduler(DT, &InlineScheduler2d).unwrap();
        enc.encode_delta(&src, &mut buf).unwrap();
        let mut cp = CoreCheckpoint2dF64::default();
        let mut scratch = DeltaFrame2d::default();
        dec.apply_delta_with_checkpoint_into(&mut dst, &buf, &mut cp, &mut scratch)
            .unwrap();
        assert_eq!(scratch.bodies.len(), 1);
        assert!(
            (dst.body_transform_f64(b_dst).unwrap().p - src.body_transform_f64(b_src).unwrap().p)
                .length()
                < 1e-3
        );
    }

    // 3D f32
    {
        let mut src = World3d::new();
        let mut dst = World3d::new();
        let b_src: BodyId3d = src
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(2.0, 5.0, -1.0)))
            .unwrap();
        let b_dst: BodyId3d = dst
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(2.0, 5.0, -1.0)))
            .unwrap();
        assert_eq!(b_src, b_dst);
        for (w, b) in [(&mut src, b_src), (&mut dst, b_dst)] {
            w.attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
        }
        let mut enc = DeltaEncoder3d::new();
        let dec = DeltaDecoder3d::new();
        enc.sync_baseline(&src);
        let shift = Vec3::new(100.0, -50.0, 25.0);
        src.shift_origin(shift).unwrap();
        dst.shift_origin(shift).unwrap();
        enc.shift_origin(shift).unwrap();

        let mut buf = Vec::new();
        let empty = enc.encode_delta(&src, &mut buf).unwrap();
        assert!(
            empty.bodies.is_empty(),
            "3D shift_origin should emit 0-body delta"
        );

        src.step(DT).unwrap();
        enc.encode_delta(&src, &mut buf).unwrap();
        let mut cp = CoreCheckpoint3d::<Vec3>::default();
        let mut scratch = DeltaFrame3d::default();
        dec.apply_delta_with_checkpoint_into(&mut dst, &buf, &mut cp, &mut scratch)
            .unwrap();
        assert_eq!(scratch.bodies.len(), 1);
        assert!(
            (dst.body_transform(b_dst).unwrap().p - src.body_transform(b_src).unwrap().p).length()
                < 1e-3
        );
    }

    // 3D f64
    {
        let mut src = World3dF64::new();
        let mut dst = World3dF64::new();
        let start = DVec3::new(50_000.0, 5.0, -20_000.0);
        let b_src = src
            .create_body(BodyDesc3d::<DVec3>::dynamic_at(start))
            .unwrap();
        let b_dst = dst
            .create_body(BodyDesc3d::<DVec3>::dynamic_at(start))
            .unwrap();
        assert_eq!(b_src, b_dst);
        for (w, b) in [(&mut src, b_src), (&mut dst, b_dst)] {
            w.attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
        }
        let mut enc = DeltaEncoder3dF64::new();
        let dec = DeltaDecoder3dF64::new();
        enc.sync_baseline(&src);
        let shift = DVec3::new(25_000.0, -10.0, 5_000.0);
        src.shift_origin(shift).unwrap();
        dst.shift_origin(shift).unwrap();
        enc.shift_origin(shift).unwrap();

        let mut buf = Vec::new();
        let empty = enc.encode_delta(&src, &mut buf).unwrap();
        assert!(
            empty.bodies.is_empty(),
            "3D-F64 shift_origin should emit 0-body delta"
        );

        src.step(DT).unwrap();
        enc.encode_delta(&src, &mut buf).unwrap();
        let mut cp = CoreCheckpoint3d::<DVec3>::default();
        let mut scratch = DeltaFrame3d::default();
        dec.apply_delta_with_checkpoint_into(&mut dst, &buf, &mut cp, &mut scratch)
            .unwrap();
        assert_eq!(scratch.bodies.len(), 1);
        assert!(
            (dst.body_transform(b_dst).unwrap().p - src.body_transform(b_src).unwrap().p).length()
                < 1e-3
        );
    }
}

// ---------------------------------------------------------------------------
// 6. WorldRecorder / WorldReplayer::restore_frame_with_stepper across all 4 worlds
// ---------------------------------------------------------------------------

#[test]
fn parity_recording_replayer_restore_with_stepper_across_all_four_worlds() {
    // 2D f32
    {
        let mut w = World2d::new();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 3.0)))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4).unwrap())),
        )
        .unwrap();
        let mut rec = WorldRecorder2d::try_new(DT, "p2d")
            .unwrap()
            .with_keyframe_interval(10);
        rec.record_keyframe(&w, None).unwrap();
        for _ in 0..5 {
            w.step_with_scheduler(DT, &InlineScheduler2d).unwrap();
            rec.record_frame(&w, None).unwrap();
        }
        let expected = w.state_digest(DigestMode2d::ExactInternal).unwrap();
        let bytes = rec.to_bytes().unwrap();
        let rep = WorldReplayer2d::from_bytes(&bytes).unwrap();
        let mut replay = World2d::new();
        let mut stepped = 0usize;
        rep.restore_frame_with_stepper(rep.frame_count() - 1, &mut replay, |world, _tick, dt| {
            stepped += 1;
            world.step_with_scheduler(dt, &InlineScheduler2d)
        })
        .unwrap();
        assert_eq!(stepped, 5);
        assert_eq!(
            replay.state_digest(DigestMode2d::ExactInternal).unwrap(),
            expected
        );
    }

    // 2D f64
    {
        let mut w = World2dF64::new();
        let b = w
            .create_body_f64(
                DVec2::new(20_000.0, 3.0),
                BodyDesc2d::dynamic_at(Vec2::ZERO),
            )
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4).unwrap())),
        )
        .unwrap();
        let mut rec = WorldRecorder2dF64::try_new(DT, "p2df")
            .unwrap()
            .with_keyframe_interval(10);
        rec.record_keyframe(&w, None).unwrap();
        for _ in 0..5 {
            w.step_with_scheduler(DT, &InlineScheduler2d).unwrap();
            rec.record_frame(&w, None).unwrap();
        }
        let expected = w.state_digest(DigestMode2d::ExactInternal).unwrap();
        let bytes = rec.to_bytes().unwrap();
        let rep = WorldReplayer2dF64::from_bytes(&bytes).unwrap();
        let mut replay = World2dF64::new();
        let mut stepped = 0usize;
        rep.restore_frame_with_stepper(rep.frame_count() - 1, &mut replay, |world, _tick, dt| {
            stepped += 1;
            world.step_with_scheduler(dt, &InlineScheduler2d)
        })
        .unwrap();
        assert_eq!(stepped, 5);
        assert_eq!(
            replay.state_digest(DigestMode2d::ExactInternal).unwrap(),
            expected
        );
    }

    // 3D f32
    {
        let mut w = World3d::new();
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 3.0, 0.0)))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap())),
        )
        .unwrap();
        let mut rec = WorldRecorder3d::try_new(DT, "p3d")
            .unwrap()
            .with_keyframe_interval(10);
        rec.record_keyframe(&w, None).unwrap();
        for _ in 0..5 {
            w.step(DT).unwrap();
            rec.record_frame(&w, None).unwrap();
        }
        let expected = w.state_digest(DigestMode3d::ExactInternal).unwrap();
        let bytes = rec.to_bytes().unwrap();
        let rep = WorldReplayer3d::from_bytes(&bytes).unwrap();
        let mut replay = World3d::new();
        let mut stepped = 0usize;
        rep.restore_frame_with_stepper(rep.frame_count() - 1, &mut replay, |world, _tick, dt| {
            stepped += 1;
            world.step(dt)
        })
        .unwrap();
        assert_eq!(stepped, 5);
        assert_eq!(
            replay.state_digest(DigestMode3d::ExactInternal).unwrap(),
            expected
        );
    }

    // 3D f64
    {
        let mut w = World3dF64::new();
        let b = w
            .create_body(BodyDesc3d::<DVec3>::dynamic_at(DVec3::new(
                20_000.0, 3.0, -5_000.0,
            )))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap())),
        )
        .unwrap();
        let mut rec = WorldRecorder3dF64::try_new(DT, "p3df")
            .unwrap()
            .with_keyframe_interval(10);
        rec.record_keyframe(&w, None).unwrap();
        for _ in 0..5 {
            w.step(DT).unwrap();
            rec.record_frame(&w, None).unwrap();
        }
        let expected = w.state_digest(DigestMode3d::ExactInternal).unwrap();
        let bytes = rec.to_bytes().unwrap();
        let rep = WorldReplayer3dF64::from_bytes(&bytes).unwrap();
        let mut replay = World3dF64::new();
        let mut stepped = 0usize;
        rep.restore_frame_with_stepper(rep.frame_count() - 1, &mut replay, |world, _tick, dt| {
            stepped += 1;
            world.step(dt)
        })
        .unwrap();
        assert_eq!(stepped, 5);
        assert_eq!(
            replay.state_digest(DigestMode3d::ExactInternal).unwrap(),
            expected
        );
    }
}

// ---------------------------------------------------------------------------
// 7. CharacterVirtual2d & CharacterVirtual3d shared snapshot & free-fall parity
// ---------------------------------------------------------------------------

#[test]
fn parity_character_virtual_snapshot_and_free_fall_2d_and_3d() {
    let mut w2 = World2d::new();
    w2.sync_queries().unwrap();
    let mut c2 =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(0.0, 5.0)).unwrap();
    let mut snap2 = Vec::new();
    c2.capture_state(&mut snap2);
    let mut cmds2 = CommandBuffer2d::new(0, 0, 1);
    c2.extended_update(
        DT,
        Vec2::new(0.0, -9.81),
        UpdateSettings::default(),
        &w2.query_view().unwrap(),
        &mut cmds2,
    )
    .unwrap();
    assert!(c2.position().y < 5.0);
    c2.restore_state(&snap2).unwrap();
    assert_eq!(c2.position(), Vec2::new(0.0, 5.0));

    let mut w3 = World3d::new();
    w3.sync_queries().unwrap();
    let mut c3 =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 5.0, 0.0)).unwrap();
    let mut snap3 = Vec::new();
    c3.capture_state(&mut snap3);
    let mut cmds3 = CommandBuffer3d::new(0, 0, 1);
    c3.extended_update(
        DT,
        Vec3::new(0.0, -9.81, 0.0),
        UpdateSettings::default(),
        &w3.query_view().unwrap(),
        &mut cmds3,
    )
    .unwrap();
    assert!(c3.position().y < 5.0);
    c3.restore_state(&snap3).unwrap();
    assert_eq!(c3.position(), Vec3::new(0.0, 5.0, 0.0));
}

// ---------------------------------------------------------------------------
// 8. Wave 5D audit regressions: 2D binary last_h & woke_up, quantized rot,
//    StreamingWorldRecorder2dF64 commands, from_decoded limits, NaN origin
// ---------------------------------------------------------------------------

#[test]
fn binary_2d_preserves_per_contact_last_h_and_woke_up_flag() {
    use baryx::d2::{Box2d, SolverConfig};

    let cfg = SolverConfig {
        enable_sleeping: true,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();

    // Static floor.
    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(20.0, 0.5)).unwrap())),
    )
    .unwrap();

    // Body A settles and sleeps at dt1 = 1/60 (its sleeping contact keeps last_h = h1).
    let a = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-3.0, 0.5)))
        .unwrap();
    w.attach_shape(
        a,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
    )
    .unwrap();
    for _ in 0..180 {
        w.step_with_scheduler(1.0 / 60.0, &InlineScheduler2d)
            .unwrap();
    }
    assert_eq!(w.is_body_awake(a), Some(false));

    // Spawn awake body B and step at dt2 = 1/30 so world.prev_substep_h != A's parked contact last_h.
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(3.0, 4.0)))
        .unwrap();
    w.attach_shape(
        b,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4).unwrap())),
    )
    .unwrap();
    w.step_with_scheduler(1.0 / 30.0, &InlineScheduler2d)
        .unwrap();
    assert_eq!(w.is_body_awake(a), Some(false));

    let mut blob = Vec::new();
    w.encode_binary_state(&mut blob).unwrap();
    let mut restored = World2d::new();
    restored.decode_binary_state(&blob).unwrap();
    assert_eq!(
        restored.state_digest(DigestMode2d::ExactInternal).unwrap(),
        w.state_digest(DigestMode2d::ExactInternal).unwrap()
    );

    // Wake A on both worlds and step at dt2: bit-identical warm-start scaling must hold.
    w.wake_body(a).unwrap();
    restored.wake_body(a).unwrap();
    w.step_with_scheduler(1.0 / 30.0, &InlineScheduler2d)
        .unwrap();
    restored
        .step_with_scheduler(1.0 / 30.0, &InlineScheduler2d)
        .unwrap();
    assert_eq!(
        restored.state_digest(DigestMode2d::ExactInternal).unwrap(),
        w.state_digest(DigestMode2d::ExactInternal).unwrap()
    );

    // Verify woke_up flag on moved_bodies survives binary round-trip too.
    assert!(w.moved_bodies().iter().any(|m| m.body_id == a && m.woke_up));
    blob.clear();
    w.encode_binary_state(&mut blob).unwrap();
    let mut restored_wake = World2d::new();
    restored_wake.decode_binary_state(&blob).unwrap();
    assert!(
        restored_wake
            .moved_bodies()
            .iter()
            .any(|m| m.body_id == a && m.woke_up),
        "BodyMoveRecord2d::woke_up must survive BARYXWLD round-trip"
    );
}

#[test]
fn delta_2d_frame_matches_wire_rotation_and_streaming_f64_commands_and_limits() {
    use baryx::delta::{DeltaLimits, decode_delta_2d};
    use baryx::live_inspector::capture_live_frame_2d_relative;
    use baryx::recording::{
        RecordedCommand2dF64, RecordingLimits, StreamChunkConfig, StreamingWorldRecorder2dF64,
        decode_recording_owned,
    };

    // C-P2-2: DeltaEncoder2d returned frame matches decoded wire frame bit-identically on off-grid Rot2.
    let mut w2 = World2d::new();
    let mut desc = BodyDesc2d::dynamic_at(Vec2::new(1.25, 2.5));
    desc.rotation = Rot2::from_radians(1.0);
    let b2 = w2.create_body(desc).unwrap();
    w2.attach_shape(
        b2,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4).unwrap())),
    )
    .unwrap();
    let mut enc = DeltaEncoder2d::new();
    let mut wire = Vec::new();
    let frame = enc.encode_delta(&w2, &mut wire).unwrap();
    let decoded = decode_delta_2d(&wire, DeltaLimits::default()).unwrap();
    assert_eq!(frame, &decoded);
    let mut reference = Vec::new();
    baryx::delta::encode_delta_2d(frame, &mut reference).unwrap();
    assert_eq!(wire, reference);

    assert_eq!(
        capture_live_frame_2d_relative(&w2, DVec2::new(f64::NAN, 0.0), "nan-origin", DT)
            .unwrap_err(),
        PhysicsError::NonFinite,
    );

    // C-P1-4 & C-P2-1: StreamingWorldRecorder2dF64 records commands & from_decoded enforces limits.
    let mut wf = World2dF64::new();
    let bf = wf
        .create_body_f64(
            DVec2::new(10_000.0, 2.0),
            BodyDesc2d::dynamic_at(Vec2::ZERO),
        )
        .unwrap();
    wf.attach_shape(
        bf,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
    )
    .unwrap();
    let mut stream = StreamingWorldRecorder2dF64::try_new(
        Vec::new(),
        DT,
        "f64-cmds",
        StreamChunkConfig::default(),
    )
    .unwrap()
    .with_keyframe_interval(10);
    stream.record_frame(&wf, &[], None).unwrap();
    let cmds = [RecordedCommand2dF64::ApplyImpulse {
        body_id: bf,
        impulse: Vec2::new(3.0, 0.0),
    }];
    stream.step_and_record(&mut wf, &cmds, None).unwrap();
    let stream_bytes = stream.finish().unwrap();
    let expected = wf.state_digest(DigestMode2d::ExactInternal).unwrap();

    let rep = WorldReplayer2dF64::from_bytes(&stream_bytes).unwrap();
    let mut replay = World2dF64::new();
    rep.restore_frame(rep.frame_count() - 1, &mut replay)
        .unwrap();
    assert_eq!(
        replay.state_digest(DigestMode2d::ExactInternal).unwrap(),
        expected
    );

    // from_decoded must reject frames exceeding max_frames and command bytes exceeding max_command_bytes.
    let decoded_rec = decode_recording_owned(&stream_bytes, RecordingLimits::unbounded()).unwrap();
    let tiny_frames = RecordingLimits {
        max_frames: 1,
        ..Default::default()
    };
    assert!(matches!(
        WorldReplayer2dF64::from_decoded(decoded_rec.clone(), tiny_frames),
        Err(PhysicsError::BinaryLimitExceeded { .. })
    ));
    let tiny_cmds = RecordingLimits {
        max_command_bytes: 2,
        ..Default::default()
    };
    assert!(matches!(
        WorldReplayer2dF64::from_decoded(decoded_rec, tiny_cmds),
        Err(PhysicsError::BinaryLimitExceeded { .. })
    ));
}

#[test]
fn host_motion_and_transaction_contract_across_four_worlds() {
    use baryx::d2::{BodyBatchItem2d, LockedAxes2d};
    use baryx::d3::{BodyBatchItem3d, LockedAxes3d};
    let policy = ReconcilePolicy2d::default();
    assert_eq!(
        policy.position_snap_threshold,
        ReconcilePolicy3d::DEFAULT_POSITION_SNAP_THRESHOLD
    );
    assert_eq!(
        policy.rotation_snap_threshold,
        ReconcilePolicy3d::DEFAULT_ROTATION_SNAP_THRESHOLD
    );
    assert_eq!(
        policy.wake_velocity_threshold,
        ReconcilePolicy3d::DEFAULT_WAKE_VELOCITY_THRESHOLD
    );
    macro_rules! check {
        ($world:expr, $batch:ident, $body:expr, $shape:expr, $locks:ident, $v:expr, $spin:expr, $moves:ident) => {{
            let mut world = $world;
            for (b, s, p, n) in [
                (usize::MAX, 8, 8, 8),
                (8, usize::MAX, 8, 8),
                (8, 8, usize::MAX, 8),
                (8, 8, 8, usize::MAX),
            ] {
                assert_eq!(
                    world.reserve_rollback_capacity(b, s, p, n),
                    Err(PhysicsError::InvalidParameter)
                );
            }
            let item = $batch {
                body: $body,
                shapes: &[],
                enabled: true,
            };
            let mut ids = Vec::new();
            let mut bad = item;
            bad.body.linear_damping = -1.;
            assert!(
                world
                    .create_bodies_batch(&[item, bad, item], &mut ids)
                    .is_err()
            );
            assert!(ids.is_empty());
            assert_eq!(world.body_count(), 0);
            world.create_bodies_batch(&[item, item], &mut ids).unwrap();
            let id = ids[0];
            let shape = world.attach_shape(id, $shape).unwrap();
            world.reserve_rollback_capacity(8, 8, 16, 16).unwrap();
            assert!(world.estimated_tier1_bytes() > 0);
            world.set_body_locked_axes(id, $locks::LOCK_LIN_X).unwrap();
            assert_eq!(world.body_locked_axes(id), Some($locks::LOCK_LIN_X));
            world.set_body_linear_velocity(id, $v).unwrap();
            world.set_body_angular_velocity(id, $spin).unwrap();
            let (v, spin) = world.body_velocity(id).unwrap();
            assert_eq!(v.x, 0.);
            assert_eq!(v.y, 4.);
            assert_eq!(spin, $spin);
            assert_eq!(
                world.set_body_velocity_limits(id, -1., 1.),
                Err(PhysicsError::InvalidParameter)
            );
            world.set_body_velocity_limits(id, 2., 1.).unwrap();
            assert_eq!(world.body_velocity_limits(id), Some((2., 1.)));
            world.step(DT).unwrap();
            assert!(world.body_velocity(id).unwrap().0.length() <= 2.00001);
            let mut moved = Vec::new();
            world.copy_moved_bodies_into(&mut moved);
            assert!(!moved.is_empty());
            let len = moved.len();
            world.copy_moved_bodies_into(&mut moved);
            assert_eq!(moved.len(), len);
            assert_eq!(moved.len(), world.$moves().len());
            assert!(world.destroy_bodies_batch(&[id, ids[1], id]).is_err());
            assert_eq!(world.shape_owner(shape), Some(id));
            world.destroy_bodies_batch(&[ids[1]]).unwrap();
            assert!(world.destroy_bodies_batch(&ids).is_err());
            assert_eq!(world.shape_owner(shape), Some(id));
            world.destroy_bodies_batch(&[id]).unwrap();
            assert_eq!(world.shape_owner(shape), None);
            assert_eq!(world.body_locked_axes(id), None);
            assert_eq!(world.body_velocity_limits(id), None);
        }};
    }
    let disk = || ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
    let ball = || ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    check!(
        World2d::new(),
        BodyBatchItem2d,
        BodyDesc2d::dynamic_at(Vec2::ZERO),
        disk(),
        LockedAxes2d,
        Vec2::splat(4.),
        3.,
        moved_bodies
    );
    check!(
        World2dF64::new(),
        BodyBatchItem2d,
        BodyDesc2d::dynamic_at(DVec2::ZERO),
        disk(),
        LockedAxes2d,
        Vec2::splat(4.),
        3.,
        moved_bodies_f64
    );
    check!(
        World3d::new(),
        BodyBatchItem3d,
        BodyDesc3d::dynamic_at(Vec3::ZERO),
        ball(),
        LockedAxes3d,
        Vec3::splat(4.),
        Vec3::Z * 3.,
        moved_bodies
    );
    check!(
        World3dF64::new(),
        BodyBatchItem3d,
        BodyDesc3d::dynamic_at(DVec3::ZERO),
        ball(),
        LockedAxes3d,
        Vec3::splat(4.),
        Vec3::Z * 3.,
        moved_bodies
    );
}

#[test]
fn parity_shape_group_filter_substep_context_and_diff_values() {
    use baryx::core::{DiffValue, GroupFilterTable, GroupFilterTag};
    use baryx::d2::{
        ConstraintStageContext, SolverConfig, UserConstraint, UserConstraint2d, WorldStateDiff2d,
        diff_world_state_2d,
    };
    use baryx::d3::{
        InlineScheduler as InlineScheduler3d, UserConstraint3d, WorldStateDiff3d,
        diff_world_state_3d,
    };
    use baryx::foundation::hash::CanonicalHasher;

    // 1. GroupFilterTable::try_new + shape.user_data filtering parity across 2D & 3D
    let mut table = GroupFilterTable::try_new(4).unwrap();
    assert!(table.disable_collision(1, 2));
    {
        let mut w2 = World2d::new();
        let b1 = w2.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b2 = w2
            .create_body(BodyDesc2d::dynamic_at(Vec2::X * 0.4))
            .unwrap();
        let mut s1 = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
        let mut s2 = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
        s1.user_data = GroupFilterTag::encode(7, 1);
        s2.user_data = GroupFilterTag::encode(7, 2);
        w2.attach_shape(b1, s1).unwrap();
        w2.attach_shape(b2, s2).unwrap();
        w2.step_with_filter(DT, &InlineScheduler2d, &table).unwrap();
        assert_eq!(w2.events().contacts.len(), 0);
    }
    {
        let mut w3 = World3d::new();
        let b1 = w3.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let b2 = w3
            .create_body(BodyDesc3d::dynamic_at(Vec3::X * 0.4))
            .unwrap();
        let mut s1 = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        let mut s2 = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        s1.user_data = GroupFilterTag::encode(7, 1);
        s2.user_data = GroupFilterTag::encode(7, 2);
        w3.attach_shape(b1, s1).unwrap();
        w3.attach_shape(b2, s2).unwrap();
        w3.step_with_filter(DT, &InlineScheduler3d, &table).unwrap();
        assert_eq!(w3.events().contacts.len(), 0);
    }

    // 2. ConstraintStageContext.substeps + DigestUnavailable parity across 2D & 3D
    #[derive(Clone)]
    struct SubstepProbe2d {
        anchor: DVec2,
        body: [BodyId2d; 1],
        max_seen_substeps: u32,
        stages: u32,
    }
    impl UserConstraint for SubstepProbe2d {
        fn bodies(&self) -> &[BodyId2d] {
            &self.body
        }
        fn prepare_step(&mut self, ctx: &mut ConstraintStageContext<'_>) {
            self.max_seen_substeps = self.max_seen_substeps.max(ctx.substeps);
            self.stages |= 1;
        }
        fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
            assert_eq!(ctx.substeps, 4);
            self.stages |= 1 << (ctx.substep + 1);
        }
    }
    impl UserConstraint2d for SubstepProbe2d {
        fn shift_origin(&mut self, delta: DVec2) -> Result<(), PhysicsError> {
            self.anchor -= delta;
            Ok(())
        }
        fn jacobian(&self, _: usize, _: BodyId2d) -> (Vec2, f32) {
            (Vec2::X, 0.0)
        }
        fn encode_deterministic(&self, _: &mut CanonicalHasher) -> Result<(), PhysicsError> {
            Err(PhysicsError::InvalidParameter)
        }
    }

    #[derive(Clone)]
    struct SubstepProbe3d {
        anchor: DVec3,
        body: [BodyId3d; 1],
        max_seen_substeps: u32,
        stages: u32,
    }
    impl UserConstraint for SubstepProbe3d {
        fn bodies(&self) -> &[BodyId3d] {
            &self.body
        }
        fn prepare_step(&mut self, ctx: &mut ConstraintStageContext<'_>) {
            self.max_seen_substeps = self.max_seen_substeps.max(ctx.substeps);
            self.stages |= 1;
        }
        fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
            assert_eq!(ctx.substeps, 4);
            self.stages |= 1 << (ctx.substep + 1);
        }
    }
    impl UserConstraint3d for SubstepProbe3d {
        fn shift_origin(&mut self, delta: DVec3) -> Result<(), PhysicsError> {
            self.anchor -= delta;
            Ok(())
        }
        fn jacobian(&self, _: usize, _: BodyId3d) -> (Vec3, Vec3) {
            (Vec3::X, Vec3::ZERO)
        }
        fn encode_deterministic(&self, _: &mut CanonicalHasher) -> Result<(), PhysicsError> {
            Err(PhysicsError::InvalidParameter)
        }
    }

    let cfg = SolverConfig {
        substeps: 4,
        ..Default::default()
    };
    let mut w2a = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
    let mut w2b = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
    let b2a = w2a.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let b2b = w2b.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let c2 = w2a
        .register_user_constraint(SubstepProbe2d {
            anchor: DVec2::ZERO,
            body: [b2a],
            max_seen_substeps: 0,
            stages: 0,
        })
        .unwrap();
    w2b.register_user_constraint(SubstepProbe2d {
        anchor: DVec2::ZERO,
        body: [b2b],
        max_seen_substeps: 0,
        stages: 0,
    })
    .unwrap();
    w2a.step(DT).unwrap();
    w2b.step(DT).unwrap();
    w2a.shift_origin(Vec2::X).unwrap();
    w2b.shift_origin(Vec2::X).unwrap();
    let p2 = w2a.user_constraint::<SubstepProbe2d>(c2).unwrap();
    assert_eq!(p2.anchor, DVec2::from(-Vec2::X));
    assert_eq!((p2.max_seen_substeps, p2.stages), (4, 0b11111));
    assert_eq!(
        diff_world_state_2d(&w2a, &w2b),
        Some(WorldStateDiff2d::DigestUnavailable)
    );

    let mut w3a = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
    let mut w3b = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
    let b3a = w3a.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let b3b = w3b.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let c3 = w3a
        .register_user_constraint(SubstepProbe3d {
            anchor: DVec3::ZERO,
            body: [b3a],
            max_seen_substeps: 0,
            stages: 0,
        })
        .unwrap();
    w3b.register_user_constraint(SubstepProbe3d {
        anchor: DVec3::ZERO,
        body: [b3b],
        max_seen_substeps: 0,
        stages: 0,
    })
    .unwrap();
    w3a.step(DT).unwrap();
    w3b.step(DT).unwrap();
    w3a.shift_origin(Vec3::X).unwrap();
    w3b.shift_origin(Vec3::X).unwrap();
    let p3 = w3a.user_constraint::<SubstepProbe3d>(c3).unwrap();
    assert_eq!(p3.anchor, DVec3::from(-Vec3::X));
    assert_eq!((p3.max_seen_substeps, p3.stages), (4, 0b11111));
    assert_eq!(
        diff_world_state_3d(&w3a, &w3b),
        Some(WorldStateDiff3d::DigestUnavailable)
    );

    // 3. WorldStateDiff::value() parity for counts, step index, and DigestUnavailable
    assert_eq!(
        WorldStateDiff2d::<Vec2>::BodyCount { a: 5, b: 6 }.value(),
        Some(DiffValue::Int { a: 5, b: 6 })
    );
    assert_eq!(
        WorldStateDiff3d::<Vec3>::BodyCount { a: 5, b: 6 }.value(),
        Some(DiffValue::Int { a: 5, b: 6 })
    );
    assert_eq!(
        WorldStateDiff2d::<Vec2>::StepIndex { a: 9, b: 10 }.value(),
        Some(DiffValue::U64 { a: 9, b: 10 })
    );
    assert_eq!(
        WorldStateDiff3d::<Vec3>::StepIndex { a: 9, b: 10 }.value(),
        Some(DiffValue::U64 { a: 9, b: 10 })
    );
    assert_eq!(WorldStateDiff2d::<Vec2>::DigestUnavailable.value(), None);
    assert_eq!(WorldStateDiff3d::<Vec3>::DigestUnavailable.value(), None);
}

macro_rules! compare_hook_steps {
    ($world:ident, $hooks:ident) => {{
        let mut snapshot = Default::default();
        $world.capture_snapshot(&mut snapshot);
        $world.restore_snapshot(&snapshot).unwrap();
        let mut pull = $world
            .begin_step_with_hooks(DT, &InlineScheduler, &$hooks)
            .unwrap();
        while pull.continue_step().unwrap() {}
        pull.finish_step().unwrap();
        let digest = $world.state_digest(DigestMode2d::ExactInternal).unwrap();
        let callbacks = $hooks.take_counts();
        $world.restore_snapshot(&snapshot).unwrap();
        $world
            .step_with_hooks(DT, &InlineScheduler, &$hooks)
            .unwrap();
        assert_eq!(
            digest,
            $world.state_digest(DigestMode2d::ExactInternal).unwrap()
        );
        assert_eq!(callbacks, $hooks.take_counts());
        callbacks
    }};
}

#[test]
fn parity_unified_break_limits_and_pull_step_hooks_2d_3d() {
    use baryx::core::scheduler::InlineScheduler;
    use baryx::d2::{Box2d, ContactContext2d, JointDesc2d, PhysicsHooks2d, SolverContact2d};
    use baryx::d3::{Box3d, JointDesc3d, JointFrame3d, PhysicsHooks3d, SolverContact3d};
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct CountHooks2d(AtomicUsize);
    impl CountHooks2d {
        fn take_counts(&self) -> usize {
            self.0.swap(0, Ordering::Relaxed)
        }
    }
    impl PhysicsHooks2d for CountHooks2d {
        fn modify_solver_contacts(&self, _pair: ContactContext2d, _out: &mut SolverContact2d) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    struct CountHooks3d(AtomicUsize);
    impl CountHooks3d {
        fn take_counts(&self) -> usize {
            self.0.swap(0, Ordering::Relaxed)
        }
    }
    impl PhysicsHooks3d for CountHooks3d {
        fn modify_solver_contacts(&self, _contact: &mut SolverContact3d) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn run<P: baryx::d2::WorldPos2, Q: baryx::d3::WorldPos3>() {
        let mut w2 = baryx::d2::World2dCore::<P>::new();
        let a2 = w2
            .create_body(BodyDesc2d::static_at(P::from_dvec2(DVec2::ZERO)))
            .unwrap();
        let b2 = w2
            .create_body(BodyDesc2d::dynamic_at(P::from_dvec2(DVec2::new(0.0, 0.5))))
            .unwrap();
        let mut floor2 =
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(5.0, 0.5)).unwrap()));
        floor2.enable_contact_hooks = true;
        w2.attach_shape(a2, floor2).unwrap();
        w2.attach_shape(
            b2,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
        )
        .unwrap();
        let c2 = w2
            .create_body(BodyDesc2d::dynamic_at(P::from_dvec2(DVec2::new(2.0, 0.95))))
            .unwrap();
        w2.attach_shape(
            c2,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
        )
        .unwrap();
        let j2 = w2
            .create_joint(JointDesc2d::weld(a2, b2, Vec2::ZERO, Vec2::ZERO))
            .unwrap();
        assert_eq!(w2.joint_break_limits(j2), Some((None, None)));
        w2.set_joint_break_limits(j2, Some(120.0), Some(45.0))
            .unwrap();
        assert_eq!(w2.joint_break_limits(j2), Some((Some(120.0), Some(45.0))));
        let hooks2 = CountHooks2d(AtomicUsize::new(0));
        assert!(compare_hook_steps!(w2, hooks2) > 0);
        assert_eq!(w2.user_constraint_count(), 0);

        let mut w3 = baryx::d3::World3dCore::<Q>::new();
        let a3 = w3
            .create_body(BodyDesc3d::static_at(Q::from_dvec3(DVec3::ZERO)))
            .unwrap();
        let b3 = w3
            .create_body(BodyDesc3d::dynamic_at(Q::from_dvec3(DVec3::new(
                0.0, 0.5, 0.0,
            ))))
            .unwrap();
        let mut floor3 = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(5.0, 0.5, 5.0)).unwrap(),
        ));
        floor3.enable_contact_hooks = true;
        w3.attach_shape(a3, floor3).unwrap();
        w3.attach_shape(
            b3,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
        let c3 = w3
            .create_body(BodyDesc3d::dynamic_at(Q::from_dvec3(DVec3::new(
                2.0, 0.95, 0.0,
            ))))
            .unwrap();
        w3.attach_shape(
            c3,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
        let j3 = w3
            .create_joint(JointDesc3d::fixed(a3, b3, JointFrame3d::default()))
            .unwrap();
        assert_eq!(w3.joint_break_limits(j3), Some((None, None)));
        w3.set_joint_break_limits(j3, Some(120.0), Some(45.0))
            .unwrap();
        assert_eq!(w3.joint_break_limits(j3), Some((Some(120.0), Some(45.0))));
        let hooks3 = CountHooks3d(AtomicUsize::new(0));
        assert!(compare_hook_steps!(w3, hooks3) > 0);
        assert_eq!(w3.user_constraint_count(), 0);
    }
    run::<Vec2, Vec3>();
    #[cfg(feature = "f64-world")]
    run::<DVec2, DVec3>();
}

#[test]
fn parity_opt_in_contact_hooks_mass_scale_sensor_and_report_solved_2d_3d() {
    use baryx::core::scheduler::InlineScheduler;
    use baryx::d2::{
        Box2d, ContactContext2d, ContactHookScope, ContactImpulse2d, ContactMassScale2d,
        ContactResponseMode, PhysicsHooks2d, SolverContact2d,
    };
    use baryx::d3::{
        Box3d, ContactContext3d, ContactImpulse3d, ContactMassScale3d, PhysicsHooks3d,
        SolverContact3d,
    };
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct SymHooks {
        enabled: bool,
        scope: ContactHookScope,
        mode: ContactResponseMode,
        mass_scale: baryx::core::ContactMassScale,
        report: bool,
        modified: AtomicUsize,
        solved: AtomicUsize,
        nonzero_load: AtomicBool,
    }
    impl SymHooks {
        fn take_counts(&self) -> (usize, usize, bool) {
            (
                self.modified.swap(0, Ordering::Relaxed),
                self.solved.swap(0, Ordering::Relaxed),
                self.nonzero_load.swap(false, Ordering::Relaxed),
            )
        }
        fn new(
            scope: ContactHookScope,
            mode: ContactResponseMode,
            mass_scale: baryx::core::ContactMassScale,
            report: bool,
        ) -> Self {
            Self {
                enabled: true,
                scope,
                mode,
                mass_scale,
                report,
                modified: AtomicUsize::new(0),
                solved: AtomicUsize::new(0),
                nonzero_load: AtomicBool::new(false),
            }
        }
    }
    impl PhysicsHooks2d for SymHooks {
        fn hook_scope(&self) -> ContactHookScope {
            self.scope
        }
        fn modify_solver_contacts(&self, _pair: ContactContext2d, out: &mut SolverContact2d) {
            self.modified.fetch_add(1, Ordering::Relaxed);
            out.enabled = self.enabled;
            out.mode = self.mode;
            out.mass_scale = self.mass_scale;
            out.report_solved = self.report;
        }
        fn on_contact_solved(&self, _pair: ContactContext2d, impulse: ContactImpulse2d) {
            self.solved.fetch_add(1, Ordering::Relaxed);
            if impulse.load > 0.0 {
                self.nonzero_load.store(true, Ordering::Relaxed);
            }
        }
    }
    impl PhysicsHooks3d for SymHooks {
        fn hook_scope(&self) -> ContactHookScope {
            self.scope
        }
        fn modify_solver_contacts(&self, contact: &mut SolverContact3d) {
            self.modified.fetch_add(1, Ordering::Relaxed);
            contact.enabled = self.enabled;
            contact.mode = self.mode;
            contact.mass_scale = self.mass_scale;
            contact.report_solved = self.report;
        }
        fn on_contact_solved(&self, _pair: ContactContext3d, impulse: ContactImpulse3d) {
            self.solved.fetch_add(1, Ordering::Relaxed);
            if impulse.load > 0.0 {
                self.nonzero_load.store(true, Ordering::Relaxed);
            }
        }
    }

    fn run<P: baryx::d2::WorldPos2, Q: baryx::d3::WorldPos3>() {
        // 1. Default OptInShapes skips unflagged shapes; runtime toggle enables hooks & report_solved.
        let mut w2 = baryx::d2::World2dCore::<P>::new();
        let f2 = w2
            .create_body(BodyDesc2d::static_at(P::from_dvec2(DVec2::ZERO)))
            .unwrap();
        let fs2 = w2
            .attach_shape(
                f2,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(5.0, 0.5)).unwrap())),
            )
            .unwrap();
        let d2 = w2
            .create_body(BodyDesc2d::dynamic_at(P::from_dvec2(DVec2::new(0.0, 0.95))))
            .unwrap();
        w2.attach_shape(
            d2,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
        )
        .unwrap();

        let mut w3 = baryx::d3::World3dCore::<Q>::new();
        let f3 = w3
            .create_body(BodyDesc3d::static_at(Q::from_dvec3(DVec3::ZERO)))
            .unwrap();
        let fs3 = w3
            .attach_shape(
                f3,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(5.0, 0.5, 5.0)).unwrap(),
                )),
            )
            .unwrap();
        let d3 = w3
            .create_body(BodyDesc3d::dynamic_at(Q::from_dvec3(DVec3::new(
                0.0, 0.95, 0.0,
            ))))
            .unwrap();
        w3.attach_shape(
            d3,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();

        let opt_in_no_report = SymHooks::new(
            ContactHookScope::OptInShapes,
            ContactResponseMode::Solve,
            ContactMassScale2d::default(),
            false,
        );
        w2.step_with_hooks(DT, &InlineScheduler, &opt_in_no_report)
            .unwrap();
        w3.step_with_hooks(DT, &InlineScheduler, &opt_in_no_report)
            .unwrap();
        assert_eq!(opt_in_no_report.modified.load(Ordering::Relaxed), 0);
        assert_eq!(opt_in_no_report.solved.load(Ordering::Relaxed), 0);

        let all_no_report = SymHooks::new(
            ContactHookScope::All,
            ContactResponseMode::Solve,
            ContactMassScale3d::default(),
            false,
        );
        w2.step_with_hooks(DT, &InlineScheduler, &all_no_report)
            .unwrap();
        let m2 = all_no_report.modified.swap(0, Ordering::Relaxed);
        w3.step_with_hooks(DT, &InlineScheduler, &all_no_report)
            .unwrap();
        let m3 = all_no_report.modified.load(Ordering::Relaxed);
        assert!(m2 > 0 && m3 > 0);
        assert_eq!(all_no_report.solved.load(Ordering::Relaxed), 0);

        w2.set_shape_contact_hooks(fs2, true).unwrap();
        w3.set_shape_contact_hooks(fs3, true).unwrap();
        let opt_in_report = SymHooks::new(
            ContactHookScope::OptInShapes,
            ContactResponseMode::Solve,
            ContactMassScale2d::default(),
            true,
        );
        for (modified, solved, loaded) in [
            compare_hook_steps!(w2, opt_in_report),
            compare_hook_steps!(w3, opt_in_report),
        ] {
            assert!(modified > 0 && solved > 0 && loaded);
        }

        // 2. ContactResponseMode::Sensor emits SensorEvent without blocking penetration in both 2D & 3D.
        macro_rules! disabled_modes {
            ($world:ident,$body:ident) => {{
                let mut snap = Default::default();
                $world.capture_snapshot(&mut snap);
                for mode in [ContactResponseMode::Sensor, ContactResponseMode::Solve] {
                    let mut hook = SymHooks::new(
                        ContactHookScope::OptInShapes,
                        mode,
                        Default::default(),
                        true,
                    );
                    hook.enabled = false;
                    $world.step_with_hooks(DT, &InlineScheduler, &hook).unwrap();
                    assert_eq!(hook.take_counts(), (1, 0, false));
                    let events = $world.events();
                    assert!(events.contacts.is_empty());
                    assert_eq!(
                        events.sensors.len(),
                        usize::from(mode == ContactResponseMode::Sensor)
                    );
                    assert!(events.sensors.iter().all(|event| event.entered));
                    assert!($world.body_velocity($body).unwrap().0.y < 0.0);
                    $world.restore_snapshot(&snap).unwrap();
                }
            }};
        }
        let sensor_hook = SymHooks::new(
            ContactHookScope::OptInShapes,
            ContactResponseMode::Sensor,
            ContactMassScale2d::default(),
            false,
        );
        let mut s2 = baryx::d2::World2dCore::<P>::new();
        let sf2 = s2
            .create_body(BodyDesc2d::static_at(P::from_dvec2(DVec2::ZERO)))
            .unwrap();
        let mut sfs2 = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(5.0, 0.5)).unwrap()));
        sfs2.enable_contact_hooks = true;
        s2.attach_shape(sf2, sfs2).unwrap();
        let sb2 = s2
            .create_body(BodyDesc2d::dynamic_at(P::from_dvec2(DVec2::new(0.0, 0.95))))
            .unwrap();
        s2.attach_shape(
            sb2,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
        )
        .unwrap();
        disabled_modes!(s2, sb2);
        s2.step_with_hooks(DT, &InlineScheduler, &sensor_hook)
            .unwrap();
        assert!(s2.events().sensors.iter().any(|e| e.entered));

        let mut s3 = baryx::d3::World3dCore::<Q>::new();
        let sf3 = s3
            .create_body(BodyDesc3d::static_at(Q::from_dvec3(DVec3::ZERO)))
            .unwrap();
        let mut sfs3 = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(5.0, 0.5, 5.0)).unwrap(),
        ));
        sfs3.enable_contact_hooks = true;
        s3.attach_shape(sf3, sfs3).unwrap();
        let sb3 = s3
            .create_body(BodyDesc3d::dynamic_at(Q::from_dvec3(DVec3::new(
                0.0, 0.95, 0.0,
            ))))
            .unwrap();
        s3.attach_shape(
            sb3,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
        disabled_modes!(s3, sb3);
        s3.step_with_hooks(DT, &InlineScheduler, &sensor_hook)
            .unwrap();
        assert!(s3.events().sensors.iter().any(|e| e.entered));

        // 3. ContactMassScale [0.0, 1.0] keeps body A stationary while pushing body B in both 2D & 3D.
        let one_sided = SymHooks::new(
            ContactHookScope::OptInShapes,
            ContactResponseMode::Solve,
            ContactMassScale2d::new(0.0, 1.0, 0.0, 1.0),
            false,
        );
        let mut m2w =
            baryx::d2::World2dCore::<P>::try_with_config(Vec2::ZERO, Default::default()).unwrap();
        let mut da2 = BodyDesc2d::dynamic_at(P::from_dvec2(DVec2::new(0.0, 0.0)));
        da2.linear_velocity = Vec2::new(4.0, 0.0);
        let ma2 = m2w.create_body(da2).unwrap();
        let mut msa2 = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap()));
        msa2.enable_contact_hooks = true;
        m2w.attach_shape(ma2, msa2).unwrap();
        let mb2 = m2w
            .create_body(BodyDesc2d::dynamic_at(P::from_dvec2(DVec2::new(0.95, 0.0))))
            .unwrap();
        m2w.attach_shape(
            mb2,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
        )
        .unwrap();
        m2w.step_with_hooks(DT, &InlineScheduler, &one_sided)
            .unwrap();
        assert!((m2w.body_velocity(ma2).unwrap().0.x - 4.0).abs() < 1e-4);
        assert!(m2w.body_velocity(mb2).unwrap().0.x > 3.0);

        let mut m3w =
            baryx::d3::World3dCore::<Q>::try_with_config(Vec3::ZERO, Default::default()).unwrap();
        let mut da3 = BodyDesc3d::dynamic_at(Q::from_dvec3(DVec3::new(0.0, 0.0, 0.0)));
        da3.linear_velocity = Vec3::new(4.0, 0.0, 0.0);
        let ma3 = m3w.create_body(da3).unwrap();
        let mut msa3 = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        msa3.enable_contact_hooks = true;
        m3w.attach_shape(ma3, msa3).unwrap();
        let mb3 = m3w
            .create_body(BodyDesc3d::dynamic_at(Q::from_dvec3(DVec3::new(
                0.95, 0.0, 0.0,
            ))))
            .unwrap();
        m3w.attach_shape(
            mb3,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
        m3w.step_with_hooks(DT, &InlineScheduler, &one_sided)
            .unwrap();
        assert!((m3w.body_velocity(ma3).unwrap().0.x - 4.0).abs() < 1e-4);
        assert!(m3w.body_velocity(mb3).unwrap().0.x > 3.0);

        // 4. Shared ContactMassScale validation order matches bit-for-bit across 2D & 3D:
        //    -1e-25 must be rejected as InvalidParameter (not silently flushed to +0.0),
        //    while -0.0 and +1e-25 flush to +0.0 and 1e-20 is accepted.
        let tiny_neg = SymHooks::new(
            ContactHookScope::OptInShapes,
            ContactResponseMode::Solve,
            ContactMassScale2d::new(-1.0e-25, 1.0, 1.0, 1.0),
            false,
        );
        assert_eq!(
            w2.step_with_hooks(DT, &InlineScheduler, &tiny_neg),
            Err(baryx::d2::PhysicsError::InvalidParameter)
        );
        assert_eq!(
            w3.step_with_hooks(DT, &InlineScheduler, &tiny_neg),
            Err(baryx::d3::PhysicsError::InvalidParameter)
        );
        let edge_ok = SymHooks::new(
            ContactHookScope::OptInShapes,
            ContactResponseMode::Solve,
            ContactMassScale2d::new(-0.0, 1.0e-25, 1.0e-20, 1.0),
            false,
        );
        assert!(w2.step_with_hooks(DT, &InlineScheduler, &edge_ok).is_ok());
        assert!(w3.step_with_hooks(DT, &InlineScheduler, &edge_ok).is_ok());
    }
    run::<Vec2, Vec3>();
    #[cfg(feature = "f64-world")]
    run::<DVec2, DVec3>();
}

#[test]
fn parity_discrete_hook_order_and_cross_frame_mass_scale() {
    use baryx::d2::{
        ContactContext2d, ContactHookScope, InlineScheduler, PhysicsHooks2d, SolverConfig,
        SolverContact2d,
    };
    use baryx::d3::{PhysicsHooks3d, SolverContact3d};
    use std::cell::RefCell;
    type Pair = [baryx::d2::ShapeId; 2];
    struct Probe {
        trace: RefCell<Vec<(u8, Pair)>>,
        scale: f32,
    }
    impl PhysicsHooks2d for Probe {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: ContactContext2d, out: &mut SolverContact2d) {
            assert!(!c.continuous);
            self.trace.borrow_mut().push((2, [c.a.0, c.b.0]));
            out.mass_scale.inv_mass = [self.scale, 1.0];
        }
        fn ordered_pre_solve(&self, c: ContactContext2d, _: &mut SolverContact2d, _: &mut u64) {
            self.trace.borrow_mut().push((3, [c.a.0, c.b.0]));
        }
    }
    impl PhysicsHooks3d for Probe {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            self.trace.borrow_mut().push((2, c.shapes));
            c.mass_scale.inv_mass = [self.scale, 1.0];
        }
        fn ordered_pre_solve(&self, c: &mut SolverContact3d) {
            self.trace.borrow_mut().push((3, c.shapes));
        }
    }
    macro_rules! exercise {
        ($world:ty,$body:ident,$pos:ident,$v:ident,$desc:ident,$shape:ident,$kind:ident,$ball:ident) => {{
            let run = |enable_warm_starting| {
                let mut world = <$world>::try_with_config(
                    -$v::Y * 8.,
                    SolverConfig {
                        enable_warm_starting,
                        substeps: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
                let mut expected = Vec::new();
                let mut bodies = Vec::new();
                // Each dynamic shape is endpoint A. Cross a full narrowphase block.
                let mut p = $pos::ZERO;
                for _ in 0..65 {
                    let body = world
                        .create_body($body::dynamic_at(p + $pos::Y * 0.5))
                        .unwrap();
                    let ball = || $desc::new($shape::$kind($ball::try_new(0.5).unwrap()));
                    let a = world.attach_shape(body, ball()).unwrap();
                    let base = world
                        .create_body($body::static_at(p - $pos::Y * 0.5))
                        .unwrap();
                    let b = world.attach_shape(base, ball()).unwrap();
                    bodies.push(body);
                    expected.push((2, [a, b]));
                    p += $pos::X * 2.0;
                }
                for i in 0..65 {
                    expected.push((3, expected[i].1));
                }
                for scale in [1. / 1024., 1.] {
                    let hooks = Probe {
                        trace: Default::default(),
                        scale,
                    };
                    world
                        .step_with_hooks(1. / 64., &InlineScheduler, &hooks)
                        .unwrap();
                    assert_eq!(hooks.trace.into_inner(), expected);
                    assert!(world.events().quarantined.is_empty());
                    for (&id, &(_, [a, b])) in bodies.iter().zip(&expected) {
                        let load = world.contact_impulse(a, b, 0).unwrap().load;
                        if scale < 1. {
                            assert!(load > 50., "missing scaled load {load}");
                        } else {
                            assert!(load > 0. && load < 1.);
                        }
                        let v = world.body_velocity(id).unwrap().0;
                        assert!(v.length_squared() < 1e-12, "{id:?} {scale} {v:?}");
                    }
                }
                bodies
                    .into_iter()
                    .map(|id| {
                        (
                            world.body_transform(id).unwrap(),
                            world.body_velocity(id).unwrap(),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(run(true), run(false));
        }};
    }
    exercise!(
        World2d,
        BodyDesc2d,
        Vec2,
        Vec2,
        ShapeDesc2d,
        Shape2d,
        Circle,
        Circle2d
    );
    exercise!(
        World3d,
        BodyDesc3d,
        Vec3,
        Vec3,
        ShapeDesc3d,
        Shape3d,
        Sphere,
        Sphere3d
    );
    #[cfg(feature = "f64-world")]
    {
        exercise!(
            World2dF64,
            BodyDesc2d,
            DVec2,
            Vec2,
            ShapeDesc2d,
            Shape2d,
            Circle,
            Circle2d
        );
        exercise!(
            World3dF64,
            BodyDesc3d,
            DVec3,
            Vec3,
            ShapeDesc3d,
            Shape3d,
            Sphere,
            Sphere3d
        );
    }
}

#[test]
fn parity_projection_radius_including_unbounded_snapshots() {
    let mut w2 = World2dF64::new();
    let p = DVec2::new(1e10, 0.);
    w2.set_origin(p).unwrap();
    let mut commands = CommandBuffer2d::new(1, 0, 0);
    let handle = commands.create_body(BodyDesc2d::static_at(p.offset(Vec2::X * 3.)));
    w2.apply_batch_ordered(core::slice::from_mut(&mut commands))
        .unwrap();
    let b = commands.resolve(handle).unwrap();
    w2.attach_shape(
        b,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.).unwrap())),
    )
    .unwrap();
    w2.sync_queries().unwrap();
    let mut w3 = World3d::new();
    let b = w3.create_body(BodyDesc3d::static_at(Vec3::X * 3.)).unwrap();
    w3.attach_shape(
        b,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap())),
    )
    .unwrap();
    w3.sync_queries().unwrap();
    let snapshot = w3.capture_query_snapshot();
    for (radius, expected) in [
        (f32::INFINITY, Ok(Some(2.))),
        (2., Ok(Some(2.))),
        (1., Ok(None)),
        (f32::NAN, Err(PhysicsError::NonFinite)),
        (-1., Err(PhysicsError::InvalidParameter)),
        (f32::NEG_INFINITY, Err(PhysicsError::InvalidParameter)),
    ] {
        assert_eq!(
            w2.project_point(p, radius, Filter2d::ALL)
                .map(|h| h.map(|v| v.distance)),
            expected
        );
        assert_eq!(
            w3.project_point(Vec3::ZERO, radius, Filter3d::ALL)
                .map(|h| h.map(|v| v.distance)),
            expected
        );
        assert_eq!(
            snapshot
                .project_point(Vec3::ZERO, radius, Filter3d::ALL)
                .map(|h| h.map(|v| v.distance)),
            expected
        );
    }
    let hit = w2
        .cast_ray_f64(p, Vec2::X, 4., Filter2d::ALL)
        .unwrap()
        .unwrap();
    assert_eq!(hit.point, p.offset(Vec2::X * 2.));
}

#[test]
fn parity_geometry_witnesses_rays_and_projection() {
    use baryx::{d2::SimdMode, geom2d as g2, geom3d as g3, math::Transform3};
    let mode = SimdMode::Auto;
    let a = Shape2d::Circle(Circle2d::try_new(1.).unwrap());
    let b = Shape3d::Sphere(Sphere3d::try_new(1.).unwrap());
    let t = Transform2::IDENTITY;
    let u = Transform3::IDENTITY;
    for (x, distance) in [(1., 0.), (4., 2.)] {
        let p = Transform2 {
            p: Vec2::X * x,
            ..t
        };
        let q = Transform3 {
            p: Vec3::X * x,
            ..u
        };
        assert_eq!(
            g2::closest_points_2d(&a, t, &a, p).unwrap().distance,
            distance
        );
        assert_eq!(
            g3::closest_points_3d(&b, u, &b, q, mode).unwrap().distance,
            distance
        );
        assert_eq!(g2::shape_distance_2d(&a, t, &a, p), Some(distance));
        assert_eq!(g3::shape_distance_3d(&b, u, &b, q, mode), Some(distance));
        assert_eq!(g2::intersection_test_2d(&a, t, &a, p), distance == 0.);
        assert_eq!(g3::intersection_test_3d(&b, u, &b, q, mode), distance == 0.);
    }
    for (limit, distance) in [
        (2., 2.),
        (1., f32::INFINITY),
        (f32::NAN, f32::INFINITY),
        (-1., f32::INFINITY),
    ] {
        assert_eq!(
            g2::project_point_bounded_2d(&a, t, Vec2::X * 3., limit, mode).distance,
            distance
        );
        assert_eq!(
            g3::project_point_bounded_3d(&b, u, Vec3::X * 3., limit, mode).distance,
            distance
        );
    }
    let ray2 = |x| {
        g2::raycast_shape_2d(
            &a,
            t,
            Ray2d {
                origin: Vec2::ZERO,
                dir: Vec2::X * x,
                max_t: 1.,
            },
        )
    };
    let ray3 = |x| {
        g3::raycast_shape_3d(
            &b,
            u,
            Ray3d {
                origin: Vec3::ZERO,
                dir: Vec3::X * x,
                max_t: 1.,
            },
            mode,
        )
    };
    assert!(ray2(f32::NAN).is_none() && ray3(f32::NAN).is_none());
    for (x, n2, n3) in [(2., -Vec2::X, -Vec3::X), (0., Vec2::Y, Vec3::Y)] {
        let h = ray2(x).unwrap();
        let k = ray3(x).unwrap();
        assert_eq!((h.t, h.normal), (0., n2));
        assert_eq!((k.t, k.normal), (0., n3));
    }
}

#[test]
fn parity_static_scene_and_mutable_compound() {
    use baryx::{d2::SimdMode, geom2d as g2, geom3d as g3, math::Transform3};
    let mode = SimdMode::Auto;
    let a = Shape2d::Circle(Circle2d::try_new(1.).unwrap());
    let b = Shape3d::Sphere(Sphere3d::try_new(1.).unwrap());
    let t = Transform2::IDENTITY;
    let u = Transform3::IDENTITY;
    let ray2 = Ray2d {
        origin: Vec2::ZERO,
        dir: Vec2::X,
        max_t: 6.,
    };
    let ray3 = Ray3d {
        origin: Vec3::ZERO,
        dir: Vec3::X,
        max_t: 6.,
    };
    let item2 = |x| g2::StaticSceneItem2d {
        shape: a.clone(),
        transform: Transform2 {
            p: Vec2::X * x,
            ..t
        },
        filter: Filter2d::ALL,
        user_data: 99,
    };
    let item3 = |x| {
        g3::StaticSceneItem3d::new(
            b.clone(),
            Transform3 {
                p: Vec3::X * x,
                ..u
            },
            Filter3d::ALL,
            99,
        )
    };
    let scene2 = g2::StaticScene2d::try_new(vec![item2(-4.), item2(4.)]).unwrap();
    let scene3 = g3::StaticScene3d::try_new(vec![item3(-4.), item3(4.)]).unwrap();
    assert!(scene2.raycast_any(ray2, Filter2d::ALL, mode));
    assert!(scene3.raycast_any(ray3, Filter3d::ALL, g3::BackFaceMode::DoubleSided, mode));
    let cast2 = |limit| scene2.cast_shape(&a, t, Vec2::X * 4., limit, Filter2d::ALL, mode);
    let cast3 = |limit| scene3.cast_shape(&b, u, Vec3::X * 4., limit, Filter3d::ALL, mode);
    assert!(cast2(0.25).is_none() && cast3(0.25).is_none());
    let h = cast2(0.75).unwrap();
    let k = cast3(0.75).unwrap();
    assert_eq!((h.item_index, h.hit.target_id), (1, 1));
    assert_eq!((k.item_index, k.hit.target_id), (1, 1));
    assert_eq!(
        g2::Capsule2d::try_vertical(f32::MAX, 1.).unwrap_err(),
        PhysicsError::NonFinite
    );
    assert_eq!(
        g3::Capsule3d::try_vertical(f32::MAX, 1.).unwrap_err(),
        PhysicsError::NonFinite
    );
    macro_rules! compound {
        ($compound:expr,$shape:ident,$pose:expr,$ray:expr,$tf:ident) => {{
            let mut c = $compound;
            assert_eq!(
                c.add_child($shape.clone(), $pose, f32::MAX),
                Err(PhysicsError::NonFinite)
            );
            let id = c.add_child($shape.clone(), $pose, 1.).unwrap();
            let mut ids = Vec::new();
            c.query_aabb($shape.compute_aabb($pose), mode, |i, _| ids.push(i));
            assert_eq!(ids, [id]);
            assert_eq!(c.raycast($tf, $ray, mode).unwrap().0, id);
        }};
    }
    compound!(
        g2::MutableCompoundShape2d::new(),
        a,
        item2(4.).transform,
        ray2,
        t
    );
    compound!(
        g3::MutableCompoundShape3d::new(),
        b,
        item3(4.).transform,
        ray3,
        u
    );
}

#[test]
fn parity_world_edits_queries_and_step_rollback() {
    use baryx::core::solver_sets::BodyType;
    macro_rules! check_world {
        ($world:ty, $body:ident, $desc:ident, $ball:expr, $vec:ident, $angular:expr, $inertia:expr, $ray:ident, $filter:ident) => {{
            let mut w = <$world>::new();
            let id = w.create_body($body::static_at($vec::ZERO)).unwrap();
            let sid = w.attach_shape(id, $desc::new($ball(1.))).unwrap();
            assert!(matches!(
                w.query_view(),
                Err(PhysicsError::InvalidParameter)
            ));
            w.set_shape_material(sid, 0.3, 0.2, 0.1).unwrap();
            w.replace_shape(sid, $ball(0.75)).unwrap();
            let s = w.shape(sid).unwrap();
            assert_eq!(
                (s.friction, s.restitution, s.rolling_resistance),
                (0.3, 0.2, 0.1)
            );
            w.sync_queries().unwrap();
            assert!(w.query_view().is_ok());
            for (dir, max_t, err) in [
                ($vec::ZERO, 1., PhysicsError::InvalidParameter),
                ($vec::X, -1., PhysicsError::InvalidParameter),
                ($vec::X * f32::NAN, 1., PhysicsError::NonFinite),
                ($vec::X, f32::NAN, PhysicsError::NonFinite),
            ] {
                assert_eq!(
                    w.cast_ray(
                        $ray {
                            origin: $vec::ZERO,
                            dir,
                            max_t
                        },
                        $filter::ALL
                    )
                    .unwrap_err(),
                    err
                );
            }
            let before = w.state_digest(DigestMode2d::Semantic).unwrap();
            w.set_gravity($vec::X).unwrap();
            let gravity = w.state_digest(DigestMode2d::Semantic).unwrap();
            assert_ne!(before, gravity);
            w.set_body_type(id, BodyType::Kinematic).unwrap();
            assert_ne!(gravity, w.state_digest(DigestMode2d::Semantic).unwrap());
            w.set_body_type(id, BodyType::Static).unwrap();
            let moving = w.create_body($body::dynamic_at($vec::Y)).unwrap();
            w.attach_shape(moving, $desc::new($ball(0.75))).unwrap();
            w.set_body_enabled(moving, false).unwrap();
            for body in [id, moving] {
                assert_eq!(
                    w.set_body_velocity(body, $vec::X, $angular),
                    Err(PhysicsError::InvalidParameter)
                );
                assert_eq!(
                    w.apply_force(body, $vec::X),
                    Err(PhysicsError::InvalidParameter)
                );
                let (_, linear, angular) = w.body_mobility_world(body).unwrap();
                assert_eq!((linear, angular), ($vec::ZERO, $inertia));
            }
            w.set_body_enabled(moving, true).unwrap();
            w.set_friction_combiner(Some(|_, _, _, _| -1.)).unwrap();
            assert_eq!(w.step(DT), Err(PhysicsError::InvalidParameter));
            w.set_friction_combiner(None).unwrap();
            w.set_restitution_combiner(Some(|_, _, _, _| 1.1)).unwrap();
            assert_eq!(w.step(DT), Err(PhysicsError::InvalidParameter));
            w.set_restitution_combiner(None).unwrap();
            let digest = w.state_digest(DigestMode2d::ExactInternal).unwrap();
            let mut step = w.begin_step(DT).unwrap();
            assert!(step.continue_step().unwrap());
            step.abort_step().unwrap();
            assert_eq!(w.state_digest(DigestMode2d::ExactInternal).unwrap(), digest);
            w.step(DT).unwrap();
        }};
    }
    check_world!(
        World2d,
        BodyDesc2d,
        ShapeDesc2d,
        |r| Shape2d::Circle(Circle2d::try_new(r).unwrap()),
        Vec2,
        0.,
        0.,
        Ray2d,
        QueryFilter2d
    );
    check_world!(
        World3d,
        BodyDesc3d,
        ShapeDesc3d,
        |r| Shape3d::Sphere(Sphere3d::try_new(r).unwrap()),
        Vec3,
        Vec3::ZERO,
        SymMat3::ZERO,
        Ray3d,
        QueryFilter3d
    );
}

#[test]
fn parity_quarantine_persists_until_destroyed() {
    macro_rules! quarantine {
        ($world:ty,$body:ident,$desc:ident,$shape:expr,$vec:ident,$angular:expr,$inertia:expr,$ray:ident,$filter:ident) => {{
            let mut w = <$world>::new();
            let id = w.create_body($body::dynamic_at($vec::ZERO)).unwrap();
            w.attach_shape(id, $desc::new($shape)).unwrap();
            // Valid inputs overflow only when combined during integration.
            w.set_gravity($vec::X * f32::MAX).unwrap();
            w.set_body_gravity_scale(id, f32::MAX).unwrap();
            w.step(DT).unwrap();
            assert_eq!(w.is_body_quarantined(id), Some(true));
            w.set_gravity($vec::ZERO).unwrap();
            let mut snapshot = Default::default();
            w.capture_snapshot(&mut snapshot);
            let mut bytes = Vec::new();
            w.encode_binary_state(&mut bytes).unwrap();
            for binary in [false, true] {
                let mut restored = <$world>::new();
                if binary {
                    restored.decode_binary_state(&bytes).unwrap();
                } else {
                    restored.restore_snapshot(&snapshot).unwrap();
                }
                assert_eq!(restored.is_body_quarantined(id), Some(true));
                assert_eq!(
                    restored.set_body_velocity(id, $vec::X, $angular),
                    Err(PhysicsError::InvalidParameter)
                );
                assert_eq!(
                    restored.apply_force(id, $vec::X),
                    Err(PhysicsError::InvalidParameter)
                );
                assert_eq!(
                    restored.set_body_enabled(id, true),
                    Err(PhysicsError::InvalidParameter)
                );
                let (_, linear, angular) = restored.body_mobility_world(id).unwrap();
                assert_eq!((linear, angular), ($vec::ZERO, $inertia));
                let pose = restored.body_transform(id).unwrap();
                restored.step(DT).unwrap();
                assert_eq!(restored.body_transform(id).unwrap(), pose);
                assert!(restored.events().quarantined.is_empty());
                restored.sync_queries().unwrap();
                assert!(
                    restored
                        .cast_ray(
                            $ray {
                                origin: -$vec::X * 2.,
                                dir: $vec::X,
                                max_t: 4.
                            },
                            $filter::ALL
                        )
                        .unwrap()
                        .is_none()
                );
                restored.destroy_body(id).unwrap();
                assert_eq!(restored.is_body_quarantined(id), None);
                assert_eq!(
                    restored.set_body_velocity(id, $vec::X, $angular),
                    Err(PhysicsError::InvalidHandle)
                );
            }
        }};
    }
    quarantine!(
        World2d,
        BodyDesc2d,
        ShapeDesc2d,
        Shape2d::Circle(Circle2d::try_new(1.).unwrap()),
        Vec2,
        0.,
        0.,
        Ray2d,
        QueryFilter2d
    );
    quarantine!(
        World3d,
        BodyDesc3d,
        ShapeDesc3d,
        Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()),
        Vec3,
        Vec3::ZERO,
        SymMat3::ZERO,
        Ray3d,
        QueryFilter3d
    );
}

#[test]
fn parity_character_profiles_peers_and_snapshots_all_precisions() {
    use baryx::{
        character::*,
        d2::{World2dCore, WorldPos2},
        d3::{World3dCore, WorldPos3},
        geom2d::Segment2d,
        geom3d::{EmptyShape3d, HalfSpace3d},
        math::Transform3,
    };
    fn planar<P: WorldPos2>() {
        let mut world = World2dCore::<P>::new();
        let query = world.sync_queries().unwrap();
        let mut commands = CommandBuffer2d::new(0, 0, 1);
        let mut player = CharacterVirtual2d::new(Default::default(), P::default())
            .unwrap()
            .with_peer_id(1);
        let mut other = player.clone().with_peer_id(2);
        let segment = Shape2d::Segment(Segment2d::try_new(Vec2::ZERO, Vec2::X).unwrap());
        let peer = CharacterPeer2d {
            shape: &segment,
            ..other.as_peer(2)
        };
        assert_eq!(
            player.update_with(
                DT,
                Vec2::ZERO,
                &query,
                &[peer],
                &mut DefaultContactListener,
                &mut commands
            ),
            Err(PhysicsError::InvalidParameter)
        );
        let target = player
            .register_shape(Shape2d::Circle(Circle2d::try_new(0.25).unwrap()))
            .unwrap();
        let mut snap = CharacterSnapshot2d::<P>::default();
        let start = player.shape_id();
        player.capture_snapshot(&mut snap);
        let input = CharacterMotionInput2d {
            target_shape: Some(target),
            root_rotation: Rot2::from_radians(0.2),
            ..Default::default()
        };
        let result = player
            .update_with_root_motion(DT, Vec2::ZERO, input, &query, &mut commands)
            .unwrap();
        assert!(result.shape_switched);
        assert_eq!(player.shape_id(), target);
        assert!(result.residual_rotation.sin.abs() < 1e-5 && result.residual_rotation.cos > 0.9999);
        assert!((result.applied_rotation.sin - input.root_rotation.sin).abs() < 1e-5);
        player.restore_snapshot(&snap).unwrap();
        assert_eq!(
            (player.position(), player.shape_id()),
            (P::default(), start)
        );
        let mut batch = CharacterPeerBatch2d::<P>::default();
        let mut peers = [&mut other, &mut player].map(|controller| CharacterPushPeer2d {
            controller,
            locked: false,
            resistance: 1.,
        });
        let hits = batch.resolve(&mut peers).unwrap();
        assert_eq!((hits.len(), hits[0].a, hits[0].b), (1, 1, 2));
    }
    fn spatial<P: WorldPos3>() {
        let mut world = World3dCore::<P>::new();
        let query = world.sync_queries().unwrap();
        let mut commands = CommandBuffer3d::new(0, 0, 1);
        let mut player = CharacterVirtual3d::new(Default::default(), P::default())
            .unwrap()
            .with_peer_id(1);
        let mut other = player.clone().with_peer_id(2);
        for shape in [
            Shape3d::HalfSpace(HalfSpace3d::try_new(Vec3::Y, 0.).unwrap()),
            Shape3d::Empty(EmptyShape3d::try_new(Vec3::ZERO).unwrap()),
        ] {
            let peer = CharacterPeer3d {
                shape: &shape,
                ..other.as_peer(2)
            };
            assert_eq!(
                player.update_with(
                    DT,
                    Vec3::ZERO,
                    &query,
                    &[peer],
                    &mut DefaultContactListener,
                    &mut commands
                ),
                Err(PhysicsError::InvalidParameter)
            );
        }
        let target = player
            .register_shape(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()))
            .unwrap();
        let mut snap = CharacterSnapshot3d::<P>::default();
        let start = player.shape_id();
        player.capture_snapshot(&mut snap);
        let input = CharacterMotionInput3d {
            target_shape: Some(target),
            root_delta: Transform3 {
                p: Vec3::ZERO,
                q: Quat::from_axis_angle(Vec3::Z, 0.2),
            },
            ..Default::default()
        };
        let result = player
            .update_with_root_motion(DT, Vec3::ZERO, input, &query, &mut commands)
            .unwrap();
        assert!(result.shape_switched);
        assert_eq!(player.shape_id(), target);
        assert!(result.residual_delta.q.w > 0.9999);
        assert!(result.applied_delta.q.dot(input.root_delta.q) > 0.9999);
        player.restore_snapshot(&snap).unwrap();
        assert_eq!(
            (player.position(), player.shape_id()),
            (P::default(), start)
        );
        let mut batch = CharacterPeerBatch3d::<P>::default();
        let mut peers = [&mut other, &mut player].map(|controller| CharacterPushPeer3d {
            controller,
            locked: false,
            resistance: 1.,
        });
        let hits = batch.resolve(&mut peers).unwrap();
        assert_eq!((hits.len(), hits[0].a, hits[0].b), (1, 1, 2));
    }
    planar::<Vec2>();
    planar::<DVec2>();
    spatial::<Vec3>();
    spatial::<DVec3>();
}

#[test]
fn parity_generic_facade_all_precisions() {
    use baryx::{
        d2::{DebugDrawFlags, World2dCore, WorldPos2},
        d3::{World3dCore, WorldPos3},
        delta::*,
        live_inspector::*,
        recording::*,
    };
    fn planar<P: WorldPos2>() {
        let mut w = World2dCore::<P>::new();
        let b = w.create_body(BodyDesc2d::static_at(P::default())).unwrap();
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.).unwrap())),
        )
        .unwrap();
        w.sync_queries().unwrap();
        let mut enc = DeltaEncoder2dCore::<P>::new();
        let mut data = Vec::new();
        enc.sync_baseline(&w);
        enc.shift_origin(P::default()).unwrap();
        enc.encode_delta(&w, &mut data).unwrap();
        let _: DeltaFrame2dF64 = DeltaDecoder2dCore::<P>::new()
            .apply_delta(&mut w, &data)
            .unwrap();
        let recorder = WorldRecorder2dCore::<P>::try_new(DT, "2d").unwrap();
        let bytes = recorder.to_bytes().unwrap();
        let replay = WorldReplayer2dCore::<P>::from_bytes(&bytes).unwrap();
        assert_eq!(replay.label(), "2d");
        #[cfg(feature = "std")]
        {
            let stream = StreamingWorldRecorder2dCore::<_, P>::try_new(
                Vec::new(),
                DT,
                "stream",
                Default::default(),
            )
            .unwrap();
            let bytes = stream.finish().unwrap();
            assert_eq!(
                WorldReplayer2dCore::<P>::from_bytes(&bytes)
                    .unwrap()
                    .label(),
                "stream"
            );
        }
        assert_eq!(capture_step_profile_2d::<P>(&w).body_count, 1);
        let mut frame = capture_live_frame_2d_relative::<P>(&w, DVec2::ZERO, "2d", DT).unwrap();
        capture_live_frame_2d_into(
            &w,
            DVec2::ZERO,
            "2d",
            DT,
            &mut LiveInspectorScratch2d::default(),
            &mut frame,
        )
        .unwrap();
        frame
            .push_debug_draw_2d(&w, DVec2::ZERO, DebugDrawFlags::ALL)
            .unwrap();
        assert!(!frame.lines.is_empty());
        assert_eq!(
            frame.push_debug_draw_2d(&w, DVec2::new(f64::NAN, 0.), DebugDrawFlags::ALL),
            Err(PhysicsError::NonFinite)
        );
    }
    fn spatial<P: WorldPos3>() {
        let mut w = World3dCore::<P>::new();
        let b = w.create_body(BodyDesc3d::static_at(P::default())).unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap())),
        )
        .unwrap();
        w.sync_queries().unwrap();
        let mut enc = DeltaEncoder3dCore::<P>::new();
        let mut data = Vec::new();
        enc.sync_baseline(&w);
        enc.shift_origin(P::default()).unwrap();
        enc.encode_delta(&w, &mut data).unwrap();
        let _: DeltaFrame3dF64 = DeltaDecoder3dCore::<P>::new()
            .apply_delta(&mut w, &data)
            .unwrap();
        let recorder = WorldRecorder3dCore::<P>::try_new(DT, "3d").unwrap();
        let bytes = recorder.to_bytes().unwrap();
        let replay = WorldReplayer3dCore::<P>::from_bytes(&bytes).unwrap();
        assert_eq!(replay.label(), "3d");
        #[cfg(feature = "std")]
        {
            let stream = StreamingWorldRecorder3dCore::<_, P>::try_new(
                Vec::new(),
                DT,
                "stream",
                Default::default(),
            )
            .unwrap();
            let bytes = stream.finish().unwrap();
            assert_eq!(
                WorldReplayer3dCore::<P>::from_bytes(&bytes)
                    .unwrap()
                    .label(),
                "stream"
            );
        }
        assert_eq!(capture_step_profile_3d::<P>(&w).body_count, 1);
        let mut frame = capture_live_frame_3d_relative::<P>(&w, DVec3::ZERO, "3d", DT).unwrap();
        capture_live_frame_3d_into(
            &w,
            DVec3::ZERO,
            "3d",
            DT,
            &mut LiveInspectorScratch3d::default(),
            &mut frame,
        )
        .unwrap();
        frame
            .push_debug_draw_3d(&w, DVec3::ZERO, DebugDrawFlags::ALL)
            .unwrap();
        assert!(!frame.lines.is_empty());
        assert_eq!(
            frame.push_debug_draw_3d(&w, DVec3::new(f64::NAN, 0., 0.), DebugDrawFlags::ALL),
            Err(PhysicsError::NonFinite)
        );
    }
    planar::<Vec2>();
    planar::<DVec2>();
    spatial::<Vec3>();
    spatial::<DVec3>();
}

#[test]
fn parity_2d_3d_auto_sleep_timer_preservation_and_wake_reset() {
    use baryx::core::solver_sets::SolverConfig;
    use baryx::d2::Box2d;
    use baryx::d3::Box3d;

    let config = SolverConfig {
        enable_sleeping: true,
        sleep_time_threshold: 0.25,
        ..SolverConfig::default()
    };
    macro_rules! run_2d {
        ($world:ty, $pos:ident) => {{
            let mut w = <$world>::try_with_config(Vec2::new(0.0, -9.81), config).unwrap();
            let floor = w
                .create_body(BodyDesc2d::static_at($pos::new(0.0, -0.5)))
                .unwrap();
            w.attach_shape(
                floor,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap())),
            )
            .unwrap();
            let body = w
                .create_body(BodyDesc2d::dynamic_at($pos::new(0.0, 0.5)))
                .unwrap();
            w.attach_shape(
                body,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap())),
            )
            .unwrap();
            for _ in 0..90 {
                w.step(DT).unwrap();
            }
            assert!(!w.is_body_awake(body).unwrap(), "2D box should auto-sleep");
            let slept_time = w.body_sleep_time(body).unwrap();
            assert!(
                slept_time >= config.sleep_time_threshold,
                "2D auto-sleep must preserve sleep_time >= threshold, got {slept_time}"
            );
            w.wake_body(body).unwrap();
            assert!(w.is_body_awake(body).unwrap());
            assert_eq!(w.body_sleep_time(body).unwrap().to_bits(), 0);
        }};
    }
    macro_rules! run_3d {
        ($world:ty, $pos:ident) => {{
            let mut w = <$world>::try_with_config(Vec3::new(0.0, -9.81, 0.0), config).unwrap();
            let floor = w
                .create_body(BodyDesc3d::static_at($pos::new(0.0, -0.5, 0.0)))
                .unwrap();
            w.attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(10.0, 0.5, 10.0)).unwrap(),
                )),
            )
            .unwrap();
            let body = w
                .create_body(BodyDesc3d::dynamic_at($pos::new(0.0, 0.5, 0.0)))
                .unwrap();
            w.attach_shape(
                body,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(0.5, 0.5, 0.5)).unwrap(),
                )),
            )
            .unwrap();
            for _ in 0..90 {
                w.step(DT).unwrap();
            }
            assert!(!w.is_body_awake(body).unwrap(), "3D box should auto-sleep");
            let slept_time = w.body_sleep_time(body).unwrap();
            assert!(
                slept_time >= config.sleep_time_threshold,
                "3D auto-sleep must preserve sleep_time >= threshold, got {slept_time}"
            );
            w.wake_body(body).unwrap();
            assert!(w.is_body_awake(body).unwrap());
            assert_eq!(w.body_sleep_time(body).unwrap().to_bits(), 0);
        }};
    }
    run_2d!(World2d, Vec2);
    run_2d!(World2dF64, DVec2);
    run_3d!(World3d, Vec3);
    run_3d!(World3dF64, DVec3);
}

#[test]
fn parity_2d_3d_compound_invalid_contact_hook_reports_non_finite() {
    use baryx::core::hooks::ContactHookScope;
    use baryx::core::scheduler::InlineScheduler;
    use baryx::core::solver_sets::SolverConfig;
    use baryx::d2::{ContactContext2d, PhysicsHooks2d, SolverContact2d};
    use baryx::d3::{PhysicsHooks3d, SolverContact3d};

    struct BadCompoundHook;
    impl PhysicsHooks2d for BadCompoundHook {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, _pair: ContactContext2d, contact: &mut SolverContact2d) {
            contact.friction = -1.0;
            contact.restitution = f32::NAN;
        }
    }
    impl PhysicsHooks3d for BadCompoundHook {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, contact: &mut SolverContact3d) {
            contact.friction = -1.0;
            contact.restitution = f32::NAN;
        }
    }

    macro_rules! check_2d {
        ($world:ty, $pos:ident) => {{
            let mut w =
                <$world>::try_with_config(Vec2::new(0.0, -9.81), SolverConfig::default()).unwrap();
            let a = w.create_body(BodyDesc2d::static_at($pos::ZERO)).unwrap();
            w.attach_shape(
                a,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
            let b = w
                .create_body(BodyDesc2d::dynamic_at($pos::new(0.0, 0.9)))
                .unwrap();
            w.attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
            assert_eq!(
                w.step_with_hooks(DT, &InlineScheduler, &BadCompoundHook),
                Err(PhysicsError::NonFinite)
            );
        }};
    }
    macro_rules! check_3d {
        ($world:ty, $pos:ident) => {{
            let mut w =
                <$world>::try_with_config(Vec3::new(0.0, -9.81, 0.0), SolverConfig::default())
                    .unwrap();
            let a = w.create_body(BodyDesc3d::static_at($pos::ZERO)).unwrap();
            w.attach_shape(
                a,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
            let b = w
                .create_body(BodyDesc3d::dynamic_at($pos::new(0.0, 0.9, 0.0)))
                .unwrap();
            w.attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
            assert_eq!(
                w.step_with_hooks(DT, &InlineScheduler, &BadCompoundHook),
                Err(PhysicsError::NonFinite)
            );
        }};
    }
    check_2d!(World2d, Vec2);
    check_2d!(World2dF64, DVec2);
    check_3d!(World3d, Vec3);
    check_3d!(World3dF64, DVec3);
}

#[test]
fn parity_2d_3d_passive_revolute_friction_hold_setter_and_binary_roundtrip() {
    use baryx::core::solver_sets::SolverConfig;
    use baryx::d2::{Box2d, JointDesc2d};
    use baryx::d3::{Box3d, JointDesc3d, JointFrame3d};

    let config = SolverConfig {
        enable_sleeping: false,
        ..SolverConfig::default()
    };
    macro_rules! check_2d {
        ($world:ty, $pos:ident) => {{
            let mut w = <$world>::try_with_config(Vec2::ZERO, config).unwrap();
            let pivot = w.create_body(BodyDesc2d::static_at($pos::ZERO)).unwrap();
            let arm = w.create_body(BodyDesc2d::dynamic_at($pos::ZERO)).unwrap();
            w.attach_shape(
                arm,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.1)).unwrap())),
            )
            .unwrap();
            let j = w
                .create_joint(
                    JointDesc2d::revolute(pivot, arm, Vec2::ZERO, Vec2::ZERO)
                        .with_max_friction_torque(5.0),
                )
                .unwrap();
            assert_eq!(
                w.set_joint_max_friction_torque(j, -1.0),
                Err(PhysicsError::InvalidParameter)
            );
            assert_eq!(
                w.set_joint_max_friction_torque(j, f32::NAN),
                Err(PhysicsError::NonFinite)
            );
            w.set_body_velocity(arm, Vec2::ZERO, 10.0).unwrap();
            for _ in 0..20 {
                w.step(DT).unwrap();
            }
            let (_, omega) = w.body_velocity(arm).unwrap();
            assert!(
                (-1e-5..2.0).contains(&omega),
                "2D friction slowed arm without reversal: {omega}"
            );
            w.set_joint_max_friction_torque(j, 2.5).unwrap();
            let mut bytes = Vec::new();
            w.encode_binary_state(&mut bytes).unwrap();
            let mut restored = <$world>::try_with_config(Vec2::ZERO, config).unwrap();
            restored.decode_binary_state(&bytes).unwrap();
            assert_eq!(
                w.state_digest(DigestMode2d::ExactInternal).unwrap(),
                restored.state_digest(DigestMode2d::ExactInternal).unwrap()
            );
        }};
    }
    macro_rules! check_3d {
        ($world:ty, $pos:ident) => {{
            let mut w = <$world>::try_with_config(Vec3::ZERO, config).unwrap();
            let pivot = w.create_body(BodyDesc3d::static_at($pos::ZERO)).unwrap();
            let arm = w.create_body(BodyDesc3d::dynamic_at($pos::ZERO)).unwrap();
            w.attach_shape(
                arm,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(0.5, 0.1, 0.1)).unwrap(),
                )),
            )
            .unwrap();
            let frame = JointFrame3d {
                local_anchor_a: Vec3::ZERO,
                local_anchor_b: Vec3::ZERO,
                local_rot_a: Quat::IDENTITY,
                local_rot_b: Quat::IDENTITY,
            };
            let j = w
                .create_joint(
                    JointDesc3d::revolute(pivot, arm, frame, None, None)
                        .with_max_friction_torque(5.0),
                )
                .unwrap();
            assert_eq!(
                w.set_joint_max_friction_torque(j, -1.0),
                Err(PhysicsError::InvalidParameter)
            );
            assert_eq!(
                w.set_joint_max_friction_torque(j, f32::NAN),
                Err(PhysicsError::NonFinite)
            );
            w.set_body_velocity(arm, Vec3::ZERO, Vec3::new(10.0, 0.0, 0.0))
                .unwrap();
            for _ in 0..20 {
                w.step(DT).unwrap();
            }
            let (_, omega) = w.body_velocity(arm).unwrap();
            assert!(
                (-1e-5..2.0).contains(&omega.x),
                "3D friction slowed arm without reversal: {omega:?}"
            );
            w.set_joint_max_friction_torque(j, 2.5).unwrap();
            let mut bytes = Vec::new();
            w.encode_binary_state(&mut bytes).unwrap();
            let mut restored = <$world>::try_with_config(Vec3::ZERO, config).unwrap();
            restored.decode_binary_state(&bytes).unwrap();
            assert_eq!(
                w.state_digest(DigestMode3d::ExactInternal).unwrap(),
                restored.state_digest(DigestMode3d::ExactInternal).unwrap()
            );
        }};
    }
    check_2d!(World2d, Vec2);
    check_2d!(World2dF64, DVec2);
    check_3d!(World3d, Vec3);
    check_3d!(World3dF64, DVec3);
}

#[test]
fn parity_impulse_overflow_and_locked_zero_response_preserve_sleep_all_four_worlds() {
    use baryx::d2::{LockedAxes2d, World2dF64Snapshot, World2dSnapshot};
    use baryx::d3::{LockedAxes3d, World3dF64Snapshot, World3dSnapshot};

    macro_rules! check_2d {
        ($world:ty, $pos:ty, $snap:ty) => {{
            let mut w = <$world>::try_with_config(Vec2::ZERO, Default::default()).unwrap();
            let mut desc = BodyDesc2d::dynamic_at(<$pos>::ZERO);
            desc.start_asleep = true;
            let a = w.create_body(desc).unwrap();
            w.attach_shape(
                a,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
            w.set_body_mass_properties(a, 0.5, Vec2::ZERO, 1.0).unwrap();
            w.set_body_sleeping(a, true).unwrap();

            let mut locked_desc = BodyDesc2d::dynamic_at(<$pos>::new(4.0, 0.0));
            locked_desc.start_asleep = true;
            let b = w.create_body(locked_desc).unwrap();
            w.attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
            w.set_body_locked_axes(b, LockedAxes2d::LOCK_ROT).unwrap();
            w.set_body_sleeping(b, true).unwrap();
            w.step(DT).unwrap();

            assert_eq!(w.is_body_awake(a), Some(false));
            assert_eq!(w.is_body_awake(b), Some(false));

            let mut snap = <$snap>::default();
            w.capture_snapshot(&mut snap);
            let before = w.state_digest(DigestMode2d::ExactInternal).unwrap();

            assert_eq!(
                w.apply_impulse(a, Vec2::new(f32::MAX, 0.0)),
                Err(PhysicsError::NonFinite)
            );
            assert_eq!(w.is_body_awake(a), Some(false));
            assert_eq!(w.state_digest(DigestMode2d::ExactInternal).unwrap(), before);

            w.apply_angular_impulse(b, 5.0).unwrap();
            assert_eq!(w.is_body_awake(b), Some(false));
            assert_eq!(w.state_digest(DigestMode2d::ExactInternal).unwrap(), before);

            w.apply_impulse(a, Vec2::ZERO).unwrap();
            assert_eq!(w.is_body_awake(a), Some(false));
            assert_eq!(w.state_digest(DigestMode2d::ExactInternal).unwrap(), before);
        }};
    }

    macro_rules! check_3d {
        ($world:ty, $pos:ty, $snap:ty) => {{
            let mut w = <$world>::try_with_config(Vec3::ZERO, Default::default()).unwrap();
            let mut desc = BodyDesc3d::dynamic_at(<$pos>::ZERO);
            desc.start_asleep = true;
            let a = w.create_body(desc).unwrap();
            w.attach_shape(
                a,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
            w.set_body_mass_properties(a, 0.5, Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
                .unwrap();
            w.set_body_sleeping(a, true).unwrap();

            let mut locked_desc = BodyDesc3d::dynamic_at(<$pos>::new(4.0, 0.0, 0.0));
            locked_desc.start_asleep = true;
            let b = w.create_body(locked_desc).unwrap();
            w.attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
            let rot_lock =
                LockedAxes3d::LOCK_ANG_X | LockedAxes3d::LOCK_ANG_Y | LockedAxes3d::LOCK_ANG_Z;
            w.set_body_locked_axes(b, rot_lock).unwrap();
            w.set_body_sleeping(b, true).unwrap();
            w.step(DT).unwrap();

            assert_eq!(w.is_body_awake(a), Some(false));
            assert_eq!(w.is_body_awake(b), Some(false));

            let mut snap = <$snap>::default();
            w.capture_snapshot(&mut snap);
            let before = w.state_digest(DigestMode3d::ExactInternal).unwrap();

            assert_eq!(
                w.apply_impulse(a, Vec3::new(f32::MAX, 0.0, 0.0)),
                Err(PhysicsError::NonFinite)
            );
            assert_eq!(w.is_body_awake(a), Some(false));
            assert_eq!(w.state_digest(DigestMode3d::ExactInternal).unwrap(), before);

            w.apply_angular_impulse(b, Vec3::new(1.0, 2.0, 3.0))
                .unwrap();
            assert_eq!(w.is_body_awake(b), Some(false));
            assert_eq!(w.state_digest(DigestMode3d::ExactInternal).unwrap(), before);

            w.apply_impulse(a, Vec3::ZERO).unwrap();
            assert_eq!(w.is_body_awake(a), Some(false));
            assert_eq!(w.state_digest(DigestMode3d::ExactInternal).unwrap(), before);
        }};
    }

    check_2d!(World2d, Vec2, World2dSnapshot);
    check_2d!(World2dF64, DVec2, World2dF64Snapshot);
    check_3d!(World3d, Vec3, World3dSnapshot);
    check_3d!(World3dF64, DVec3, World3dF64Snapshot);
}
