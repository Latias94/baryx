//! Zero steady-state allocation proofs for `SyncTransactionScratch2d/3d` and
//! `CharacterSnapshot2d/3d`.

use baryx::{
    TransactionError,
    character::{
        CharacterSettings2d, CharacterSettings3d, CharacterSnapshot2d, CharacterSnapshot3d,
        CharacterVirtual2d, CharacterVirtual3d, OneWaySurfaces2d, UpdateSettings,
    },
    d2::{self, World2d},
    d3::{self, World3d},
};

const DT: f32 = 1.0 / 60.0;

#[test]
fn sync_transaction_with_scratch_is_zero_alloc_on_commit_and_rollback_2d_and_3d() {
    let _guard = crate::MEASURE.lock().unwrap();

    // 2D world with reserved rollback capacity + warmed transaction scratch.
    let mut w2 = World2d::new();
    let g2 = w2
        .create_body(d2::BodyDesc2d::static_at(d2::Vec2::ZERO))
        .unwrap();
    let b2 = w2
        .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::new(0.0, 0.99)))
        .unwrap();
    for b in [g2, b2] {
        w2.attach_shape(
            b,
            d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    w2.reserve_rollback_capacity(8, 8, 16, 8).unwrap();
    w2.step(DT).unwrap();
    let mut scratch2 = d2::SyncTransactionScratch2d::default();
    // Warm both commit and rollback paths once.
    w2.try_sync_transaction_with_scratch(&mut scratch2, |w| {
        w.step(DT)?;
        Ok::<(), d2::PhysicsError>(())
    })
    .unwrap();
    assert_eq!(
        w2.try_sync_transaction_with_scratch(&mut scratch2, |w| {
            w.step(DT)?;
            Err::<(), _>(d2::PhysicsError::InvalidParameter)
        }),
        Err(TransactionError::Operation(
            d2::PhysicsError::InvalidParameter
        ))
    );
    let before2 = crate::COUNTER.counts();
    for _ in 0..8 {
        assert_eq!(
            w2.try_sync_transaction_with_scratch(&mut scratch2, |w| {
                w.step(DT).unwrap();
                Err::<(), _>("rollback")
            }),
            Err(TransactionError::Operation("rollback"))
        );
        w2.try_sync_transaction_with_scratch(&mut scratch2, |w| {
            w.step(DT).unwrap();
            Ok::<(), &str>(())
        })
        .unwrap();
    }
    assert_eq!(
        crate::COUNTER.counts(),
        before2,
        "2D try_sync_transaction_with_scratch allocated in steady state"
    );

    // 3D world with reserved rollback capacity + warmed transaction scratch.
    let mut w3 = World3d::new();
    let g3 = w3
        .create_body(d3::BodyDesc3d::static_at(d3::Vec3::ZERO))
        .unwrap();
    let b3 = w3
        .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::new(0.0, 0.99, 0.0)))
        .unwrap();
    for b in [g3, b3] {
        w3.attach_shape(
            b,
            d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    w3.reserve_rollback_capacity(8, 8, 16, 16).unwrap();
    w3.step(DT).unwrap();
    let mut scratch3 = d3::SyncTransactionScratch3d::default();
    w3.try_sync_transaction_with_scratch(&mut scratch3, |w| {
        w.step(DT)?;
        Ok::<(), d3::PhysicsError>(())
    })
    .unwrap();
    assert_eq!(
        w3.try_sync_transaction_with_scratch(&mut scratch3, |w| {
            w.step(DT)?;
            Err::<(), _>(d3::PhysicsError::InvalidParameter)
        }),
        Err(TransactionError::Operation(
            d3::PhysicsError::InvalidParameter
        ))
    );
    let before3 = crate::COUNTER.counts();
    for _ in 0..8 {
        assert_eq!(
            w3.try_sync_transaction_with_scratch(&mut scratch3, |w| {
                w.step(DT).unwrap();
                Err::<(), _>("rollback")
            }),
            Err(TransactionError::Operation("rollback"))
        );
        w3.try_sync_transaction_with_scratch(&mut scratch3, |w| {
            w.step(DT).unwrap();
            Ok::<(), &str>(())
        })
        .unwrap();
    }
    assert_eq!(
        crate::COUNTER.counts(),
        before3,
        "3D try_sync_transaction_with_scratch allocated in steady state"
    );
}

#[test]
fn character_typed_snapshots_are_zero_alloc_even_when_warmed_before_contacts() {
    let _guard = crate::MEASURE.lock().unwrap();

    // 2D character with one-way surface + warmed BEFORE contacts appear.
    let mut w2 = World2d::new();
    let floor2 = w2
        .create_body(d2::BodyDesc2d::static_at(d2::Vec2::new(0.0, -0.5)))
        .unwrap();
    let floor2_shape = w2
        .attach_shape(
            floor2,
            d2::ShapeDesc2d::new(d2::Shape2d::Box(
                d2::Box2d::try_new(d2::Vec2::new(10.0, 0.5)).unwrap(),
            )),
        )
        .unwrap();
    w2.sync_queries().unwrap();
    let mut surfaces = OneWaySurfaces2d::default();
    surfaces
        .insert(
            floor2_shape,
            d2::OneWaySurface2d {
                normal: d2::Vec2::Y,
                tolerance: 0.02,
            },
            d2::Rot2::IDENTITY,
        )
        .unwrap();
    let mut c2 = CharacterVirtual2d::new(CharacterSettings2d::default(), d2::Vec2::new(0.0, 0.85))
        .unwrap()
        .try_with_one_way_surfaces(surfaces)
        .unwrap();
    let mut snap2 = CharacterSnapshot2d::default();
    // Warm snapshot slot BEFORE any contacts exist.
    c2.capture_snapshot(&mut snap2);
    let mut cmd2 = d2::CommandBuffer2d::default();
    for _ in 0..8 {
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
    assert!(!c2.active_contacts().is_empty());
    let before2 = crate::COUNTER.counts();
    for _ in 0..32 {
        c2.capture_snapshot(&mut snap2);
        c2.restore_snapshot(&snap2).unwrap();
    }
    assert_eq!(
        crate::COUNTER.counts(),
        before2,
        "CharacterSnapshot2d allocated during steady-state capture/restore"
    );

    // 3D character warmed BEFORE contacts appear.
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
    let mut snap3 = CharacterSnapshot3d::default();
    c3.capture_snapshot(&mut snap3);
    let mut cmd3 = d3::CommandBuffer3d::default();
    for _ in 0..8 {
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
    assert!(!c3.active_contacts().is_empty());
    let before3 = crate::COUNTER.counts();
    for _ in 0..32 {
        c3.capture_snapshot(&mut snap3);
        c3.restore_snapshot(&snap3).unwrap();
    }
    assert_eq!(
        crate::COUNTER.counts(),
        before3,
        "CharacterSnapshot3d allocated during steady-state capture/restore"
    );
}
