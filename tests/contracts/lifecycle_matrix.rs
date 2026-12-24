//! 2D/3D Cartesian static-vs-sleeper lifecycle matrix and event-continuity regressions.

use baryx::core::events::ContactEventKind;
use baryx::d2::{BodyDesc2d, Box2d, DigestMode, Shape2d, ShapeDesc2d, World2d, World2dSnapshot};
use baryx::d3::{BodyDesc3d, Box3d, Shape3d, ShapeDesc3d, World3d, World3dSnapshot};
use baryx::foundation::math::{Quat, Rot2, SymMat3, Transform2, Vec2, Vec3};

use crate::DT;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum SetupOrder {
    StaticFirst,
    SleeperFirst,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum Placement {
    RestingFlush,
    Separated,
    Overlapping,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum MidAction {
    None,
    SnapshotRoundTrip,
    ShiftOrigin,
    TeleportStaticIntoSleeper,
    AttachOverlappingStatic,
}

fn eval_cell_2d(order: SetupOrder, placement: Placement, action: MidAction) -> (bool, bool) {
    let mut w = World2d::new();
    let floor_shape = Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap());
    let box_shape = Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap());
    let sleeper_y = match placement {
        Placement::RestingFlush => 0.5,
        Placement::Separated => 3.0,
        Placement::Overlapping => 0.3,
    };

    let make_floor = |w: &mut World2d| {
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        w.attach_shape(floor, ShapeDesc2d::new(floor_shape.clone()))
            .unwrap();
        floor
    };
    let make_sleeper = |w: &mut World2d| {
        let mut d = BodyDesc2d::dynamic_at(Vec2::new(0.0, sleeper_y));
        d.start_asleep = true;
        let id = w.create_body(d).unwrap();
        w.attach_shape(id, ShapeDesc2d::new(box_shape.clone()))
            .unwrap();
        id
    };

    let (floor, sleeper) = match order {
        SetupOrder::StaticFirst => {
            let f = make_floor(&mut w);
            let s = make_sleeper(&mut w);
            (f, s)
        }
        SetupOrder::SleeperFirst => {
            let s = make_sleeper(&mut w);
            let f = make_floor(&mut w);
            (f, s)
        }
    };

    let awake_before = w.is_body_awake(sleeper).unwrap();
    assert!(!awake_before, "2D start_asleep body must start asleep");

    match action {
        MidAction::None => {}
        MidAction::SnapshotRoundTrip => {
            let mut snap = World2dSnapshot::default();
            w.capture_snapshot(&mut snap);
            let d0 = w.canonical_digest(DigestMode::ExactInternal).unwrap();
            w.step_default(DT).unwrap();
            let d1 = w.canonical_digest(DigestMode::ExactInternal).unwrap();
            let a1 = w.is_body_awake(sleeper).unwrap();
            w.try_restore_snapshot(&snap).unwrap();
            assert_eq!(w.canonical_digest(DigestMode::ExactInternal).unwrap(), d0);
            w.step_default(DT).unwrap();
            assert_eq!(w.canonical_digest(DigestMode::ExactInternal).unwrap(), d1);
            assert_eq!(w.is_body_awake(sleeper).unwrap(), a1);
            return (awake_before, a1);
        }
        MidAction::ShiftOrigin => {
            w.shift_origin(Vec2::new(128.0, -64.0)).unwrap();
        }
        MidAction::TeleportStaticIntoSleeper => {
            w.step_default(DT).unwrap();
            w.set_body_sleeping(sleeper, true).unwrap();
            w.set_body_transform(
                floor,
                Transform2 {
                    p: Vec2::new(0.0, sleeper_y - 0.5),
                    q: Rot2::IDENTITY,
                },
            )
            .unwrap();
        }
        MidAction::AttachOverlappingStatic => {
            w.step_default(DT).unwrap();
            w.set_body_sleeping(sleeper, true).unwrap();
            let blocker = w
                .create_body(BodyDesc2d::static_at(Vec2::new(0.4, sleeper_y)))
                .unwrap();
            w.attach_shape(blocker, ShapeDesc2d::new(box_shape))
                .unwrap();
        }
    }

    w.step_default(DT).unwrap();
    (awake_before, w.is_body_awake(sleeper).unwrap())
}

fn eval_cell_3d(order: SetupOrder, placement: Placement, action: MidAction) -> (bool, bool) {
    let mut w = World3d::new();
    let floor_shape = Shape3d::Box(Box3d::try_new(Vec3::new(10.0, 0.5, 10.0)).unwrap());
    let box_shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 0.5, 0.5)).unwrap());
    let sleeper_y = match placement {
        Placement::RestingFlush => 0.5,
        Placement::Separated => 3.0,
        Placement::Overlapping => 0.3,
    };

    let make_floor = |w: &mut World3d| {
        let floor = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        w.attach_shape(floor, ShapeDesc3d::new(floor_shape.clone()))
            .unwrap();
        floor
    };
    let make_sleeper = |w: &mut World3d| {
        let mut d = BodyDesc3d::dynamic_at(Vec3::new(0.0, sleeper_y, 0.0));
        d.start_asleep = true;
        let id = w.create_body(d).unwrap();
        w.attach_shape(id, ShapeDesc3d::new(box_shape.clone()))
            .unwrap();
        id
    };

    let (floor, sleeper) = match order {
        SetupOrder::StaticFirst => {
            let f = make_floor(&mut w);
            let s = make_sleeper(&mut w);
            (f, s)
        }
        SetupOrder::SleeperFirst => {
            let s = make_sleeper(&mut w);
            let f = make_floor(&mut w);
            (f, s)
        }
    };

    let awake_before = w.is_body_awake(sleeper).unwrap();
    assert!(!awake_before, "3D start_asleep body must start asleep");

    match action {
        MidAction::None => {}
        MidAction::SnapshotRoundTrip => {
            let mut snap = World3dSnapshot::default();
            w.capture_snapshot(&mut snap);
            let d0 = w.state_digest(DigestMode::ExactInternal).unwrap();
            w.step(DT).unwrap();
            let d1 = w.state_digest(DigestMode::ExactInternal).unwrap();
            let a1 = w.is_body_awake(sleeper).unwrap();
            w.restore_snapshot(&snap).unwrap();
            assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), d0);
            w.step(DT).unwrap();
            assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), d1);
            assert_eq!(w.is_body_awake(sleeper).unwrap(), a1);
            return (awake_before, a1);
        }
        MidAction::ShiftOrigin => {
            w.shift_origin(Vec3::new(128.0, -64.0, 32.0)).unwrap();
        }
        MidAction::TeleportStaticIntoSleeper => {
            w.step(DT).unwrap();
            w.set_body_sleeping(sleeper, true).unwrap();
            w.set_body_transform(floor, Vec3::new(0.0, sleeper_y - 0.5, 0.0), Quat::IDENTITY)
                .unwrap();
        }
        MidAction::AttachOverlappingStatic => {
            w.step(DT).unwrap();
            w.set_body_sleeping(sleeper, true).unwrap();
            let blocker = w
                .create_body(BodyDesc3d::static_at(Vec3::new(0.4, sleeper_y, 0.0)))
                .unwrap();
            w.attach_shape(blocker, ShapeDesc3d::new(box_shape))
                .unwrap();
        }
    }

    w.step(DT).unwrap();
    (awake_before, w.is_body_awake(sleeper).unwrap())
}

#[test]
fn cartesian_static_sleep_lifecycle_matrix_2d_and_3d() {
    let orders = [SetupOrder::StaticFirst, SetupOrder::SleeperFirst];
    let placements = [
        Placement::RestingFlush,
        Placement::Separated,
        Placement::Overlapping,
    ];
    let actions = [
        MidAction::None,
        MidAction::SnapshotRoundTrip,
        MidAction::ShiftOrigin,
        MidAction::TeleportStaticIntoSleeper,
        MidAction::AttachOverlappingStatic,
    ];

    for order in orders {
        for placement in placements {
            for action in actions {
                let r2 = eval_cell_2d(order, placement, action);
                let r3 = eval_cell_3d(order, placement, action);

                if order == SetupOrder::StaticFirst
                    && matches!(placement, Placement::RestingFlush | Placement::Separated)
                    && matches!(
                        action,
                        MidAction::None | MidAction::SnapshotRoundTrip | MidAction::ShiftOrigin
                    )
                {
                    assert!(
                        !r2.1,
                        "2D woke start_asleep body unexpectedly for ({order:?}, {placement:?}, {action:?})"
                    );
                    assert!(
                        !r3.1,
                        "3D woke start_asleep body unexpectedly for ({order:?}, {placement:?}, {action:?})"
                    );
                }

                if matches!(
                    action,
                    MidAction::TeleportStaticIntoSleeper | MidAction::AttachOverlappingStatic
                ) {
                    assert!(
                        r2.1,
                        "2D failed to wake sleeper on ({order:?}, {placement:?}, {action:?})"
                    );
                    assert!(
                        r3.1,
                        "3D failed to wake sleeper on ({order:?}, {placement:?}, {action:?})"
                    );
                }
            }
        }
    }
}

#[test]
fn editing_touching_body_preserves_contact_event_continuity_2d_and_3d() {
    // 3D: teleporting or updating mass of a box resting on a floor must NOT emit [Begin, End].
    let mut w3 = World3d::new();
    let f3 = w3
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    w3.attach_shape(
        f3,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(10.0, 0.5, 10.0)).unwrap(),
        )),
    )
    .unwrap();
    let b3 = w3
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.49, 0.0)))
        .unwrap();
    w3.attach_shape(
        b3,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
    )
    .unwrap();
    w3.step(DT).unwrap();
    assert_eq!(
        w3.events()
            .contacts
            .iter()
            .filter(|e| matches!(e.kind, ContactEventKind::Begin))
            .count(),
        1
    );

    // Slide along the floor via set_body_transform + edit mass properties while still touching.
    w3.set_body_transform(b3, Vec3::new(1.0, 0.49, 0.0), Quat::IDENTITY)
        .unwrap();
    w3.set_body_mass_properties(
        b3,
        2.0,
        Vec3::ZERO,
        SymMat3 {
            xx: 1.0,
            yy: 1.0,
            zz: 1.0,
            xy: 0.0,
            xz: 0.0,
            yz: 0.0,
        },
    )
    .unwrap();
    w3.step(DT).unwrap();
    assert!(
        w3.events()
            .contacts
            .iter()
            .all(|e| !matches!(e.kind, ContactEventKind::Begin | ContactEventKind::End)),
        "3D emitted spurious Begin/End while staying in contact: {:?}",
        w3.events().contacts
    );

    // Lifting off must then emit exactly one End.
    w3.set_body_transform(b3, Vec3::new(1.0, 5.0, 0.0), Quat::IDENTITY)
        .unwrap();
    w3.step(DT).unwrap();
    assert_eq!(
        w3.events()
            .contacts
            .iter()
            .filter(|e| matches!(e.kind, ContactEventKind::End))
            .count(),
        1
    );

    // 2D: disabling then re-enabling between steps while resting on floor must also cancel cleanly.
    let mut w2 = World2d::new();
    let f2 = w2
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w2.attach_shape(
        f2,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap())),
    )
    .unwrap();
    let b2 = w2
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.49)))
        .unwrap();
    w2.attach_shape(
        b2,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
    )
    .unwrap();
    w2.step_default(DT).unwrap();
    assert_eq!(
        w2.events()
            .contacts
            .iter()
            .filter(|e| matches!(e.kind, ContactEventKind::Begin))
            .count(),
        1
    );
    w2.set_body_transform(
        b2,
        Transform2 {
            p: Vec2::new(1.0, 0.49),
            q: Rot2::IDENTITY,
        },
    )
    .unwrap();
    w2.step_default(DT).unwrap();
    assert!(
        w2.events()
            .contacts
            .iter()
            .all(|e| !matches!(e.kind, ContactEventKind::Begin | ContactEventKind::End)),
        "2D emitted spurious Begin/End while staying in contact: {:?}",
        w2.events().contacts
    );
    w2.set_body_transform(
        b2,
        Transform2 {
            p: Vec2::new(1.0, 5.0),
            q: Rot2::IDENTITY,
        },
    )
    .unwrap();
    w2.step_default(DT).unwrap();
    assert_eq!(
        w2.events()
            .contacts
            .iter()
            .filter(|e| matches!(e.kind, ContactEventKind::End))
            .count(),
        1
    );
}
