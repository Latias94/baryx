use super::*;
fn prepared_car() -> (baryx_3d::World3d, VehicleController3d) {
    let (mut world, mut car) = car_on_decks(&[0.]);
    car.prepare_step(&mut world, 1. / 60., Default::default())
        .unwrap();
    (world, car)
}

fn car_on_decks(offsets: &[f32]) -> (baryx_3d::World3d, VehicleController3d) {
    use baryx_3d::{
        ArticulationJoint, ArticulationTree, Base, BodyDesc3d, Box3d, JointState, LinkBody,
        Shape3d, ShapeDesc3d, Transform3, World3d,
    };
    let mut world = World3d::new();
    let body = LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE);
    let mut tree = ArticulationTree::new(Base::Floating(body), Transform3::IDENTITY).unwrap();
    tree.add_link(
        0,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Fixed,
        JointState::default(),
    )
    .unwrap();
    let shape = || ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.1)).unwrap()));
    let chassis = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.7))
        .unwrap();
    world.attach_shape(chassis, shape()).unwrap();
    let mut wheels = Vec::new();
    for &z in offsets {
        let tree = world.create_articulation(tree.clone()).unwrap();
        for (i, x) in [-1., 1.].into_iter().enumerate() {
            let link = world.articulation_link(tree, i).unwrap();
            let mut road = shape();
            road.local_transform.p = Vec3::new(x, 0., z);
            world.attach_articulation_shape(link, road).unwrap();
            let mut wheel = crate::WheelDesc3d::new(Vec3::new(x, 0., z));
            if z < 0. && i == 1 {
                wheel.probe = crate::WheelProbeMode::SphereCast;
            }
            wheels.push(wheel);
        }
    }
    let car =
        VehicleController3d::register(&mut world, 1, chassis, VehicleDesc3d::new(wheels)).unwrap();
    (world, car)
}

#[test]
fn teleport_discards_paired_articulation_witnesses() {
    let (mut world, mut car) = prepared_car();
    world.step(1. / 60.).unwrap();
    let id = car.constraint_id();
    assert_eq!(
        world
            .user_constraint::<VehicleConstraint<Vec3>>(id)
            .unwrap()
            .pairs
            .len(),
        1
    );
    let mut pose = world.body_transform(car.chassis()).unwrap();
    pose.p.x += 100.;
    assert_eq!(
        car.reconcile_state(
            &mut world,
            pose,
            Vec3::ZERO,
            Vec3::ZERO,
            &[WheelCorrection3d::default(); 2],
            Default::default()
        )
        .unwrap(),
        baryx_3d::ReconcileOutcome::Teleported
    );
    let block = world
        .user_constraint::<VehicleConstraint<Vec3>>(id)
        .unwrap();
    assert!(block.frame.links.iter().all(Option::is_none));
    assert!(block.pairs.is_empty());
}

#[test]
fn quarantining_one_deck_preserves_the_other_decks_wheels_and_pair() {
    check_deck_quarantine(false);
}

#[test]
fn split_step_quarantine_preserves_live_deck_and_exposes_floor() {
    check_deck_quarantine(true);
}

fn check_deck_quarantine(split: bool) {
    let (mut world, mut car) = car_on_decks(&[-1., 1.]);
    let dt = 1. / 60.;
    let mut before = baryx_3d::World3dSnapshot::default();
    world.capture_snapshot(&mut before);
    car.prepare_step(&mut world, dt, Default::default())
        .unwrap();
    let id = car.constraint_id();
    let block = world
        .user_constraint::<VehicleConstraint<Vec3>>(id)
        .unwrap();
    assert_eq!(block.pairs.len(), 2);
    let bad = block.frame.links[0].unwrap().id;
    let healthy = [2, 3].map(|i| block.frame.links[i].unwrap().id);
    let expected = block.pairs[1];
    let owner = block.frame.wheels[0].contact_body.unwrap();
    let mut filtered = block.clone();
    filtered.sync_live_articulation_supports(&healthy);
    assert_eq!(filtered.pairs, [expected]);
    assert!(filtered.frame.wheels[..2].iter().all(|w| !w.grounded));
    assert_eq!(&filtered.frame.wheels[2..4], &block.frame.wheels[2..4]);
    world.restore_snapshot(&before).unwrap();
    if split {
        car.prepare_step(&mut world, dt, Default::default())
            .unwrap();
    }
    world
        .set_articulation_link_external_wrench(
            bad,
            baryx_3d::SpatialVec6 {
                linear: -Vec3::Y * 1e24,
                angular: Vec3::ZERO,
            },
        )
        .unwrap();
    if split {
        world.step(dt).unwrap();
    } else {
        car.step(&mut world, dt, Default::default()).unwrap();
    }
    let events = &world.events().quarantined;
    assert_eq!(events.len(), 1, "{events:?}, failed deck {owner:?}");
    assert_eq!(events[0].body_id, owner);
    if split {
        world.capture_snapshot(&mut before);
        for restored in [false, true] {
            if restored {
                world.restore_snapshot(&before).unwrap();
            }
            for i in 0..4 {
                assert_eq!(car.wheel_state(&world, i).unwrap().grounded, i >= 2);
            }
            let block = world
                .user_constraint::<VehicleConstraint<Vec3>>(id)
                .unwrap();
            assert_eq!(block.pairs, [expected]);
            assert!(block.frame.wheels[..2].iter().all(|w| !w.grounded));
            assert!(block.frame.links[..2].iter().all(Option::is_none));
        }
        car.finish_step(&mut world).unwrap();
    }
    let block = world
        .user_constraint::<VehicleConstraint<Vec3>>(id)
        .unwrap();
    assert_eq!(block.pairs, [expected]);
    assert!(block.frame.wheels[..2].iter().all(|w| !w.grounded));
    assert!(block.frame.links[..2].iter().all(Option::is_none));
    assert!(block.frame.wheels[2..4].iter().all(|w| w.grounded));
    assert_eq!([2, 3].map(|i| block.frame.links[i].unwrap().id), healthy);
    if split {
        use baryx_3d::{BodyDesc3d, Box3d, Shape3d, ShapeDesc3d};
        let floor = world
            .create_body(BodyDesc3d::static_at(Vec3::new(0., -0.1, -1.)))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(2., 0.1, 0.5)).unwrap(),
                )),
            )
            .unwrap();
        car.set_friction_combiner(Some(Arc::new(move |hit: &crate::WheelSurfaceContact| {
            assert_ne!(hit.ground_body, owner);
            (1., 1.)
        })));
        car.prepare_step(&mut world, dt, Default::default())
            .unwrap();
        for i in 0..2 {
            assert_eq!(
                car.wheel_state(&world, i).unwrap().contact_body,
                Some(floor)
            );
        }
    }
}

#[test]
fn tiny_hinge_modes_remain_coupled_in_live_double_precision_only() {
    use baryx_3d::{
        ArticulationJoint, ArticulationTree, Base, BodyDesc3d, Box3d, JointState, LinkBody,
        Shape3d, ShapeDesc3d, Transform3, World3d,
    };
    let mut world = World3d::new();
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let hinge = ArticulationJoint::Revolute {
        axis: Vec3::Z,
        limits: None,
        drive: None,
    };
    let body = LinkBody::from_diagonal(1., Vec3::X * 1e-11, Vec3::ONE);
    tree.add_link(0, Transform3::IDENTITY, body, hinge, JointState::default())
        .unwrap();
    tree.add_link(
        1,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Fixed,
        JointState::default(),
    )
    .unwrap();
    let tree = world.create_articulation(tree).unwrap();
    let shape = || ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.1)).unwrap()));
    let chassis = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.7))
        .unwrap();
    world.attach_shape(chassis, shape()).unwrap();
    let mut wheels = Vec::new();
    for (i, x) in [-1., 1.].into_iter().enumerate() {
        let link = world.articulation_link(tree, i + 1).unwrap();
        let mut road = shape();
        road.local_transform.p = Vec3::X * x;
        world.attach_articulation_shape(link, road).unwrap();
        wheels.push(crate::WheelDesc3d::new(Vec3::X * x));
    }
    let mut car =
        VehicleController3d::register(&mut world, 1, chassis, VehicleDesc3d::new(wheels)).unwrap();
    car.prepare_step(&mut world, 1. / 60., Default::default())
        .unwrap();
    let block = world
        .user_constraint_mut::<VehicleConstraint<Vec3>>(car.constraint_id())
        .unwrap();
    for m in [
        block.frame.links[0].unwrap().inverse,
        block.frame.links[1].unwrap().inverse,
        block.pairs[0].cross,
    ] {
        assert!(m[1][1] > 0. && m[1][1] < 1e-20 && m[5][5] > 0.);
        assert!(m[1][5] * m[1][5] <= m[1][1] * m[5][5] * (1. + 1e-6));
    }
    let codec =
        crate::state::FrameCodec::new(car.core.config, &car.core.desc, block.frame.controls);
    let mut bytes = Vec::new();
    codec.visit(&block.frame, |x| bytes.extend_from_slice(&x.to_le_bytes()));
    let decoded = codec.decode(&bytes).unwrap();
    assert!(decoded.links.iter().all(Option::is_none));
    assert_eq!(decoded.checkpoint(), block.frame.checkpoint());
}

#[test]
fn prepared_checkpoint_rejects_mismatched_ground_owner_atomically() {
    let (mut world, mut car) = prepared_car();
    let original = car.core.frame(&world).unwrap().clone();
    let mut invalid = Frame::from_checkpoint(&original.checkpoint());
    invalid.wheels[0].contact_body = Some(car.chassis());
    assert!(
        car.core
            .prepare_checkpoint(&mut world, invalid, false)
            .is_err()
    );
    assert_eq!(car.core.frame(&world).unwrap(), &original);
    let mut rebuilt = Frame::from_checkpoint(&original.checkpoint());
    rebuilt.setup.chassis.angular.xx = f32::NAN;
    car.core
        .prepare_checkpoint(&mut world, rebuilt, false)
        .unwrap();
    assert_eq!(car.core.frame(&world).unwrap(), &original);
}
