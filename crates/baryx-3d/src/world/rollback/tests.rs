use super::*;

#[test]
fn failed_core_transaction_restores_material_combiners() {
    let mut w = World3d::new();
    w.set_friction_combiner(Some(|a, _, b, _| a + b)).unwrap();
    let result = w.try_core_transaction(&mut World3dCoreCheckpoint::default(), |w| {
        w.set_friction_combiner(None)?;
        w.set_restitution_combiner(Some(|a, _, _, _| a))?;
        Err::<(), _>(BAD)
    });
    assert_eq!(result, Err(BAD));
    assert_eq!(w.friction_combiner().unwrap()(1., 0, 2., 0), 3.);
    assert!(w.restitution_combiner().is_none());
}
#[test]
fn static_checkpoint_is_shared_and_atomic() {
    let mut w = World3d::new();
    for _ in 0..2048 {
        w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    }
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut scratch = World3dCoreCheckpoint::default();
    let mut shared = false;
    let result = w.try_core_transaction(&mut scratch, |w| {
        shared = Arc::strong_count(&w.s.cold.static_set) > 1;
        w.create_body(BodyDesc3d::static_at(Vec3::Y))?;
        Err::<(), _>(BAD)
    });
    assert_eq!(result, Err(BAD));
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    assert!(shared);
}
#[test]
fn moved_static_drops_pair() {
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    for id in [a, b] {
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    w.sync_queries().unwrap();
    assert_eq!(w.broad.table.len(), 1);
    let mut near = World3dSnapshot::default();
    w.capture_snapshot(&mut near);
    w.sync_body_transform(a, Vec3::X * 100., Quat::IDENTITY, false)
        .unwrap();
    w.sync_queries().unwrap();
    assert_eq!(w.broad.table.len(), 0);
    let mut far = World3dSnapshot::default();
    w.capture_snapshot(&mut far);
    for _ in 0..32 {
        for (snapshot, n) in [(&near, 1), (&far, 0)] {
            w.restore_snapshot(snapshot).unwrap();
            assert_eq!(w.broad.table.len(), n);
            assert_eq!(w.broad.keys.len(), n);
        }
    }
}
#[test]
fn failed_core_restore_does_not_republish_the_old_epoch() {
    let mut w = World3d::new();
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let ball = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    let shape = w.attach_shape(id, ShapeDesc3d::new(ball)).unwrap();
    let epoch = w.sync_queries().unwrap().epoch;
    let mut scratch = World3dCoreCheckpoint::default();
    let result = w.try_core_transaction(&mut scratch, |world| {
        world.dirty = true;
        world.sync_queries()?;
        world.proxies_by_shape[shape.index as usize] = None;
        Err::<(), _>(PhysicsError::NonFinite)
    });

    assert_eq!(result, Err(PhysicsError::InvalidHandle));
    assert_ne!(w.epoch, epoch);
    assert!(w.query_view().is_err());
}

#[test]
fn completed_checkpoints_leave_all_directories_writable_without_spares() {
    let mut w = World3d::new();
    w.reserve_rollback_capacity(8, 8, 8, 1).unwrap();
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let mut scratch = World3dCoreCheckpoint::default();
    for result in [Ok(()), Err(BAD)] {
        assert_eq!(
            w.try_core_transaction(&mut scratch, |w| {
                w.set_body_locked_axes(id, LockedAxes3d(if result.is_ok() { 1 } else { 2 }))?;
                w.s.users.try_get_mut_pooled(0, &mut w.pools.cow.user)?;
                w.s.shapes.try_get_mut_pooled(0, &mut w.pools.cow.shape)?;
                result
            }),
            result
        );
        let s = &mut w.s;
        assert!(Arc::get_mut(&mut s.ids).is_some());
        assert!(Arc::get_mut(&mut s.cold.static_set).is_some());
        assert!(Arc::get_mut(&mut s.cold.disabled_set).is_some());
        assert!(Arc::get_mut(&mut s.chunks).is_some());
        assert_eq!(Arc::strong_count(s.sets.sleeping_directory()), 1);
        assert!(
            s.slots
                .try_get_mut_pooled(0, &mut CowPagePool::default())
                .unwrap()
                .is_some()
        );
        assert!(
            s.users
                .try_get_mut_pooled(0, &mut CowPagePool::default())
                .unwrap()
                .is_some()
        );
        assert!(
            s.shapes
                .try_get_mut_pooled(0, &mut CowPagePool::default())
                .unwrap()
                .is_some()
        );
    }
}
