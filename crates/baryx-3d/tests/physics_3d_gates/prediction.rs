use super::*;

#[test]
fn predicted_motion_respects_mobility_locks_and_point_arms() {
    let mut w = world(Vec3::new(4., -8., 1e-22));
    let mut desc = BodyDesc3d::dynamic_at(Vec3::X);
    desc.gravity_scale = 0.5;
    desc.locked_axes = LockedAxes3d(1);
    desc.linear_velocity = Vec3::Y;
    desc.angular_velocity = Vec3::Z * 2.;
    let id = w.create_body(desc).unwrap();
    let ground = floor(&mut w);
    let view = w.sync_queries().unwrap();
    let before = digest(&view);
    assert_eq!(view.body_type(id), Some(BodyType::Dynamic));
    assert_eq!(view.is_body_enabled(id), Some(true));
    assert_eq!(view.body_gravity_scale(id), Some(0.5));
    assert_eq!(view.body_locked_axes(id), Some(LockedAxes3d(1)));
    assert_eq!(
        view.try_predicted_step_velocity(id, 0.5),
        Ok((-Vec3::Y, Vec3::Z * 2.))
    );
    assert_eq!(
        view.try_predicted_velocity_at_point(id, Vec3::X * 2., 0.5),
        Ok(Vec3::Y)
    );
    assert_eq!(
        view.try_predicted_step_velocity(ground, DT),
        Ok((Vec3::ZERO, Vec3::ZERO))
    );
    assert_eq!(
        view.predicted_step_pose(ground, DT).unwrap(),
        view.body_transform(ground).unwrap()
    );
    assert_eq!(
        view.try_predicted_step_velocity(id, 0.),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        view.try_predicted_velocity_at_point(id, Vec3::splat(f32::INFINITY), DT),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(
        view.predicted_step_pose(id, f32::NAN),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(digest(&view), before);
    w.set_body_enabled(id, false).unwrap();
    assert_eq!(w.is_body_enabled(id), Some(false));
    assert_eq!(
        w.try_predicted_velocity_at_point(id, Vec3::Y, DT),
        Ok(Vec3::ZERO)
    );
    w.destroy_body(id).unwrap();
    assert_eq!(w.body_type(id), None);
    assert_eq!(w.is_body_enabled(id), None);
    assert_eq!(
        w.try_predicted_step_velocity(id, DT),
        Err(PhysicsError::InvalidHandle)
    );
}

#[test]
fn predicted_kinematic_pose_uses_finite_rotation_and_projected_batch_target() {
    let mut w = World3d::new();
    let mut desc = BodyDesc3d::kinematic_at(Vec3::Y);
    desc.linear_velocity = Vec3::Z * 2.;
    desc.angular_velocity = Vec3::Y * 2.;
    desc.locked_axes = LockedAxes3d(1 | 8);
    let id = w.create_body(desc).unwrap();
    let pose = w.predicted_step_pose(id, 0.5).unwrap();
    assert_eq!(pose.p, Vec3::Y + Vec3::Z);
    assert!(
        (pose.q.rotate(Vec3::X) - Quat::from_axis_angle(Vec3::Y, 1.).rotate(Vec3::X)).length()
            < 1e-6
    );
    let mut buf = CommandBuffer3d::new(0, 0, 1);
    buf.push(
        id,
        BodyWrite3d::Target(Vec3::splat(2.), Quat::from_axis_angle(Vec3::Z, 0.5)),
    );
    w.apply_batch_ordered(&mut [buf]).unwrap();
    let view = w.sync_queries().unwrap();
    let target = view.pending_kinematic_target(id).unwrap();
    assert_eq!(target.p, Vec3::new(0., 2., 2.));
    assert_eq!(view.predicted_step_pose(id, 0.25), Ok(target));
    let (v, spin) = view.try_predicted_step_velocity(id, 0.25).unwrap();
    assert_eq!(v, Vec3::new(0., 4., 8.));
    assert!((spin - Vec3::Z * 2.).length() < 1e-5);
    assert_eq!(
        view.try_predicted_velocity_at_point(id, Vec3::Y + Vec3::X, 0.25),
        Ok(v + spin.cross(Vec3::X))
    );
    w.step(0.25).unwrap();
    assert_eq!(w.body_transform(id), Some(target));
    assert_eq!(w.pending_kinematic_target(id), None);
}

#[test]
fn failed_transaction_restores_dirty_publication_and_tick() {
    let mut w = World3d::new();
    let (id, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), ball());
    let mut scratch = World3dCoreCheckpoint::default();
    let before = digest(&w);
    assert!(w.query_view().is_err());
    let result = w.try_core_transaction(&mut scratch, |w| {
        w.step(DT)?;
        w.destroy_body(id)?;
        w.sync_queries()?;
        Err::<(), _>(PhysicsError::InvalidParameter)
    });
    assert_eq!(result, Err(PhysicsError::InvalidParameter));
    assert!(w.query_view().is_err());
    assert_eq!(digest(&w), before);
}

#[cfg(feature = "f64-world")]
#[test]
fn predicted_target_keeps_authoritative_position() {
    let mut w = World3dF64::new();
    let p = DVec3::new(1e10, 2., 3.);
    let id = w.create_body(BodyDesc3d::kinematic_at(p)).unwrap();
    let mut scratch = World3dF64CoreCheckpoint::default();
    w.try_core_transaction(&mut scratch, |w| {
        w.set_kinematic_target(id, p.offset(Vec3::X * 0.125), Quat::IDENTITY)
    })
    .unwrap();
    let view = w.sync_queries().unwrap();
    assert_eq!(
        view.predicted_step_pose(id, 0.25).unwrap().p,
        p.offset(Vec3::X * 0.125)
    );
    assert_eq!(
        view.try_predicted_step_velocity(id, 0.25),
        Ok((Vec3::X * 0.5, Vec3::ZERO))
    );
}
