use super::*;
use baryx_2d::core::solver_sets::BodyType;
use baryx_2d::foundation::math::Rot2;

#[test]
fn predicted_targets_survive_replay_and_drive_one_step() {
    let mut w = World2d::new();
    let id = w.create_body(BodyDesc2d::kinematic_at(V::X)).unwrap();
    let before = exact(&w);
    w.set_kinematic_target(id, V::X * 2., Rot2::from_radians(0.5))
        .unwrap();
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let pending = exact(&w);
    assert_ne!(before, pending);
    w.sync_queries();
    let view = w.query_view().unwrap();
    let target = view.pending_kinematic_target(id).unwrap();
    assert_eq!(view.body_type(id), Some(BodyType::Kinematic));
    assert_eq!(view.is_body_enabled(id), Some(true));
    assert_eq!(view.predicted_step_pose(id, 0.25), Ok(target));
    let (v, spin) = view.try_predicted_step_velocity(id, 0.25).unwrap();
    assert_eq!(v, V::X * 4.);
    assert!((spin - 2.).abs() < 1e-5);
    assert_eq!(
        view.try_predicted_velocity_at_point(id, V::X * 2., 0.25),
        Ok(v + V::Y * spin)
    );
    assert_eq!(exact(&w), pending);
    w.step(0.25, &InlineScheduler).unwrap();
    assert_eq!(w.body_transform(id), Some(target));
    assert_eq!(w.pending_kinematic_target(id), None);
    assert_eq!(w.body_velocity(id), Some((V::ZERO, 0.)));
    let after = exact(&w);
    w.restore_snapshot(&snap);
    assert_eq!(exact(&w), pending);
    w.step(0.25, &InlineScheduler).unwrap();
    assert_eq!(exact(&w), after);
    w.set_body_velocity(id, V::Y, 3.).unwrap();
    let next = w.predicted_step_pose(id, 0.25).unwrap();
    w.step(0.25, &InlineScheduler).unwrap();
    assert_eq!(w.body_transform(id), Some(next));
}

#[test]
fn predicted_gravity_fixed_rotation_and_invalid_inputs() {
    let mut w = World2d::with_config(-V::Y * 8., SolverConfig::default());
    let mut d = BodyDesc2d::dynamic_at(V::ZERO);
    d.gravity_scale = 0.5;
    d.linear_velocity = V::X;
    let id = w.create_body(d).unwrap();
    assert_eq!(
        w.try_predicted_step_velocity(id, 0.5),
        Ok((V::X - V::Y * 2., 0.))
    );
    assert_eq!(
        w.set_kinematic_target(id, V::Y, Rot2::IDENTITY),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.predicted_step_pose(id, -1.),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.try_predicted_step_velocity(id, f32::NAN),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(
        w.try_predicted_velocity_at_point(id, V::splat(f32::INFINITY), DT),
        Err(PhysicsError::NonFinite)
    );
    let mut d = BodyDesc2d::kinematic_at(V::ZERO);
    d.fixed_rotation = true;
    let k = w.create_body(d).unwrap();
    w.set_kinematic_target(k, V::Y, Rot2::from_radians(1.))
        .unwrap();
    w.shift_origin(V::X).unwrap();
    assert_eq!(
        w.pending_kinematic_target(k),
        Some(T {
            p: V::Y - V::X,
            q: Rot2::IDENTITY
        })
    );
    w.set_body_transform(k, T::default()).unwrap();
    assert_eq!(w.pending_kinematic_target(k), None);
    w.set_kinematic_target(k, V::Y, Rot2::IDENTITY).unwrap();
    w.destroy_body(k).unwrap();
    let ground = w.create_body(BodyDesc2d::static_at(V::ZERO)).unwrap();
    assert_eq!(w.try_predicted_step_velocity(ground, DT), Ok((V::ZERO, 0.)));
    assert_eq!(w.pending_kinematic_target(k), None);
    assert_eq!(w.body_type(k), None);
    assert_eq!(w.is_body_enabled(k), None);
    assert_eq!(
        w.try_predicted_step_velocity(k, DT),
        Err(PhysicsError::InvalidHandle)
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn predicted_hybrid_target_survives_origin_shift() {
    use baryx_2d::foundation::math::DVec2;
    let p = DVec2::new(1e10, 2.);
    let mut w = World2dF64::new();
    let id = w
        .create_body_f64(p, BodyDesc2d::kinematic_at(V::ZERO))
        .unwrap();
    let end = p.offset(V::X * 0.125);
    w.set_kinematic_target(id, end, Rot2::from_radians(0.25))
        .unwrap();
    w.shift_origin(p).unwrap();
    let view = w.query_view().unwrap();
    assert_eq!(view.body_type(id), Some(BodyType::Kinematic));
    assert_eq!(view.is_body_enabled(id), Some(true));
    assert_eq!(
        view.try_predicted_step_velocity(id, 0.25).unwrap().0,
        V::X * 0.5
    );
    assert_eq!(
        view.try_predicted_velocity_at_point(id, p, 0.25),
        Ok(V::X * 0.5)
    );
    let target = view.pending_kinematic_target(id).unwrap();
    assert_eq!(target.p, end);
    assert_eq!(view.predicted_step_pose(id, 0.25), Ok(target));
    w.step(0.25, &InlineScheduler).unwrap();
    assert_eq!(w.body_transform(id), Some(target));
    assert_eq!(w.pending_kinematic_target(id), None);
}
