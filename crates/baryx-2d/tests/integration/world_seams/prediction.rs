use super::*;
use baryx_2d::core::solver_sets::BodyType;
use baryx_2d::foundation::math::Rot2;

fn vec_bits(v: V) -> [u32; 2] {
    [v.x.to_bits(), v.y.to_bits()]
}

fn pose_bits(pose: T) -> [u32; 4] {
    [
        pose.p.x.to_bits(),
        pose.p.y.to_bits(),
        pose.q.cos.to_bits(),
        pose.q.sin.to_bits(),
    ]
}

#[test]
fn dynamic_prediction_matches_substep_gravity_and_offset_center_bits() {
    for (substeps, extra_substeps) in [(1, 0), (3, 0), (4, 0), (3, 2), (4, 3)] {
        let mut w = World2d::try_with_config(
            V::new(1.315, -9.812),
            SolverConfig {
                substeps,
                extra_substeps,
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let mut desc = BodyDesc2d::dynamic_at(V::new(20.1, -17.3));
        desc.rotation = Rot2::from_radians(-0.39);
        desc.gravity_scale = 0.87;
        let id = w.create_body(desc).unwrap();
        let mut shape = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.6).unwrap()));
        let center = V::new(0.37, 0.21);
        shape.local_transform.p = center;
        w.attach_shape(id, shape).unwrap();
        w.set_body_velocity(id, V::new(0.91, 0.31), 1.23).unwrap();

        let dt = 0.5;
        let start = w.body_transform(id).unwrap();
        let point = start.p + V::new(2.1, -1.4);
        let arm = (point - start.p) - start.q.rotate(center);
        let predicted = w.predicted_step_pose(id, dt).unwrap();
        let (linear, angular) = w.try_predicted_step_velocity(id, dt).unwrap();
        let point_velocity = w.try_predicted_velocity_at_point(id, point, dt).unwrap();

        w.step_with_scheduler(dt, &InlineScheduler).unwrap();
        let (actual_linear, actual_angular) = w.body_velocity(id).unwrap();
        assert_eq!(
            pose_bits(predicted),
            pose_bits(w.body_transform(id).unwrap())
        );
        assert_eq!(vec_bits(linear), vec_bits(actual_linear));
        assert_eq!(angular.to_bits(), actual_angular.to_bits());
        let actual_point = actual_linear + V::new(-arm.y, arm.x) * actual_angular;
        assert_eq!(
            vec_bits(point_velocity),
            vec_bits(actual_point.flush_subnormal())
        );
    }
}

#[test]
fn sleeping_dynamic_prediction_matches_stationary_step_bits() {
    let mut w = World2d::try_with_config(-V::Y * 0.03125, SolverConfig::default()).unwrap();
    let id = w.create_body(BodyDesc2d::dynamic_at(V::X)).unwrap();
    w.step_with_scheduler(0.5, &InlineScheduler).unwrap();
    assert_eq!(w.is_body_awake(id), Some(true), "unsupported free fall");
    w.set_body_sleeping(id, true).unwrap();
    assert_eq!(w.is_body_awake(id), Some(false));
    let pose = w.body_transform(id).unwrap();
    let predicted = w.predicted_step_pose(id, 0.5).unwrap();
    let (linear, angular) = w.try_predicted_step_velocity(id, 0.5).unwrap();
    let point_velocity = w.try_predicted_velocity_at_point(id, V::Y, 0.5).unwrap();

    w.step_with_scheduler(0.5, &InlineScheduler).unwrap();
    assert_eq!(w.is_body_awake(id), Some(false));
    assert_eq!(pose_bits(predicted), pose_bits(pose));
    assert_eq!(
        pose_bits(predicted),
        pose_bits(w.body_transform(id).unwrap())
    );
    let (actual_linear, actual_angular) = w.body_velocity(id).unwrap();
    assert_eq!(vec_bits(linear), vec_bits(V::ZERO));
    assert_eq!(vec_bits(linear), vec_bits(actual_linear));
    assert_eq!(angular.to_bits(), 0);
    assert_eq!(angular.to_bits(), actual_angular.to_bits());
    assert_eq!(vec_bits(point_velocity), vec_bits(V::ZERO));
}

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
    w.sync_queries().unwrap();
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
    w.step_with_scheduler(0.25, &InlineScheduler).unwrap();
    assert_eq!(w.body_transform(id), Some(target));
    assert_eq!(w.pending_kinematic_target(id), None);
    assert_eq!(w.body_velocity(id), Some((V::ZERO, 0.)));
    let after = exact(&w);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(exact(&w), pending);
    w.step_with_scheduler(0.25, &InlineScheduler).unwrap();
    assert_eq!(exact(&w), after);
    w.set_body_velocity(id, V::Y, 3.).unwrap();
    let next = w.predicted_step_pose(id, 0.25).unwrap();
    w.step_with_scheduler(0.25, &InlineScheduler).unwrap();
    assert_eq!(w.body_transform(id), Some(next));
}

#[test]
fn predicted_gravity_fixed_rotation_and_invalid_inputs() {
    let mut w = World2d::try_with_config(-V::Y * 8., SolverConfig::default()).unwrap();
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
    w.set_origin(p).unwrap();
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
    w.step_with_scheduler(0.25, &InlineScheduler).unwrap();
    assert_eq!(w.body_transform(id), Some(target));
    assert_eq!(w.pending_kinematic_target(id), None);
}
