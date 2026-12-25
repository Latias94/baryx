use super::*;

fn vec_bits(v: Vec3) -> [u32; 3] {
    [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]
}

fn pose_bits(pose: BodyPose3d) -> ([u32; 3], [u32; 4]) {
    let q = pose.q;
    (
        vec_bits(pose.p),
        [q.x.to_bits(), q.y.to_bits(), q.z.to_bits(), q.w.to_bits()],
    )
}

fn compare_unconstrained_step(w: &mut World3d, id: BodyId, dt: f32, local_center: Vec3) {
    let start = w.body_transform(id).unwrap();
    let center = (start.p + start.q.rotate(local_center)).flush_subnormal();
    let point = start.p + Vec3::new(2.1, -1.4, 0.15);
    let pose = w.predicted_step_pose(id, dt).unwrap();
    let (linear, angular) = w.try_predicted_step_velocity(id, dt).unwrap();
    let point_velocity = w.try_predicted_velocity_at_point(id, point, dt).unwrap();

    w.step(dt).unwrap();
    let (actual_linear, actual_angular) = w.body_velocity(id).unwrap();
    assert_eq!(pose_bits(pose), pose_bits(w.body_transform(id).unwrap()));
    assert_eq!(vec_bits(linear), vec_bits(actual_linear));
    assert_eq!(vec_bits(angular), vec_bits(actual_angular));
    let actual_point = actual_linear + actual_angular.cross(point - center);
    assert_eq!(
        vec_bits(point_velocity),
        vec_bits(actual_point.flush_subnormal())
    );
}

#[test]
fn dynamic_prediction_matches_substep_gravity_bits() {
    let mut w = world(Vec3::new(1.315, -9.812, 0.93));
    assert_eq!(w.config().substeps, 4);
    let mut desc = BodyDesc3d::dynamic_at(Vec3::new(20.1, -17.3, 1.2));
    desc.gravity_scale = 0.87;
    desc.locked_axes = LockedAxes3d(1);
    desc.linear_velocity = Vec3::new(0.91, 0.31, 0.73);
    let (id, _) = add(&mut w, desc, ball());

    compare_unconstrained_step(&mut w, id, 0.5, Vec3::ZERO);
}

#[test]
fn high_spin_prediction_matches_gyroscopic_step_bits() {
    for (world_extra, body_extra) in [(0, 0), (1, 0), (1, 3)] {
        let mut w = world(Vec3::new(1.315, -9.812, 0.93));
        w.set_config(SolverConfig {
            extra_substeps: world_extra,
            ..*w.config()
        })
        .unwrap();
        let mut desc = BodyDesc3d::dynamic_at(Vec3::new(20.1, -17.3, 1.2));
        desc.rotation = Quat::from_axis_angle(Vec3::Y, -0.39);
        desc.gravity_scale = 0.87;
        desc.extra_substeps = body_extra;
        desc.linear_velocity = Vec3::new(0.91, 0.31, 0.73);
        desc.angular_velocity = Vec3::new(6., 8., 0.);
        let mut shape = cube(Vec3::new(0.5, 1.3, 0.7));
        let center = Vec3::new(0.375, 0.25, -0.125);
        shape.local_transform.p = center;
        let (id, _) = add(&mut w, desc, shape);

        compare_unconstrained_step(&mut w, id, 1., center);
        assert_ne!(
            vec_bits(w.body_velocity(id).unwrap().1),
            vec_bits(desc.angular_velocity)
        );
    }
}

#[test]
fn velocity_driven_kinematic_prediction_matches_odd_substep_bits() {
    for (substeps, extra_substeps) in [(3, 0), (5, 0), (3, 4)] {
        let mut w = world(Vec3::Y * -9.812);
        w.set_config(SolverConfig {
            substeps,
            ..*w.config()
        })
        .unwrap();
        let mut desc = BodyDesc3d::kinematic_at(Vec3::new(20.1, -17.3, 1.2));
        desc.rotation = Quat::from_axis_angle(Vec3::Y, -0.39);
        desc.extra_substeps = extra_substeps;
        desc.linear_velocity = Vec3::new(0.91, 0.31, 0.73);
        desc.angular_velocity = Vec3::new(0.42, 1.23, 1.7);
        let (id, _) = add(&mut w, desc, ball());

        compare_unconstrained_step(&mut w, id, 0.5, Vec3::ZERO);
    }
}

#[test]
fn sleeping_dynamic_prediction_matches_stationary_step_bits() {
    let mut w = World3d::try_with_config(-Vec3::Y * 0.03125, SolverConfig::default()).unwrap();
    let (id, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X), ball());
    w.step(0.5).unwrap();
    // A slow free fall no longer parks the body automatically.
    assert_eq!(w.is_body_awake(id), Some(true));
    w.set_body_sleeping(id, true).unwrap();
    assert_eq!(w.is_body_awake(id), Some(false));
    let before = w.body_transform(id).unwrap();
    let (linear, angular) = w.try_predicted_step_velocity(id, 0.5).unwrap();
    assert_eq!(vec_bits(linear), vec_bits(Vec3::ZERO));
    assert_eq!(vec_bits(angular), vec_bits(Vec3::ZERO));
    assert_eq!(
        pose_bits(w.predicted_step_pose(id, 0.5).unwrap()),
        pose_bits(before)
    );

    compare_unconstrained_step(&mut w, id, 0.5, Vec3::ZERO);
    assert_eq!(w.is_body_awake(id), Some(false));
}

#[test]
fn predicted_motion_respects_mobility_locks_and_point_arms() {
    let mut w = world(Vec3::new(4., -8., 1e-22));
    let mut desc = BodyDesc3d::dynamic_at(Vec3::X);
    desc.gravity_scale = 0.5;
    desc.locked_axes = LockedAxes3d(1);
    desc.linear_velocity = Vec3::Y;
    desc.angular_velocity = Vec3::Z * 2.;
    let (id, _) = add(&mut w, desc, ball());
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

#[test]
fn fast_spinning_rod_samples_world_inertia_at_each_substep() {
    // Four independently prepared one-step worlds sample the tensor at the
    // same poses. The split run also re-normalizes the published orientation.
    for locks in [0, 8, 16] {
        let make = |substeps| {
            let mut w = world(Vec3::ZERO);
            w.set_config(SolverConfig {
                substeps,
                ..*w.config()
            })
            .unwrap();
            let mut desc = BodyDesc3d::dynamic_at(Vec3::ZERO);
            desc.locked_axes = LockedAxes3d(locks);
            desc.rotation = Quat::from_axis_angle(Vec3::Y, 0.47);
            desc.angular_velocity = Vec3::Z * 51.;
            let id = add(&mut w, desc, cube(Vec3::new(1.1, 0.12, 0.18))).0;
            (w, id)
        };
        let (mut w, id) = make(4);
        let (mut reference, other) = make(1);
        let torque = Vec3::new(0.8, 1.2, -0.3);
        let point = Vec3::new(0.31, -0.45, 1.4);
        w.apply_torque(id, torque).unwrap();
        let predicted = w.try_free_velocity_at_point(id, point, DT).unwrap();
        w.step(DT).unwrap();
        let (v, spin) = w.body_velocity(id).unwrap();
        assert_eq!(vec_bits(predicted), vec_bits(v + spin.cross(point)));
        for _ in 0..4 {
            reference.apply_torque(other, torque).unwrap();
            reference.step(DT * 0.25).unwrap();
        }
        let expected = reference.body_velocity(other).unwrap().1;
        assert!(
            (spin - expected).length() < 0.002,
            "{locks}: {spin:?} vs {expected:?}"
        );
        if locks == 8 {
            assert_eq!(spin.x, 0.);
        }
        if locks == 16 {
            assert_eq!(spin.y, 0.);
        }
    }
}
