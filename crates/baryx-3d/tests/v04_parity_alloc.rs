//! Steady-state zero-allocation gate for Wave 2B (`baryx-3d`) new shapes, `PathConstraint3d`,
//! restitution propagation, combine rules, pull-model stepping, snapshots, and queries.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]

use baryx_3d::core::disjoint::CountingSystem;
use baryx_3d::prelude::*;
use std::sync::Arc;

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

const DT: f32 = 1.0 / 60.0;

#[test]
fn v04_3d_steady_state_zero_alloc_step_pull_snapshot_and_queries() {
    let cfg = SolverConfig {
        enable_restitution_propagation: true,
        restitution_iterations: 6,
        hit_event_speed_threshold: 0.5,
        enable_sleeping: false,
        ..Default::default()
    };
    let mut w = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), cfg).unwrap();

    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut fl_desc = ShapeDesc3d::new(Shape3d::HalfSpace(
        HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
    ));
    fl_desc.friction_combine_rule = CoefficientCombineRule::Average;
    w.attach_shape(floor, fl_desc).unwrap();

    // TaperedCylinder3d resting on floor
    let tc = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-2.0, 0.5, 0.0)))
        .unwrap();
    w.attach_shape(
        tc,
        ShapeDesc3d::new(Shape3d::TaperedCylinder(
            TaperedCylinder3d::try_new(0.5, 0.25, 0.45, 0.02).unwrap(),
        )),
    )
    .unwrap();

    // OffsetCenterOfMassShape3d resting on floor
    let ocom = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0)))
        .unwrap();
    w.attach_shape(
        ocom,
        ShapeDesc3d::new(Shape3d::OffsetCenterOfMass(Arc::new(
            OffsetCenterOfMassShape3d::try_new(
                Arc::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
                Vec3::new(0.0, -0.2, 0.0),
            )
            .unwrap(),
        ))),
    )
    .unwrap();

    // EmptyShape3d virtual pivot
    let emp = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 3.0, 0.0)))
        .unwrap();
    w.attach_shape(
        emp,
        ShapeDesc3d::new(Shape3d::Empty(EmptyShape3d::default())),
    )
    .unwrap();

    // Closed Hermite loop with PathConstraint3d
    let r = 3.0_f32;
    let k = 4.0 * (2.0_f32.sqrt() - 1.0) * r;
    let path = Arc::new(
        PathConstraintPathHermite3d::try_new(
            vec![
                PathHermitePoint3d::new(Vec3::new(r, 0.0, 0.0), Vec3::new(0.0, 0.0, k), Vec3::Y),
                PathHermitePoint3d::new(Vec3::new(0.0, 0.0, r), Vec3::new(-k, 0.0, 0.0), Vec3::Y),
                PathHermitePoint3d::new(Vec3::new(-r, 0.0, 0.0), Vec3::new(0.0, 0.0, -k), Vec3::Y),
                PathHermitePoint3d::new(Vec3::new(0.0, 0.0, -r), Vec3::new(k, 0.0, 0.0), Vec3::Y),
            ],
            true,
        )
        .unwrap(),
    );
    let pid = w.register_path(path).unwrap();
    let cart = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(r, 2.0, 0.0)))
        .unwrap();
    w.attach_shape(
        cart,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.2)).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc3d::path(
        floor,
        cart,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.0, 2.0, 0.0),
            ..Default::default()
        },
        PathConstraint3d::new(pid)
            .with_rotation_mode(PathRotationMode3d::FullyConstrained)
            .with_motor(PathMotor3d::Velocity {
                target_speed: 3.0,
                max_force: 60.0,
            }),
    ))
    .unwrap();

    let mut snap = World3dSnapshot::default();
    // Warm up caches, snapshots, and step session.
    for _ in 0..8 {
        w.step(DT).unwrap();
        w.capture_snapshot(&mut snap);
        w.restore_snapshot(&snap).unwrap();
        let mut s = w.begin_step(DT).unwrap();
        while s.continue_step().unwrap() {}
        s.finish_step().unwrap();
    }

    let before = COUNTER.counts();
    for _ in 0..10 {
        w.capture_snapshot(&mut snap);
        w.step(DT).unwrap();
        w.restore_snapshot(&snap).unwrap();

        let mut s = w.begin_step(DT).unwrap();
        while s.continue_step().unwrap() {}
        s.finish_step().unwrap();

        let hit = w
            .cast_ray(
                Ray3d {
                    origin: Vec3::new(-4.0, 0.5, 0.0),
                    dir: Vec3::X,
                    max_t: 8.0,
                },
                QueryFilter3d::ALL,
            )
            .unwrap();
        assert!(hit.is_some());
        let proj = w
            .project_point(Vec3::new(-2.0, 2.0, 0.0), 5.0, QueryFilter3d::ALL)
            .unwrap();
        assert!(proj.is_some());
    }
    assert_eq!(
        COUNTER.counts(),
        before,
        "steady-state v0.4 3D step / pull-step / snapshot / query allocated unexpectedly"
    );
}
