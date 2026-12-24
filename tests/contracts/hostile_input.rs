//! Box2D `test_invalid_input.c`-inspired hostile input atomic-rejection gauntlet (2D & 3D).

use baryx::d2::{BodyDesc2d, Circle2d, DigestMode, JointDesc2d, Shape2d, ShapeDesc2d, World2d};
use baryx::d3::{
    BodyDesc3d, JointDesc3d, JointDrive3d, JointFrame3d, Shape3d, ShapeDesc3d, Sphere3d, World3d,
};
use baryx::foundation::math::{Quat, Rot2, SymMat3, Transform2, Vec2, Vec3};

#[test]
fn hostile_invalid_inputs_are_atomically_rejected_2d_and_3d() {
    let bads = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

    // 2D hostile gauntlet.
    {
        let mut w = World2d::new();
        let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
        let sh = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
        w.attach_shape(a, ShapeDesc2d::new(sh.clone())).unwrap();
        w.attach_shape(b, ShapeDesc2d::new(sh.clone())).unwrap();
        let dead = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(5.0, 0.0)))
            .unwrap();
        w.destroy_body(dead).unwrap();
        let j = w
            .create_joint(JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO))
            .unwrap();
        let before = w.canonical_digest(DigestMode::ExactInternal).unwrap();

        for bad in bads {
            assert!(w.step_default(bad).is_err());
            assert!(w.shift_origin(Vec2::new(bad, 0.0)).is_err());
            assert!(
                w.create_body(BodyDesc2d::dynamic_at(Vec2::new(bad, 0.0)))
                    .is_err()
            );
            assert!(
                w.set_body_transform(
                    a,
                    Transform2 {
                        p: Vec2::new(bad, 0.0),
                        q: Rot2::IDENTITY,
                    }
                )
                .is_err()
            );
            assert!(w.set_body_velocity(a, Vec2::new(bad, 0.0), 0.0).is_err());
            assert!(w.set_body_velocity(a, Vec2::ZERO, bad).is_err());
            assert!(w.set_body_damping(a, bad, 0.0).is_err());
            assert!(w.set_body_damping(a, 0.0, bad).is_err());
            assert!(w.set_body_gravity_scale(a, bad).is_err());
            assert!(w.set_body_mass_properties(a, bad, Vec2::ZERO, 1.0).is_err());
            assert!(w.apply_force(a, Vec2::new(bad, 0.0)).is_err());
            assert!(w.apply_impulse(a, Vec2::new(bad, 0.0)).is_err());
        }
        assert!(w.step_default(-0.01).is_err());
        assert!(w.set_body_damping(a, -0.1, 0.0).is_err());
        assert!(
            w.set_body_mass_properties(a, -1.0, Vec2::ZERO, 1.0)
                .is_err()
        );
        assert!(w.ignore_body_pair(a, a).is_err());
        assert!(w.ignore_body_pair(a, dead).is_err());
        assert!(w.destroy_body(dead).is_err());
        assert!(w.set_body_sleeping(dead, true).is_err());
        assert!(
            w.create_joint(JointDesc2d::revolute(a, a, Vec2::ZERO, Vec2::ZERO))
                .is_err()
        );
        assert!(
            w.create_joint(JointDesc2d::revolute(a, dead, Vec2::ZERO, Vec2::ZERO))
                .is_err()
        );
        assert!(w.set_joint_limits(j, Some((1.0, -1.0))).is_err());

        let mut bad_static = BodyDesc2d::static_at(Vec2::ZERO);
        bad_static.start_asleep = true;
        assert!(w.create_body(bad_static).is_err());
        let mut bad_nosleep = BodyDesc2d::dynamic_at(Vec2::ZERO);
        bad_nosleep.enable_sleep = false;
        bad_nosleep.start_asleep = true;
        assert!(w.create_body(bad_nosleep).is_err());

        let mut bad_shape = ShapeDesc2d::new(sh);
        bad_shape.restitution = 1.5;
        assert!(w.attach_shape(a, bad_shape).is_err());

        assert_eq!(
            w.canonical_digest(DigestMode::ExactInternal).unwrap(),
            before,
            "2D rejected invalid inputs mutated world state"
        );
    }

    // 3D hostile gauntlet.
    {
        let mut w = World3d::new();
        let a = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::X)).unwrap();
        let sh = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
        w.attach_shape(a, ShapeDesc3d::new(sh.clone())).unwrap();
        w.attach_shape(b, ShapeDesc3d::new(sh.clone())).unwrap();
        let dead = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(5.0, 0.0, 0.0)))
            .unwrap();
        w.destroy_body(dead).unwrap();
        let j = w
            .create_joint(JointDesc3d::revolute(
                a,
                b,
                JointFrame3d::default(),
                None,
                None,
            ))
            .unwrap();
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();

        let unit_inertia = SymMat3 {
            xx: 1.0,
            yy: 1.0,
            zz: 1.0,
            xy: 0.0,
            xz: 0.0,
            yz: 0.0,
        };
        for bad in bads {
            assert!(w.step(bad).is_err());
            assert!(w.shift_origin(Vec3::new(bad, 0.0, 0.0)).is_err());
            assert!(
                w.create_body(BodyDesc3d::dynamic_at(Vec3::new(bad, 0.0, 0.0)))
                    .is_err()
            );
            assert!(
                w.set_body_transform(a, Vec3::new(bad, 0.0, 0.0), Quat::IDENTITY)
                    .is_err()
            );
            assert!(
                w.set_body_velocity(a, Vec3::new(bad, 0.0, 0.0), Vec3::ZERO)
                    .is_err()
            );
            assert!(
                w.set_body_velocity(a, Vec3::ZERO, Vec3::new(0.0, bad, 0.0))
                    .is_err()
            );
            assert!(w.set_body_damping(a, bad, 0.0).is_err());
            assert!(w.set_body_damping(a, 0.0, bad).is_err());
            assert!(w.set_body_gravity_scale(a, bad).is_err());
            assert!(
                w.set_body_mass_properties(a, bad, Vec3::ZERO, unit_inertia)
                    .is_err()
            );
            assert!(w.apply_force(a, Vec3::new(bad, 0.0, 0.0)).is_err());
            assert!(w.apply_impulse(a, Vec3::new(bad, 0.0, 0.0)).is_err());
        }
        assert!(w.step(-0.01).is_err());
        assert!(w.set_body_damping(a, -0.1, 0.0).is_err());
        assert!(
            w.set_body_mass_properties(a, -1.0, Vec3::ZERO, unit_inertia)
                .is_err()
        );
        assert!(w.ignore_body_pair(a, a).is_err());
        assert!(w.ignore_body_pair(a, dead).is_err());
        assert!(w.destroy_body(dead).is_err());
        assert!(w.set_body_sleeping(dead, true).is_err());
        assert!(
            w.create_joint(JointDesc3d::revolute(
                a,
                a,
                JointFrame3d::default(),
                None,
                None
            ))
            .is_err()
        );
        assert!(
            w.create_joint(JointDesc3d::revolute(
                a,
                dead,
                JointFrame3d::default(),
                None,
                None
            ))
            .is_err()
        );
        assert!(
            w.set_joint_drive(
                j,
                Some(JointDrive3d {
                    speed: 0.0,
                    max_effort: -1.0
                })
            )
            .is_err()
        );

        let mut bad_static = BodyDesc3d::static_at(Vec3::ZERO);
        bad_static.start_asleep = true;
        assert!(w.create_body(bad_static).is_err());
        let mut bad_nosleep = BodyDesc3d::dynamic_at(Vec3::ZERO);
        bad_nosleep.enable_sleep = false;
        bad_nosleep.start_asleep = true;
        assert!(w.create_body(bad_nosleep).is_err());

        let mut bad_shape = ShapeDesc3d::new(sh);
        bad_shape.restitution = 1.5;
        assert!(w.attach_shape(a, bad_shape).is_err());

        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            before,
            "3D rejected invalid inputs mutated world state"
        );
    }
}
