//! Boundary regressions for fixture ingestion and committed sweeps.
use super::*;
use baryx_geom2d::{Box2d, Circle2d, MutableCompoundShape2d, ScaledShape2d};

fn disk(radius: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(radius).unwrap()))
}

fn eccentric<P: WorldPos2>(sensor: bool, scaled: bool, compound: bool) {
    let mut w = World2dCore::<P>::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let pos = |x: f32, y: f32| P::from_dvec2(DVec2::from(Vec2::new(x, y)));
    let fixed = w
        .create_body(BodyDesc2d::static_at(pos(0.191_067_3, 0.05910404)))
        .unwrap();
    let mut target = disk(0.01);
    target.is_sensor = sensor;
    w.attach_shape(fixed, target).unwrap();
    let id = w
        .create_body(BodyDesc2d::dynamic_at(pos(-4194304., 0.)))
        .unwrap();
    let scale = if scaled { 2. } else { 1. };
    let core =
        Shape2d::Circle(Circle2d::try_new_at(Vec2::X * (0.2 / scale), 0.01 / scale).unwrap());
    let mut d = ShapeDesc2d::new(if scaled {
        Shape2d::Scaled(
            ScaledShape2d::try_new(core, Vec2::splat(scale))
                .unwrap()
                .into(),
        )
    } else {
        core
    });
    d.local_transform.p = Vec2::X * 4194304.;
    if compound {
        let h = w
            .attach_mutable_compound(id, &MutableCompoundShape2d::new())
            .unwrap();
        w.add_compound_child(h, d).unwrap();
    } else {
        w.attach_shape(id, d).unwrap();
    }
    assert!(w.bodies[id.index as usize].sweep_extent >= 0.2);
    w.set_body_velocity(id, Vec2::ZERO, 36.).unwrap();
    w.step(1. / 60.).unwrap();
    assert!(w.events.quarantined.is_empty());
    if sensor {
        assert!(w.events.sensors.iter().map(|e| e.entered).eq([true, false]));
    } else {
        assert!(w.final_solid_time[id.index as usize] < 1.);
        assert!(w.body_velocity(id).unwrap().1 < 36.);
    }
}
#[test]
fn large_fixture_offset_preserves_eccentric_circle_sweep() {
    for sensor in [false, true] {
        for scaled in [false, true] {
            for compound in [false, true] {
                eccentric::<Vec2>(sensor, scaled, compound);
                #[cfg(feature = "f64-world")]
                eccentric::<DVec2>(sensor, scaled, compound);
            }
        }
    }
}

#[test]
fn slow_sensor_graze_is_independent_of_unrelated_solids() {
    struct Sensor;
    impl PhysicsHooks2d for Sensor {
        fn modify_solver_contacts(&self, _: ContactContext2d, out: &mut SolverContact2d) {
            out.mode = ContactResponseMode::Sensor;
        }
    }
    for hooked in [false, true] {
        for fast in [false, true] {
            let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
            let fixed = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
            let mut target = disk(0.01);
            target.is_sensor = !hooked;
            target.enable_contact_hooks = hooked;
            let a = w.attach_shape(fixed, target).unwrap();
            let id = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(-0.009, 0.0595)))
                .unwrap();
            let b = w.attach_shape(id, disk(0.05)).unwrap();
            w.set_body_velocity(id, Vec2::new(1.08, 0.), 36.).unwrap();
            if fast {
                let i = w
                    .create_body(BodyDesc2d::dynamic_at(Vec2::splat(50.)))
                    .unwrap();
                w.attach_shape(i, disk(0.05)).unwrap();
                w.set_body_velocity(i, Vec2::X * 60., 0.).unwrap();
            }
            if hooked {
                w.step_with_hooks(1. / 60., &baryx_core::scheduler::InlineScheduler, &Sensor)
                    .unwrap();
            } else {
                w.step(1. / 60.).unwrap();
            }
            assert!(
                w.events
                    .sensors
                    .iter()
                    .map(|e| (e.sensor_shape, e.visitor_shape, e.entered))
                    .eq([(a, b, true), (a, b, false)]),
                "hooked={hooked}, fast={fast}: {:?}",
                w.events.sensors
            );
        }
    }
}

#[test]
fn inactive_polygon_slots_do_not_reach_v1() {
    let encode = |dirty: bool, scaled: bool| {
        let mut w = World2d::new();
        let id = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let mut p = Box2d::try_new(Vec2::splat(0.5)).unwrap().to_polygon();
        if dirty {
            p.vertices[4] = Vec2::splat(f32::NAN);
            p.normals[7] = Vec2::splat(13.);
        }
        let raw = Shape2d::Polygon(p);
        let shape = if scaled {
            Shape2d::Scaled(
                ScaledShape2d::from_baked(raw, Vec2::splat(2.))
                    .unwrap()
                    .into(),
            )
        } else {
            raw
        };
        let sid = w.attach_shape(id, disk(1.)).unwrap();
        w.replace_shape(sid, shape).unwrap();
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut restored = World2d::new();
        restored.decode_binary_state(&bytes).unwrap();
        let mut again = Vec::new();
        restored.encode_binary_state(&mut again).unwrap();
        assert_eq!(bytes, again);
        bytes
    };
    for scaled in [false, true] {
        assert_eq!(encode(true, scaled), encode(false, scaled));
    }
}

#[test]
fn constrained_zero_response_preserves_initial_sleep() {
    let mut w = World2d::new();
    let id = w
        .create_body(BodyDesc2d {
            start_asleep: true,
            locked_axes: crate::LockedAxes2d::LOCK_LIN_X | crate::LockedAxes2d::LOCK_ROT,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    w.attach_shape(id, disk(0.5)).unwrap();
    for v in [Vec2::ZERO, Vec2::X] {
        w.apply_impulse(id, v).unwrap();
        w.apply_force(id, v).unwrap();
        w.apply_impulse_at_point(id, v, Vec2::Y).unwrap();
        w.apply_force_at_point(id, v, Vec2::Y).unwrap();
        w.set_body_velocity(id, v, 1.).unwrap();
        w.apply_torque(id, 1.).unwrap();
        w.apply_angular_impulse(id, 1.).unwrap();
        assert_eq!(w.is_body_awake(id), Some(false));
    }
    w.apply_impulse(id, Vec2::Y).unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
}
