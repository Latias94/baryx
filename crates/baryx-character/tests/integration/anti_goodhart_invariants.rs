//! Independent physical oracles shared by both dimension adapters.
// Compile the same physical oracles against the independent 2D and 3D adapters.
#![allow(clippy::duplicate_mod)]

#[cfg(feature = "2d")]
#[path = "anti_goodhart"]
mod d2 {
    use baryx_2d::{
        BodyDesc2d as Body, BodyId, CommandBuffer2d as Commands, InlineScheduler,
        ShapeDesc2d as Fixture, World2d as W,
        foundation::math::{Rot2 as Q, Vec2 as V},
        geom::{Box2d, Capsule2d, Circle2d, Shape2d as Shape},
    };
    #[cfg(feature = "f64-world")]
    use baryx_2d::{World2dF64 as W64, foundation::math::DVec2 as P64};
    use baryx_character::{
        CharacterSettings2d as Settings, CharacterVirtual2d as Player, GroundState2d as Ground,
    };
    fn v(x: f32, y: f32, _z: f32) -> V {
        V::new(x, y)
    }
    fn tilt(a: f32) -> Q {
        Q::from_radians(a)
    }
    fn yaw() -> f32 {
        1.
    }
    fn spin(a: f32) -> f32 {
        a
    }
    fn cube(h: V) -> Shape {
        Shape::Box(Box2d::try_new(h).unwrap())
    }
    fn ball(center: V) -> Shape {
        Shape::Circle(Circle2d {
            center,
            radius: 0.3,
        })
    }
    fn capsule(s: f32) -> Shape {
        Shape::Capsule(Capsule2d::try_vertical(0.5 * s, 0.3 * s).unwrap())
    }
    fn volume(h: V) -> f32 {
        4. * h.x * h.y
    }
    fn sync(w: &mut W) {
        w.sync_queries().unwrap();
    }
    fn advance(w: &mut W, dt: f32) {
        w.step_with_scheduler(dt, &InlineScheduler).unwrap();
    }
    fn apply(w: &mut W, cmds: &mut Commands) {
        w.apply_batch_ordered(std::slice::from_mut(cmds)).unwrap();
    }
    fn frame() -> Q {
        tilt(1.13)
    }
    type Angular = f32;
    #[path = "enclosure.rs"]
    mod enclosure;
    #[path = "shared.rs"]
    mod shared;
    use shared::*;

    #[test]
    fn dynamic_deck_tracks_rotation_about_an_offset_center() {
        let mut w = W::new();
        w.set_gravity(V::ZERO).unwrap();
        let body = w.create_body(Body::dynamic_at(V::ZERO)).unwrap();
        let mut f = Fixture::new(cube(v(5., 0.25, 0.)));
        f.local_transform.p = V::X * 0.75;
        w.attach_shape(body, f).unwrap();
        w.set_body_damping(body, 0., 0.).unwrap();
        let center = V::X * 0.75;
        let arm = v(2.5, 1.07, 0.);
        let mut ch = Player::new(
            Settings {
                follow_platform_rotation: true,
                ..Settings::default()
            },
            center + arm,
        )
        .unwrap();
        // Alternate directions before the deck reaches the slope limit.
        let mut angle = 0.;
        for k in 0..180 {
            let omega = if (k / 12) & 1 == 0 { 3. } else { -3. };
            w.set_body_velocity(body, V::ZERO, omega).unwrap();
            tick(&mut w, &mut ch, DT, V::ZERO, V::ZERO);
            angle += omega * DT;

            assert!(
                (ch.position() - center - tilt(angle).rotate(arm)).length() < 0.01,
                "tick {k} {:?}",
                ch.position()
            );
            assert!(
                (ch.rotation().rotate(V::X) - tilt(angle).rotate(V::X)).length() < 0.01999,
                "{k} {angle} {:?} {:?} {:?}",
                ch.rotation(),
                ch.position(),
                ch.ground_contact()
            );
        }
    }
    #[test]
    fn zero_up_round_trip_retains_stair_and_snap_distances() {
        let mut w = W::new();
        solid(&mut w, -V::Y * 0.25, Q::IDENTITY, v(4., 0.25, 0.));
        solid(&mut w, v(1., 0.1, 0.), Q::IDENTITY, v(1., 0.1, 0.));
        sync(&mut w);
        let q = w.query_view().unwrap();
        let mut ch = Player::new(Settings::default(), v(-0.5, 1., 0.)).unwrap();
        ch.set_up(V::ZERO).unwrap();
        ch.set_up(V::Y).unwrap();
        assert!(ch.stick_to_floor(&q).unwrap());
        assert!(ch.walk_stairs(V::X * 0.65, &q).unwrap());
        assert!((ch.position().y - 1.02).abs() < 0.005);
        assert_eq!(
            ch.update_ground_velocity_for_step(&q, 1e-20),
            Err(baryx_2d::PhysicsError::InvalidParameter)
        );
    }
}
#[cfg(feature = "3d")]
#[path = "anti_goodhart"]
mod d3 {
    use baryx_3d::{
        BodyDesc3d as Body, BodyId, Box3d, Capsule3d, CommandBuffer3d as Commands, Quat as Q,
        Shape3d as Shape, ShapeDesc3d as Fixture, Sphere3d, Vec3 as V, World3d as W,
    };
    #[cfg(feature = "f64-world")]
    use baryx_3d::{DVec3 as P64, World3dF64 as W64};
    use baryx_character::{
        CharacterSettings3d as Settings, CharacterVirtual3d as Player, GroundState3d as Ground,
    };
    fn v(x: f32, y: f32, z: f32) -> V {
        V::new(x, y, z)
    }
    fn tilt(a: f32) -> Q {
        Q::from_axis_angle(V::Z, a)
    }
    fn yaw() -> V {
        V::Y
    }
    fn spin(a: f32) -> V {
        V::Z * a
    }
    fn cube(h: V) -> Shape {
        Shape::Box(Box3d::try_new(h).unwrap())
    }
    fn ball(center: V) -> Shape {
        Shape::Sphere(Sphere3d {
            center,
            radius: 0.3,
        })
    }
    fn capsule(s: f32) -> Shape {
        Shape::Capsule(Capsule3d::try_vertical(0.5 * s, 0.3 * s).unwrap())
    }
    fn volume(h: V) -> f32 {
        8. * h.x * h.y * h.z
    }
    fn sync(w: &mut W) {
        w.sync_queries().unwrap();
    }
    fn advance(w: &mut W, dt: f32) {
        w.step(dt).unwrap();
    }
    fn apply(w: &mut W, cmds: &mut Commands) {
        w.apply_batch_ordered(std::slice::from_mut(cmds)).unwrap();
    }
    fn frame() -> Q {
        Q::from_axis_angle(v(0.37, 0.81, -0.45).normalize_or_zero(), 1.13)
    }
    #[test]
    fn tetrahedral_pistons_crush_once_and_release() {
        let rotations = [
            v(1., 1., 1.),
            v(1., -1., -1.),
            v(-1., 1., -1.),
            v(-1., -1., 1.),
        ]
        .map(|n| {
            let n = n.normalize_or_zero();
            Q::from_axis_angle(
                V::Y.cross(n).normalize_or_zero(),
                baryx_3d::foundation::math::acos(n.y),
            )
        });
        enclosure::check_pistons(&rotations);
    }
    type Angular = V;
    #[path = "enclosure.rs"]
    mod enclosure;
    #[path = "shared.rs"]
    mod shared;
    use shared::*;
    #[test]
    fn rejected_trim_cannot_exclude_the_floor_on_the_same_body() {
        use baryx_character::{CharacterContact3d, CharacterContactListener};
        struct OnlyFloor(baryx_3d::ShapeId);
        impl CharacterContactListener<V> for OnlyFloor {
            fn validate(&mut self, c: &CharacterContact3d) -> bool {
                c.shape == self.0
            }
        }
        let mut w = W::new();
        let id = w.create_body(Body::static_at(V::ZERO)).unwrap();
        for y in [0.15, 0.09, 0.03] {
            let mut f = Fixture::new(cube(v(2., 0.01, 2.)));
            f.local_transform.p = V::Y * y;
            w.attach_shape(id, f).unwrap();
        }
        let mut f = Fixture::new(cube(v(2., 0.25, 2.)));
        f.local_transform.p = -V::Y * 0.25;
        let floor = w.attach_shape(id, f).unwrap();
        sync(&mut w);
        let half = v(0.35, 0.85, 0.35);
        for shape in [
            cube(half),
            Shape::Cylinder(baryx_3d::Cylinder3d::try_new(0.85, 0.35).unwrap()),
            Shape::ConvexHull(std::sync::Arc::new(
                baryx_geom3d::ConvexHull3d::from_box(half).unwrap(),
            )),
        ] {
            let mut ch = Player::new(Settings::new(shape), V::Y * 1.1).unwrap();
            assert!(
                ch.stick_to_floor_with(&w.query_view().unwrap(), &[], &mut OnlyFloor(floor))
                    .unwrap()
            );
            assert_eq!(ch.ground_shape(), Some(floor));
            assert!((ch.position().y - 0.87).abs() < 0.002);
        }
    }

    #[test]
    fn motorized_turntable_tracks_phase_and_radius() {
        let mut w = W::new();
        w.set_gravity(V::ZERO).unwrap();
        let body = w.create_body(Body::dynamic_at(V::ZERO)).unwrap();
        w.attach_shape(body, Fixture::new(cube(v(6., 0.25, 6.))))
            .unwrap();
        w.set_body_damping(body, 0., 0.).unwrap();
        let mut ch = Player::new(Settings::default(), v(2.5, 1.07, 0.)).unwrap();
        for k in 1..=180 {
            w.set_body_velocity(body, V::ZERO, V::Y * 3.).unwrap();
            tick(&mut w, &mut ch, DT, V::ZERO, V::ZERO);
            let p = ch.position();
            let radius = v(p.x, 0., p.z).length();
            let expected = Q::from_axis_angle(V::Y, k as f32 * DT * 3.).rotate(V::X);
            assert!((radius - 2.5).abs() < 0.01, "tick {k} {radius}");
            assert!(
                (ch.rotation().rotate(V::X) - expected).length() < 0.01999,
                "tick {k}"
            );
            assert!((v(p.x, 0., p.z) - expected * 2.5).length() < 0.01);
        }
    }
    #[test]
    fn wall_cannot_redirect_motion_up_a_steep_slope() {
        let mut w = W::new();
        let q = tilt(55_f32.to_radians());
        let n = q.rotate(V::Y);
        solid(&mut w, -n * 0.25, q, v(8., 0.25, 8.));
        let wall = Q::from_axis_angle(V::Y, 60_f32.to_radians());
        solid(&mut w, -wall.rotate(V::X) * 0.57, wall, v(0.25, 6., 6.));
        let start = V::Y * (0.5 + 0.32 / n.y);
        let mut ch = Player::new(Settings::default(), start).unwrap();
        for k in 0..30 {
            tick(&mut w, &mut ch, DT, V::Z * 4., V::ZERO);
            assert!(
                ch.position().y - start.y <= 0.002,
                "{k} {:?}",
                ch.position()
            );
        }
    }
}
