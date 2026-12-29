macro_rules! contact_refresh_tests {
    () => {
        use crate::{CharacterContact, CharacterContactListener, DefaultContactListener};
        use alloc::vec::Vec;
        use baryx_foundation::error::PhysicsError;

        fn player(position: V) -> Player {
            Player::new(Settings::new(ball()), position).unwrap()
        }

        struct SetSpeed(f32);

        impl CharacterContactListener<V> for SetSpeed {
            fn on_adjust_body_velocity(
                &mut self,
                _: &CharacterContact<V>,
                linear: &mut V,
                _: &mut <V as crate::CharacterAngular>::Angular,
            ) {
                linear.x = self.0;
            }
        }

        #[test]
        fn failed_contact_refresh_preserves_peer_support_and_rollback() {
            let mut world = World::new();
            let query = world.sync_queries().unwrap();
            let floor = player(V::ZERO);
            let mut peers = [floor.as_peer(1), floor.as_peer(2)];
            peers[1].linear_velocity = V::X * 2.;
            let mut actor = player(V::Y * 0.64);
            actor
                .refresh_contacts_with(&query, &peers, &mut DefaultContactListener)
                .unwrap();
            assert_eq!(actor.ground_velocity(), V::X);
            let contacts = actor.active_contacts().to_vec();
            assert_eq!(contacts.len(), 2);
            let mut before = Vec::new();
            actor.capture_state(&mut before);

            // NaN fails during gathering. Two finite maximum speeds overflow during averaging.
            for speed in [f32::NAN, f32::MAX] {
                assert_eq!(
                    actor.refresh_contacts_with(&query, &peers, &mut SetSpeed(speed)),
                    Err(PhysicsError::NonFinite)
                );
                assert_eq!(actor.active_contacts(), contacts);
                let mut after = Vec::new();
                actor.capture_state(&mut after);
                assert_eq!(after, before);
                actor.validate_state(&after).unwrap();
                actor.set_position(V::X).unwrap();
                actor.restore_state(&after).unwrap();
                assert_eq!(actor.active_contacts(), contacts);
            }

            assert_eq!(actor.ground_contact().unwrap().peer, Some(1));
            assert_eq!(actor.ground_velocity(), V::X);
        }

        #[test]
        fn conveyor_uses_raw_normal_across_peers_and_independent_bodies() {
            let mut world = World::new();
            let belt = world.create_body(Body::static_at(-V::Y * 0.1)).unwrap();
            let mut fixture = Fixture::new(deck());
            fixture.tangent_speed = 1.;
            world.attach_shape(belt, fixture).unwrap();
            let position = V::Y * 0.32;
            let normal = V::X * 0.5 + V::Y * 0.866_025_4;
            let peer = player(position - normal * 0.64);
            for count in [1, 33, 0] {
                if count == 0 {
                    let tilted = world.create_body(Body::static_at(position - normal * 0.61)).unwrap();
                    world.attach_shape(tilted, Fixture::new(ball())).unwrap();
                }
                let query = world.sync_queries().unwrap();
                let peers: Vec<_> = (1..=count).map(|i| peer.as_peer(i)).collect();
                for for_step in [false, true] {
                    let mut actor = player(position);
                    // Start with a distinct sample velocity so a missing write-back is observable.
                    actor
                        .refresh_contacts_with(&query, &peers, &mut SetSpeed(1.))
                        .unwrap();
                    assert_eq!(actor.ground_body(), Some(belt));
                    assert!(actor.ground_normal().x > 0.2, "peers={count}");
                    let mut bytes = Vec::new();
                    actor.capture_state(&mut bytes);
                    actor.set_position(V::X).unwrap();
                    actor.restore_state(&bytes).unwrap();
                    if for_step {
                        actor
                            .update_ground_velocity_for_step(&query, 1. / 60.)
                            .unwrap();
                    } else {
                        actor.update_ground_velocity(&query).unwrap();
                    }
                    assert_eq!(actor.ground_velocity(), V::X);
                }
            }
        }

        #[test]
        fn refresh_velocity_uses_current_contact_position_on_rotating_platform() {
            let mut world = World::new();
            let platform = world.create_body(Body::kinematic_at(-V::Y * 0.1)).unwrap();
            world
                .attach_shape(platform, Fixture::new(wide_deck()))
                .unwrap();
            let query = world.sync_queries().unwrap();

            // Start slightly embedded at x = -0.5 and glide right to x ~ +0.5 in one tick:
            // ActiveContacts retains the deeper start sample under the same identity key
            // while state.support moves to the final contact position at x ~ +0.5.
            let mut actor = player(V::X * -0.5 + V::Y * 0.295);
            actor.set_linear_velocity(V::X * 60.0).unwrap();
            let mut cmds = Commands::default();
            actor
                .update(1. / 60., V::Y * -9.81, &query, &mut cmds)
                .unwrap();

            let cached_pos = actor
                .active_contacts()
                .iter()
                .find(|c| c.body == platform)
                .expect("platform contact should be cached")
                .position;
            let contact_pos = actor.ground_contact().unwrap().position;
            assert!(
                cached_pos.x < -0.4 && contact_pos.x > 0.4,
                "expected stale start sample and moved final support: cached={cached_pos:?} final={contact_pos:?}"
            );

            // Now spin the platform and refresh ground velocity: the refreshed velocity
            // must be sampled at `contact_pos` (x ~ +0.5), NOT at `cached_pos` (x ~ -0.5).
            let history = actor.active_contacts().to_vec();
            let omega = 2.0;
            set_world_spin(&mut world, platform, omega);
            let query = world.sync_queries().unwrap();
            actor.update_ground_velocity(&query).unwrap();
            assert_eq!(actor.active_contacts(), history);
            let expected = expected_rotating_velocity(contact_pos, omega);
            let actual = actor.ground_velocity();
            assert!(
                (actual - expected).length() < 1e-3,
                "ground velocity used stale contact position: actual={actual:?} expected={expected:?} cached={cached_pos:?} final={contact_pos:?}"
            );
        }
    };
}

#[cfg(feature = "2d")]
mod d2 {
    use crate::{CharacterSettings2d as Settings, CharacterVirtual2d as Player};
    use baryx_2d::{
        BodyDesc2d as Body, CommandBuffer2d as Commands, ShapeDesc2d as Fixture, World2d as World,
        foundation::math::Vec2 as V,
        geom::{Box2d, Circle2d, Shape2d as Shape},
    };

    fn ball() -> Shape {
        Shape::Circle(Circle2d {
            center: V::ZERO,
            radius: 0.3,
        })
    }

    fn deck() -> Shape {
        Shape::Box(Box2d::try_new(V::new(2., 0.1)).unwrap())
    }

    fn wide_deck() -> Shape {
        Shape::Box(Box2d::try_new(V::new(6., 0.1)).unwrap())
    }

    fn set_world_spin(world: &mut World, body: baryx_2d::BodyId, omega: f32) {
        world.set_body_angular_velocity(body, omega).unwrap();
    }

    fn expected_rotating_velocity(contact_pos: V, omega: f32) -> V {
        let r = contact_pos - V::new(0., -0.1);
        V::new(-omega * r.y, omega * r.x)
    }

    contact_refresh_tests!();
}

#[cfg(feature = "3d")]
mod d3 {
    use crate::{CharacterSettings3d as Settings, CharacterVirtual3d as Player};
    use baryx_3d::{
        BodyDesc3d as Body, Box3d, CommandBuffer3d as Commands, Shape3d as Shape,
        ShapeDesc3d as Fixture, Sphere3d, Vec3 as V, World3d as World,
    };

    fn ball() -> Shape {
        Shape::Sphere(Sphere3d {
            center: V::ZERO,
            radius: 0.3,
        })
    }

    fn deck() -> Shape {
        Shape::Box(Box3d::try_new(V::new(2., 0.1, 2.)).unwrap())
    }

    fn wide_deck() -> Shape {
        Shape::Box(Box3d::try_new(V::new(6., 0.1, 6.)).unwrap())
    }

    fn set_world_spin(world: &mut World, body: baryx_3d::BodyId, omega: f32) {
        world
            .set_body_angular_velocity(body, V::new(0., 0., omega))
            .unwrap();
    }

    fn expected_rotating_velocity(contact_pos: V, omega: f32) -> V {
        let r = contact_pos - V::new(0., -0.1, 0.);
        V::new(0., 0., omega).cross(r)
    }

    contact_refresh_tests!();
}
