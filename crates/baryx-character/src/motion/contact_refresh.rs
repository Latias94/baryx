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

            // Only complete history can remove the secondary carry and retain the primary.
            actor.set_peer_id(Some(2));
            assert_eq!(actor.ground_contact().unwrap().peer, Some(1));
            assert_eq!(actor.ground_velocity(), V::ZERO);
        }

        #[test]
        fn conveyor_velocity_uses_its_own_normal_with_a_tilted_peer() {
            let mut world = World::new();
            let belt = world.create_body(Body::static_at(-V::Y * 0.1)).unwrap();
            let mut fixture = Fixture::new(deck());
            fixture.tangent_speed = 1.;
            world.attach_shape(belt, fixture).unwrap();
            let query = world.sync_queries().unwrap();
            let position = V::Y * 0.32;
            let peer = player(position - (V::X * 0.5 + V::Y * 0.866_025_4) * 0.64);
            for for_step in [false, true] {
                let mut actor = player(position);
                // Start with a distinct sample velocity so a missing write-back is observable.
                actor
                    .refresh_contacts_with(&query, &[peer.as_peer(2)], &mut SetSpeed(1.))
                    .unwrap();
                assert_eq!(actor.ground_body(), Some(belt));
                assert!(actor.ground_normal().x > 0.2);
                assert_eq!(actor.ground_velocity(), V::X * 1.5);
                if for_step {
                    actor
                        .update_ground_velocity_for_step(&query, 1. / 60.)
                        .unwrap();
                } else {
                    actor.update_ground_velocity(&query).unwrap();
                }
                assert_eq!(actor.ground_velocity(), V::X);
                let sample = actor
                    .active_contacts()
                    .iter()
                    .find(|c| c.peer.is_none())
                    .unwrap();
                assert_eq!(sample.velocity, V::X);
                actor.set_peer_id(Some(2));
                assert_eq!(actor.ground_body(), Some(belt));
                assert_eq!(actor.ground_normal(), V::Y);
                assert_eq!(actor.ground_velocity(), V::X);
            }
        }
    };
}

#[cfg(feature = "2d")]
mod d2 {
    use crate::{CharacterSettings2d as Settings, CharacterVirtual2d as Player};
    use baryx_2d::{
        BodyDesc2d as Body, ShapeDesc2d as Fixture, World2d as World,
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

    contact_refresh_tests!();
}

#[cfg(feature = "3d")]
mod d3 {
    use crate::{CharacterSettings3d as Settings, CharacterVirtual3d as Player};
    use baryx_3d::{
        BodyDesc3d as Body, Box3d, Shape3d as Shape, ShapeDesc3d as Fixture, Sphere3d, Vec3 as V,
        World3d as World,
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

    contact_refresh_tests!();
}
