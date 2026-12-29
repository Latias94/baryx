//! Integration tests for the public controller and world interfaces.

#[cfg(any(feature = "2d", feature = "3d"))]
macro_rules! filter_contract {
    ($settings:ty, $controller:ty, $origin:expr) => {{
        use baryx_foundation::{
            error::PhysicsError,
            hash::CanonicalHasher,
            id::{BodyId, ShapeId},
        };
        let original = <$controller>::new(<$settings>::default(), $origin).unwrap();
        let mut bytes = Vec::new();
        original.capture_state(&mut bytes);
        let digest = |player: &$controller| {
            let mut hash = CanonicalHasher::new("character.filter");
            player.encode_deterministic(&mut hash);
            hash.finalize()
        };
        let mut seen = vec![digest(&original)];
        for field in 0..6 {
            let mut settings = <$settings>::default();
            let filter = &mut settings.filter;
            match field {
                0..4 => settings.excluded_bodies = vec![BodyId::from_raw(7, 1); field + 1],
                4 => filter.exclude_shape = Some(ShapeId::from_raw(7, 1)),
                _ => filter.sensor_mode = baryx_core::SensorMode::Include,
            }
            let mut other = <$controller>::new(settings.clone(), $origin).unwrap();
            assert!(!seen.contains(&digest(&other)));
            seen.push(digest(&other));
            assert!(other.restore_state(&bytes).is_err());
            match field {
                0..4 => settings.excluded_bodies[field] = BodyId::from_raw(7, 2),
                4 => settings.filter.exclude_shape = Some(ShapeId::from_raw(7, 2)),
                _ => continue,
            }
            assert!(matches!(
                <$controller>::new(settings, $origin),
                Err(PhysicsError::InvalidHandle)
            ));
        }
        // Equal-length slices differing at first, middle, or last slot, plus >4 exclusions.
        for list in [
            vec![
                BodyId::from_raw(1, 1),
                BodyId::from_raw(2, 1),
                BodyId::from_raw(3, 1),
            ],
            vec![
                BodyId::from_raw(9, 1),
                BodyId::from_raw(2, 1),
                BodyId::from_raw(3, 1),
            ],
            vec![
                BodyId::from_raw(1, 1),
                BodyId::from_raw(9, 1),
                BodyId::from_raw(3, 1),
            ],
            vec![
                BodyId::from_raw(1, 1),
                BodyId::from_raw(2, 1),
                BodyId::from_raw(9, 1),
            ],
            (1..=6).map(|i| BodyId::from_raw(i, 1)).collect(),
            [1, 2, 3, 4, 5, 9]
                .into_iter()
                .map(|i| BodyId::from_raw(i, 1))
                .collect(),
        ] {
            let mut settings = <$settings>::default();
            settings.excluded_bodies = list;
            let mut other = <$controller>::new(settings, $origin).unwrap();
            let d = digest(&other);
            assert!(!seen.contains(&d));
            seen.push(d);
            assert!(other.restore_state(&bytes).is_err());
        }
    }};
}

#[cfg(feature = "2d")]
mod d2;
#[cfg(feature = "3d")]
mod d3;
#[cfg(feature = "2d")]
mod m5_2d;
#[cfg(feature = "3d")]
mod m5_3d;
