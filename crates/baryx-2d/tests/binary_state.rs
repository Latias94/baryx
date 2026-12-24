#![allow(missing_docs)]

use baryx_2d::{DigestMode, World2d};
use baryx_foundation::binary::BinaryLimits;
use baryx_foundation::error::PhysicsError;

#[test]
fn empty_state_roundtrips_canonically() {
    let a = World2d::new();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World2d::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        a.canonical_digest(DigestMode::ExactInternal).unwrap(),
        b.canonical_digest(DigestMode::ExactInternal).unwrap()
    );
    let mut reencoded = Vec::new();
    b.encode_binary_state(&mut reencoded).unwrap();
    assert_eq!(bytes, reencoded);
}

#[test]
fn malformed_frames_are_rejected_without_mutation() {
    let mut world = World2d::new();
    let before = world.canonical_digest(DigestMode::ExactInternal).unwrap();
    let mut bytes = Vec::new();
    world.encode_binary_state(&mut bytes).unwrap();
    bytes[25] ^= 1;
    assert_eq!(
        world.decode_binary_state(&bytes),
        Err(PhysicsError::BinaryChecksum)
    );
    assert_eq!(
        before,
        world.canonical_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(
        world.decode_binary_state_with_limits(
            &bytes,
            BinaryLimits {
                max_total_bytes: 56,
                ..BinaryLimits::default()
            }
        ),
        Err(PhysicsError::InvalidParameter)
    );

    let mut wrong_kind = Vec::new();
    world.encode_binary_state(&mut wrong_kind).unwrap();
    wrong_kind[12] = 2;
    assert_eq!(
        world.decode_binary_state(&wrong_kind),
        Err(PhysicsError::BinarySchema)
    );
    let mut wrong_magic = wrong_kind.clone();
    wrong_magic[0] = b'X';
    assert_eq!(
        world.decode_binary_state(&wrong_magic),
        Err(PhysicsError::BinaryMalformed)
    );
    assert_eq!(
        world.decode_binary_state(&bytes[..10]),
        Err(PhysicsError::BinaryMalformed)
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn f64_origin_is_part_of_the_authenticated_state() {
    use baryx_2d::World2dF64;
    use baryx_foundation::math::{DVec2, Vec2};
    let a = World2dF64::try_with_origin(
        DVec2::new(1.0, -2.0),
        Vec2::new(0.0, -9.81),
        Default::default(),
    )
    .unwrap();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World2dF64::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        a.canonical_digest(DigestMode::ExactInternal).unwrap(),
        b.canonical_digest(DigestMode::ExactInternal).unwrap()
    );
}
