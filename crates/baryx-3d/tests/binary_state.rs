#![allow(missing_docs)]

use baryx_3d::{DigestMode, World3d};
use baryx_foundation::binary::BinaryLimits;
use baryx_foundation::error::PhysicsError;

#[test]
fn empty_state_roundtrips_canonically() {
    let a = World3d::new();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World3d::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        a.state_digest(DigestMode::ExactInternal).unwrap(),
        b.state_digest(DigestMode::ExactInternal).unwrap()
    );
    let mut reencoded = Vec::new();
    b.encode_binary_state(&mut reencoded).unwrap();
    assert_eq!(bytes, reencoded);
}

#[test]
fn malformed_frames_are_rejected_without_mutation() {
    let mut world = World3d::new();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let mut bytes = Vec::new();
    world.encode_binary_state(&mut bytes).unwrap();
    bytes[25] ^= 1;
    assert_eq!(
        world.decode_binary_state(&bytes),
        Err(PhysicsError::BinaryChecksum)
    );
    assert_eq!(
        before,
        world.state_digest(DigestMode::ExactInternal).unwrap()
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
    wrong_kind[12] = 0;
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
fn f64_world_uses_a_distinct_wire_kind() {
    use baryx_3d::World3dF64;
    let a = World3dF64::new();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World3dF64::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        a.state_digest(DigestMode::ExactInternal).unwrap(),
        b.state_digest(DigestMode::ExactInternal).unwrap()
    );
}
