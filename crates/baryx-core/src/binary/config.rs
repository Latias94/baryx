//! Canonical wire representation of the dimension-independent solver configuration.
use crate::solver_sets::SolverConfig;
use alloc::vec::Vec;
use baryx_foundation::simd::SimdMode;
use baryx_foundation::{
    binary::{BinaryReader, BinaryWriter},
    error::PhysicsError,
};

/// Canonical flat v1 byte length of an encoded [`SolverConfig`] record.
pub const SOLVER_CONFIG_WIRE_SIZE: usize = 71;

/// Encodes every simulation-affecting [`SolverConfig`] field in the canonical flat 71-byte v1 order.
pub fn encode_solver_config(out: &mut Vec<u8>, c: SolverConfig) -> Result<(), PhysicsError> {
    c.validate()?;
    let min_parallel = u32::try_from(c.min_parallel_color_constraints)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    encode_config(out, c, min_parallel)
}

/// Writes the low word for BARYXWLD and returns the high word to persist separately.
#[doc(hidden)]
pub fn encode_world_solver_config(out: &mut Vec<u8>, c: SolverConfig) -> Result<u32, PhysicsError> {
    c.validate()?;
    let cutoff = c.min_parallel_color_constraints as u64;
    encode_config(out, c, cutoff as u32)?;
    Ok((cutoff >> 32) as u32)
}

fn encode_config(
    out: &mut Vec<u8>,
    c: SolverConfig,
    min_parallel: u32,
) -> Result<(), PhysicsError> {
    // Reserve the entire v1 record before the first write, including when appending.
    out.try_reserve(SOLVER_CONFIG_WIRE_SIZE)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    let mut w = BinaryWriter::new(out);
    for x in [
        c.substeps,
        c.extra_substeps,
        c.extra_solver_iterations,
        min_parallel,
    ] {
        w.u32(x)?;
    }
    for x in [
        c.contact_hertz,
        c.contact_damping_ratio,
        c.static_hertz_multiplier,
        c.max_contact_push_speed,
        c.restitution_threshold,
        c.speculative_distance,
        c.linear_slop,
        c.sleep_linear_threshold,
        c.sleep_angular_threshold,
        c.sleep_time_threshold,
    ] {
        w.finite_f32(x)?;
    }
    for x in [
        c.enable_determinism_log,
        c.enable_warm_starting,
        c.enable_sleeping,
    ] {
        w.u8(x as u8)?;
    }
    w.u8(match c.simd_mode {
        SimdMode::Auto => 0,
        SimdMode::Scalar4 => 1,
        SimdMode::Wide4 => 2,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2 => 3,
    })?;
    w.finite_f32(c.hit_event_speed_threshold)?;
    w.u8(c.enable_restitution_propagation as u8)?;
    w.u32(c.restitution_iterations)?;
    w.u8(c.enable_dynamic_ccd as u8)?;
    w.u8(c.enable_kinematic_containment as u8)?;
    Ok(())
}
/// Decodes and validates a [`SolverConfig`] without mutating a world.
pub fn decode_solver_config(bytes: &[u8]) -> Result<SolverConfig, PhysicsError> {
    let mut r = BinaryReader::new(bytes);
    let substeps = r.u32()?;
    let extra_substeps = r.u32()?;
    let extra_solver_iterations = r.u32()?;
    let min_parallel_color_constraints = r.u32()? as usize;
    let contact_hertz = r.finite_f32()?;
    let contact_damping_ratio = r.finite_f32()?;
    let static_hertz_multiplier = r.finite_f32()?;
    let max_contact_push_speed = r.finite_f32()?;
    let restitution_threshold = r.finite_f32()?;
    let speculative_distance = r.finite_f32()?;
    let linear_slop = r.finite_f32()?;
    let sleep_linear_threshold = r.finite_f32()?;
    let sleep_angular_threshold = r.finite_f32()?;
    let sleep_time_threshold = r.finite_f32()?;
    let flag = |r: &mut BinaryReader<'_>| match r.u8()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(PhysicsError::BinaryMalformed),
    };
    let enable_determinism_log = flag(&mut r)?;
    let enable_warm_starting = flag(&mut r)?;
    let enable_sleeping = flag(&mut r)?;
    let simd_mode = match r.u8()? {
        0 => SimdMode::Auto,
        1 => SimdMode::Scalar4,
        2 => SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        3 => SimdMode::Avx2,
        #[cfg(not(target_arch = "x86_64"))]
        3 => SimdMode::Auto,
        _ => return Err(PhysicsError::BinaryMalformed),
    };
    let hit_event_speed_threshold = r.finite_f32()?;
    let enable_restitution_propagation = flag(&mut r)?;
    let restitution_iterations = r.u32()?;
    let enable_dynamic_ccd = flag(&mut r)?;
    let enable_kinematic_containment = flag(&mut r)?;
    if r.remaining() != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    let config = SolverConfig {
        substeps,
        enable_determinism_log,
        extra_substeps,
        extra_solver_iterations,
        contact_hertz,
        contact_damping_ratio,
        max_contact_push_speed,
        static_hertz_multiplier,
        restitution_threshold,
        hit_event_speed_threshold,
        enable_restitution_propagation,
        restitution_iterations,
        enable_dynamic_ccd,
        enable_kinematic_containment,
        speculative_distance,
        linear_slop,
        sleep_linear_threshold,
        sleep_angular_threshold,
        sleep_time_threshold,
        min_parallel_color_constraints,
        simd_mode,
        enable_warm_starting,
        enable_sleeping,
    };
    config.validate()?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_config_encoders_append_one_complete_record_in_reserved_space() {
        let mut out = Vec::with_capacity(143);
        out.push(42);
        let ptr = out.as_ptr();
        let config = SolverConfig::default();
        encode_solver_config(&mut out, config).unwrap();
        assert_eq!(encode_world_solver_config(&mut out, config), Ok(0));
        assert_eq!(out.as_ptr(), ptr);
        assert_eq!(out[0], 42);
        assert_eq!(out.len(), 143);
        assert_eq!(&out[1..72], &out[72..]);
        assert_eq!(decode_solver_config(&out[72..]), Ok(config));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn standalone_config_rejects_high_word_before_writing() {
        let config = SolverConfig {
            min_parallel_color_constraints: (1usize << 32) + 3,
            ..SolverConfig::default()
        };
        let mut out = Vec::new();
        assert_eq!(
            encode_solver_config(&mut out, config),
            Err(PhysicsError::CapacityExceeded)
        );
        assert!(out.is_empty());
        assert_eq!(encode_world_solver_config(&mut out, config), Ok(1));
        assert_eq!(
            decode_solver_config(&out)
                .unwrap()
                .min_parallel_color_constraints,
            3
        );
    }

    #[test]
    fn solver_config_flat_71_byte_v1_roundtrip() {
        let mut default_bytes = Vec::new();
        encode_solver_config(&mut default_bytes, SolverConfig::default()).unwrap();
        assert_eq!(default_bytes.len(), 71);
        assert_eq!(
            decode_solver_config(&default_bytes).unwrap(),
            SolverConfig::default()
        );

        let cfg = SolverConfig {
            hit_event_speed_threshold: 2.5,
            enable_restitution_propagation: true,
            restitution_iterations: 4,
            enable_dynamic_ccd: false,
            enable_kinematic_containment: false,
            ..SolverConfig::default()
        };
        let mut custom_bytes = Vec::new();
        encode_solver_config(&mut custom_bytes, cfg).unwrap();
        assert_eq!(custom_bytes.len(), 71);
        assert_eq!(decode_solver_config(&custom_bytes).unwrap(), cfg);
    }

    #[test]
    fn solver_config_rejects_truncated_and_trailing_bytes() {
        let mut bytes = Vec::new();
        encode_solver_config(&mut bytes, SolverConfig::default()).unwrap();
        assert_eq!(bytes.len(), 71);

        // Truncated payloads (including legacy 60/70-byte frames) must be rejected.
        for len in [0usize, 59, 60, 70] {
            assert_eq!(
                decode_solver_config(&bytes[..len]),
                Err(PhysicsError::BinaryMalformed)
            );
        }

        // Trailing bytes must be rejected cleanly.
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert_eq!(
            decode_solver_config(&trailing),
            Err(PhysicsError::BinaryMalformed)
        );

        // Invalid boolean flag values must be rejected.
        let mut bad_flag = bytes.clone();
        bad_flag[64] = 2;
        assert_eq!(
            decode_solver_config(&bad_flag),
            Err(PhysicsError::BinaryMalformed)
        );
        let mut bad_ccd_flag = bytes.clone();
        bad_ccd_flag[69] = 2;
        assert_eq!(
            decode_solver_config(&bad_ccd_flag),
            Err(PhysicsError::BinaryMalformed)
        );
        let mut bad_kin_flag = bytes;
        bad_kin_flag[70] = 2;
        assert_eq!(
            decode_solver_config(&bad_kin_flag),
            Err(PhysicsError::BinaryMalformed)
        );
    }

    #[test]
    fn solver_config_validation_rejects_invalid_bounds() {
        assert_eq!(
            SolverConfig {
                hit_event_speed_threshold: -0.1,
                ..Default::default()
            }
            .validate(),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            SolverConfig {
                hit_event_speed_threshold: f32::NAN,
                ..Default::default()
            }
            .validate(),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(
            SolverConfig {
                restitution_iterations: 0,
                ..Default::default()
            }
            .validate(),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            SolverConfig {
                restitution_iterations: 65,
                ..Default::default()
            }
            .validate(),
            Err(PhysicsError::InvalidParameter)
        );

        // Crafted 70-byte wire payloads violating bounds must also be rejected on decode.
        let mut bytes = Vec::new();
        encode_solver_config(&mut bytes, SolverConfig::default()).unwrap();
        let mut neg_hit = bytes.clone();
        neg_hit[60..64].copy_from_slice(&(-0.5f32).to_le_bytes());
        assert_eq!(
            decode_solver_config(&neg_hit),
            Err(PhysicsError::InvalidParameter)
        );
        let mut zero_iters = bytes.clone();
        zero_iters[65..69].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            decode_solver_config(&zero_iters),
            Err(PhysicsError::InvalidParameter)
        );
        let mut too_many_iters = bytes;
        too_many_iters[65..69].copy_from_slice(&65u32.to_le_bytes());
        assert_eq!(
            decode_solver_config(&too_many_iters),
            Err(PhysicsError::InvalidParameter)
        );
    }
}

#[test]
fn invalid_contact_frequency_never_writes_a_partial_config() {
    let mut bytes = alloc::vec![42];
    let config = SolverConfig {
        contact_hertz: 0.,
        ..Default::default()
    };
    assert_eq!(
        encode_solver_config(&mut bytes, config),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(bytes, [42]);
    assert_eq!(
        encode_world_solver_config(&mut bytes, config),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(bytes, [42]);
}
