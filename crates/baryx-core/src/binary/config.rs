//! Canonical wire representation of the dimension-independent solver configuration.
use crate::solver_sets::SolverConfig;
use alloc::vec::Vec;
use baryx_foundation::simd::SimdMode;
use baryx_foundation::{
    binary::{BinaryReader, BinaryWriter},
    error::PhysicsError,
};
const CONFIG_V04_TAG: u32 = u32::from_le_bytes(*b"CV04");

/// Encodes every simulation-affecting SolverConfig field in a fixed order.
///
/// When all v0.4 additive fields remain at their v0.3 defaults, only the canonical 60-byte
/// v0.3 core payload is emitted so frozen `BARYXWLD` v1 golden frames remain byte-identical.
pub fn encode_solver_config(out: &mut Vec<u8>, c: SolverConfig) -> Result<(), PhysicsError> {
    let mut w = BinaryWriter::new(out);
    // World encoders persist the upper 32 bits of this usize in META.
    let min_parallel = c.min_parallel_color_constraints as u32;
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
    if !c.has_default_v04_extensions() {
        w.u32(CONFIG_V04_TAG)?;
        w.finite_f32(c.hit_event_speed_threshold)?;
        w.u8(c.enable_restitution_propagation as u8)?;
        w.u32(c.restitution_iterations)?;
        w.u8(c.enable_dynamic_ccd as u8)?;
    }
    Ok(())
}
/// Decodes and validates a SolverConfig without mutating a world.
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
    let defaults = SolverConfig::default();
    let (
        hit_event_speed_threshold,
        enable_restitution_propagation,
        restitution_iterations,
        enable_dynamic_ccd,
        had_v04_trailer,
    ) = if r.remaining() == 0 {
        (
            defaults.hit_event_speed_threshold,
            defaults.enable_restitution_propagation,
            defaults.restitution_iterations,
            defaults.enable_dynamic_ccd,
            false,
        )
    } else {
        if r.u32()? != CONFIG_V04_TAG {
            return Err(PhysicsError::BinaryMalformed);
        }
        let hit_event_speed_threshold = r.finite_f32()?;
        let enable_restitution_propagation = flag(&mut r)?;
        let restitution_iterations = r.u32()?;
        let enable_dynamic_ccd = flag(&mut r)?;
        if r.remaining() != 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        (
            hit_event_speed_threshold,
            enable_restitution_propagation,
            restitution_iterations,
            enable_dynamic_ccd,
            true,
        )
    };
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
    if had_v04_trailer && config.has_default_v04_extensions() {
        return Err(PhysicsError::BinaryMalformed);
    }
    config.validate()?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_keeps_canonical_60_byte_v03_wire_format() {
        let mut bytes = Vec::new();
        encode_solver_config(&mut bytes, SolverConfig::default()).unwrap();
        assert_eq!(bytes.len(), 60);
        let decoded = decode_solver_config(&bytes).unwrap();
        assert_eq!(decoded, SolverConfig::default());
    }

    #[test]
    fn v04_fields_roundtrip_and_reject_redundant_all_default_trailer() {
        let cfg = SolverConfig {
            hit_event_speed_threshold: 2.5,
            enable_restitution_propagation: true,
            restitution_iterations: 4,
            enable_dynamic_ccd: false,
            ..SolverConfig::default()
        };
        let mut bytes = Vec::new();
        encode_solver_config(&mut bytes, cfg).unwrap();
        assert_eq!(bytes.len(), 74);
        assert_eq!(decode_solver_config(&bytes).unwrap(), cfg);

        // Appending an all-default CV04 trailer is non-canonical and must be rejected.
        let mut non_canonical = Vec::new();
        encode_solver_config(&mut non_canonical, SolverConfig::default()).unwrap();
        let mut w = BinaryWriter::new(&mut non_canonical);
        w.u32(CONFIG_V04_TAG).unwrap();
        w.finite_f32(0.0).unwrap();
        w.u8(0).unwrap();
        w.u32(1).unwrap();
        w.u8(1).unwrap();
        assert_eq!(
            decode_solver_config(&non_canonical),
            Err(PhysicsError::BinaryMalformed)
        );
    }

    #[test]
    fn v04_validation_rejects_invalid_bounds() {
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
    }
}
