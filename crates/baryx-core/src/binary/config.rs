//! Canonical wire representation of the dimension-independent solver configuration.
use crate::solver_sets::SolverConfig;
use alloc::vec::Vec;
use baryx_foundation::simd::SimdMode;
use baryx_foundation::{
    binary::{BinaryReader, BinaryWriter},
    error::PhysicsError,
};
/// Encodes every simulation-affecting SolverConfig field in a fixed order.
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
    })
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
