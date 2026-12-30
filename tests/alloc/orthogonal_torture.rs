//! Orthogonal physics verification suite (single linked binary, 7 verification layers):
//! - `metamorphic`: SO(3) global rotation invariance, Galilean velocity boost invariance,
//!   monotone `dt`-refinement convergence, and zero-external-work thermodynamic passivity.
//! - `analytical_oracles`: textbook analytical mechanics golden oracles (critical friction angle
//!   `atan(mu)`, Dzhanibekov intermediate-axis flip + `|L|` & `T` conservation, Hooke spring
//!   natural frequency `sqrt(k/m)`, 1000:1 elastic momentum transfer, Archimedes metacentric
//!   restoring torque).
//! - `dirty_mesh_corpus`: pathological structures and optional OBJ/STL fixtures through cooking,
//!   bounded VHACD, cross-SIMD simulation, and independent triangle queries.
//! - `dirty_mesh_oracle`: procedural ugly CAD/game mesh torture (1000:1 needles, T-junctions,
//!   slivers, UV duplicates, non-manifold cross walls, 2 cm thin double walls, mixed winding)
//!   with 120 convex bodies + SoftBody + CharacterVirtual + cross-SIMD bit-exactness, plus
//!   independent brute-force per-triangle oracles over 10,000 rays and 2,000 capsule sweeps.
//! - `netcode_chaos`: 240-tick authoritative server vs mispredicted/reordered client rollback
//!   (`capture_slot_for_step_with` + `truncate_after_with` + `recycle_snapshot`), `reconcile_body_state`,
//!   mid-match `BARYXWLD` late-join, tight `reserve_rollback_capacity`, and zero steady-state allocs.
//! - `netcode_deep_host`: 64-frame deep-rollback multi-extension Netcode host (Rigid + Character +
//!   Vehicle), 16-way desync bisection, per-frame non-destructive soft reconcile, `BARYXWLD`
//!   late-join, cross-SIMD parity, and 2D/3D steady-state zero-allocation replay gates.
//! - `voxel_open_world_host`: 64+ 16^3 mutable voxel streaming open-world host in `World3dF64`
//!   with `VoxelBoundaryHalo3d`, Character + Vehicle + Ragdoll, cross-chunk dig/place, floating
//!   origin shifts, `BinaryLimits` budget tracking, and cross-SIMD seam determinism.

mod analytical_oracles;
mod dirty_mesh_corpus;
mod dirty_mesh_oracle;
mod metamorphic;
mod netcode_chaos;
#[cfg(feature = "vehicle")]
mod netcode_deep_host;
#[cfg(all(feature = "vehicle", feature = "ragdoll", feature = "f64-world"))]
mod voxel_open_world_host;

pub(crate) const DT: f32 = 1.0 / 60.0;
pub(crate) const GRAVITY_2D: baryx::math::Vec2 = baryx::math::Vec2::new(0.0, -9.81);
pub(crate) const GRAVITY_3D: baryx::math::Vec3 = baryx::math::Vec3::new(0.0, -9.81, 0.0);

/// Deterministic SplitMix64 PRNG for procedural meshes, query rays, and netcode chaos.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn f32_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / 16_777_216.0
    }

    pub fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.f32_unit() * (hi - lo)
    }

    pub fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() % (upper as u64)) as usize
    }
}
