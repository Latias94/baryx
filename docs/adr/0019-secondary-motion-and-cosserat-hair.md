# ADR-0019: Local-Space Secondary Motion, Cosserat Hair Rods, and Multilayer Cloth

- **Status**: Accepted (partially superseded by [ADR-0021](0021-zero-lock-ownership-and-clean-slate-rollback.md))
- **Date**: 2026-12-25
- **Refines**: ADR-0008, ADR-0017

## Context & Decision Drivers
- Character skirts, capes, ribbons, and stylized twin-tails must follow fast sprints, high kicks,
  dodges, spins, and teleports without exploding or clipping through limbs, while preserving
  Baryx's `#![no_std] + alloc`, `#![forbid(unsafe_code)]`, steady-state zero-allocation, and
  bit-exact CoW rollback guarantees.
- Pure 1D distance/bending chains suffer 180-degree twist flips on hair ribbons, sag excessively
  under initial gravity, and incur unnecessary world-BVH cost when colliding only with a
  character's body proxies.

## Decision Outcome
1. **Local-space character reference frames (`LocalSpaceConfig3d`)**:
   - `SoftBodyController3d::set_reference_frame(transform, dt)` simulates particles and rods in a
     moving character's local frame, applying clamped per-substep `SE(3)` relative transforms scaled
     by `linear_inertia_scale`, `angular_inertia_scale`, per-vertex `world_transform_influence`, and
     optional `induced_wind_scale`.
   - `on_teleport(transform)` resets carried frame velocities atomically without injecting stretch
     or velocity spikes.
2. **Cosserat elastic rod hair & ribbons (`HairStrandDesc3d`, `HairMaterial3d`)**:
   - `SoftBodyAsset3d::hair_strands` builds parallel-transported Bishop frames (`RodStretchShear3d`)
     and rest Darboux twist constraints (`RodBendTwist3d`, Kugelstadt & Schoemer 2016) with
     `gravity_preload_factor`, 4-stop bend compliance gradients, per-bone cone `AngleLimit3d`,
     fixed-size deterministic 3D Eulerian clumping (`HairGridConfig3d`), and zero-allocation
     `RenderStrandBinding3d` interpolation.
3. **Lightweight local proxy colliders & multilayer anisotropic cloth**:
   - `LocalCollider3d` (`Sphere`, `Capsule`, `TaperedCapsule`, `Plane`, `InsideSphere`,
     `InsideCapsule`) provides substep-swept local collision exclusion bypassing world BVH queries.
   - `SoftBodyAsset3d::cloth_anisotropic` separates warp, weft, shear, and directional dihedral
     bending compliances; `VertexWeightMap3d` attaches per-vertex `cloth_layer`, `anim_drive_*`,
     `world_transform_influence`, and `collider_mask` so multilayer garments resolve inner-to-outer
     self-collision deterministically, mapped to high-res meshes via `ClothProxySkinning3d`.
4. **Spatial wind zones, vertex-split tearing, plasticity, Neo-Hookean FEM & LOD**:
   - Preallocated `WindZone3d::{Directional, Radial, Vortex, Turbulence}`, mass-conserving
     `TearMode::VertexSplit` (capped by `max_split_vertices`), `PlasticityConfig3d`, invertible
     `NeoHookeanTet3d` FEM, and `SoftBodyLod3d` blend/decimation all store state inside the
     controller's rollback-tracked frame with v0.3 asset-fingerprint backward compatibility when
     v0.4 fields remain at defaults.

## Consequences & Trade-offs
- **Gains & Measurable Gates**: Studio-grade anime cloth and hair secondary motion backed by
  quantitative regression gates in `E11` (`max_penetration_m <= 0.002` against local body proxies,
  `max_strand_stretch < 0.02`, finite Cosserat Bishop/Darboux rod orientations with continuous
  twist tracking under high-speed kicks/spins, and 0-bit CoW rollback replay divergence
  `replay_mismatches == 0`) plus deterministic `BARYXWLD` persistence.
- **Steady-State Allocation Scope**: Steady-state simulation (`prepare_step` / `step`) and CoW
  rollback (`capture_snapshot` / `restore_snapshot`) perform zero heap allocations after
  registration (`E11` counting-allocator gate `peak_calls == 0`). Asset construction, controller
  registration, `BARYXWLD` encode/decode, and explicit topology rebuilds remain setup/IO-time
  allocations.
- **Default Preallocated Slot Costs**: Each registered `SoftBodyController3d` preallocates
  rollback-tracked storage for `DEFAULT_MAX_LOCAL_COLLIDERS = 64` local-collider slots,
  `DEFAULT_MAX_WIND_ZONES = 16` wind-zone slots, and per-particle animation-target buffers
  (`2 * base_particles` `Vec3`s) even when v0.4 secondary-motion features are idle; callers can
  lower `max_local_colliders` / `max_wind_zones` in `SoftBodyConfig3d` to reduce memory footprint.
  Optional per-vertex weight maps, Cosserat rod buffers, vertex-split headroom (`max_split_vertices`),
  and extra solver substeps are only allocated/executed when configured on the asset or controller.

## Considered Options
- **Dedicated separate `baryx-hair` crate**: Rejected because skirts, ribbons, and hair share
  local-space `SE(3)` frames, `LocalCollider3d`, `WindZone3d`, `WorldExtension` rollback slots,
  and `BARYXWLD` persistence inside `baryx-softbody`.
- **World-space simulation with damped velocity clamps**: Rejected because high-speed dodges and
  teleports still over-stretch pinned roots and trigger excessive world-BVH lookups.
