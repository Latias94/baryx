# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0]

### Added

- `verim` provides standalone, allocation-free deterministic math and SIMD for
  `no_std` applications, with no mandatory dependencies.
- `baryx-2d` and `baryx-3d` provide deterministic rigid-body simulation with
  BVH4 spatial queries, continuous collision detection and a wide-SIMD TGS Soft
  solver that schedules constraints in 32 colors.
- Two-tier copy-on-write snapshots support rollback. The `f64-world` feature
  adds large-world APIs alongside the default `f32` worlds.
- `baryx-character` adds kinematic character controllers for both dimensions.
  `baryx-vehicle` adds 3D suspension and tire simulation, and `baryx-ragdoll`
  adds 3D ragdolls with active pose drives.
