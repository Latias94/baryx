# baryx-geom2d

Stateless, deterministic 2D collision geometry, narrowphase manifolds, concave polygon decomposition, ghost-connected terrain chains, and standalone spatial queries for the [Baryx](https://frankorz.com/baryx/) physics workspace. The crate is `#![no_std]` (`alloc`-backed) and `#![forbid(unsafe_code)]`.

## Capabilities

- **Primitives & scaled shapes**: `Circle2d`, `Box2d`, `Capsule2d`, `ConvexPolygon2d`, `Segment2d`, `ChainSegment2d` (with ghost-vertex Voronoi cones), `ScaledShape2d`, and `MutableCompoundShape2d` (keyed by generational `CompoundChildId`).
- **Narrowphase & sweeps**: deterministic SAT/GJK contact manifolds (`collide_shapes_2d`, `collide_shape_2d`), configurable warm-start matching (`Manifold2d::match_warm_start_with_anchor_tol`), linear and rotating conservative-advancement shape casts (`cast_shape_2d`, `cast_shape_nonlinear_2d`), sliding constraint-plane solver (`solve_planes_2d`), and `InternalEdgeRemovingCollector2d` seam welding.
- **Distance, rays & point queries**: exact analytic raycasts (`raycast_shape_2d`, `RayDirection2d::cast`, and fixture-relative `f64` `RayDirection2d::cast_relative_f64`), checked boundary projection (`try_project_point_2d`), closed-set separation (`shape_distance_2d`, `closest_points_2d`, `intersection_test_2d`), convex hulls, bounding circles, and minimum-area OBBs.
- **Terrain & decomposition**: deterministic concave polygon decomposition (`decompose_polygon_2d`), ghost-vertex chain builders (`build_chain_segments_2d`), tile-loop welding (`compute_chains_2d`), `HeightField2d`, `PolylineBvh2d`, `TriangleMesh2d`, and `StaticScene2d`.
- **Fluid displacement**: analytic submerged area and center-of-buoyancy clipping (`submerged_area_2d`, `submerged_area_relative_2d`).

## Quick Start

```rust
use baryx_foundation::{
    bvh::{CollisionFilter, Ray2d},
    error::PhysicsError,
    math::{Transform2, Vec2},
    simd::SimdMode,
};
use baryx_geom2d::{Circle2d, Shape2d, StaticScene2d, StaticSceneItem2d, decompose_polygon_2d};

fn main() -> Result<(), PhysicsError> {
    let mut builder = StaticScene2d::builder();
    builder.add(StaticSceneItem2d {
        shape: Shape2d::Circle(Circle2d::try_new(0.5)?),
        transform: Transform2::IDENTITY,
        filter: CollisionFilter::ALL,
        user_data: 42,
    });
    let scene = builder.build()?;
    let hit = scene
        .raycast_closest(
            Ray2d {
                origin: -Vec2::X,
                dir: Vec2::X,
                max_t: 2.0,
            },
            CollisionFilter::ALL,
            SimdMode::Auto,
        )
        .unwrap();
    assert_eq!((hit.t, hit.user_data), (0.5, 42));

    let l_shape = [
        Vec2::new(0.0, 0.0),
        Vec2::new(2.0, 0.0),
        Vec2::new(2.0, 1.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(1.0, 2.0),
        Vec2::new(0.0, 2.0),
    ];
    assert_eq!(decompose_polygon_2d(&l_shape)?.len(), 2);
    Ok(())
}
```

## Cargo Features

| Feature | Effect |
| --- | --- |
| `std` *(default)* | Enable native runtime SIMD detection and standard library support. |
| `glam` | Provide conversions at the `glam` math boundary. |
| `bytemuck` | Implement `Pod` and `Zeroable` for supported plain data types. |
| `serde` | Enable `no_std` zero-allocation `Serialize`/`Deserialize` on math types. |
