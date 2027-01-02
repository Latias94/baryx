# Host Engine Integration Best Practices

Practical rules for integrating Baryx (`baryx-2d`, `baryx-3d`, and gameplay extensions) into a custom game engine, ECS schedule, animation/IK stack, or rollback netcode loop. Examples below use 3D types unless noted; `baryx-2d` mirrors the same fixed-tick, query, pull-step, command-buffer, and rollback contracts (`World2d`, `World2dF64`, `QueryView2d`, `CommandBuffer2d`, `WorldStep2d`).

## Canonical Fixed-Tick Frame Order & Stepping

Keep all physics mutations inside one deterministic fixed-timestep phase (`dt = 1.0 / 60.0`), clamp variable frame deltas, and cap catch-up sub-ticks. All world, controller, and pool types are `Send + Sync + 'static`, so they can be stored directly as ECS resources.

```text
1. Fixed-tick accumulator (dt = 1/60, clamped catch-up)
2. Stage kinematic platform targets, batch body spawns/despawns & commit due terrain chunks
3. sync_queries() once if any topology or target edit happened since the last step
4. Read-only concurrent phase (&QueryView2d / &QueryView3d):
   - AI / gameplay raycasts and sweeps
   - Animation foot-IK probes
   - CharacterVirtual::extended_update(..., &query_view, &mut commands)
   (drop QueryView before mutating the world)
5. apply_batch_ordered(&mut command_buffers)
6. Advance simulation:
   - Optional (3D): capture_query_snapshot_into(&mut read_snap) for lock-free Read-During-Step
   - Shared-world extensions: prepare_step(...) in fixed order
   - step_with_scheduler / step_with_filter / step_with_hooks, or RAII pull-model begin_step(...)
   - Shared-world extensions: finish_step(...) in the same fixed order
7. Sparse host writeback:
   - Read moved_bodies() (interpolate prev_pose -> pose; reset on record.teleported)
   - Consume deterministically ordered world.events() (including events.quarantined)
   - Read ragdoll poses relative to render_origin, then run secondary animation (hair/cloth)
```

- **Deferred batch BVH publication (`2d` & `3d`)**: Both `World2d` and `World3d` defer static/dynamic BVH publication and canonical shape-order refresh until `sync_queries()` or `step()`. Batch scene loads, terrain chunks, or body spawns before calling `world.sync_queries()?` once so the static BVH builds a single optimal SAH tree, while streamed incremental inserts self-heal via geometric-doubling SAH rebuilds.
- **Query views & Read-During-Step**: Uncommitted `&self` queries still observe pending edits via a fallback scan, but calling `sync_queries()?` first guarantees full BVH throughput and zero-allocation `diff_world_state_*` / `state_digest`. Share the returned `QueryView2d<'_, P>` / `QueryView3d<'_, P>` across parallel read-only systems and drop it before mutating; in 3D, capture a detached `ReadOnlyQuerySnapshot3d<P>` via `capture_query_snapshot()` or zero-alloc `capture_query_snapshot_into(&mut snap)` if readers query *while* `step()` executes.
- **Unified RAII pull-model stepping & symmetric solver seams**: Both 2D (`WorldStep2d` / `WorldStep2dF64`) and 3D (`WorldStep3d` / `WorldStep3dF64`) expose `begin_step`, `begin_step_with_hooks`, `begin_step_with_options`, `continue_step`, `continue_step_batched`, and `finish_step`, rolling back bit-for-bit if dropped early. Custom user constraints (`register_user_constraint` / `user_constraint` / `user_constraint_mut` / `remove_user_constraint` / `user_constraint_count`) and breakable joint limits (`set_joint_break_limits` / `joint_break_limits`) share identical names across 2D and 3D; in 3D, call `world.body_mobility_world(id)` for O(1) axis-locked `(com, inv_mass_vec3, world_inv_inertia)`.
- **Passive joint friction (`2d` & `3d`)**: Configure hinge and swing-twist resistance with `with_max_friction_torque(torque)` on descriptors (`JointDesc2d`, `JointDesc3d`, `RevoluteJoint3d`, `SwingTwistJoint3d`) or update live joints via `world.set_joint_max_friction_torque(joint_id, torque)`. Passive friction applies whenever a motor channel is inactive and settles limp limbs or doors without motor overshoot.
- **Atomic batch lifecycle & persistent quarantine telemetry**: Prefer `world.create_bodies_batch(&items)` and `world.destroy_bodies_batch(&ids)` for spawning or clearing body batches atomically in caller order. Inspect `world.events().quarantined` (`QuarantineEvent`) after each step so numerically invalid bodies or articulation trees are logged or despawned cleanly; `QUARANTINED` flags persist across rollback snapshots and `BARYXWLD` round-trips until the host removes or recreates the body.
- **Sparse writeback, interpolation & teleports**: Iterate `world.moved_bodies()` rather than scanning every body—sleeping and static bodies emit zero move records. Store host entity handles in `BodyDesc::user_data`, validate liveness before writing back, interpolate visually between `record.prev_pose` and `record.pose` using accumulator remainder `alpha`, and snap immediately when `record.teleported` is true or after a rollback restore.
- **Kinematic containment trade-off (`SolverConfig::enable_kinematic_containment`)**: Enabled (`true`) by default, Baryx runs a bounded wall-first dirty-frontier NGS position projection after CCD whenever moving kinematic boundaries compress dynamic piles past `linear_slop` (exiting immediately when idle). Keep `true` for crushers, tight elevators, or rotating containers where zero-escape containment is required; set `false` for high-throughput worlds with many moving platforms if you prefer pure TGS Soft + bullet CCD with thicker walls, higher `substeps`, or motorized dynamic bodies.

## Large Worlds, Streaming & Render-Origin Bridging

Choose one coordinate-frame strategy up front based on map radius:

| Strategy | Authoritative World Type | When to Choose | Host Boundary Rule |
| --- | --- | --- | --- |
| **Double-precision world + render origin** | `World3dF64` / `World2dF64` (`f64-world`) | Seamless open worlds (> ~2 km), streaming terrain chunks | Keep `render_origin: DVec3` (or `DVec2`) snapped to a power-of-two meter grid (e.g. 256 m); subtract in `f64` before narrowing to `f32`. |
| **Floating origin rebase** | `World3d` / `World2d` (`f32`) | Single-zone worlds where `f32` storage is preferred | Call `world.shift_origin(delta)?` at a shared fixed tick and shift characters, vehicles, ragdolls, soft bodies, renderer, and navigation targets in the same tick transaction. |

When bridging `World3dF64` into an `f32` renderer or streaming open-world geometry:

- **Snap `render_origin` to a power of two** (such as `256.0` or `512.0` m) so IEEE-754 rebasing introduces zero sub-millimeter rounding drift.
- **Keep query math in `f64` across the boundary**: add `render_origin` in `f64` before calling `cast_ray_f64` or `cast_shape`, and subtract `render_origin` from `hit.point` / `hit.witness_target` in `f64` before narrowing to `f32`.
- **Use built-in relative-origin readers**: call `RagdollInstance3d::read_world_poses_relative_to`, `RagdollInstance3d::read_local_bone_poses_relative_to` (and `ArticulatedRagdoll3d` equivalents), and `world.debug_draw_relative_to(render_origin, flags, &mut sink)` instead of casting raw `DVec3` values directly to `Vec3`.
- **Cook dirty art meshes offline & stream terrain with halos**: Run untrusted or authoring meshes through `baryx_vhacd::sanitize_mesh` and cook `CookedMeshBlob` (`BARYXMSH` v1) / `CookedCompoundBlob` (`BARYXVHC` v1) offline rather than on the simulation thread. For open-world static mesh chunk streaming, prepare border adjacency off-thread and commit atomically via `apply_prepared_halo_patches` / `commit_static_chunks_with_halos` to eliminate ghost-edge catches across chunk seams.
- **Seamless chunked `VoxelGrid3d` terrain & thin sub-shape contract**:
  - Pass a read-only 1-cell `VoxelBoundaryHalo3d` (6 face bitmaps + optional 12 diagonal chunk-edge strips) via `VoxelGrid3d::try_new_with_boundary_halo`, `World3dCore::modify_voxel_cells_with_halo`, or `set_voxel_boundary_halo` so adjacent voxel chunks cull interior seam faces and compute exact flat (`-1`) or concave dihedral angles purely functionally with zero cross-chunk mutation.
  - All-air chunks (`is_empty()`) and 6-face halo-sealed buried chunks (`!has_exposed_surface()`) are valid empty surfaces (`local_aabb() == Aabb3::EMPTY`, O(1) BVH/query/narrowphase skip). Mining the final solid cell and refilling or rolling back keeps the same `ShapeId` live with zero handle churn, and omitting per-cell `materials` skips the `u16` material array and `Vertices` budget charge in `BARYXWLD` (`~550 B` per `16^3` chunk instead of `~8.7 KiB`).
  - `Box3d` and `Compound` sub-shapes enforce `MIN_SHAPE_THICKNESS_3D = 0.005 m` (`5 mm`) to keep 8-bit Zero-EPA SAT numerically airtight; merge ultra-thin steps/plates or bake beveled convex wedges on the host side rather than submitting `< 5 mm` boxes.
- **Single generic host adapter across all 4 worlds**: Both `World2dCore<Pos: WorldPos2>` (`World2d` / `World2dF64`) and `World3dCore<P: WorldPos3>` (`World3d` / `World3dF64`) expose symmetric generic stepping, `Result`-returning queries (`cast_ray` / `project_point` / `query_aabb` / `overlap_point`), `SyncTransactionScratch`, `DeltaEncoder`/`DeltaDecoder`, and `WorldRecorder`/`WorldReplayer`. Drive all four worlds through one generic trait without duplicating `f32`/`f64` glue.

## Spatial Query & Filtering Semantics

Five subtle query and filtering behaviors routinely trip up host adapters if left unhandled:

| Query / Filter Case | Baryx Contract | Recommended Host Handling |
| --- | --- | --- |
| **Ray starting inside a solid** | `cast_ray` / `cast_ray_f64` returns `started_inside == true`, `t == 0.0`, `point == origin`, and fallback normal `-dir`. | For foot-IK or slope probes that may start slightly embedded on a stair edge, check `hit.started_inside` and call `view.project_point(origin, radius, filter)?` to recover the true outward surface point and normal. |
| **Shape sweep fraction & status** | `cast_shape` takes displacement `d = unit_dir * max_dist` and returns `precise_fraction` in `[0, 1]` with one of 5 `ShapeCastStatus` variants. | Guard `max_dist == 0.0`. Treat `Hit`, `InitialOverlap`, and `ZeroMotion` as blocking hits; treat `Separating` as a miss; handle `IterationCap` conservatively. Prefer `hit.surface_normal` over `hit.contact_normal` for slope alignment so stair lips do not kick feet sideways, and check `hit.back_face` on thin double-sided geometry. |
| **Excluding multi-body self rigs** | `QueryFilter3d<'a>` supports 1 `exclude_body` plus an arbitrarily long borrowed `excluded_bodies: &'a [BodyId]` slice via infallible `.exclude_bodies(&ids)`. | Pass the character's or ragdoll's `body_ids()` slice directly to `.exclude_bodies(&ids)`. For dense rigs, also isolate hitboxes on a dedicated `CollisionFilter` layer bit for BVH pruning, and reuse `ShapeCastScratch3d` via `cast_shape_with_scratch` in dense scenes (> 16 accepted hits) for steady-state zero allocations. |
| **Rigid bodies vs `ArticulationTree`** | `cast_ray` and `cast_shape` query rigid bodies only; reduced-coordinate articulations live on a separate query channel. | Default queries ignore `ArticulatedRagdoll3d` links. Use `cast_ray_articulation` / `cast_shape_articulation`, unified `cast_ray_all_targets` / `cast_shape_all_targets` (`QueryTarget3d`), or `visit_articulation_shapes` / `visit_articulation_shapes_in_aabb` when inspecting articulation colliders. |
| **`GroupFilterTable` & filter composition** | `GroupFilterTable` decodes **`GroupFilterTag::encode(group_id, sub_group_id)`** from **`ShapeDesc::user_data`** (NOT `BodyDesc::user_data`; `group_id == 0` bypasses group filtering). Multiple `PureParallelContactFilter`s compose via `FilterAnd(a, b)` or `AllFilters(&[...])`. | Keep host entity handles in `BodyDesc::user_data`, encode `(group_id, sub_group_id)` into `ShapeDesc::user_data`, and combine `GroupFilterTable` with `RagdollPool3d::collision_filter()` or game-specific filters via `FilterAnd` / `AllFilters` in `step_with_filter` / `begin_step_with_options`. |

The following self-contained adapter combines a `256 m` power-of-two `render_origin`, `started_inside` projection fallback, `ShapeCastStatus` triage, and reusable sweep scratch storage:

```rust
use baryx::d3::*;
use baryx::geom3d::ShapeCastStatus;

struct RenderOriginBridge {
    origin: DVec3,
    scratch: ShapeCastScratch3d,
}

impl RenderOriginBridge {
    fn rebase_if_needed(&mut self, focus_world: DVec3, snap_meters: f64) -> Option<Vec3> {
        let next = DVec3::new(
            (focus_world.x / snap_meters).floor() * snap_meters,
            (focus_world.y / snap_meters).floor() * snap_meters,
            (focus_world.z / snap_meters).floor() * snap_meters,
        );
        let delta = next - self.origin;
        if delta == DVec3::ZERO {
            return None;
        }
        self.origin = next;
        Some(Vec3::new(delta.x as f32, delta.y as f32, delta.z as f32))
    }

    fn probe_ground(
        &self,
        view: &QueryView3d<'_, DVec3>,
        local_origin: Vec3,
        max_dist: f32,
        exclude: &[BodyId],
    ) -> Result<Option<(Vec3, Vec3)>, PhysicsError> {
        let filter = QueryFilter3d::ALL.exclude_bodies(exclude);
        let world_origin = self.origin + local_origin.to_dvec3();
        let Some(hit) = view.cast_ray_f64(world_origin, -Vec3::Y, max_dist as f64, filter)? else {
            return Ok(None);
        };
        if hit.started_inside {
            if let Some(proj) = view.project_point(world_origin, 0.5, filter)? {
                let d = proj.point - self.origin;
                return Ok(Some((Vec3::new(d.x as f32, d.y as f32, d.z as f32), proj.normal)));
            }
        }
        let d = hit.point - self.origin;
        Ok(Some((Vec3::new(d.x as f32, d.y as f32, d.z as f32), hit.normal)))
    }

    fn sweep_foot(
        &mut self,
        view: &QueryView3d<'_, DVec3>,
        radius: f32,
        local_origin: Vec3,
        delta: Vec3,
        exclude: &[BodyId],
    ) -> Result<Option<(f32, Vec3)>, PhysicsError> {
        let shape = Shape3d::Sphere(Sphere3d::try_new(radius)?);
        let world_origin = self.origin + local_origin.to_dvec3();
        let filter = QueryFilter3d::ALL.exclude_bodies(exclude);
        let hit = view.cast_shape_with_scratch(
            &shape,
            BodyPose3d::new(world_origin, Quat::IDENTITY),
            delta,
            filter,
            &mut self.scratch,
            |_| true,
        )?;
        Ok(hit.and_then(|h| match h.status {
            ShapeCastStatus::Hit | ShapeCastStatus::InitialOverlap | ShapeCastStatus::ZeroMotion => {
                Some(((h.precise_fraction * delta.length() as f64) as f32, h.surface_normal))
            }
            ShapeCastStatus::Separating | ShapeCastStatus::IterationCap => None,
        }))
    }
}

fn main() -> Result<(), PhysicsError> {
    let mut world = World3dF64::new();
    let ground = world.create_body(BodyDesc3d::static_at(DVec3::new(50_000.0, -0.5, 0.0)))?;
    world.attach_shape(
        ground,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(20.0, 0.5, 20.0))?)),
    )?;
    let mut bridge = RenderOriginBridge {
        origin: DVec3::ZERO,
        scratch: ShapeCastScratch3d::default(),
    };
    let shift = bridge.rebase_if_needed(DVec3::new(50_000.0, 0.0, 0.0), 256.0);
    assert!(shift.is_some());

    let view = world.sync_queries()?;
    let local_probe = Vec3::new((50_000.0 - bridge.origin.x) as f32, 1.0, 0.0);
    let (p, n) = bridge.probe_ground(&view, local_probe, 2.0, &[])?.expect("ground hit");
    assert!(p.y.abs() < 1e-3 && n.y > 0.99);
    let (dist, surf_n) = bridge
        .sweep_foot(&view, 0.15, local_probe, -Vec3::Y * 2.0, &[])?
        .expect("sweep hit");
    assert!((dist - 0.85).abs() < 1e-2 && surf_n.y > 0.99);
    Ok(())
}
```

## Opt-In Contact Hooks (v0.8 Breaking Default)

Starting in `v0.8`, `PhysicsHooks2d::hook_scope()` and `PhysicsHooks3d::hook_scope()` default to `ContactHookScope::OptInShapes` instead of running modification hooks on every solid pair. Parallel `pair_filter()` (`PureParallelContactFilter`) still evaluates every candidate pair regardless of hook scope.

- **Opt shapes in explicitly or restore world-wide hooks**: Mark shapes that need contact modification with `ShapeDesc2d::with_contact_hooks(true)` / `ShapeDesc3d::with_contact_hooks(true)`, `ChainDesc2d::with_contact_hooks(true)`, or `world.set_shape_contact_hooks(shape_id, true)` at runtime. Override `fn hook_scope(&self) -> ContactHookScope { ContactHookScope::All }` only when every solid contact pair requires custom hook logic.
- **Post-solve impulse reporting (`on_contact_solved`)**: Set `contact.report_solved = true` inside `modify_solver_contacts` or `ordered_pre_solve` for pairs whose final solver impulses you need. Non-touching speculative manifolds with zero impulse remain silent, while touching contacts and continuous impacts invoke `on_contact_solved(pair, impulse)` in canonical order after commit.
- **Response modes (`ContactResponseMode`)**: Set `contact.mode` to `ContactResponseMode::Solve` (default), `ContactResponseMode::Sensor` (emit overlap events without solver impulses), or `ContactResponseMode::Ignore` (suppress the pair for this tick). Setting `contact.enabled = false` converts `Solve` to `Ignore` while preserving an explicit `Sensor` mode.
- **Per-contact mass scaling & warm-start isolation**: Set `contact.mass_scale` (`ContactMassScale`) to scale per-side inverse mass and inertia for a single contact without mutating body mass properties. Any non-identity `ContactMassScale` automatically disables cross-frame warm-start reuse for that contact so scaled impulses never leak into subsequent frames.
- **Strict `1e6` edit bounds**: Hook-edited friction, tangent velocity, rolling/twist resistance, surface motion, separations, and inverse-mass multipliers are bounded by `1e6` (`CONTACT_EDIT_LIMIT`), with `restitution` in `[0.0, 1.0]`. Any non-finite or out-of-range edit rejects the step atomically without mutating world state.

## Gameplay Extensions, Ownership & Animation Handoffs

Baryx keeps zero internal spin-locks or hidden extension mirrors (`ADR-0021`). When running multiple gameplay extensions on one world, follow this ownership and shared-world lifecycle table in a fixed, deterministic order:

| Extension | Ownership & Rollback | Shared-World Tick Order | Binary Persistence (`BARYXWLD` v1) | Origin Shift |
| --- | --- | --- | --- | --- |
| `CharacterVirtual2d` / `3d` | Host-owned `RollbackParticipant` | `extended_update(&view, &mut cmd)` -> `apply_batch_ordered` -> `world.step` | Host frames participant bytes alongside world | `character.shift_origin(delta)` |
| `VehicleController3d` / `Motorcycle` / `Tracked` | World-owned `UserConstraint3d` (`VEH3`) | `prepare_step` -> `world.step` -> `finish_step` | Register `VehicleCodec3d`, resolve handle by ordinal, call `rebind` | `vehicle.shift_origin(&mut world, delta)` |
| `RagdollPool3d` / `ArticulatedRagdoll3d` | Host-owned `RollbackParticipant` (bodies/trees live in world) | `prepare_step` -> `world.step` -> `finish_step` | Restore world first, then `restore_with_world` / `restore_state` | `ragdoll.shift_origin(delta)` |
| `SoftBodyController3d` | Host-owned `RollbackParticipant` | `prepare_step` -> `world.step` | Host frames participant bytes alongside world | `softbody.shift_origin(delta)` |

Keep gameplay physics and visual animation responsibilities cleanly separated:

- **Do not use `CharacterVirtual3d::ground_position()` as a foot-IK target**: On stairs and steep lips, the capsule bottom rides above the step tread. Gate foot locking on `character.ground_state()` (`GroundState::OnGround` vs `InAir` / `NotSupported`) and cast dedicated foot rays or spheres through the query bridge above.
- **Feed `character.relative_velocity()` to locomotion & handle crush detection**: `relative_velocity()` already subtracts the supporting platform's carry velocity so characters on moving decks stay idle. Check `character.is_crushed()` after each committed tick (or implement `CharacterContactListener::on_crushed()`) to react to unresolved multi-plane pinches and moving-piston squeezes without false positives in open wedges.
- **Use `BodyId::raw()` as a carrier key**: `BodyId::raw()` canonically packs `(index, generation)` into a `u64`, pairing cleanly with `world.body_type(id)` (`Static` vs `Kinematic` / `Dynamic`). If a carrier system also rides `ArticulationLinkId`s, map both `QueryTarget3d` variants through a small host carrier table rather than overloading raw `BodyId` bits.
- **Vehicle wheel probe selection**: Use `WheelProbeMode::CylinderCast` with a positive `shoulder_radius` to sweep rounded rims over curbs without sharp-edge snags, or `WheelProbeMode::MultiRayPatch` to sample five tread/shoulder rays every tick and blend coplanar hits on the same surface.
- **Map visual skeletons onto a smaller ragdoll subset & apply passive friction**: Maintain a bidirectional index map between the render skeleton (60–150 bones) and the ragdoll (12–20 bones), applying child rotations while preserving rest bone lengths. Chain `RagdollAsset3d::with_passive_joint_friction(base_torque)` to damp limp joints proportionally to each joint's drive ceiling.
- **Native world-owned articulation closed loops (`articulation`)**: Register persistent reduced-coordinate loops directly in the substep solver via `World3dCore::create_articulation_loop` using `ArticulationLoopDesc3d::spherical(...)` or `ArticulationLoopDesc3d::weld(...)`, or call `ClosedLoopJoint3d::attach_native(&mut world)` from `baryx-ragdoll`. Do not also call `ClosedLoopJoint3d::solve` on an attachment that is natively attached—the world already solves it on every substep.
- **Closed-loop ragdoll transitions**:
  1. *Animation → Ragdoll*: pass two consecutive animation world-pose samples `(previous, current, dt)` to `RagdollPool3d::spawn` or `activate` so limbs inherit accurate linear and angular velocity.
  2. *Active Ragdoll*: write post-IK local targets via `set_active_target`, step the pool, read poses back relative to `render_origin`, and pass ragdoll bone capsules to secondary spring/hair/cloth solvers as external colliders.
  3. *Ragdoll → Animation*: capture the final physics poses as the start pose for host inertialization/blending, then call `pool.park(&mut world, slot)` to recycle the slot with zero heap churn.
- **Soft-body stretch limiting & teleport resets**: Chain `SoftBodyAsset3d::with_default_geodesic_lra()` on cloth grids to cap pinned particle stretch at 102% of rest geodesic length while leaving unpinned components free. When simulating hair or pleated cloth in a character's moving frame (`LocalSpaceConfig3d` + `set_reference_frame`), always call `controller.on_teleport(new_pose)?` on cutscene cuts, respawn warps, or dash blinks so carried sprint and spin velocities are stripped cleanly.

## Math Interop, Cargo Features, Stack & Thread Discipline

- **Clean `glam` & `serde` feature unification**: `baryx`'s optional `glam` feature pulls `glam` with `default-features = false, features = ["nostd-libm", "f64"]`, so enabling `baryx/glam` will not force `libm` across your renderer's `glam` usage. Hosts can enable `baryx/glam` for `From`/`Into` conversions or copy fields at the boundary; enabling `baryx/serde` forwards `#![no_std]` zero-allocation `Serialize`/`Deserialize` on `verim` math types across the workspace.
- **MSRV & `no_std`**: `verim` supports Rust `1.85+` with zero mandatory dependencies and no allocator (suitable for shared netcode or animation math crates). The full `baryx` workspace supports Rust `1.88+` under `#![no_std]` + `alloc`.
- **Debug stack safety (Windows 1 MiB main thread)**: CoW page storage (`PagedCowVec`), `ConstraintGraph`, `MeshContactScratch3d`, `World3dCore`, `World2dCore`, snapshots, checkpoints, and extension scratch buffers are heap-backed so inline footprints remain tiny (`World3d <= 1 KiB`, `World3dSnapshot <= 64 B`). CI verifies full 2D/3D/f64 initialization, CoW reservation, mesh stepping, binary round-trips, and all four extensions inside a **256 KiB** unoptimized Debug thread—no dedicated 8 MiB host init thread is required.
- **Scope `DeterministicFpGuard` narrowly**: Baryx manages floating-point control flags internally with RAII guards. Do not hold `DeterministicFpGuard` open across unrelated rendering, audio, or third-party math code.
- **Custom `TaskScheduler` invariants**: Execute every logical worker index `0..n` exactly once, join all workers before returning, and avoid nested blocking dispatches that starve the pool. Key every `CommandBuffer` by deterministic `(tick, phase, producer)`—never by worker completion order.
- **Safety & unsafe confinement**: Eleven of the thirteen workspace libraries—including `baryx`, `baryx-foundation`, both geometry crates, both physics engines, `baryx-vhacd`, and all four gameplay extensions—enforce `#![forbid(unsafe_code)]`, checked in CI by `ci/check_boundaries.py`. Library `unsafe` is strictly confined to `verim` (`simd/` and `fp_guard/`) and `baryx-core` (`disjoint` graph-colored `&[UnsafeCell<T>]` raw-pointer scatter after `DisjointVerifier` uniqueness proofs, plus `ResidentThreadPool`), verified continuously under Miri (`cargo +nightly miri test --locked --lib -p verim -p baryx-core`).

## Rollback, Netcode Reconciliation & Binary Persistence

Preallocate `World3dSnapshot` / `World2dSnapshot` slots (or `RollbackRing`), `RagdollPool3d` capacity, `CharacterVirtual` state buffers, and `ShapeCastScratch3d` during scene load so steady-state ticks, captures, restores, and queries remain allocation-free.

- **Pre-reserve deep rollback pools & validate imported candidate-pair budgets**: Call `world.reserve_rollback_capacity(bodies, shapes, pairs, pages)?` up front so deep rollback rings (`16..=64+` frames) capture and restore with zero steady-state allocations. After importing a `BARYXWLD` checkpoint (which restores persistent contacts only), call `world.validate_rollback_capacity(bodies, shapes, pairs, pages)?` (or `count_awake_candidate_pairs_up_to(limit)?`) so broadphase and `HalfSpace` candidate pairs are checked before the next step; negotiate identical initial capacities and creation order across peers so `DigestMode::ExactInternal` matches from tick 0.
- **Fold composite host digests & use typed zero-allocation character snapshots**: Capture host-owned characters (`CharacterSnapshot2d` / `CharacterSnapshot3d` via `capture_snapshot` / `restore_snapshot` for in-memory rollback; `encode_binary_state` / `decode_binary_state` for wire checkpoints), ragdolls, and soft bodies alongside each world snapshot via `RollbackParticipant`. Fold `world.state_digest(DigestMode::ExactInternal)` together with every participant's `state_digest()` and host entity-binding metadata in canonical order, validate all participant payloads before mutating the world on restore, and restore the world first when participants bind world handles (`RagdollPool3d::restore_with_world`).
- **Recycle evicted CoW snapshots & reuse transaction scratch**: Pass `|old| world.recycle_snapshot(old)` to `RollbackRing::capture_slot_for_step_with` and `truncate_after_with` to return exclusive CoW pages and sleeping slabs immediately. For multi-step atomic mutations (checkpoint imports, origin shifts, bulk despawns), prefer `world.try_sync_transaction_with_scratch(&mut scratch, ...)` (`SyncTransactionScratch2d` / `SyncTransactionScratch3d`): it reuses snapshot buffers with zero steady-state allocations and separates `TransactionError::Operation(E)` (clean rollback) from `TransactionError::RescueFailed { cause, rescue }` (fail-closed poison) without forcing `E: From<PhysicsError>`.
- **Soft-reconcile or reject cleanly without wiping warm-starts**: Apply small authoritative deltas through `world.reconcile_body_state_with_sleep(id, pose, lin_vel, ang_vel, policy, auth_sleeping)` (and `VehicleController3d::reconcile_state_with_sleep(..., wheel_tolerance)` with `WheelReconcileTolerance` deadbands) to preserve contact warm-starts (`ReconcileOutcome::SoftReconciled` vs `Teleported`). Set `policy.on_exceed_threshold = OverThresholdAction::RejectWithoutMutation` when an outer rollback host rewinds on large deltas so oversized updates return `Ok(ReconcileOutcome::ExceededThreshold)` with zero mutation, and diff retained checkpoints with `snapshot.body_change_flags(&world, id)` (`BodyChangeFlags`).
- **On-demand 6-stage desync bisection**: Keep `enable_determinism_log` off during normal play so static fast paths stay active. Flip it in O(1) via `world.set_determinism_log_enabled(true)` / `(false)` when replaying a single suspect frame during binary-search desync isolation; both 2D and 3D omit transient `DeterminismLog` entries from `BARYXWLD` wire frames and clear them on decode.
- **Low-bandwidth `BARYXDLT` v1 deltas & backward-compatible `BARYXWLD` v1 sync**: Use `DeltaEncoder2d`/`3d` and `DeltaDecoder2d`/`3d` (`BARYXDLT` v1, collapsing idle sleeping scenes to exact 92-byte headers) for high-frequency replication, and `encode_binary_state` / `decode_binary_state` (`BARYXWLD` v1) for bit-exact late-join sync. `BARYXWLD` v1 remains backward compatible with `v0.7.0` checkpoints so existing saved worlds decode cleanly in `v0.8`.
- **Safe-default `BinaryLimits` on untrusted decodes**: All untrusted decode entry points (`decode_binary_state`, `CookedMeshBlob::load_bytes`/`from_bytes`, `CookedCompoundBlob::decode_bytes`/`from_bytes`, `WorldReplayer::from_bytes`) enforce `BinaryLimits::default()` (`160 MiB`, `65,536` bodies/joints, `131,072` shapes, `16,785,409` vertices, `16,777,216` triangles, `64` sections; cumulative `BinaryBudget` plus `RecordingLimits::max_command_bytes`) automatically and return `PhysicsError::BinaryLimitExceeded` on overruns. Use `*_with_limits` or `*_unchecked` only for trusted large archives.
- **Post-restore hygiene & deterministic inputs**: After `restore_snapshot`, discard stale `moved_bodies()` deltas, reset visual interpolation (`prev_pose = pose`), and never reuse `BodyId`s from a discarded speculative timeline. Keep gameplay input generation free of platform `libm` and `HashMap` iteration order (use `verim::math`).

```rust
use baryx::character::{
    CharacterSettings3d, CharacterSnapshot3d, CharacterVirtual3d, UpdateSettings,
};
use baryx::core::{OverThresholdAction, ReconcileOutcome, ReconcilePolicy, TransactionError};
use baryx::d3::*;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let floor = world.create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))?;
    world.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(10.0, 0.5, 10.0))?)),
    )?;
    let crate_id = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(2.0, 0.5, 0.0)))?;
    world.attach_shape(
        crate_id,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5))?)),
    )?;
    world.validate_rollback_capacity(64, 64, 128, 64)?;
    world.reserve_rollback_capacity(64, 64, 128, 64)?;

    // Host owns CharacterVirtual3d and checkpoints it with typed zero-alloc CharacterSnapshot3d.
    let mut player = CharacterVirtual3d::new(
        CharacterSettings3d::default(),
        Vec3::new(0.0, 1.0, 0.0),
    )?;
    let mut commands = CommandBuffer3d::new(0, 0, 1);
    let mut world_snap = World3dSnapshot::default();
    let mut player_snap = CharacterSnapshot3d::default();
    let mut tx_scratch = SyncTransactionScratch3d::default();

    // 1. Capture world and host-owned controller together at the exact same tick.
    let _ = world.sync_queries()?;
    world.capture_snapshot(&mut world_snap);
    player.capture_snapshot(&mut player_snap);

    // 2. Advance one canonical tick: query -> drop view -> submit -> step.
    let dt = 1.0 / 60.0;
    let step_once = |world: &mut World3d,
                     player: &mut CharacterVirtual3d,
                     commands: &mut CommandBuffer3d,
                     tick: u64|
     -> Result<(), PhysicsError> {
        commands.clear(tick);
        player.set_relative_velocity(Vec3::new(3.0, 0.0, 0.0))?;
        {
            let view = world.query_view()?;
            player.extended_update(dt, -Vec3::Y * 9.81, UpdateSettings::default(), &view, commands)?;
        }
        world.apply_batch_ordered(std::slice::from_mut(commands))?;
        world.step(dt)
    };

    step_once(&mut world, &mut player, &mut commands, 1)?;
    let predicted_pos = player.position();
    let predicted_digest = world.state_digest(DigestMode::ExactInternal)?;

    // 3. Verify BARYXWLD v1 late-join binary state round-trip parity.
    let mut wire = Vec::new();
    world.encode_binary_state(&mut wire)?;
    assert_eq!(&wire[..8], b"BARYXWLD");

    // 4. Soft-reconcile small deltas, or reject oversized deltas with zero mutation.
    let pose = world.body_transform(crate_id).unwrap();
    let (v, w) = world.body_velocity(crate_id).unwrap();
    let soft = world.reconcile_body_state_with_sleep(
        crate_id,
        BodyPose3d::new(pose.p + Vec3::new(0.02, 0.0, 0.0), pose.q),
        v,
        w,
        ReconcilePolicy::default(),
        None,
    )?;
    assert_eq!(soft, ReconcileOutcome::SoftReconciled);

    let strict = ReconcilePolicy {
        on_exceed_threshold: OverThresholdAction::RejectWithoutMutation,
        ..Default::default()
    };
    let rejected = world.reconcile_body_state_with_sleep(
        crate_id,
        BodyPose3d::new(pose.p + Vec3::new(5.0, 0.0, 0.0), pose.q),
        v,
        w,
        strict,
        Some(true),
    )?;
    assert_eq!(rejected, ReconcileOutcome::ExceededThreshold);

    // 5. Atomic scratch transaction cleanly separates host aborts from rescue failures.
    let aborted = world.try_sync_transaction_with_scratch(&mut tx_scratch, |w| {
        w.set_determinism_log_enabled(true);
        w.step(dt).map_err(|_| "step_failed")?;
        Err::<(), _>("discard_speculative")
    });
    assert_eq!(aborted, Err(TransactionError::Operation("discard_speculative")));

    // 6. Rewind world and typed character snapshot together, re-sync queries, and replay.
    world.restore_snapshot(&world_snap)?;
    player.restore_snapshot(&player_snap)?;
    let _ = world.sync_queries()?;
    step_once(&mut world, &mut player, &mut commands, 1)?;

    assert_eq!(player.position(), predicted_pos);
    assert_eq!(world.state_digest(DigestMode::ExactInternal)?, predicted_digest);
    Ok(())
}
```

## Diagnostics, Debug Draw, Recording & Live Telemetry

- **Color-coded, solid/wireframe & frustum-culled debug overlays**: Select `DebugColorMode::{MotionType, SleepState, Island, ShapeType}` and `DebugShapeMode::{Wireframe, Solid, SolidWithWireframe}` on `DebugDrawFlags` (implementing the optional `DebugDraw2d::triangle` / `DebugDraw3d::triangle` callbacks for outward-wound CCW shaded geometry), and enable diagnostic layers (`center_of_mass`, `velocities`, `joint_limits`, `contact_impulses`, `graph_colors`, `articulations`). Pass camera-relative origin and frustum bounds via `debug_draw_relative_to_in_bounds(render_origin, Some(visible_aabb), flags, &mut sink)`—symmetric across all four worlds (`World2d`, `World2dF64`, `World3d`, `World3dF64`)—so large worlds stay crisp and O(visible), and draw gameplay controllers alongside the rigid world via each extension's zero-allocation `debug_draw_relative_to`.
- **Zero-allocation counters, step profiles & live material tuning**: Read `world.stats()` (`WorldStats2d` / `WorldStats3d`) and `world.step_profile()` (`StepProfile2d` / `StepProfile3d` with optional `set_profile_clock`) without perturbing simulation bits. Both `World2d` and `World3d` support in-place `set_shape_material(shape, friction, restitution, rolling_resistance)`, `set_shape_tangent_speed(shape, speed)`, and `set_joint_collide_connected(joint, enabled)`; remember that dynamic bodies with zero mass (no solid fixtures or only zero-density sensors without `set_body_mass_properties`) do not accelerate under gravity.
- **Offline 1-ULP desync isolation, `BARYXREC`/`BARYXSTR` & `LiveInspectorServer`**: When peers diverge on `DigestMode::ExactInternal`, call `diff_world_state_2d(&a, &b)` / `diff_world_state_2d_f64(&a, &b)` / `diff_world_state_3d(&a, &b)` (or `diff_recordings_2d`/`3d` on `BARYXREC` v1 / streaming `BARYXSTR` v1 archives) to pinpoint the exact first differing field down to `a_bits` / `b_bits`. For real-time desktop/server inspection in the browser Replayer, attach non-blocking `LiveInspectorServer::bind("127.0.0.1:9001")` (`capture_live_frame_3d` + `accept_pending()` + `broadcast_frame(&frame)` over two-way binary `BARYXLI1` v1): `LiveInspectorSession::ingest_binary` enforces `BinaryLimits::default()` (`160 MiB`), the browser Replayer enforces a `4 MiB` ceiling (`MAX_LIVE_MESSAGE_BYTES`), and `LiveInspectorServer` caps inbound WebSocket control frames at `16 KiB` and outbound client queues at `2 MiB`.

```rust
use baryx::{AllFilters, GroupFilterTable, GroupFilterTag};
use baryx::d2::World2d;
use baryx::d3::*;
use baryx::delta::{DELTA_HEADER_LEN, DeltaDecoder3d, DeltaEncoder3d, DeltaQuantConfig};
use baryx::live_inspector::{LiveInspectorServer, capture_live_frame_3d};
use baryx::softbody::{
    HairStrandDesc3d, LocalSpaceConfig3d, SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d,
};

fn main() -> Result<(), PhysicsError> {
    // 1. 2D transactional RAII pull-stepping (early drop rolls back bit-for-bit).
    let mut w2 = World2d::new();
    let d2_before = w2.state_digest(DigestMode::ExactInternal)?;
    {
        let mut step = w2.begin_step(1.0 / 60.0)?;
        let _ = step.continue_step()?;
    }
    assert_eq!(w2.state_digest(DigestMode::ExactInternal)?, d2_before);
    {
        let mut step = w2.begin_step(1.0 / 60.0)?;
        while step.continue_step()? {}
        step.finish_step()?;
    }

    // 2. 3D RAII pull-stepping, Read-During-Step snapshot, GroupFilterTable & rollback reserve.
    let mut w3 = World3d::new();
    w3.reserve_rollback_capacity(64, 64, 128, 128)?;
    let mut groups = GroupFilterTable::try_new(4)?;
    groups.disable_collision(0, 1);
    let mut shape_desc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.4))?));
    shape_desc.user_data = GroupFilterTag::encode(1, 0);
    let box_id = w3.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.0, 0.0)))?;
    w3.attach_shape(box_id, shape_desc)?;
    let _ = w3.sync_queries()?;
    let mut read_snap = w3.capture_query_snapshot();
    w3.capture_query_snapshot_into(&mut read_snap);
    let composed_filter = AllFilters(&[&groups]);
    {
        let mut step = w3.begin_step_with_options(
            1.0 / 60.0,
            &InlineScheduler,
            &composed_filter,
            None,
        )?;
        // `read_snap` stays valid and lock-free while the writer steps `w3`.
        let ray = Ray3d { origin: Vec3::new(0.0, 5.0, 0.0), dir: -Vec3::Y, max_t: 10.0 };
        assert!(read_snap.cast_ray(ray, QueryFilter3d::ALL)?.is_some());
        while step.continue_step()? {}
        step.finish_step()?;
    }

    // 3. `BARYXDLT` quantized delta sync + non-blocking `LiveInspectorServer` telemetry.
    let mut enc = DeltaEncoder3d::try_new(DeltaQuantConfig::default())?;
    let dec = DeltaDecoder3d::new();
    let mut peer = World3d::new();
    let mut full = Vec::new();
    w3.encode_binary_state(&mut full)?;
    peer.decode_binary_state(&full)?;
    let mut wire = Vec::new();
    enc.sync_baseline(&w3);
    w3.set_body_sleeping(box_id, true)?;
    w3.step(1.0 / 60.0)?;
    let _ = enc.encode_delta(&w3, &mut wire)?;
    let _ = dec.apply_delta(&mut peer, &wire)?;
    w3.step(1.0 / 60.0)?;
    let idle = enc.encode_delta(&w3, &mut wire)?;
    assert!(idle.bodies.is_empty() && wire.len() == DELTA_HEADER_LEN);

    let frame = capture_live_frame_3d(&w3, "host-demo", 1.0 / 60.0)?;
    let mut ws = LiveInspectorServer::bind("127.0.0.1:0")
        .map_err(|_| PhysicsError::InvalidParameter)?;
    let _ = ws.accept_pending();
    let _ = ws.broadcast_frame(&frame);

    // 4. Secondary motion `LocalSpaceConfig3d` + `on_teleport()` reset.
    let strand = HairStrandDesc3d::new(
        vec![Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.0, 1.3, -0.05), Vec3::new(0.0, 1.1, -0.1)],
        0.015,
    );
    let mut hair = SoftBodyController3d::new(
        SoftBodyAsset3d::hair_strands(&[strand])?,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            enable_rigid_coupling: false,
            local_space: LocalSpaceConfig3d {
                linear_inertia_scale: 0.4,
                angular_inertia_scale: 0.4,
                induced_wind_scale: 0.5,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    hair.set_reference_frame(BodyPose3d::new(Vec3::new(0.2, 0.0, 0.0), Quat::IDENTITY), 1.0 / 60.0)?;
    hair.step(&mut w3, 1.0 / 60.0)?;
    hair.on_teleport(BodyPose3d::new(Vec3::new(50.0, 0.0, 0.0), Quat::IDENTITY))?;
    Ok(())
}
```
