# Host Engine Integration Best Practices

Practical rules for integrating Baryx (`baryx-2d`, `baryx-3d`, and gameplay extensions) into a custom game engine, ECS schedule, animation/IK stack, or rollback netcode loop.

## Canonical Fixed-Tick Frame Order

Keep all physics mutations inside one deterministic fixed-timestep phase (`dt = 1.0 / 60.0`), clamp variable frame deltas, and cap catch-up sub-ticks. All world, controller, and pool types are `Send + Sync + 'static`, so they can be stored directly as ECS resources.

```text
1. Fixed-tick accumulator (dt = 1/60, clamped catch-up)
2. Stage kinematic platform targets & commit due static terrain chunks
3. sync_queries() if any topology or target edit happened since the last step
4. Read-only concurrent phase (&QueryView3d):
   - AI / gameplay raycasts and sweeps
   - Animation foot-IK probes
   - CharacterVirtual3d::extended_update(..., &query_view, &mut commands)
   (drop QueryView3d before mutating the world)
5. apply_batch_ordered(&mut command_buffers)
6. Advance simulation:
   - step_with_scheduler(dt, &scheduler), or
   - compose RagdollPool3d / VehicleController3d hooks on the same world
7. Sparse host writeback:
   - Read moved_bodies() (interpolate prev_pose -> pose; reset on record.teleported)
   - Consume deterministically ordered world.events()
   - Read ragdoll poses relative to render_origin, then run secondary animation (hair/cloth)
```

- **Query epoch discipline**: `world.sync_queries()?` returns a borrowed `QueryView3d<'_, P>` (which `Deref`s to `&World3dCore<P>`). Share that immutable borrow freely across parallel read-only systems, then drop it before calling `apply_batch_ordered`, `step`, or any mutating extension call.
- **No per-entity full scans**: iterate `world.moved_bodies()` rather than every body in the world. Sleeping and static bodies emit zero move records. Store full host entity bits in `BodyDesc3d::user_data` and validate entity liveness before writing transforms back.
- **Interpolation & teleports**: render smoothly between `record.prev_pose` and `record.pose` using the fixed-timestep remainder alpha. When `record.teleported` is true—or immediately after a rollback restore—snap the visual transform and reset the interpolation baseline so objects never smear across the screen.

## Large Worlds & Render-Origin-Relative Bridging

Choose one coordinate-frame strategy up front based on map radius:

| Strategy | Authoritative World Type | When to Choose | Host Boundary Rule |
| --- | --- | --- | --- |
| **Double-precision world + render origin** | `World3dF64` / `World2dF64` (`f64-world`) | Seamless open worlds (> ~2 km), streaming terrain chunks | Keep `render_origin: DVec3` snapped to a power-of-two integer meter grid (e.g. 256 m); subtract in `f64` before narrowing to `f32`. |
| **Floating origin rebase** | `World3d` / `World2d` (`f32`) | Single-zone worlds where `f32` storage is preferred | Call `world.shift_origin(delta)?` at a shared fixed tick and shift characters, vehicles, renderer, and navigation targets in the same tick transaction. |

When bridging `World3dF64` into an `f32` renderer or animation runtime:

- **Snap `render_origin` to a power of two** (such as `256.0` or `512.0` meters). Powers of two are exact in IEEE-754 floating point, so rebasing introduces zero sub-millimeter rounding drift.
- **Keep query math in `f64` across the boundary**: add `render_origin` in `f64` before calling `cast_ray_f64` or `cast_shape`, and subtract `render_origin` from `hit.point` / `hit.witness_target` in `f64` before narrowing to `f32`.
- **Use built-in relative-origin readers**: call `RagdollInstance3d::read_world_poses_relative_to`, `RagdollInstance3d::read_local_bone_poses_relative_to` (and their `ArticulatedRagdoll3d` counterparts), and `world.debug_draw_relative_to(render_origin, flags, &mut sink)` instead of casting raw `DVec3` values directly to `Vec3`.

## Spatial Query Semantics & Pitfalls

Four subtle query behaviors routinely trip up host adapters if left unhandled:

| Query Case | Baryx Contract | Recommended Host Handling |
| --- | --- | --- |
| **Ray starting inside a solid** | `cast_ray` / `cast_ray_f64` returns `started_inside == true`, `t == 0.0`, `point == origin`, and fallback normal `-dir`. | For foot-IK or slope probes that may start slightly embedded on a stair edge, check `hit.started_inside` and call `view.project_point(origin, radius, filter)?` to recover the true outward surface point and normal. |
| **Shape sweep fraction & status** | `cast_shape` takes displacement `d = unit_dir * max_dist` and returns `precise_fraction` in `[0, 1]` with one of 5 `ShapeCastStatus` variants. | Guard `max_dist == 0.0`. Treat `Hit`, `InitialOverlap`, and `ZeroMotion` as blocking hits; treat `Separating` as a miss; handle `IterationCap` conservatively. Prefer `hit.surface_normal` over `hit.contact_normal` for slope alignment so stair lips do not kick feet sideways, and check `hit.back_face` on thin double-sided geometry. |
| **Excluding multi-body self rigs** | `QueryFilter3d` supports 1 `exclude_body` plus up to 4 inline `excluded_bodies` via `.exclude_bodies(&ids)?`. | For characters with an inner body plus a 12–20 bone ragdoll/hitbox rig, isolate hitboxes on a dedicated `CollisionFilter` layer bit for BVH pruning, or use `cast_ray_f64_with_collector` / `cast_shape_with_collector` to reject only the character's own `body_ids()` while still hitting other characters. Reuse `ShapeCastScratch3d` via `cast_shape_with_scratch` in dense scenes (> 16 accepted hits) for steady-state zero allocations. |
| **Rigid bodies vs `ArticulationTree`** | `cast_ray` and `cast_shape` query rigid bodies only; reduced-coordinate articulations live on a separate query channel. | Default queries automatically ignore `ArticulatedRagdoll3d` links. When rays or sweeps must hit articulated bridges, cranes, or ragdoll links too, use `cast_ray_articulation` / `cast_shape_articulation` or the unified `cast_ray_all_targets` / `cast_shape_all_targets` APIs (`QueryTarget3d`). |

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
        let filter = QueryFilter3d::ALL.exclude_bodies(exclude)?;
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
        let filter = QueryFilter3d::ALL.exclude_bodies(exclude)?;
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

## Character, Ragdoll & Animation Handoffs

Keep gameplay physics and visual animation responsibilities cleanly separated:

- **Do not use `CharacterVirtual3d::ground_position()` as a foot-IK target.** On stairs and steep lips, the capsule bottom rides above the step tread. Instead, gate foot locking on `character.ground_state()` (`GroundState::OnGround` vs `InAir` / `NotSupported`) and cast dedicated foot rays or spheres through the query bridge above.
- **Feed `character.relative_velocity()` to locomotion and motion matching.** `relative_velocity()` already subtracts the supporting platform's carry velocity, so characters standing on moving elevators or decks stay idle instead of playing a run cycle in place.
- **Use `BodyId::raw()` as a carrier key.** `BodyId::raw()` canonically packs `(index, generation)` into a `u64`, pairing cleanly with `world.body_type(id)` (`Static` vs `Kinematic` / `Dynamic`). If a carrier system also needs to ride `ArticulationLinkId`s, map both `QueryTarget3d` variants through a small host carrier table rather than overloading raw `BodyId` bits.
- **Map visual skeletons onto a smaller ragdoll subset.** Maintain a bidirectional index map between the render skeleton (60–150 bones) and the ragdoll (12–20 bones). When copying `read_local_bone_poses_relative_to` back into animation poses, apply child rotations while keeping rest bone lengths so minor joint compliance never stretches the skinned mesh.
- **Closed-loop ragdoll transitions**:
  1. *Animation → Ragdoll*: pass two consecutive animation world-pose samples `(previous, current, dt)` to `RagdollPool3d::spawn` or `activate` so limbs inherit accurate linear and angular velocity.
  2. *Active Ragdoll*: write post-IK local targets via `set_active_target`, step the pool, read poses back relative to `render_origin`, and pass ragdoll bone capsules to secondary spring/hair/cloth solvers as external colliders.
  3. *Ragdoll → Animation*: capture the final physics poses as the start pose for host inertialization/blending, then call `pool.park(&mut world, slot)` to recycle the slot with zero heap churn.

## Math Interop, Cargo Features & Thread Discipline

- **Clean `glam` & `serde` feature unification**: `baryx`'s optional `glam` feature pulls `glam` with `default-features = false, features = ["nostd-libm", "f64"]`, so enabling `baryx/glam` will not force `libm` across your renderer's `glam` usage. Hosts can either enable `baryx/glam` for `From`/`Into` conversions or copy fields directly at the boundary. Enabling `baryx/serde` forwards `#![no_std]` zero-allocation `Serialize`/`Deserialize` across workspace math and geometry crates (`verim`, `baryx-foundation`, `baryx-core`, `baryx-geom2d`, `baryx-geom3d`, `baryx-2d`, `baryx-3d`).
- **MSRV & `no_std`**: `verim` supports Rust `1.85+` with zero mandatory dependencies and no allocator (suitable for shared netcode or animation math crates). The full `baryx` workspace supports Rust `1.88+` under `#![no_std]` + `alloc`.
- **Scope `DeterministicFpGuard` narrowly**: Baryx manages floating-point control flags internally with RAII guards. Do not hold `DeterministicFpGuard` open across unrelated rendering, audio, or third-party math code.
- **Custom `TaskScheduler` invariants**: execute every logical worker index `0..n` exactly once, join all workers before returning, avoid nested blocking dispatches that starve the pool, and key every `CommandBuffer` by deterministic `(tick, phase, producer)`—never by worker completion order.

## Safety & Unsafe Confinement

Eleven of the thirteen workspace libraries—including `baryx`, `baryx-foundation`, both geometry crates, both physics engines, `baryx-vhacd`, and all four gameplay extensions—enforce `#![forbid(unsafe_code)]`, checked in CI by `ci/check_boundaries.py`. Library `unsafe` is strictly confined to `verim` (`simd/` hardware intrinsics and `fp_guard/` MXCSR/FPCR guards) and `baryx-core` (`disjoint` graph-colored `&[UnsafeCell<T>]` raw-pointer scatter after `DisjointVerifier` uniqueness proofs, plus `ResidentThreadPool`), audited continuously under Miri (`cargo +nightly miri test --locked --lib -p verim -p baryx-core`).

## Rollback, Reconciliation & Binary Persistence Checklist

Preallocate `World3dSnapshot` slots (or `RollbackRing`), `RagdollPool3d` capacity, `CharacterVirtual3d` state buffers, and `ShapeCastScratch3d` during scene load so steady-state ticks, captures, restores, and queries remain allocation-free.

- **Prefer registered controllers for automatic rollback & `BARYXWLD` sync**: `CharacterVirtual3d::register(&mut world, ext_id, settings, pos)` (and `CharacterVirtual2d::register`), `VehicleController3d::register`, `MotorcycleController3d::register`, `TrackedVehicleController3d::register`, `SoftBodyController3d::register`, and `RagdollPool3d` attach directly as world extensions so `World3dSnapshot`, `shift_origin`, and `encode_binary_state` / `decode_binary_state` (`BARYXWLD` v1) synchronize them automatically. Unregistered `CharacterVirtual3d::new(...)` handles remain supported via explicit `capture_state` / `restore_state`.
- **Recycle evicted CoW snapshots**: pass `|old| world.recycle_snapshot(old)` to `RollbackRing::capture_slot_for_step_with` and `truncate_after_with` to return exclusive CoW pages and sleeping slabs immediately.
- **Reconcile authoritative corrections without wiping warm-starts**: apply small server deltas through `world.reconcile_body_state(id, pose, lin_vel, ang_vel, ReconcilePolicy::default())` (`ReconcileOutcome::SoftReconciled` vs `Teleported`) and diff retained checkpoints with `snapshot.body_change_flags(&world, id)` (`BodyChangeFlags`).
- **Sync late-joining peers safely with `BARYXWLD` v1 & cooked blobs**: call `world.encode_binary_state(&mut bytes)` and `peer.decode_binary_state(&bytes)` for 0-bit identical `DigestMode::ExactInternal` parity. `decode_binary_state`, `CookedMeshBlob::load_bytes` / `from_bytes`, `CookedCompoundBlob::decode_bytes` / `from_bytes`, and `WorldReplayer::from_bytes` enforce safe-default `BinaryLimits::default()` (`32 MiB`, `65,536` bodies/joints, `131,072` shapes, `1,048,576` vertices/triangles, `64` sections, `64` extensions; cumulative `BinaryBudget`, plus `RecordingLimits::max_command_bytes` on recordings) automatically and return `PhysicsError::BinaryLimitExceeded { kind, limit, requested }` on oversized untrusted inputs. Pass explicit ceilings via `*_with_limits` or opt out of resource caps on trusted large archives via `*_unchecked`.

```rust
use baryx::character::{CharacterSettings3d, CharacterVirtual3d, UpdateSettings};
use baryx::core::{ReconcileOutcome, ReconcilePolicy};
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
    // Register CharacterVirtual3d so World3dSnapshot and BARYXWLD track it automatically.
    let mut player = CharacterVirtual3d::register(
        &mut world,
        1,
        CharacterSettings3d::default(),
        Vec3::new(0.0, 1.0, 0.0),
    )?;
    let mut commands = CommandBuffer3d::new(0, 0, 1);
    let mut world_snap = World3dSnapshot::default();

    // 1. Capture world and registered controller together at the exact same tick.
    let _ = world.sync_queries()?;
    world.capture_snapshot(&mut world_snap);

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

    // 4. Soft-reconcile a small dynamic body delta without wiping contact warm-starts.
    let pose = world.body_transform(crate_id).unwrap();
    let (v, w) = world.body_velocity(crate_id).unwrap();
    let outcome = world.reconcile_body_state(
        crate_id,
        BodyPose3d::new(pose.p + Vec3::new(0.02, 0.0, 0.0), pose.q),
        v,
        w,
        ReconcilePolicy::default(),
    )?;
    assert_eq!(outcome, ReconcileOutcome::SoftReconciled);

    // 5. Rewind world (registered character rewinds automatically), re-sync queries, and replay.
    world.restore_snapshot(&world_snap)?;
    let _ = world.sync_queries()?;
    step_once(&mut world, &mut player, &mut commands, 1)?;

    assert_eq!(player.position(), predicted_pos);
    assert_eq!(world.state_digest(DigestMode::ExactInternal)?, predicted_digest);
    Ok(())
}
```

- **Reset host caches after `restore_snapshot`**: discard stale `moved_bodies()` deltas, reset visual interpolation (`prev_pose = pose`), and never reuse `BodyId`s created on a discarded speculative timeline.
- **Keep gameplay input deterministic**: use `verim::math` instead of platform `libm` and avoid `HashMap` iteration order in any gameplay system that emits forces, impulses, or `CommandBuffer` entries.

## Diagnostics, Debug Draw & Offline 1-ULP Diff

- **Color-coded, solid/wireframe & frustum-culled debug overlays**: select `DebugColorMode::{MotionType, SleepState, Island, ShapeType}` and `DebugShapeMode::{Wireframe, Solid, SolidWithWireframe}` on `DebugDrawFlags` (implementing the optional default-no-op `DebugDraw2d::triangle` / `DebugDraw3d::triangle` callbacks for outward-wound CCW shaded geometry without back-edge clutter), and enable targeted diagnostic layers (`center_of_mass`, `velocities`, `joint_limits`, `contact_impulses`, `graph_colors`, `articulations`). Pass camera-relative origin and frustum bounds via `debug_draw_relative_to_in_bounds(render_origin, Some(visible_aabb), flags, &mut sink)` (symmetric across `World2dF64`, `World3d`, and `World3dF64`) so large worlds stay crisp and O(visible).
- **Zero-allocation extension overlays**: draw gameplay controllers alongside the rigid world with `CharacterVirtual2d`/`3d::debug_draw_relative_to`, `VehicleController3d`/`MotorcycleController3d`/`TrackedVehicleController3d::debug_draw_relative_to`, `SoftBodyController3d::debug_draw_relative_to`, and `RagdollPool3d`/`ArticulatedRagdoll3d::debug_draw_relative_to`—all allocation-free after sink warmup.
- **Zero-allocation counters & step profiles**: read `world.stats()` (`WorldStats2d` / `WorldStats3d`) for live awake/sleeping bodies, islands, contacts, shapes, joints, and BVH nodes, and read `world.step_profile()` (`StepProfile2d` / `StepProfile3d`) with an optional monotonic nanosecond clock (`set_profile_clock`) for per-phase timings without mutating simulation bits.
- **Pinpoint rollback or cross-host desyncs in one call**: when two peers diverge on `DigestMode::ExactInternal`, load both `BARYXWLD` snapshots offline and call `diff_world_state_2d(&a, &b)` / `diff_world_state_2d_f64(&a, &b)` / `diff_world_state_3d(&a, &b)` to isolate the exact first differing body, axis, velocity, shape, joint, contact, or ignored pair down to exact `a_bits` / `b_bits`.
- **In-place runtime tuning without contact flicker**: both `World2d` and `World3d` support `set_shape_material(...)` (updating friction, restitution, resistance, and conveyor tangent speed without retiring live contacts or emitting spurious `End`/`Begin` pairs) and `set_joint_collide_connected(joint, enabled)` without tearing down the joint. Remember that dynamic bodies with zero mass (no solid fixtures or only zero-density sensors without `set_body_mass_properties`) do not accelerate under gravity.

## Pull-Model Stepping, Deep Rollback Pools, Secondary Motion & Live Telemetry

Five v0.4 integration patterns keep complex hosts frame-budgeted, allocation-free, and observable:

- **Unified RAII pull-model stepping**: Integrate Baryx directly into fiber or work-stealing job graphs without blocking a thread on `step()`. Both 2D (`World2d` / `World2dF64` returning `WorldStep2d` / `WorldStep2dF64`) and 3D (`World3d` / `World3dF64` returning `WorldStep3d` / `WorldStep3dF64`) share the same RAII step guard contract: `let mut step = world.begin_step(dt)?;`, drive bounded work via `step.continue_step()?` or `step.continue_step_batched(max_units)?`, and commit atomically with `step.finish_step()?`. Dropping `step` early rolls back world state bit-for-bit.
- **O(1) axis-locked body mobility queries**: When implementing custom constraints, vehicles, ragdolls, or soft-body coupling on top of `baryx-3d`, call `world.body_mobility_world(id)` to fetch the body's precomputed world center of mass, axis-locked inverse-mass vector, and world inverse inertia tensor `(com, inv_mass_vec3, world_inv_inertia)` in O(1) without recomputing orientation transforms.
- **Reelback deep rollback capacity**: Preallocate hot buffers, broadphase pairs, and the dynamic CoW directory pool up front with `world.reserve_rollback_capacity(bodies, shapes, pairs, pages)?` so deep fighting-game or RTS rollback rings (`16..=64+` frames) capture and restore with zero steady-state heap allocations.
- **Anime secondary motion teleports**: When running hair or pleated cloth in a moving character frame (`LocalSpaceConfig3d` + `set_reference_frame`), always call `controller.on_teleport(new_pose)?` on cutscene cuts, respawn warps, or dash blinks so carried sprint/spin velocities are stripped cleanly with zero particle stretch.
- **Low-bandwidth `BARYXDLT` delta sync, `BARYXREC`/`BARYXSTR` recording & `LiveInspectorServer`**: Pair `DeltaEncoder3d` / `DeltaDecoder3d` (`BARYXDLT` v1, collapsing sleeping scenes to exact 92-byte packets) for high-frequency network replication with `BARYXREC` v1 archives (`WorldRecorder3d` with optional `BXLZ` compression, command streams, and 64-byte `RecordingStepProfile`) or `BARYXSTR` v1 bounded-RAM chunked streams (`StreamingWorldRecorder3d` / `ChunkedRecordingWriter`, decoded via `WorldReplayer3d::from_bytes` under safe-default `RecordingLimits`) and non-blocking `LiveInspectorServer::bind("127.0.0.1:9001")` (`capture_live_frame_3d` + `accept_pending()` + `broadcast_frame(&frame)`) to inspect live desktop/server physics straight from the browser Replayer.

```rust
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
    let d2_before = w2.canonical_digest(DigestMode::ExactInternal)?;
    {
        let mut step = w2.begin_step(1.0 / 60.0)?;
        let _ = step.continue_step()?;
    }
    assert_eq!(w2.canonical_digest(DigestMode::ExactInternal)?, d2_before);
    {
        let mut step = w2.begin_step(1.0 / 60.0)?;
        while step.continue_step()? {}
        step.finish_step()?;
    }

    // 2. 3D RAII pull-stepping + Reelback deep rollback capacity reservation.
    let mut w3 = World3d::new();
    w3.reserve_rollback_capacity(64, 64, 128, 128)?;
    let box_id = w3.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.0, 0.0)))?;
    w3.attach_shape(box_id, ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.4))?)))?;
    {
        let mut step = w3.begin_step(1.0 / 60.0)?;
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
    let mut hair = SoftBodyController3d::register(
        &mut w3,
        1,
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
