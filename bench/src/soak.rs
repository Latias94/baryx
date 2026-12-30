//! Long-horizon multi-minute open-world soak gate (`--gate soak20k` / `--soak-ticks N`).
//!
//! Exercises `World3d` and `World2d` simultaneously under continuous dynamic body churn,
//! streaming static chunk mount/unmount, periodic `shift_origin` rebasing, settled sleeping
//! stacks, active extensions (vehicle, character, ragdoll, softbody), and periodic rollback
//! snapshot capture/restore cycles while asserting 4 flat drift curves between the early
//! `[20%..40%]` and late `[80%..100%]` windows.

use super::*;
use baryx::d2::{
    BodyDesc2d, Box2d, Capsule2d, Circle2d, ConvexPolygon2d, QueryFilter2d, Ray2d, Shape2d,
    ShapeDesc2d, Vec2, World2d, World2dSnapshot,
};
use baryx::foundation::math::{min_f32, sin, sin_cos};
use std::collections::VecDeque;
use std::time::Instant;

#[cfg(feature = "extensions")]
use baryx_character::{CharacterSettings3d, CharacterVirtual3d};
#[cfg(feature = "extensions")]
use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
#[cfg(feature = "extensions")]
use baryx_softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};
#[cfg(feature = "extensions")]
use baryx_vehicle::{
    DifferentialDesc, DifferentialKind, Gear, SteeringSettings, VehicleController3d, VehicleDesc3d,
    VehicleInput, WheelDesc3d,
};

/// Default tick count for `--gate soak20k` (5.5+ minutes at 60 Hz).
pub const DEFAULT_SOAK_TICKS: usize = 20_000;

/// Fast smoke tick count for automated CI integration tests.
pub const SMOKE_SOAK_TICKS: usize = 1_200;

const RAY_BATCH_SIZE: usize = 1_000;
const CHURN_POOL_3D: usize = 24;
const CHURN_POOL_2D: usize = 16;
const CHURN_REPLACE_COUNT: usize = 2;
// Prime periods avoid harmonic resonance with evenly spaced sample checkpoints for any tick count.
const CHURN_PERIOD: usize = 19;
const CHUNK_PERIOD: usize = 37;
const ROLLBACK_PERIOD: usize = 53;
const SHIFT_PERIOD: usize = 61;
const EXTENSION_RECYCLE_PERIOD: usize = 239;
const STEADY_AUDIT_STEPS: usize = 4;

/// Deterministic SplitMix64 generator for reproducible soak churn and query batches.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn f32_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
    fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32_unit()
    }
}

/// Snapshot of drift-curve metrics collected at one soak checkpoint.
#[derive(Clone, Copy, Debug)]
pub struct SoakSample {
    /// Simulation tick at which the checkpoint was taken.
    pub tick: usize,
    /// Progress fraction in `[0.0, 1.0]`.
    pub fraction: f64,
    /// Steady-state heap allocation calls during the pure step/query/snapshot burst.
    pub steady_allocs: usize,
    /// Steady-state heap reallocation calls during the pure step/query/snapshot burst.
    pub steady_reallocs: usize,
    /// Wall duration in microseconds for 1,000 3D raycasts.
    pub ray3d_batch_us: f64,
    /// Wall duration in microseconds for 1,000 2D raycasts.
    pub ray2d_batch_us: f64,
    /// Live 3D body count.
    pub bodies_3d: usize,
    /// Live 2D body count.
    pub bodies_2d: usize,
    /// Peak 3D body slot index observed up to this checkpoint.
    pub max_slot_3d: u32,
    /// Peak 2D body slot index observed up to this checkpoint.
    pub max_slot_2d: u32,
    /// 3D Tier-1 snapshot payload bytes (awake set, contacts, links, extension states).
    pub tier1_bytes_3d: usize,
    /// Active contact manifolds reported by `World3d::step_profile()`.
    pub active_manifolds_3d: usize,
    /// Maximum 3D sleeping stack logical drift in metres.
    pub sleeper_drift_3d_m: f32,
    /// Maximum 2D sleeping stack logical drift in metres.
    pub sleeper_drift_2d_m: f32,
}

/// Structured summary emitted by [`run_soak`].
#[derive(Clone, Debug)]
pub struct SoakReport {
    /// Total main-loop ticks executed.
    pub ticks: usize,
    /// Total 3D dynamic bodies spawned and destroyed during churn.
    pub churn_recycled_3d: usize,
    /// Total 2D dynamic bodies spawned and destroyed during churn.
    pub churn_recycled_2d: usize,
    /// Total streaming static chunk mount/unmount transitions executed.
    pub chunk_rotations: usize,
    /// Total `shift_origin` rebasing operations executed (per world).
    pub origin_shifts: usize,
    /// Total verified rollback capture/restore/replay cycles executed.
    pub rollback_cycles: usize,
    /// Total rollback digest mismatches (must be 0).
    pub rollback_mismatches: usize,
    /// Total steady-state allocations across all post-warmup audit bursts.
    pub total_steady_allocs: usize,
    /// Total steady-state reallocations across all post-warmup audit bursts.
    pub total_steady_reallocs: usize,
    /// Early `[20%..40%]` median 3D 1,000-raycast duration in microseconds.
    pub early_ray3d_median_us: f64,
    /// Late `[80%..100%]` median 3D 1,000-raycast duration in microseconds.
    pub late_ray3d_median_us: f64,
    /// Early `[20%..40%]` median 2D 1,000-raycast duration in microseconds.
    pub early_ray2d_median_us: f64,
    /// Late `[80%..100%]` median 2D 1,000-raycast duration in microseconds.
    pub late_ray2d_median_us: f64,
    /// Peak 3D body count in early window.
    pub early_max_bodies_3d: usize,
    /// Peak 3D body count in late window.
    pub late_max_bodies_3d: usize,
    /// Peak 3D slot index in early window.
    pub early_max_slot_3d: u32,
    /// Peak 3D slot index in late window.
    pub late_max_slot_3d: u32,
    /// Peak 2D slot index in early window.
    pub early_max_slot_2d: u32,
    /// Peak 2D slot index in late window.
    pub late_max_slot_2d: u32,
    /// Peak 3D Tier-1 snapshot bytes in early window.
    pub early_max_tier1_bytes: usize,
    /// Peak 3D Tier-1 snapshot bytes in late window.
    pub late_max_tier1_bytes: usize,
    /// Peak 3D sleeper drift in metres across `[20%..100%]`.
    pub max_sleeper_drift_3d_m: f32,
    /// Peak 2D sleeper drift in metres across `[20%..100%]`.
    pub max_sleeper_drift_2d_m: f32,
    /// Spurious 3D sleeper wake transitions across `[20%..100%]`.
    pub spurious_wakes_3d: usize,
    /// Spurious 2D sleeper wake transitions across `[20%..100%]`.
    pub spurious_wakes_2d: usize,
    /// Whether Curve 1 (zero steady-state allocations) passed.
    pub alloc_flat: bool,
    /// Whether Curve 2 (query latency ratio <= 2.0x) passed.
    pub query_flat: bool,
    /// Whether Curve 3 (memory/slot/contact watermarks bounded) passed.
    pub watermark_flat: bool,
    /// Whether Curve 4 (sleeper drift < 1 mm & zero spurious wakes) passed.
    pub sleeper_flat: bool,
    /// Whether all simulation invariants (zero quarantine, finite states, exact rollback) passed.
    pub simulation_ok: bool,
    /// Checkpoint samples collected across `[20%..100%]`.
    pub samples: Vec<SoakSample>,
}

impl SoakReport {
    /// True iff all four flat drift curves and simulation invariants passed.
    pub fn passed(&self) -> bool {
        self.alloc_flat
            && self.query_flat
            && self.watermark_flat
            && self.sleeper_flat
            && self.simulation_ok
    }
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn make_chunk_blob(logical_origin: Vec3) -> std::sync::Arc<StaticChunkBlob3d> {
    // 2x2 tiled quad terrain block (8 triangles) with gentle ridge for non-trivial ray/collision.
    let mut verts = Vec::with_capacity(9);
    for gz in 0..3 {
        for gx in 0..3 {
            let x = (gx as f32 - 1.0) * 3.0;
            let z = (gz as f32 - 1.0) * 3.0;
            let y = if gx == 1 && gz == 1 { 0.8 } else { 0.25 };
            verts.push(Vec3::new(x, y, z));
        }
    }
    let mut indices = Vec::with_capacity(8);
    for gz in 0..2u32 {
        for gx in 0..2u32 {
            let i00 = gz * 3 + gx;
            let i10 = i00 + 1;
            let i01 = i00 + 3;
            let i11 = i01 + 1;
            indices.push([i00, i01, i10]);
            indices.push([i10, i01, i11]);
        }
    }
    let mesh = TriMesh3d::try_new(verts, indices).unwrap();
    prepare_static_chunk_mesh(
        mesh,
        DVec3::new(
            f64::from(logical_origin.x),
            f64::from(logical_origin.y),
            f64::from(logical_origin.z),
        ),
    )
    .unwrap()
}

fn make_churn_shape_3d(idx: usize) -> ShapeDesc3d {
    let shape = match idx % 4 {
        0 => Shape3d::Box(Box3d::try_new(Vec3::new(0.32, 0.28, 0.30)).unwrap()),
        1 => Shape3d::Sphere(Sphere3d::try_new(0.30).unwrap()),
        2 => Shape3d::Capsule(Capsule3d::try_vertical(0.25, 0.22).unwrap()),
        _ => Shape3d::Cylinder(Cylinder3d::try_new(0.28, 0.24).unwrap()),
    };
    let mut desc = ShapeDesc3d::new(shape);
    desc.friction = 0.55;
    desc.restitution = 0.15;
    desc
}

fn make_churn_shape_2d(idx: usize) -> ShapeDesc2d {
    let shape = match idx % 4 {
        0 => Shape2d::Box(Box2d::try_new(Vec2::new(0.32, 0.28)).unwrap()),
        1 => Shape2d::Circle(Circle2d::try_new(0.30).unwrap()),
        2 => Shape2d::Capsule(Capsule2d::try_vertical(0.25, 0.22).unwrap()),
        _ => {
            let pts = [
                Vec2::new(-0.30, -0.22),
                Vec2::new(0.30, -0.22),
                Vec2::new(0.35, 0.08),
                Vec2::new(0.0, 0.32),
                Vec2::new(-0.35, 0.08),
            ];
            Shape2d::Polygon(ConvexPolygon2d::try_from_points(&pts, 0.0).unwrap())
        }
    };
    let mut desc = ShapeDesc2d::new(shape);
    desc.friction = 0.55;
    desc.restitution = 0.15;
    desc
}

#[cfg(feature = "extensions")]
fn build_vehicle_desc() -> VehicleDesc3d {
    let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)].map(|(x, z)| {
        let mut wheel = WheelDesc3d::new(Vec3::new(x, 0.0, z));
        wheel.steer = z > 0.0;
        wheel
    });
    let mut desc = VehicleDesc3d::new(wheels.into());
    desc.steering = SteeringSettings::Ackermann {
        max_angle: 0.55,
        wheelbase: 2.5,
    };
    desc.differentials.push(DifferentialDesc {
        left: 2,
        right: 3,
        kind: DifferentialKind::Open,
        torque_share: 1.0,
    });
    desc
}

#[cfg(feature = "extensions")]
struct SoakExtensions {
    vehicle_chassis: BodyId,
    vehicle: VehicleController3d,
    vehicle_cones: Vec<(BodyId, Vec3)>,
    character: CharacterVirtual3d,
    character_dir: f32,
    character_commands: CommandBuffer3d,
    character_crates: Vec<(BodyId, Vec3)>,
    ragdoll_asset: RagdollAsset3d,
    ragdoll_pool: RagdollPool3d,
    ragdoll_poses: Vec<BodyPose3d>,
    ragdoll_target: Vec<Transform3>,
    ragdoll_slot: usize,
    ragdoll_props: Vec<(BodyId, Vec3)>,
    softbody: SoftBodyController3d,
    soft_ball: BodyId,
}

#[cfg(feature = "extensions")]
impl SoakExtensions {
    fn capture(&self, bytes: &mut [Vec<u8>; 3]) {
        for b in bytes.iter_mut() {
            b.clear();
        }
        self.character.capture_state(&mut bytes[0]);
        self.ragdoll_pool.capture_state(&mut bytes[1]);
        self.softbody.capture_state(&mut bytes[2]);
    }
    fn restore(&mut self, bytes: &[Vec<u8>; 3]) {
        self.character.restore_state(&bytes[0]).unwrap();
        self.ragdoll_pool.restore_state(&bytes[1]).unwrap();
        self.softbody.restore_state(&bytes[2]).unwrap();
    }
    fn digest(&self) -> [u8; 32] {
        let mut h = baryx::foundation::hash::CanonicalHasher::new("baryx.bench.soak");
        self.character.encode_deterministic(&mut h);
        self.ragdoll_pool.encode_deterministic(&mut h);
        self.softbody.encode_deterministic(&mut h);
        h.finalize()
    }

    fn setup(w: &mut World3d) -> Self {
        // 1. Active vehicle driving a closed 14m-radius circular loop around (70, 0, 0).
        let mut chassis_shape = cube(Vec3::new(0.8, 0.2, 1.45));
        chassis_shape.density = 1200.0 / (8.0 * 0.8 * 0.2 * 1.45);
        let mut chassis_desc = BodyDesc3d::dynamic_at(Vec3::new(84.0, 0.85, 0.0));
        chassis_desc.enable_sleep = false;
        let vehicle_chassis = add(w, chassis_desc, chassis_shape).0;
        let vehicle =
            VehicleController3d::register(w, 101, vehicle_chassis, build_vehicle_desc()).unwrap();

        let mut vehicle_cones = Vec::new();
        // Two low dynamic rumble strips directly ahead of the vehicle's starting wheels so all
        // 4 wheels exercise dynamic support tracking during warmup, plus 4 cones around the loop.
        for dz in [3.2f32, 4.4] {
            let p = Vec3::new(84.0, 0.06, dz);
            let mut strip_shape = cube(Vec3::new(1.8, 0.05, 0.35));
            strip_shape.density = 5.0;
            strip_shape.friction = 0.7;
            let mut bd = BodyDesc3d::dynamic_at(p);
            bd.enable_sleep = false;
            let id = add(w, bd, strip_shape).0;
            vehicle_cones.push((id, p));
        }
        for k in 0..4 {
            let angle = (k as f32) * std::f32::consts::FRAC_PI_2 + 0.55;
            let (s, c) = sin_cos(angle);
            let p = Vec3::new(70.0 + 14.0 * c, 0.35, 14.0 * s);
            let mut cone_shape =
                ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.35, 0.22).unwrap()));
            cone_shape.density = 0.25;
            cone_shape.friction = 0.5;
            let mut bd = BodyDesc3d::dynamic_at(p);
            bd.enable_sleep = false;
            let id = add(w, bd, cone_shape).0;
            vehicle_cones.push((id, p));
        }

        // 2. Active CharacterVirtual3d patrolling X in [-8, 8] at Z = 26, pushing crates.
        let character =
            CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-6.0, 0.9, 26.0))
                .unwrap();
        let mut character_crates = Vec::new();
        for x in [-2.0f32, 2.0] {
            let p = Vec3::new(x, 0.4, 26.0);
            let mut crate_shape = cube(Vec3::splat(0.4));
            crate_shape.density = 0.5;
            crate_shape.friction = 0.5;
            let mut bd = BodyDesc3d::dynamic_at(p);
            bd.enable_sleep = false;
            let id = add(w, bd, crate_shape).0;
            character_crates.push((id, p));
        }

        // 3. Active RagdollPool3d in (24, 1.35, 26) interacting with dynamic props.
        let ragdoll_asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(
            Vec3::new(24.0, 1.35, 26.0),
            Quat::from_axis_angle(Vec3::X, 0.18),
        );
        let mut ragdoll_pool = RagdollPool3d::new(w, ragdoll_asset.clone(), 1, origin).unwrap();
        let mut ragdoll_poses = vec![origin; ragdoll_asset.bones().len()];
        ragdoll_asset
            .write_bind_poses(origin, &mut ragdoll_poses)
            .unwrap();
        let ragdoll_target: Vec<Transform3> =
            ragdoll_asset.bones().iter().map(|b| b.bind_pose).collect();
        let ragdoll_slot = ragdoll_pool
            .spawn(
                w,
                RagdollMode::ActiveDrive {
                    stiffness: 40.0,
                    damping: 4.0,
                    max_torque: 50.0,
                },
                &ragdoll_poses,
                &ragdoll_poses,
                DT,
            )
            .unwrap();
        if let Some(inst) = ragdoll_pool.instance(ragdoll_slot) {
            for &bid in inst.body_ids() {
                w.set_body_can_sleep(bid, false).unwrap();
            }
        }
        ragdoll_pool
            .set_active_target(ragdoll_slot, &ragdoll_target)
            .unwrap();

        let mut ragdoll_props = Vec::new();
        for dx in [-0.7f32, 0.7] {
            let p = Vec3::new(24.0 + dx, 0.35, 26.0);
            let mut prop = sphere(0.32);
            prop.density = 0.8;
            let mut bd = BodyDesc3d::dynamic_at(p);
            bd.enable_sleep = false;
            let id = add(w, bd, prop).0;
            ragdoll_props.push((id, p));
        }

        // 4. Active SoftBodyController3d cloth hammock at (-24, 1.5, 26) + dynamic ball.
        let soft_asset = SoftBodyAsset3d::cloth_grid(7, 7, 0.25, 0.015, 1e-5, 0.002).unwrap();
        let soft_pose = BodyPose3d::new(
            Vec3::new(-24.75, 1.5, 26.75),
            Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2),
        );
        let soft_cfg = SoftBodyConfig3d {
            gravity_scale: 0.2,
            iterations: 3,
            restitution: 0.2,
            ..Default::default()
        };
        let mut softbody = SoftBodyController3d::new(soft_asset, soft_pose, soft_cfg).unwrap();
        let initial_particles = softbody.particle_positions().to_vec();
        for (k, &p) in initial_particles.iter().enumerate() {
            let row = k / 7;
            let col = k % 7;
            if row == 0 || row == 6 || col == 0 || col == 6 {
                softbody.set_particle_pin(k, p).unwrap();
            }
        }
        let mut ball_shape = sphere(0.22);
        ball_shape.density = 2.0;
        let mut ball_desc = BodyDesc3d::dynamic_at(Vec3::new(-24.0, 2.3, 26.0));
        ball_desc.enable_sleep = false;
        let soft_ball = add(w, ball_desc, ball_shape).0;

        Self {
            vehicle_chassis,
            vehicle,
            vehicle_cones,
            character,
            character_dir: 1.0,
            character_commands: CommandBuffer3d::default(),
            character_crates,
            ragdoll_asset,
            ragdoll_pool,
            ragdoll_poses,
            ragdoll_target,
            ragdoll_slot,
            ragdoll_props,
            softbody,
            soft_ball,
        }
    }

    fn prepare_and_step(&mut self, w: &mut World3d, origin_offset: Vec3) {
        // Vehicle closed-loop steering around circle centered at logical (70, 0, 0), R = 14m.
        let tf = w.body_transform(self.vehicle_chassis).unwrap();
        let (linvel, _) = w.body_velocity(self.vehicle_chassis).unwrap();
        let log_p = tf.p + origin_offset;
        let rel = Vec3::new(log_p.x - 70.0, 0.0, log_p.z);
        let dist = max_f32(rel.length(), 0.1);
        let radial = rel * (1.0 / dist);
        // Counter-clockwise tangent in XZ plane.
        let tangent = Vec3::new(-radial.z, 0.0, radial.x);
        let radial_corr = (14.0 - dist) * 0.12;
        let desired_dir = (tangent + radial * radial_corr).normalize_or_zero();
        let fwd = tf.q.rotate(Vec3::Z);
        let right = tf.q.rotate(Vec3::X);
        let lateral_err = desired_dir.dot(right);
        let steer = min_f32(max_f32(lateral_err * 0.9, -0.45), 0.45);
        let fwd_speed = linvel.dot(fwd);
        let (throttle, brake) = if fwd_speed < 5.5 {
            (0.38, 0.0)
        } else if fwd_speed > 7.5 {
            (0.0, 0.2)
        } else {
            (0.12, 0.0)
        };
        self.vehicle
            .prepare_step(
                w,
                DT,
                VehicleInput {
                    throttle,
                    brake,
                    steer,
                    gear: Some(Gear::Forward(1)),
                    ..Default::default()
                },
            )
            .unwrap();

        // Character patrol between logical X in [-8, 8] at Z = 26.
        let char_log = self.character.position() + origin_offset;
        if char_log.x > 7.5 {
            self.character_dir = -1.0;
        } else if char_log.x < -7.5 {
            self.character_dir = 1.0;
        }
        let z_corr = min_f32(max_f32((26.0 - char_log.z) * 1.5, -1.5), 1.5);
        self.character
            .set_relative_velocity(Vec3::new(self.character_dir * 2.2, 0.0, z_corr))
            .unwrap();
        self.character_commands.clear(w.step_index());
        let query = w.sync_queries().unwrap();
        self.character
            .update(DT, -Vec3::Y * 9.81, &query, &mut self.character_commands)
            .unwrap();
        let _ = self.character.stick_to_floor(&query).unwrap();
        w.apply_batch_ordered(std::slice::from_mut(&mut self.character_commands))
            .unwrap();

        // Ragdoll (smooth deterministic elbow drive keyed by step_index so rollback stays bit-exact)
        // + SoftBody preparation.
        if self.ragdoll_target.len() > 5 {
            let phase = (w.step_index() as f32) * 0.06;
            self.ragdoll_target[5].q = Quat::from_axis_angle(Vec3::X, -0.45 + 0.35 * sin(phase));
            self.ragdoll_pool
                .set_active_target(self.ragdoll_slot, &self.ragdoll_target)
                .unwrap();
        }
        self.ragdoll_pool.prepare_step(w, DT).unwrap();
        self.softbody.prepare_step(w, DT, &InlineScheduler).unwrap();

        // Single unified world step with ragdoll self-collision filter.
        w.step_with_filter(DT, &InlineScheduler, &self.ragdoll_pool.collision_filter())
            .unwrap();
    }

    fn recycle_interactions(&mut self, w: &mut World3d, origin_offset: Vec3, cycle: usize) {
        // Re-park and re-spawn ragdoll slot with varying target pose so it continuously
        // exercises active joint drives & dynamic prop interactions.
        let _ = self.ragdoll_pool.park(w, self.ragdoll_slot);
        let yaw = ((cycle % 8) as f32) * 0.4;
        let pose = BodyPose3d::new(
            Vec3::new(24.0, 1.35, 26.0) - origin_offset,
            Quat::from_axis_angle(Vec3::Y, yaw) * Quat::from_axis_angle(Vec3::X, 0.18),
        );
        self.ragdoll_asset
            .write_bind_poses(pose, &mut self.ragdoll_poses)
            .unwrap();
        let mode = RagdollMode::ActiveDrive {
            stiffness: 40.0 + ((cycle % 3) as f32) * 10.0,
            damping: 4.0,
            max_torque: 50.0,
        };
        let slot = self
            .ragdoll_pool
            .spawn(w, mode, &self.ragdoll_poses, &self.ragdoll_poses, DT)
            .unwrap();
        self.ragdoll_slot = slot;
        if let Some(inst) = self.ragdoll_pool.instance(slot) {
            for &bid in inst.body_ids() {
                w.set_body_can_sleep(bid, false).unwrap();
            }
        }
        self.ragdoll_pool
            .set_active_target(slot, &self.ragdoll_target)
            .unwrap();

        // Re-drop softbody ball onto cloth hammock.
        w.set_body_transform(
            self.soft_ball,
            Vec3::new(-24.0, 2.35, 26.0) - origin_offset,
            Quat::IDENTITY,
        )
        .unwrap();
        w.set_body_linear_velocity(self.soft_ball, Vec3::ZERO)
            .unwrap();
        w.set_body_angular_velocity(self.soft_ball, Vec3::ZERO)
            .unwrap();

        // Keep crates, props, and cones inside their zones.
        for &(id, home) in self
            .character_crates
            .iter()
            .chain(&self.ragdoll_props)
            .chain(&self.vehicle_cones)
        {
            if let Some(tf) = w.body_transform(id) {
                let log_p = tf.p + origin_offset;
                if (log_p - home).length() > 6.0 || log_p.y < -1.0 {
                    w.set_body_transform(id, home - origin_offset, Quat::IDENTITY)
                        .unwrap();
                    w.set_body_linear_velocity(id, Vec3::ZERO).unwrap();
                    w.set_body_angular_velocity(id, Vec3::ZERO).unwrap();
                }
            }
        }
    }

    fn verify_finite(&mut self, w: &World3d) -> bool {
        let mut ok = finite(w, self.vehicle_chassis) && finite(w, self.soft_ball);
        ok &= self.character.position().is_finite()
            && self.character.linear_velocity().is_finite()
            && self.character.rotation().is_finite();
        ok &= self
            .softbody
            .particle_positions()
            .iter()
            .all(|p| p.is_finite());
        ok &= self
            .softbody
            .particle_velocities()
            .iter()
            .all(|v| v.is_finite());
        if let Some(inst) = self.ragdoll_pool.instance(self.ragdoll_slot) {
            ok &= inst.body_ids().iter().all(|&id| finite(w, id));
        }
        ok
    }
}

/// Execute the long-horizon open-world soak gate across `World3d` and `World2d`.
///
/// Must run in an isolated process/test when verifying `CountingSystem` allocations.
pub fn run_soak(ticks: usize, mode: SimdMode) -> SoakReport {
    let ticks = ticks.max(200);
    let warmup_end = ticks / 5; // 20%
    let early_end = (ticks * 2) / 5; // 40%
    let late_start = (ticks * 4) / 5; // 80%

    // Choose 20 evenly spaced sample checkpoints across [warmup_end..ticks].
    let sample_count = 20usize;
    let span = ticks - warmup_end;
    let mut checkpoints = Vec::with_capacity(sample_count);
    for i in 0..sample_count {
        let t = warmup_end + ((i + 1) * span) / sample_count;
        let t = t.min(ticks);
        if checkpoints.last().copied() != Some(t) {
            checkpoints.push(t);
        }
    }

    let mut rng = SplitMix64::new(0x50AC_2026_0001_u64);

    // --- Setup World3d ---
    let mut w3 = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            simd_mode: mode,
            enable_sleeping: true,
            ..Default::default()
        },
    )
    .unwrap();
    // Large static floor covering all zones [-120..120].
    add(
        &mut w3,
        BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)),
        cube(Vec3::new(140.0, 0.5, 140.0)),
    );
    // Rollback snapshot rings / slots (keep total live World3d snapshots <= 9 to stay
    // comfortably below `reserve_rollback_capacity`'s 17-directory CoW budget across
    // repeated `shift_origin` and sleeping-island updates).
    let mut ring_3d = RollbackRing::<World3dSnapshot>::try_with_capacity(8).unwrap();
    let mut audit_snap_3d = World3dSnapshot::default();
    let mut snap_2d = World2dSnapshot::default();

    // Tall containment curbs around the 3D churn pad [-12..12] x [-12..12].
    for (p, h) in [
        (Vec3::new(0.0, 2.0, -12.5), Vec3::new(12.5, 2.0, 0.5)),
        (Vec3::new(0.0, 2.0, 12.5), Vec3::new(12.5, 2.0, 0.5)),
        (Vec3::new(-12.5, 2.0, 0.0), Vec3::new(0.5, 2.0, 12.5)),
        (Vec3::new(12.5, 2.0, 0.0), Vec3::new(0.5, 2.0, 12.5)),
    ] {
        add(&mut w3, BodyDesc3d::static_at(p), cube(h));
    }

    // Prime World3d's lazy solver/island/color-bucket/anisotropic-MassExtra scratch buffers
    // and snapshot contact capacities well above steady-state peaks with a dense resting
    // 4x4x3 (48-box) anisotropic lattice, then destroy them before spawning permanent actors.
    {
        let aniso = cube(Vec3::new(0.48, 0.44, 0.52));
        let mut prime = Vec::with_capacity(48);
        for ly in 0..3 {
            for lz in 0..4 {
                for lx in 0..4 {
                    let p = Vec3::new(
                        -1.5 + (lx as f32) * 0.97,
                        0.44 + (ly as f32) * 0.89,
                        -1.5 + (lz as f32) * 1.05,
                    );
                    let mut b = BodyDesc3d::dynamic_at(p);
                    b.enable_sleep = false;
                    prime.push(add(&mut w3, b, aniso.clone()).0);
                }
            }
        }
        for _ in 0..8 {
            w3.step(DT).unwrap();
        }
        w3.capture_snapshot(&mut audit_snap_3d);
        for slot_idx in 0..8 {
            w3.capture_snapshot(ring_3d.capture_slot_for_step(slot_idx));
        }
        for id in prime {
            w3.destroy_body(id).unwrap();
        }
    }

    // Zone 1: 4 independent 5-high sleeping stacks (20 bodies) isolated in X in [-46, -28].
    let mut sleepers_3d: Vec<(BodyId, Vec3)> = Vec::with_capacity(20);
    for s in 0..4 {
        let x = -46.0 + (s as f32) * 6.0;
        let z = if s % 2 == 0 { -4.0 } else { 4.0 };
        for layer in 0..5 {
            let p = Vec3::new(x, 0.5 + layer as f32, z);
            let mut b = BodyDesc3d::dynamic_at(p);
            b.enable_sleep = true;
            let mut sh = unit();
            sh.friction = 0.7;
            sh.restitution = 0.0;
            let id = add(&mut w3, b, sh).0;
            sleepers_3d.push((id, p));
        }
    }

    // Zone 2: Initial dynamic churn ring (24 bodies).
    let mut churn_3d: VecDeque<BodyId> = VecDeque::with_capacity(CHURN_POOL_3D);
    let mut spawn_seq_3d = 0usize;
    let mut max_slot_3d = 0u32;
    for _ in 0..CHURN_POOL_3D {
        let p = Vec3::new(
            rng.range_f32(-8.0, 8.0),
            rng.range_f32(1.0, 5.0),
            rng.range_f32(-8.0, 8.0),
        );
        let mut b = BodyDesc3d::dynamic_at(p);
        b.enable_sleep = false;
        b.linear_velocity = Vec3::new(rng.range_f32(-1.0, 1.0), 0.0, rng.range_f32(-1.0, 1.0));
        let id = add(&mut w3, b, make_churn_shape_3d(spawn_seq_3d)).0;
        spawn_seq_3d += 1;
        max_slot_3d = max_slot_3d.max(id.index);
        churn_3d.push_back(id);
    }

    // Zone 3: 6 pre-prepared streaming static chunk blobs, keep 3 mounted & rotate continuously.
    let chunk_origins = [
        Vec3::new(22.0, 0.0, -8.0),
        Vec3::new(30.0, 0.0, -8.0),
        Vec3::new(38.0, 0.0, -8.0),
        Vec3::new(22.0, 0.0, 8.0),
        Vec3::new(30.0, 0.0, 8.0),
        Vec3::new(38.0, 0.0, 8.0),
    ];
    let chunk_blobs: Vec<_> = chunk_origins.iter().map(|&o| make_chunk_blob(o)).collect();
    let mut chunk_revision = 1u64;
    let mut active_chunk_keys: VecDeque<usize> = VecDeque::with_capacity(3);
    for (idx, blob) in chunk_blobs.iter().enumerate().take(3) {
        let key = idx as u64 + 1;
        w3.queue_static_chunk_mount(w3.step_index(), key, chunk_revision, blob.clone())
            .unwrap();
        chunk_revision += 1;
        active_chunk_keys.push_back(idx);
    }
    w3.commit_static_chunks().unwrap();
    let mut next_chunk_idx = 3usize;

    // Zone 4: Active extensions (Vehicle, Character, Ragdoll, SoftBody).
    #[cfg(feature = "extensions")]
    let mut ext = SoakExtensions::setup(&mut w3);
    #[cfg(feature = "extensions")]
    let mut host = Default::default();

    // Pre-reserve rollback & CoW page pools with generous headroom so steady-state
    // step / sleep-transition / snapshot / restore windows recycle from pools with 0 allocs.
    let base_bodies_3d = w3.body_count();
    w3.reserve_rollback_capacity(base_bodies_3d + 96, base_bodies_3d + 160, 4096, 512)
        .unwrap();

    // --- Setup World2d ---
    let mut w2 = World2d::try_with_config(
        Vec2::new(0.0, -9.81),
        SolverConfig {
            simd_mode: mode,
            enable_sleeping: true,
            ..Default::default()
        },
    )
    .unwrap();
    let floor2 = w2
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w2.attach_shape(
        floor2,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(120.0, 0.5)).unwrap())),
    )
    .unwrap();
    // Static bumper walls isolating the 2D churn zone [-12, 12] from sleepers at [-44, -26].
    for x in [-13.0f32, 13.0] {
        let wall = w2
            .create_body(BodyDesc2d::static_at(Vec2::new(x, 3.0)))
            .unwrap();
        w2.attach_shape(
            wall,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 3.5)).unwrap())),
        )
        .unwrap();
    }
    let mut sleepers_2d: Vec<(BodyId, Vec2)> = Vec::with_capacity(20);
    for s in 0..4 {
        let x = -44.0 + (s as f32) * 5.0;
        for layer in 0..5 {
            let p = Vec2::new(x, 0.5 + layer as f32);
            let mut b = BodyDesc2d::dynamic_at(p);
            b.enable_sleep = true;
            let id = w2.create_body(b).unwrap();
            let mut sh = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap()));
            sh.friction = 0.7;
            sh.restitution = 0.0;
            w2.attach_shape(id, sh).unwrap();
            sleepers_2d.push((id, p));
        }
    }
    let mut churn_2d: VecDeque<BodyId> = VecDeque::with_capacity(CHURN_POOL_2D);
    let mut spawn_seq_2d = 0usize;
    let mut max_slot_2d = 0u32;
    for _ in 0..CHURN_POOL_2D {
        let p = Vec2::new(rng.range_f32(-9.0, 9.0), rng.range_f32(1.0, 5.5));
        let mut b = BodyDesc2d::dynamic_at(p);
        b.enable_sleep = false;
        b.linear_velocity = Vec2::new(rng.range_f32(-1.0, 1.0), 0.0);
        let id = w2.create_body(b).unwrap();
        w2.attach_shape(id, make_churn_shape_2d(spawn_seq_2d))
            .unwrap();
        spawn_seq_2d += 1;
        max_slot_2d = max_slot_2d.max(id.index);
        churn_2d.push_back(id);
    }

    // Prime World2d's lazy solver/contact scratch buffers above steady-state peak contacts.
    {
        let mut temp_2d = Vec::with_capacity(24);
        for ly in 0..4 {
            for lx in 0..6 {
                let p = Vec2::new(-2.5 + (lx as f32) * 1.005, 0.5 + (ly as f32) * 1.005);
                let mut b = BodyDesc2d::dynamic_at(p);
                b.enable_sleep = false;
                let id = w2.create_body(b).unwrap();
                w2.attach_shape(
                    id,
                    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
                )
                .unwrap();
                temp_2d.push(id);
            }
        }
        for _ in 0..8 {
            w2.step_with_scheduler(DT, &InlineScheduler).unwrap();
        }
        w2.capture_snapshot(&mut snap_2d);
        for id in temp_2d {
            w2.destroy_body(id).unwrap();
        }
    }

    // Pre-generate deterministic 1,000-ray logical query batches (3D & 2D).
    let mut rays_3d: Vec<(Vec3, Vec3, f32)> = Vec::with_capacity(RAY_BATCH_SIZE);
    for i in 0..RAY_BATCH_SIZE {
        let (ox, oy, oz, dx, dy, dz) = match i % 4 {
            0 => (
                // Aimed over sleeping stacks
                rng.range_f32(-48.0, -26.0),
                12.0,
                rng.range_f32(-6.0, 6.0),
                rng.range_f32(-0.1, 0.1),
                -1.0,
                rng.range_f32(-0.1, 0.1),
            ),
            1 => (
                // Aimed over churn pad
                rng.range_f32(-10.0, 10.0),
                12.0,
                rng.range_f32(-10.0, 10.0),
                rng.range_f32(-0.2, 0.2),
                -1.0,
                rng.range_f32(-0.2, 0.2),
            ),
            2 => (
                // Aimed over streaming static chunks
                rng.range_f32(19.0, 41.0),
                10.0,
                rng.range_f32(-11.0, 11.0),
                rng.range_f32(-0.15, 0.15),
                -1.0,
                rng.range_f32(-0.15, 0.15),
            ),
            _ => (
                // Aimed over extension lanes
                rng.range_f32(-26.0, 86.0),
                12.0,
                rng.range_f32(-16.0, 28.0),
                rng.range_f32(-0.15, 0.15),
                -1.0,
                rng.range_f32(-0.15, 0.15),
            ),
        };
        let dir = Vec3::new(dx, dy, dz).normalize_or_zero();
        rays_3d.push((Vec3::new(ox, oy, oz), dir, 30.0));
    }

    let mut rays_2d: Vec<(Vec2, Vec2, f32)> = Vec::with_capacity(RAY_BATCH_SIZE);
    for i in 0..RAY_BATCH_SIZE {
        let ox = if i % 2 == 0 {
            rng.range_f32(-46.0, -26.0)
        } else {
            rng.range_f32(-11.0, 11.0)
        };
        let dir = Vec2::new(rng.range_f32(-0.2, 0.2), -1.0).normalize_or_zero();
        rays_2d.push((Vec2::new(ox, 12.0), dir, 30.0));
    }

    // Exact dyadic shift deltas so repeated origin rebasing stays bounded & rounding-free.
    let shift_cycle_3d = [
        Vec3::new(8.0, 0.0, 4.0),
        Vec3::new(4.0, 0.0, -8.0),
        Vec3::new(-8.0, 0.0, -4.0),
        Vec3::new(-4.0, 0.0, 8.0),
    ];
    let shift_cycle_2d = [
        Vec2::new(8.0, 0.0),
        Vec2::new(4.0, 0.0),
        Vec2::new(-8.0, 0.0),
        Vec2::new(-4.0, 0.0),
    ];
    let mut origin_offset_3d = Vec3::ZERO;
    let mut origin_offset_2d = Vec2::ZERO;
    let mut shift_idx = 0usize;

    // Telemetry counters.
    let mut churn_recycled_3d = 0usize;
    let mut churn_recycled_2d = 0usize;
    let mut chunk_rotations = 0usize;
    let mut origin_shifts = 0usize;
    let mut rollback_cycles = 0usize;
    let mut rollback_mismatches = 0usize;
    let mut simulation_ok = true;
    let mut sleepers_locked = false;
    let mut sleeper_refs_3d: Vec<Vec3> = Vec::with_capacity(sleepers_3d.len());
    let mut sleeper_refs_2d: Vec<Vec2> = Vec::with_capacity(sleepers_2d.len());
    let mut max_sleeper_drift_3d_m = 0.0f32;
    let mut max_sleeper_drift_2d_m = 0.0f32;
    let mut spurious_wakes_3d = 0usize;
    let mut spurious_wakes_2d = 0usize;
    let mut samples: Vec<SoakSample> = Vec::with_capacity(checkpoints.len());
    let mut next_cp = 0usize;

    let step_both = |w3: &mut World3d,
                     w2: &mut World2d,
                     #[cfg(feature = "extensions")] ext: &mut SoakExtensions,
                     origin_offset_3d: Vec3| {
        #[cfg(feature = "extensions")]
        ext.prepare_and_step(w3, origin_offset_3d);
        #[cfg(not(feature = "extensions"))]
        {
            let _ = origin_offset_3d;
            w3.step(DT).unwrap();
        }
        w2.step_with_scheduler(DT, &InlineScheduler).unwrap();
    };

    // Pre-warm snapshot slots & query caches once before the main loop.
    w3.capture_snapshot(&mut audit_snap_3d);
    w2.capture_snapshot(&mut snap_2d);
    for slot_idx in 0..8 {
        w3.capture_snapshot(ring_3d.capture_slot_for_step(slot_idx));
    }

    for t in 1..=ticks {
        let near_checkpoint = checkpoints
            .get(next_cp)
            .is_some_and(|&cp| t <= cp && cp - t <= 2);

        // --- 1. Periodic dynamic body spawn/destroy churn ---
        if !near_checkpoint && t % CHURN_PERIOD == 0 {
            for _ in 0..CHURN_REPLACE_COUNT {
                if let Some(old) = churn_3d.pop_front() {
                    w3.destroy_body(old).unwrap();
                }
                let log_p = Vec3::new(
                    rng.range_f32(-8.0, 8.0),
                    rng.range_f32(2.0, 5.0),
                    rng.range_f32(-8.0, 8.0),
                );
                let mut b = BodyDesc3d::dynamic_at(log_p - origin_offset_3d);
                b.enable_sleep = false;
                b.linear_velocity =
                    Vec3::new(rng.range_f32(-1.2, 1.2), 0.0, rng.range_f32(-1.2, 1.2));
                let id = add(&mut w3, b, make_churn_shape_3d(spawn_seq_3d)).0;
                spawn_seq_3d += 1;
                max_slot_3d = max_slot_3d.max(id.index);
                churn_3d.push_back(id);
                churn_recycled_3d += 1;

                if let Some(old2) = churn_2d.pop_front() {
                    w2.destroy_body(old2).unwrap();
                }
                let log_p2 = Vec2::new(rng.range_f32(-9.0, 9.0), rng.range_f32(2.0, 5.5));
                let mut b2 = BodyDesc2d::dynamic_at(log_p2 - origin_offset_2d);
                b2.enable_sleep = false;
                b2.linear_velocity = Vec2::new(rng.range_f32(-1.2, 1.2), 0.0);
                let id2 = w2.create_body(b2).unwrap();
                w2.attach_shape(id2, make_churn_shape_2d(spawn_seq_2d))
                    .unwrap();
                spawn_seq_2d += 1;
                max_slot_2d = max_slot_2d.max(id2.index);
                churn_2d.push_back(id2);
                churn_recycled_2d += 1;
            }
        }

        // --- 2. Periodic streaming static chunk mount/unmount (World3d) ---
        if !near_checkpoint && t % CHUNK_PERIOD == 0 {
            let tick_now = w3.step_index();
            if let Some(old_idx) = active_chunk_keys.pop_front() {
                w3.queue_static_chunk_unmount(tick_now, old_idx as u64 + 1, chunk_revision)
                    .unwrap();
                chunk_revision += 1;
            }
            let mount_idx = next_chunk_idx % chunk_blobs.len();
            next_chunk_idx += 1;
            // Construct chunk positioned relative to current world origin.
            let blob = if origin_offset_3d == Vec3::ZERO {
                chunk_blobs[mount_idx].clone()
            } else {
                make_chunk_blob(chunk_origins[mount_idx] - origin_offset_3d)
            };
            w3.queue_static_chunk_mount(tick_now, mount_idx as u64 + 1, chunk_revision, blob)
                .unwrap();
            chunk_revision += 1;
            w3.commit_static_chunks().unwrap();
            active_chunk_keys.push_back(mount_idx);
            chunk_rotations += 1;
        }

        // --- 3. Periodic shift_origin rebasing ---
        if !near_checkpoint && t % SHIFT_PERIOD == 0 {
            let d3 = shift_cycle_3d[shift_idx % shift_cycle_3d.len()];
            let d2 = shift_cycle_2d[shift_idx % shift_cycle_2d.len()];
            shift_idx += 1;
            w3.shift_origin(d3).unwrap();
            #[cfg(feature = "extensions")]
            {
                ext.character.shift_origin(d3).unwrap();
                ext.ragdoll_pool.shift_origin(d3).unwrap();
                ext.vehicle.shift_origin(&mut w3, d3).unwrap();
                ext.softbody.shift_origin(d3).unwrap();
            }
            w2.shift_origin(d2).unwrap();
            origin_offset_3d += d3;
            origin_offset_2d += d2;
            origin_shifts += 1;
        }

        // --- 4. Periodic extension prop/ragdoll recycle ---
        #[cfg(feature = "extensions")]
        if !near_checkpoint && t % EXTENSION_RECYCLE_PERIOD == 0 {
            ext.recycle_interactions(&mut w3, origin_offset_3d, t / EXTENSION_RECYCLE_PERIOD);
        }

        // --- 5. Advance simulation one fixed tick ---
        step_both(
            &mut w3,
            &mut w2,
            #[cfg(feature = "extensions")]
            &mut ext,
            origin_offset_3d,
        );
        simulation_ok &= w3.events().quarantined.is_empty() && w2.events().quarantined.is_empty();
        #[cfg(feature = "extensions")]
        {
            simulation_ok &= ext.verify_finite(&w3);
        }

        // --- 6. Periodic rollback capture/restore + bit-exact replay verification ---
        if !near_checkpoint && t % ROLLBACK_PERIOD == 0 {
            let cap_tick = w3.step_index();
            w3.capture_snapshot(ring_3d.capture_slot_for_step(cap_tick));
            w2.capture_snapshot(&mut snap_2d);
            // Save character patrol sign (host-side AI input outside physics).
            #[cfg(feature = "extensions")]
            let saved_dir = {
                ext.capture(&mut host);
                ext.character_dir
            };

            for _ in 0..2 {
                step_both(
                    &mut w3,
                    &mut w2,
                    #[cfg(feature = "extensions")]
                    &mut ext,
                    origin_offset_3d,
                );
            }
            let d3_first = digest(&w3);
            #[cfg(feature = "extensions")]
            let d3_first = (d3_first, ext.digest());
            let d2_first = w2.state_digest(DigestMode::ExactInternal).unwrap();

            w3.restore_snapshot(ring_3d.find_step(cap_tick).unwrap())
                .unwrap();
            w2.restore_snapshot(&snap_2d).unwrap();
            #[cfg(feature = "extensions")]
            {
                ext.character_dir = saved_dir;
                ext.restore(&host);
            }

            for _ in 0..2 {
                step_both(
                    &mut w3,
                    &mut w2,
                    #[cfg(feature = "extensions")]
                    &mut ext,
                    origin_offset_3d,
                );
            }
            let d3_second = digest(&w3);
            #[cfg(feature = "extensions")]
            let d3_second = (d3_second, ext.digest());
            let d2_second = w2.state_digest(DigestMode::ExactInternal).unwrap();
            if d3_first != d3_second || d2_first != d2_second {
                rollback_mismatches += 1;
            }
            rollback_cycles += 1;
        }

        // --- 7. Lock sleeper references at warmup boundary & check sleeper stability ---
        if t == warmup_end {
            // Confirm all sleepers settled before locking reference poses.
            sleeper_refs_3d.clear();
            for &(id, _) in &sleepers_3d {
                let awake = w3.is_body_awake(id);
                if awake != Some(false) {
                    spurious_wakes_3d += 1;
                }
                let p_log = w3.body_transform(id).unwrap().p + origin_offset_3d;
                sleeper_refs_3d.push(p_log);
            }
            sleeper_refs_2d.clear();
            for &(id, _) in &sleepers_2d {
                let awake = w2.is_body_awake(id);
                if awake != Some(false) {
                    spurious_wakes_2d += 1;
                }
                let p_log = w2.body_transform(id).unwrap().p + origin_offset_2d;
                sleeper_refs_2d.push(p_log);
            }
            // Warm up snapshot slots & raycast paths once at warmup end so internal buffers
            // reflect full steady-state high-water capacity before Curve 1 measurements begin.
            w3.capture_snapshot(&mut audit_snap_3d);
            w3.restore_snapshot(&audit_snap_3d).unwrap();
            w2.capture_snapshot(&mut snap_2d);
            w2.restore_snapshot(&snap_2d).unwrap();
            for &(o, dir, max_t) in &rays_3d {
                let _ = w3
                    .cast_ray(
                        Ray3d {
                            origin: o - origin_offset_3d,
                            dir,
                            max_t,
                        },
                        QueryFilter3d::ALL,
                    )
                    .unwrap();
            }
            for &(o, dir, max_t) in &rays_2d {
                let _ = w2
                    .cast_ray(
                        Ray2d {
                            origin: o - origin_offset_2d,
                            dir,
                            max_t,
                        },
                        QueryFilter2d::ALL,
                    )
                    .unwrap();
            }
            sleepers_locked = true;
        } else if sleepers_locked {
            for (&(id, _), &ref_p) in sleepers_3d.iter().zip(&sleeper_refs_3d) {
                if w3.is_body_awake(id) != Some(false) {
                    spurious_wakes_3d += 1;
                }
                let p_log = w3.body_transform(id).unwrap().p + origin_offset_3d;
                let drift = (p_log - ref_p).length();
                if drift.is_finite() {
                    max_sleeper_drift_3d_m = max_f32(max_sleeper_drift_3d_m, drift);
                } else {
                    simulation_ok = false;
                }
            }
            for (&(id, _), &ref_p) in sleepers_2d.iter().zip(&sleeper_refs_2d) {
                if w2.is_body_awake(id) != Some(false) {
                    spurious_wakes_2d += 1;
                }
                let p_log = w2.body_transform(id).unwrap().p + origin_offset_2d;
                let drift = (p_log - ref_p).length();
                if drift.is_finite() {
                    max_sleeper_drift_2d_m = max_f32(max_sleeper_drift_2d_m, drift);
                } else {
                    simulation_ok = false;
                }
            }
        }

        // --- 8. Checkpoint sampling: pure steady-state zero-alloc burst + raycast latency ---
        if checkpoints.get(next_cp).copied() == Some(t) {
            next_cp += 1;
            // Synchronize snapshot capacities once right outside the alloc audit if a prior
            // topology/churn mutation increased active pairs, then measure strictly pure
            // step / snapshot / restore / raycast work.
            w3.capture_snapshot(&mut audit_snap_3d);
            #[cfg(feature = "extensions")]
            ext.capture(&mut host);
            w2.capture_snapshot(&mut snap_2d);
            let mut hits_3d = 0usize;
            let mut hits_2d = 0usize;

            let before_alloc = ALLOCATOR.counts();
            // Pure 3D step burst.
            for _ in 0..STEADY_AUDIT_STEPS {
                #[cfg(feature = "extensions")]
                ext.prepare_and_step(&mut w3, origin_offset_3d);
                #[cfg(not(feature = "extensions"))]
                w3.step(DT).unwrap();
            }
            // Pure 2D step burst.
            for _ in 0..STEADY_AUDIT_STEPS {
                w2.step_with_scheduler(DT, &InlineScheduler).unwrap();
            }
            // Pure snapshot capture + restore cycle on both worlds.
            w3.capture_snapshot(&mut audit_snap_3d);
            w3.restore_snapshot(&audit_snap_3d).unwrap();
            #[cfg(feature = "extensions")]
            {
                ext.capture(&mut host);
                ext.restore(&host);
            }
            w2.capture_snapshot(&mut snap_2d);
            w2.restore_snapshot(&snap_2d).unwrap();

            // Pure 1,000-raycast latency batch (3D).
            let t0_3d = Instant::now();
            for &(o, dir, max_t) in &rays_3d {
                if w3
                    .cast_ray(
                        Ray3d {
                            origin: o - origin_offset_3d,
                            dir,
                            max_t,
                        },
                        QueryFilter3d::ALL,
                    )
                    .unwrap()
                    .is_some()
                {
                    hits_3d += 1;
                }
            }
            let ray3d_batch_us = t0_3d.elapsed().as_secs_f64() * 1e6;

            // Pure 1,000-raycast latency batch (2D).
            let t0_2d = Instant::now();
            for &(o, dir, max_t) in &rays_2d {
                if w2
                    .cast_ray(
                        Ray2d {
                            origin: o - origin_offset_2d,
                            dir,
                            max_t,
                        },
                        QueryFilter2d::ALL,
                    )
                    .unwrap()
                    .is_some()
                {
                    hits_2d += 1;
                }
            }
            let ray2d_batch_us = t0_2d.elapsed().as_secs_f64() * 1e6;
            let after_alloc = ALLOCATOR.counts();

            simulation_ok &= hits_3d >= 800 && hits_2d >= 800;
            simulation_ok &=
                w3.events().quarantined.is_empty() && w2.events().quarantined.is_empty();

            samples.push(SoakSample {
                tick: t,
                fraction: t as f64 / ticks as f64,
                steady_allocs: after_alloc.0 - before_alloc.0,
                steady_reallocs: after_alloc.1 - before_alloc.1,
                ray3d_batch_us,
                ray2d_batch_us,
                bodies_3d: w3.body_count(),
                bodies_2d: w2.body_count(),
                max_slot_3d,
                max_slot_2d,
                tier1_bytes_3d: audit_snap_3d.estimated_tier1_bytes(),
                active_manifolds_3d: w3.step_profile().active,
                sleeper_drift_3d_m: max_sleeper_drift_3d_m,
                sleeper_drift_2d_m: max_sleeper_drift_2d_m,
            });
        }
    }

    // --- Evaluate the 4 flat drift curves: Early [20%..40%] vs Late [80%..100%] ---
    let early: Vec<&SoakSample> = samples
        .iter()
        .filter(|s| s.tick >= warmup_end && s.tick <= early_end)
        .collect();
    let late: Vec<&SoakSample> = samples.iter().filter(|s| s.tick >= late_start).collect();

    let total_steady_allocs: usize = samples.iter().map(|s| s.steady_allocs).sum();
    let total_steady_reallocs: usize = samples.iter().map(|s| s.steady_reallocs).sum();

    let early_ray3d: Vec<f64> = early.iter().map(|s| s.ray3d_batch_us).collect();
    let late_ray3d: Vec<f64> = late.iter().map(|s| s.ray3d_batch_us).collect();
    let early_ray2d: Vec<f64> = early.iter().map(|s| s.ray2d_batch_us).collect();
    let late_ray2d: Vec<f64> = late.iter().map(|s| s.ray2d_batch_us).collect();

    let early_ray3d_median_us = median(&early_ray3d);
    let late_ray3d_median_us = median(&late_ray3d);
    let early_ray2d_median_us = median(&early_ray2d);
    let late_ray2d_median_us = median(&late_ray2d);

    let early_max_bodies_3d = early.iter().map(|s| s.bodies_3d).max().unwrap_or(0);
    let late_max_bodies_3d = late.iter().map(|s| s.bodies_3d).max().unwrap_or(0);
    let early_max_slot_3d = early.iter().map(|s| s.max_slot_3d).max().unwrap_or(0);
    let late_max_slot_3d = late.iter().map(|s| s.max_slot_3d).max().unwrap_or(0);
    let early_max_slot_2d = early.iter().map(|s| s.max_slot_2d).max().unwrap_or(0);
    let late_max_slot_2d = late.iter().map(|s| s.max_slot_2d).max().unwrap_or(0);
    let early_max_tier1_bytes = early.iter().map(|s| s.tier1_bytes_3d).max().unwrap_or(0);
    let late_max_tier1_bytes = late.iter().map(|s| s.tier1_bytes_3d).max().unwrap_or(0);

    let alloc_flat = !early.is_empty()
        && !late.is_empty()
        && total_steady_allocs == 0
        && total_steady_reallocs == 0;
    let query_flat = early_ray3d_median_us > 0.0
        && early_ray2d_median_us > 0.0
        && late_ray3d_median_us <= 2.0 * early_ray3d_median_us
        && late_ray2d_median_us <= 2.0 * early_ray2d_median_us;
    let watermark_flat = late_max_bodies_3d <= early_max_bodies_3d + 4
        && late_max_slot_3d <= early_max_slot_3d + 8
        && late_max_slot_2d <= early_max_slot_2d + 8
        && late_max_tier1_bytes <= (early_max_tier1_bytes as f64 * 1.25) as usize + 8_192;
    let sleeper_flat = spurious_wakes_3d == 0
        && spurious_wakes_2d == 0
        && max_sleeper_drift_3d_m < 0.001
        && max_sleeper_drift_2d_m < 0.001;
    let simulation_ok = simulation_ok
        && rollback_mismatches == 0
        && churn_recycled_3d > 0
        && churn_recycled_2d > 0
        && chunk_rotations > 0
        && origin_shifts > 0
        && rollback_cycles > 0;

    SoakReport {
        ticks,
        churn_recycled_3d,
        churn_recycled_2d,
        chunk_rotations,
        origin_shifts,
        rollback_cycles,
        rollback_mismatches,
        total_steady_allocs,
        total_steady_reallocs,
        early_ray3d_median_us,
        late_ray3d_median_us,
        early_ray2d_median_us,
        late_ray2d_median_us,
        early_max_bodies_3d,
        late_max_bodies_3d,
        early_max_slot_3d,
        late_max_slot_3d,
        early_max_slot_2d,
        late_max_slot_2d,
        early_max_tier1_bytes,
        late_max_tier1_bytes,
        max_sleeper_drift_3d_m,
        max_sleeper_drift_2d_m,
        spurious_wakes_3d,
        spurious_wakes_2d,
        alloc_flat,
        query_flat,
        watermark_flat,
        sleeper_flat,
        simulation_ok,
        samples,
    }
}

pub(super) fn gate(opt: Options, mode: SimdMode) -> Outcome {
    let ticks = opt.soak_ticks.unwrap_or(DEFAULT_SOAK_TICKS);
    let r = run_soak(ticks, mode);
    println!(
        "soak20k ticks={} churn_3d={} churn_2d={} chunk_rotations={} origin_shifts={} rollbacks={} rollback_mismatches={}",
        r.ticks,
        r.churn_recycled_3d,
        r.churn_recycled_2d,
        r.chunk_rotations,
        r.origin_shifts,
        r.rollback_cycles,
        r.rollback_mismatches
    );
    println!(
        "soak20k curve1_alloc steady_allocs={} steady_reallocs={} status={}",
        r.total_steady_allocs,
        r.total_steady_reallocs,
        if r.alloc_flat { "Pass" } else { "Fail" }
    );
    println!(
        "soak20k curve2_query ray3d_early_med_us={:.2} ray3d_late_med_us={:.2} ratio3d={:.3} ray2d_early_med_us={:.2} ray2d_late_med_us={:.2} ratio2d={:.3} status={}",
        r.early_ray3d_median_us,
        r.late_ray3d_median_us,
        if r.early_ray3d_median_us > 0.0 {
            r.late_ray3d_median_us / r.early_ray3d_median_us
        } else {
            f64::INFINITY
        },
        r.early_ray2d_median_us,
        r.late_ray2d_median_us,
        if r.early_ray2d_median_us > 0.0 {
            r.late_ray2d_median_us / r.early_ray2d_median_us
        } else {
            f64::INFINITY
        },
        if r.query_flat { "Pass" } else { "Fail" }
    );
    println!(
        "soak20k curve3_watermark bodies3d={}->{} slot3d={}->{} slot2d={}->{} tier1_bytes={}->{} status={}",
        r.early_max_bodies_3d,
        r.late_max_bodies_3d,
        r.early_max_slot_3d,
        r.late_max_slot_3d,
        r.early_max_slot_2d,
        r.late_max_slot_2d,
        r.early_max_tier1_bytes,
        r.late_max_tier1_bytes,
        if r.watermark_flat { "Pass" } else { "Fail" }
    );
    println!(
        "soak20k curve4_sleeper drift3d_mm={:.4} drift2d_mm={:.4} wakes3d={} wakes2d={} status={}",
        r.max_sleeper_drift_3d_m * 1000.0,
        r.max_sleeper_drift_2d_m * 1000.0,
        r.spurious_wakes_3d,
        r.spurious_wakes_2d,
        if r.sleeper_flat { "Pass" } else { "Fail" }
    );
    Outcome {
        physical: Some(r.simulation_ok && r.sleeper_flat && r.watermark_flat),
        perf: Some(r.query_flat),
        coverage: Some(r.alloc_flat),
    }
}
