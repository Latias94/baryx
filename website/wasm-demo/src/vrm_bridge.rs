//! Generic VRM secondary-motion bridge driven live by `baryx-softbody`.
//!
//! Accepts real hair and skirt bone chains parsed from any loaded VRM avatar in the browser,
//! simulates all hair chains as Cosserat elastic rods (`SoftBodyAsset3d::hair_strands`) in the
//! head's SE(3) local reference frame and all skirt panels as a circumferentially coupled
//! anisotropic cloth ring in the hips' SE(3) local reference frame, enforces zero-clipping
//! `LocalCollider3d` body proxies, and participates in 0-bit exact BLAKE3 snapshots.

use crate::{DT, Res};
use baryx::foundation::hash::CanonicalHasher;
use baryx_3d::{
    BodyPose3d, DigestMode, InlineScheduler, PhysicsError, Quat, RollbackParticipant, Vec3,
    World3d, World3dSnapshot,
};
use baryx_softbody::{
    DistanceConstraint3d, HairMaterial3d, HairStrandDesc3d, LocalCollider3d, LocalSpaceConfig3d,
    SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d, StrandGradient3d, VertexWeightMap3d,
    WindZone3d,
};
use std::cell::RefCell;
use verim::math::{atan2, sin_cos};

const MAX_CHAINS: usize = 48;
const MAX_VERTS_PER_CHAIN: usize = 24;
const MAX_COLLIDERS: usize = 24;

#[derive(Clone)]
struct PendingChain {
    /// `0` = hair Cosserat rod strand (in head local space), `1` = skirt panel chain (in hips local space).
    kind: u32,
    rest_local: Vec<Vec3>,
}

struct VrmSim {
    world: World3d,
    snapshot: World3dSnapshot,
    saved_hair: Vec<u8>,
    saved_skirt: Vec<u8>,
    hair: Option<SoftBodyController3d>,
    skirt: Option<SoftBodyController3d>,
    /// Index of each skirt chain's pinned root vertex inside `skirt`.
    skirt_root_indices: Vec<usize>,
    /// Number of vertices in `hair` (stored first in `out_positions`).
    hair_vert_count: usize,
    /// Number of vertices in `skirt` (stored after hair in `out_positions`).
    skirt_vert_count: usize,
    tick: u32,
    spin_gust: bool,
    gust_ticks: u32,
    spin_angle: f32,
    head_frame: BodyPose3d,
    hips_frame: BodyPose3d,
    saved: Option<SavedMeta>,
    digest: Option<[u8; 32]>,
    out_positions: Vec<f32>,
    hair_collider_scratch: Vec<LocalCollider3d>,
    skirt_collider_scratch: Vec<LocalCollider3d>,
    skirt_roots_scratch: Vec<Vec3>,
    step_snapshot: World3dSnapshot,
    step_hair_backup: Vec<u8>,
    step_skirt_backup: Vec<u8>,
}

#[derive(Clone, Copy)]
struct SavedMeta {
    tick: u32,
    spin_gust: bool,
    gust_ticks: u32,
    spin_angle: f32,
    head_frame: BodyPose3d,
    hips_frame: BodyPose3d,
}

#[derive(Default)]
struct VrmRuntime {
    pending: Vec<PendingChain>,
    staging: Vec<f32>,
    sim: Option<VrmSim>,
}

thread_local! {
    static VRM_STATE: RefCell<VrmRuntime> = RefCell::new(VrmRuntime::default());
}

fn build_vrm_hair_asset(chains: &[&PendingChain]) -> Res<SoftBodyAsset3d> {
    let mut strands = Vec::with_capacity(chains.len());
    for ch in chains {
        let mut total_len = 0.0_f32;
        for pair in ch.rest_local.windows(2) {
            total_len += (pair[1] - pair[0]).length();
        }
        // Uses clean `baryx-softbody` presets directly (no demo-side length hacks!) with
        // `clamp_root_tangent = false` so Bone 0 pivots smoothly alongside the entire hair lock.
        let mut desc = HairStrandDesc3d::new(ch.rest_local.clone(), 0.010);
        if total_len < 0.11 {
            // Short front bangs: playful elastic bounce over forehead without hiding the eyes.
            desc.material = HairMaterial3d::anime_bangs();
        } else {
            // Side locks & long waist-length back hair: silky, responsive anime cascade!
            desc.material = HairMaterial3d::silky_hair();
            desc.material.bend_compliance = 0.32;
            desc.material.bend_compliance_multiplier = [0.55, 1.2, 2.5, 4.5];
            desc.material.global_pose_stiffness = StrandGradient3d::new(0.004, 0.0, 0.0, 0.20);
            desc.material.world_transform_influence = StrandGradient3d::new(0.55, 1.0, 0.0, 1.0);
            desc.material.linear_damping_scale = 0.40;
            desc.material.angular_damping = 0.35;
            desc.material.radius = StrandGradient3d::new(0.013, 0.009, 0.0, 1.0);
        }
        strands.push(desc);
    }
    SoftBodyAsset3d::hair_strands(&strands)
}

fn build_vrm_skirt_asset(chains: &[&PendingChain]) -> Res<(SoftBodyAsset3d, Vec<usize>)> {
    let mut rest = Vec::new();
    let mut weights = Vec::new();
    let mut radii = Vec::new();
    let mut distances = Vec::new();
    let mut root_indices = Vec::with_capacity(chains.len());
    let mut chain_ranges = Vec::with_capacity(chains.len());
    let inv_mass = 1.0 / 0.010;

    for ch in chains {
        let start = rest.len();
        root_indices.push(start);
        let n = ch.rest_local.len();
        for (k, &p) in ch.rest_local.iter().enumerate() {
            rest.push(p);
            weights.push(if k == 0 { 0.0 } else { inv_mass });
            radii.push(0.014);
            if k > 0 {
                // Stiff warp along each skirt panel keeps crisp pleated skirt length.
                let len = (p - ch.rest_local[k - 1]).length();
                distances.push(DistanceConstraint3d::new(
                    [start + k - 1, start + k],
                    len,
                    1.0e-5,
                ));
            }
        }
        chain_ranges.push((start, n));
    }

    // Sort panels angularly around the Y axis so adjacent skirt panels couple circumferentially
    // into a continuous, cohesive cloth skirt ring rather than independent splitting sticks!
    let mut ring_order: Vec<(f32, usize)> = chains
        .iter()
        .enumerate()
        .map(|(i, ch)| {
            let tip = *ch.rest_local.last().unwrap_or(&Vec3::Z);
            (atan2(tip.x, tip.z), i)
        })
        .collect();
    ring_order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut faces = Vec::new();
    let ring_n = ring_order.len();
    if ring_n >= 3 {
        for pos in 0..ring_n {
            let a_ch = ring_order[pos].1;
            let b_ch = ring_order[(pos + 1) % ring_n].1;
            let (a0, an) = chain_ranges[a_ch];
            let (b0, bn) = chain_ranges[b_ch];
            let rows = an.min(bn);
            for r in 1..rows {
                let va = a0 + r;
                let vb = b0 + r;
                let rest_weft = (rest[vb] - rest[va]).length();
                // Supple circumferential weft keeps panels coordinated while allowing dramatic twirl flare!
                distances.push(DistanceConstraint3d::new([va, vb], rest_weft, 0.065));
                // Soft cross-shear diagonal prevents adjacent skirt panels from crossing each other.
                let va_prev = a0 + r - 1;
                let vb_prev = b0 + r - 1;
                distances.push(DistanceConstraint3d::new(
                    [va_prev, vb],
                    (rest[vb] - rest[va_prev]).length(),
                    0.080,
                ));
                distances.push(DistanceConstraint3d::new(
                    [vb_prev, va],
                    (rest[va] - rest[vb_prev]).length(),
                    0.080,
                ));
                // Real surface triangles between adjacent skirt panels enable physical area drag/lift.
                faces.push([va_prev, va, vb]);
                faces.push([va_prev, vb, vb_prev]);
            }
        }
    }

    let total = rest.len();
    let mut wm = VertexWeightMap3d::uniform(total);
    for &(start, n) in &chain_ranges {
        let denom = (n.saturating_sub(1)).max(1) as f32;
        for k in 0..n {
            let frac = k as f32 / denom;
            let idx = start + k;
            wm.world_transform_influence[idx] = 0.25 + 0.75 * frac;
            wm.damping[idx] = 0.78;
            wm.drag[idx] = 1.4;
            wm.lift[idx] = 1.0;
        }
    }

    let asset = SoftBodyAsset3d::try_new(rest, weights, radii, distances, Vec::new(), Vec::new())?
        .with_faces(faces)?
        .with_vertex_weight_map(wm)?;
    Ok((asset, root_indices))
}

impl VrmSim {
    fn apply_wind(&mut self) -> Res {
        let t = self.tick as f32 * DT;
        let (s1, c1) = sin_cos(1.55 * t);
        let (_, c2) = sin_cos(2.15 * t);
        let gust_active = self.spin_gust || self.gust_ticks > 0;
        if gust_active {
            // Physical gust winds calibrated for true cylindrical hair drag (2 * r * L) and
            // surface-triangle skirt aerodynamics; falls straight back down once gust ends!
            let hair_zones = [
                WindZone3d::Directional {
                    velocity: Vec3::new(11.5 + 3.0 * s1, 2.2 + 0.8 * c2, 3.8 * c1),
                },
                WindZone3d::Vortex {
                    center: self.hips_frame.p,
                    axis: Vec3::Y,
                    tangential_speed: 14.5,
                    inward_pull: -4.5,
                    radius: 0.26,
                },
                WindZone3d::Turbulence {
                    strength: 3.6,
                    frequency: 2.2,
                    speed: 3.6,
                    seed: 42,
                },
            ];
            let skirt_zones = [
                WindZone3d::Directional {
                    velocity: Vec3::new(5.5 + 1.4 * s1, 1.2 + 0.4 * c2, 1.8 * c1),
                },
                WindZone3d::Vortex {
                    center: self.hips_frame.p,
                    axis: Vec3::Y,
                    tangential_speed: 8.5,
                    inward_pull: -3.0,
                    radius: 0.26,
                },
                WindZone3d::Turbulence {
                    strength: 1.8,
                    frequency: 2.0,
                    speed: 3.2,
                    seed: 42,
                },
            ];
            if let Some(hair) = &mut self.hair {
                hair.set_wind_zones(&hair_zones)?;
            }
            if let Some(skirt) = &mut self.skirt {
                skirt.set_wind_zones(&skirt_zones)?;
            }
        } else {
            // Calm indoor air by default: hair & skirt hang naturally under true 1.0g gravity
            // and react purely to real SE(3) local-space turning/walking inertia!
            if let Some(hair) = &mut self.hair {
                hair.set_wind_zones(&[])?;
            }
            if let Some(skirt) = &mut self.skirt {
                skirt.set_wind_zones(&[])?;
            }
        }
        Ok(())
    }

    fn sync_out_positions(&mut self) {
        self.out_positions.clear();
        if let Some(hair) = &mut self.hair {
            for &p in hair.particle_positions() {
                self.out_positions.push(p.x);
                self.out_positions.push(p.y);
                self.out_positions.push(p.z);
            }
        }
        if let Some(skirt) = &mut self.skirt {
            for &p in skirt.particle_positions() {
                self.out_positions.push(p.x);
                self.out_positions.push(p.y);
                self.out_positions.push(p.z);
            }
        }
    }

    fn digest(&mut self) -> Res<[u8; 32]> {
        if let Some(d) = self.digest {
            return Ok(d);
        }
        let world_d = self.world.state_digest(DigestMode::ExactInternal)?;
        let mut h = CanonicalHasher::new("baryx.playground.vrm.v1");
        for chunk in world_d.as_chunks::<4>().0 {
            h.push_u32(u32::from_le_bytes(*chunk));
        }
        h.push_u32(self.tick);
        h.push_u32(u32::from(self.spin_gust));
        h.push_u32(self.gust_ticks);
        h.push_u32(self.spin_angle.to_bits());
        h.push_u32(u32::from(self.hair.is_some()));
        if let Some(hair) = &self.hair {
            hair.encode_deterministic(&mut h);
        }
        h.push_u32(u32::from(self.skirt.is_some()));
        if let Some(skirt) = &self.skirt {
            skirt.encode_deterministic(&mut h);
        }
        let d = h.finalize();
        self.digest = Some(d);
        Ok(d)
    }
}

fn parse_pose(buf: &[f32], off: usize) -> Option<BodyPose3d> {
    if off + 7 > buf.len() {
        return None;
    }
    let p = Vec3::new(buf[off], buf[off + 1], buf[off + 2]);
    let q = Quat::from_xyzw(buf[off + 3], buf[off + 4], buf[off + 5], buf[off + 6]);
    if !p.is_finite() || !q.is_finite() || q.dot(q) <= 1e-12 {
        return None;
    }
    Some(BodyPose3d::new(p, q.normalize()))
}

fn parse_colliders(buf: &[f32], start: usize, count: usize, out: &mut Vec<LocalCollider3d>) -> Res {
    out.clear();
    if count > MAX_COLLIDERS || start + count * 9 > buf.len() {
        return Err(PhysicsError::InvalidParameter);
    }
    for i in 0..count {
        let base = start + i * 9;
        let raw_tag = buf[base];
        if !raw_tag.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let tag = if raw_tag == 0.0 {
            0u32
        } else if raw_tag == 1.0 {
            1u32
        } else if raw_tag == 2.0 {
            2u32
        } else {
            return Err(PhysicsError::InvalidParameter);
        };
        let a = Vec3::new(buf[base + 1], buf[base + 2], buf[base + 3]);
        let b = Vec3::new(buf[base + 4], buf[base + 5], buf[base + 6]);
        let ra = buf[base + 7];
        let rb = buf[base + 8];
        if !a.is_finite() || !b.is_finite() || !ra.is_finite() || !rb.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let mut col = match tag {
            0 => {
                if ra < 0.0 {
                    return Err(PhysicsError::InvalidParameter);
                }
                LocalCollider3d::sphere(a, ra)
            }
            1 => {
                if ra < 0.0 || rb < 0.0 || !(b - a).length_squared().is_finite() {
                    return Err(PhysicsError::InvalidParameter);
                }
                LocalCollider3d::tapered_capsule(a, b, ra, rb)
            }
            2 => {
                let dot = a.dot(a);
                if !dot.is_finite() || dot <= 1e-12 {
                    return Err(PhysicsError::InvalidParameter);
                }
                LocalCollider3d::plane(a, ra)
            }
            _ => return Err(PhysicsError::InvalidParameter),
        };
        // Silky anime hair & pleated fabric glide smoothly over shoulders/legs instead of sticking.
        col.friction = 0.06;
        out.push(col);
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_begin_init() -> u32 {
    VRM_STATE.with_borrow_mut(|rt| {
        rt.pending.clear();
        rt.sim = None;
    });
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_staging_f32_ptr(len: u32) -> *mut f32 {
    let n = (len as usize).min(16_384);
    VRM_STATE.with_borrow_mut(|rt| {
        if rt.staging.len() < n {
            rt.staging.resize(n, 0.0);
        }
        rt.staging.as_mut_ptr()
    })
}

/// Registers one hair (`kind = 0`) or skirt (`kind = 1`) chain from `staging[0..vert_count * 3]`.
#[unsafe(no_mangle)]
pub extern "C" fn vrm_add_chain(kind: u32, vert_count: u32) -> u32 {
    let n = vert_count as usize;
    if kind > 1 || !(2..=MAX_VERTS_PER_CHAIN).contains(&n) {
        return 0;
    }
    VRM_STATE.with_borrow_mut(|rt| {
        if rt.pending.len() >= MAX_CHAINS || rt.staging.len() < n * 3 {
            return 0;
        }
        let mut pts = Vec::with_capacity(n);
        for k in 0..n {
            let p = Vec3::new(
                rt.staging[k * 3],
                rt.staging[k * 3 + 1],
                rt.staging[k * 3 + 2],
            );
            if !p.is_finite() {
                return 0;
            }
            if k > 0 && (p - pts[k - 1]).length() <= 1e-5 {
                return 0;
            }
            pts.push(p);
        }
        rt.pending.push(PendingChain {
            kind,
            rest_local: pts,
        });
        1
    })
}

/// Finalizes all pending hair & skirt chains with initial `head_pose` (`staging[0..7]`) and
/// `hips_pose` (`staging[7..14]`).
#[unsafe(no_mangle)]
pub extern "C" fn vrm_finalize_init() -> u32 {
    VRM_STATE.with_borrow_mut(|rt| {
        let Some(head_frame) = parse_pose(&rt.staging, 0) else {
            return 0;
        };
        let Some(hips_frame) = parse_pose(&rt.staging, 7) else {
            return 0;
        };

        let hair_chains: Vec<&PendingChain> = rt.pending.iter().filter(|c| c.kind == 0).collect();
        let skirt_chains: Vec<&PendingChain> = rt.pending.iter().filter(|c| c.kind == 1).collect();
        if hair_chains.is_empty() && skirt_chains.is_empty() {
            return 0;
        }

        let world = World3d::new();
        let hair_local_space = LocalSpaceConfig3d {
            linear_inertia_scale: 0.95,
            angular_inertia_scale: 0.98,
            max_frame_linear_velocity: 18.0,
            max_frame_angular_velocity: 20.0,
            induced_wind_scale: 0.0,
        };
        let skirt_local_space = LocalSpaceConfig3d {
            linear_inertia_scale: 0.90,
            angular_inertia_scale: 0.94,
            max_frame_linear_velocity: 18.0,
            max_frame_angular_velocity: 20.0,
            induced_wind_scale: 0.0,
        };

        let mut hair = None;
        let mut hair_vert_count = 0usize;
        if !hair_chains.is_empty() {
            let Ok(asset) = build_vrm_hair_asset(&hair_chains) else {
                return 0;
            };
            hair_vert_count = asset.particle_count();
            let cfg = SoftBodyConfig3d {
                substeps: 4,
                iterations: 3,
                damping: 0.30,
                gravity_scale: 1.0,
                collision_margin: 0.005,
                aerodynamic_drag: 2.8,
                enable_rigid_coupling: false,
                local_space: hair_local_space,
                ..Default::default()
            };
            let Ok(mut ctrl) = SoftBodyController3d::new(asset, head_frame, cfg) else {
                return 0;
            };
            if ctrl.on_teleport(head_frame).is_err() {
                return 0;
            }
            hair = Some(ctrl);
        }

        let mut skirt = None;
        let mut skirt_root_indices = Vec::new();
        let mut skirt_vert_count = 0usize;
        if !skirt_chains.is_empty() {
            let Ok((asset, roots)) = build_vrm_skirt_asset(&skirt_chains) else {
                return 0;
            };
            skirt_vert_count = asset.particle_count();
            skirt_root_indices = roots;
            let cfg = SoftBodyConfig3d {
                substeps: 4,
                iterations: 3,
                damping: 0.42,
                gravity_scale: 0.95,
                collision_margin: 0.008,
                aerodynamic_drag: 1.8,
                aerodynamic_lift: 1.2,
                enable_rigid_coupling: false,
                local_space: skirt_local_space,
                ..Default::default()
            };
            let Ok(mut ctrl) = SoftBodyController3d::new(asset, hips_frame, cfg) else {
                return 0;
            };
            if ctrl.on_teleport(hips_frame).is_err() {
                return 0;
            }
            skirt = Some(ctrl);
        }

        let mut sim = VrmSim {
            world,
            snapshot: World3dSnapshot::default(),
            saved_hair: Vec::new(),
            saved_skirt: Vec::new(),
            hair,
            skirt,
            skirt_root_indices,
            hair_vert_count,
            skirt_vert_count,
            tick: 0,
            spin_gust: false,
            gust_ticks: 0,
            spin_angle: 0.0,
            head_frame,
            hips_frame,
            saved: None,
            digest: None,
            out_positions: Vec::with_capacity((hair_vert_count + skirt_vert_count) * 3),
            hair_collider_scratch: Vec::with_capacity(MAX_COLLIDERS),
            skirt_collider_scratch: Vec::with_capacity(MAX_COLLIDERS),
            skirt_roots_scratch: Vec::with_capacity(MAX_CHAINS),
            step_snapshot: World3dSnapshot::default(),
            step_hair_backup: Vec::new(),
            step_skirt_backup: Vec::new(),
        };
        if sim.apply_wind().is_err() {
            return 0;
        }
        sim.sync_out_positions();
        rt.sim = Some(sim);
        1
    })
}

/// Steps the live VRM Baryx physics world by 1 fixed tick (`1/60 s`).
///
/// Expected `staging` layout:
/// - `[0..7]`: `head_frame` `(px, py, pz, qx, qy, qz, qw)`
/// - `[7..14]`: `hips_frame` `(px, py, pz, qx, qy, qz, qw)`
/// - `[14..14 + skirt_root_count * 3]`: live world-space positions of skirt panel root bones
/// - next `hair_col_count * 9`: hair `LocalCollider3d` descriptors (in `head_frame` local space)
/// - next `skirt_col_count * 9`: skirt `LocalCollider3d` descriptors (in `hips_frame` local space)
#[unsafe(no_mangle)]
pub extern "C" fn vrm_step(hair_col_count: u32, skirt_col_count: u32) -> u32 {
    VRM_STATE.with_borrow_mut(|rt| {
        let Some(sim) = rt.sim.as_mut() else {
            return 0;
        };
        let Some(head_frame) = parse_pose(&rt.staging, 0) else {
            return 0;
        };
        let Some(hips_frame) = parse_pose(&rt.staging, 7) else {
            return 0;
        };
        let hair_cols = hair_col_count as usize;
        let skirt_cols = skirt_col_count as usize;
        if hair_cols > MAX_COLLIDERS || skirt_cols > MAX_COLLIDERS {
            return 0;
        }
        let skirt_roots = sim.skirt_root_indices.len();
        let roots_off = 14usize;
        let Some(hair_col_off) =
            roots_off.checked_add(skirt_roots.checked_mul(3).unwrap_or(usize::MAX))
        else {
            return 0;
        };
        let Some(skirt_col_off) = hair_col_off.checked_add(hair_cols * 9) else {
            return 0;
        };
        let Some(total_floats) = skirt_col_off.checked_add(skirt_cols * 9) else {
            return 0;
        };
        if total_floats > rt.staging.len() {
            return 0;
        }

        if sim.hair.is_some()
            && parse_colliders(
                &rt.staging,
                hair_col_off,
                hair_cols,
                &mut sim.hair_collider_scratch,
            )
            .is_err()
        {
            return 0;
        }
        if sim.skirt.is_some() {
            sim.skirt_roots_scratch.clear();
            for k in 0..sim.skirt_root_indices.len() {
                let b = roots_off + k * 3;
                let wp = Vec3::new(rt.staging[b], rt.staging[b + 1], rt.staging[b + 2]);
                if !wp.is_finite() {
                    return 0;
                }
                sim.skirt_roots_scratch.push(wp);
            }
            if parse_colliders(
                &rt.staging,
                skirt_col_off,
                skirt_cols,
                &mut sim.skirt_collider_scratch,
            )
            .is_err()
            {
                return 0;
            }
        }

        let prev_digest = sim.digest;
        let prev_spin_angle = sim.spin_angle;
        let prev_gust_ticks = sim.gust_ticks;
        let prev_tick = sim.tick;
        let prev_head_frame = sim.head_frame;
        let prev_hips_frame = sim.hips_frame;
        sim.world.capture_snapshot(&mut sim.step_snapshot);
        sim.step_hair_backup.clear();
        if let Some(hair) = &sim.hair {
            hair.capture_state(&mut sim.step_hair_backup);
        }
        sim.step_skirt_backup.clear();
        if let Some(skirt) = &sim.skirt {
            skirt.capture_state(&mut sim.step_skirt_backup);
        }

        let res: Res = (|| {
            sim.digest = None;
            let gust_active = sim.spin_gust || sim.gust_ticks > 0;
            if gust_active {
                let omega_spin = if sim.spin_gust { 5.6 } else { 7.6 };
                sim.spin_angle += omega_spin * DT;
                if sim.spin_angle > std::f32::consts::TAU {
                    sim.spin_angle -= std::f32::consts::TAU;
                }
            }
            if sim.gust_ticks > 0 {
                sim.gust_ticks -= 1;
            }
            sim.tick = sim.tick.wrapping_add(1);
            sim.head_frame = head_frame;
            sim.hips_frame = hips_frame;

            if let Some(hair) = &mut sim.hair {
                hair.set_reference_frame(head_frame, DT)?;
                hair.set_local_colliders(&sim.hair_collider_scratch)?;
            }
            if let Some(skirt) = &mut sim.skirt {
                skirt.set_reference_frame(hips_frame, DT)?;
                for (&root_idx, &wp) in sim
                    .skirt_root_indices
                    .iter()
                    .zip(sim.skirt_roots_scratch.iter())
                {
                    skirt.set_particle_pin(root_idx, wp)?;
                }
                skirt.set_local_colliders(&sim.skirt_collider_scratch)?;
            }

            sim.apply_wind()?;

            match (&mut sim.skirt, &mut sim.hair) {
                (Some(skirt), Some(hair)) => {
                    skirt.prepare_step(&mut sim.world, DT, &InlineScheduler)?;
                    hair.step(&mut sim.world, DT)?;
                }
                (Some(skirt), None) => skirt.step(&mut sim.world, DT)?,
                (None, Some(hair)) => hair.step(&mut sim.world, DT)?,
                (None, None) => sim.world.step(DT)?,
            }
            sim.sync_out_positions();
            Ok(())
        })();
        if res.is_err() {
            sim.digest = prev_digest;
            sim.spin_angle = prev_spin_angle;
            sim.gust_ticks = prev_gust_ticks;
            sim.tick = prev_tick;
            sim.head_frame = prev_head_frame;
            sim.hips_frame = prev_hips_frame;
            let _ = sim.world.restore_snapshot(&sim.step_snapshot);
            if let Some(hair) = &mut sim.hair {
                let _ = hair.restore_state(&sim.step_hair_backup);
            }
            if let Some(skirt) = &mut sim.skirt {
                let _ = skirt.restore_state(&sim.step_skirt_backup);
            }
            sim.sync_out_positions();
        }
        u32::from(res.is_ok())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_toggle_spin_gust() -> u32 {
    VRM_STATE.with_borrow_mut(|rt| {
        let Some(sim) = rt.sim.as_mut() else {
            return 0;
        };
        sim.digest = None;
        sim.spin_gust = !sim.spin_gust;
        u32::from(sim.apply_wind().is_ok())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_trigger_wind_gust() -> u32 {
    VRM_STATE.with_borrow_mut(|rt| {
        let Some(sim) = rt.sim.as_mut() else {
            return 0;
        };
        sim.digest = None;
        sim.gust_ticks = 96;
        u32::from(sim.apply_wind().is_ok())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_spin_active() -> u32 {
    VRM_STATE.with_borrow(|rt| rt.sim.as_ref().map_or(0, |s| u32::from(s.spin_gust)))
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_gust_ticks() -> u32 {
    VRM_STATE.with_borrow(|rt| rt.sim.as_ref().map_or(0, |s| s.gust_ticks))
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_spin_angle() -> f32 {
    VRM_STATE.with_borrow(|rt| rt.sim.as_ref().map_or(0.0, |s| s.spin_angle))
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_tick() -> u32 {
    VRM_STATE.with_borrow(|rt| rt.sim.as_ref().map_or(0, |s| s.tick))
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_vert_count() -> u32 {
    VRM_STATE.with_borrow(|rt| {
        rt.sim
            .as_ref()
            .map_or(0, |s| (s.hair_vert_count + s.skirt_vert_count) as u32)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_capture_snapshot() -> u32 {
    VRM_STATE.with_borrow_mut(|rt| {
        let Some(sim) = rt.sim.as_mut() else {
            return 0;
        };
        sim.saved_hair.clear();
        sim.saved_skirt.clear();
        if let Some(hair) = &sim.hair {
            hair.capture_state(&mut sim.saved_hair);
        }
        if let Some(skirt) = &sim.skirt {
            skirt.capture_state(&mut sim.saved_skirt);
        }
        sim.world.capture_snapshot(&mut sim.snapshot);
        sim.saved = Some(SavedMeta {
            tick: sim.tick,
            spin_gust: sim.spin_gust,
            gust_ticks: sim.gust_ticks,
            spin_angle: sim.spin_angle,
            head_frame: sim.head_frame,
            hips_frame: sim.hips_frame,
        });
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_restore_snapshot() -> u32 {
    VRM_STATE.with_borrow_mut(|rt| {
        let Some(sim) = rt.sim.as_mut() else {
            return 0;
        };
        let Some(saved) = sim.saved else {
            return 0;
        };
        if let Some(hair) = &sim.hair
            && hair.validate_state(&sim.saved_hair).is_err()
        {
            return 0;
        }
        if let Some(skirt) = &sim.skirt
            && skirt.validate_state(&sim.saved_skirt).is_err()
        {
            return 0;
        }
        if sim.world.restore_snapshot(&sim.snapshot).is_err() {
            return 0;
        }
        if let Some(hair) = &mut sim.hair
            && hair.restore_state(&sim.saved_hair).is_err()
        {
            return 0;
        }
        if let Some(skirt) = &mut sim.skirt
            && skirt.restore_state(&sim.saved_skirt).is_err()
        {
            return 0;
        }
        sim.tick = saved.tick;
        sim.spin_gust = saved.spin_gust;
        sim.gust_ticks = saved.gust_ticks;
        sim.spin_angle = saved.spin_angle;
        sim.head_frame = saved.head_frame;
        sim.hips_frame = saved.hips_frame;
        sim.digest = None;
        sim.sync_out_positions();
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_digest_word(index: u32) -> u32 {
    VRM_STATE.with_borrow_mut(|rt| {
        let Some(sim) = rt.sim.as_mut() else {
            return 0;
        };
        sim.digest()
            .unwrap_or_default()
            .as_chunks::<4>()
            .0
            .get(index as usize)
            .copied()
            .map(u32::from_be_bytes)
            .unwrap_or_default()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_out_positions_ptr() -> *const f32 {
    VRM_STATE.with_borrow(|rt| {
        rt.sim
            .as_ref()
            .map_or(core::ptr::null(), |s| s.out_positions.as_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn vrm_out_positions_len() -> u32 {
    VRM_STATE.with_borrow(|rt| rt.sim.as_ref().map_or(0, |s| s.out_positions.len() as u32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use verim::math::max_f32;

    fn write_staging(vals: &[f32]) {
        let ptr = vrm_staging_f32_ptr(vals.len() as u32);
        // SAFETY: `vrm_staging_f32_ptr` resized `rt.staging` to at least `vals.len()`.
        unsafe {
            core::ptr::copy_nonoverlapping(vals.as_ptr(), ptr, vals.len());
        }
    }

    fn read_out() -> Vec<Vec3> {
        let len = vrm_out_positions_len() as usize;
        let ptr = vrm_out_positions_ptr();
        let mut raw = vec![0.0_f32; len];
        // SAFETY: `out_positions` has `len` initialized `f32` elements.
        unsafe {
            core::ptr::copy_nonoverlapping(ptr, raw.as_mut_ptr(), len);
        }
        raw.as_chunks::<3>()
            .0
            .iter()
            .map(|c| Vec3::new(c[0], c[1], c[2]))
            .collect()
    }

    fn digest_all() -> [u32; 8] {
        core::array::from_fn(|i| vrm_digest_word(i as u32))
    }

    #[test]
    fn vrm_bridge_hair_and_skirt_simulate_flow_and_replay_bit_exact() {
        assert_eq!(vrm_begin_init(), 1);

        // Register 2 long 6-segment back hair chains in head-local space.
        for side in [-1.0_f32, 1.0_f32] {
            let mut chain = Vec::new();
            for k in 0..7usize {
                chain.extend_from_slice(&[
                    0.09 * side,
                    0.04 - k as f32 * 0.055,
                    -0.11 - k as f32 * 0.008,
                ]);
            }
            write_staging(&chain);
            assert_eq!(vrm_add_chain(0, 7), 1);
        }

        // Register 6 coupled 3-vertex skirt panels around the waist in hips-local space.
        let mut skirt_rest_roots = Vec::new();
        for i in 0..6usize {
            let ang = i as f32 * (std::f32::consts::TAU / 6.0);
            let (s, c) = sin_cos(ang);
            let r0 = Vec3::new(0.11 * s, -0.08, 0.11 * c);
            let r1 = Vec3::new(0.15 * s, -0.22, 0.15 * c);
            let r2 = Vec3::new(0.20 * s, -0.36, 0.20 * c);
            skirt_rest_roots.push(r0);
            write_staging(&[r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z]);
            assert_eq!(vrm_add_chain(1, 3), 1);
        }

        // Finalize with initial head & hips poses.
        write_staging(&[
            0.0, 1.42, 0.0, 0.0, 0.0, 0.0, 1.0, // head pose
            0.0, 0.93, 0.0, 0.0, 0.0, 0.0, 1.0, // hips pose
        ]);
        assert_eq!(vrm_finalize_init(), 1);
        assert_eq!(vrm_vert_count(), 14 + 18);

        let step_once = |t: u32, spin: f32| {
            let angle = (t as f32 * DT) * 4.5 + spin;
            let q = Quat::from_axis_angle(Vec3::Y, angle);
            let hips_p = Vec3::new(0.4 * sin_cos(t as f32 * DT).0, 0.93, 0.0);
            let head_p = hips_p + Vec3::new(0.0, 0.49, 0.0);
            let mut buf = vec![
                head_p.x, head_p.y, head_p.z, q.x, q.y, q.z, q.w, // head
                hips_p.x, hips_p.y, hips_p.z, q.x, q.y, q.z, q.w, // hips
            ];
            for &r0 in &skirt_rest_roots {
                let wp = hips_p + q.rotate(r0);
                buf.extend_from_slice(&[wp.x, wp.y, wp.z]);
            }
            // 1 hair collider: head sphere in head-local space.
            buf.extend_from_slice(&[0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.0, 0.12, 0.0]);
            // 2 skirt colliders: left & right thighs in hips-local space.
            buf.extend_from_slice(&[1.0, 0.08, -0.04, 0.0, 0.08, -0.40, 0.14, 0.09, 0.07]);
            buf.extend_from_slice(&[1.0, -0.08, -0.04, 0.0, -0.08, -0.40, -0.10, 0.09, 0.07]);
            write_staging(&buf);
            assert_eq!(vrm_step(1, 2), 1);
        };

        let init_pos = read_out();
        let mut max_hair_disp = 0.0_f32;
        let mut max_skirt_disp = 0.0_f32;
        for t in 0..80u32 {
            step_once(t, vrm_spin_angle());
            let out = read_out();
            assert!(out.iter().all(|p| p.is_finite()));
            let angle = (t as f32 * DT) * 4.5 + vrm_spin_angle();
            let q_inv = Quat::from_axis_angle(Vec3::Y, angle).conjugate();
            let hips_p = Vec3::new(0.4 * sin_cos(t as f32 * DT).0, 0.93, 0.0);
            let head_p = hips_p + Vec3::new(0.0, 0.49, 0.0);
            // Measure local-space swing of hair tip (vertex 6) and skirt hem (vertex 14 + 2).
            let hair_tip_loc = q_inv.rotate(out[6] - head_p);
            let init_hair_tip_loc = init_pos[6] - Vec3::new(0.0, 1.42, 0.0);
            max_hair_disp = max_f32(max_hair_disp, (hair_tip_loc - init_hair_tip_loc).length());

            let skirt_hem_loc = q_inv.rotate(out[16] - hips_p);
            let init_skirt_hem_loc = init_pos[16] - Vec3::new(0.0, 0.93, 0.0);
            max_skirt_disp = max_f32(
                max_skirt_disp,
                (skirt_hem_loc - init_skirt_hem_loc).length(),
            );
        }
        assert!(
            max_hair_disp > 0.045,
            "VRM hair tip barely moved: {max_hair_disp:.4} m"
        );
        assert!(
            max_skirt_disp > 0.05,
            "VRM skirt hem barely flared: {max_skirt_disp:.4} m"
        );

        // Verify 0-bit exact snapshot capture & restore under Spin Gust + Wind Gust!
        assert_eq!(vrm_capture_snapshot(), 1);
        let saved = digest_all();
        let saved_out = read_out();
        assert_eq!(vrm_toggle_spin_gust(), 1);
        assert_eq!(vrm_trigger_wind_gust(), 1);
        for t in 80..120u32 {
            step_once(t, vrm_spin_angle());
        }
        let gusted = digest_all();
        let gusted_out = read_out();
        assert_ne!(gusted, saved);
        assert_ne!(gusted_out, saved_out);

        assert_eq!(vrm_restore_snapshot(), 1);
        assert_eq!(vrm_spin_active(), 0);
        assert_eq!(vrm_tick(), 80);
        assert_eq!(digest_all(), saved);
        assert_eq!(read_out(), saved_out);
        assert_eq!(vrm_toggle_spin_gust(), 1);
        assert_eq!(vrm_trigger_wind_gust(), 1);
        for t in 80..120u32 {
            step_once(t, vrm_spin_angle());
        }
        assert_eq!(digest_all(), gusted);
        assert_eq!(read_out(), gusted_out);
    }

    #[test]
    fn vrm_parse_colliders_rejects_nan_negative_and_fractional_tags_and_step_is_atomic() {
        let mut out = Vec::new();
        for bad_tag in [f32::NAN, f32::INFINITY, -1.0, 0.5, 3.0] {
            let buf = [bad_tag, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0];
            assert!(
                parse_colliders(&buf, 0, 1, &mut out).is_err(),
                "tag {bad_tag:?} must fail"
            );
        }

        assert_eq!(vrm_begin_init(), 1);
        write_staging(&[0.0, 0.0, 0.0, 0.0, -0.1, 0.0, 0.0, -0.2, 0.0]);
        assert_eq!(vrm_add_chain(0, 3), 1);
        for i in 0..3usize {
            let a = i as f32 * (std::f32::consts::TAU / 3.0);
            let (s, c) = sin_cos(a);
            write_staging(&[
                0.1 * s,
                -0.05,
                0.1 * c,
                0.14 * s,
                -0.2,
                0.14 * c,
                0.18 * s,
                -0.35,
                0.18 * c,
            ]);
            assert_eq!(vrm_add_chain(1, 3), 1);
        }
        write_staging(&[
            0.0, 1.4, 0.0, 0.0, 0.0, 0.0, 1.0,
            0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        assert_eq!(vrm_finalize_init(), 1);
        assert_eq!(vrm_toggle_spin_gust(), 1);

        let before_tick = vrm_tick();
        let before_spin = vrm_spin_angle();
        let before_digest = digest_all();

        let mut bad_roots = vec![
            0.1, 1.4, 0.0, 0.0, 0.0, 0.0, 1.0,
            0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 1.0,
            0.0, 0.85, 0.1,
            f32::NAN, 0.85, 0.1,
            0.0, 0.85, -0.1,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0,
        ];
        write_staging(&bad_roots);
        assert_eq!(vrm_step(1, 1), 0);
        assert_eq!(vrm_tick(), before_tick);
        assert_eq!(vrm_spin_angle().to_bits(), before_spin.to_bits());
        assert_eq!(digest_all(), before_digest);

        bad_roots[17] = 0.1;
        let skirt_col_tag_idx = 14 + 3 * 3 + 9;
        bad_roots[skirt_col_tag_idx] = f32::NAN;
        write_staging(&bad_roots);
        assert_eq!(vrm_step(1, 1), 0);
        assert_eq!(vrm_tick(), before_tick);
        assert_eq!(vrm_spin_angle().to_bits(), before_spin.to_bits());
        assert_eq!(digest_all(), before_digest);

        // Overflowing plane normal [1e20, 0, 0] must fail parse_colliders and leave live state untouched.
        let mut overflow_plane = bad_roots.clone();
        let hair_col_idx = 14 + 3 * 3;
        overflow_plane[hair_col_idx] = 2.0;
        overflow_plane[hair_col_idx + 1] = 1e20;
        overflow_plane[hair_col_idx + 2] = 0.0;
        overflow_plane[hair_col_idx + 3] = 0.0;
        overflow_plane[skirt_col_tag_idx] = 0.0;
        write_staging(&overflow_plane);
        assert_eq!(vrm_step(1, 1), 0);
        assert_eq!(vrm_tick(), before_tick);
        assert_eq!(vrm_spin_angle().to_bits(), before_spin.to_bits());
        assert_eq!(digest_all(), before_digest);

        // Step multiple valid ticks, verify step_*_backup buffers do not grow unboundedly,
        // then trigger an in-closure error on tick >= 2 and verify exact transactional rollback.
        let valid_step = vec![
            0.0, 1.4, 0.0, 0.0, 0.0, 0.0, 1.0,
            0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 1.0,
            0.0, 0.85, 0.1,
            0.0866, 0.85, -0.05,
            -0.0866, 0.85, -0.05,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0,
        ];
        let mut steady_backup_lens = None;
        for step_idx in 0..4 {
            write_staging(&valid_step);
            assert_eq!(vrm_step(1, 1), 1);
            let lens = VRM_STATE.with_borrow(|rt| {
                let s = rt.sim.as_ref().expect("vrm sim active");
                (s.step_hair_backup.len(), s.step_skirt_backup.len())
            });
            assert!(lens.0 > 0 && lens.1 > 0);
            if step_idx >= 1 {
                if let Some(expected) = steady_backup_lens {
                    assert_eq!(
                        lens, expected,
                        "step backup buffers must stay constant after warmup"
                    );
                } else {
                    steady_backup_lens = Some(lens);
                }
            }
        }

        let after_valid_tick = vrm_tick();
        let after_valid_spin = vrm_spin_angle();
        let after_valid_digest = digest_all();

        // Mutate `hair` cleanly inside the closure, then force an overflow in `skirt.set_particle_pin`
        // (`wp - hips_frame.p = +3e38 - (-3e38) = +inf`) so the rollback branch must restore `hair`
        // and `skirt` from `step_*_backup` on tick >= 2.
        let mut overflowing_frame = valid_step.clone();
        overflowing_frame[0] = 0.5;
        overflowing_frame[7] = -3.0e38;
        overflowing_frame[14] = 3.0e38;
        write_staging(&overflowing_frame);
        assert_eq!(vrm_step(1, 1), 0);
        assert_eq!(vrm_tick(), after_valid_tick);
        assert_eq!(vrm_spin_angle().to_bits(), after_valid_spin.to_bits());
        assert_eq!(digest_all(), after_valid_digest);
    }
}
