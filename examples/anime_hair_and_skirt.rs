//! Anime character secondary motion: sprint, spin, and instant teleport in local space
//! with a 2-layer anisotropic pleated skirt, multilayer priority self-collision, proxy-to-render
//! skinning, 4 Cosserat elastic rod hair strands with gravity preload & cone limits,
//! Eulerian clumping grid, tapered-capsule body proxies, vortex wind, LOD, and 0-bit rollback.

use baryx::d3::prelude::*;
use baryx::math::{cos, max_f32, min_f32, sin};
use baryx::softbody::{
    AngleLimit3d, ClothProxySkinning3d, DihedralBendConstraint3d, DistanceConstraint3d,
    HairGridConfig3d, HairMaterial3d, HairStrandDesc3d, LocalCollider3d, LocalSpaceConfig3d,
    LraDistanceMode, SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d, SoftBodyLod3d,
    StrandGradient3d, VertexWeightMap3d, WindZone3d,
};

const DT: f32 = 1.0 / 60.0;

/// Merges two `SoftBodyAsset3d::cloth_anisotropic` sheets into a single 2-layer skirt:
/// layer 0 is the inner lining and layer 1 sits slightly outward in `+Z` with softer weft
/// compliance so multilayer priority self-collision keeps the outer layer strictly outside.
fn build_two_layer_anisotropic_skirt() -> Result<(SoftBodyAsset3d, usize), PhysicsError> {
    let cols = 6;
    let rows = 5;
    let layer_verts = cols * rows;
    let spacing_u = 0.09;
    let spacing_v = 0.10;

    let inner = SoftBodyAsset3d::cloth_anisotropic(
        cols, rows, spacing_u, spacing_v, 0.018, 1.0e-6, 1.5e-4, 4.0e-5, 2.0e-3, 1.0e-2, None,
    )?;
    let outer = SoftBodyAsset3d::cloth_anisotropic(
        cols, rows, spacing_u, spacing_v, 0.015, 1.5e-6, 2.5e-4, 6.0e-5, 3.0e-3, 2.0e-2, None,
    )?;

    let total = layer_verts * 2;
    let half_w = 0.5 * (cols - 1) as f32 * spacing_u;
    let mut rest = Vec::with_capacity(total);
    let mut weights = Vec::with_capacity(total);
    let mut radii = Vec::with_capacity(total);
    let mut distances = Vec::new();
    let mut bends = Vec::new();
    let mut faces = Vec::new();
    let mut wm = VertexWeightMap3d::uniform(total);

    for (layer_idx, (src, z_offset)) in [(&inner, 0.14_f32), (&outer, 0.175_f32)]
        .into_iter()
        .enumerate()
    {
        let base = layer_idx * layer_verts;
        for (i, &p) in src.rest_positions().iter().enumerate() {
            let row = i / cols;
            let v_frac = row as f32 / (rows - 1) as f32;
            let flare = z_offset + 0.03 * v_frac;
            rest.push(Vec3::new(p.x - half_w, 0.92 + p.y, flare));
            weights.push(src.inverse_masses()[i]);
            radii.push(0.012);
            let idx = base + i;
            wm.cloth_layer[idx] = layer_idx as u8;
            wm.world_transform_influence[idx] = 0.25 + 0.65 * v_frac;
            wm.damping[idx] = 1.4;
        }
        for d in src.distance_constraints() {
            distances.push(DistanceConstraint3d::new(
                [base + d.vertices[0], base + d.vertices[1]],
                d.rest_length,
                d.compliance,
            ));
        }
        for b in src.dihedral_bend_constraints() {
            bends.push(DihedralBendConstraint3d::new(
                [
                    base + b.vertices[0],
                    base + b.vertices[1],
                    base + b.vertices[2],
                    base + b.vertices[3],
                ],
                b.rest_angle,
                b.compliance,
            ));
        }
        for &f in src.faces() {
            faces.push([base + f[0], base + f[1], base + f[2]]);
        }
    }

    let asset = SoftBodyAsset3d::try_new(rest, weights, radii, distances, bends, Vec::new())?
        .with_faces(faces)?
        .with_generated_lra(LraDistanceMode::Geodesic, 1.06)?
        .with_vertex_weight_map(wm)?;
    Ok((asset, layer_verts))
}

/// Builds 4 stylized Cosserat elastic rod hair strands (twin-tails + side locks) with
/// gravity preload compensation and per-bone angular cone limits.
fn build_hair_asset() -> Result<SoftBodyAsset3d, PhysicsError> {
    let roots = [
        (
            Vec3::new(-0.14, 1.56, -0.05),
            Vec3::new(-0.30, -0.92, -0.25),
        ),
        (Vec3::new(0.14, 1.56, -0.05), Vec3::new(0.30, -0.92, -0.25)),
        (Vec3::new(-0.11, 1.54, 0.04), Vec3::new(-0.15, -0.97, 0.18)),
        (Vec3::new(0.11, 1.54, 0.04), Vec3::new(0.15, -0.97, 0.18)),
    ];
    let mut strands = Vec::with_capacity(roots.len());
    for (root, dir_raw) in roots {
        let dir = dir_raw.normalize_or_zero();
        let positions: Vec<Vec3> = (0..=5).map(|k| root + dir * (k as f32 * 0.09)).collect();
        let mut desc = HairStrandDesc3d::new(positions, 0.012);
        desc.material = HairMaterial3d {
            gravity_factor: StrandGradient3d::new(0.35, 1.0, 0.0, 1.0),
            bend_compliance: 4.0e-5,
            bend_compliance_multiplier: [0.4, 0.8, 1.3, 2.0],
            stretch_compliance: 1.0e-7,
            global_pose_stiffness: StrandGradient3d::new(0.18, 0.02, 0.0, 1.0),
            gravity_preload_factor: 0.75,
            radius: StrandGradient3d::new(0.012, 0.008, 0.0, 1.0),
            world_transform_influence: StrandGradient3d::new(0.15, 0.90, 0.0, 1.0),
            angle_limit: Some(1.05),
            enable_lra: true,
            ..Default::default()
        };
        strands.push(desc);
    }

    let asset = SoftBodyAsset3d::hair_strands(&strands)?;
    // Explicitly reinforce the root cone limit on strand 0 via `AngleLimit3d::from_rest`.
    let mut limits: Vec<AngleLimit3d> = asset.angle_limits().to_vec();
    limits[0] = AngleLimit3d::from_rest(0, 0, 1, asset.rest_positions(), 0.95, 1.0e-4)?;
    asset.with_angle_limits(limits)
}

fn body_proxies() -> [LocalCollider3d; 3] {
    [
        // Tapered torso proxy (wider shoulders -> narrower waist).
        LocalCollider3d::tapered_capsule(
            Vec3::new(0.0, 0.95, 0.0),
            Vec3::new(0.0, 1.48, 0.0),
            0.12,
            0.15,
        )
        .with_friction(0.15),
        // Left & right tapered thigh proxies protecting the inner skirt lining.
        LocalCollider3d::tapered_capsule(
            Vec3::new(-0.09, 0.45, 0.0),
            Vec3::new(-0.09, 0.90, 0.0),
            0.07,
            0.095,
        )
        .with_friction(0.15),
        LocalCollider3d::tapered_capsule(
            Vec3::new(0.09, 0.45, 0.0),
            Vec3::new(0.09, 0.90, 0.0),
            0.07,
            0.095,
        )
        .with_friction(0.15),
    ]
}

fn character_pose(tick: u32) -> BodyPose3d {
    if tick < 40 {
        // Phase 1: Sprint forward along +Z with slight sinusoidal sway.
        let t = tick as f32 * DT;
        BodyPose3d::new(Vec3::new(0.2 * sin(t * 4.0), 0.0, 4.5 * t), Quat::IDENTITY)
    } else if tick < 70 {
        // Phase 2: Rapid combat pirouette spin around +Y.
        let t0 = 39.0 * DT;
        let u = (tick - 39) as f32 * DT;
        let yaw = u * 9.0;
        BodyPose3d::new(
            Vec3::new(0.2 * sin(t0 * 4.0), 0.0, 4.5 * t0 + 1.2 * u),
            Quat::from_axis_angle(Vec3::Y, yaw),
        )
    } else {
        // Phase 3: Settling idle after an instant 50 m warp.
        BodyPose3d::new(
            Vec3::new(50.0, 0.0, -25.0),
            Quat::from_axis_angle(Vec3::Y, 1.2),
        )
    }
}

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let (skirt_asset, layer_verts) = build_two_layer_anisotropic_skirt()?;
    let hair_asset = build_hair_asset()?;

    // Bind a dense render garment sample (face centroids offset outward by 3 mm) to the proxy mesh.
    let render_rest: Vec<Vec3> = skirt_asset
        .faces()
        .iter()
        .map(|&[a, b, c]| {
            let pa = skirt_asset.rest_positions()[a];
            let pb = skirt_asset.rest_positions()[b];
            let pc = skirt_asset.rest_positions()[c];
            let centroid = (pa + pb + pc) * (1.0 / 3.0);
            let n = (pb - pa).cross(pc - pa).normalize_or_zero();
            centroid + n * 0.003
        })
        .collect();
    let skinning = ClothProxySkinning3d::bind(&skirt_asset, &render_rest)?;

    let local_space = LocalSpaceConfig3d {
        linear_inertia_scale: 0.45,
        angular_inertia_scale: 0.50,
        max_frame_linear_velocity: 12.0,
        max_frame_angular_velocity: 10.0,
        induced_wind_scale: 0.65,
    };

    let mut skirt = SoftBodyController3d::register(
        &mut world,
        1,
        skirt_asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 4,
            iterations: 2,
            damping: 1.0,
            enable_rigid_coupling: false,
            enable_self_collision: true,
            enable_surface_self_collision: true,
            aerodynamic_drag: 1.4,
            aerodynamic_lift: 0.4,
            local_space,
            ..Default::default()
        },
    )?;

    let mut hair = SoftBodyController3d::register(
        &mut world,
        2,
        hair_asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 4,
            iterations: 2,
            damping: 1.2,
            enable_rigid_coupling: false,
            local_space,
            hair_grid: HairGridConfig3d {
                enabled: true,
                grid_dims: [6, 6, 6],
                padding: 0.12,
                velocity_blend: StrandGradient3d::new(0.08, 0.02, 0.0, 1.0),
                density_force_factor: 0.25,
            },
            ..Default::default()
        },
    )?;

    let proxies = body_proxies();
    skirt.set_local_colliders(&proxies)?;
    hair.set_local_colliders(&proxies)?;

    let vortex = [WindZone3d::Vortex {
        center: Vec3::new(0.0, 1.1, 2.0),
        axis: Vec3::Y,
        tangential_speed: 6.0,
        inward_pull: 0.5,
        radius: 1.5,
    }];
    skirt.set_wind_zones(&vortex)?;
    hair.set_wind_zones(&vortex)?;

    let mut checkpoint = World3dSnapshot::default();
    world.capture_snapshot(&mut checkpoint);

    let run = |world: &mut World3d,
               skirt: &mut SoftBodyController3d,
               hair: &mut SoftBodyController3d|
     -> Result<([u8; 32], f32, f32, f32, SoftBodyLod3d), PhysicsError> {
        let mut max_speed_post_teleport = 0.0_f32;
        let mut min_layer_gap = f32::INFINITY;
        let mut max_hair_swing = 0.0_f32;
        let mut local_skirt = vec![Vec3::ZERO; skirt.particle_count()];

        for tick in 1..=90u32 {
            let pose = character_pose(tick);
            if tick == 70 {
                // Instant 50 m warp: strips carried sprint/spin velocities with zero fling.
                skirt.on_teleport(pose)?;
                hair.on_teleport(pose)?;
            } else {
                skirt.set_reference_frame(pose, DT)?;
                hair.set_reference_frame(pose, DT)?;
            }

            if tick == 80 {
                // Distant-camera LOD blend & 2-tick decimation.
                skirt.set_lod_state(0.65, 2)?;
                hair.set_lod_state(0.65, 2)?;
            }

            skirt.prepare_step(world, DT, &InlineScheduler)?;
            hair.prepare_step(world, DT, &InlineScheduler)?;
            world.step(DT)?;

            skirt.read_local_positions(&mut local_skirt)?;
            for &p in &local_skirt {
                assert!(p.is_finite());
            }
            // Check hem outer layer stays outside inner lining in local Z.
            let hem_start = layer_verts - 6;
            for c in 0..6 {
                let z_in = local_skirt[hem_start + c].z;
                let z_out = local_skirt[layer_verts + hem_start + c].z;
                min_layer_gap = min_f32(min_layer_gap, z_out - z_in);
            }

            if tick == 71 {
                for &v in skirt.particle_velocities() {
                    max_speed_post_teleport = max_f32(max_speed_post_teleport, v.length());
                }
                for &v in hair.particle_velocities() {
                    max_speed_post_teleport = max_f32(max_speed_post_teleport, v.length());
                }
            }

            let mut local_hair = vec![Vec3::ZERO; hair.particle_count()];
            hair.read_local_positions(&mut local_hair)?;
            for (i, &p) in local_hair.iter().enumerate() {
                assert!(p.is_finite());
                let disp = (p - hair.asset().rest_positions()[i]).length();
                max_hair_swing = max_f32(max_hair_swing, disp);
            }
        }

        Ok((
            world.state_digest(DigestMode::ExactInternal)?,
            min_layer_gap,
            max_speed_post_teleport,
            max_hair_swing,
            skirt.lod_state(),
        ))
    };

    let (digest_a, min_layer_gap, max_tp_speed, max_hair_swing, lod) =
        run(&mut world, &mut skirt, &mut hair)?;

    // Evaluate proxy-to-render cloth skinning with zero allocations.
    let mut render_out = vec![Vec3::ZERO; skinning.render_vertex_count()];
    let written = skirt.evaluate_render_positions(&skinning, &mut render_out)?;
    assert_eq!(written, render_out.len());
    assert!(render_out.iter().all(|p| p.is_finite() && p.x > 48.0));

    // Verify 0-bit exact snapshot rollback & replay across both controllers.
    world.restore_snapshot(&checkpoint)?;
    let (digest_b, _, _, _, _) = run(&mut world, &mut skirt, &mut hair)?;

    assert_eq!(digest_a, digest_b);
    assert!(
        min_layer_gap > -0.015,
        "outer skirt layer should remain outside inner lining: min_layer_gap={min_layer_gap}"
    );
    assert!(
        max_tp_speed < 25.0,
        "on_teleport must prevent velocity explosion: max_tp_speed={max_tp_speed}"
    );
    assert!(
        max_hair_swing > 0.02,
        "hair strands should react dynamically to sprint, spin, and vortex wind"
    );
    assert_eq!(
        lod,
        SoftBodyLod3d {
            blend: 0.65,
            step_interval: 2
        }
    );

    // Ensure cos is also referenced for any radial checks if needed.
    let _ = cos(0.0_f32);
    println!(
        "skirt_verts={} (2 layers) render_verts={} hair_verts={} hair_rods={} angle_limits={} min_layer_gap={min_layer_gap:.4}m post_teleport_max_v={max_tp_speed:.2}m/s hair_swing={max_hair_swing:.3}m lod=({:.2},x{}) exact_replay=true",
        skirt.particle_count(),
        written,
        hair.particle_count(),
        hair.asset().rod_stretch_shear_constraints().len(),
        hair.asset().angle_limits().len(),
        lod.blend,
        lod.step_interval
    );
    Ok(())
}
