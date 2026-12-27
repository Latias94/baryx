//! Comprehensive 6-layer verification suite for v0.4 anime hair & cloth secondary motion,
//! local-space simulation, Cosserat rods, local proxy colliders, multilayer cloth self-collision,
//! 3D hair clumping grid, wind zones, vertex-split tearing, plasticity, Neo-Hookean FEM, and LOD.
#![forbid(unsafe_code)]

use ::core::f32::consts::{PI, TAU};
use baryx_3d::*;
use baryx_core::RollbackParticipant;
use baryx_foundation::math::{abs_f32, clamp_f32, cos, max_f32, sin, sqrt_f32};
use baryx_softbody::*;

const DT: f32 = 1.0 / 60.0;

// ============================================================================
// Helpers
// ============================================================================

fn make_vertical_strand(root: Vec3, segs: usize, seg_len: f32, dir: Vec3) -> Vec<Vec3> {
    let d = dir.normalize_or_zero();
    (0..=segs)
        .map(|k| root + d * (k as f32 * seg_len))
        .collect()
}

/// Builds a 2-layer cylindrical pleated skirt around the Y axis (`y = 0` waist down to `-height`).
/// Layer 0 is the smooth inner lining (`radius_inner`); Layer 1 is the outer pleated skirt
/// (`radius_outer > radius_inner`) with anisotropic warp/weft stiffness.
fn build_two_layer_pleated_skirt(
    cols: usize,
    rows: usize,
    height: f32,
    radius_inner: f32,
    radius_outer: f32,
    pleat_amp: f32,
) -> (SoftBodyAsset3d, usize) {
    let layer_verts = cols * rows;
    let total_verts = layer_verts * 2;
    let mut rest = Vec::with_capacity(total_verts);
    let mut weights = Vec::with_capacity(total_verts);
    let mut radii = Vec::with_capacity(total_verts);
    let mut distances = Vec::new();
    let mut faces = Vec::new();
    let mut bends = Vec::new();
    let mut wm = VertexWeightMap3d::uniform(total_verts);

    let inv_mass = 1.0 / 0.015;
    let dy = height / (rows - 1) as f32;

    for layer in 0..2usize {
        let base_r = if layer == 0 {
            radius_inner
        } else {
            radius_outer
        };
        let v_offset = layer * layer_verts;
        for r in 0..rows {
            let v_frac = r as f32 / (rows - 1) as f32;
            let flare = 1.0 + 0.35 * v_frac;
            let y = -(r as f32) * dy;
            for c in 0..cols {
                // Align a front pleat with the kicking thigh instead of straddling it.
                let theta = ((c as f32 + 0.45) / cols as f32) * TAU;
                let pleat = if layer == 1 {
                    pleat_amp * v_frac * cos(theta * 6.0)
                } else {
                    0.0
                };
                let rad = base_r * flare + pleat;
                let p = Vec3::new(rad * cos(theta), y, rad * sin(theta));
                let idx = v_offset + r * cols + c;
                rest.push(p);
                weights.push(if r == 0 { 0.0 } else { inv_mass });
                radii.push(0.008);
                wm.cloth_layer[idx] = layer as u8;
                wm.world_transform_influence[idx] = 0.25 + 0.65 * v_frac;
                wm.damping[idx] = 1.5;
            }
        }

        let mut tri_edges = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let a = v_offset + r * cols + c;
                let b = v_offset + r * cols + ((c + 1) % cols);
                // Weft (circumferential) edge - softer so pleats flow smoothly.
                distances.push(DistanceConstraint3d::new(
                    [a, b],
                    (rest[b] - rest[a]).length(),
                    2.0e-4,
                ));
                if r + 1 < rows {
                    let c_down = v_offset + (r + 1) * cols + c;
                    let d_diag = v_offset + (r + 1) * cols + ((c + 1) % cols);
                    // Warp (vertical) edge - stiff so skirt resists vertical sag.
                    distances.push(DistanceConstraint3d::new(
                        [a, c_down],
                        (rest[c_down] - rest[a]).length(),
                        1.0e-6,
                    ));
                    // Crossed diagonal shear edges.
                    distances.push(DistanceConstraint3d::new(
                        [a, d_diag],
                        (rest[d_diag] - rest[a]).length(),
                        5.0e-5,
                    ));
                    distances.push(DistanceConstraint3d::new(
                        [b, c_down],
                        (rest[c_down] - rest[b]).length(),
                        5.0e-5,
                    ));
                    // Outward-facing CCW triangles (normal points radially outward from Y axis!).
                    // Along +theta is tangent `(-sin, 0, cos)`, downward is `(0, -1, 0)`.
                    // `(+theta) x (-Y) = (+cos, 0, +sin)` = outward radial!
                    let f0 = [a, b, d_diag];
                    let f1 = [a, d_diag, c_down];
                    faces.push(f0);
                    faces.push(f1);
                    for [i, j, k] in [f0, f1] {
                        for [u, v, w] in [[i, j, k], [j, k, i], [k, i, j]] {
                            tri_edges.push((u.min(v), u.max(v), w));
                        }
                    }
                }
            }
        }
        tri_edges.sort_unstable();
        for group in tri_edges.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
            let (i, j, k) = group[0];
            if let Some(&(_, _, l)) = group.get(1)
                && let Ok(bend) = DihedralBendConstraint3d::from_rest([i, j, k, l], &rest, 2.0e-3)
            {
                bends.push(bend);
            }
        }
    }

    let asset = SoftBodyAsset3d::try_new(rest, weights, radii, distances, bends, Vec::new())
        .unwrap()
        .with_faces(faces)
        .unwrap()
        .with_vertex_weight_map(wm)
        .unwrap();
    (asset, layer_verts)
}

// ============================================================================
// Layer 1: Local-Space Simulation, Inertia Scaling & Teleport Reset
// ============================================================================

#[test]
fn layer1_local_space_sprint_spin_teleport_and_velocity_caps() {
    let cloth_asset = SoftBodyAsset3d::cloth_grid(5, 5, 0.1, 0.02, 1e-6, 1e-3).unwrap();
    let n = cloth_asset.particle_count();

    // 1A. inertia = 0.0 during 20 m/s sprint AND 720 deg/s spin -> local displacement < 1e-4 m!
    {
        let mut w = World3d::new();
        let cfg = SoftBodyConfig3d {
            gravity_scale: 0.0,
            enable_rigid_coupling: false,
            local_space: LocalSpaceConfig3d {
                linear_inertia_scale: 0.0,
                angular_inertia_scale: 0.0,
                max_frame_linear_velocity: 100.0,
                max_frame_angular_velocity: 100.0,
                induced_wind_scale: 0.0,
            },
            ..Default::default()
        };
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            cloth_asset.clone(),
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            cfg,
        )
        .unwrap();

        let omega = 4.0 * PI; // 720 deg/s
        let mut local_pos = vec![Vec3::ZERO; n];
        for tick in 1..=60 {
            let t = tick as f32 * DT;
            let pos = Vec3::new(20.0 * t, 0.0, 0.0);
            let rot = Quat::from_axis_angle(Vec3::Y, omega * t);
            ctrl.set_reference_frame(BodyPose3d::new(pos, rot), DT)
                .unwrap();
            ctrl.step(&mut w, DT).unwrap();
            ctrl.read_local_positions(&mut local_pos).unwrap();
            for (i, &p) in local_pos.iter().enumerate() {
                let err = (p - cloth_asset.rest_positions()[i]).length();
                assert!(
                    err < 1e-4,
                    "inertia=0.0 local drift at tick {tick}, v={i}: {err} m"
                );
            }
        }
    }

    // 1B. inertia = 0.3 during 20 m/s sprint trails smoothly with 0 penetration against torso capsule.
    {
        let mut w = World3d::new();
        let cfg = SoftBodyConfig3d {
            enable_rigid_coupling: false,
            damping: 2.0,
            local_space: LocalSpaceConfig3d {
                linear_inertia_scale: 0.3,
                angular_inertia_scale: 0.3,
                max_frame_linear_velocity: 30.0,
                max_frame_angular_velocity: 30.0,
                induced_wind_scale: 0.25,
            },
            ..Default::default()
        };
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            2,
            cloth_asset.clone(),
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            cfg,
        )
        .unwrap();
        // Torso capsule sits cleanly in front of the hanging cape (clear of the pinned top row
        // at z=0 with particle radius 0.04 m) so movable cape vertices never penetrate the body.
        let torso = LocalCollider3d::capsule(
            Vec3::new(0.2, -0.10, 0.165),
            Vec3::new(0.2, -0.45, 0.165),
            0.12,
        );
        ctrl.set_local_colliders(&[torso]).unwrap();

        let mut local_pos = vec![Vec3::ZERO; n];
        let mut max_trail_x = 0.0_f32;
        for tick in 1..=60 {
            let t = tick as f32 * DT;
            let pos = Vec3::new(20.0 * t, 0.0, 0.0);
            ctrl.set_reference_frame(BodyPose3d::new(pos, Quat::IDENTITY), DT)
                .unwrap();
            ctrl.step(&mut w, DT).unwrap();
            ctrl.read_local_positions(&mut local_pos).unwrap();
            let bottom_dx = cloth_asset.rest_positions()[n - 1].x - local_pos[n - 1].x;
            max_trail_x = max_f32(max_trail_x, bottom_dx);
            for (i, &p) in local_pos.iter().enumerate() {
                let sd = torso.shape.signed_distance(p) - cloth_asset.collision_radii()[i];
                assert!(
                    sd >= -1e-3,
                    "torso penetration at tick {tick} v={i}: sd={sd}"
                );
            }
        }
        assert!(
            max_trail_x > 0.05 && max_trail_x < 0.6,
            "inertia=0.3 should trail smoothly behind sprint: max_trail_x={max_trail_x}"
        );

        // 1C. 100 m on_teleport produces zero residual velocity spike and zero stretch!
        let mut pre_local = vec![Vec3::ZERO; n];
        ctrl.read_local_positions(&mut pre_local).unwrap();
        ctrl.on_teleport(BodyPose3d::new(
            Vec3::new(120.0, 5.0, -30.0),
            Quat::IDENTITY,
        ))
        .unwrap();
        ctrl.step(&mut w, DT).unwrap();
        let mut post_local = vec![Vec3::ZERO; n];
        ctrl.read_local_positions(&mut post_local).unwrap();
        let post_vels = ctrl.particle_velocities().to_vec();
        let max_v = post_vels.iter().map(|v| v.length()).fold(0.0_f32, max_f32);
        assert!(
            max_v < 15.0,
            "100 m teleport must not inject huge velocity spike: max_v={max_v}"
        );
        // Verify edge lengths did not explode on teleport.
        for e in cloth_asset.distance_constraints() {
            let [a, b] = e.vertices;
            let stretch = (post_local[b] - post_local[a]).length() / e.rest_length;
            assert!(
                stretch < 1.15,
                "100 m teleport caused abnormal stretch ratio {stretch}"
            );
        }
    }

    // 1D. Per-vertex world_transform_influence gradient + velocity cap comparison.
    {
        let mut wm = VertexWeightMap3d::uniform(n);
        for (i, wti) in wm.world_transform_influence.iter_mut().enumerate().take(n) {
            let row = i / 5;
            *wti = if row <= 2 { 0.0 } else { 1.0 };
        }
        let graded_asset = cloth_asset.clone().with_vertex_weight_map(wm).unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            3,
            graded_asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                enable_rigid_coupling: false,
                local_space: LocalSpaceConfig3d {
                    linear_inertia_scale: 1.0,
                    angular_inertia_scale: 1.0,
                    max_frame_linear_velocity: 5.0, // Caps 100 m/s dodge!
                    max_frame_angular_velocity: 5.0,
                    induced_wind_scale: 0.0,
                },
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.set_reference_frame(BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), DT)
            .unwrap();
        // Sudden 100 m/s dash capped to 5 m/s!
        ctrl.set_reference_frame(
            BodyPose3d::new(Vec3::new(100.0 * DT, 0.0, 0.0), Quat::IDENTITY),
            DT,
        )
        .unwrap();
        ctrl.step(&mut w, DT).unwrap();
        let max_v = ctrl
            .particle_velocities()
            .iter()
            .map(|v| v.length())
            .fold(0.0_f32, max_f32);
        assert!(
            max_v < 8.0,
            "max_frame_linear_velocity=5 should cap 100 m/s dodge spike: max_v={max_v}"
        );
    }
}

// ============================================================================
// Layer 2: Cosserat Rod / SpringBone Oracles
// ============================================================================

#[test]
fn layer2_cosserat_cantilever_euler_bernoulli_trend() {
    // Horizontal cantilever rod clamped at root (`clamp_root_tangent = true` -> rod 0 Bishop frame fixed!).
    // Verify tip deflection scales monotonically and closely with F * L^3 * bend_compliance.
    let measure_deflection = |segs: usize, seg_len: f32, bend_comp: f32, tip_force: f32| -> f32 {
        let mut desc = HairStrandDesc3d::new(
            make_vertical_strand(Vec3::ZERO, segs, seg_len, Vec3::X),
            0.05,
        );
        desc.clamp_root_tangent = true;
        desc.material.gravity_factor = StrandGradient3d::constant(0.0);
        desc.material.bend_compliance = bend_comp;
        desc.material.bend_compliance_multiplier = [1.0; 4];
        desc.material.stretch_compliance = 1e-8;
        desc.material.enable_lra = false;
        desc.material.linear_damping_scale = 4.0;
        desc.material.angular_damping = 6.0;
        let asset = SoftBodyAsset3d::hair_strands(&[desc]).unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                substeps: 8,
                iterations: 8,
                gravity_scale: 0.0,
                damping: 3.0,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        let tip = ctrl.particle_count() - 1;
        for _ in 0..240 {
            ctrl.apply_particle_impulse(tip, Vec3::new(0.0, -tip_force * DT, 0.0))
                .unwrap();
            ctrl.step(&mut w, DT).unwrap();
        }
        -ctrl.particle_position(tip).unwrap().y
    };

    // Baseline: L = 0.8 m (8 * 0.1 m), bend_comp = 0.02, F = 0.05 N.
    let d_base = measure_deflection(8, 0.1, 0.02, 0.05);
    let d_2f = measure_deflection(8, 0.1, 0.02, 0.10);
    let d_2c = measure_deflection(8, 0.1, 0.04, 0.05);
    let d_longer = measure_deflection(8, 0.125, 0.02, 0.05); // L_ratio = 1.25 -> L^3 ~ 1.953

    assert!(d_base > 0.005 && d_base < 0.25, "d_base={d_base}");
    // Linearity in force F: d(2F) / d(F) ≈ 2.0 (small-deflection Euler-Bernoulli).
    let f_ratio = d_2f / d_base;
    assert!(
        (1.65..=2.25).contains(&f_ratio),
        "force scaling ratio={f_ratio} (d_base={d_base}, d_2f={d_2f})"
    );
    // Linearity in compliance (1/EI): d(2*comp) / d(comp) ≈ 2.0.
    let c_ratio = d_2c / d_base;
    assert!(
        (1.65..=2.25).contains(&c_ratio),
        "compliance scaling ratio={c_ratio} (d_base={d_base}, d_2c={d_2c})"
    );
    // Cubic-like growth with length L^3 (1.25^3 = 1.953; discrete 8-seg rod scales strongly > L^2).
    let l_ratio = d_longer / d_base;
    assert!(
        l_ratio > 1.55 && l_ratio < 2.6,
        "length scaling ratio={l_ratio} (d_base={d_base}, d_longer={d_longer})"
    );
}

#[test]
fn layer2_cosserat_ribbon_spin_crosswind_zero_flip_and_length_drift() {
    let segs = 10;
    let seg_len = 0.08;
    let mut desc = HairStrandDesc3d::new(
        make_vertical_strand(Vec3::new(0.08, 0.0, 0.0), segs, seg_len, -Vec3::Y),
        0.01,
    );
    desc.material = HairMaterial3d::ribbon();
    // Match the physical diameter to the 30 mm rendered width below.
    desc.material.radius = StrandGradient3d::constant(0.015);
    desc.material.stretch_compliance = 1.0e-8;
    desc.material.global_pose_stiffness = StrandGradient3d::new(0.04, 0.0, 0.0, 0.35);
    desc.material.world_transform_influence = StrandGradient3d::new(0.15, 0.85, 0.0, 1.0);
    desc.material.angle_limit = Some(PI * 0.45);
    let asset = SoftBodyAsset3d::hair_strands(&[desc]).unwrap();
    let rest_len: f32 = segs as f32 * seg_len;

    // Bind dense render vertices around the guide strand.
    let mut render_rest = Vec::new();
    for k in 0..=segs {
        let base = asset.rest_positions()[k];
        render_rest.push(base + Vec3::new(0.015, 0.0, 0.0));
        render_rest.push(base + Vec3::new(-0.015, 0.0, 0.0));
    }
    let binding = RenderStrandBinding3d::bind(&asset, &render_rest, 2).unwrap();

    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset.clone(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 6,
            iterations: 4,
            // Broadside flat ribbon drag coefficient.
            aerodynamic_drag: 2.0,
            enable_rigid_coupling: false,
            local_space: LocalSpaceConfig3d {
                linear_inertia_scale: 0.4,
                angular_inertia_scale: 0.4,
                max_frame_linear_velocity: 20.0,
                max_frame_angular_velocity: 20.0,
                induced_wind_scale: 0.1,
            },
            ..Default::default()
        },
    )
    .unwrap();
    ctrl.set_wind(Vec3::new(5.0, 0.0, 2.5)).unwrap();

    let rod_n = asset.rod_stretch_shear_constraints().len();
    let mut prev_rots = vec![Quat::IDENTITY; rod_n];
    let mut curr_rots = vec![Quat::IDENTITY; rod_n];
    let mut render_out = vec![Vec3::ZERO; binding.render_vertex_count()];
    let mut local_pos = vec![Vec3::ZERO; asset.particle_count()];
    let mut max_drift = 0.0;
    let mut max_tip_angle_rad = 0.0_f32;
    ctrl.read_rod_rotations(&mut prev_rots).unwrap();

    ctrl.set_reference_frame(BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), DT)
        .unwrap();
    let omega = 4.0 * PI; // 720 deg/s spin
    for tick in 1..=300 {
        let t = tick as f32 * DT;
        let rot = Quat::from_axis_angle(Vec3::Y, omega * t);
        ctrl.set_reference_frame(BodyPose3d::new(Vec3::ZERO, rot), DT)
            .unwrap();
        ctrl.step(&mut w, DT).unwrap();

        // Check Bishop frame continuity: zero 180-degree flips between consecutive ticks or adjacent rods!
        ctrl.read_rod_rotations(&mut curr_rots).unwrap();
        for r in 0..rod_n {
            assert!(curr_rots[r].is_finite());
            // Twist continuity along the ribbon: consecutive rods' normal axes must never flip 180 deg.
            if r > 0 {
                let n0 = curr_rots[r - 1].rotate(Vec3::X);
                let n1 = curr_rots[r].rotate(Vec3::X);
                assert!(
                    n0.dot(n1) > 0.2,
                    "180-deg Bishop flip detected at tick {tick}, rod {r}: dot={}",
                    n0.dot(n1)
                );
            }
        }
        prev_rots.copy_from_slice(&curr_rots);

        // Anti-Goodhart motion check: track actual ribbon deflection angle from rest (-Y).
        ctrl.read_local_positions(&mut local_pos).unwrap();
        let chord = (local_pos[segs] - local_pos[0]).normalize_or_zero();
        let cos_a = clamp_f32((-Vec3::Y).dot(chord), -1.0, 1.0);
        let sin_a = (-Vec3::Y).cross(chord).length();
        let ang = baryx_foundation::math::atan2(sin_a, cos_a);
        max_tip_angle_rad = max_f32(max_tip_angle_rad, ang);

        // Verify total strand length drift stays < 0.5%.
        let pos = ctrl.particle_positions();
        let mut cur_len = 0.0_f32;
        for k in 0..segs {
            cur_len += (pos[k + 1] - pos[k]).length();
        }
        let drift = abs_f32(cur_len - rest_len) / rest_len;
        max_drift = max_f32(max_drift, drift);
        assert!(
            drift < 0.005,
            "ribbon length drift {drift:.4} >= 0.5% at tick {tick}"
        );

        // Verify render strand interpolation produces finite positions following guide strand.
        ctrl.interpolate_render_strands(&binding, &mut render_out)
            .unwrap();
        for &rp in &render_out {
            assert!(rp.is_finite());
        }
        // Ribbon width between left/right render vertices stays ~0.03 m without collapsing!
        let tip_w = (render_out[render_out.len() - 2] - render_out[render_out.len() - 1]).length();
        assert!(
            abs_f32(tip_w - 0.03) < 0.005,
            "ribbon width distorted at tick {tick}: {tip_w}"
        );
    }

    // Must genuinely flow under 720 deg/s spin + 5 m/s crosswind (never a frozen rigid rod!).
    let max_tip_deg = max_tip_angle_rad * (180.0 / PI);
    eprintln!("ribbon peak {max_tip_deg:.2} deg, maximum relative length drift {max_drift:.6}");
    assert!(
        max_tip_deg >= 25.0,
        "Cosserat ribbon barely deflected under spin + crosswind: {max_tip_deg:.2} deg (expected >= 25 deg)"
    );
}

#[test]
fn layer2_gravity_preload_and_gradient_step_dependence() {
    // 1. StrandGradient3d step-dependence oracle: dt=1/60 vs 2*(1/120).
    let g = StrandGradient3d::new(0.2, 0.8, 0.1, 0.9);
    // Exact endpoint parity via make_step_dependent:
    let g_full = g.make_step_dependent(1.0);
    let g_half = g.make_step_dependent(0.5);
    for frac in [0.0_f32, 0.1, 0.9, 1.0] {
        let k1 = g_full.sample(frac);
        let kh = g_half.sample(frac);
        let after_one = 10.0 * k1;
        let mid = 10.0 * kh;
        let after_two = mid + (10.0 - mid) * kh;
        assert!(
            abs_f32(after_one - after_two) < 1e-5,
            "endpoint make_step_dependent mismatch at frac={frac}: {after_one} vs {after_two}"
        );
    }
    // Exact interior & endpoint parity across every strand fraction via sample_step_dependent:
    for step in 0..=10 {
        let frac = step as f32 * 0.1;
        let k1 = g.sample_step_dependent(frac, 1.0);
        let kh = g.sample_step_dependent(frac, 0.5);
        let after_one = 10.0 * k1;
        let mid = 10.0 * kh;
        let after_two = mid + (10.0 - mid) * kh;
        assert!(
            abs_f32(after_one - after_two) < 1e-5,
            "sample_step_dependent mismatch at frac={frac}: {after_one} vs {after_two}"
        );
    }

    // 2. Gravity preload oracle: horizontal hair strand under -9.81 Y gravity.
    //    Verify BOTH clamped-root (`clamp_root_tangent = true`) AND elastic-root (`false`):
    //    with preload=0.0, tip sags visibly; with preload=1.0, initial sag is < 1e-3 m!
    for clamp_root in [true, false] {
        let run_sag = |preload: f32| -> f32 {
            let mut desc =
                HairStrandDesc3d::new(make_vertical_strand(Vec3::ZERO, 6, 0.08, Vec3::X), 0.02);
            desc.clamp_root_tangent = clamp_root;
            desc.material.gravity_factor = StrandGradient3d::constant(1.0);
            desc.material.bend_compliance = 0.06;
            desc.material.bend_compliance_multiplier = [1.0; 4];
            desc.material.stretch_compliance = 1.0e-7;
            desc.material.gravity_preload_factor = preload;
            desc.material.enable_lra = false;
            desc.initial_gravity = Vec3::new(0.0, -9.81, 0.0);
            let asset = SoftBodyAsset3d::hair_strands(&[desc]).unwrap();
            let mut w = World3d::new();
            let mut ctrl = SoftBodyController3d::register(
                &mut w,
                1,
                asset,
                BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
                SoftBodyConfig3d {
                    substeps: 8,
                    iterations: 8,
                    damping: 6.0,
                    enable_rigid_coupling: false,
                    ..Default::default()
                },
            )
            .unwrap();
            for _ in 0..60 {
                ctrl.step(&mut w, DT).unwrap();
            }
            abs_f32(ctrl.particle_position(6).unwrap().y)
        };

        let sag_unloaded = run_sag(0.0);
        let sag_preloaded = run_sag(1.0);
        assert!(
            sag_unloaded > 0.015,
            "unloaded strand (clamp_root={clamp_root}) should sag visibly: {sag_unloaded}"
        );
        assert!(
            sag_preloaded < 1e-3,
            "gravity_preload_factor=1.0 (clamp_root={clamp_root}) must yield < 1e-3 m sag: got {sag_preloaded} m (vs unloaded {sag_unloaded} m)"
        );
    }
}

#[test]
fn layer2_default_hair_material_flows_smoothly_without_root_kink() {
    // Anti-Goodhart regression test: a real VRM-scale 6-bone hair lock (seg_len = 0.05 m,
    // mass = 0.01 kg) built with 100% DEFAULT HairMaterial3d & HairStrandDesc3d must flow
    // smoothly in a moderate 5 m/s breeze WITHOUT:
    //   1) freezing like steel wire (unit-mass 1e-5 compliance bug), or
    //   2) locking Bone 0 near 0 deg while kinking Bone 1 > 60 deg (clamped-root bug).
    let segs = 6usize;
    let seg_len = 0.05_f32;
    let pts = make_vertical_strand(Vec3::ZERO, segs, seg_len, -Vec3::Y);
    let desc = HairStrandDesc3d::new(pts.clone(), 0.01);
    assert!(!desc.clamp_root_tangent);
    let asset = SoftBodyAsset3d::hair_strands(&[desc]).unwrap();

    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 4,
            iterations: 16,
            damping: 0.5,
            aerodynamic_drag: 2.0,
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();
    ctrl.set_wind(Vec3::new(5.0, 0.0, 0.0)).unwrap();

    for _ in 0..90 {
        ctrl.step(&mut w, DT).unwrap();
    }

    // A small-deflection cantilever gives theta0 = 4 alpha0 q L^2 / 2.
    // Check the moderate breeze against its actual cylindrical line load.
    let line_load = 0.5 * 1.225 * 2.0 * 0.016 * 25.0;
    let theta0 =
        4.0 * HairMaterial3d::default().bend_compliance_at(0.0) * line_load * 0.3 * 0.3 * 0.5;
    let edge = ctrl.particle_position(1).unwrap() - ctrl.particle_position(0).unwrap();
    let measured = baryx_foundation::math::atan2(edge.x, -edge.y);
    assert!(
        abs_f32(measured / theta0 - 1.0) < 0.35,
        "root {measured} expected {theta0}"
    );
    // Scale the gust to a 20-degree unloaded root moment using q proportional to v^2.
    // Deflection reduces projected area, so the observed angle should be smaller.
    ctrl.set_wind(Vec3::X * (5.0 * sqrt_f32((20.0 * PI / 180.0) / theta0)))
        .unwrap();
    for _ in 0..90 {
        ctrl.step(&mut w, DT).unwrap();
    }
    let pos = ctrl.particle_positions();
    let mut seg_deg = Vec::with_capacity(segs);
    for k in 0..segs {
        let dir = (pos[k + 1] - pos[k]).normalize_or_zero();
        let cos_a = clamp_f32((-Vec3::Y).dot(dir), -1.0, 1.0);
        let sin_a = (-Vec3::Y).cross(dir).length();
        seg_deg.push(baryx_foundation::math::atan2(sin_a, cos_a) * (180.0 / PI));
    }

    assert!(
        seg_deg[0] >= 8.0,
        "default HairStrandDesc3d must let Bone 0 pivot smoothly (not welded rigid!): seg_deg={seg_deg:?}"
    );
    assert!(
        *seg_deg.last().unwrap() >= 25.0,
        "default HairMaterial3d must flow visibly in the gust (not steel rebar!): seg_deg={seg_deg:?}"
    );
    let kink_ratio = seg_deg[1] / seg_deg[0];
    assert!(
        kink_ratio < 3.5,
        "root-to-seg1 bend must be smooth without a sharp kink: seg_deg={seg_deg:?} (ratio={kink_ratio:.2})"
    );
}

// ============================================================================
// Layer 3: Anime Combat Torture (120 deg High-Kick + Crouch + Roll)
// ============================================================================

#[test]
fn layer3_anime_combat_torture_two_layer_skirt_and_twintails_zero_penetration() {
    // 2-layer pleated skirt (inner lining layer 0 + outer pleated skirt layer 1).
    let (skirt_asset, layer_verts) = build_two_layer_pleated_skirt(12, 5, 0.30, 0.16, 0.193, 0.012);
    // Twin-tails attached to head at (+/-0.10, 0.55, -0.05).
    let mut left_tail = HairStrandDesc3d::new(
        make_vertical_strand(
            Vec3::new(-0.10, 0.55, -0.05),
            7,
            0.08,
            Vec3::new(-0.1, -1.0, -0.1),
        ),
        0.01,
    );
    left_tail.material = HairMaterial3d::silky_hair();
    left_tail.material.radius = StrandGradient3d::new(0.01, 0.008, 0.0, 1.0);
    left_tail.material.world_transform_influence = StrandGradient3d::new(0.15, 0.75, 0.0, 1.0);
    let mut right_tail = HairStrandDesc3d::new(
        make_vertical_strand(
            Vec3::new(0.10, 0.55, -0.05),
            7,
            0.08,
            Vec3::new(0.1, -1.0, -0.1),
        ),
        0.01,
    );
    right_tail.material = left_tail.material;
    let hair_asset = SoftBodyAsset3d::hair_strands(&[left_tail, right_tail]).unwrap();

    let mut w = World3d::new();
    let skirt_cfg = SoftBodyConfig3d {
        substeps: 6,
        iterations: 4,
        damping: 2.0,
        enable_rigid_coupling: false,
        enable_self_collision: true,
        enable_surface_self_collision: true,
        local_space: LocalSpaceConfig3d {
            linear_inertia_scale: 0.3,
            angular_inertia_scale: 0.3,
            max_frame_linear_velocity: 15.0,
            max_frame_angular_velocity: 15.0,
            induced_wind_scale: 0.15,
        },
        ..Default::default()
    };
    let mut skirt = SoftBodyController3d::register(
        &mut w,
        1,
        skirt_asset.clone(),
        BodyPose3d::new(Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY),
        skirt_cfg,
    )
    .unwrap();

    let hair_cfg = SoftBodyConfig3d {
        substeps: 6,
        iterations: 4,
        damping: 2.0,
        enable_rigid_coupling: false,
        local_space: skirt_cfg.local_space,
        ..Default::default()
    };
    let mut hair = SoftBodyController3d::register(
        &mut w,
        2,
        hair_asset.clone(),
        BodyPose3d::new(Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY),
        hair_cfg,
    )
    .unwrap();

    let build_body_proxies = |kick_rad: f32, crouch_rad: f32| -> [LocalCollider3d; 5] {
        // Pelvis/torso capsule + head sphere + two TaperedCapsule legs (right leg kicks up to 120 deg!).
        let pelvis =
            LocalCollider3d::capsule(Vec3::new(0.0, 0.05, 0.0), Vec3::new(0.0, 0.42, 0.0), 0.125);
        let head = LocalCollider3d::sphere(Vec3::new(0.0, 0.56, 0.0), 0.105);
        // Right thigh + shin swings forward (+Z) and upward (+Y) up to 120 deg (2*PI/3).
        let r_hip = Vec3::new(0.075, -0.02, 0.0);
        let r_dir = Vec3::new(0.0, -cos(kick_rad), sin(kick_rad));
        let r_knee = r_hip + r_dir * 0.46;
        let right_leg = LocalCollider3d::tapered_capsule(r_hip, r_knee, 0.075, 0.055);
        // Left leg bends slightly during crouch.
        let l_hip = Vec3::new(-0.075, -0.02, 0.0);
        let l_dir = Vec3::new(0.0, -cos(crouch_rad), sin(crouch_rad));
        let l_knee = l_hip + l_dir * 0.38;
        let left_leg = LocalCollider3d::tapered_capsule(l_hip, l_knee, 0.075, 0.055);
        // Ground safety plane in local frame (keeps skirt/hair above floor during crouch/roll).
        let floor_plane = LocalCollider3d::plane(Vec3::Y, -0.85);
        [pelvis, head, right_leg, left_leg, floor_plane]
    };

    let init_proxies = build_body_proxies(0.0, 0.0);
    skirt.set_local_colliders(&init_proxies).unwrap();
    hair.set_local_colliders(&init_proxies).unwrap();

    let mut skirt_local = vec![Vec3::ZERO; skirt.particle_count()];
    let mut hair_local = vec![Vec3::ZERO; hair.particle_count()];
    let mut max_hair_tip_disp = 0.0_f32;
    let mut max_skirt_hem_disp = 0.0_f32;

    // 180 ticks: 0..60 = 120 deg high-kick, 60..120 = deep crouch, 120..180 = forward roll!
    for tick in 1..=180 {
        let (char_pos, char_rot, kick_rad, crouch_rad) = if tick <= 60 {
            let u = tick as f32 / 60.0;
            let phase = sin(u * PI);
            (
                Vec3::new(0.0, 1.0, 0.0),
                Quat::IDENTITY,
                phase * (120.0 * PI / 180.0),
                0.0,
            )
        } else if tick <= 120 {
            let u = (tick - 60) as f32 / 60.0;
            let phase = sin(u * PI);
            (
                Vec3::new(0.0, 1.0 - 0.35 * phase, 0.0),
                Quat::IDENTITY,
                0.0,
                phase * 0.9,
            )
        } else {
            let u = (tick - 120) as f32 / 60.0;
            (
                Vec3::new(0.0, 0.85, u * 1.5),
                Quat::from_axis_angle(Vec3::X, u * TAU),
                0.35,
                0.35,
            )
        };

        let frame = BodyPose3d::new(char_pos, char_rot);
        skirt.set_reference_frame(frame, DT).unwrap();
        hair.set_reference_frame(frame, DT).unwrap();

        let proxies = build_body_proxies(kick_rad, crouch_rad);
        for (idx, p) in proxies.iter().enumerate() {
            skirt.update_local_collider_pose(idx, p.shape).unwrap();
            hair.update_local_collider_pose(idx, p.shape).unwrap();
        }

        skirt.prepare_step(&mut w, DT, &InlineScheduler).unwrap();
        hair.step(&mut w, DT).unwrap();

        // Check ZERO body penetration (< 1 mm) on EVERY movable skirt & hair vertex!
        skirt.read_local_positions(&mut skirt_local).unwrap();
        hair.read_local_positions(&mut hair_local).unwrap();

        for &tip_idx in &[7usize, 15usize] {
            max_hair_tip_disp = max_f32(
                max_hair_tip_disp,
                (hair_local[tip_idx] - hair_asset.rest_positions()[tip_idx]).length(),
            );
        }
        if tick <= 30 {
            // Only the forward-moving outer hem during the ascending kick counts.
            let hem = 2 * layer_verts - 12;
            for (p, rest) in skirt_local[hem..]
                .iter()
                .zip(&skirt_asset.rest_positions()[hem..])
            {
                if rest.z > 0.0 && rest.x > 0.0 {
                    max_skirt_hem_disp = max_f32(max_skirt_hem_disp, p.z - rest.z);
                }
            }
        }

        for (i, &p) in skirt_local.iter().enumerate() {
            if skirt_asset.inverse_masses()[i] == 0.0 {
                continue;
            }
            let r = skirt_asset.collision_radii()[i];
            for (ci, col) in proxies.iter().enumerate() {
                let pen = r - col.shape.signed_distance(p);
                assert!(
                    pen < 0.001,
                    "skirt penetration {pen:.5} m >= 1 mm at tick {tick}, v={i}, collider={ci}"
                );
            }
        }
        for (i, &p) in hair_local.iter().enumerate() {
            if hair_asset.inverse_masses()[i] == 0.0 {
                continue;
            }
            let r = hair_asset.collision_radii()[i];
            for (ci, col) in proxies.iter().enumerate() {
                let pen = r - col.shape.signed_distance(p);
                assert!(
                    pen < 0.001,
                    "hair penetration {pen:.5} m >= 1 mm at tick {tick}, v={i}, collider={ci}"
                );
            }
        }

        // Verify outer pleated skirt (layer 1) stays strictly outside inner lining (layer 0)!
        // Compare mean radial distance from Y axis per row on movable rows 1..5.
        for row in 1..5 {
            let mut sum_r_in = 0.0_f32;
            let mut sum_r_out = 0.0_f32;
            for col in 0..12 {
                let p_in = skirt_local[row * 12 + col];
                let p_out = skirt_local[layer_verts + row * 12 + col];
                sum_r_in += sqrt_f32(p_in.x * p_in.x + p_in.z * p_in.z);
                sum_r_out += sqrt_f32(p_out.x * p_out.x + p_out.z * p_out.z);
            }
            assert!(
                sum_r_out > sum_r_in,
                "outer skirt collapsed inside inner lining at tick {tick}, row {row}: r_out={} <= r_in={}",
                sum_r_out / 12.0,
                sum_r_in / 12.0
            );
        }
    }

    // Anti-Goodhart dynamic response assertions: combat kick/crouch/roll must genuinely swing
    // both twin-tails and outer pleated skirt hem (never frozen rigid proxies!).
    assert!(
        max_hair_tip_disp >= 0.08,
        "anime twin-tails barely swayed during combat torture: max_hair_tip_disp={max_hair_tip_disp:.4} m"
    );
    eprintln!("ascending kick forward hem displacement {max_skirt_hem_disp:.4} m");
    assert!(
        max_skirt_hem_disp >= 0.05,
        "anime pleated skirt barely flared during 120-deg high-kick: max_skirt_hem_disp={max_skirt_hem_disp:.4} m"
    );

    // Also verify InsideSphere & InsideCapsule safe containment bubbles!
    let bubble_asset = SoftBodyAsset3d::cloth_grid(4, 4, 0.1, 0.02, 1e-6, 1e-3).unwrap();
    let mut wb = World3d::new();
    let mut cb = SoftBodyController3d::register(
        &mut wb,
        10,
        bubble_asset.clone(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();
    let inside_cap = LocalCollider3d::inside_capsule(
        Vec3::new(0.15, 0.0, 0.0),
        Vec3::new(0.15, -0.35, 0.0),
        0.35,
    );
    let inside_sph = LocalCollider3d::inside_sphere(Vec3::new(0.15, -0.15, 0.0), 0.45);
    cb.set_local_colliders(&[inside_cap, inside_sph]).unwrap();
    cb.set_wind(Vec3::new(0.0, 0.0, 40.0)).unwrap();
    for _ in 0..40 {
        cb.step(&mut wb, DT).unwrap();
    }
    for (i, &p) in cb.particle_positions().iter().enumerate() {
        let r = bubble_asset.collision_radii()[i];
        assert!(
            inside_cap.shape.signed_distance(p) >= r - 1e-3,
            "particle {i} escaped InsideCapsule"
        );
        assert!(
            inside_sph.shape.signed_distance(p) >= r - 1e-3,
            "particle {i} escaped InsideSphere"
        );
    }
}

// ============================================================================
// Layer 4: Vertex-Split Tearing, Plasticity, Neo-Hookean FEM, Wind, Grid, Skinning & LOD
// ============================================================================

#[test]
fn layer4_vertex_split_tearing_mass_conservation_manifold_and_rollback() {
    let asset = SoftBodyAsset3d::cloth_grid(5, 5, 0.1, 0.04, 1e-6, 1e-3)
        .unwrap()
        .with_max_split_vertices(16)
        .unwrap();
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset.clone(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 4,
            iterations: 2,
            gravity_scale: 0.0,
            enable_rigid_coupling: false,
            tear_mode: TearMode::VertexSplit,
            max_edge_strain: 0.35,
            max_split_vertices: 16,
            ..Default::default()
        },
    )
    .unwrap();

    // Pin left column and pull right column hard along +X until cloth splits down the middle!
    for y in 0..5 {
        ctrl.set_particle_pin(y * 5, Vec3::new(0.0, -(y as f32) * 0.1, 0.0))
            .unwrap();
        ctrl.set_particle_pin(y * 5 + 4, Vec3::new(0.4, -(y as f32) * 0.1, 0.0))
            .unwrap();
    }
    let mass_before = ctrl.total_mass();
    let mut snap_before = World3dSnapshot::default();
    w.capture_snapshot(&mut snap_before);
    let mut snap_before_payload = Vec::new();
    ctrl.capture_state(&mut snap_before_payload);
    let digest_before = ctrl.state_digest();

    let mut total_events = 0usize;
    for tick in 1..=30 {
        let stretch_x = 0.4 + tick as f32 * 0.025;
        for y in 0..5 {
            ctrl.set_particle_pin(y * 5 + 4, Vec3::new(stretch_x, -(y as f32) * 0.1, 0.0))
                .unwrap();
        }
        ctrl.step(&mut w, DT).unwrap();
        total_events += ctrl.tear_events().len();
    }

    assert!(
        total_events > 0,
        "cloth should have torn under high tension"
    );
    assert!(
        ctrl.split_vertex_count() > 0,
        "VertexSplit must allocate spare split vertices"
    );
    let mass_after = ctrl.total_mass();
    assert!(
        abs_f32(mass_after - mass_before) < 1e-5,
        "total mass must be conserved: before={mass_before}, after={mass_after}"
    );

    // Validate manifold split topology: all faces remain valid non-degenerate indices in range!
    let mut active_faces = vec![[0usize; 3]; asset.faces().len()];
    ctrl.read_active_faces(&mut active_faces).unwrap();
    let active_n = ctrl.particle_count();
    assert_eq!(active_n, asset.particle_count() + ctrl.split_vertex_count());
    let mut references_spare = false;
    for &[a, b, c] in &active_faces {
        assert!(a < active_n && b < active_n && c < active_n);
        assert!(a != b && b != c && c != a);
        if a >= asset.particle_count() || b >= asset.particle_count() || c >= asset.particle_count()
        {
            references_spare = true;
        }
    }
    assert!(
        references_spare,
        "split faces must reference duplicated vertices"
    );

    // Capture post-split snapshot, rollback to pre-split, verify 0-bit match, then restore post-split!
    let mut snap_after = World3dSnapshot::default();
    w.capture_snapshot(&mut snap_after);
    let mut snap_after_payload = Vec::new();
    ctrl.capture_state(&mut snap_after_payload);
    let digest_after = ctrl.state_digest();
    let splits_after = ctrl.split_vertex_count();

    w.restore_snapshot(&snap_before).unwrap();
    ctrl.restore_state(&snap_before_payload).unwrap();
    assert_eq!(ctrl.state_digest(), digest_before);
    assert_eq!(ctrl.split_vertex_count(), 0);
    assert_eq!(ctrl.particle_count(), asset.particle_count());
    assert!(abs_f32(ctrl.total_mass() - mass_before) < 1e-6);

    w.restore_snapshot(&snap_after).unwrap();
    ctrl.restore_state(&snap_after_payload).unwrap();
    assert_eq!(ctrl.state_digest(), digest_after);
    assert_eq!(ctrl.split_vertex_count(), splits_after);
    assert!(abs_f32(ctrl.total_mass() - mass_before) < 1e-5);
}

#[test]
fn layer4_plasticity_retains_dent_and_crease_with_clean_rollback() {
    let asset = SoftBodyAsset3d::cloth_grid(3, 2, 0.2, 0.05, 1e-5, 1e-4).unwrap();
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset.clone(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 4,
            iterations: 4,
            gravity_scale: 0.0,
            damping: 3.0,
            enable_rigid_coupling: false,
            plasticity: PlasticityConfig3d {
                yield_strain: 0.05,
                yield_angle: 0.1,
                creep_rate: 12.0,
                min_rest_scale: 0.6,
                max_rest_scale: 1.4,
                max_bend_deviation: PI * 0.75,
            },
            ..Default::default()
        },
    )
    .unwrap();

    let mut snap_init = World3dSnapshot::default();
    w.capture_snapshot(&mut snap_init);
    let mut snap_init_payload = Vec::new();
    ctrl.capture_state(&mut snap_init_payload);
    let digest_init = ctrl.state_digest();

    // Stretch AND fold the cloth beyond yield thresholds!
    ctrl.set_particle_pin(0, Vec3::ZERO).unwrap();
    ctrl.set_particle_pin(3, Vec3::new(0.0, -0.2, 0.0)).unwrap();
    ctrl.set_particle_pin(2, Vec3::new(0.25, 0.0, 0.35))
        .unwrap();
    ctrl.set_particle_pin(5, Vec3::new(0.25, -0.2, 0.35))
        .unwrap();
    for _ in 0..30 {
        ctrl.step(&mut w, DT).unwrap();
    }

    // Release right-edge pins and let the cloth relax: permanent crease/stretch must remain!
    ctrl.clear_particle_pin(2).unwrap();
    ctrl.clear_particle_pin(5).unwrap();
    for _ in 0..30 {
        ctrl.step(&mut w, DT).unwrap();
    }

    let mut any_edge_flowed = false;
    for i in 0..asset.distance_constraints().len() {
        let r0 = asset.distance_constraints()[i].rest_length;
        let r1 = ctrl.edge_rest_length(i).unwrap();
        assert!(r1 >= r0 * 0.6 - 1e-5 && r1 <= r0 * 1.4 + 1e-5);
        if abs_f32(r1 - r0) > 1e-3 {
            any_edge_flowed = true;
        }
    }
    let mut any_bend_creased = false;
    for i in 0..asset.bending_constraints().len() {
        let a0 = asset.bending_constraints()[i].rest_angle;
        let a1 = ctrl.bend_rest_angle(i).unwrap();
        if abs_f32(a1 - a0) > 0.05 {
            any_bend_creased = true;
        }
    }
    assert!(any_edge_flowed, "edge plasticity must flow beyond yield");
    assert!(
        any_bend_creased,
        "bend plasticity must retain permanent crease"
    );
    // Unloaded right tip must retain noticeable Z crease offset instead of springing back flat.
    assert!(
        abs_f32(ctrl.particle_position(2).unwrap().z) > 0.03,
        "unloaded cloth should keep permanent crease"
    );

    // Verify 0-bit Tier-1 rollback restores initial elastic rest state cleanly!
    let mut snap_plastic = World3dSnapshot::default();
    w.capture_snapshot(&mut snap_plastic);
    let mut snap_plastic_payload = Vec::new();
    ctrl.capture_state(&mut snap_plastic_payload);
    let digest_plastic = ctrl.state_digest();

    w.restore_snapshot(&snap_init).unwrap();
    ctrl.restore_state(&snap_init_payload).unwrap();
    assert_eq!(ctrl.state_digest(), digest_init);
    for i in 0..asset.distance_constraints().len() {
        assert_eq!(
            ctrl.edge_rest_length(i).unwrap(),
            asset.distance_constraints()[i].rest_length
        );
    }
    w.restore_snapshot(&snap_plastic).unwrap();
    ctrl.restore_state(&snap_plastic_payload).unwrap();
    assert_eq!(ctrl.state_digest(), digest_plastic);
}

#[test]
fn layer4_neo_hookean_fem_ten_percent_compression_recovers_without_inversion() {
    let asset = SoftBodyAsset3d::neo_hookean_box(2, 2, 2, 0.25, 0.05, 50_000.0, 0.35).unwrap();
    let rest_vol: f32 = asset.neo_hookean_tets().iter().map(|t| t.rest_volume).sum();
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        1,
        asset.clone(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 6,
            iterations: 4,
            gravity_scale: 0.0,
            damping: 4.0,
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();

    // Compress every vertex uniaxially along Y to 10% volume (y *= 0.10 -> det(F) == 0.10)!
    for (i, &rp) in asset.rest_positions().iter().enumerate() {
        let squashed = Vec3::new(rp.x, rp.y * 0.10, rp.z);
        ctrl.set_particle_pin(i, squashed).unwrap();
    }
    assert!(
        abs_f32(ctrl.min_neo_hookean_det_f().unwrap() - 0.10) < 1e-4,
        "initial squashed det(F) should be 0.10"
    );
    // Release all pins and let the Neo-Hookean cube rebound freely!
    for i in 0..asset.particle_count() {
        ctrl.clear_particle_pin(i).unwrap();
    }

    for tick in 0..150 {
        ctrl.step(&mut w, DT).unwrap();
        let min_det = ctrl.min_neo_hookean_det_f().unwrap();
        assert!(
            min_det > 0.0,
            "Neo-Hookean tet inverted at tick {tick}: min det(F) = {min_det}"
        );
    }

    let pos = ctrl.particle_positions();
    let cur_vol: f32 = asset
        .neo_hookean_tets()
        .iter()
        .map(|t| t.det_f(pos).unwrap() * t.rest_volume)
        .sum();
    let recovery = cur_vol / rest_vol;
    assert!(
        (0.98..=1.02).contains(&recovery),
        "10%-compressed Neo-Hookean cube must recover >= 98% rest volume: got {recovery:.4}"
    );
    assert!(ctrl.min_neo_hookean_det_f().unwrap() > 0.9);
}

#[test]
fn layer4_wind_zones_hair_clumping_grid_proxy_skinning_and_lod() {
    // 4A. Wind zones: Vortex tangential swirl + Radial outward blast + deterministic Turbulence.
    {
        let asset = SoftBodyAsset3d::cloth_grid(4, 4, 0.1, 0.02, 1e-5, 1e-3).unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset.clone(),
            BodyPose3d::new(Vec3::new(0.5, 0.5, 0.0), Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                damping: 0.5,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.set_wind_zones(&[
            WindZone3d::Vortex {
                center: Vec3::new(0.0, 0.5, 0.0),
                axis: Vec3::Y,
                tangential_speed: 12.0,
                inward_pull: 2.0,
                radius: 2.0,
            },
            WindZone3d::Radial {
                center: Vec3::new(0.65, 0.35, -0.5),
                strength: 6.0,
                falloff: 1.0,
            },
            WindZone3d::Turbulence {
                strength: 1.5,
                frequency: 2.0,
                speed: 3.0,
                seed: 42,
            },
        ])
        .unwrap();
        for _ in 0..30 {
            ctrl.step(&mut w, DT).unwrap();
        }
        // Vortex around +Y at x=0 with cloth at +X swirls toward -Z (`+Y x +X = -Z`) while radial
        // at -Z pushes +Z; overall cloth must deflect significantly in Z and stay finite.
        let tip = ctrl.particle_position(asset.particle_count() - 1).unwrap();
        assert!(
            tip.is_finite() && abs_f32(tip.z) > 0.02,
            "wind zones deflected tip={tip:?}"
        );
    }

    // 4B. 3D Hair Velocity/Density Clumping Grid reduces inter-strand velocity spread!
    {
        let mut strands = Vec::new();
        for sx in 0..4 {
            let mut d = HairStrandDesc3d::new(
                make_vertical_strand(Vec3::new(sx as f32 * 0.03, 0.0, 0.0), 5, 0.08, -Vec3::Y),
                0.01,
            );
            d.material.gravity_factor = StrandGradient3d::constant(0.0);
            d.material.bend_compliance = 1e-2;
            strands.push(d);
        }
        let asset = SoftBodyAsset3d::hair_strands(&strands).unwrap();
        let run_spread = |grid_enabled: bool| -> f32 {
            let mut w = World3d::new();
            let mut ctrl = SoftBodyController3d::register(
                &mut w,
                1,
                asset.clone(),
                BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
                SoftBodyConfig3d {
                    gravity_scale: 0.0,
                    damping: 0.2,
                    enable_rigid_coupling: false,
                    hair_grid: HairGridConfig3d {
                        enabled: grid_enabled,
                        grid_dims: [6, 6, 6],
                        padding: 0.1,
                        velocity_blend: StrandGradient3d::constant(0.35),
                        density_force_factor: 0.0,
                    },
                    ..Default::default()
                },
            )
            .unwrap();
            // Kick strand 0 tip in +Z and strand 3 tip in -Z.
            ctrl.apply_particle_impulse(5, Vec3::new(0.0, 0.0, 0.04))
                .unwrap();
            ctrl.apply_particle_impulse(23, Vec3::new(0.0, 0.0, -0.04))
                .unwrap();
            for _ in 0..10 {
                ctrl.step(&mut w, DT).unwrap();
            }
            let v0 = ctrl.particle_velocity(5).unwrap().z;
            let v3 = ctrl.particle_velocity(23).unwrap().z;
            abs_f32(v0 - v3)
        };
        let spread_no_grid = run_spread(false);
        let spread_with_grid = run_spread(true);
        assert!(
            spread_with_grid < spread_no_grid * 0.75,
            "3D hair clumping grid must blend neighboring strand velocities: with={spread_with_grid}, without={spread_no_grid}"
        );
    }

    // 4C. Anisotropic cloth + Proxy-to-Render Cloth Skinning + Distance LOD blend!
    {
        let asset = SoftBodyAsset3d::cloth_anisotropic(
            5, 5, 0.12, 0.10, 0.02, 1e-6, 5e-4, 2e-4, 5e-4, 5e-3, None,
        )
        .unwrap();
        // High-res render vertices sitting on proxy triangles with a 0.01 m outward normal offset.
        let mut render_rest = Vec::new();
        for y in 0..8 {
            for x in 0..8 {
                render_rest.push(Vec3::new(
                    x as f32 * (0.48 / 7.0),
                    -(y as f32) * (0.40 / 7.0),
                    0.01,
                ));
            }
        }
        let skinning = ClothProxySkinning3d::bind(&asset, &render_rest).unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            1,
            asset.clone(),
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        ctrl.set_wind(Vec3::new(0.0, 0.0, 6.0)).unwrap();

        // LOD blend = 0.0 -> frozen at rest pose, skips substeps cleanly.
        ctrl.set_lod_state(0.0, 1).unwrap();
        for _ in 0..15 {
            ctrl.step(&mut w, DT).unwrap();
        }
        let frozen_tip = ctrl.particle_position(asset.particle_count() - 1).unwrap();
        assert!(
            (frozen_tip - asset.rest_positions()[asset.particle_count() - 1]).length() < 1e-6,
            "LOD blend=0.0 must stay frozen at rest pose"
        );

        // LOD blend = 1.0 -> full simulation deflects under wind.
        ctrl.set_lod_state(1.0, 1).unwrap();
        for _ in 0..30 {
            ctrl.step(&mut w, DT).unwrap();
        }
        let full_tip = ctrl.particle_position(asset.particle_count() - 1).unwrap();
        assert!(
            full_tip.z > 0.05,
            "full sim tip should blow in +Z: {full_tip:?}"
        );

        // LOD blend = 0.5 -> smoothly halfway between rest/anim pose and full sim!
        ctrl.set_lod_state(0.5, 2).unwrap();
        let half_tip = ctrl.particle_position(asset.particle_count() - 1).unwrap();
        let expected_half = asset.rest_positions()[asset.particle_count() - 1].lerp(full_tip, 0.5);
        assert!(
            (half_tip - expected_half).length() < 1e-5,
            "LOD blend=0.5 must smoothly bisect anim and sim pose"
        );

        // Evaluate high-res render mesh positions with zero allocations.
        let mut render_out = vec![Vec3::ZERO; skinning.render_vertex_count()];
        assert_eq!(
            skinning
                .evaluate_render_positions(&ctrl, &mut render_out)
                .unwrap(),
            render_rest.len()
        );
        assert!(
            render_out.last().unwrap().z > 0.02,
            "skinned render cloth must track deformed proxy mesh"
        );
    }

    // 4D. AnimDrive + Backstop: soft attraction to live animated targets while backstop sphere
    //     forbids high-kick cloth from penetrating behind the thigh normal!
    {
        let base_cloth = SoftBodyAsset3d::cloth_grid(4, 4, 0.1, 0.02, 1e-5, 1e-3).unwrap();
        let n = base_cloth.particle_count();
        let mut wm = VertexWeightMap3d::uniform(n);
        let mut skinned = Vec::with_capacity(n);
        for i in 0..n {
            wm.anim_drive_stiffness[i] = 0.25;
            wm.anim_drive_damping[i] = 0.35;
            // Backstop exclusion sphere placed behind `-Z` (outward normal = +Z, distance 0.01 m,
            // radius 0.10 m) so strong `-Z` wind cannot push cloth through the body!
            skinned.push(SkinnedConstraint3d::new(i, 0.25, 0.01, 0.10));
        }
        let asset = base_cloth
            .with_vertex_weight_map(wm)
            .unwrap()
            .with_skinned_constraints(skinned)
            .unwrap();
        let mut w = World3d::new();
        let mut ctrl = SoftBodyController3d::register(
            &mut w,
            4,
            asset.clone(),
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.0,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        // Shift animated targets +0.08 m in +Z and blow heavy -Z wind directly against the backstop.
        let targets: Vec<Vec3> = asset
            .rest_positions()
            .iter()
            .map(|&p| p + Vec3::new(0.0, 0.0, 0.08))
            .collect();
        let normals = vec![Vec3::Z; n];
        ctrl.set_skinned_targets(&targets, &normals).unwrap();
        ctrl.set_wind(Vec3::new(0.0, 0.0, -30.0)).unwrap();
        for _ in 0..30 {
            ctrl.step(&mut w, DT).unwrap();
        }
        // Every movable vertex must remain strictly outside its backstop exclusion sphere
        // (radius 0.10 m centered at `target - normal * (0.01 + 0.10)`) and held forward
        // against the -30 m/s wind by AnimDrive + backstop!
        for i in 4..n {
            let p = ctrl.particle_position(i).unwrap();
            let center = targets[i] - normals[i] * (0.01 + 0.10);
            let sphere_dist = (p - center).length();
            assert!(
                sphere_dist >= 0.10 - 1e-5 && p.z >= 0.065,
                "backstop + AnimDrive failed to block -Z penetration at v={i}: z={}, sphere_dist={sphere_dist}",
                p.z
            );
        }
    }
}

// ============================================================================
// Layer 5: Determinism (Scalar4/Wide4/Auto x 1..=16 workers) & f64-world at 50 km
// ============================================================================

fn run_v04_combined_trace<P: WorldPos3 + 'static>(
    origin: P,
    mode: SimdMode,
    pool: &dyn TaskScheduler,
) -> (Vec<[u8; 32]>, Vec<Vec3>) {
    let mut w = World3dCore::<P>::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            simd_mode: mode,
            ..Default::default()
        },
    )
    .unwrap();

    // 1. Anisotropic cloth with VertexSplit + Plasticity + LocalSpace + WindZones + LocalColliders.
    let cloth_asset = SoftBodyAsset3d::cloth_anisotropic(
        5, 5, 0.1, 0.1, 0.03, 1e-5, 2e-4, 1e-4, 1e-3, 5e-3, None,
    )
    .unwrap()
    .with_max_split_vertices(8)
    .unwrap();
    let mut cloth = SoftBodyController3d::register(
        &mut w,
        1,
        cloth_asset,
        BodyPose3d::new(origin, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 2,
            iterations: 2,
            enable_rigid_coupling: false,
            enable_self_collision: true,
            enable_surface_self_collision: true,
            tear_mode: TearMode::VertexSplit,
            max_edge_strain: 0.4,
            max_split_vertices: 8,
            plasticity: PlasticityConfig3d {
                yield_strain: 0.05,
                yield_angle: 0.1,
                creep_rate: 4.0,
                ..Default::default()
            },
            local_space: LocalSpaceConfig3d {
                linear_inertia_scale: 0.35,
                angular_inertia_scale: 0.35,
                max_frame_linear_velocity: 20.0,
                max_frame_angular_velocity: 20.0,
                induced_wind_scale: 0.1,
            },
            ..Default::default()
        },
    )
    .unwrap();
    cloth
        .set_local_colliders(&[LocalCollider3d::tapered_capsule(
            Vec3::new(0.2, -0.05, 0.12),
            Vec3::new(0.2, -0.35, 0.12),
            0.09,
            0.06,
        )])
        .unwrap();
    cloth
        .set_wind_zones(&[WindZone3d::Directional {
            velocity: Vec3::new(0.0, 0.0, 4.0),
        }])
        .unwrap();

    // 2. Cosserat rod hair with 3D clumping grid.
    let hair_asset = SoftBodyAsset3d::hair_strands(&[
        HairStrandDesc3d::new(make_vertical_strand(Vec3::ZERO, 6, 0.08, -Vec3::Y), 0.01),
        HairStrandDesc3d::new(
            make_vertical_strand(Vec3::new(0.04, 0.0, 0.0), 6, 0.08, -Vec3::Y),
            0.01,
        ),
    ])
    .unwrap();
    let mut hair = SoftBodyController3d::register(
        &mut w,
        2,
        hair_asset,
        BodyPose3d::new(origin.add_f32(Vec3::new(2.0, 0.0, 0.0)), Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 2,
            iterations: 2,
            enable_rigid_coupling: false,
            hair_grid: HairGridConfig3d {
                enabled: true,
                grid_dims: [4, 4, 4],
                padding: 0.1,
                velocity_blend: StrandGradient3d::constant(0.15),
                density_force_factor: 0.0,
            },
            ..Default::default()
        },
    )
    .unwrap();

    // 3. Stable Neo-Hookean FEM box.
    let fem_asset = SoftBodyAsset3d::neo_hookean_box(2, 2, 2, 0.15, 0.05, 25_000.0, 0.35).unwrap();
    let mut fem = SoftBodyController3d::register(
        &mut w,
        3,
        fem_asset,
        BodyPose3d::new(origin.add_f32(Vec3::new(-2.0, 0.0, 0.0)), Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 2,
            iterations: 2,
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();

    let mut digests = Vec::new();
    for tick in 1..=6 {
        let t = tick as f32 * DT;
        let pose = BodyPose3d::new(
            origin.add_f32(Vec3::new(3.0 * t, 0.0, 0.0)),
            Quat::from_axis_angle(Vec3::Y, 1.5 * t),
        );
        cloth.set_reference_frame(pose, DT).unwrap();
        hair.prepare_step(&mut w, DT, pool).unwrap();
        fem.prepare_step(&mut w, DT, pool).unwrap();
        cloth.step_with_scheduler(&mut w, DT, pool).unwrap();
        digests.extend([
            cloth.state_digest(),
            hair.state_digest(),
            fem.state_digest(),
            w.state_digest(DigestMode::ExactInternal).unwrap(),
        ]);
    }
    let mut rel_cloth = vec![Vec3::ZERO; cloth.particle_count()];
    cloth.read_local_positions(&mut rel_cloth).unwrap();
    (digests, rel_cloth)
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[test]
fn layer5_v04_all_features_bit_exact_across_simd_and_workers() {
    let (reference, _) = run_v04_combined_trace(Vec3::ZERO, SimdMode::Scalar4, &InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            let (got, _) = run_v04_combined_trace(Vec3::ZERO, mode, &pool);
            assert_eq!(
                got, reference,
                "v0.4 combined trace diverged on {mode:?} with {workers} workers"
            );
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn layer5_f64_world_fifty_kilometre_v04_parity() {
    let far_origin = DVec3::new(50_000.0, 12_000.0, -35_000.0);
    let (_, local_at_zero) = run_v04_combined_trace(Vec3::ZERO, SimdMode::Auto, &InlineScheduler);
    let (_, local_at_50km) = run_v04_combined_trace(far_origin, SimdMode::Auto, &InlineScheduler);
    assert_eq!(local_at_zero.len(), local_at_50km.len());
    for (i, (&a, &b)) in local_at_zero.iter().zip(&local_at_50km).enumerate() {
        let err = (a - b).length();
        assert!(
            err < 1e-4,
            "f64-world 50 km local-space parity error at v={i}: {err} m"
        );
    }

    // Verify 50 km snapshot capture/restore roundtrip on SoftBodyController3dF64 with local-space + rods.
    let hair_asset = SoftBodyAsset3d::hair_strands(&[HairStrandDesc3d::new(
        make_vertical_strand(Vec3::ZERO, 5, 0.08, -Vec3::Y),
        0.01,
    )])
    .unwrap();
    let mut w = World3dF64::new();
    let mut hair: SoftBodyController3dF64 = SoftBodyController3d::register(
        &mut w,
        1,
        hair_asset,
        BodyPose3d::new(far_origin, Quat::IDENTITY),
        SoftBodyConfig3d {
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();
    hair.set_reference_frame(
        BodyPose3d::new(far_origin + DVec3::new(0.2, 0.0, 0.0), Quat::IDENTITY),
        DT,
    )
    .unwrap();
    hair.step(&mut w, DT).unwrap();
    let mut snap = World3dF64Snapshot::default();
    w.capture_snapshot(&mut snap);
    let mut snap_payload = Vec::new();
    hair.capture_state(&mut snap_payload);
    let saved = hair.state_digest();
    hair.on_teleport(BodyPose3d::new(
        far_origin + DVec3::new(100.0, 0.0, 0.0),
        Quat::IDENTITY,
    ))
    .unwrap();
    hair.step(&mut w, DT).unwrap();
    assert_ne!(hair.state_digest(), saved);
    w.restore_snapshot(&snap).unwrap();
    hair.restore_state(&snap_payload).unwrap();
    assert_eq!(hair.state_digest(), saved);
}
