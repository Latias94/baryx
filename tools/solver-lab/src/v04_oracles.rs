//! Deterministic analytical physics oracles verifying closed-form v0.4 formulations:
//! 1. Cosserat / Euler-Bernoulli cantilever beam deflection scaling & Bishop-frame continuity.
//! 2. 2D & 3D 5-ball Newton's cradle restitution propagation (momentum & energy conservation).
//! 3. Featherstone RNEA gravity compensation on a horizontal multi-link articulated arm.
//! 4. 2D `WheelJoint2d` natural frequency & static sag oracle with zero lateral axle drift.
//! 5. 2D aerodynamic wind drag & lift oracle on a 45°-tilted flat plate.

use baryx_foundation::math::{abs_f32, max_f32, sin_cos, sqrt_f32};
use core::f32::consts::{FRAC_PI_4, PI, TAU};

const DT: f32 = 1.0 / 60.0;

/// Closed-form Euler-Bernoulli cantilever tip deflection `delta = F * L^3 / (3 * E * I)`.
fn euler_bernoulli_tip_deflection(force: f32, length: f32, flexural_rigidity_ei: f32) -> f32 {
    (force * length * length * length) / (3.0 * flexural_rigidity_ei)
}

/// Independent discrete clamped-root Cosserat cantilever small-deflection analytical reference.
///
/// With `segs` segments of length `seg_len`, clamped root rod `0`, and constant flexural rigidity
/// `EI`, each internal bend joint `k in 1..segs` carries tip moment `M_k = F * (segs - k) * seg_len`
/// and bends by `dtheta_k = M_k * seg_len / EI`. Summing tip displacements plus axial/shear compliance
/// `segs * F * stretch_compliance` converges to `F * L^3 / (3 * E * I)` as `segs -> inf`.
fn discrete_cantilever_tip_deflection(
    segs: usize,
    seg_len: f32,
    flexural_rigidity_ei: f32,
    force: f32,
    stretch_compliance: f32,
) -> f32 {
    let mut sum_sq = 0.0_f32;
    for k in 1..segs {
        let rem = (segs - k) as f32;
        sum_sq += rem * rem;
    }
    let bend = (force * seg_len * seg_len * seg_len / flexural_rigidity_ei) * sum_sq;
    let shear = segs as f32 * force * stretch_compliance;
    bend + shear
}

/// Closed-form static gravitational torque at joint `j` (0-indexed from base) of an `n`-link
/// horizontal cantilever chain with uniform link mass `m` and length `l` (COM at midpoint `l/2`):
/// `tau_j = sum_{k=j..n} m * g * ((k - j) * l + l/2) = 0.5 * m * g * l * (n - j)^2`.
fn cantilever_gravity_torque(
    link_count: usize,
    joint_index: usize,
    mass: f32,
    length: f32,
    g: f32,
) -> f32 {
    let outboard = (link_count - joint_index) as f32;
    0.5 * mass * g * length * outboard * outboard
}

/// Closed-form harmonic oscillator natural frequency `f = (1 / (2*pi)) * sqrt(k / m)`.
fn harmonic_frequency_hz(stiffness_k: f32, mass: f32) -> f32 {
    sqrt_f32(stiffness_k / mass) / TAU
}

/// Closed-form steady horizontal aerodynamic drag and lift on a flat plate `(hx, hy)` tilted at
/// angle `angle_rad` (`-pi/4` = nose up, `+pi/4` = nose down) in horizontal wind `v_wind`.
fn flat_plate_aero_forces(
    hx: f32,
    hy: f32,
    angle_rad: f32,
    rho: f32,
    v_wind: f32,
    cd: f32,
    cl: f32,
) -> (f32, f32) {
    let (s_raw, c_raw) = sin_cos(angle_rad);
    let s = abs_f32(s_raw);
    let c = abs_f32(c_raw);
    let q_dyn = 0.5 * rho * v_wind * v_wind;
    // Windward projected area normal to flow: A_perp = 2*hx*|sin(a)| + 2*hy*|cos(a)|.
    let area_perp = 2.0 * hx * s + 2.0 * hy * c;
    // Windward lift projection along normal to flow: (2*hx - 2*hy) * sin(-a) * cos(a).
    let area_lift = (2.0 * hx - 2.0 * hy) * (-s_raw) * c_raw;
    (q_dyn * cd * area_perp, q_dyn * cl * area_lift)
}

#[test]
fn v04_oracle_cosserat_cantilever_euler_bernoulli_and_bishop_continuity() {
    use baryx_3d::{BodyPose3d, Quat, Vec3, World3d};
    use baryx_softbody::{
        HairStrandDesc3d, LocalSpaceConfig3d, SoftBodyAsset3d, SoftBodyConfig3d,
        SoftBodyController3d, StrandGradient3d,
    };

    // Sanity check the analytical Euler-Bernoulli reference formula itself (1.5x length ratio:
    // L^2 = 2.25, L^3 = 3.375, L^4 = 5.0625).
    let ref_base = euler_bernoulli_tip_deflection(0.05, 0.8, 50.0);
    let ref_2f = euler_bernoulli_tip_deflection(0.10, 0.8, 50.0);
    let ref_half_ei = euler_bernoulli_tip_deflection(0.05, 0.8, 25.0);
    let ref_longer = euler_bernoulli_tip_deflection(0.05, 1.2, 50.0);
    assert!(abs_f32(ref_2f / ref_base - 2.0) < 1.0e-6);
    assert!(abs_f32(ref_half_ei / ref_base - 2.0) < 1.0e-6);
    assert!(abs_f32(ref_longer / ref_base - 1.5 * 1.5 * 1.5) < 1.0e-5);

    // Calibrate per-joint XPBD bend compliance to constant flexural rigidity EI:
    // in Cosserat XPBD, `dtheta_k = 4 * alpha_b * M_k`, while Euler-Bernoulli gives
    // `dtheta_k = M_k * seg_len / EI`, so `alpha_b = seg_len / (4 * EI)`.
    const STRETCH_COMP: f32 = 1.0e-8;
    let measure_deflection = |segs: usize, seg_len: f32, ei: f32, tip_force: f32| -> f32 {
        let pts: Vec<Vec3> = (0..=segs)
            .map(|k| Vec3::new(k as f32 * seg_len, 0.0, 0.0))
            .collect();
        let mut desc = HairStrandDesc3d::new(pts, 0.05);
        desc.material.gravity_factor = StrandGradient3d::constant(0.0);
        desc.material.bend_compliance = seg_len / (4.0 * ei);
        desc.material.stretch_compliance = STRETCH_COMP;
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
                iterations: 12,
                gravity_scale: 0.0,
                damping: 3.0,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        let tip = ctrl.particle_count() - 1;
        for _ in 0..360 {
            ctrl.apply_particle_impulse(tip, Vec3::new(0.0, -tip_force * DT, 0.0))
                .unwrap();
            ctrl.step(&mut w, DT).unwrap();
        }
        -ctrl.particle_position(tip).unwrap().y
    };

    // Small-deflection linear regime (delta / L <= 4%):
    // Baseline L = 0.8 m (8 * 0.10 m), EI = 1.0 N*m^2, F = 0.025 N.
    // Scaled length L = 1.2 m (8 * 0.15 m, 1.5x ratio -> L^2=2.25, L^3=3.375, L^4=5.0625).
    let ei_base = 1.0_f32;
    let f_base = 0.025_f32;
    let d_base = measure_deflection(8, 0.10, ei_base, f_base);
    let d_2f = measure_deflection(8, 0.10, ei_base, 2.0 * f_base);
    let d_half_ei = measure_deflection(8, 0.10, 0.5 * ei_base, f_base);
    let d_longer = measure_deflection(8, 0.15, ei_base, f_base);

    let ana_base = discrete_cantilever_tip_deflection(8, 0.10, ei_base, f_base, STRETCH_COMP);
    let ana_2f = discrete_cantilever_tip_deflection(8, 0.10, ei_base, 2.0 * f_base, STRETCH_COMP);
    let ana_half_ei =
        discrete_cantilever_tip_deflection(8, 0.10, 0.5 * ei_base, f_base, STRETCH_COMP);
    let ana_longer = discrete_cantilever_tip_deflection(8, 0.15, ei_base, f_base, STRETCH_COMP);

    for (label, sim, ana) in [
        ("base", d_base, ana_base),
        ("2F", d_2f, ana_2f),
        ("EI/2", d_half_ei, ana_half_ei),
        ("1.5L", d_longer, ana_longer),
    ] {
        let rel_err = abs_f32(sim - ana) / ana;
        assert!(
            rel_err < 0.08,
            "Cosserat cantilever {label}: sim={sim:.6} m vs discrete analytical={ana:.6} m (err {:.2}%)",
            rel_err * 100.0
        );
    }

    let f_ratio = d_2f / d_base;
    assert!(
        (1.85..=2.15).contains(&f_ratio),
        "Cosserat cantilever force scaling ratio={f_ratio:.4} (expected 2.0)"
    );
    let ei_ratio = d_half_ei / d_base;
    assert!(
        (1.85..=2.15).contains(&ei_ratio),
        "Cosserat cantilever 1/EI scaling ratio={ei_ratio:.4} (expected 2.0)"
    );
    // Strict exclusion of L^2 (2.25) and L^4 (5.0625) around exact L^3 = 3.375.
    let l_ratio = d_longer / d_base;
    assert!(
        (3.05..=3.70).contains(&l_ratio),
        "Cosserat cantilever 1.5x L^3 scaling ratio={l_ratio:.4} (expected 3.375; L^2=2.25, L^4=5.0625)"
    );

    // Twist-frame continuity under high-speed 720 deg/s spin + crosswind:
    // verify BOTH spatial AND temporal Bishop-frame continuity (catching whole-strand 180° flips)
    // and verify the pinned root segment tracks the rotating character reference frame.
    let segs = 10;
    let seg_len = 0.08;
    let pts: Vec<Vec3> = (0..=segs)
        .map(|k| Vec3::new(0.08, -(k as f32) * seg_len, 0.0))
        .collect();
    let mut desc = HairStrandDesc3d::new(pts.clone(), 0.01);
    desc.material.bend_compliance = 2.0e-4;
    desc.material.stretch_compliance = 1.0e-8;
    desc.material.global_pose_stiffness = StrandGradient3d::new(0.08, 0.0, 0.0, 0.4);
    desc.material.world_transform_influence = StrandGradient3d::new(0.1, 0.8, 0.0, 1.0);
    desc.material.angle_limit = Some(PI * 0.45);
    let asset = SoftBodyAsset3d::hair_strands(&[desc]).unwrap();
    let rest_len = segs as f32 * seg_len;
    let mut w = World3d::new();
    let mut ctrl = SoftBodyController3d::register(
        &mut w,
        2,
        asset.clone(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 6,
            iterations: 4,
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
    let mut rots = vec![Quat::IDENTITY; rod_n];
    ctrl.read_rod_rotations(&mut rots).unwrap();
    let initial_root_rot = rots[0];
    let mut prev_local_rots = rots.clone();
    let omega = 4.0 * PI;
    for tick in 1..=240 {
        let t = tick as f32 * DT;
        let ref_rot = Quat::from_axis_angle(Vec3::Y, omega * t);
        ctrl.set_reference_frame(BodyPose3d::new(Vec3::ZERO, ref_rot), DT)
            .unwrap();
        ctrl.step(&mut w, DT).unwrap();
        ctrl.read_rod_rotations(&mut rots).unwrap();

        let ref_inv = ref_rot.conjugate();
        let mut local_rots = vec![Quat::IDENTITY; rod_n];
        for r in 0..rod_n {
            assert!(rots[r].is_finite());
            local_rots[r] = (ref_inv * rots[r]).normalize();

            // Temporal continuity after undoing the character reference rotation catches
            // both single-rod and whole-strand 180° Bishop flips.
            let prev_n = prev_local_rots[r].rotate(Vec3::X);
            let cur_n = local_rots[r].rotate(Vec3::X);
            let prev_b = prev_local_rots[r].rotate(Vec3::Y);
            let cur_b = local_rots[r].rotate(Vec3::Y);
            assert!(
                prev_n.dot(cur_n) > 0.5 && prev_b.dot(cur_b) > 0.5,
                "temporal Bishop flip at tick {tick}, rod {r}: dot_n={}, dot_b={}",
                prev_n.dot(cur_n),
                prev_b.dot(cur_b)
            );
            if r > 0 {
                let n0 = local_rots[r - 1].rotate(Vec3::X);
                let n1 = local_rots[r].rotate(Vec3::X);
                assert!(
                    n0.dot(n1) > 0.5,
                    "spatial Bishop flip at tick {tick}, rod {r}: dot={}",
                    n0.dot(n1)
                );
            }
        }

        // Pinned root segment (rod 0) and root vertex must track the rotating character frame.
        let root_n_dot = local_rots[0]
            .rotate(Vec3::X)
            .dot(initial_root_rot.rotate(Vec3::X));
        let root_t_dot = local_rots[0]
            .rotate(Vec3::Z)
            .dot(initial_root_rot.rotate(Vec3::Z));
        assert!(
            root_n_dot > 0.99 && root_t_dot > 0.99,
            "pinned root rod drifted from character frame at tick {tick}: dot_n={root_n_dot}, dot_t={root_t_dot}"
        );
        let p = ctrl.particle_positions();
        let expected_root_p = ref_rot.rotate(pts[0]);
        assert!(
            (p[0] - expected_root_p).length() < 1.0e-4,
            "pinned root vertex drifted at tick {tick}: got {:?}, expected {:?}",
            p[0],
            expected_root_p
        );

        let cur_len: f32 = (0..segs).map(|k| (p[k + 1] - p[k]).length()).sum();
        let drift = abs_f32(cur_len - rest_len) / rest_len;
        assert!(
            drift < 0.01,
            "rod length drift {drift} >= 1% at tick {tick}"
        );
        prev_local_rots = local_rots;
    }
}

#[test]
fn v04_oracle_newtons_cradle_2d_and_3d_restitution_propagation() {
    let v0 = 5.0_f32;
    let r = 0.5_f32;

    // 1. 2D 5-ball Newton's cradle.
    {
        use baryx_2d::{BodyDesc2d, Circle2d, Shape2d, ShapeDesc2d, SolverConfig, Vec2, World2d};
        let cfg = SolverConfig {
            enable_sleeping: false,
            enable_restitution_propagation: true,
            restitution_iterations: 8,
            restitution_threshold: 0.01,
            ..Default::default()
        };
        let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let mut balls = Vec::with_capacity(5);
        for i in 0..5 {
            let x = if i == 0 {
                -0.015_f32
            } else {
                i as f32 * (2.0 * r)
            };
            let mut bd = BodyDesc2d::dynamic_at(Vec2::new(x, 0.0));
            if i == 0 {
                bd.linear_velocity = Vec2::new(v0, 0.0);
            }
            let b = w.create_body(bd).unwrap();
            let mut sd = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(r).unwrap()));
            sd.friction = 0.0;
            sd.restitution = 1.0;
            w.attach_shape(b, sd).unwrap();
            balls.push(b);
        }
        let p_in = v0;
        let ke_in = 0.5 * v0 * v0;
        for _ in 0..10 {
            w.step_default(DT).unwrap();
        }
        let states: Vec<(Vec2, f32)> = balls.iter().map(|&b| w.body_velocity(b).unwrap()).collect();
        let vxs: Vec<f32> = states.iter().map(|(v, _)| v.x).collect();
        let p_out_x: f32 = states.iter().map(|(v, _)| v.x).sum();
        let p_out_y: f32 = states.iter().map(|(v, _)| v.y).sum();
        // Uniform 2D disk has I / m = 0.5 * r^2.
        let i_over_m = 0.5 * r * r;
        let ke_out: f32 = states
            .iter()
            .map(|&(v, omega)| 0.5 * v.length_squared() + 0.5 * i_over_m * omega * omega)
            .sum();
        assert!(
            abs_f32(p_out_x - p_in) / p_in < 1.0e-3 && abs_f32(p_out_y) < 1.0e-3 * p_in,
            "2D cradle momentum drift: p_in={p_in}, p_out=({p_out_x}, {p_out_y}), states={states:?}"
        );
        assert!(
            ke_out / ke_in <= 1.001 && ke_out / ke_in >= 0.90,
            "2D cradle total KE ratio out of bounds: {}/{} = {}, states={states:?}",
            ke_out,
            ke_in,
            ke_out / ke_in
        );
        assert!(
            vxs[4] >= 0.95 * v0,
            "2D cradle end ball vx={} < 0.95*v0, vxs={vxs:?}",
            vxs[4]
        );
        for (idx, &(v, omega)) in states.iter().enumerate() {
            assert!(
                abs_f32(v.y) < 1.0e-3 * v0,
                "2D cradle ball {idx} lateral vy={} exceeds 1e-3*v0",
                v.y
            );
            assert!(
                abs_f32(omega) < 1.0e-3,
                "2D cradle ball {idx} spurious spin omega={omega} exceeds 1e-3 rad/s"
            );
            if idx < 4 {
                assert!(
                    abs_f32(v.x) < 0.05 * v0,
                    "2D cradle non-final ball {idx} vx={} >= 0.05*v0, vxs={vxs:?}",
                    v.x
                );
            }
        }
    }

    // 2. 3D 5-ball Newton's cradle.
    {
        use baryx_3d::{BodyDesc3d, Shape3d, ShapeDesc3d, SolverConfig, Sphere3d, Vec3, World3d};
        let cfg = SolverConfig {
            enable_sleeping: false,
            enable_restitution_propagation: true,
            restitution_iterations: 8,
            restitution_threshold: 0.01,
            ..Default::default()
        };
        let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
        let mut ball_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()));
        ball_desc.restitution = 1.0;
        ball_desc.friction = 0.0;

        let mut balls = Vec::with_capacity(5);
        for i in 0..5 {
            let x = if i == 0 {
                -1.005_f32
            } else {
                (i - 1) as f32 * (2.0 * r)
            };
            let mut bd = BodyDesc3d::dynamic_at(Vec3::new(x, 0.0, 0.0));
            if i == 0 {
                bd.linear_velocity = Vec3::new(v0, 0.0, 0.0);
            }
            let id = w.create_body(bd).unwrap();
            w.attach_shape(id, ball_desc.clone()).unwrap();
            balls.push(id);
        }
        let p_in = v0;
        let ke_in = 0.5 * v0 * v0;
        for _ in 0..10 {
            w.step(DT).unwrap();
        }
        let states: Vec<(Vec3, Vec3)> = balls
            .iter()
            .map(|&id| w.body_velocity(id).unwrap())
            .collect();
        let vxs: Vec<f32> = states.iter().map(|(v, _)| v.x).collect();
        let p_out: Vec3 = states.iter().fold(Vec3::ZERO, |acc, &(v, _)| acc + v);
        // Uniform solid 3D sphere has I / m = 0.4 * r^2.
        let i_over_m = 0.4 * r * r;
        let ke_out: f32 = states
            .iter()
            .map(|&(v, omega)| 0.5 * v.length_squared() + 0.5 * i_over_m * omega.length_squared())
            .sum();
        let p_lat = sqrt_f32(p_out.y * p_out.y + p_out.z * p_out.z);
        assert!(
            abs_f32(p_out.x - p_in) / p_in < 1.0e-3 && p_lat < 1.0e-3 * p_in,
            "3D cradle momentum drift: p_in={p_in}, p_out={p_out:?}, states={states:?}"
        );
        assert!(
            ke_out / ke_in <= 1.001 && ke_out / ke_in >= 0.90,
            "3D cradle total KE ratio out of bounds: {}/{} = {}, states={states:?}",
            ke_out,
            ke_in,
            ke_out / ke_in
        );
        assert!(
            vxs[4] >= 0.95 * v0,
            "3D cradle end ball vx={} < 0.95*v0, vxs={vxs:?}",
            vxs[4]
        );
        for (idx, &(v, omega)) in states.iter().enumerate() {
            let v_lat = sqrt_f32(v.y * v.y + v.z * v.z);
            assert!(
                v_lat < 1.0e-3 * v0,
                "3D cradle ball {idx} lateral speed {v_lat} exceeds 1e-3*v0 (v={v:?})"
            );
            assert!(
                omega.length() < 1.0e-3,
                "3D cradle ball {idx} spurious spin {} exceeds 1e-3 rad/s (omega={omega:?})",
                omega.length()
            );
            if idx < 4 {
                assert!(
                    abs_f32(v.x) < 0.05 * v0,
                    "3D cradle non-final ball {idx} vx={} >= 0.05*v0, vxs={vxs:?}",
                    v.x
                );
            }
        }
    }
}

#[test]
fn v04_oracle_featherstone_rnea_gravity_compensation() {
    use baryx_3d::{
        ArticulationJoint, ArticulationTree, Base, JointState, LinkBody, Quat, Transform3, Vec3,
        World3d,
    };

    let g = 9.81_f32;
    let gravity = Vec3::new(0.0, -g, 0.0);
    let link_count = 3usize;
    let mass = 1.5_f32;
    let length = 1.0_f32;

    let build_arm = |comp_factor: f32| -> ArticulationTree {
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let link_body =
            LinkBody::from_diagonal(mass, Vec3::new(0.5 * length, 0.0, 0.0), Vec3::splat(0.15));
        for i in 0..link_count {
            tree.add_link(
                i,
                Transform3 {
                    p: if i == 0 {
                        Vec3::ZERO
                    } else {
                        Vec3::new(length, 0.0, 0.0)
                    },
                    q: Quat::IDENTITY,
                },
                link_body,
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits: None,
                    drive: None, // k_p = 0, k_d = 0
                },
                JointState::default(),
            )
            .unwrap();
        }
        tree.set_gravity_compensation(comp_factor).unwrap();
        tree
    };

    // 1. Exact RNEA g(q) vs closed-form 0.5 * m * g * L * (N - j)^2.
    let mut tree = build_arm(1.0);
    let mut g_tau = [0.0f32; 3];
    tree.compute_generalized_gravity_force(gravity, &mut g_tau)
        .unwrap();
    for (j, &tau) in g_tau.iter().enumerate() {
        let expected = cantilever_gravity_torque(link_count, j, mass, length, g);
        assert!(
            abs_f32(tau - expected) < 1.0e-4,
            "joint {j}: RNEA torque {tau} != analytical {expected}"
        );
    }

    // 2. Stepped inside World3d for 120 ticks with k_p = 0, k_d = 0: tip sag < 1e-4 m!
    let mut world = World3d::new();
    let aid_comp = world
        .create_articulation_at(tree, Vec3::new(0.0, 2.0, 0.0))
        .unwrap();
    let aid_free = world
        .create_articulation_at(build_arm(0.0), Vec3::new(0.0, 2.0, 4.0))
        .unwrap();
    let tip_comp = world.articulation_link(aid_comp, link_count).unwrap();
    let tip_free = world.articulation_link(aid_free, link_count).unwrap();
    let tip_start = |w: &World3d, link| {
        let p = w.articulation_link_pose(link).unwrap();
        p.p + p.q.rotate(Vec3::new(length, 0.0, 0.0))
    };
    let start_comp = tip_start(&world, tip_comp);
    let start_free = tip_start(&world, tip_free);

    let mut max_sag_comp = 0.0_f32;
    let mut min_delta_y_free = 0.0_f32;
    let mut max_delta_y_free = 0.0_f32;
    for _ in 0..120 {
        world.step(DT).unwrap();
        let cur_comp = tip_start(&world, tip_comp);
        let cur_free = tip_start(&world, tip_free);
        max_sag_comp = max_f32(max_sag_comp, (cur_comp - start_comp).length());
        let dy_free = cur_free.y - start_free.y;
        if dy_free < min_delta_y_free {
            min_delta_y_free = dy_free;
        }
        max_delta_y_free = max_f32(max_delta_y_free, dy_free);
    }

    assert!(
        max_sag_comp < 1.0e-4,
        "RNEA gravity-compensated 3-link arm peak tip sag across 120 ticks {max_sag_comp} m >= 1e-4 m"
    );
    assert!(
        min_delta_y_free < -1.0 && max_delta_y_free < 0.05,
        "uncompensated control arm must drop strictly downward along gravity without energy blowup: min_dy={min_delta_y_free} m, max_dy={max_delta_y_free} m"
    );
}

#[test]
fn v04_oracle_wheel_joint_2d_natural_frequency_and_zero_lateral_drift() {
    use baryx_2d::{
        BodyDesc2d, Circle2d, JointDesc2d, JointKind2d, Shape2d, ShapeDesc2d, SolverConfig, Vec2,
        World2d,
    };

    let make_wheel = |body_a, body_b, hz: f32, zeta: f32| {
        let mut d = JointDesc2d::wheel(body_a, body_b, Vec2::ZERO, Vec2::ZERO, Vec2::Y);
        if let JointKind2d::Wheel {
            spring_hertz: ref mut sh,
            spring_damping_ratio: ref mut sd,
            ..
        } = d.kind
        {
            *sh = hz;
            *sd = zeta;
        }
        d
    };

    // 1. Undamped harmonic oscillation frequency matches f = (1 / 2pi) * sqrt(k / m) across 2 Hz and 3.5 Hz.
    let mut measured = Vec::new();
    for &target_hz in &[2.0_f32, 3.5_f32] {
        let mass = PI * 0.3 * 0.3; // unit-density circle r = 0.3 m
        let k_equiv = mass * (TAU * target_hz) * (TAU * target_hz);
        let f_analytical = harmonic_frequency_hz(k_equiv, mass);
        assert!(abs_f32(f_analytical - target_hz) < 1.0e-5);

        let cfg = SolverConfig {
            enable_sleeping: false,
            substeps: 8,
            ..Default::default()
        };
        let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let chassis = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let wheel = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, -0.25)))
            .unwrap();
        w.attach_shape(
            wheel,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
        )
        .unwrap();
        w.create_joint(make_wheel(chassis, wheel, target_hz, 0.0))
            .unwrap();

        let mut crossings = Vec::new();
        let mut prev_y = w.body_transform(wheel).unwrap().p.y;
        let mut max_lat = 0.0_f32;
        for step in 1..=240 {
            w.step_default(DT).unwrap();
            let p = w.body_transform(wheel).unwrap().p;
            max_lat = max_f32(max_lat, abs_f32(p.x));
            if prev_y < 0.0 && p.y >= 0.0 {
                let frac = -prev_y / (p.y - prev_y);
                crossings.push(((step - 1) as f32 + frac) * DT);
            }
            prev_y = p.y;
        }
        assert!(
            max_lat < 1.0e-3,
            "WheelJoint2d lateral drift {max_lat} >= 1e-3 m at {target_hz} Hz"
        );
        assert!(
            crossings.len() >= 4,
            "expected >= 4 upward crossings at {target_hz} Hz, got {}",
            crossings.len()
        );
        let avg_period =
            (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f32;
        let measured_hz = 1.0 / avg_period;
        let rel_err = abs_f32(measured_hz - f_analytical) / f_analytical;
        assert!(
            rel_err < 0.04,
            "WheelJoint2d measured {measured_hz:.4} Hz vs analytical {f_analytical:.4} Hz (err {:.2}%)",
            rel_err * 100.0
        );
        measured.push(measured_hz);
    }
    let ratio = measured[1] / measured[0];
    assert!(
        abs_f32(ratio - 3.5 / 2.0) < 0.08,
        "WheelJoint2d frequency scaling ratio {ratio} vs 1.75"
    );

    // 2. Critically damped static gravity sag matches delta_y = m*g/k = g / (2*pi*f)^2.
    let sag_hz = 2.5_f32;
    let g = 9.81_f32;
    let expected_sag = g / ((TAU * sag_hz) * (TAU * sag_hz));
    let mut wg = World2d::try_with_config(
        Vec2::new(0.0, -g),
        SolverConfig {
            enable_sleeping: false,
            substeps: 8,
            ..Default::default()
        },
    )
    .unwrap();
    let ch = wg.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let wh = wg.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    wg.attach_shape(
        wh,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();
    wg.create_joint(make_wheel(ch, wh, sag_hz, 1.0)).unwrap();
    let mut max_lat_g = 0.0_f32;
    for _ in 0..180 {
        wg.step_default(DT).unwrap();
        max_lat_g = max_f32(max_lat_g, abs_f32(wg.body_transform(wh).unwrap().p.x));
    }
    let settled_sag = -wg.body_transform(wh).unwrap().p.y;
    assert!(
        max_lat_g < 1.0e-3,
        "damped WheelJoint2d lateral drift {max_lat_g} >= 1e-3 m"
    );
    assert!(
        abs_f32(settled_sag - expected_sag) / expected_sag < 0.02,
        "static sag {settled_sag:.5} m vs analytical {expected_sag:.5} m"
    );

    // 3. Genuine lateral excitation perpendicular to the suspension axis (initial vx + repeated
    //    lateral impulses): the lateral axle constraint must suppress drift (< 1 mm) and damp
    //    residual lateral speed while an unconstrained control wheel flies away laterally.
    let mut wl = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_sleeping: false,
            substeps: 8,
            ..Default::default()
        },
    )
    .unwrap();
    let ch_l = wl.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let mut wh_desc = BodyDesc2d::dynamic_at(Vec2::ZERO);
    wh_desc.linear_velocity = Vec2::new(5.0, 0.0);
    let wh_l = wl.create_body(wh_desc).unwrap();
    wl.attach_shape(
        wh_l,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();
    wl.create_joint(make_wheel(ch_l, wh_l, 3.0, 0.8)).unwrap();

    let mut ctrl_desc = BodyDesc2d::dynamic_at(Vec2::new(0.0, 5.0));
    ctrl_desc.linear_velocity = Vec2::new(5.0, 0.0);
    let wh_free = wl.create_body(ctrl_desc).unwrap();
    wl.attach_shape(
        wh_free,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();

    let mut max_lat_loaded = 0.0_f32;
    let mut max_residual_vx = 0.0_f32;
    for step in 1..=120 {
        if step == 30 {
            wl.apply_impulse(wh_l, Vec2::new(-1.2, 0.0)).unwrap();
        } else if step == 75 {
            wl.apply_impulse(wh_l, Vec2::new(1.5, 0.0)).unwrap();
        }
        wl.step_default(DT).unwrap();
        let p = wl.body_transform(wh_l).unwrap().p;
        let (v, _) = wl.body_velocity(wh_l).unwrap();
        max_lat_loaded = max_f32(max_lat_loaded, abs_f32(p.x));
        max_residual_vx = max_f32(max_residual_vx, abs_f32(v.x));
    }
    let free_drift_x = wl.body_transform(wh_free).unwrap().p.x;
    assert!(
        free_drift_x > 9.0,
        "unconstrained control wheel should travel laterally (~10 m), got {free_drift_x} m"
    );
    assert!(
        max_lat_loaded < 1.0e-3,
        "WheelJoint2d lateral drift under lateral excitation {max_lat_loaded} >= 1e-3 m"
    );
    assert!(
        max_residual_vx < 5.0e-2,
        "WheelJoint2d residual lateral velocity {max_residual_vx} >= 0.05 m/s"
    );
}

#[test]
fn v04_oracle_aerodynamic_wind_2d_drag_and_lift_ratios() {
    use baryx_2d::{
        BodyDesc2d, Box2d, Rot2, Shape2d, ShapeDesc2d, SolverConfig, Vec2, WindDesc2d, World2d,
    };

    let hx = 1.0_f32;
    let hy = 0.02_f32;
    let density = 10.0_f32;
    let mass = density * (2.0 * hx) * (2.0 * hy);
    let rho = 1.225_f32;
    let cd = 1.2_f32;
    let cl = 0.8_f32;

    let measure_force = |angle_rad: f32, v_wind: f32| -> Vec2 {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let mut bd = BodyDesc2d::dynamic_at(Vec2::ZERO);
        bd.rotation = Rot2::from_radians(angle_rad);
        bd.fixed_rotation = true;
        let plate = w.create_body(bd).unwrap();
        let mut sd = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(hx, hy)).unwrap()));
        sd.density = density;
        let shape = w.attach_shape(plate, sd).unwrap();

        let wind = WindDesc2d {
            velocity: Vec2::new(v_wind, 0.0),
            drag: cd,
            lift: cl,
            air_density: rho,
            wake: true,
        };
        w.apply_wind(shape, wind).unwrap();
        w.step_default(DT).unwrap();
        let (vel, _) = w.body_velocity(plate).unwrap();
        vel * (mass / DT)
    };

    // 1. Nose-up 45° plate (-pi/4) in steady +X wind v = 8 m/s.
    let v1 = 8.0_f32;
    let f_up_v1 = measure_force(-FRAC_PI_4, v1);
    let (exp_fd_1, exp_fl_1) = flat_plate_aero_forces(hx, hy, -FRAC_PI_4, rho, v1, cd, cl);
    assert!(
        f_up_v1.x > 0.0 && abs_f32(f_up_v1.x - exp_fd_1) / exp_fd_1 < 0.01,
        "drag force {} vs analytical {}",
        f_up_v1.x,
        exp_fd_1
    );
    assert!(
        f_up_v1.y > 0.0 && abs_f32(f_up_v1.y - exp_fl_1) / exp_fl_1 < 0.01,
        "lift force {} vs analytical {}",
        f_up_v1.y,
        exp_fl_1
    );

    // 2. Lift-to-drag ratio matches (C_L * A_parallel) / (C_D * A_perp).
    let expected_ld = exp_fl_1 / exp_fd_1;
    let measured_ld = f_up_v1.y / f_up_v1.x;
    assert!(
        abs_f32(measured_ld - expected_ld) / expected_ld < 0.01,
        "L/D ratio {measured_ld} vs analytical {expected_ld}"
    );

    // 3. Nose-down 45° plate (+pi/4): identical +X drag, exact opposite -Y downward lift.
    let f_down_v1 = measure_force(FRAC_PI_4, v1);
    assert!(
        abs_f32(f_down_v1.x - f_up_v1.x) / f_up_v1.x < 1.0e-4,
        "symmetric drag mismatch: up={} down={}",
        f_up_v1.x,
        f_down_v1.x
    );
    assert!(
        f_down_v1.y < 0.0 && abs_f32(f_down_v1.y + f_up_v1.y) / f_up_v1.y < 1.0e-4,
        "antisymmetric lift mismatch: up={} down={}",
        f_up_v1.y,
        f_down_v1.y
    );

    // 4. Dynamic pressure v^2 scaling: doubling wind speed quadruples both F_D and F_L.
    let f_up_v2 = measure_force(-FRAC_PI_4, 2.0 * v1);
    assert!(
        abs_f32(f_up_v2.x / f_up_v1.x - 4.0) < 0.01,
        "drag v^2 scaling ratio {} != 4.0",
        f_up_v2.x / f_up_v1.x
    );
    assert!(
        abs_f32(f_up_v2.y / f_up_v1.y - 4.0) < 0.01,
        "lift v^2 scaling ratio {} != 4.0",
        f_up_v2.y / f_up_v1.y
    );
}
