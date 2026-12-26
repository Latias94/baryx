//! Full E11 hair trajectory. Tick 71 used to push child 20 through the right leg.
use baryx_3d::*;
use baryx_foundation::math::{abs_f32, atan2, clamp_f32, cos, max_f32, sin};
use baryx_softbody::{
    SoftBodyAsset3d as Asset, SoftBodyConfig3d as Config, SoftBodyController3d as Soft, *,
};
use std::f32::consts::PI;
const DT: f32 = 1. / 60.;
fn build_anime_body_proxies(kick_rad: f32, stance_rad: f32) -> [LocalCollider3d; 5] {
    let pelvis =
        LocalCollider3d::capsule(Vec3::new(0.0, 0.06, 0.0), Vec3::new(0.0, 0.42, 0.0), 0.115);
    let head = LocalCollider3d::sphere(Vec3::new(0.0, 0.56, 0.0), 0.10);
    let r_hip = Vec3::new(0.075, -0.055, 0.0);
    let r_dir = Vec3::new(0.0, -cos(kick_rad), sin(kick_rad));
    let right_leg = LocalCollider3d::tapered_capsule(r_hip, r_hip + r_dir * 0.36, 0.068, 0.048);
    let l_hip = Vec3::new(-0.075, -0.055, 0.0);
    let l_dir = Vec3::new(0.0, -cos(stance_rad), sin(stance_rad));
    let left_leg = LocalCollider3d::tapered_capsule(l_hip, l_hip + l_dir * 0.36, 0.068, 0.048);
    let floor_plane = LocalCollider3d::plane(Vec3::Y, -0.85);
    [pelvis, head, right_leg, left_leg, floor_plane]
}

fn anime_motion_at(tick: usize, total: usize) -> (BodyPose3d, f32, f32) {
    let t = (tick + 1) as f32 * DT;
    let u = (tick + 1) as f32 / total as f32;
    let char_pos = Vec3::new(10.0 * t, 1.0, 0.0);
    let char_rot = Quat::from_axis_angle(Vec3::Y, 3.0 * t);
    let kick_rad = sin(u * PI) * 1.40;
    let stance_rad = sin(u * PI) * 0.25;
    (BodyPose3d::new(char_pos, char_rot), kick_rad, stance_rad)
}

#[test]
fn full_kick_preserves_hair_cones_clearance_and_length() {
    let mut w = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let segs = 10;
    let seg_len = 0.075;
    let angle_limit_rad = 0.20_f32;
    let make_tail = |x_sign: f32| {
        let root = Vec3::new(x_sign * 0.125, 0.55, -0.06);
        let dir = Vec3::new(x_sign * 0.12, -1.0, -0.15).normalize_or_zero();
        let pts = (0..=segs)
            .map(|k| root + dir * (k as f32 * seg_len))
            .collect();
        let mut desc = HairStrandDesc3d::new(pts, 0.01);
        desc.material.radius = StrandGradient3d::new(0.01, 0.008, 0.0, 1.0);
        desc.material.bend_compliance = 0.18;
        desc.material.stretch_compliance = 1.0e-8;
        desc.material.gravity_preload_factor = 0.5;
        desc.material.world_transform_influence = StrandGradient3d::new(0.35, 0.95, 0.0, 1.0);
        desc.material.angle_limit = Some(angle_limit_rad);
        desc.material.enable_lra = true;
        desc
    };
    let hair_asset = Asset::hair_strands(&[make_tail(-1.0), make_tail(1.0)]).unwrap();
    assert_eq!(hair_asset.angle_limits().len(), 20);
    let strand_rest_len = segs as f32 * seg_len;
    let strand_verts = segs + 1;

    let init_pose = BodyPose3d::new(Vec3::Y, Quat::IDENTITY);
    let hair_local_space = LocalSpaceConfig3d {
        linear_inertia_scale: 0.75,
        angular_inertia_scale: 0.75,
        max_frame_linear_velocity: 18.0,
        max_frame_angular_velocity: 18.0,
        induced_wind_scale: 0.0,
    };
    let mut hair = Soft::register(
        &mut w,
        2,
        hair_asset.clone(),
        init_pose,
        Config {
            substeps: 6,
            iterations: 6,
            damping: 0.5,
            enable_rigid_coupling: false,
            local_space: hair_local_space,
            ..Default::default()
        },
    )
    .unwrap();

    hair.set_local_colliders(&build_anime_body_proxies(0., 0.))
        .unwrap();
    let total = 116;
    let mut hair_local = vec![Vec3::ZERO; 22];
    let mut max_pen = 0.;
    let mut max_stretch = 0.;
    for tick in 0..total {
        let (frame, k, s) = anime_motion_at(tick, total);
        hair.set_reference_frame(frame, DT).unwrap();
        let proxies = build_anime_body_proxies(k, s);
        for (i, c) in proxies.iter().enumerate() {
            hair.update_local_collider_pose(i, c.shape).unwrap();
        }
        hair.step(&mut w, DT).unwrap();
        if tick < 8 {
            continue;
        }
        hair.read_local_positions(&mut hair_local).unwrap();
        for (i, &p) in hair_local.iter().enumerate() {
            for c in proxies {
                max_pen = max_f32(
                    max_pen,
                    hair_asset.collision_radii()[i] - c.shape.signed_distance(p),
                );
            }
        }
        for s in 0..2 {
            let base = s * strand_verts;
            let mut cur_len = 0.0f32;
            for k in 0..segs {
                cur_len += (hair_local[base + k + 1] - hair_local[base + k]).length();
            }
            let stretch = abs_f32(cur_len / strand_rest_len - 1.0);
            max_stretch = max_f32(max_stretch, stretch);
        }
        for lim in hair_asset.angle_limits() {
            // Straight strands transport the rest axis to the parent direction.
            let axis = if lim.vertex == lim.parent {
                lim.rest_axis
            } else {
                (hair_local[lim.vertex] - hair_local[lim.parent]).normalize_or_zero()
            };
            let dir = (hair_local[lim.child] - hair_local[lim.vertex]).normalize_or_zero();
            let theta = atan2(axis.cross(dir).length(), clamp_f32(axis.dot(dir), -1., 1.));
            assert!(
                theta - lim.max_angle <= 0.03,
                "tick {tick}, child {}, angle {theta}",
                lim.child
            );
        }
    }
    assert!(
        max_stretch < 0.02 && max_pen <= 0.002,
        "stretch {max_stretch}, penetration {max_pen}"
    );
}
