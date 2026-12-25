use super::*;

pub fn pyramid(f: &mut Frame) -> Result {
    let mut w = World3d::new();
    block(
        &mut w,
        BodyDesc3d::static_at(-Vec3::Y * 0.2),
        Vec3::new(9.0, 0.2, 2.0),
    )?;
    for row in 0..5 {
        for col in 0..5 - row {
            let p = Vec3::new(
                (col as f32 - 2.0 + row as f32 * 0.5) * 1.02,
                0.65 + row as f32 * 1.04,
                0.0,
            );
            block(&mut w, BodyDesc3d::dynamic_at(p), Vec3::splat(0.5))?;
        }
    }
    let mut body = BodyDesc3d::dynamic_at(Vec3::new(-5.4, 2.6, 0.1));
    body.gravity_scale = 0.0;
    let ball = w.create_body(body)?;
    let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.57)?));
    shape.density = 4.4;
    w.attach_shape(ball, shape)?;
    for tick in 0..210 {
        if tick == 36 {
            w.set_body_gravity_scale(ball, 1.0)?;
            w.set_body_linear_velocity(ball, Vec3::new(10.5, 1.3, 0.0))?;
        }
        if tick % 3 == 0 {
            f.view(&w, tick, if tick < 36 { "SETTLE" } else { "IMPACT" });
        }
        w.step(DT)?;
    }
    Ok(())
}

pub fn tumbler(f: &mut Frame) -> Result {
    use d2::*;
    let mut w = World2d::new();
    let drum = w.create_body(BodyDesc2d::kinematic_at(Vec2::ZERO))?;
    for i in 0..4 {
        let q = Rot2::from_radians(i as f32 * std::f32::consts::FRAC_PI_2);
        let mut wall = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(2.46, 0.06))?));
        wall.local_transform = Transform2 {
            p: q.rotate(Vec2::Y * 2.4),
            q,
        };
        w.attach_shape(drum, wall)?;
    }
    for i in 0..12 {
        let p = Vec2::new((i % 4) as f32 * 0.9 - 1.35, (i / 4) as f32 * 0.94 - 1.2);
        let id = w.create_body(BodyDesc2d::dynamic_at(p))?;
        let shape = match i % 3 {
            0 => Shape2d::Box(Box2d::try_new(Vec2::splat(0.31))?),
            1 => Shape2d::Circle(Circle2d::try_new(0.34)?),
            _ => Shape2d::Capsule(Capsule2d::try_vertical(0.22, 0.21)?),
        };
        w.attach_shape(id, ShapeDesc2d::new(shape))?;
    }
    for tick in 0..240 {
        if tick % 3 == 0 {
            f.begin(tick, w.body_count(), "KINEMATIC");
            w.debug_draw(flags(), f);
        }
        w.set_kinematic_target(
            drum,
            Vec2::ZERO,
            Rot2::from_radians((tick + 1) as f32 * std::f32::consts::TAU / 240.0),
        )?;
        w.step_default(DT)?;
    }
    Ok(())
}

pub fn stairs(f: &mut Frame) -> Result {
    let mut w = World3d::new();
    block(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(0.0, -0.15, 0.0)),
        Vec3::new(4.0, 0.15, 0.7),
    )?;
    for i in 0..4 {
        let h = (i + 1) as f32 * 0.125;
        block(
            &mut w,
            BodyDesc3d::static_at(Vec3::new(i as f32 + 0.5, h, 0.0)),
            Vec3::new(0.5, h, 0.7),
        )?;
    }
    let origin = Vec3::new(5.0, 0.88, 0.0);
    let lift = block(
        &mut w,
        BodyDesc3d::kinematic_at(origin),
        Vec3::new(1.0, 0.12, 0.7),
    )?;
    let start = Vec3::new(-1.0, 0.82, 0.0);
    let proxy = w.create_body(BodyDesc3d::kinematic_at(start))?;
    let cfg = CharacterSettings3d {
        enable_inner_body: Some(proxy),
        ..Default::default()
    };
    w.attach_shape(
        proxy,
        ShapeDesc3d::new(Shape3d::Capsule(Capsule3d::try_from_segment(
            -Vec3::Y * 0.5,
            Vec3::Y * 0.5,
            0.3,
        )?)),
    )?;
    let mut player = CharacterVirtual3d::new(cfg, start)?;
    let mut stream = CommandBuffer3d::default();
    w.sync_queries()?;
    for tick in 0usize..246 {
        if tick % 3 == 0 {
            f.view(
                &w,
                tick,
                if player.ground_body() == Some(lift) {
                    "RIDE"
                } else {
                    "CLIMB"
                },
            );
        }
        let t = tick.saturating_sub(180) as f32 / 65.0;
        w.set_kinematic_target(
            lift,
            origin + Vec3::new(1.0, 1.35, 0.0) * (t * t * (3.0 - 2.0 * t)),
            Quat::IDENTITY,
        )?;
        stream.clear(tick as u64);
        player.set_relative_velocity(if tick < 180 {
            Vec3::X * 2.0
        } else {
            Vec3::ZERO
        })?;
        player.extended_update(
            DT,
            -Vec3::Y * 9.81,
            UpdateSettings::default(),
            &w.query_view()?,
            &mut stream,
        )?;
        w.apply_batch_ordered(std::slice::from_mut(&mut stream))?;
        w.step(DT)?;
    }
    assert_eq!(player.ground_body(), Some(lift));
    assert!(player.position().y > 3.0);
    Ok(())
}

pub fn ragdoll(f: &mut Frame) -> Result {
    let mut w = World3d::new();
    block(
        &mut w,
        BodyDesc3d::static_at(-Vec3::Y * 0.25),
        Vec3::new(10.0, 0.25, 5.0),
    )?;
    let asset = RagdollAsset3d::humanoid_preset()?;
    let target: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    let mut pose = BodyPose3d::new(Vec3::Y * 1.65, Quat::from_axis_angle(Vec3::Z, 0.55));
    let mut pool = RagdollPool3d::new(&mut w, asset.clone(), 2, pose)?;
    let dt = DT / 2.0;
    for slot in 0..2 {
        pose.p.x = slot as f32 * 4.0 - 2.0;
        let mut bind = vec![pose; asset.bones().len()];
        asset.write_bind_poses(pose, &mut bind)?;
        pool.activate(&mut w, slot, RagdollMode::Dynamic, &bind, &bind, dt)?;
    }
    let root = pool.instance(1).unwrap().body_ids()[0];
    for tick in 0..420 {
        if tick == 150 {
            pool.set_mode(
                &mut w,
                1,
                RagdollMode::ActiveDrive {
                    stiffness: 1400.0,
                    damping: 75.0,
                    max_torque: 290.0,
                },
            )?;
            pool.set_active_target(1, &target)?;
        }
        if tick >= 150 {
            let p = w.body_transform(root).unwrap();
            let (v, spin) = w.body_velocity(root).unwrap();
            w.apply_force(root, (Vec3::new(2.0, 1.12, 0.0) - p.p) * 2600.0 - v * 390.0)?;
            w.apply_torque(
                root,
                p.q.rotate(Vec3::Y).cross(Vec3::Y) * 450.0
                    + p.q.rotate(Vec3::Z).cross(Vec3::Z) * 140.0
                    - spin * 21.0,
            )?;
        }
        if tick % 6 == 0 {
            f.begin(
                tick,
                w.body_count(),
                if tick < 150 { "DROP" } else { "ASSISTED" },
            );
            w.debug_draw(
                DebugDrawFlags {
                    joints: true,
                    contacts: true,
                    ..Default::default()
                },
                f,
            );
        }
        pool.step(&mut w, dt)?;
    }
    assert!(w.body_transform(root).unwrap().p.y > 0.75);
    Ok(())
}

pub fn rollback(f: &mut Frame) -> Result {
    let mut w = World3d::new();
    block(
        &mut w,
        BodyDesc3d::static_at(-Vec3::Y * 0.15),
        Vec3::new(6.0, 0.15, 1.0),
    )?;
    for side in [-1.0, 1.0] {
        for row in 0..3 {
            block(
                &mut w,
                BodyDesc3d::dynamic_at(Vec3::new(side * 2.2, 0.44 + row as f32 * 0.85, 0.0)),
                Vec3::splat(0.4),
            )?;
        }
    }
    let ball = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y * 2.6))?;
    w.attach_shape(
        ball,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.46)?)),
    )?;
    let mut snap = World3dSnapshot::default();
    let mut reference = Vec::new();
    for tick in 0..=24 {
        if tick % 3 == 0 {
            hash_frame(
                f,
                &w,
                tick,
                if tick == 24 { "CAPTURE" } else { "LIVE" },
                None,
            )?;
        }
        if tick < 24 {
            w.step(DT)?;
        }
    }
    w.capture_snapshot(&mut snap);
    for (branch, input) in [("REFERENCE", 1.0), ("DIVERGED", -1.0), ("REPLAY", 1.0)] {
        w.restore_snapshot(&snap)?;
        w.apply_impulse(ball, Vec3::X * (input * 2.5))?;
        for i in 1..=72 {
            w.step(DT)?;
            if i % 3 != 0 {
                continue;
            }
            let hash = w.state_digest(DigestMode::ExactInternal)?;
            let label = match branch {
                "REFERENCE" => {
                    reference.push(hash);
                    branch
                }
                "DIVERGED" => {
                    assert_ne!(hash, reference[i / 3 - 1]);
                    branch
                }
                _ => {
                    assert_eq!(hash, reference[i / 3 - 1]);
                    "REPLAY MATCH"
                }
            };
            hash_frame(f, &w, 24 + i, label, Some(reference[i / 3 - 1]))?;
        }
    }
    Ok(())
}

fn hash_frame(
    f: &mut Frame,
    w: &World3d,
    tick: usize,
    label: &str,
    reference: Option<[u8; 32]>,
) -> Result {
    let digest = w.state_digest(DigestMode::ExactInternal)?;
    let prefix = u32::from_be_bytes(digest[..4].try_into().unwrap());
    let mut status = format!("{label}  BLAKE3 {prefix:08x}");
    if let Some(expected) = reference {
        let peer = u32::from_be_bytes(expected[..4].try_into().unwrap());
        status.push_str(&format!("   REF {peer:08x}"));
    }
    f.view(w, tick, &status);
    Ok(())
}

pub fn precision(f: &mut Frame) -> Result {
    // Identical absolute kinematic targets. Subtract the camera in native precision.
    let mut wide = World3dF64::new();
    let mut narrow = World3d::new();
    let origin = DVec3::new(50_000.0, 0.0, 0.0);
    let local = Vec3::X * 50_000.0;
    let a = wide.create_body(BodyDesc3d::kinematic_at(origin))?;
    let b = narrow.create_body(BodyDesc3d::kinematic_at(local))?;
    let shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.009))?));
    wide.attach_shape(a, shape.clone())?;
    narrow.attach_shape(b, shape)?;
    for tick in 0..240 {
        if tick % 3 == 0 {
            f.begin(tick, wide.body_count() + narrow.body_count(), "50 KM");
            wide.debug_draw_relative_to(origin, flags(), f);
            narrow.debug_draw_relative_to(local, flags(), f);
        }
        let angle = (tick + 1) as f32 * std::f32::consts::TAU / 240.0;
        let x = origin.x + 0.042 * f64::from(foundation::math::sin_cos(angle).0);
        wide.set_kinematic_target(a, DVec3::new(x, 0.0, 0.0), Quat::IDENTITY)?;
        narrow.set_kinematic_target(b, Vec3::X * x as f32, Quat::IDENTITY)?;
        wide.step(DT)?;
        narrow.step(DT)?;
    }
    Ok(())
}

pub fn vehicle(f: &mut Frame) -> Result {
    let mut w = World3d::new();
    block(
        &mut w,
        BodyDesc3d::static_at(-Vec3::Y * 0.2),
        Vec3::new(6.0, 0.2, 11.0),
    )?;
    for z in [-1.6, 0.4, 2.4] {
        block(
            &mut w,
            BodyDesc3d::static_at(Vec3::new(0.0, 0.055, z)),
            Vec3::new(3.0, 0.055, 0.38),
        )?;
    }
    let chassis = w.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.92, -3.7)))?;
    let half = Vec3::new(0.8, 0.22, 1.45);
    let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half)?));
    hull.density = 1200.0 / (8.0 * half.x * half.y * half.z);
    w.attach_shape(chassis, hull)?;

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
    let mut car = VehicleController3d::register(&mut w, 1, chassis, desc)?;
    for tick in 0..210 {
        let input = if tick < 20 {
            VehicleInput {
                brake: 0.3,
                ..Default::default()
            }
        } else if tick < 145 {
            VehicleInput {
                throttle: 0.56,
                gear: Some(Gear::Forward(1)),
                ..Default::default()
            }
        } else {
            VehicleInput {
                brake: 1.0,
                ..Default::default()
            }
        };
        if tick % 3 == 0 {
            let status = if tick < 20 {
                "SETTLE"
            } else if tick < 145 {
                "DRIVE  4-WHEEL SUSPENSION"
            } else {
                "BRAKE"
            };
            f.begin(tick, w.body_count(), status);
            w.debug_draw(flags(), f);
            let body_pose = w.body_transform(chassis).unwrap();
            for (i, wheel) in car.descriptor().wheels.iter().enumerate() {
                let pose = car.wheel_transform(&w, i)?;
                let mount = body_pose.p + body_pose.q.rotate(wheel.mount);
                DebugDraw3d::line(f, mount, pose.p, 0xffc55cff);
                let r = wheel.radius;
                let hw = wheel.width * 0.5;
                for side in [-hw, hw] {
                    let mut prev = pose.p + pose.q.rotate(Vec3::new(r, side, 0.0));
                    for step in 1..=14 {
                        let (s, c) =
                            foundation::math::sin_cos(step as f32 * std::f32::consts::TAU / 14.0);
                        let next = pose.p + pose.q.rotate(Vec3::new(c * r, side, s * r));
                        DebugDraw3d::line(f, prev, next, 0x45efb5ff);
                        prev = next;
                    }
                }
                let ux = pose.q.rotate(Vec3::X * r);
                let uz = pose.q.rotate(Vec3::Z * r);
                DebugDraw3d::line(f, pose.p - ux, pose.p + ux, 0x45efb5ff);
                DebugDraw3d::line(f, pose.p - uz, pose.p + uz, 0x45efb5ff);
                let state = car.wheel_state(i)?;
                if state.grounded {
                    DebugDraw3d::point(f, state.contact_point, 4.0, 0xff4660ff);
                }
            }
        }
        car.step(&mut w, DT, input)?;
    }
    assert!(w.body_transform(chassis).unwrap().p.z > 1.5);
    Ok(())
}

pub fn joints_bridge(f: &mut Frame) -> Result {
    let mut w = World3d::new();
    w.set_config(SolverConfig {
        substeps: 8,
        ..Default::default()
    })?;
    block(
        &mut w,
        BodyDesc3d::static_at(-Vec3::Y * 0.2),
        Vec3::new(9.0, 0.2, 2.0),
    )?;
    // Pre-sagged 7-plank catenary curve avoids zero-slack toggle ringing while keeping anchors exact.
    let angles = [-0.27_f32, -0.18, -0.09, 0.0, 0.09, 0.18, 0.27];
    let half_span: f32 = angles
        .iter()
        .map(|&a| foundation::math::sin_cos(a).1)
        .sum::<f32>()
        * 0.5;
    let pillar_y = 1.22;
    let anchor_y = 2.34;
    let left = block(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(-half_span - 0.5, pillar_y, 0.0)),
        Vec3::new(0.5, pillar_y, 0.9),
    )?;
    let right = block(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(half_span + 0.5, pillar_y, 0.0)),
        Vec3::new(0.5, pillar_y, 0.9),
    )?;
    let hinge_rot = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2);
    let mut prev = left;
    let mut center_plank = left;
    let mut cursor = Vec3::new(-half_span, anchor_y, 0.0);
    for (i, &angle) in angles.iter().enumerate() {
        let (sin, cos) = foundation::math::sin_cos(angle);
        let dir = Vec3::new(cos, sin, 0.0);
        let center = cursor + dir * 0.5;
        let mut desc = BodyDesc3d::dynamic_at(center);
        desc.rotation = Quat::from_axis_angle(Vec3::Z, angle);
        desc.linear_damping = 0.45;
        desc.angular_damping = 1.6;
        let plank = w.create_body(desc)?;
        let mut shape =
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.46, 0.08, 0.75))?));
        shape.density = 1.6;
        w.attach_shape(plank, shape)?;
        if i == 3 {
            center_plank = plank;
        }
        let anchor_a = if i == 0 {
            Vec3::new(0.5, anchor_y - pillar_y, 0.0)
        } else {
            Vec3::new(0.5, 0.0, 0.0)
        };
        w.create_joint(JointDesc3d::revolute(
            prev,
            plank,
            JointFrame3d {
                local_anchor_a: anchor_a,
                local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
                local_rot_a: hinge_rot,
                local_rot_b: hinge_rot,
            },
            None,
            None,
        ))?;
        prev = plank;
        cursor += dir;
    }
    w.create_joint(JointDesc3d::revolute(
        prev,
        right,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.5, 0.0, 0.0),
            local_anchor_b: Vec3::new(-0.5, anchor_y - pillar_y, 0.0),
            local_rot_a: hinge_rot,
            local_rot_b: hinge_rot,
        },
        None,
        None,
    ))?;
    let mut body = BodyDesc3d::dynamic_at(Vec3::new(-0.4, 3.45, 0.0));
    body.gravity_scale = 0.0;
    let ball = w.create_body(body)?;
    let mut sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5)?));
    sphere.density = 2.6;
    w.attach_shape(ball, sphere)?;
    for tick in 0..210 {
        if tick == 24 {
            w.set_body_gravity_scale(ball, 1.0)?;
            w.set_body_linear_velocity(ball, Vec3::new(0.55, -0.4, 0.0))?;
        }
        if tick % 3 == 0 {
            f.begin(
                tick,
                w.body_count(),
                if tick < 24 {
                    "8 REVOLUTE HINGES"
                } else {
                    "LOAD + SWAY"
                },
            );
            w.debug_draw(
                DebugDrawFlags {
                    bodies: true,
                    joints: true,
                    contacts: true,
                    ..Default::default()
                },
                f,
            );
        }
        w.step(DT)?;
    }
    assert!(w.body_transform(center_plank).unwrap().p.y > 1.0);
    Ok(())
}

const INK_EDGE: u32 = 0x344c68ff;
const INK_GREY: u32 = 0xa3b9d3ff;
const INK_WHITE: u32 = 0xf1f5f9ff;
const INK_CYAN: u32 = 0x39dbffff;
const INK_MINT: u32 = 0x45efb5ff;
const INK_GOLD: u32 = 0xffc55cff;
const INK_RED: u32 = 0xff796eff;
const INK_CONTACT: u32 = 0xff4660ff;

fn draw_box_wireframe(f: &mut Frame, pose: BodyPose3d, half: Vec3, color: u32) {
    let corners = [
        Vec3::new(-half.x, -half.y, -half.z),
        Vec3::new(half.x, -half.y, -half.z),
        Vec3::new(half.x, half.y, -half.z),
        Vec3::new(-half.x, half.y, -half.z),
        Vec3::new(-half.x, -half.y, half.z),
        Vec3::new(half.x, -half.y, half.z),
        Vec3::new(half.x, half.y, half.z),
        Vec3::new(-half.x, half.y, half.z),
    ]
    .map(|c| pose.p + pose.q.rotate(c));
    for (a, b) in [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ] {
        DebugDraw3d::line(f, corners[a], corners[b], color);
    }
}

fn draw_sphere_wireframe(f: &mut Frame, pose: BodyPose3d, radius: f32, color: u32) {
    let segs = 16;
    for axes in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
        let mut prev = pose.p + pose.q.rotate(axes.0 * radius);
        for i in 1..=segs {
            let angle = i as f32 * std::f32::consts::TAU / segs as f32;
            let (s, c) = foundation::math::sin_cos(angle);
            let next = pose.p + pose.q.rotate((axes.0 * c + axes.1 * s) * radius);
            DebugDraw3d::line(f, prev, next, color);
            prev = next;
        }
    }
}

fn draw_hull_wireframe(f: &mut Frame, pose: BodyPose3d, hull: &ConvexHull3d, color: u32) {
    let verts = hull.vertices();
    for fi in 0..hull.faces().len() {
        let loop_idx: Vec<usize> = hull.face_vertex_indices(fi).map(usize::from).collect();
        let n = loop_idx.len();
        for k in 0..n {
            let u = loop_idx[k];
            let v = loop_idx[(k + 1) % n];
            if u < v {
                let a = pose.p + pose.q.rotate(verts[u]);
                let b = pose.p + pose.q.rotate(verts[v]);
                DebugDraw3d::line(f, a, b, color);
            }
        }
    }
}

pub fn softbody_cloth(f: &mut Frame) -> Result {
    let mut w = World3d::new();
    block(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(0.0, -0.25, 0.0)),
        Vec3::new(10.0, 0.25, 6.0),
    )?;
    let crate_half = Vec3::new(0.45, 0.28, 0.45);
    let crate_body = block(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::new(1.55, 0.28, 0.0)),
        crate_half,
    )?;

    let (nx, ny) = (10usize, 8usize);
    let cloth_asset = SoftBodyAsset3d::cloth_grid(nx, ny, 0.24, 0.028, 1e-5, 0.012)?
        .with_generated_lra(LraDistanceMode::Geodesic, 1.05)?;
    let mut cloth = SoftBodyController3d::register(
        &mut w,
        1,
        cloth_asset,
        BodyPose3d::new(Vec3::new(-2.65, 2.55, -0.25), Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 4,
            iterations: 2,
            damping: 0.75,
            aerodynamic_drag: 1.35,
            aerodynamic_lift: 0.55,
            ..Default::default()
        },
    )?;

    let (cx, cy, cz) = (3usize, 3usize, 3usize);
    let cube_asset = SoftBodyAsset3d::tetrahedral_box(cx, cy, cz, 0.30, 0.075, 2.5e-5, 5e-5)?;
    let mut cube = SoftBodyController3d::register(
        &mut w,
        2,
        cube_asset,
        BodyPose3d::new(
            Vec3::new(0.85, 2.25, -0.35),
            Quat::from_axis_angle(Vec3::Z, 0.22),
        ),
        SoftBodyConfig3d {
            substeps: 4,
            iterations: 2,
            damping: 0.28,
            restitution: 0.55,
            friction: 0.45,
            ..Default::default()
        },
    )?;

    // Precompute clean exterior grid edges for the 3x3x3 tetrahedral cube.
    let (sx, sy, sz) = (cx + 1, cy + 1, cz + 1);
    let idx3 = |x: usize, y: usize, z: usize| x + y * sx + z * sx * sy;
    let is_surface =
        |x: usize, y: usize, z: usize| x == 0 || x == cx || y == 0 || y == cy || z == 0 || z == cz;
    let mut cube_edges = Vec::new();
    for z in 0..sz {
        for y in 0..sy {
            for x in 0..sx {
                if !is_surface(x, y, z) {
                    continue;
                }
                let u = idx3(x, y, z);
                if x + 1 < sx && is_surface(x + 1, y, z) {
                    cube_edges.push((u, idx3(x + 1, y, z)));
                }
                if y + 1 < sy && is_surface(x, y + 1, z) {
                    cube_edges.push((u, idx3(x, y + 1, z)));
                }
                if z + 1 < sz && is_surface(x, y, z + 1) {
                    cube_edges.push((u, idx3(x, y, z + 1)));
                }
            }
        }
    }

    for tick in 0..210usize {
        let phase = (tick as f32) * std::f32::consts::TAU / 105.0;
        let (s, c) = foundation::math::sin_cos(phase);
        cloth.set_wind(Vec3::new(1.1 + 0.6 * c, 0.25 * s, 2.4 + 1.3 * s))?;
        if tick % 3 == 0 {
            f.begin(tick, w.body_count() + 2, "XPBD CLOTH  +  TET VOLUME");
            if let Some(p) = w.body_transform(crate_body) {
                draw_box_wireframe(f, p, crate_half, INK_GREY);
            }
            let cpos = cloth.particle_positions();
            for y in 0..ny {
                for x in 0..nx {
                    let i = y * nx + x;
                    if x + 1 < nx {
                        DebugDraw3d::line(f, cpos[i], cpos[i + 1], INK_CYAN);
                    }
                    if y + 1 < ny {
                        DebugDraw3d::line(f, cpos[i], cpos[i + nx], INK_MINT);
                    }
                }
            }
            for &p in &cpos[..nx] {
                DebugDraw3d::point(f, p, 3.0, INK_GOLD);
            }
            let vpos = cube.particle_positions();
            for &(u, v) in &cube_edges {
                DebugDraw3d::line(f, vpos[u], vpos[v], INK_GOLD);
            }
        }
        cloth.prepare_step(&mut w, DT, &InlineScheduler)?;
        cube.prepare_step(&mut w, DT, &InlineScheduler)?;
        w.step(DT)?;
    }
    Ok(())
}

pub fn buoyancy_raft(f: &mut Frame) -> Result {
    let mut w = World3d::new();
    block(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(0.0, -3.2, 0.0)),
        Vec3::new(12.0, 0.2, 8.0),
    )?;
    let mut water = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.0)?;
    water.linear_drag = 1.9;
    water.angular_drag = 2.4;

    let deck_half = Vec3::new(1.30, 0.14, 0.72);
    let pontoon_half = Vec3::new(0.42, 0.22, 0.30);
    let pontoon_offsets = [
        Vec3::new(-1.02, -0.18, -0.54),
        Vec3::new(1.02, -0.18, -0.54),
        Vec3::new(-1.02, -0.18, 0.54),
        Vec3::new(1.02, -0.18, 0.54),
    ];
    let mut compound = MutableCompoundShape3d::new();
    compound.add_child(
        Shape3d::Box(Box3d::try_new(deck_half)?),
        Transform3::IDENTITY,
        420.0,
    )?;
    let mut pontoon_ids = Vec::new();
    for &off in &pontoon_offsets {
        pontoon_ids.push(compound.add_child(
            Shape3d::Box(Box3d::try_new(pontoon_half)?),
            Transform3 {
                p: off,
                q: Quat::IDENTITY,
            },
            220.0,
        )?);
    }

    let mut raft_desc = BodyDesc3d::dynamic_at(Vec3::new(-0.15, 0.72, 0.0));
    raft_desc.rotation = Quat::from_axis_angle(Vec3::Z, 0.14);
    let raft = w.create_body(raft_desc)?;
    let raft_handle = w.attach_mutable_compound(raft, &compound)?;

    let crate_half = Vec3::splat(0.32);
    let cargo = w.create_body(BodyDesc3d::dynamic_at(Vec3::new(-0.2, 1.25, 0.0)))?;
    let mut cargo_shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(crate_half)?));
    cargo_shape.density = 500.0;
    w.attach_shape(cargo, cargo_shape)?;

    let side_half = Vec3::splat(0.36);
    let side_crate = w.create_body(BodyDesc3d::dynamic_at(Vec3::new(-2.85, 0.85, 0.25)))?;
    let mut side_shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(side_half)?));
    side_shape.density = 460.0;
    w.attach_shape(side_crate, side_shape)?;

    let buoy_ball = w.create_body(BodyDesc3d::dynamic_at(Vec3::new(2.75, 1.15, -0.2)))?;
    let mut ball_shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.42)?));
    ball_shape.density = 280.0;
    w.attach_shape(buoy_ball, ball_shape)?;

    let mut detached_debris: Option<BodyId> = None;
    let mut dyn_ids = Vec::new();

    for tick in 0..210usize {
        if tick == 96 {
            let pose = w.body_transform(raft).unwrap();
            let (v, ang) = w.body_velocity(raft).unwrap();
            w.remove_compound_child(raft_handle, pontoon_ids[3])?;
            let world_p = pose.p + pose.q.rotate(pontoon_offsets[3]);
            let mut d = BodyDesc3d::dynamic_at(world_p);
            d.rotation = pose.q;
            d.linear_velocity = v + Vec3::new(1.15, 0.55, 0.45);
            d.angular_velocity = ang + Vec3::new(0.4, 0.0, -1.2);
            let debris = w.create_body(d)?;
            let mut ds = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(pontoon_half)?));
            ds.density = 220.0;
            w.attach_shape(debris, ds)?;
            detached_debris = Some(debris);
        }

        let phase = (tick as f32) * std::f32::consts::TAU / 140.0;
        water.fluid_velocity = Vec3::new(0.18 * foundation::math::sin_cos(phase).0, 0.0, 0.0);

        if tick % 3 == 0 {
            let status = if tick < 96 {
                "HYDROSTATIC FLOAT"
            } else {
                "DETACH  +  REBALANCE"
            };
            f.begin(tick, w.body_count(), status);

            // Water surface grid at y = 0.
            for ix in -4..=4 {
                let x = ix as f32;
                let ink = if ix == -4 || ix == 4 {
                    INK_CYAN
                } else {
                    INK_EDGE
                };
                DebugDraw3d::line(f, Vec3::new(x, 0.0, -1.8), Vec3::new(x, 0.0, 1.8), ink);
            }
            for iz in -2..=2 {
                let z = iz as f32 * 0.9;
                let ink = if iz == -2 || iz == 2 {
                    INK_CYAN
                } else {
                    INK_EDGE
                };
                DebugDraw3d::line(f, Vec3::new(-4.0, 0.0, z), Vec3::new(4.0, 0.0, z), ink);
            }

            if let Some(rp) = w.body_transform(raft) {
                draw_box_wireframe(f, rp, deck_half, INK_WHITE);
                let live_count = if detached_debris.is_some() { 3 } else { 4 };
                for &off in &pontoon_offsets[..live_count] {
                    let sub_pose = BodyPose3d::new(rp.p + rp.q.rotate(off), rp.q);
                    draw_box_wireframe(f, sub_pose, pontoon_half, INK_CYAN);
                }
            }
            if let Some(p) = w.body_transform(cargo) {
                draw_box_wireframe(f, p, crate_half, INK_GOLD);
            }
            if let Some(p) = w.body_transform(side_crate) {
                draw_box_wireframe(f, p, side_half, INK_CYAN);
            }
            if let Some(p) = w.body_transform(buoy_ball) {
                draw_sphere_wireframe(f, p, 0.42, INK_GOLD);
            }
            if let Some(debris) = detached_debris
                && let Some(p) = w.body_transform(debris)
            {
                draw_box_wireframe(f, p, pontoon_half, INK_RED);
            }

            for id in [raft, cargo, side_crate, buoy_ball]
                .into_iter()
                .chain(detached_debris)
            {
                if let Ok(b) = w.query_buoyancy(id, &water)
                    && b.submerged_volume > 0.0
                {
                    let c = b.center_of_buoyancy;
                    DebugDraw3d::point(f, c, 3.0, INK_MINT);
                    DebugDraw3d::line(
                        f,
                        c,
                        c + Vec3::Y * (0.25 + 0.75 * b.submerged_fraction),
                        INK_MINT,
                    );
                }
            }
        }

        dyn_ids.clear();
        w.visit_bodies(|id, _| {
            if w.body_type(id) == Some(BodyType::Dynamic) {
                dyn_ids.push(id);
            }
        });
        for &id in &dyn_ids {
            w.apply_buoyancy_impulse(id, &water, DT)?;
        }
        w.step(DT)?;
    }
    Ok(())
}

pub fn breakable_bridge(f: &mut Frame) -> Result {
    let mut w = World3d::new();
    w.set_config(SolverConfig {
        substeps: 8,
        ..Default::default()
    })?;
    block(
        &mut w,
        BodyDesc3d::static_at(-Vec3::Y * 0.2),
        Vec3::new(9.0, 0.2, 2.0),
    )?;
    let angles = [-0.24_f32, -0.16, -0.08, 0.0, 0.08, 0.16, 0.24];
    let half_span: f32 = angles
        .iter()
        .map(|&a| foundation::math::sin_cos(a).1)
        .sum::<f32>()
        * 0.5;
    let pillar_y = 1.25;
    let anchor_y = 2.40;
    let pillar_half = Vec3::new(0.5, pillar_y, 0.85);
    let left = block(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(-half_span - 0.5, pillar_y, 0.0)),
        pillar_half,
    )?;
    let right = block(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(half_span + 0.5, pillar_y, 0.0)),
        pillar_half,
    )?;
    let hinge_rot = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2);
    let plank_half = Vec3::new(0.46, 0.08, 0.75);
    let mut planks = Vec::new();
    let mut prev = left;
    let mut cursor = Vec3::new(-half_span, anchor_y, 0.0);
    for (i, &angle) in angles.iter().enumerate() {
        let (s, c) = foundation::math::sin_cos(angle);
        let dir = Vec3::new(c, s, 0.0);
        let mut desc = BodyDesc3d::dynamic_at(cursor + dir * 0.5);
        desc.rotation = Quat::from_axis_angle(Vec3::Z, angle);
        desc.linear_damping = 0.35;
        desc.angular_damping = 1.3;
        let plank = w.create_body(desc)?;
        let mut shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(plank_half)?));
        shape.density = 1.6;
        w.attach_shape(plank, shape)?;
        let anchor_a = if i == 0 {
            Vec3::new(0.5, anchor_y - pillar_y, 0.0)
        } else {
            Vec3::new(0.5, 0.0, 0.0)
        };
        let mut joint = JointDesc3d::revolute(
            prev,
            plank,
            JointFrame3d {
                local_anchor_a: anchor_a,
                local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
                local_rot_a: hinge_rot,
                local_rot_b: hinge_rot,
            },
            None,
            None,
        );
        if i >= 2 && i <= 5 {
            joint = joint.with_break_force(if i == 3 || i == 4 { 185.0 } else { 290.0 });
        }
        w.create_joint(joint)?;
        planks.push(plank);
        prev = plank;
        cursor += dir;
    }
    w.create_joint(JointDesc3d::revolute(
        prev,
        right,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.5, 0.0, 0.0),
            local_anchor_b: Vec3::new(-0.5, anchor_y - pillar_y, 0.0),
            local_rot_a: hinge_rot,
            local_rot_b: hinge_rot,
        },
        None,
        None,
    ))?;

    let mut anvil_desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 3.85, 0.0));
    anvil_desc.gravity_scale = 0.0;
    let anvil = w.create_body(anvil_desc)?;
    let mut anvil_shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.52)?));
    anvil_shape.density = 28.0;
    w.attach_shape(anvil, anvil_shape)?;

    let mut fractures: Vec<(Vec3, usize)> = Vec::new();
    for tick in 0..210usize {
        if tick == 18 {
            w.set_body_gravity_scale(anvil, 1.0)?;
            w.set_body_linear_velocity(anvil, Vec3::new(0.0, -3.2, 0.0))?;
        }
        if tick % 3 == 0 {
            let status = if fractures.is_empty() {
                "BREAKABLE HINGES"
            } else {
                "FRACTURED  +  COLLAPSE"
            };
            f.begin(tick, w.body_count(), status);
            for p in [left, right] {
                if let Some(pose) = w.body_transform(p) {
                    draw_box_wireframe(f, pose, pillar_half, INK_GREY);
                }
            }
            for &pl in &planks {
                if let Some(pose) = w.body_transform(pl) {
                    draw_box_wireframe(f, pose, plank_half, INK_CYAN);
                }
            }
            if let Some(pose) = w.body_transform(anvil) {
                draw_sphere_wireframe(f, pose, 0.52, INK_GOLD);
            }
            w.debug_draw(
                DebugDrawFlags {
                    joints: true,
                    contacts: true,
                    ..Default::default()
                },
                f,
            );
            for &(pos, break_tick) in &fractures {
                let age = tick.saturating_sub(break_tick);
                if age <= 90 {
                    let s = 0.24 + 0.14 * (1.0 - age as f32 / 90.0);
                    DebugDraw3d::line(
                        f,
                        pos + Vec3::new(-s, -s, 0.0),
                        pos + Vec3::new(s, s, 0.0),
                        INK_RED,
                    );
                    DebugDraw3d::line(
                        f,
                        pos + Vec3::new(-s, s, 0.0),
                        pos + Vec3::new(s, -s, 0.0),
                        INK_RED,
                    );
                    DebugDraw3d::point(f, pos, 4.0, INK_CONTACT);
                }
            }
        }
        w.step(DT)?;
        for ev in w.broken_joints() {
            if let Some(pose) = w.body_transform(ev.body_a) {
                fractures.push((pose.p + pose.q.rotate(Vec3::X * 0.5), tick));
            }
        }
    }
    assert!(!fractures.is_empty());
    Ok(())
}

pub fn voxel_vhacd(f: &mut Frame) -> Result {
    fn append_box(verts: &mut Vec<Vec3>, tris: &mut Vec<[u32; 3]>, min: Vec3, max: Vec3) {
        let b = verts.len() as u32;
        verts.extend([
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(min.x, max.y, min.z),
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(max.x, max.y, max.z),
            Vec3::new(min.x, max.y, max.z),
        ]);
        for f in [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ] {
            tris.push([b + f[0], b + f[1], b + f[2]]);
        }
    }

    let (mut verts, mut tris) = (Vec::new(), Vec::new());
    append_box(
        &mut verts,
        &mut tris,
        Vec3::new(-1.55, 0.0, -0.42),
        Vec3::new(-0.82, 2.15, 0.42),
    );
    append_box(
        &mut verts,
        &mut tris,
        Vec3::new(0.82, 0.0, -0.42),
        Vec3::new(1.55, 2.15, 0.42),
    );
    append_box(
        &mut verts,
        &mut tris,
        Vec3::new(-1.55, 1.58, -0.42),
        Vec3::new(1.55, 2.25, 0.42),
    );
    let cooked = decompose_mesh(
        &verts,
        &tris,
        &VhacdParams {
            resolution: 32,
            max_convex_hulls: 8,
            enforce_fast_sat_tier: true,
            fill_mode: FillMode::FloodFill,
            ..Default::default()
        },
    )?;

    // Build stepped VoxelGrid3d corridor with exterior wireframe edges cached once.
    let (nx, ny, nz) = (10usize, 3usize, 10usize);
    let vs = Vec3::new(0.7, 0.42, 0.7);
    let origin = Vec3::new(-3.5, -0.42, -3.5);
    let mut materials = vec![0u16; nx * ny * nz];
    let mut occupied = vec![0u8; materials.len().div_ceil(8)];
    for z in 0..nz {
        for x in 0..nx {
            let max_y = if x == 0 || x == nx - 1 {
                2
            } else if x == 1 || x == nx - 2 {
                1
            } else {
                0
            };
            for y in 0..=max_y {
                let idx = (z * ny + y) * nx + x;
                occupied[idx / 8] |= 1 << (idx % 8);
                materials[idx] = (y + 1) as u16;
            }
        }
    }
    let grid = VoxelGrid3d::try_new(
        [nx as u32, ny as u32, nz as u32],
        vs,
        occupied,
        Some(materials),
    )?;
    let mut voxel_edges: Vec<(Vec3, Vec3, u32)> = Vec::new();
    grid.visit_triangles(|_, [a, b, c]| {
        for (p, q) in [(a, b), (b, c), (c, a)] {
            let d = q - p;
            let axis_aligned = (d.x > 0.0 && d.y == 0.0 && d.z == 0.0)
                || (d.y > 0.0 && d.x == 0.0 && d.z == 0.0)
                || (d.z > 0.0 && d.x == 0.0 && d.y == 0.0);
            if !axis_aligned || q.y == 0.0 {
                continue;
            }
            let ink = if q.y <= vs.y + 0.01 {
                INK_EDGE
            } else {
                INK_GREY
            };
            voxel_edges.push((origin + p, origin + q, ink));
        }
    });

    let mut w = World3d::new();
    let terrain = w.create_body(BodyDesc3d::static_at(origin))?;
    w.attach_shape(
        terrain,
        ShapeDesc3d::new(Shape3d::Voxels(std::sync::Arc::new(grid))),
    )?;

    let arch_compound = MutableCompoundShape3d::from_hulls_with_density(&cooked.hulls, 5.0)?;
    let arch = w.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.02, 0.0)))?;
    w.attach_mutable_compound(arch, &arch_compound)?;

    let mut ball_desc = BodyDesc3d::dynamic_at(Vec3::new(0.18, 0.42, -3.05));
    ball_desc.linear_velocity = Vec3::new(0.0, 0.0, 3.4);
    let ball = w.create_body(ball_desc)?;
    w.attach_shape(
        ball,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.36)?)),
    )?;

    let crate_half = Vec3::splat(0.26);
    let mut box_desc = BodyDesc3d::dynamic_at(Vec3::new(-0.32, 1.35, -3.15));
    box_desc.linear_velocity = Vec3::new(0.0, 0.0, 2.2);
    let crate_b = w.create_body(box_desc)?;
    let mut crate_shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(crate_half)?));
    crate_shape.friction = 0.25;
    w.attach_shape(crate_b, crate_shape)?;

    let hull_colors = [INK_CYAN, INK_MINT, INK_WHITE];
    for tick in 0..210usize {
        if tick % 3 == 0 {
            f.begin(tick, w.body_count(), "VHACD FAST-SAT  +  VOXELS");
            for &(a, b, ink) in &voxel_edges {
                DebugDraw3d::line(f, a, b, ink);
            }
            if let Some(ap) = w.body_transform(arch) {
                for (hi, hull) in cooked.hulls.iter().enumerate() {
                    draw_hull_wireframe(f, ap, hull, hull_colors[hi % hull_colors.len()]);
                }
            }
            if let Some(bp) = w.body_transform(ball) {
                draw_sphere_wireframe(f, bp, 0.38, INK_GOLD);
            }
            if let Some(cp) = w.body_transform(crate_b) {
                draw_box_wireframe(f, cp, crate_half, INK_GOLD);
            }
            w.debug_draw(
                DebugDrawFlags {
                    contacts: true,
                    ..Default::default()
                },
                f,
            );
        }
        w.step(DT)?;
    }
    assert!(w.body_transform(ball).unwrap().p.z > 1.5);
    Ok(())
}
