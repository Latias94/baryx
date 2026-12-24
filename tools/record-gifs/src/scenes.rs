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
