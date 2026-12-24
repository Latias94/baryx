use super::*;
use baryx_character::CharacterVirtual3d;
use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
use baryx_vehicle::*;

pub(super) fn crowd(scale: Scale) -> ExtensionRecord {
    let mut w = scene();
    let mut scenery = vec![floor(&mut w).0];
    for j in 0..4 {
        let h = 0.125 * (j + 1) as f32;
        scenery.push(
            add(
                &mut w,
                BodyDesc3d::static_at(Vec3::new(j as f32 + 0.5, h, 0.)),
                cube(Vec3::new(0.5, h, 45.)),
            )
            .0,
        );
    }
    let mut ramp = BodyDesc3d::static_at(Vec3::new(10., 0.6, 0.));
    ramp.rotation = Quat::from_axis_angle(Vec3::Z, 0.14);
    scenery.push(add(&mut w, ramp, cube(Vec3::new(4., 0.1, 45.))).0);
    let origin = Vec3::new(20., 0.5, 0.);
    let platform = add(
        &mut w,
        BodyDesc3d::kinematic_at(origin),
        cube(Vec3::new(2., 0.25, 45.)),
    )
    .0;
    scenery.push(platform);
    let stairs = &scenery[1..=4];
    let mut people: Vec<_> = (0..scale.size(16, 256))
        .map(|i| {
            let (x, y) = match i % 3 {
                0 => (-0.75, 0.82),
                1 => (10., 1.53),
                _ => (20., 1.57),
            };
            let start = Vec3::new(x, y, (i / 3) as f32 - 42.);
            (
                CharacterVirtual3d::new(Default::default(), start).unwrap(),
                start,
            )
        })
        .collect();
    let mut commands = CommandBuffer3d::default();
    let mut collector = ContactCollector3d::default();
    let mut hits = Vec::new();
    let mut m = Meter::default();
    let (mut penetration, mut drift, mut climb, mut slope) = (0., 0., 0., 0.);
    // Exercise stair sweeps before sampling so every controller retains its scratch.
    let mut step = |w: &mut World3d, people: &mut [(CharacterVirtual3d, Vec3)], i: usize| {
        if i == WARM {
            w.set_body_linear_velocity(platform, Vec3::X * 0.75)
                .unwrap();
        }
        commands.clear(w.step_index());
        let query = w.sync_queries().unwrap();
        for (j, (c, _)) in people.iter_mut().enumerate() {
            let velocity = if j % 3 == 2 { Vec3::ZERO } else { Vec3::X * 2. };
            c.set_relative_velocity(velocity).unwrap();
            let x = c.position().x;
            c.update(DT, -Vec3::Y * 9.81, &query, &mut commands)
                .unwrap();
            // Complete a blocked stride with the controller's swept stair trial.
            let remaining = velocity.x * DT - (c.position().x - x);
            if j % 3 == 0 && remaining > 0.0001 {
                c.walk_stairs(Vec3::X * remaining, &query).unwrap();
            }
            c.stick_to_floor(&query).unwrap();
        }
        w.apply_batch_ordered(std::slice::from_mut(&mut commands))
            .unwrap();
        w.step(DT).unwrap();
    };
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let initial: Vec<_> = people
        .iter()
        .map(|(c, _)| {
            let mut bytes = Vec::new();
            c.capture_state(&mut bytes);
            bytes
        })
        .collect();
    for i in 0..WARM + scale.frames() {
        step(&mut w, &mut people, i);
        m.check(w.events().quarantined.is_empty());
    }
    w.restore_snapshot(&snap).unwrap();
    drop(snap);
    for ((c, _), bytes) in people.iter_mut().zip(initial) {
        c.restore_state(&bytes).unwrap();
    }
    for i in 0..WARM + scale.frames() {
        m.frame(&mut w, i, |w| step(w, &mut people, i));
        m.check(scenery.iter().all(|&id| finite(&w, id)));
        let travel = pos(&w, platform) - origin;
        let query = w.sync_queries().unwrap();
        let mut rise = f32::INFINITY;
        let mut ramp_rise = f32::INFINITY;
        for (j, (c, start)) in people.iter().enumerate() {
            let p = c.position();
            m.check(p.is_finite() && c.linear_velocity().is_finite() && c.rotation().is_finite());
            query
                .collide_shape_with_collector(
                    c.shape(),
                    BodyPose3d::new(p, c.rotation()),
                    0.,
                    QueryFilter3d::ALL,
                    &mut collector,
                    &mut hits,
                )
                .unwrap();
            for hit in &hits {
                m.check(hit.separation.is_finite());
                penetration = max_f32(penetration, -hit.separation);
            }
            match j % 3 {
                0 => {
                    let height =
                        if c.ground_body().is_some_and(|id| stairs.contains(&id)) && p.x > 1. {
                            p.y - start.y
                        } else {
                            0.
                        };
                    rise = min_f32(rise, height);
                }
                1 => ramp_rise = min_f32(ramp_rise, p.y - start.y),
                _ if i >= WARM => {
                    m.check(c.ground_body() == Some(platform));
                    drift = max_f32(drift, (p - *start - travel).length());
                }
                _ => {}
            }
        }
        climb = max_f32(climb, rise);
        slope = max_f32(slope, ramp_rise);
    }
    let travel = (pos(&w, platform) - origin).length();
    m.finish(
        "E1",
        climb > 0.45 && slope > 0.15 && penetration < 0.01 && travel > 0.5 && drift < 0.025,
        vec![
            ("climb_m", climb.into()),
            ("ramp_m", slope.into()),
            ("penetration_m", penetration.into()),
            ("drift_m", drift.into()),
            ("travel_m", travel.into()),
            ("characters", people.len() as f64),
        ],
    )
}

fn car() -> VehicleDesc3d {
    let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)].map(|(x, z)| {
        let mut wheel = WheelDesc3d::new(Vec3::new(x, 0., z));
        wheel.steer = z > 0.;
        wheel
    });
    let mut d = VehicleDesc3d::new(wheels.into());
    d.steering = SteeringSettings::Ackermann {
        max_angle: 0.55,
        wheelbase: 2.5,
    };
    d.differentials.push(DifferentialDesc {
        left: 2,
        right: 3,
        kind: DifferentialKind::Open,
        torque_share: 1.,
    });
    d
}

pub(super) fn fleet(scale: Scale) -> ExtensionRecord {
    let mut w = scene();
    let heights = (0..40)
        .flat_map(|z| [[0., 0.03, 0.06, 0.03][z % 4]; 52])
        .collect();
    let road = HeightField3d::try_new(40, 52, Vec3::new(2., 1., 1.), heights, None, None).unwrap();
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(-4., 0., -5.)),
        ShapeDesc3d::new(Shape3d::HeightField(road.into())),
    );
    let mut vehicles = Vec::new();
    let mut chassis = Vec::new();
    for i in 0..scale.size(2, 8) {
        let mut spawn = |lane: usize, h: Vec3, kg: f32| {
            let mut hull = cube(h);
            hull.density = kg / (8. * h.x * h.y * h.z);
            let mass = hull.shape.mass_properties(hull.density);
            let mut desc = BodyDesc3d::dynamic_at(Vec3::new((3 * i + lane) as f32 * 4., 0.85, 0.));
            desc.linear_velocity = Vec3::ZERO;
            let id = add(&mut w, desc, hull).0;
            chassis.push((id, mass));
            id
        };
        let a = spawn(0, Vec3::new(0.8, 0.2, 1.45), 1200.);
        let b = spawn(1, Vec3::new(0.23, 0.31, 0.85), 280.);
        let c = spawn(2, Vec3::new(1., 0.25, 1.5), 2000.);
        let key = 3 * i as u32 + 1;
        vehicles.push((
            VehicleController3d::register(&mut w, key, a, car()).unwrap(),
            MotorcycleController3d::register(&mut w, key + 1, b, Default::default()).unwrap(),
            TrackedVehicleController3d::register(&mut w, key + 2, c, Default::default()).unwrap(),
        ));
    }
    let mut m = Meter::default();
    let (mut upright, mut peak, mut slip, mut ke) = (1., 0., 0., 0.);
    let mut loaded = vec![false; chassis.len()];
    for i in 0..WARM + scale.frames() {
        m.frame(&mut w, i, |w| {
            for (a, b, c) in &mut vehicles {
                a.prepare_step(
                    w,
                    DT,
                    VehicleInput {
                        throttle: 0.45,
                        steer: 0.025,
                        gear: Some(Gear::Forward(1)),
                        ..Default::default()
                    },
                )
                .unwrap();
                b.prepare_step(
                    w,
                    DT,
                    MotorcycleInput3d {
                        throttle: 0.35,
                        ..Default::default()
                    },
                )
                .unwrap();
                c.prepare_step(w, DT, TrackedVehicleInput3d::from_throttle_steer(0.4, 0.))
                    .unwrap();
            }
            w.step(DT).unwrap();
        });
        for &(id, mass) in &chassis {
            m.check(finite(&w, id));
            upright = min_f32(upright, w.body_transform(id).unwrap().q.rotate(Vec3::Y).y);
            let e = energy(&w, id, mass, Vec3::ZERO);
            m.check(e.is_finite());
            ke = max_f32(ke, e);
        }
        for (j, (a, b, c)) in vehicles.iter().enumerate() {
            let mut observe = |lane: usize, s: WheelState3d| {
                m.check(
                    s.suspension_force.is_finite()
                        && s.suspension_force >= 0.
                        && s.longitudinal_slip.is_finite()
                        && s.lateral_slip.is_finite()
                        && s.angular_velocity.is_finite(),
                );
                loaded[j * 3 + lane] |= i >= WARM && s.grounded && s.suspension_force > 0.;
                peak = max_f32(peak, s.suspension_force);
                slip = max_f32(slip, s.longitudinal_slip.abs());
            };
            for k in 0..4 {
                observe(0, a.wheel_state(k).unwrap());
            }
            for k in 0..2 {
                observe(1, b.wheel_state(k).unwrap());
            }
            for k in 0..2 * c.descriptor().roadwheels_per_side {
                observe(2, c.wheel_state(k).unwrap());
            }
        }
    }
    let progress = chassis
        .iter()
        .map(|&(id, _)| pos(&w, id).z)
        .fold(f32::INFINITY, min_f32);
    let speed = chassis
        .iter()
        .map(|&(id, _)| w.body_velocity(id).unwrap().0.z)
        .fold(f32::INFINITY, min_f32);
    m.finish(
        "E2",
        loaded.iter().all(|v| *v)
            && progress > 0.5
            && speed > 0.5
            && upright > 0.8
            && slip < 2.
            && peak < 80000.
            && ke < 250000.,
        vec![
            ("max_load_n", peak.into()),
            ("min_up", upright.into()),
            ("max_slip", slip.into()),
            ("max_j", ke.into()),
            ("min_travel_m", progress.into()),
            ("min_forward_m_s", speed.into()),
            ("vehicles", chassis.len() as f64),
        ],
    )
}

pub(super) fn ragdolls(scale: Scale) -> ExtensionRecord {
    let mut w = scene();
    let mut config = *w.config();
    config.substeps = 8;
    w.set_config(config).unwrap();
    floor(&mut w);
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let n = scale.size(6, 24);
    let origin = BodyPose3d::new(Vec3::Y * 1.28, Quat::from_axis_angle(Vec3::X, 0.22));
    let mut pool = RagdollPool3d::new(&mut w, asset.clone(), n, origin).unwrap();
    let mut poses = vec![origin; asset.bones().len()];
    // The preset's left elbow hinges about parent-local X.
    const ELBOW: usize = 5;
    const GOAL: f32 = -0.85;
    let upper_arm = asset.bones()[ELBOW].parent.unwrap();
    let mut target: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    target[ELBOW].q = Quat::from_axis_angle(Vec3::X, GOAL);
    for j in 0..n {
        let p = origin.p + Vec3::new((j % 6) as f32 * 3., 0., (j / 6) as f32 * 4.);
        asset
            .write_bind_poses(BodyPose3d::new(p, origin.q), &mut poses)
            .unwrap();
        let mode = if j < n / 2 {
            RagdollMode::Dynamic
        } else {
            RagdollMode::ActiveDrive {
                stiffness: 60.,
                damping: 5.,
                max_torque: 80.,
            }
        };
        let slot = pool.spawn(&mut w, mode, &poses, &poses, DT).unwrap();
        if j >= n / 2 {
            pool.set_active_target(slot, &target).unwrap();
        }
    }
    let mut m = Meter::default();
    // Warm the pool through impact, drive impulses and contact churn, then
    // restore the same airborne poses and targets for the timed fall.
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    for _ in 0..WARM + scale.frames() {
        pool.step(&mut w, DT).unwrap();
        m.check(w.events().quarantined.is_empty());
    }
    w.restore_snapshot(&snap).unwrap();
    drop(snap);
    let mut error = 0.;
    let mut drops = vec![0.; n];
    let mut active_error = 0.;
    let mut passive_error = f32::INFINITY;
    for i in 0..WARM + scale.frames() {
        m.frame(&mut w, i, |w| pool.step(w, DT).unwrap());
        for (j, drop) in drops.iter_mut().enumerate() {
            let instance = pool.instance(j).unwrap();
            instance.read_precise_world_poses(&w, &mut poses).unwrap();
            *drop = max_f32(*drop, origin.p.y - poses[0].p.y);
            // Compare every elbow at the same airborne tick, before impact can bend it.
            if i + 1 == 15 {
                let local = poses[upper_arm].q.inv_mul(poses[ELBOW].q);
                let delta = (local.twist_angle(Vec3::X) - GOAL).abs();
                m.check(delta.is_finite());
                if j < n / 2 {
                    passive_error = min_f32(passive_error, delta);
                } else {
                    active_error = max_f32(active_error, delta);
                }
            }
            for (k, bone) in asset.bones().iter().enumerate() {
                let child = poses[k];
                m.check(
                    finite(&w, instance.body_ids()[k]) && (child.q.dot(child.q) - 1.).abs() < 0.001,
                );
                if let (Some(parent), Some(joint)) = (bone.parent, bone.joint) {
                    let a = poses[parent];
                    let pa = a.p + a.q.rotate(joint.parent_frame.p);
                    let pb = child.p + child.q.rotate(joint.child_frame.p);
                    error = max_f32(error, (pa - pb).length());
                }
            }
        }
    }
    let drop = drops.into_iter().fold(f32::INFINITY, min_f32);
    m.finish(
        "E3",
        error < 0.05 && drop > 0.3 && active_error < 0.2 && passive_error > 0.6,
        vec![
            ("anchor_m", error.into()),
            ("drop_m", drop.into()),
            ("max_active_error_rad", active_error.into()),
            ("min_passive_error_rad", passive_error.into()),
            ("ragdolls", n as f64),
        ],
    )
}
