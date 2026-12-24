use super::*;

pub(super) fn buoyancy(scale: Scale) -> ExtensionRecord {
    let mut w = scene();
    let mut cfg = *w.config();
    cfg.substeps = 1;
    w.set_config(cfg).unwrap();
    let mut water = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.).unwrap();
    water.fluid_velocity = Vec3::new(0.25, 0., 0.05);
    // Split drag from hydrostatic work to audit the actual change in kinetic
    // energy in the fluid frame before any positive lift impulse is applied.
    let drag = BuoyancySurface3d {
        linear_drag: 5.,
        angular_drag: 5.,
        buoyancy_scale: 0.,
        ..water
    };
    let mut bodies = Vec::new();
    for j in 0..scale.size(12, 64) {
        let mut shape = match j % 5 {
            0 => cube(Vec3::new(0.45, 0.25, 0.45)),
            1 => sphere(0.35),
            2 => ShapeDesc3d::new(Shape3d::Capsule(
                Capsule3d::try_from_segment(-Vec3::X * 0.2, Vec3::X * 0.2, 0.25).unwrap(),
            )),
            3 => ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.2, 0.43).unwrap())),
            _ => ShapeDesc3d::new(Shape3d::TaperedCapsule(
                TaperedCapsule3d::try_vertical(0.15, 0.25, 0.19).unwrap(),
            )),
        };
        shape.density = 450. + 50. * (j % 3) as f32;
        let mass = shape.shape.mass_properties(shape.density);
        let desc =
            BodyDesc3d::dynamic_at(Vec3::new((j % 8) as f32 * 2., 0.16, (j / 8) as f32 * 2.));
        let id = add(&mut w, desc, shape).0;
        bodies.push((id, mass));
    }
    let mut m = Meter::default();
    let (mut initial, mut tail, mut peak, mut gain, mut loss) = (0., 0., 0., 0., 0.);
    let frames = scale.size(240, 360);
    let mut samples = vec![BuoyancyResult3d::default(); bodies.len()];
    let mut work = vec![0.; bodies.len()];
    for i in 0..frames {
        m.frame(&mut w, i, |w| {
            for ((&(id, mass), r), delta) in bodies.iter().zip(&mut samples).zip(&mut work) {
                let before = energy(w, id, mass, water.fluid_velocity);
                w.apply_buoyancy_impulse(id, &drag, DT).unwrap();
                *delta = energy(w, id, mass, water.fluid_velocity) - before;
                *r = w.apply_buoyancy_impulse(id, &water, DT).unwrap();
            }
            w.step(DT).unwrap();
        });
        for ((&(id, mass), r), &delta) in bodies.iter().zip(&samples).zip(&work) {
            let target = f64::from(mass.mass) / (r.total_volume * f64::from(water.fluid_density));
            let error = (f64::from(r.submerged_fraction) - target).abs();
            let ke = energy(&w, id, mass, Vec3::ZERO);
            m.check(
                finite(&w, id)
                    && ke.is_finite()
                    && delta.is_finite()
                    && error.is_finite()
                    && r.center_of_buoyancy.is_finite()
                    && r.center_of_buoyancy.y <= 0.001
                    && (0.0..=1.0).contains(&r.submerged_fraction),
            );
            if i == 0 {
                initial = max_f64(initial, error);
            }
            if i >= frames - 24 {
                tail = max_f64(tail, error);
            }
            peak = max_f32(peak, ke);
            gain = max_f32(gain, delta);
            loss -= delta;
        }
    }
    m.finish(
        "E7",
        tail < 0.02 && tail < initial * 0.1 && peak < 250. && gain == 0. && loss > 0.,
        vec![
            ("draft_error", tail),
            ("initial_error", initial),
            ("max_j", peak.into()),
            ("drag_gain_j", gain.into()),
            ("dissipated_j", loss.into()),
            ("bodies", bodies.len() as f64),
        ],
    )
}

pub(super) fn bridge(scale: Scale) -> ExtensionRecord {
    let mut w = scene();
    floor(&mut w);
    let spans = scale.size(2, 6);
    let mut planks = Vec::new();
    let mut deck_shapes = Vec::new();
    let mut block_shapes = Vec::new();
    let mut blocks = Vec::new();
    let threshold = 2400.;
    // Consecutive spans share a pier. Hinge axes run across the deck (+X).
    let pier = |z| BodyDesc3d::static_at(Vec3::new(0., 3., z));
    let mut prev = w.create_body(pier(-0.5)).unwrap();
    for span in 0..spans {
        let z = span as f32 * 3.;
        for k in 0..4 {
            let next = if k == 3 {
                w.create_body(pier(z + 2.5)).unwrap()
            } else {
                let mut plank = cube(Vec3::new(0.8, 0.08, 0.49));
                plank.density = 20.;
                let (id, shape) = add(
                    &mut w,
                    BodyDesc3d::dynamic_at(Vec3::new(0., 3., z + k as f32)),
                    plank,
                );
                deck_shapes.push(shape);
                planks.push(id);
                id
            };
            let frame = JointFrame3d {
                local_anchor_a: if k == 0 { Vec3::ZERO } else { Vec3::Z * 0.5 },
                local_anchor_b: if k == 3 { Vec3::ZERO } else { -Vec3::Z * 0.5 },
                ..Default::default()
            };
            let mut joint = JointDesc3d::revolute(prev, next, frame, Some((-0.15, 0.15)), None)
                .with_break_force(threshold);
            joint.extra_solver_iterations = 3;
            w.create_joint(joint).unwrap();
            prev = next;
        }
        let mut block = cube(Vec3::splat(0.36));
        block.density = 500.;
        let drop = BodyDesc3d::dynamic_at(Vec3::new(0., 4.1 + span as f32 * 0.28, z + 1.));
        let (body, shape) = add(&mut w, drop, block);
        blocks.push(body);
        block_shapes.push(shape);
    }
    let mut m = Meter::default();

    let mut snap = World3dSnapshot::default();
    let mut history = Vec::new();
    let mut first = None;
    let mut impacts = vec![None; spans];
    let mut breaks = 0;
    let mut ticks = 0;
    for i in 0..WARM + scale.frames() {
        if i == WARM {
            w.capture_snapshot(&mut snap);
        }
        w.step(DT).unwrap();
        m.check(w.events().quarantined.is_empty());
        m.check(planks.iter().chain(&blocks).all(|&id| finite(&w, id)));
        // Speculative contact can carry load before a Begin event is emitted.
        // Require an actual compressive impulse on the corresponding span.
        for (span, &block) in block_shapes.iter().enumerate() {
            if deck_shapes[3 * span..3 * span + 3].iter().any(|&deck| {
                w.contact_impulse(deck, block, 0)
                    .is_some_and(|hit| hit.load > 0.)
            }) {
                impacts[span].get_or_insert(w.step_index());
            }
        }
        let events = w.broken_joints();
        if !events.is_empty() {
            first.get_or_insert(w.step_index());
            ticks += 1;
            breaks += events.len();
            m.check(
                impacts.iter().any(Option::is_some)
                    && i >= WARM
                    && events.windows(2).all(|p| p[0].joint_id < p[1].joint_id),
            );
            for event in events {
                let plank = planks
                    .iter()
                    .position(|&id| id == event.body_a || id == event.body_b)
                    .unwrap();
                m.check(impacts[plank / 3].is_some());
            }
            m.check(
                events
                    .iter()
                    .all(|e| e.force.is_finite() && e.force > threshold && e.torque.is_finite()),
            );
        }
        if i >= WARM {
            history.push((digest(&w), events.to_vec()));
        }
    }
    let collapsed = planks.iter().filter(|&&id| pos(&w, id).y < 2.).count();
    w.restore_snapshot(&snap).unwrap();
    // Prime restored contact and joint scratch through a complete collapse.
    for (expected, _) in &history {
        w.step(DT).unwrap();
        m.check(digest(&w) == *expected);
    }
    w.restore_snapshot(&snap).unwrap();
    // Keep the pre-break snapshot live so the world can recycle its detached ID directory.
    let mut repeat = None;
    for (i, (expected, events)) in history.into_iter().enumerate() {
        m.frame(&mut w, i + WARM, |w| w.step(DT).unwrap());
        if !w.broken_joints().is_empty() {
            repeat.get_or_insert(w.step_index());
        }
        m.check(digest(&w) == expected && w.broken_joints() == events);
    }
    m.finish(
        "E8",
        impacts.iter().all(Option::is_some)
            && first.is_some()
            && first == repeat
            && ticks >= 2
            && breaks >= spans
            && collapsed >= spans,
        vec![
            ("first_tick", first.unwrap_or_default() as f64),
            (
                "impact_tick",
                impacts.iter().flatten().min().copied().unwrap_or_default() as f64,
            ),
            ("replay_tick", repeat.unwrap_or_default() as f64),
            ("breaks", breaks as f64),
            ("break_ticks", ticks as f64),
            ("collapsed", collapsed as f64),
            ("planks", planks.len() as f64),
        ],
    )
}
