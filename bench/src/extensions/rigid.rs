use super::*;
use baryx::d2;
use baryx::foundation::math::{abs_f32, sqrt_f32};
use std::f32::consts::PI;
use std::sync::Arc;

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

struct RingTickTracker<const N: usize> {
    ticks: [u64; N],
    len: usize,
}

impl<const N: usize> RingTickTracker<N> {
    fn new() -> Self {
        Self {
            ticks: [0; N],
            len: 0,
        }
    }

    fn push(&mut self, tick: u64) {
        if self.len == N {
            self.ticks.copy_within(1..N, 0);
            self.ticks[N - 1] = tick;
        } else {
            self.ticks[self.len] = tick;
            self.len += 1;
        }
    }

    fn truncate_after(&mut self, tick: u64) {
        let mut write = 0;
        for read in 0..self.len {
            if self.ticks[read] <= tick {
                self.ticks[write] = self.ticks[read];
                write += 1;
            }
        }
        self.len = write;
    }

    fn as_slice(&self) -> &[u64] {
        &self.ticks[..self.len]
    }
}

fn count_live_distinct_snapshots<const N: usize>(
    ring: &RollbackRing<World3dSnapshot>,
    tracker: &RingTickTracker<N>,
    extra: [&World3dSnapshot; 4],
    probe_body: BodyId,
) -> usize {
    let mut ticks = [0u64; 40];
    let mut count = 0usize;
    for &t in tracker.as_slice() {
        if let Some(snap) = ring.find_step(t)
            && snap.step_index() == t
            && snap.body_transform(probe_body).is_some()
        {
            ticks[count] = t;
            count += 1;
        }
    }
    for snap in extra {
        if snap.body_transform(probe_body).is_some() {
            ticks[count] = snap.step_index();
            count += 1;
        }
    }
    ticks[..count].sort_unstable();
    let mut distinct = 0usize;
    for i in 0..count {
        if i == 0 || ticks[i] != ticks[i - 1] {
            distinct += 1;
        }
    }
    distinct
}

pub(super) fn deep_rollback(scale: Scale) -> ExtensionRecord {
    const RING_SLOTS: usize = 32;
    const LIVE_SLOTS: usize = RING_SLOTS + 4;
    let mut w = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            sleep_time_threshold: DT * 6.0,
            ..Default::default()
        },
    )
    .unwrap();
    w.reserve_rollback_capacity(16, 16, 64, LIVE_SLOTS).unwrap();

    floor(&mut w);
    let mut bodies = [BodyId::NULL; 4];
    for (i, slot) in bodies.iter_mut().enumerate() {
        *slot = add(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::new((i as f32 - 1.5) * 2.5, 0.5, 0.0)),
            cube(Vec3::splat(0.5)),
        )
        .0;
    }
    let probe_body = bodies[0];

    let drive_frame = |w: &mut World3d, frame: u64, cap_errs: &mut usize| -> bool {
        let target = bodies[(frame as usize) % bodies.len()];
        let locks = if (frame / 4).is_multiple_of(2) {
            LockedAxes3d::LOCK_ANG_Y
        } else {
            LockedAxes3d::NONE
        };
        if let Err(e) = w.set_body_locked_axes(target, locks) {
            if e == PhysicsError::CapacityExceeded {
                *cap_errs += 1;
            }
            return false;
        }
        let ok = if frame.is_multiple_of(4) {
            w.wake_body(target).is_ok()
                && w.apply_impulse(target, Vec3::new(0.0, 0.05, 0.0)).is_ok()
        } else if frame % 4 == 2 {
            w.set_body_sleeping(target, true).is_ok()
        } else {
            true
        };
        if !ok {
            return false;
        }
        match w.step(DT) {
            Ok(()) => w.events().quarantined.is_empty(),
            Err(PhysicsError::CapacityExceeded) => {
                *cap_errs += 1;
                false
            }
            Err(_) => false,
        }
    };

    // 32-slot rollback ring + 2 rescue slots + 2 replay slots = 36 distinct live snapshots.
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(RING_SLOTS).unwrap();
    let mut ring_tracker = RingTickTracker::<RING_SLOTS>::new();
    let mut rescue_a = World3dSnapshot::default();
    let mut rescue_b = World3dSnapshot::default();
    let mut replay_a = World3dSnapshot::default();
    let mut replay_b = World3dSnapshot::default();

    let mut capacity_errors = 0usize;
    let mut warmup_sleep_events = 0usize;
    let mut warmup_wake_events = 0usize;
    let mut measured_sleep_events = 0usize;
    let mut measured_wake_events = 0usize;
    let mut max_live_during_write = 0usize;
    let mut frame = 0u64;
    let mut m = Meter::default();

    // Fill all 36 snapshot slots with 36 strictly distinct ticks (1..=36).
    for step_idx in 0..LIVE_SLOTS {
        m.check(drive_frame(&mut w, frame, &mut capacity_errors));
        for mv in w.moved_bodies() {
            warmup_sleep_events += usize::from(mv.went_to_sleep);
            warmup_wake_events += usize::from(mv.woke_up);
        }
        frame += 1;
        match step_idx {
            0 => w.capture_snapshot(&mut rescue_a),
            1 => w.capture_snapshot(&mut replay_a),
            2 => w.capture_snapshot(&mut replay_b),
            3 => w.capture_snapshot(&mut rescue_b),
            _ => {
                let slot = ring.next_capture_slot();
                w.capture_snapshot(slot);
                ring_tracker.push(w.step_index());
            }
        }
    }

    // Warm CoW pages, sleeping slabs, and recycling paths while keeping 36 distinct ticks live
    // before every CoW mutation + step(), and only recycling a slot afterwards.
    for warm_idx in 0..96usize {
        let live_now = count_live_distinct_snapshots(
            &ring,
            &ring_tracker,
            [&rescue_a, &rescue_b, &replay_a, &replay_b],
            probe_body,
        );
        m.check(live_now == LIVE_SLOTS);
        m.check(drive_frame(&mut w, frame, &mut capacity_errors));
        for mv in w.moved_bodies() {
            warmup_sleep_events += usize::from(mv.went_to_sleep);
            warmup_wake_events += usize::from(mv.woke_up);
        }
        frame += 1;
        match warm_idx % 16 {
            0 => {
                w.recycle_snapshot(&mut rescue_a);
                w.capture_snapshot(&mut rescue_a);
            }
            4 => {
                w.recycle_snapshot(&mut replay_a);
                w.capture_snapshot(&mut replay_a);
            }
            8 => {
                w.recycle_snapshot(&mut replay_b);
                w.capture_snapshot(&mut replay_b);
            }
            12 => {
                w.recycle_snapshot(&mut rescue_b);
                w.capture_snapshot(&mut rescue_b);
            }
            _ => {
                let slot = ring.next_capture_slot_with(|evicted| w.recycle_snapshot(evicted));
                w.capture_snapshot(slot);
                ring_tracker.push(w.step_index());
            }
        }
    }

    // Preallocate per-tick digest buffer outside the timed window.
    let window = scale.size(20, 32);
    let mut expected_digests = vec![[0u8; 32]; window];

    let mut run_cycle = |w: &mut World3d,
                         frame: &mut u64,
                         timed: bool,
                         m: &mut Meter,
                         expected_digests: &mut [[u8; 32]]|
     -> usize {
        let mut execute_cycle = |w: &mut World3d| -> (bool, usize) {
            let mut cycle_ok = true;
            let mut cycle_mismatches = 0usize;

            // Rotate rescue/replay slots on distinct ticks so all 4 named slots are exercised
            // inside the measured window while retaining 36 distinct ticks during every write.
            for slot_kind in 0..4usize {
                let live_now = count_live_distinct_snapshots(
                    &ring,
                    &ring_tracker,
                    [&rescue_a, &rescue_b, &replay_a, &replay_b],
                    probe_body,
                );
                if timed {
                    max_live_during_write = max_live_during_write.max(live_now);
                }
                cycle_ok &= live_now == LIVE_SLOTS;
                cycle_ok &= drive_frame(w, *frame, &mut capacity_errors);
                for mv in w.moved_bodies() {
                    if timed {
                        measured_sleep_events += usize::from(mv.went_to_sleep);
                        measured_wake_events += usize::from(mv.woke_up);
                    } else {
                        warmup_sleep_events += usize::from(mv.went_to_sleep);
                        warmup_wake_events += usize::from(mv.woke_up);
                    }
                }
                *frame += 1;
                match slot_kind {
                    0 => {
                        w.recycle_snapshot(&mut rescue_a);
                        w.capture_snapshot(&mut rescue_a);
                    }
                    1 => {
                        w.recycle_snapshot(&mut replay_a);
                        w.capture_snapshot(&mut replay_a);
                    }
                    2 => {
                        w.recycle_snapshot(&mut replay_b);
                        w.capture_snapshot(&mut replay_b);
                    }
                    _ => {
                        w.recycle_snapshot(&mut rescue_b);
                        w.capture_snapshot(&mut rescue_b);
                    }
                }
            }

            let anchor_tick = w.step_index();
            let start_frame = *frame;

            // Forward reference pass: retain 36 distinct snapshots BEFORE CoW sleep/wake + step(),
            // and recycle the oldest ring slot ONLY AFTER the step completes.
            for (step, slot_digest) in expected_digests.iter_mut().enumerate() {
                let f = start_frame + step as u64;
                let live_now = count_live_distinct_snapshots(
                    &ring,
                    &ring_tracker,
                    [&rescue_a, &rescue_b, &replay_a, &replay_b],
                    probe_body,
                );
                if timed {
                    max_live_during_write = max_live_during_write.max(live_now);
                }
                cycle_ok &= live_now == LIVE_SLOTS;
                cycle_ok &= drive_frame(w, f, &mut capacity_errors);
                for mv in w.moved_bodies() {
                    if timed {
                        measured_sleep_events += usize::from(mv.went_to_sleep);
                        measured_wake_events += usize::from(mv.woke_up);
                    } else {
                        warmup_sleep_events += usize::from(mv.went_to_sleep);
                        warmup_wake_events += usize::from(mv.woke_up);
                    }
                }
                let slot = ring.next_capture_slot_with(|evicted| w.recycle_snapshot(evicted));
                w.capture_snapshot(slot);
                ring_tracker.push(w.step_index());
                *slot_digest = digest(w);
            }

            // Roll back to `rescue_b` and invalidate stale future ring slots cleanly.
            cycle_ok &= w.restore_snapshot(&rescue_b).is_ok();
            cycle_ok &= w.step_index() == anchor_tick;
            ring.truncate_after_with(anchor_tick, |stale| w.recycle_snapshot(stale));
            ring_tracker.truncate_after(anchor_tick);

            // Replay pass: verify EVERY single tick's ExactInternal digest against reference.
            for (step, expected) in expected_digests.iter().enumerate() {
                let f = start_frame + step as u64;
                cycle_ok &= drive_frame(w, f, &mut capacity_errors);
                for mv in w.moved_bodies() {
                    if timed {
                        measured_sleep_events += usize::from(mv.went_to_sleep);
                        measured_wake_events += usize::from(mv.woke_up);
                    } else {
                        warmup_sleep_events += usize::from(mv.went_to_sleep);
                        warmup_wake_events += usize::from(mv.woke_up);
                    }
                }
                let tick = w.step_index();
                let slot =
                    ring.capture_slot_for_step_with(tick, |evicted| w.recycle_snapshot(evicted));
                w.capture_snapshot(slot);
                ring_tracker.push(tick);
                cycle_mismatches += usize::from(digest(w) != *expected);
            }

            *frame = start_frame + expected_digests.len() as u64;
            (cycle_ok, cycle_mismatches)
        };

        let (cycle_ok, cycle_mismatches) = if timed {
            m.sample(|| execute_cycle(w))
        } else {
            execute_cycle(w)
        };
        m.check(cycle_ok);
        cycle_mismatches
    };

    // Warm the complete rollback + replay cycle before entering the metered window.
    for _ in 0..2 {
        let mm = run_cycle(&mut w, &mut frame, false, &mut m, &mut expected_digests);
        m.check(mm == 0);
    }

    let cycles = scale.size(4, 8);
    let mut mismatches = 0usize;
    for _ in 0..cycles {
        mismatches += run_cycle(&mut w, &mut frame, true, &mut m, &mut expected_digests);
    }

    let verified_replay_ticks = cycles * window;
    let passed = capacity_errors == 0
        && mismatches == 0
        && max_live_during_write >= LIVE_SLOTS
        && measured_sleep_events > 0
        && measured_wake_events > 0
        && m.peak == 0;
    m.finish(
        "E14",
        passed,
        vec![
            ("capacity_errors", capacity_errors as f64),
            ("replay_mismatches", mismatches as f64),
            ("live_snapshots", max_live_during_write as f64),
            ("sleep_events", measured_sleep_events as f64),
            ("wake_events", measured_wake_events as f64),
            ("warmup_sleep_events", warmup_sleep_events as f64),
            ("warmup_wake_events", warmup_wake_events as f64),
            ("rollback_cycles", cycles as f64),
            ("verified_replay_ticks", verified_replay_ticks as f64),
        ],
    )
}

fn circular_hermite_loop(radius: f32, y_height: f32) -> Arc<PathConstraintPathHermite3d> {
    let k = 4.0 * (sqrt_f32(2.0) - 1.0) * radius;
    Arc::new(
        PathConstraintPathHermite3d::try_new(
            vec![
                PathHermitePoint3d::new(
                    Vec3::new(radius, y_height, 0.0),
                    Vec3::new(0.0, 0.0, k),
                    Vec3::Y,
                ),
                PathHermitePoint3d::new(
                    Vec3::new(0.0, y_height, radius),
                    Vec3::new(-k, 0.0, 0.0),
                    Vec3::Y,
                ),
                PathHermitePoint3d::new(
                    Vec3::new(-radius, y_height, 0.0),
                    Vec3::new(0.0, 0.0, -k),
                    Vec3::Y,
                ),
                PathHermitePoint3d::new(
                    Vec3::new(0.0, y_height, -radius),
                    Vec3::new(k, 0.0, 0.0),
                    Vec3::Y,
                ),
            ],
            true,
        )
        .unwrap(),
    )
}

pub(super) fn core_v04_showcase(scale: Scale) -> ExtensionRecord {
    // 1. Build 3D showcase world: Newton's cradle + Hermite path coaster + TaperedCylinder/OffsetCOM
    //    roly-poly + occluded explosion.
    let cfg3 = SolverConfig {
        enable_sleeping: false,
        enable_restitution_propagation: true,
        restitution_iterations: 8,
        restitution_threshold: 0.01,
        ..Default::default()
    };
    let mut w3 = World3d::try_with_config(-Vec3::Y * 9.81, cfg3).unwrap();
    let floor3 = w3.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w3.attach_shape(
        floor3,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
        )),
    )
    .unwrap();

    // 1a. 5-ball 3D Newton's cradle (gravity_scale = 0.0, placed cleanly at z = -8, y = 2).
    let v0 = 5.0_f32;
    let r = 0.5_f32;
    let mut ball_shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()));
    ball_shape.restitution = 1.0;
    ball_shape.friction = 0.0;
    let mut cradle_balls = Vec::with_capacity(5);
    for i in 0..5 {
        let x = if i == 0 {
            -1.005_f32
        } else {
            (i - 1) as f32 * (2.0 * r)
        };
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(x, 2.0, -8.0));
        bd.gravity_scale = 0.0;
        if i == 0 {
            bd.linear_velocity = Vec3::new(v0, 0.0, 0.0);
        }
        cradle_balls.push(add(&mut w3, bd, ball_shape.clone()).0);
    }

    // 1b. PathConstraintPathHermite3d + JointKind3d::Path coaster at y = 4.0.
    let path = circular_hermite_loop(3.0, 4.0);
    let path_id = w3.register_path(path.clone()).unwrap();
    let rail = w3.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let cart = add(
        &mut w3,
        BodyDesc3d::dynamic_at(Vec3::new(3.0, 4.0, 0.0)),
        cube(Vec3::splat(0.2)),
    )
    .0;
    let pc = PathConstraint3d::new(path_id)
        .with_rotation_mode(PathRotationMode3d::FullyConstrained)
        .with_motor(PathMotor3d::Velocity {
            target_speed: 6.0,
            max_force: 200.0,
        });
    w3.create_joint(JointDesc3d::path(rail, cart, JointFrame3d::default(), pc))
        .unwrap();

    // 1c. TaperedCylinder3d + OffsetCenterOfMassShape3d roly-poly upright recovery.
    let frustum = Arc::new(Shape3d::TaperedCylinder(
        TaperedCylinder3d::try_new(0.45, 0.2, 0.45, 0.06).unwrap(),
    ));
    let frustum_body = add(
        &mut w3,
        BodyDesc3d::dynamic_at(Vec3::new(8.0, 0.7, 0.0)),
        ShapeDesc3d::new((*frustum).clone()),
    )
    .0;
    let base_sphere = Arc::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    let lowered_sphere = Shape3d::OffsetCenterOfMass(Arc::new(
        OffsetCenterOfMassShape3d::try_new(base_sphere, Vec3::new(0.0, -0.35, 0.0)).unwrap(),
    ));
    let mut roly_desc = BodyDesc3d::dynamic_at(Vec3::new(11.0, 0.5, 0.0));
    roly_desc.rotation = Quat::from_axis_angle(Vec3::Z, PI / 3.0);
    roly_desc.angular_damping = 1.8;
    let roly = add(&mut w3, roly_desc, ShapeDesc3d::new(lowered_sphere)).0;

    // 1d. explode_3d with static wall occlusion (placed at z = +10, clear of other props).
    // Capture the pre-explosion snapshot before applying the setup blast impulse so both the
    // reference trajectory and the replay re-execute `explode_3d` identically.
    let blast_origin = Vec3::new(0.0, 1.0, 10.0);
    add(
        &mut w3,
        BodyDesc3d::static_at(blast_origin + Vec3::new(1.5, 0.0, 0.0)),
        cube(Vec3::new(0.3, 0.8, 0.8)),
    );
    let mut exp_desc = BodyDesc3d::dynamic_at(blast_origin + Vec3::new(-2.5, 0.0, 0.0));
    exp_desc.gravity_scale = 0.0;
    let exposed_box = add(&mut w3, exp_desc, cube(Vec3::splat(0.25))).0;
    let mut sh_desc = BodyDesc3d::dynamic_at(blast_origin + Vec3::new(3.0, 0.0, 0.0));
    sh_desc.gravity_scale = 0.0;
    let shielded_box = add(&mut w3, sh_desc, cube(Vec3::splat(0.25))).0;
    let blast_desc = ExplosionDesc3d::new(blast_origin, 4.0, 2.0, 10.0);

    // 2. Build 2D WheelJoint2d + Chain2d hill climb world.
    let cfg2 = SolverConfig {
        enable_sleeping: false,
        ..Default::default()
    };
    let mut w2 = d2::World2d::try_with_config(d2::Vec2::new(0.0, -9.81), cfg2).unwrap();
    let terrain = w2
        .create_body(d2::BodyDesc2d::static_at(d2::Vec2::ZERO))
        .unwrap();
    let terrain_pts = vec![
        d2::Vec2::new(-4.0, 0.0),
        d2::Vec2::new(2.5, 0.0),
        d2::Vec2::new(6.5, 0.9),
        d2::Vec2::new(30.0, 0.9),
    ];
    let chain_mat = d2::ChainMaterial2d {
        friction: 1.2,
        ..Default::default()
    };
    w2.attach_chain(
        terrain,
        &d2::ChainDesc2d::open(terrain_pts).with_material(chain_mat),
    )
    .unwrap();
    let car2d = w2
        .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::new(0.0, 1.0)))
        .unwrap();
    let mut body_s2 = d2::ShapeDesc2d::new(d2::Shape2d::Box(
        d2::Box2d::try_new(d2::Vec2::new(1.1, 0.3)).unwrap(),
    ));
    body_s2.density = 1.5;
    w2.attach_shape(car2d, body_s2).unwrap();
    let mut wheels2d = Vec::with_capacity(2);
    for x_off in [-0.85_f32, 0.85_f32] {
        let wh = w2
            .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::new(x_off, 0.45)))
            .unwrap();
        let mut ws =
            d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.35).unwrap()));
        ws.density = 1.2;
        ws.friction = 1.4;
        w2.attach_shape(wh, ws).unwrap();
        let mut wd = d2::JointDesc2d::wheel(
            car2d,
            wh,
            d2::Vec2::new(x_off, -0.45),
            d2::Vec2::ZERO,
            d2::Vec2::Y,
        );
        if let d2::JointKind2d::Wheel {
            spring_hertz: ref mut hz,
            spring_damping_ratio: ref mut zeta,
            ..
        } = wd.kind
        {
            *hz = 5.0;
            *zeta = 0.75;
        }
        let j = w2.create_joint(wd).unwrap();
        w2.set_joint_limits(j, Some((-0.30, 0.25))).unwrap();
        w2.set_joint_drive(
            j,
            Some(d2::JointDrive2d {
                speed: -12.0,
                max_effort: 45.0,
            }),
        )
        .unwrap();
        wheels2d.push((wh, x_off));
    }

    // 3. Snapshot pre-explosion tick 0, run reference blast + trajectory to warm all buffers,
    //    then restore pre-explosion tick 0, re-verify identical blast impulse (setup phase),
    //    and meter the zero-allocation stepped replay loop.
    let total_ticks = scale.size(180, 240);
    let mut snap3 = World3dSnapshot::default();
    let mut snap2 = d2::World2dSnapshot::default();
    w3.sync_queries().unwrap();
    w3.capture_snapshot(&mut snap3);
    w2.capture_snapshot(&mut snap2);

    let ref_blast_affected = w3.explode(blast_desc).unwrap();
    let ref_exposed_vel = w3.body_velocity(exposed_box).unwrap();
    let ref_shielded_vel = w3.body_velocity(shielded_box).unwrap();
    let ref_post_blast_digest = digest(&w3);

    let mut history3 = Vec::with_capacity(total_ticks);
    let mut history2 = Vec::with_capacity(total_ticks);
    let mut m = Meter::default();
    for _ in 0..total_ticks {
        w3.step(DT).unwrap();
        w2.step_default(DT).unwrap();
        m.check(w3.events().quarantined.is_empty() && w2.events().quarantined.is_empty());
        history3.push(digest(&w3));
        history2.push(w2.canonical_digest(DigestMode::ExactInternal).unwrap());
    }

    w3.restore_snapshot(&snap3).unwrap();
    w2.restore_snapshot(&snap2).unwrap();
    drop((snap3, snap2));
    w3.sync_queries().unwrap();
    let blast_affected = w3.explode(blast_desc).unwrap();
    let replay_exposed_vel = w3.body_velocity(exposed_box).unwrap();
    let replay_shielded_vel = w3.body_velocity(shielded_box).unwrap();
    let replay_post_blast_digest = digest(&w3);
    let blast_deterministic = ref_blast_affected == blast_affected
        && ref_exposed_vel == replay_exposed_vel
        && ref_shielded_vel == replay_shielded_vel
        && ref_post_blast_digest == replay_post_blast_digest;
    let exposed_speed = replay_exposed_vel.0.length();
    let shielded_speed = replay_shielded_vel.0.length();

    let mut path_hint = 0.0_f32;
    let mut prev_cart_p = pos(&w3, cart);
    let mut path_travel_m = 0.0_f32;
    let mut max_path_err = 0.0_f32;
    let mut cradle_transfer = 0.0_f32;
    let mut max_axle_err = 0.0_f32;
    let mut mismatches = 0usize;

    for (i, (exp3, exp2)) in history3.into_iter().zip(history2).enumerate() {
        m.frame(&mut w3, i, |w3| {
            w3.step(DT).unwrap();
            w2.step_default(DT).unwrap();
        });
        m.check(w2.events().quarantined.is_empty());
        mismatches += usize::from(digest(&w3) != exp3);
        mismatches += usize::from(w2.canonical_digest(DigestMode::ExactInternal).unwrap() != exp2);

        if i + 1 == 10 {
            let v_end = w3.body_velocity(cradle_balls[4]).unwrap().0.x;
            cradle_transfer = v_end / v0;
        }
        let cart_p = pos(&w3, cart);
        let frac = path.closest_point(cart_p, path_hint);
        path_hint = frac;
        let sample = path.evaluate(frac);
        max_path_err = max_f32(max_path_err, (cart_p - sample.position).length());
        path_travel_m += (cart_p - prev_cart_p).dot(sample.tangent);
        prev_cart_p = cart_p;

        let tf2 = w2.body_transform(car2d).unwrap();
        let lateral = tf2.q.rotate(d2::Vec2::X);
        for &(wh, x_off) in &wheels2d {
            let anchor = tf2.p + tf2.q.rotate(d2::Vec2::new(x_off, -0.45));
            let pw = w2.body_transform(wh).unwrap().p;
            max_axle_err = max_f32(max_axle_err, abs_f32((pw - anchor).dot(lateral)));
        }
    }

    let min_path_travel = if scale == Scale::Quick { 0.5 } else { 1.0 };
    let roly_up = w3.body_transform(roly).unwrap().q.rotate(Vec3::Y).y;
    let frustum_y = pos(&w3, frustum_body).y;
    let car2d_end = w2.body_transform(car2d).unwrap().p;
    let passed = cradle_transfer >= 0.90
        && max_path_err < 0.005
        && path_travel_m >= min_path_travel
        && roly_up > 0.95
        && (0.35..=0.60).contains(&frustum_y)
        && blast_deterministic
        && blast_affected == 1
        && exposed_speed > 1.0
        && shielded_speed == 0.0
        && car2d_end.x > 6.5
        && car2d_end.y > 1.35
        && max_axle_err < 0.05
        && mismatches == 0
        && m.peak == 0;

    m.finish(
        "E15",
        passed,
        vec![
            ("cradle_transfer", cradle_transfer.into()),
            ("path_err_m", max_path_err.into()),
            ("path_travel_m", path_travel_m.into()),
            ("roly_up_y", roly_up.into()),
            (
                "blast_deterministic",
                f64::from(u8::from(blast_deterministic)),
            ),
            ("exposed_speed_m_s", exposed_speed.into()),
            ("shielded_speed_m_s", shielded_speed.into()),
            ("car2d_x_m", car2d_end.x.into()),
            ("car2d_y_m", car2d_end.y.into()),
            ("replay_mismatches", mismatches as f64),
        ],
    )
}
