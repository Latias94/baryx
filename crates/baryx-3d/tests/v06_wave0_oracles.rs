//! Wave 0 public-API baselines for perturbed support, continuation and constraint lifetime.
#![forbid(unsafe_code)]

use baryx_3d::*;

const DT: f32 = 1.0 / 60.0;
const MODES: [SimdMode; 3] = [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto];

fn world(mode: SimdMode, gravity: Vec3) -> World3d {
    // Recompute contacts every tick: sleeping would make feature persistence vacuous.
    World3d::try_with_config(
        gravity,
        SolverConfig {
            simd_mode: mode,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap()
}

fn add(w: &mut World3d, body: BodyDesc3d, shape: Shape3d, restitution: f32) -> (BodyId, ShapeId) {
    let id = w.create_body(body).unwrap();
    let mut desc = ShapeDesc3d::new(shape);
    desc.restitution = restitution;
    (id, w.attach_shape(id, desc).unwrap())
}

fn cuboid(half: Vec3) -> Shape3d {
    Shape3d::Box(Box3d::try_new(half).unwrap())
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Fixture {
    Box,
    Hull,
    Cylinder,
    Mesh,
    HeightField,
}

fn floor(w: &mut World3d, fixture: Fixture) -> ShapeId {
    // Both tiled floors put the shared vertex directly under the box center.
    let corner = Vec3::new(-1., 0., -1.);
    let (origin, shape) = match fixture {
        Fixture::Mesh => {
            let vertices = (0..9)
                .map(|i| Vec3::new((i % 3) as f32, 0., (i / 3) as f32))
                .collect();
            let triangles = [0, 1, 3, 4]
                .into_iter()
                .flat_map(|i| [[i, i + 3, i + 4], [i, i + 4, i + 1]])
                .collect();
            (
                corner,
                Shape3d::TriMesh(TriMesh3d::try_new(vertices, triangles).unwrap().into()),
            )
        }
        Fixture::HeightField => (
            corner,
            Shape3d::HeightField(
                HeightField3d::try_new(3, 3, Vec3::ONE, vec![0.; 9], None, None)
                    .unwrap()
                    .into(),
            ),
        ),
        _ => (-Vec3::Y * 0.5, cuboid(Vec3::new(16., 0.5, 16.))),
    };
    add(w, BodyDesc3d::static_at(origin), shape, 0.).1
}

fn matrix_cell(fixture: Fixture, yaw: f32, tilt: f32) {
    let mut w = world(SimdMode::Auto, -Vec3::Y * 9.81);
    let mut shapes = vec![floor(&mut w, fixture)];
    let half = Vec3::new(0.48, 0.30, 0.48);
    let shape = match fixture {
        Fixture::Hull => Shape3d::ConvexHull(ConvexHull3d::from_box(half).unwrap().into()),
        Fixture::Cylinder => Shape3d::Cylinder(Cylinder3d::try_new(half.y, half.x).unwrap()),
        _ => cuboid(half),
    };
    let tiers = if matches!(fixture, Fixture::Mesh | Fixture::HeightField) {
        1
    } else {
        6
    };
    let mut bodies = Vec::new();
    for i in 0..tiers {
        // Alternate yaw and tilt with clearance for both tilted corners.
        let angle = if i % 2 == 0 { yaw } else { 0. };
        let roll = if i % 2 == 0 { tilt } else { -tilt };
        let mut desc = BodyDesc3d::dynamic_at(Vec3::Y * (0.315 + 0.63 * i as f32));
        desc.rotation = Quat::from_axis_angle(Vec3::Y, angle.to_radians())
            * Quat::from_axis_angle(Vec3::Z, roll.to_radians());
        let (body, collider) = add(&mut w, desc, shape.clone(), 0.);
        bodies.push(body);
        shapes.push(collider);
    }
    let case = format!("{fixture:?} yaw={yaw} tilt={tilt}");
    let mut peak = 0.0_f32;
    let mut previous = vec![Vec::new(); tiers];
    let mut current = previous.clone();
    let mut lost = 0;
    let mut compared = 0;
    for tick in 1..=240 {
        w.step(DT).unwrap();
        assert!(w.events().quarantined.is_empty(), "{case} tick {tick}");
        for (i, &id) in bodies.iter().enumerate() {
            let pose = w.body_transform(id).unwrap();
            let p = pose.p;
            let expected = half.y * (2 * i + 1) as f32;
            assert!(
                p.is_finite()
                    && p.x.abs() < half.x
                    && p.z.abs() < half.z
                    && p.y > 0.
                    && p.y < expected + half.y
                    && pose.q.rotate(Vec3::Y).y > 0.95,
                "{case} tick {tick} escaped or toppled tier {i}: {pose:?}"
            );
            if tick > 180 {
                assert!(
                    (p.y - expected).abs() <= 0.05 * expected,
                    "{case} tick {tick} tier {i}: {p:?} expected y={expected}"
                );
            }
        }
        if tick <= 180 {
            continue;
        }
        for ids in &mut current {
            ids.clear();
        }
        w.visit_contact_manifolds(|a, b, m| {
            let i = shapes
                .windows(2)
                .position(|pair| pair == [a, b] || pair == [b, a])
                .expect("non-adjacent tiers touched");
            if fixture == Fixture::Box {
                assert!(
                    m.point_count >= 2 && m.normal.y.abs() > 0.99,
                    "{case} tick {tick} support {i}: {m:?}"
                );
            }
            for p in m.points() {
                assert!(p.separation.is_finite(), "{case} tick {tick}");
                peak = foundation::math::max_f32(peak, -p.separation);
                current[i].push(p.feature_id);
            }
        });
        for (i, ids) in current.iter().enumerate() {
            assert!(!ids.is_empty(), "{case} tick {tick} missing support {i}");
            if fixture == Fixture::Box {
                assert!(
                    ids.iter().enumerate().all(|(j, id)| !ids[..j].contains(id)),
                    "{case} duplicate features {ids:?}"
                );
                compared += previous[i].len();
                lost += previous[i].iter().filter(|id| !ids.contains(id)).count();
            }
        }
        std::mem::swap(&mut previous, &mut current);
    }
    println!("{case} peak={} m", f64::from(peak));
    assert!(peak <= 0.015, "{case} penetration {peak} m");
    if fixture == Fixture::Box {
        // Count lost IDs within each pair, independent of point order, over 59 transitions.
        // v0.5.1 can flip the entire reference face near 45 degrees (156/1416 worst cell).
        assert!(
            compared > 0 && lost * 100 <= 12 * compared,
            "{case} feature churn {lost}/{compared}"
        );
    }
}

fn matrix(fixture: Fixture) {
    for yaw in [0., 17., 30., 45.] {
        for tilt in [0.05, 0.5, 1.5] {
            matrix_cell(fixture, yaw, tilt);
        }
    }
}
#[test]
fn perturbed_boxes() {
    matrix(Fixture::Box);
}
#[test]
fn perturbed_hulls() {
    matrix(Fixture::Hull);
}
#[test]
fn perturbed_cylinders() {
    matrix(Fixture::Cylinder);
}
#[test]
fn perturbed_tiled_mesh() {
    matrix(Fixture::Mesh);
}
#[test]
fn perturbed_heightfield() {
    matrix(Fixture::HeightField);
}

fn sphere() -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())
}

// Resolve the coupled inelastic rows to f32 precision without sleeping away residuals.
fn inelastic_world(mode: SimdMode, gravity: Vec3) -> World3d {
    let mut w = world(mode, gravity);
    w.set_config(SolverConfig {
        extra_solver_iterations: 24,
        ..*w.config()
    })
    .unwrap();
    w
}

#[test]
fn g13_inelastic_chain() {
    let mut reference = [None; 60];
    for mode in MODES {
        let mut w = inelastic_world(mode, Vec3::ZERO);
        let ids = [0, 1, 2].map(|i| {
            let mut d = BodyDesc3d::dynamic_at(Vec3::X * i as f32);
            if i == 0 {
                d.linear_velocity = Vec3::X * 3.;
            }
            let id = add(&mut w, d, sphere(), 0.).0;
            w.set_body_mass_properties(
                id,
                1.,
                Vec3::ZERO,
                SymMat3::from_diagonal(Vec3::splat(0.1)),
            )
            .unwrap();
            id
        });
        // Equal masses, e = 0: (3 + 0 + 0) / 3 = 1 m/s from the impact tick onward.
        // Use a binary timestep and unit mass (I = 2mr²/5). Require identical
        // outgoing speeds on impact and bitwise lane parity throughout coasting.
        for (index, expected) in reference.iter_mut().enumerate() {
            let tick = index + 1;
            w.step(1. / 64.).unwrap();
            let bits = ids.map(|id| w.body_velocity(id).unwrap().0.x.to_bits());
            if tick == 1 {
                assert_eq!(bits, [bits[0]; 3]);
            }
            assert_eq!(bits, *expected.get_or_insert(bits), "{mode:?} tick {tick}");
            let tolerance = if tick == 1 { 4. * f32::EPSILON } else { 1e-5 };
            let mut momentum = 0.;
            for (i, id) in ids.into_iter().enumerate() {
                let (v, spin) = w.body_velocity(id).unwrap();
                assert!(
                    (v.x - 1.).abs() < tolerance && v.y == 0. && v.z == 0. && spin == Vec3::ZERO,
                    "{mode:?} tick {tick} ball {i}: {v:?}"
                );
                momentum += v.x;
            }
            assert!(
                (momentum - 3.).abs() < 1e-5,
                "{mode:?} tick {tick} p/m={momentum}"
            );
        }
    }
}

#[test]
fn g13_inelastic_stack() {
    let mut w = inelastic_world(SimdMode::Auto, -Vec3::Y * 9.81);
    floor(&mut w, Fixture::Box);
    let ids = [0.6, 1.6].map(|y| add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * y), sphere(), 0.).0);
    let mut settled = None;
    for tick in 1..=180 {
        w.step(DT).unwrap();
        for id in ids {
            let vy = w.body_velocity(id).unwrap().0.y;
            assert!(vy <= f32::EPSILON, "upward rebound {vy} at {tick}");
            if tick > 120 {
                assert!(vy.abs() <= f32::EPSILON);
            }
        }
        if tick > 120 {
            let [bottom, top] = ids.map(|id| w.body_transform(id).unwrap().p.y);
            let depths = [0.5 - bottom, 1. - (top - bottom)];
            assert!(
                depths.iter().all(|d| (0.0..0.001).contains(d)),
                "{depths:?}"
            );
            let bits = depths.map(f32::to_bits);
            assert_eq!(bits, *settled.get_or_insert(bits), "drift at {tick}");
        }
    }
}

// Four resting contacts warm the cache before the fork. Eight more balls hit
// together, with alternating restitution coefficients in the same graph color.
fn mixed_scene(mode: SimdMode) -> (World3d, Vec<BodyId>) {
    let mut w = world(mode, -Vec3::Y * 9.81);
    floor(&mut w, Fixture::Box);
    let mut balls = Vec::new();
    for i in 0..12 {
        let y = if i < 8 { 1.5 } else { 0.5 };
        let desc = BodyDesc3d::dynamic_at(Vec3::new(i as f32 * 1.5 - 8., y, 0.));
        let id = w.create_body(desc).unwrap();
        let mut shape = ShapeDesc3d::new(sphere());
        shape.restitution = [0., 0.75, 0.25, 1.][i % 4];
        shape.enable_hit_events = true;
        w.attach_shape(id, shape).unwrap();
        balls.push(id);
    }
    // Include a multi-point face and dynamic contact across the fork.
    for y in [0.5, 1.5] {
        add(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::new(0., y, 3.)),
            cuboid(Vec3::splat(0.5)),
            0.,
        );
    }
    (w, balls)
}

// PartialEq alone would accept a changed sign bit on zero. Include all active
// witness and impulse fields, feature keys, materials and ordered shape handles.
fn manifold_bits(w: &World3d) -> Vec<u32> {
    fn vector(v: Vec3) -> [u32; 3] {
        [v.x, v.y, v.z].map(f32::to_bits)
    }
    let mut bits = Vec::new();
    w.visit_contact_manifolds(|a, b, m| {
        for id in [a, b] {
            bits.extend([id.raw() as u32, (id.raw() >> 32) as u32]);
        }
        bits.push(u32::from(m.point_count));
        bits.extend(m.subshape_materials.map(u32::from));
        bits.extend(vector(m.normal));
        bits.extend(vector(m.friction_impulse));
        bits.push(m.twist_impulse.to_bits());
        bits.extend(vector(m.rolling_impulse));
        for p in m.points() {
            bits.extend([
                p.subshape_a,
                p.subshape_b,
                p.feature_id.0,
                p.separation.to_bits(),
                p.normal_impulse.to_bits(),
            ]);
            bits.extend(vector(p.local_anchor_a));
            bits.extend(vector(p.local_anchor_b));
            bits.extend(vector(p.point));
        }
    });
    bits
}

fn assert_same(a: &World3d, b: &World3d, tick: usize) {
    let digest = |w: &World3d| w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        digest(a),
        digest(b),
        "tick {tick} {:?}",
        b.config().simd_mode
    );
    let (ea, eb) = (a.events(), b.events());
    assert_eq!(ea.contacts, eb.contacts, "tick {tick}");
    let hits = |events: &StepEvents| {
        events
            .contacts
            .iter()
            .filter_map(|e| match e.kind {
                ContactEventKind::Hit {
                    normal_impulse,
                    approach_speed,
                } => Some([normal_impulse.to_bits(), approach_speed.to_bits()]),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(hits(ea), hits(eb), "tick {tick}");
    assert_eq!(ea.sensors, eb.sensors, "tick {tick}");
    for events in [ea, eb] {
        assert!(
            events.quarantined.is_empty() && events.broken_joints.is_empty(),
            "tick {tick}"
        );
    }
    assert_eq!(manifold_bits(a), manifold_bits(b), "tick {tick}");
}

#[test]
fn g10_snapshot_and_binary_continuation() {
    for mode in MODES {
        let (mut live, _) = mixed_scene(mode);
        for _ in 0..12 {
            live.step(DT).unwrap();
        }
        assert!(!manifold_bits(&live).is_empty());
        let mut snapshot = World3dSnapshot::default();
        live.capture_snapshot(&mut snapshot);
        let mut bytes = Vec::new();
        live.encode_binary_state(&mut bytes).unwrap();
        assert!(bytes.starts_with(b"BARYXWLD"));
        let mut restored = world(mode, Vec3::ZERO);
        restored.restore_snapshot(&snapshot).unwrap();
        // BARYXWLD preserves the receiving world's runtime SIMD selection.
        let mut decoded = world(mode, Vec3::ZERO);
        decoded.decode_binary_state(&bytes).unwrap();
        for fork in [&restored, &decoded] {
            assert_eq!(fork.config().simd_mode, mode);
        }
        let mut impact = false;
        for tick in 1..=60 {
            live.step(DT).unwrap();
            impact |= live.events().contacts.iter().any(
                |e| matches!(e.kind, ContactEventKind::Hit { approach_speed, .. } if approach_speed > 1.),
            );
            for fork in [&mut restored, &mut decoded] {
                fork.step(DT).unwrap();
                assert_same(&live, fork, tick);
            }
        }
        assert!(impact, "missing post-fork impact in {mode:?}");
    }
}

#[test]
fn g13_mixed_restitution_lane_parity() {
    let [(mut scalar, ids), (mut wide, _), (mut auto, _)] = MODES.map(mixed_scene);
    let mut bounced = false;
    for tick in 1..=90 {
        scalar.step(DT).unwrap();
        for other in [&mut wide, &mut auto] {
            other.step(DT).unwrap();
            assert_same(&scalar, other, tick);
        }
        let vy = |i: usize| scalar.body_velocity(ids[i]).unwrap().0.y;
        bounced |= vy(0).abs() < 0.001 && vy(1) > 2. && vy(3) > vy(1);
    }
    assert!(bounced, "mixed lanes did not produce distinct rebounds");
}

#[derive(Clone)]
struct Row([BodyId; 1], u32);
impl UserConstraint for Row {
    fn bodies(&self) -> &[BodyId] {
        &self.0
    }
}
impl UserConstraint3d for Row {
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
        (Vec3::X, Vec3::ZERO)
    }
    fn encode_deterministic(
        &self,
        h: &mut foundation::hash::CanonicalHasher,
    ) -> Result<(), PhysicsError> {
        h.push_u64(self.0[0].raw());
        h.push_u32(self.1);
        Ok(())
    }
}

fn absent(w: &mut World3d, id: UserConstraintId) {
    assert!(w.user_constraint::<Row>(id).is_none());
    assert!(w.user_constraint_mut::<Row>(id).is_none());
    assert_eq!(
        w.remove_user_constraint(id),
        Err(PhysicsError::InvalidHandle)
    );
}

#[test]
fn g05_constraint_ids_across_worlds_and_rollback() {
    let mut a = World3d::new();
    let mut b = World3d::new();
    let body = |w: &mut World3d| add(w, BodyDesc3d::dynamic_at(Vec3::ZERO), sphere(), 0.).0;
    let (ba, bb) = (body(&mut a), body(&mut b));
    let id = a.register_user_constraint(Row([ba], 1)).unwrap();
    for w in [&mut a, &mut b] {
        absent(w, UserConstraintId::from_raw(u64::MAX));
    }
    absent(&mut b, id);
    let other = b.register_user_constraint(Row([bb], 2)).unwrap();
    assert_eq!(id.raw(), other.raw());
    assert_ne!(id, other);
    absent(&mut b, id);
    absent(&mut a, other);
    assert_eq!(b.user_constraint::<Row>(other).unwrap().1, 2);
    assert_eq!(a.user_constraint::<Row>(id).unwrap().1, 1);

    let mut saved = World3dSnapshot::default();
    a.capture_snapshot(&mut saved);
    a.remove_user_constraint(id).unwrap();
    absent(&mut a, id);
    let future = a.register_user_constraint(Row([ba], 4)).unwrap();
    assert_ne!(future, id);
    absent(&mut a, id);
    a.restore_snapshot(&saved).unwrap();
    assert_eq!(a.user_constraint::<Row>(id).unwrap().1, 1);
    absent(&mut a, future);
    let replayed = a.register_user_constraint(Row([ba], 5)).unwrap();
    assert_eq!(replayed.raw(), future.raw());
    assert_ne!(replayed, future);
    absent(&mut a, future);
    assert_eq!(a.user_constraint::<Row>(replayed).unwrap().1, 5);
    a.remove_user_constraint(replayed).unwrap();
    absent(&mut a, future);
}

#[test]
fn shape_ownership_mass_sleep_and_layered_exclusions() {
    let mut w = World3d::new();
    let (a, shape) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), sphere(), 0.);
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::X * 3.)).unwrap();
    w.set_body_mass_properties(a, 7., Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    w.set_shape_filter(shape, CollisionFilter::new(1, 3))
        .unwrap();
    w.replace_shape(shape, cuboid(Vec3::splat(0.5))).unwrap();
    let q = w.sync_queries().unwrap();
    assert_eq!(q.shape_owner(shape), Some(a));
    assert_eq!(
        q.inverse_mass_at_point(a, Vec3::ZERO, Vec3::X).unwrap(),
        1. / 7.
    );
    w.ignore_pair_in_layer(b, a, 4).unwrap();
    w.ignore_body_pair(a, b).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut other = World3d::new();
    other.decode_binary_state(&bytes).unwrap();
    other.unignore_pair_in_layer(a, b, 4).unwrap();
    assert!(other.is_body_pair_ignored(b, a));
    other.remove_ignored_body_pair(a, b).unwrap();
    assert!(!other.is_body_pair_ignored(a, b));
    for sleeping in [true, false] {
        other
            .reconcile_body_state_with_sleep(
                a,
                other.body_transform(a).unwrap(),
                Vec3::ZERO,
                Vec3::ZERO,
                Default::default(),
                Some(sleeping),
            )
            .unwrap();
        assert_eq!(other.is_body_awake(a), Some(!sleeping));
    }
    other.detach_shape(shape).unwrap();
    other.attach_shape(b, ShapeDesc3d::new(sphere())).unwrap();
    assert_eq!(other.sync_queries().unwrap().shape_owner(shape), None);
}
#[test]
fn terrain_budget_covers_4096_squared_cells_and_shared_samples() {
    let limits = default_binary_limits_3d();
    let mut budget = foundation::binary::BinaryBudget::new(limits);
    use foundation::error::BinaryLimitKind::*;
    budget.charge(Vertices, 16_785_409).unwrap();
    budget.charge(Triangles, 4096 * 4096).unwrap();
    budget
        .charge(TotalBytes, 4 * (16_785_409 + 4096 * 4096) + 4096)
        .unwrap();
}
