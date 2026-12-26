#![allow(missing_docs)]

use baryx_3d::{DigestMode, World3d};
use baryx_foundation::binary::BinaryLimits;
use baryx_foundation::error::PhysicsError;

#[test]
fn empty_state_roundtrips_canonically() {
    let a = World3d::new();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World3d::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        a.state_digest(DigestMode::ExactInternal).unwrap(),
        b.state_digest(DigestMode::ExactInternal).unwrap()
    );
    let mut reencoded = Vec::new();
    b.encode_binary_state(&mut reencoded).unwrap();
    assert_eq!(bytes, reencoded);
}

#[test]
fn malformed_frames_are_rejected_without_mutation() {
    let mut world = World3d::new();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let mut bytes = Vec::new();
    world.encode_binary_state(&mut bytes).unwrap();
    bytes[25] ^= 1;
    assert_eq!(
        world.decode_binary_state(&bytes),
        Err(PhysicsError::BinaryChecksum)
    );
    assert_eq!(
        before,
        world.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(
        world.decode_binary_state_with_limits(
            &bytes,
            BinaryLimits {
                max_total_bytes: 56,
                ..BinaryLimits::default()
            }
        ),
        Err(PhysicsError::BinaryLimitExceeded {
            kind: baryx_foundation::BinaryLimitKind::TotalBytes,
            limit: 56,
            requested: bytes.len()
        })
    );
    let mut wrong_kind = Vec::new();
    world.encode_binary_state(&mut wrong_kind).unwrap();
    wrong_kind[12] = 0;
    assert_eq!(
        world.decode_binary_state(&wrong_kind),
        Err(PhysicsError::BinarySchema)
    );
    let mut wrong_magic = wrong_kind.clone();
    wrong_magic[0] = b'X';
    assert_eq!(
        world.decode_binary_state(&wrong_magic),
        Err(PhysicsError::BinaryMalformed)
    );
    assert_eq!(
        world.decode_binary_state(&bytes[..10]),
        Err(PhysicsError::BinaryMalformed)
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn f64_world_uses_a_distinct_wire_kind() {
    use baryx_3d::World3dF64;
    let a = World3dF64::new();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World3dF64::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        a.state_digest(DigestMode::ExactInternal).unwrap(),
        b.state_digest(DigestMode::ExactInternal).unwrap()
    );
}

#[test]
fn non_empty_body_shape_and_joint_roundtrip() {
    use baryx_3d::{BodyDesc3d, JointDesc3d, Shape3d, ShapeDesc3d, Sphere3d, Vec3};
    let mut a = World3d::new();
    let ground = a.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let body = a
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.0, 0.0)))
        .unwrap();
    a.attach_shape(
        ground,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap())),
    )
    .unwrap();
    a.attach_shape(
        body,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    a.create_joint(JointDesc3d::fixed(ground, body, Default::default()))
        .unwrap();
    a.step(1.0 / 60.0).unwrap();
    let before = a.state_digest(DigestMode::ExactInternal).unwrap();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World3d::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(before, b.state_digest(DigestMode::ExactInternal).unwrap());
    let mut reencoded = Vec::new();
    b.encode_binary_state(&mut reencoded).unwrap();
    assert_eq!(bytes, reencoded);
}

use baryx_3d::*;
use baryx_foundation::hash::CanonicalHasher;
use std::{any::Any, sync::Arc};
const DT: f32 = 1. / 60.;
struct Counter(u32);
impl WorldExtension for Counter {
    fn extension_id(&self) -> u32 {
        27
    }
    fn capture_tier1(&self, out: &mut Vec<u8>) {
        out.extend(self.0.to_le_bytes());
    }
    fn restore_tier1(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.0 = u32::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| PhysicsError::BinaryMalformed)?,
        );
        if self.0 == u32::MAX {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) {
        h.push_u32(self.0);
    }
}
#[derive(Clone)]
struct Row([BodyId; 1], u32);
impl UserConstraint for Row {
    fn bodies(&self) -> &[BodyId] {
        &self.0
    }
    fn prepare_step(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        self.1 += 1;
        let row = &mut ctx.rows_mut()[0];
        row.effective_mass = 0.5;
        row.min_impulse = -1.;
        row.max_impulse = 1.;
        row.bias = self.1 as f32 * 0.0001;
    }
    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let row = &mut ctx.rows_mut()[0];
        row.impulse = row.bias;
    }
}
impl UserConstraint3d for Row {
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
        (Vec3::X, Vec3::ZERO)
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(self.1);
        Ok(())
    }
}
struct RowCodec;
impl UserConstraintCodec3d for RowCodec {
    fn codec_id(&self) -> u32 {
        73
    }
    fn schema_version(&self) -> u32 {
        1
    }
    fn validate_payload(&self, bytes: &[u8]) -> Result<(), PhysicsError> {
        if bytes.len() != 4 {
            return Err(PhysicsError::BinaryMalformed);
        }
        Ok(())
    }
    fn encode_payload(&self, obj: &dyn Any, out: &mut Vec<u8>) -> Result<bool, PhysicsError> {
        let Some(row) = obj.downcast_ref::<Row>() else {
            return Ok(false);
        };
        out.extend(row.1.to_le_bytes());
        Ok(true)
    }
    fn decode_payload(
        &self,
        ids: &[BodyId],
        bytes: &[u8],
    ) -> Result<DecodedConstraint3d, PhysicsError> {
        Ok(DecodedConstraint3d::new(Row(
            ids.try_into().map_err(|_| PhysicsError::BinaryMalformed)?,
            u32::from_le_bytes(
                bytes
                    .try_into()
                    .map_err(|_| PhysicsError::BinaryMalformed)?,
            ),
        )))
    }
}
fn registry() -> CustomConstraintRegistry3d {
    let mut r = CustomConstraintRegistry3d::new();
    r.register(RowCodec).unwrap();
    r
}
fn ball() -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())
}
fn cube() -> Shape3d {
    Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())
}
struct Scene {
    ball: BodyId,
    ground: BodyId,
    compound: CompoundHandle3d,
    child: CompoundChildId,
    fragile: BodyId,
    sleeper: BodyId,
}
fn populate<P: WorldPos3>(w: &mut World3dCore<P>, mode: SimdMode) -> Scene {
    populate_with_rows(w, mode, false)
}
fn populate_with_rows<P: WorldPos3>(w: &mut World3dCore<P>, mode: SimdMode, custom: bool) -> Scene {
    w.set_config(SolverConfig {
        simd_mode: mode,
        ..Default::default()
    })
    .unwrap();
    w.register_extension(Box::new(Counter(123))).unwrap();
    let at = |x: f64, y: f64| P::from_dvec3(DVec3::new(50_000. + x, y, 0.));
    let old = w.create_body(BodyDesc3d::dynamic_at(at(0., 0.))).unwrap();
    let stale = w.attach_shape(old, ShapeDesc3d::new(ball())).unwrap();
    w.destroy_body(old).unwrap();
    let ground = w.create_body(BodyDesc3d::static_at(at(0., 0.))).unwrap();
    assert_eq!(ground.index, old.index);
    let floor = w
        .attach_shape(
            ground,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
            )),
        )
        .unwrap();
    assert_eq!(stale.index, floor.index);
    let moving = w
        .create_body(BodyDesc3d::kinematic_at(at(-4., 1.)))
        .unwrap();
    w.attach_shape(moving, ShapeDesc3d::new(cube())).unwrap();
    let body = w.create_body(BodyDesc3d::dynamic_at(at(0., 0.5))).unwrap();
    let sphere = w.attach_shape(body, ShapeDesc3d::new(ball())).unwrap();
    w.set_body_can_sleep(body, false).unwrap();
    w.ignore_body_pair(body, moving).unwrap();
    let sleeper = w.create_body(BodyDesc3d::dynamic_at(at(3., 0.5))).unwrap();
    w.attach_shape(sleeper, ShapeDesc3d::new(cube())).unwrap();
    let platform = w.create_body(BodyDesc3d::static_at(at(6., 0.))).unwrap();
    let surface = w.attach_shape(platform, ShapeDesc3d::new(cube())).unwrap();
    w.set_one_way_surface(surface, Some(OneWaySurface3d { normal: Vec3::Y }))
        .unwrap();
    let mut c = MutableCompoundShape3d::new();
    let child = c.add_child(ball(), Transform3::default(), 1.).unwrap();
    c.add_child(
        cube(),
        Transform3 {
            p: Vec3::X,
            q: Quat::IDENTITY,
        },
        1.,
    )
    .unwrap();
    let carrier = w.create_body(BodyDesc3d::static_at(at(10., 2.))).unwrap();
    let compound = w.attach_mutable_compound(carrier, &c).unwrap();
    let mesh = Arc::new(
        TriMesh3d::try_new_with_ghost_halo(
            vec![Vec3::ZERO, Vec3::X, Vec3::Z],
            vec![[0; 3], [0, 2, 1]],
            vec![[Vec3::X, Vec3::Z, Vec3::X + Vec3::Z]],
        )
        .unwrap(),
    );
    let grid = Arc::new(
        HeightField3d::try_new(
            3,
            3,
            Vec3::splat(1.),
            vec![0.; 9],
            Some(vec![2]),
            Some(vec![1, 2, 3, 4]),
        )
        .unwrap(),
    );
    let vox = Arc::new(
        VoxelGrid3d::try_new([2, 1, 1], Vec3::splat(1.), vec![1], Some(vec![3, 4])).unwrap(),
    );
    let shapes = [
        Shape3d::Capsule(Capsule3d::try_vertical(0.5, 0.2).unwrap()),
        Shape3d::Cylinder(Cylinder3d::try_new(0.7, 0.4).unwrap()),
        Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(0.35, 0.4, 0.2).unwrap()),
        Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_box(Vec3::splat(0.5)).unwrap())),
        Shape3d::TriMesh(mesh.clone()),
        Shape3d::HeightField(grid.clone()),
        Shape3d::Voxels(vox),
        Shape3d::Scaled(Arc::new(
            ScaledShape3d::try_new(cube(), Vec3::new(-1.5, 2., 3.)).unwrap(),
        )),
    ];
    for (i, shape) in shapes.into_iter().enumerate() {
        let mut d = ShapeDesc3d::new(shape);
        d.local_transform.p = Vec3::X * (4. + i as f32 * 3.);
        w.attach_shape(carrier, d).unwrap();
    }
    let blob = prepare_static_chunk_mesh(mesh, DVec3::new(50_100., 0., 0.)).unwrap();
    w.queue_static_chunk_mount(0, 3, 1, blob).unwrap();
    w.commit_static_chunks().unwrap();
    w.queue_static_chunk_mount(
        170,
        4,
        1,
        prepare_static_chunk_heightfield(grid, DVec3::new(50_110., 0., 0.)).unwrap(),
    )
    .unwrap();
    w.queue_static_chunk_unmount(500, 3, 2).unwrap();
    let anchor = w.create_body(BodyDesc3d::static_at(at(-9., 4.))).unwrap();
    let fragile = w.create_body(BodyDesc3d::dynamic_at(at(-9., 4.))).unwrap();
    w.attach_shape(fragile, ShapeDesc3d::new(cube())).unwrap();
    let f = JointFrame3d::default();
    let stale = w
        .create_joint(JointDesc3d::fixed(anchor, fragile, f))
        .unwrap();
    w.destroy_joint(stale).unwrap();
    w.create_joint(
        JointDesc3d::fixed(anchor, fragile, f)
            .with_break_force(80.)
            .with_break_torque(500.),
    )
    .unwrap();
    let rotor = w.create_body(BodyDesc3d::dynamic_at(at(-9., 4.))).unwrap();
    w.attach_shape(rotor, ShapeDesc3d::new(ball())).unwrap();
    w.ignore_body_pair(fragile, rotor).unwrap();
    w.set_body_can_sleep(rotor, false).unwrap();
    let drive = JointDrive3d {
        speed: 0.1,
        max_effort: 0.5,
    };
    let g = DVec3::new(49_991.000_001, 8., 0.);
    for d in [
        JointDesc3d::spherical(anchor, rotor, f),
        JointDesc3d::revolute(anchor, rotor, f, Some((-1., 1.)), Some(drive)),
        JointDesc3d::distance(anchor, rotor, f, 0., 2.),
        JointDesc3d::prismatic(anchor, rotor, f, None, None),
        JointDesc3d::motor(anchor, rotor, f, Vec3::ZERO, Vec3::ZERO, 1., 1.),
        JointDesc3d::generic_6dof(
            anchor,
            rotor,
            f,
            [
                JointAxis3d::Free,
                JointAxis3d::Locked,
                JointAxis3d::Limited(-1., 1.),
                JointAxis3d::Motorized(drive),
                JointAxis3d::Free,
                JointAxis3d::Free,
            ],
        ),
        JointDesc3d::gear(anchor, rotor, Vec3::Y, Vec3::Y, 2.),
        JointDesc3d::rack_and_pinion(anchor, rotor, Vec3::X, Vec3::Y, 0.3),
        JointDesc3d::pulley(anchor, rotor, g, g, Vec3::ZERO, Vec3::ZERO, 1., 9., true),
    ] {
        w.create_joint(d).unwrap();
    }
    #[cfg(feature = "articulation")]
    {
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::default()).unwrap();
        tree.add_link(
            0,
            Transform3::default(),
            LinkBody::from_diagonal(1., Vec3::X, Vec3::splat(1.)),
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: Some((-1., 1.)),
                drive: Some(Drive {
                    stiffness: 20.,
                    damping: 2.,
                    max_force: 100.,
                    ..Default::default()
                }),
            },
            JointState::default(),
        )
        .unwrap();
        let tree = w.create_articulation_at(tree, at(40., 4.)).unwrap();
        let link = w.articulation_link(tree, 1).unwrap();
        w.attach_articulation_shape(link, ShapeDesc3d::new(ball()))
            .unwrap();
    }
    // Preserve sub-f32 detail in a distant, disabled body across the rebase.
    let distant = w
        .create_body(BodyDesc3d::dynamic_at(at(50_000.000_017, 1.)))
        .unwrap();
    w.set_body_enabled(distant, false).unwrap();
    w.shift_origin(at(0., 0.)).unwrap();
    if custom {
        w.register_user_constraint(Row([body], 41)).unwrap();
    }
    for _ in 0..60 {
        w.step(DT).unwrap();
    }
    assert_eq!(w.step_index(), 60);
    assert!(w.manifold_count(floor, sphere) > 0);
    w.set_body_sleeping(sleeper, true).unwrap();
    assert_eq!(w.is_body_awake(sleeper), Some(false));
    assert_eq!(w.is_body_awake(body), Some(true));
    w.set_kinematic_target(
        moving,
        P::from_dvec3(DVec3::new(-4., 1.25, 0.)),
        Quat::IDENTITY,
    )
    .unwrap();
    w.sync_queries().unwrap();
    Scene {
        ball: body,
        ground,
        compound,
        child,
        fragile,
        sleeper,
    }
}
fn ray<P: WorldPos3>(w: &World3dCore<P>) -> Vec<u64> {
    let hit = w
        .cast_ray(
            Ray3d {
                origin: Vec3::Y * 8.,
                dir: -Vec3::Y,
                max_t: 20.,
            },
            QueryFilter3d::ALL,
        )
        .unwrap()
        .unwrap();
    let p = hit.point.to_dvec3();
    let n = hit.normal;
    vec![
        hit.t.to_bits(),
        p.x.to_bits(),
        p.y.to_bits(),
        p.z.to_bits(),
        n.x.to_bits().into(),
        n.y.to_bits().into(),
        n.z.to_bits().into(),
        hit.body_id.raw(),
        hit.shape_id.raw(),
        hit.subshape_id.into(),
        hit.user_data,
        hit.started_inside as u64,
    ]
}
fn mutate<P: WorldPos3>(
    w: &mut World3dCore<P>,
    s: &Scene,
    t: usize,
) -> Option<(BodyId, ShapeId, JointId)> {
    match t {
        5 => w.apply_impulse(s.sleeper, Vec3::Y * 2.).unwrap(),
        10 => w.apply_impulse(s.fragile, Vec3::X * 30.).unwrap(),
        33 => w.remove_compound_child(s.compound, s.child).unwrap(),
        50 => w
            .shift_origin(P::from_dvec3(DVec3::new(0.125, 0., 0.)))
            .unwrap(),
        85 => w.apply_impulse(s.ball, Vec3::Y * 2.).unwrap(),
        100 | 300 | 750 => {
            let b = w
                .create_body(BodyDesc3d::dynamic_at(P::from_dvec3(DVec3::new(
                    5., 5., 0.,
                ))))
                .unwrap();
            let shape = w.attach_shape(b, ShapeDesc3d::new(ball())).unwrap();
            let j = w
                .create_joint(JointDesc3d::spherical(s.ground, b, Default::default()))
                .unwrap();
            w.destroy_joint(j).unwrap();
            w.detach_shape(shape).unwrap();
            w.destroy_body(b).unwrap();
            return Some((b, shape, j));
        }
        _ => {}
    }
    None
}
fn compare_forks<P: WorldPos3>(a: &mut World3dCore<P>, b: &mut World3dCore<P>, scene: &Scene) {
    let mut broken = 0;
    for t in 0..1000 {
        assert_eq!(mutate(a, scene, t), mutate(b, scene, t));
        a.step(DT).unwrap();
        b.step(DT).unwrap();
        assert_eq!(
            a.state_digest(DigestMode::ExactInternal).unwrap(),
            b.state_digest(DigestMode::ExactInternal).unwrap(),
            "tick {t}"
        );
        assert_eq!(a.events().contacts, b.events().contacts);
        assert_eq!(a.events().sensors, b.events().sensors);
        assert_eq!(a.events().broken_joints, b.events().broken_joints);
        broken += a.events().broken_joints.len();
        assert_eq!(ray(a), ray(b));
    }
    assert!(broken > 0);
}
macro_rules! replay {
    ($name:ident,$world:ty) => {
        #[test]
        fn $name() {
            let mut a = <$world>::new();
            let scene = populate(&mut a, SimdMode::Auto);
            let mut bytes = Vec::new();
            a.encode_binary_state(&mut bytes).unwrap();
            let plain = bytes.len();
            let mut b = <$world>::new();
            b.register_extension(Box::new(Counter(0))).unwrap();
            b.decode_binary_state(&bytes).unwrap();
            let mut again = Vec::new();
            b.encode_binary_state(&mut again).unwrap();
            assert_eq!(bytes, again);
            assert_eq!(ray(&a), ray(&b));
            assert_eq!(
                a.state_digest(DigestMode::ExactInternal).unwrap(),
                b.state_digest(DigestMode::ExactInternal).unwrap()
            );
            compare_forks(&mut a, &mut b, &scene);
            let mut a = <$world>::new();
            let scene = populate_with_rows(&mut a, SimdMode::Auto, true);
            assert_eq!(
                a.encode_binary_state(&mut again),
                Err(PhysicsError::BinaryCapabilityMissing)
            );
            a.encode_binary_state_with_registry(&mut bytes, &registry())
                .unwrap();
            println!(
                "{} plain={} registry={}",
                stringify!($world),
                plain,
                bytes.len()
            );
            let mut b = <$world>::new();
            b.register_extension(Box::new(Counter(0))).unwrap();
            b.decode_binary_state_with_registry(&bytes, &registry())
                .unwrap();
            assert_eq!(
                a.state_digest(DigestMode::ExactInternal).unwrap(),
                b.state_digest(DigestMode::ExactInternal).unwrap()
            );
            assert_eq!(ray(&a), ray(&b));
            b.encode_binary_state_with_registry(&mut again, &registry())
                .unwrap();
            assert_eq!(bytes, again);
            compare_forks(&mut a, &mut b, &scene);
        }
    };
}
replay!(fork_f32, World3d);
#[cfg(feature = "f64-world")]
replay!(fork_f64, World3dF64);
#[test]
fn simd_bytes() {
    macro_rules! check_modes {
        ($world:ty) => {
            for custom in [false, true] {
                let frames = [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto].map(|mode| {
                    let mut w = <$world>::new();
                    populate_with_rows(&mut w, mode, custom);
                    let mut bytes = Vec::new();
                    if custom {
                        w.encode_binary_state_with_registry(&mut bytes, &registry())
                            .unwrap();
                    } else {
                        w.encode_binary_state(&mut bytes).unwrap();
                    }
                    bytes
                });
                assert!(frames[0] == frames[1] && frames[1] == frames[2]);
            }
        };
    }
    check_modes!(World3d);
    #[cfg(feature = "f64-world")]
    check_modes!(World3dF64);
}

fn reframe(bytes: &[u8], edit: impl FnOnce(&mut [u8])) -> Vec<u8> {
    use baryx_foundation::binary::{WorldKind, decode_frame, encode_frame};
    let frame = decode_frame(bytes, WorldKind::World3d, BinaryLimits::default()).unwrap();
    let mut payload = frame.payload.to_vec();
    edit(&mut payload);
    let mut out = Vec::new();
    encode_frame(
        &mut out,
        frame.world_kind,
        frame.required_capabilities,
        &payload,
    )
    .unwrap();
    out
}
#[test]
fn malformed_nonempty_and_missing_capabilities_are_atomic() {
    let mut source = World3d::new();
    let scene = populate(&mut source, SimdMode::Auto);
    let mut bytes = Vec::new();
    source.encode_binary_state(&mut bytes).unwrap();
    let mut receiver = World3d::new();
    let id = receiver
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    receiver.attach_shape(id, ShapeDesc3d::new(cube())).unwrap();
    receiver.step(DT).unwrap();
    let before = receiver.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        receiver.decode_binary_state(&bytes),
        Err(PhysicsError::BinaryCapabilityMissing)
    );
    assert_eq!(
        before,
        receiver.state_digest(DigestMode::ExactInternal).unwrap()
    );
    #[cfg(feature = "f64-world")]
    {
        let mut other = World3dF64::new();
        other
            .create_body(BodyDesc3d::dynamic_at(DVec3::ZERO))
            .unwrap();
        let old = other.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            other.decode_binary_state(&bytes),
            Err(PhysicsError::BinarySchema)
        );
        assert_eq!(old, other.state_digest(DigestMode::ExactInternal).unwrap());
    }
    receiver.register_extension(Box::new(Counter(902))).unwrap();
    let before = receiver.state_digest(DigestMode::ExactInternal).unwrap();
    let ray_before = ray(&receiver);
    for i in [0, 7, 9, 25, 57, 100, bytes.len() / 2, bytes.len() - 1] {
        assert!(receiver.decode_binary_state(&bytes[..i]).is_err());
        assert_eq!(
            before,
            receiver.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
    for i in [0, 8, 12, 25, bytes.len() - 1] {
        let mut bad = bytes.clone();
        bad[i] ^= 1;
        assert!(receiver.decode_binary_state(&bad).is_err());
        assert_eq!(
            before,
            receiver.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
    // Keep the outer checksum valid so each corruption reaches its own validation layer.
    const STATE_START: usize = 16 + 32 + 1 + 16;
    let bad = [
        reframe(&bytes, |p| p[16] ^= 1),
        reframe(&bytes, |p| {
            p[STATE_START + 8..STATE_START + 12].copy_from_slice(&f32::NAN.to_le_bytes())
        }),
        reframe(&bytes, |p| p[STATE_START + 20..STATE_START + 28].fill(255)),
        reframe(&bytes, |p| {
            let n = p.len();
            p[n - 4..].fill(255);
        }),
        reframe(&bytes, |p| {
            let n = p.len();
            p[n - 1] ^= 1;
        }),
        reframe(&bytes, |p| {
            // Walk the four allocator tables, body slots and user data. Corrupt
            // only the generation of the first live shape's owner.
            let mut r = baryx_foundation::binary::BinaryReader::new(&p[STATE_START..]);
            r.bytes(20).unwrap();
            let config = r.u64().unwrap() as usize;
            r.bytes(config + 4).unwrap();
            for _ in 0..4 {
                r.u64().unwrap();
                let slots = r.u64().unwrap() as usize;
                r.bytes(4 * slots).unwrap();
            }
            for width in [16, 8] {
                let slots = r.u64().unwrap() as usize;
                r.bytes(width * slots).unwrap();
            }
            assert!(r.u64().unwrap() > 0);
            r.u64().unwrap();
            let owner = STATE_START + r.position();
            assert_eq!(r.u64().unwrap(), scene.ground.raw());
            p[owner..owner + 4].fill(0);
        }),
    ];
    for frame in bad {
        assert!(receiver.decode_binary_state(&frame).is_err());
        assert_eq!(
            before,
            receiver.state_digest(DigestMode::ExactInternal).unwrap()
        );
        assert_eq!(ray_before, ray(&receiver));
    }
    use baryx_foundation::BinaryLimitKind;
    for (kind, limit, limits) in [
        (
            BinaryLimitKind::TotalBytes,
            bytes.len() - 1,
            BinaryLimits {
                max_total_bytes: bytes.len() - 1,
                ..Default::default()
            },
        ),
        (
            BinaryLimitKind::Bodies,
            1,
            BinaryLimits {
                max_bodies: 1,
                ..Default::default()
            },
        ),
        (
            BinaryLimitKind::Shapes,
            1,
            BinaryLimits {
                max_shapes: 1,
                ..Default::default()
            },
        ),
        (
            BinaryLimitKind::Joints,
            1,
            BinaryLimits {
                max_joints: 1,
                ..Default::default()
            },
        ),
        (
            BinaryLimitKind::Triangles,
            1,
            BinaryLimits {
                max_triangles: 1,
                ..Default::default()
            },
        ),
        (
            BinaryLimitKind::Vertices,
            1,
            BinaryLimits {
                max_vertices: 1,
                ..Default::default()
            },
        ),
        (
            BinaryLimitKind::Sections,
            1,
            BinaryLimits {
                max_sections: 1,
                ..Default::default()
            },
        ),
    ] {
        assert!(
            matches!(receiver.decode_binary_state_with_limits(&bytes, limits), Err(PhysicsError::BinaryLimitExceeded { kind: k, limit: l, requested }) if k == kind && l == limit && requested > l),
            "{kind:?}"
        );
        assert_eq!(
            before,
            receiver.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
    source
        .register_user_constraint(Row([scene.ball], 10))
        .unwrap();
    source
        .encode_binary_state_with_registry(&mut bytes, &registry())
        .unwrap();
    assert_eq!(
        receiver.decode_binary_state(&bytes),
        Err(PhysicsError::BinaryCapabilityMissing)
    );
    assert_eq!(
        before,
        receiver.state_digest(DigestMode::ExactInternal).unwrap()
    );
}
#[test]
fn pending_exits_disabled_and_reserved_pages() {
    let mut a = World3d::new();
    a.reserve_rollback_capacity(12, 16, 64, 8).unwrap();
    let floor = a.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let b = a
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.9))
        .unwrap();
    a.attach_shape(b, ShapeDesc3d::new(ball())).unwrap();
    let solid = a.attach_shape(floor, ShapeDesc3d::new(cube())).unwrap();
    let mut sensor = ShapeDesc3d::new(cube());
    sensor.is_sensor = true;
    let sensor = a.attach_shape(floor, sensor).unwrap();
    let disabled = a
        .create_body(BodyDesc3d::dynamic_at(Vec3::X * 10.))
        .unwrap();
    a.set_body_enabled(disabled, false).unwrap();
    a.step(DT).unwrap();
    a.detach_shape(sensor).unwrap();
    a.detach_shape(solid).unwrap();
    a.attach_shape(floor, ShapeDesc3d::new(ball())).unwrap();
    a.set_body_transform(b, Vec3::Y * 4., Quat::IDENTITY)
        .unwrap();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut other = World3d::new();
    other.decode_binary_state(&bytes).unwrap();
    let mut again = Vec::new();
    other.encode_binary_state(&mut again).unwrap();
    assert_eq!(bytes, again);
    a.step(DT).unwrap();
    other.step(DT).unwrap();
    assert!(!a.events().contacts.is_empty() && !a.events().sensors.is_empty());
    assert_eq!(a.events().contacts, other.events().contacts);
    assert_eq!(a.events().sensors, other.events().sensors);
    assert_eq!(a.moved_bodies(), other.moved_bodies());
    assert_eq!(
        a.state_digest(DigestMode::ExactInternal),
        other.state_digest(DigestMode::ExactInternal)
    );
}
#[cfg(not(feature = "articulation"))]
#[test]
fn unsupported_articulation_returns_capability_error() {
    use baryx_foundation::binary::{WorldKind, capability, decode_frame, encode_frame};
    let mut w = World3d::new();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let frame = decode_frame(&bytes, WorldKind::World3d, BinaryLimits::default()).unwrap();
    let mut bad = Vec::new();
    encode_frame(
        &mut bad,
        frame.world_kind,
        capability::ARTICULATION,
        frame.payload,
    )
    .unwrap();
    assert_eq!(
        w.decode_binary_state(&bad),
        Err(PhysicsError::BinaryCapabilityMissing)
    );
}

#[cfg(feature = "std")]
#[test]
fn registry_recovers_in_an_independent_process() {
    use std::{
        io::{Read, Write},
        process::{Command, Stdio},
    };
    const CHILD: &str = "BARYX_BINARY_STATE_RECEIVER";
    if std::env::var_os(CHILD).is_some() {
        let mut bytes = Vec::new();
        std::io::stdin().read_to_end(&mut bytes).unwrap();
        let mut b = World3d::new();
        b.register_extension(Box::new(Counter(0))).unwrap();
        b.decode_binary_state_with_registry(&bytes, &registry())
            .unwrap();
        let mut again = Vec::new();
        b.encode_binary_state_with_registry(&mut again, &registry())
            .unwrap();
        assert_eq!(bytes, again);
        b.step(DT).unwrap();
        println!(
            "receiver {:?}",
            b.state_digest(DigestMode::ExactInternal).unwrap()
        );
        return;
    }
    let mut a = World3d::new();
    let scene = populate(&mut a, SimdMode::Scalar4);
    a.register_user_constraint(Row([scene.ball], 42)).unwrap();
    a.step(DT).unwrap();
    let mut bytes = Vec::new();
    a.encode_binary_state_with_registry(&mut bytes, &registry())
        .unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "registry_recovers_in_an_independent_process",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    a.step(DT).unwrap();
    assert!(String::from_utf8(output.stdout).unwrap().contains(&format!(
        "receiver {:?}",
        a.state_digest(DigestMode::ExactInternal).unwrap()
    )));
}
#[cfg(feature = "std")]
#[test]
fn restored_workers_share_wire_image() {
    let mut a = World3d::new();
    populate(&mut a, SimdMode::Scalar4);
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    for _ in 0..3 {
        a.step(DT).unwrap();
    }
    let mut reference = Vec::new();
    a.encode_binary_state(&mut reference).unwrap();
    for n in 1..=16 {
        let pool = ResidentThreadPool::new(n);
        let mut b = World3d::new();
        b.register_extension(Box::new(Counter(0))).unwrap();
        b.decode_binary_state(&bytes).unwrap();
        for _ in 0..3 {
            b.step_with_scheduler(DT, &pool).unwrap();
        }
        let mut out = Vec::new();
        b.encode_binary_state(&mut out).unwrap();
        assert!(reference == out, "{n} workers");
    }
}
#[cfg(feature = "articulation")]
#[test]
fn floating_articulation_contact_cache() {
    let mut a = World3d::new();
    let ground = a
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    a.attach_shape(
        ground,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(4., 0.5, 4.)).unwrap(),
        )),
    )
    .unwrap();
    let root = LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::splat(1.));
    let tree = ArticulationTree::new(
        Base::Floating(root),
        Transform3 {
            p: Vec3::Y * 0.5,
            q: Quat::IDENTITY,
        },
    )
    .unwrap();
    let id = a.create_articulation(tree).unwrap();
    let link = a.articulation_link(id, 0).unwrap();
    a.attach_articulation_shape(link, ShapeDesc3d::new(ball()))
        .unwrap();
    for _ in 0..60 {
        a.step(DT).unwrap();
    }
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World3d::new();
    b.decode_binary_state(&bytes).unwrap();
    let mut again = Vec::new();
    b.encode_binary_state(&mut again).unwrap();
    assert_eq!(bytes, again);
    for _ in 0..60 {
        a.step(DT).unwrap();
        b.step(DT).unwrap();
        assert_eq!(
            a.state_digest(DigestMode::ExactInternal).unwrap(),
            b.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}
#[test]
fn chunk_leaf_filters_and_original_ids() {
    let mut a = World3d::new();
    let leaves = (0..12)
        .rev()
        .map(|i| {
            let p = Vec3::X * (i as f32 * 2.);
            foundation::bvh::Bvh4Leaf3d {
                bounds: Aabb3::new(p - Vec3::splat(0.5), p + Vec3::splat(0.5)),
                leaf_id: i + 7,
                tie_key: u64::from(i) + 1024,
                filter: CollisionFilter {
                    memberships: 2,
                    filters: 4,
                },
            }
        })
        .collect();
    let chunk = a
        .mount_static_chunk(StaticChunkBvh4_3d::prepare(DVec3::ZERO, leaves))
        .unwrap();
    a.sync_queries().unwrap();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World3d::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(ray(&a), ray(&b));
    let mut again = Vec::new();
    b.encode_binary_state(&mut again).unwrap();
    assert_eq!(bytes, again);
    a.unmount_static_chunk(chunk).unwrap();
    b.unmount_static_chunk(chunk).unwrap();
    assert_eq!(
        a.state_digest(DigestMode::ExactInternal).unwrap(),
        b.state_digest(DigestMode::ExactInternal).unwrap()
    );
}

#[test]
fn min_thickness_scaled_3d_and_canonical_zero_round_trip() {
    let mut a = World3d::new();
    a.set_gravity(Vec3::new(-0.0, -9.81, -0.0)).unwrap();
    let st = a.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let min_sphere = ScaledShape3d::try_new(
        Shape3d::Sphere(Sphere3d::try_new(0.0025_f32).unwrap()),
        Vec3::splat(1.5672_f32),
    )
    .unwrap();
    let min_hull = ScaledShape3d::try_new(
        Shape3d::ConvexHull(Arc::new(
            ConvexHull3d::from_box(Vec3::splat(0.0025_f32)).unwrap(),
        )),
        Vec3::splat(1.5672_f32),
    )
    .unwrap();
    a.attach_shape(st, ShapeDesc3d::new(Shape3d::Scaled(Arc::new(min_sphere))))
        .unwrap();
    a.attach_shape(st, ShapeDesc3d::new(Shape3d::Scaled(Arc::new(min_hull))))
        .unwrap();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World3d::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        a.state_digest(DigestMode::ExactInternal).unwrap(),
        b.state_digest(DigestMode::ExactInternal).unwrap()
    );
    let mut reencoded = Vec::new();
    b.encode_binary_state(&mut reencoded).unwrap();
    assert_eq!(bytes, reencoded);
    a.set_gravity(Vec3::new(0.0, -9.81, 0.0)).unwrap();
    let mut pos_zero = Vec::new();
    a.encode_binary_state(&mut pos_zero).unwrap();
    assert_eq!(bytes, pos_zero);
}

#[test]
fn amplified_meta_rollback_budget_is_rejected() {
    use foundation::binary::{BinaryWriter, WorldKind, append_section, decode_frame, encode_frame};
    let a = World3d::new();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let frame = decode_frame(&bytes, WorldKind::World3d, BinaryLimits::default()).unwrap();
    // Rewrite META section to set budget = Some((0, 0, 8_388_608, 8192)).
    let payload = frame.payload;
    let meta_len = u64::from_le_bytes(payload[8..16].try_into().unwrap()) as usize;
    let meta = &payload[16..16 + meta_len];
    let rest = &payload[16 + meta_len..];
    // Last byte of empty META is `0` (budget == None); replace with `1` + (0, 0, 8_388_608, 8192).
    assert_eq!(*meta.last().unwrap(), 0);
    let mut bad_meta = meta[..meta.len() - 1].to_vec();
    let mut mw = BinaryWriter::new(&mut bad_meta);
    mw.u8(1).unwrap();
    mw.u64(0).unwrap();
    mw.u64(0).unwrap();
    mw.u64(8_388_608).unwrap();
    mw.u64(8192).unwrap();
    let mut new_payload = Vec::new();
    append_section(&mut new_payload, u32::from_le_bytes(*b"META"), 1, &bad_meta).unwrap();
    new_payload.extend_from_slice(rest);
    let mut bad_frame = Vec::new();
    encode_frame(
        &mut bad_frame,
        WorldKind::World3d,
        frame.required_capabilities,
        &new_payload,
    )
    .unwrap();
    let mut dst = World3d::new();
    assert!(dst.decode_binary_state(&bad_frame).is_err());
}

#[test]
fn usize_max_min_parallel_color_constraints_round_trips() {
    let cfg = SolverConfig {
        min_parallel_color_constraints: usize::MAX,
        ..SolverConfig::default()
    };
    let a = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), cfg).unwrap();
    let mut saved = Vec::new();
    a.encode_binary_state(&mut saved).unwrap();
    let mut b = World3d::new();
    b.decode_binary_state(&saved).unwrap();
    assert_eq!(b.config().min_parallel_color_constraints, usize::MAX);
    let mut again = Vec::new();
    b.encode_binary_state(&mut again).unwrap();
    assert_eq!(saved, again);
}
