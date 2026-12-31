use super::*;

struct Compare;
impl SimdDispatch for Compare {
    type Output = ();
    fn call<S: Simd>(self, s: S) {
        if S::LANES == 8 {
            compare::<S, 8>(s);
        } else {
            compare::<S, 4>(s);
        }
    }
}

#[test]
fn hinge_and_fixed_match_scalar_after_each_pass() {
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        dispatch_simd(SimdLevel::resolve(mode), Compare);
    }
}

fn compare<S: Simd, const W: usize>(s: S) {
    let h = 1. / 240.;
    let paths = crate::path::PathRegistry::default();
    let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
    for (kind, row) in [
        (Kind::Fixed, JointKind3d::Fixed),
        (Kind::Hinge, JointKind3d::Revolute(Default::default())),
    ] {
        let mut batch = Batch::<W, Joints<W>> {
            len: W,
            h: Column([h; W]),
            rate: [Rate { steps: 1, iters: 1 }; W],
            ..Default::default()
        };
        batch.data.kind = kind;
        batch.data.anchors.reset(W);
        let mut a = [Rigid::default(); W];
        let mut b = a;
        for i in 0..W {
            let t = (i + 1) as f32 * 0.07;
            a[i].rotation = Quat::from_axis_angle(Vec3::Y, t);
            b[i].rotation = Quat::from_axis_angle(Vec3::Z, -t);
            a[i].inv_mass = Vec3::splat(0.75);
            b[i].inv_mass = Vec3::splat(1.5);
            a[i].inv_i = SymMat3::from_diagonal(Vec3::new(1., 2., 3.));
            b[i].inv_i = SymMat3 {
                yz: 0.3,
                ..a[i].inv_i
            };
            a[i].state.ang_vel = Vec3::new(0.2, 0.6, -t);
            b[i].state.lin_vel = Vec3::new(t, -3., 1.);
            b[i].state.ang_vel = Vec3::new(-2., 13., 9.);
            batch.a.set_fast(i, &a[i], false);
            batch.b.set_fast(i, &b[i], false);
            batch.data.a[i] = a[i].rotation;
            batch.data.b[i] = b[i].rotation;
            let mut j = Joint::new(
                JointFrame3d {
                    local_anchor_a: Vec3::new(0.08, t, -0.3),
                    local_anchor_b: Vec3::new(0.22, -t, 0.1),
                    ..Default::default()
                },
                row,
            );
            j.hertz = if i % 2 == 0 { 0. } else { 12. };
            j.linear = Vec3::new(t, 0.5, -0.2);
            j.angular = Vec3::new(0.1, t, 0.07);
            j.rows[4] = 0.05;
            j.rows[5] = -t;
            j.prepare(Vec3::Y * (2. * t), &a[i], &b[i], h);
            batch.data.anchors.set(i, &j);
            batch.data.joint[i] = j;
        }
        let mut scalar = batch.data.joint;
        let mut x = a.map(|r| r.state);
        let mut y = b.map(|r| r.state);
        for (pass, phase) in [
            (Pass::Warm, Phase::Warm),
            (Pass::Push, Phase::Push),
            (Pass::Relax, Phase::Relax),
        ] {
            if pass == Pass::Relax {
                for i in 0..W {
                    b[i].state.delta_rot = Quat::from_axis_angle(Vec3::X, 0.03);
                    b[i].state.delta_pos = Vec3::Y * 0.01;
                    y[i].delta_rot = b[i].state.delta_rot;
                    y[i].delta_pos = b[i].state.delta_pos;
                }
            }
            batch.run(
                s,
                &mut x,
                &mut y,
                pass,
                0,
                0,
                SolverConfig::default(),
                &paths,
            );
            for i in 0..W {
                scalar[i].solve(&mut a[i], &mut b[i], h, phase, &paths);
                for (wide, expected) in [(x[i], a[i].state), (y[i], b[i].state)] {
                    assert_eq!(bits(wide.lin_vel), bits(expected.lin_vel));
                    assert_eq!(bits(wide.ang_vel), bits(expected.ang_vel));
                }
                assert_eq!(
                    bits(batch.data.anchors.linear.get(i)),
                    bits(scalar[i].linear)
                );
                assert_eq!(bits(batch.data.joint[i].angular), bits(scalar[i].angular));
                assert_eq!(
                    batch.data.joint[i].rows.map(f32::to_bits),
                    scalar[i].rows.map(f32::to_bits)
                );
            }
        }
    }
}

#[test]
fn passive_friction_changes_hinge_partition() {
    let plain = JointDesc3d::revolute(BodyId::NULL, BodyId::NULL, Default::default(), None, None);
    assert!(Kind::joint(plain) == Kind::Hinge);
    assert!(Kind::joint(plain.with_max_friction_torque(1.)) == Kind::Joint);
}
