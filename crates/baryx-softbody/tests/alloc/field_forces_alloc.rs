//! Force kernels operate on live particle state, including sleeping frames.
use crate::COUNTER;
use baryx_3d::*;
use baryx_softbody::*;

#[test]
fn all_particle_fields_wake_and_reuse_storage() {
    let _guard = crate::MEASURE.lock().unwrap();
    const DT: f32 = 1. / 60.;
    let run = |mode| {
        let mut world = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let mut fields = PhysicsAreaSystem3d::new();
        fields
            .add_area(PhysicsAreaDesc3d {
                gravity: AreaGravityMode3d::Additive(Vec3::Z),
                ..Default::default()
            })
            .unwrap();
        let surface = BuoyancySurface3d::try_new(Vec3::Y, Vec3::Y, 1000.).unwrap();
        let blast = ExplosionDesc3d::new(-Vec3::X, 2., 0., 10.);
        [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| {
            // Let the area accelerate a gravity-responsive particle in a weightless world.
            if axis == Vec3::Z {
                world.set_gravity(Vec3::ZERO).unwrap();
            }
            let asset = SoftBodyAsset3d::try_new(
                vec![Vec3::ZERO, Vec3::X * 0.4],
                vec![1., 0.],
                vec![0.1; 2],
                vec![],
                vec![],
                vec![],
            )
            .unwrap();
            let mut soft = SoftBodyController3d::new(
                asset,
                BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
                SoftBodyConfig3d {
                    allow_sleeping: true,
                    gravity_scale: if axis == Vec3::Z { 1. } else { 0. },
                    sleep_time_threshold: 0.05,
                    ..Default::default()
                },
            )
            .unwrap();
            for _ in 0..8 {
                soft.step(&mut world, DT).unwrap();
                world.step(DT).unwrap();
            }
            assert!(soft.is_sleeping());
            let query = world.sync_queries().unwrap();
            let apply = |s: &mut SoftBodyController3d| {
                if axis == Vec3::X {
                    s.apply_explosion(&query, &blast)
                } else if axis == Vec3::Y {
                    s.apply_buoyancy(&query, &surface, DT)
                } else {
                    s.apply_area_fields(&query, &fields, DT)
                }
            };
            assert_eq!(apply(&mut soft).unwrap(), 1);
            assert!(!soft.is_sleeping());
            let before = COUNTER.counts();
            assert_eq!(apply(&mut soft).unwrap(), 1);
            let after = COUNTER.counts();
            if std::env::var_os("NEXTEST").is_some() {
                assert_eq!(before, after);
            }
            assert!(soft.particle_velocity(0).unwrap().dot(axis) > 0.);
            assert_eq!(soft.particle_velocity(1).unwrap(), Vec3::ZERO);
            soft.step(&mut world, DT).unwrap();
            assert!(soft.particle_position(0).unwrap().dot(axis) > 0.);
            soft.state_digest()
        })
    };
    let reference = run(SimdMode::Scalar4);
    assert_eq!(run(SimdMode::Wide4), reference);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(run(SimdMode::Avx2), reference);
}
