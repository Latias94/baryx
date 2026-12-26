//! Every host backend and every worker count must reproduce the scalar trace.
#![forbid(unsafe_code)]
use baryx_3d::*;
use baryx_softbody::*;

fn trace(mode: SimdMode, pool: &dyn TaskScheduler) -> Vec<[u8; 32]> {
    let mut w = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            simd_mode: mode,
            ..Default::default()
        },
    )
    .unwrap();
    let body = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.4, -0.45, 0.08)))
        .unwrap();
    w.attach_shape(
        body,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.08).unwrap())),
    )
    .unwrap();
    let mut add = |id, asset, p| {
        SoftBodyController3d::register(
            &mut w,
            id,
            asset,
            BodyPose3d::new(p, Quat::IDENTITY),
            SoftBodyConfig3d {
                substeps: 2,
                iterations: 2,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let mut sheet = add(
        1,
        SoftBodyAsset3d::cloth_grid(13, 11, 0.08, 0.03, 1e-5, 0.002).unwrap(),
        Vec3::ZERO,
    );
    let mut cube = add(
        2,
        SoftBodyAsset3d::tetrahedral_box(2, 2, 2, 0.1, 0.1, 1e-6, 1e-9).unwrap(),
        Vec3::X * 2.,
    );
    cube.set_particle_pin(0, Vec3::X * 2.).unwrap();
    sheet.set_wind(Vec3::Z * 2.).unwrap();
    // A non-multiple of eight with enough independent rows to occupy all 16 stripes.
    let mut rest = Vec::new();
    let mut edges = Vec::new();
    let mut weights = Vec::new();
    for i in 0..513 {
        let p = Vec3::X * (i as f32 * 0.01);
        rest.extend([p, p - Vec3::Y]);
        weights.extend([0., 1.]);
        edges.push(DistanceConstraint3d::new(
            [2 * i, 2 * i + 1],
            1.,
            i as f32 * 1e-7,
        ));
    }
    let a = SoftBodyAsset3d::try_new(rest, weights, vec![0.; 1026], edges, vec![], vec![]).unwrap();
    let mut springs = SoftBodyController3d::register(
        &mut w,
        3,
        a,
        BodyPose3d::new(Vec3::Y * 5., Quat::IDENTITY),
        SoftBodyConfig3d {
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();
    let mut log = Vec::new();
    for _ in 0..3 {
        let dt = 1. / 60.;
        cube.prepare_step(&mut w, dt, pool).unwrap();
        springs.prepare_step(&mut w, dt, pool).unwrap();
        sheet.step_with_scheduler(&mut w, dt, pool).unwrap();
        log.extend([
            sheet.state_digest(),
            cube.state_digest(),
            springs.state_digest(),
            w.state_digest(DigestMode::ExactInternal).unwrap(),
        ]);
    }
    log
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[test]
fn bit_exact_across_backends_and_workers() {
    let reference = trace(SimdMode::Scalar4, &InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        assert_eq!(pool.worker_count(), workers);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            assert_eq!(
                reference,
                trace(mode, &pool),
                "{mode:?} with {workers} workers"
            );
        }
    }
}

#[test]
fn portable_trace() {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    assert_eq!(
        baryx_foundation::simd::SimdLevel::detect(),
        baryx_foundation::simd::SimdLevel::Wasm128
    );
    let mut h = baryx_foundation::hash::CanonicalHasher::new("baryx.softbody.test.v1");
    for digest in trace(SimdMode::Auto, &InlineScheduler) {
        for word in digest.as_chunks::<4>().0 {
            h.push_u32(u32::from_le_bytes(*word));
        }
    }
    // One fixed reference shared by native and wasm32, including the rigid host.
    // Regenerated after Phase H exact O(1) `body_mobility_world`, `Mat3` box-box narrowphase,
    // and symmetric 2x2 paired Finish(1) propagation.
    assert_eq!(
        h.finalize(),
        [
            206, 22, 78, 111, 106, 245, 22, 53, 60, 133, 138, 127, 96, 161, 151, 129, 93, 170, 192,
            158, 251, 59, 59, 253, 45, 216, 82, 213, 17, 194, 209, 34
        ]
    );
}
