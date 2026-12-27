//! Shared deterministic generators, VHACD hull builders, and validation utilities for torture tests.

use std::sync::{Arc, OnceLock};

use baryx::d3::{
    BodyDesc3d, BodyId, BodyPose3d, Box3d, ConvexHull3d, HeightField3d, MutableCompoundShape3d,
    Shape3d, ShapeDesc3d, TriMesh3d, Vec3, VoxelGrid3d, World3dCore, WorldPos3,
};
use baryx::math::min_f32;
use baryx::vehicle::{
    AntiRollBarDesc, DifferentialDesc, DifferentialKind, VehicleDesc3d, WheelDesc3d,
};
use baryx::vhacd::{FillMode, VhacdParams, decompose_mesh};

/// Deterministic SplitMix64 PRNG for repeatable sequence fuzzing.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    pub fn f32_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / 16_777_216.0
    }

    pub fn f32_signed(&mut self, scale: f32) -> f32 {
        (self.f32_unit() * 2.0 - 1.0) * scale
    }
}

/// Appends a watertight axis-aligned box triangle shell to `(verts, tris)`.
pub(crate) fn append_box_mesh(
    verts: &mut Vec<Vec3>,
    tris: &mut Vec<[u32; 3]>,
    min: Vec3,
    max: Vec3,
) {
    let base = verts.len() as u32;
    let corners = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(max.x, max.y, max.z),
        Vec3::new(min.x, max.y, max.z),
    ];
    verts.extend_from_slice(&corners);
    let faces = [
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
    ];
    for f in faces {
        tris.push([base + f[0], base + f[1], base + f[2]]);
    }
}

/// Builds a watertight concave U-shaped boat hull triangle soup.
pub(crate) fn build_concave_boat_mesh() -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    // Bottom keel plate.
    append_box_mesh(
        &mut verts,
        &mut tris,
        Vec3::new(-1.1, -0.25, -0.65),
        Vec3::new(1.1, 0.0, 0.65),
    );
    // Port gunwale.
    append_box_mesh(
        &mut verts,
        &mut tris,
        Vec3::new(-1.1, 0.0, -0.65),
        Vec3::new(1.1, 0.45, -0.40),
    );
    // Starboard gunwale.
    append_box_mesh(
        &mut verts,
        &mut tris,
        Vec3::new(-1.1, 0.0, 0.40),
        Vec3::new(1.1, 0.45, 0.65),
    );
    // Bow bulkhead.
    append_box_mesh(
        &mut verts,
        &mut tris,
        Vec3::new(0.85, 0.0, -0.40),
        Vec3::new(1.1, 0.45, 0.40),
    );
    (verts, tris)
}

/// Cooks the concave U-shaped boat mesh into >= 2 deterministic convex hulls.
pub(crate) fn cook_concave_boat_hulls() -> Vec<ConvexHull3d> {
    let (verts, tris) = build_concave_boat_mesh();
    let params = VhacdParams {
        resolution: 18,
        max_convex_hulls: 8,
        concavity: 0.015,
        fill_mode: FillMode::FloodFill,
        ..Default::default()
    };
    let output = decompose_mesh(&verts, &tris, &params).expect("VHACD concave boat must cook");
    assert!(
        output.hulls.len() >= 2,
        "concave boat mesh should decompose into >= 2 hulls, got {}",
        output.hulls.len()
    );
    output.hulls
}

/// Cached cooked VHACD hulls so repeated seeds/variants avoid redundant voxelization.
pub(crate) fn cached_boat_hulls() -> &'static [ConvexHull3d] {
    static HULLS: OnceLock<Vec<ConvexHull3d>> = OnceLock::new();
    HULLS.get_or_init(cook_concave_boat_hulls)
}

/// Builds a `MutableCompoundShape3d` from the cached VHACD boat hulls at `density`.
pub(crate) fn boat_compound(density: f32) -> MutableCompoundShape3d {
    MutableCompoundShape3d::from_hulls_with_density(cached_boat_hulls(), density)
        .expect("from_hulls_with_density must succeed")
}

/// Builds a terraced shoreline `VoxelGrid3d` with 4 ascending steps along +X.
pub(crate) fn build_terraced_voxel_stairs() -> Arc<VoxelGrid3d> {
    let mut coords = Vec::new();
    for z in 0..6u32 {
        for x in 0..8u32 {
            let max_y = (x / 2).min(3);
            for y in 0..=max_y {
                coords.push([x, y, z]);
            }
        }
    }
    Arc::new(
        VoxelGrid3d::try_from_coords(Vec3::new(0.5, 0.25, 0.5), &coords)
            .expect("voxel shoreline must build"),
    )
}

/// Builds a static `TriMesh3d` wedge ramp rising along +X from y=0 to y=1.0.
pub(crate) fn build_ramp_trimesh() -> Arc<TriMesh3d> {
    let verts = vec![
        Vec3::new(0.0, 0.0, -2.0),
        Vec3::new(4.0, 0.0, -2.0),
        Vec3::new(4.0, 1.0, -2.0),
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(4.0, 0.0, 2.0),
        Vec3::new(4.0, 1.0, 2.0),
    ];
    let tris = vec![
        // Sloped top deck (+Y/+X normal).
        [0, 3, 5],
        [0, 5, 2],
        // Vertical back face.
        [1, 2, 5],
        [1, 5, 4],
        // Bottom face.
        [0, 1, 4],
        [0, 4, 3],
        // Sides.
        [0, 2, 1],
        [3, 4, 5],
    ];
    Arc::new(TriMesh3d::try_new(verts, tris).expect("ramp trimesh must build"))
}

/// Builds a gentle undulating `HeightField3d` chunk suitable for vehicles and props.
pub(crate) fn build_heightfield_chunk() -> Arc<HeightField3d> {
    let rows = 9u32;
    let cols = 9u32;
    let mut heights = Vec::with_capacity((rows * cols) as usize);
    for r in 0..rows {
        for c in 0..cols {
            let h = 0.08 * min_f32(((r as f32) * 0.5 - 2.0).abs(), 1.0)
                + 0.04 * (((r + c) % 3) as f32 - 1.0);
            heights.push(h);
        }
    }
    Arc::new(
        HeightField3d::try_new(rows, cols, Vec3::new(1.5, 1.0, 1.5), heights, None, None)
            .expect("heightfield chunk must build"),
    )
}

/// Standard 4-wheel car descriptor with anti-roll bars and limited-slip rear differential.
pub(crate) fn four_wheel_car_desc() -> VehicleDesc3d {
    let mut fl = WheelDesc3d::new(Vec3::new(-0.85, 0.0, 1.25));
    fl.steer = true;
    let mut fr = WheelDesc3d::new(Vec3::new(0.85, 0.0, 1.25));
    fr.steer = true;
    let rl = WheelDesc3d::new(Vec3::new(-0.85, 0.0, -1.25));
    let rr = WheelDesc3d::new(Vec3::new(0.85, 0.0, -1.25));
    let mut desc = VehicleDesc3d::new(vec![fl, fr, rl, rr]);
    desc.anti_roll_bars.push(AntiRollBarDesc {
        left: 0,
        right: 1,
        stiffness: 1800.0,
    });
    desc.differentials.push(DifferentialDesc {
        left: 2,
        right: 3,
        kind: DifferentialKind::LimitedSlip {
            max_bias_ratio: 2.5,
        },
        torque_share: 1.0,
    });
    desc
}

/// Spawns a dynamic box chassis suitable for cars, motorcycles, or tracked vehicles.
pub(crate) fn spawn_vehicle_chassis<P: WorldPos3>(
    world: &mut World3dCore<P>,
    pos: P,
    half_extents: Vec3,
    density: f32,
) -> BodyId {
    let body = world
        .create_body(BodyDesc3d::dynamic_at(pos))
        .expect("chassis body creation must succeed");
    let mut shape = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(half_extents).expect("valid chassis box"),
    ));
    shape.density = density;
    world
        .attach_shape(body, shape)
        .expect("chassis shape attachment must succeed");
    body
}

/// Asserts that every live body in `world` has strictly finite poses and velocities.
pub(crate) fn assert_world_all_finite<P: WorldPos3>(world: &World3dCore<P>, ctx: &str) {
    world.visit_bodies(|id, pose: BodyPose3d<P>| {
        assert!(
            pose.p.to_dvec3().is_finite() && pose.q.is_finite(),
            "{ctx}: non-finite pose on body {id:?}: {:?}",
            pose.p.to_dvec3()
        );
        if let Some((lin, ang)) = world.body_velocity(id) {
            assert!(
                lin.is_finite() && ang.is_finite(),
                "{ctx}: non-finite velocity on body {id:?}: lin={lin:?} ang={ang:?}"
            );
        }
    });
}

/// Keep checkpoints in stable host order. Validate every participant before any install.
#[derive(Clone, Debug)]
pub(crate) struct HostState(Vec<Vec<u8>>);
impl HostState {
    pub fn capture<P>(participants: &[&dyn baryx::RollbackParticipant<P>]) -> Self {
        Self(
            participants
                .iter()
                .map(|p| {
                    let mut bytes = Vec::new();
                    p.capture_state(&mut bytes);
                    bytes
                })
                .collect(),
        )
    }
    pub fn restore<P>(&self, participants: &mut [&mut dyn baryx::RollbackParticipant<P>]) {
        assert_eq!(participants.len(), self.0.len());
        for (p, bytes) in participants.iter().zip(&self.0) {
            p.validate_state(bytes).unwrap();
        }
        for (p, bytes) in participants.iter_mut().zip(&self.0) {
            p.restore_state(bytes).unwrap();
        }
    }
}
pub(crate) fn host_digest<P>(participants: &[&dyn baryx::RollbackParticipant<P>]) -> [u8; 32] {
    let mut hash = baryx::foundation::hash::CanonicalHasher::new("baryx.test.host.v1");
    for p in participants {
        p.encode_deterministic(&mut hash);
    }
    hash.finalize()
}
