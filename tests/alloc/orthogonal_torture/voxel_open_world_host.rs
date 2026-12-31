//! A host streams a square window along +Z. Chunk keys and edit coordinates stay in
//! map space, even when the camera rebases the physics world.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

use baryx::RollbackParticipant;
use baryx::character::{CharacterSettings3d, CharacterVirtual3dF64, GroundState, UpdateSettings};
use baryx::d3::{
    BinaryLimitKind, BinaryLimits, BodyDesc3d, BodyId, BodyPose3d, Box3d, CommandBuffer3d,
    CustomConstraintRegistry3d, DVec3, DigestMode, InlineScheduler, PhysicsError, Quat,
    QueryFilter3d, Shape3d, ShapeDesc3d, ShapeId, SimdMode, SolverConfig, Sphere3d, Vec3,
    VoxelBoundaryHalo3d, VoxelGrid3d, World3dF64,
};
use baryx::foundation::binary::{BinaryBudget, WorldKind, decode_frame_with_budget};
use baryx::ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3dF64};
use baryx::vehicle::{
    DifferentialDesc, DifferentialKind, VehicleCodec3d, VehicleController3dF64, VehicleDesc3d,
    VehicleInput, WheelDesc3d,
};

use super::GRAVITY_3D;

const DT: f32 = 1.0 / 30.0;
const BASE: DVec3 = DVec3::new(10_000.0, 0.0, -8_000.0);
const N: u32 = 16;
const DIMS: [u32; 3] = [N; 3];
const SIDE: f64 = N as f64;
type Key = (i32, i32);

struct Chunk {
    grid: Arc<VoxelGrid3d>,
    body: BodyId,
    shape: ShapeId,
}

struct Terrain {
    chunks: BTreeMap<Key, Chunk>,
    anchor: DVec3,
    width: i32,
    rear: i32,
    seen: usize,
}

impl Terrain {
    fn new(world: &mut World3dF64, width: i32) -> Self {
        let mut terrain = Self {
            chunks: BTreeMap::new(),
            anchor: BASE,
            width,
            rear: 0,
            seen: 0,
        };
        for z in 0..width {
            terrain.mount_row(world, z);
        }
        terrain.publish(world, terrain.chunks.keys().copied().collect());
        assert_eq!(terrain.chunks.len(), (width * width) as usize);
        terrain
    }

    fn mount_row(&mut self, world: &mut World3dF64, z: i32) {
        for x in 0..self.width {
            let corner = self.anchor + DVec3::new(f64::from(x) * SIDE, -SIDE, f64::from(z) * SIDE);
            let body = world.create_body(BodyDesc3d::static_at(corner)).unwrap();
            let grid =
                Arc::new(VoxelGrid3d::try_new(DIMS, Vec3::ONE, vec![0xff; 512], None).unwrap());
            let shape = world
                .attach_shape(body, ShapeDesc3d::new(Shape3d::Voxels(grid.clone())))
                .unwrap();
            assert!(
                self.chunks
                    .insert((x, z), Chunk { grid, body, shape })
                    .is_none()
            );
            self.seen += 1;
        }
    }

    // One vertical layer. The +/-Y faces and edges running along X or Z border air.
    fn halo(&self, (x, z): Key) -> VoxelBoundaryHalo3d {
        let mut halo = VoxelBoundaryHalo3d::try_empty_with_edges(DIMS).unwrap();
        for (offset, face, near) in [(-1, 0, N - 1), (1, 1, 0)] {
            if let Some(side) = self.chunks.get(&(x + offset, z)) {
                for y in 0..N {
                    for t in 0..N {
                        halo.set_face_solid(face, y, t, side.grid.is_solid(near, y, t))
                            .unwrap();
                    }
                }
            }
            if let Some(side) = self.chunks.get(&(x, z + offset)) {
                for y in 0..N {
                    for t in 0..N {
                        halo.set_face_solid(4 + face, t, y, side.grid.is_solid(t, y, near))
                            .unwrap();
                    }
                }
            }
            // Y-running strips occupy indices 4..8 with X as the low sign bit.
            for (dz, sign, other) in [(-1, 0, N - 1), (1, 1, 0)] {
                if let Some(diagonal) = self.chunks.get(&(x + offset, z + dz)) {
                    for y in 0..N {
                        halo.set_edge_solid(
                            4 + face + 2 * sign,
                            y,
                            diagonal.grid.is_solid(near, y, other),
                        )
                        .unwrap();
                    }
                }
            }
        }
        halo
    }

    // Take all occupancy changes first, then publish each changed shape exactly once.
    fn publish(&mut self, world: &mut World3dF64, keys: BTreeSet<Key>) {
        for &key in &keys {
            let halo = self.halo(key);
            let chunk = self.chunks.get_mut(&key).unwrap();
            Arc::make_mut(&mut chunk.grid)
                .try_set_boundary_halo(Some(halo))
                .unwrap();
            world
                .replace_shape(chunk.shape, Shape3d::Voxels(chunk.grid.clone()))
                .unwrap();
        }
        world.sync_queries().unwrap();
        for &key in &keys {
            let chunk = &self.chunks[&key];
            let Shape3d::Voxels(grid) = &world.shape(chunk.shape).unwrap().shape else {
                panic!("lost chunk {key:?}")
            };
            // With no upper layer every occupied chunk has at least one exposed top.
            assert_eq!(grid.has_exposed_surface(), grid.solid_count() != 0);
            assert!(Arc::ptr_eq(grid, &chunk.grid));
        }
        world.validate_invariants().unwrap();
    }

    fn edit(
        &mut self,
        world: &mut World3dF64,
        xs: Range<u32>,
        zs: Range<u32>,
        depth: Range<u32>,
        solid: bool,
    ) {
        let mut edits = BTreeMap::<Key, Vec<_>>::new();
        let mut dirty = BTreeSet::new();
        for z in zs {
            for x in xs.clone() {
                let key = ((x / N) as i32, (z / N) as i32);
                for d in depth.clone() {
                    let y = N - 1 - d;
                    let cell = [x % N, y, z % N];
                    assert_ne!(self.chunks[&key].grid.is_solid(cell[0], y, cell[2]), solid);
                    edits.entry(key).or_default().push((cell, solid));
                }
                // A corner edit changes the diagonal strip as well as both face bitmaps.
                for i in x - 1..=x + 1 {
                    for j in z - 1..=z + 1 {
                        dirty.insert(((i / N) as i32, (j / N) as i32));
                    }
                }
            }
        }
        for (key, batch) in edits {
            let grid = &mut self.chunks.get_mut(&key).unwrap().grid;
            Arc::make_mut(grid).try_modify_cells(&batch).unwrap();
        }
        self.publish(world, dirty);
    }

    fn advance(&mut self, world: &mut World3dF64) {
        let frontier = self.rear + self.width;
        let mut dirty = BTreeSet::new();
        for x in 0..self.width {
            let old = self.chunks.remove(&(x, self.rear)).unwrap();
            world.destroy_body(old.body).unwrap();
            assert!(world.shape(old.shape).is_none());
            assert!(world.body_transform(old.body).is_none());
            dirty.extend([(x, self.rear + 1), (x, frontier - 1), (x, frontier)]);
        }
        self.rear += 1;
        self.mount_row(world, frontier);
        self.publish(world, dirty);
        assert_eq!(self.chunks.len(), (self.width * self.width) as usize);
        for x in 0..self.width {
            let face = |z, cell, side| {
                self.chunks[&(x, z)]
                    .grid
                    .face_triangle(8, 15, cell, side, 0)
                    .is_some()
            };
            assert!(face(self.rear, 0, 4));
            assert!(!face(frontier - 1, 15, 5));
            assert!(!face(frontier, 0, 4));
            assert!(face(frontier, 15, 5));
        }
        self.probe(world, 8, frontier as u32 * N, 0);
        let old = self.anchor + DVec3::new(8.5, 1.0, f64::from(self.rear) * SIDE - 0.5);
        assert!(
            world
                .cast_ray_f64(old, -Vec3::Y, 4.0, QueryFilter3d::ALL)
                .unwrap()
                .is_none()
        );
    }

    fn probe(&self, world: &World3dF64, x: u32, z: u32, depth: u32) {
        let start = self.anchor + DVec3::new(f64::from(x) + 0.5, 2.0, f64::from(z) + 0.5);
        let filter = QueryFilter3d {
            body_types: 1,
            ..QueryFilter3d::ALL
        };
        let hit = world
            .cast_ray_f64(start, -Vec3::Y, 6.0, filter)
            .unwrap()
            .unwrap();
        let chunk = &self.chunks[&((x / N) as i32, (z / N) as i32)];
        assert_eq!((hit.body_id, hit.shape_id), (chunk.body, chunk.shape));
        assert_eq!(hit.t, 2.0 + f64::from(depth));
        assert_eq!(hit.normal, Vec3::Y);
        assert!(
            chunk
                .grid
                .face_triangle(x % N, N - 1 - depth, z % N, 3, 0)
                .is_some()
        );
    }

    // Excavate a full-depth ravine, then span it before the next physics tick.
    // The same shape handle must leave and re-enter the query tree.
    fn road_bridge(&mut self, world: &mut World3dF64) {
        let key = (1, 6);
        let shape = self.chunks[&key].shape;
        self.probe(world, 22, 96, 0);
        self.edit(world, 16..32, 96..112, 0..N, false);
        assert!(!self.chunks[&key].grid.has_exposed_surface());
        let anchor = self.anchor;
        let misses = |world: &World3dF64, x| {
            let start = anchor + DVec3::new(x, 2.0, 96.5);
            world
                .cast_ray_f64(start, -Vec3::Y, SIDE + 3.0, QueryFilter3d::ALL)
                .unwrap()
                .is_none()
        };
        assert!(misses(world, 22.5));
        assert!(
            self.chunks[&(1, 5)]
                .grid
                .face_triangle(6, 15, 15, 5, 0)
                .is_some()
        );
        self.edit(world, 20..25, 96..112, 0..1, true);
        assert_eq!(self.chunks[&key].shape, shape);
        assert_eq!(self.chunks[&key].grid.solid_count(), 5 * 16);
        assert!(self.chunks[&key].grid.has_exposed_surface());
        self.probe(world, 22, 96, 0);
        self.probe(world, 22, 111, 0);
        assert!(misses(world, 19.5));
        assert!(
            self.chunks[&(1, 5)]
                .grid
                .face_triangle(6, 15, 15, 5, 0)
                .is_none()
        );
        assert!(
            self.chunks[&(1, 7)]
                .grid
                .face_triangle(6, 15, 0, 4, 0)
                .is_none()
        );
    }

    fn trench(&mut self, world: &mut World3dF64, seam: u32) {
        // Stop the first cut exactly on the X boundary. Both untouched neighbors must
        // expose a wall and update their diagonal strip before the second cut arrives.
        self.edit(world, 29..32, seam - 1..seam + 1, 0..2, false);
        let row = (seam / N) as i32;
        for (z, cell, edge) in [(row - 1, 15, 6), (row, 0, 4)] {
            let wall = &self.chunks[&(2, z)].grid;
            assert!(wall.face_triangle(0, 15, cell, 0, 0).is_some());
            assert!(!wall.boundary_halo().unwrap().edge_solid(edge, 15));
        }
        self.probe(world, 31, seam, 2);
        self.probe(world, 32, seam, 0);
        self.edit(world, 32..35, seam - 1..seam + 1, 0..2, false);
        for z in [seam - 1, seam] {
            self.probe(world, 32, z, 2);
        }
        self.check_corner(seam, false);
    }

    fn bridge(&mut self, world: &mut World3dF64, seam: u32) {
        self.edit(world, 31..34, seam - 1..seam + 1, 0..1, true);
        for z in [seam - 1, seam] {
            self.probe(world, 32, z, 0);
            self.probe(world, 30, z, 2);
        }
        self.check_corner(seam, true);
    }

    fn check_corner(&self, seam: u32, solid: bool) {
        let z = (seam / N) as i32;
        for (row, cell, face, edge) in [(z - 1, 15, 5, 7), (z, 0, 4, 5)] {
            let grid = &self.chunks[&(1, row)].grid;
            let halo = grid.boundary_halo().unwrap();
            assert_eq!(halo.edge_solid(edge, 15), solid);
            assert_eq!(halo.face_solid(face, 15, 15), solid);
            assert_eq!(halo.face_solid(1, 15, cell), solid);
            assert!(grid.face_triangle(15, 15, cell, face, 0).is_none());
            if solid {
                assert_eq!(
                    self.chunks[&(2, row)].grid.edge_angles(0, 15, cell, 3, 0),
                    Some([-1; 3])
                );
            }
        }
    }
}

fn spawn_car(world: &mut World3dF64, start: DVec3) -> VehicleController3dF64 {
    let mut body = BodyDesc3d::dynamic_at(start);
    body.linear_velocity = Vec3::Z * 9.0;
    let chassis = world.create_body(body).unwrap();
    let mut hull = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(0.85, 0.25, 1.55)).unwrap(),
    ));
    hull.density = 450.0;
    world.attach_shape(chassis, hull).unwrap();
    let mut desc = VehicleDesc3d::new(vec![
        WheelDesc3d::new(Vec3::new(-0.85, 0.0, 1.25)),
        WheelDesc3d::new(Vec3::new(0.85, 0.0, 1.25)),
        WheelDesc3d::new(Vec3::new(-0.85, 0.0, -1.25)),
        WheelDesc3d::new(Vec3::new(0.85, 0.0, -1.25)),
    ]);
    desc.differentials.push(DifferentialDesc {
        left: 2,
        right: 3,
        kind: DifferentialKind::LimitedSlip {
            max_bias_ratio: 2.5,
        },
        torque_share: 1.0,
    });
    VehicleController3dF64::register(world, 1, chassis, desc).unwrap()
}

fn humanoid(world: &mut World3dF64) -> RagdollPool3dF64 {
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    // Fall onto the back, spanning the seam with the head and feet on different chunks.
    let root = BodyPose3d::new(
        BASE + DVec3::new(55.5, 0.42, 64.125),
        Quat::from_axis_angle(Vec3::X, -std::f32::consts::FRAC_PI_2),
    );
    let mut poses = vec![root; asset.bones().len()];
    asset.write_bind_poses(root, &mut poses).unwrap();
    let mut pool = RagdollPool3dF64::new(world, asset, 1, root).unwrap();
    assert_eq!(
        pool.spawn(world, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap(),
        0
    );
    pool
}

struct Host {
    world: World3dF64,
    terrain: Terrain,
    walker: CharacterVirtual3dF64,
    commands: CommandBuffer3d<DVec3>,
    car: VehicleController3dF64,
    pool: Option<RagdollPool3dF64>,
}

fn digest(world: &World3dF64) -> [u8; 32] {
    world.state_digest(DigestMode::ExactInternal).unwrap()
}

impl Host {
    fn new(width: i32, simd_mode: SimdMode, start_z: f64) -> Self {
        let mut world = World3dF64::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let terrain = Terrain::new(&mut world, width);
        let walker = CharacterVirtual3dF64::new(
            CharacterSettings3d::default(),
            BASE + DVec3::new(32.5, 0.82, start_z),
        )
        .unwrap();
        let car = spawn_car(&mut world, BASE + DVec3::new(22.5, 0.66, start_z));
        world.validate_invariants().unwrap();
        Self {
            world,
            terrain,
            walker,
            commands: CommandBuffer3d::new(0, 0, 1),
            car,
            pool: None,
        }
    }

    fn assert_humanoid_awake(&self, expected: bool) {
        let instance = self.pool.as_ref().unwrap().instance(0).unwrap();
        assert_eq!(instance.body_ids().len(), 14);
        assert_eq!(instance.joint_ids().len(), 13);
        for &id in instance.body_ids() {
            assert_eq!(self.world.is_body_awake(id), Some(expected), "{id:?}");
        }
    }

    fn car_pos(&self) -> DVec3 {
        self.world.body_transform(self.car.chassis()).unwrap().p - self.terrain.anchor
    }

    fn walk_pos(&self) -> DVec3 {
        self.walker.position() - self.terrain.anchor
    }

    fn rebase(&mut self, z: f64) {
        let before = (self.walk_pos(), self.car_pos());
        let delta = self.terrain.anchor + DVec3::new(32.0, 0.0, z);
        self.world.shift_origin(delta).unwrap();
        self.walker.shift_origin(delta).unwrap();
        self.car.shift_origin(&mut self.world, delta).unwrap();
        if let Some(pool) = &mut self.pool {
            pool.shift_origin(delta).unwrap();
        }
        self.terrain.anchor -= delta;
        assert_eq!((self.walk_pos(), self.car_pos()), before);
        self.world.validate_invariants().unwrap();
        self.terrain.probe(&self.world, 32, z as u32, 0);
    }

    fn tick(&mut self) {
        let tick = self.world.step_index();
        let prev = self.walk_pos();
        let car_prev = self.car_pos();
        let query = self.world.sync_queries().unwrap();
        self.walker.update_ground_velocity(&query).unwrap();
        self.walker.set_relative_velocity(Vec3::Z * 6.0).unwrap();
        self.commands.clear(tick);
        self.walker
            .extended_update(
                DT,
                GRAVITY_3D,
                UpdateSettings::default(),
                &query,
                &mut self.commands,
            )
            .unwrap();
        self.world
            .apply_batch_ordered(std::slice::from_mut(&mut self.commands))
            .unwrap();
        let input = VehicleInput {
            throttle: 0.65,
            ..Default::default()
        };
        self.car.prepare_step(&mut self.world, DT, input).unwrap();
        if let Some(pool) = &mut self.pool {
            pool.prepare_step(&mut self.world, DT).unwrap();
            self.world
                .step_with_options(DT, &InlineScheduler, &pool.collision_filter(), None)
                .unwrap();
            pool.finish_step(&mut self.world).unwrap();
        } else {
            self.world.step(DT).unwrap();
        }
        assert!(self.world.events().quarantined.is_empty(), "tick {tick}");
        self.car.finish_step(&mut self.world).unwrap();
        let p = self.walk_pos();
        assert_eq!(
            self.walker.ground_state(),
            GroundState::OnGround,
            "tick {tick}: {p:?}"
        );
        assert!(
            (p.z - prev.z - 0.2).abs() < 1e-5
                && (p.y - 0.82).abs() < 1e-5
                && (p.x - 32.5).abs() < 1e-5,
            "tick {tick}: {prev:?} -> {p:?}"
        );
        assert_eq!(self.walker.ground_normal(), Vec3::Y);
        assert!(matches!(
            self.world
                .shape(self.walker.ground_shape().unwrap())
                .unwrap()
                .shape,
            Shape3d::Voxels(_)
        ));
        let car = self.car_pos();
        assert!(
            car.is_finite()
                && (0.65..0.67).contains(&car.y)
                && (car.x - 22.5).abs() < 1e-4
                && (0.2..0.8).contains(&(car.z - car_prev.z)),
            "tick {tick}: {car_prev:?} -> {car:?}"
        );
        let (v, w) = self.world.body_velocity(self.car.chassis()).unwrap();
        assert!(v.is_finite() && w.is_finite());
        for i in 0..4 {
            let wheel = self.car.wheel_state(&self.world, i).unwrap();
            assert!(
                wheel.grounded && wheel.suspension_force > 0.0,
                "tick {tick}: {wheel:?}"
            );
            assert!(wheel.angular_velocity.is_finite() && wheel.suspension_force.is_finite());
            assert_eq!(wheel.contact_normal, Vec3::Y);
            assert!(matches!(
                self.world.shape(wheel.shape_id.unwrap()).unwrap().shape,
                Shape3d::Voxels(_)
            ));
        }
    }
}

#[test]
fn voxel_open_world_64_chunk_steady_state_zero_alloc_f64() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut host = Host::new(8, SimdMode::Auto, 45.5);
    host.pool = Some(humanoid(&mut host.world));
    // Warm the character, vehicle, ragdoll settling/sleep and terrain queries. Keep
    // chunk construction, streaming edits and snapshot encoding outside this window.
    for _ in 0..90 {
        host.tick();
    }
    host.assert_humanoid_awake(false);
    let start = host.car_pos().z;
    let before = crate::COUNTER.counts();
    for _ in 0..60 {
        host.tick();
    }
    let after = crate::COUNTER.counts();
    assert_eq!((after.0 - before.0, after.1 - before.1), (0, 0));
    assert_eq!(host.terrain.chunks.len(), 64);
    assert!(host.car_pos().z > start + 12.0);
    host.world.validate_invariants().unwrap();
}

#[test]
fn voxel_open_world_64_chunk_streaming_dig_origin_shift_and_extensions_f64() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut host = Host::new(8, SimdMode::Auto, 45.5);
    host.pool = Some(humanoid(&mut host.world));
    host.world.validate_invariants().unwrap();
    let pelvis = host.pool.as_ref().unwrap().instance(0).unwrap().body_ids()[0];
    let mut shifts = 0;
    for tick in 0..150 {
        match tick {
            1 => host.terrain.trench(&mut host.world, 48),
            4 => host.terrain.bridge(&mut host.world, 48),
            35 => host.terrain.trench(&mut host.world, 64),
            38 => host.terrain.bridge(&mut host.world, 64),
            85 => host.terrain.road_bridge(&mut host.world),
            50 | 95 => {
                let depth = u32::from(tick == 95);
                let y = host.world.body_transform(pelvis).unwrap().p.y;
                // The preset pelvis has a 121 mm radius. Check support before each cut.
                assert!((y + f64::from(depth) - 0.121).abs() < 0.001);
                let (v, w) = host.world.body_velocity(pelvis).unwrap();
                assert!(v.length() < 0.001 && w.length() < 0.001);
                if depth == 1 {
                    // After landing in the first cut the entire joint island sleeps naturally.
                    host.assert_humanoid_awake(false);
                }
                host.terrain.probe(&host.world, 55, 64, depth);
                host.terrain
                    .edit(&mut host.world, 54..57, 62..66, depth..depth + 1, false);
                host.terrain.probe(&host.world, 55, 64, depth + 1);
                host.assert_humanoid_awake(true);
            }
            _ => {}
        }
        let before = host.car_pos().z;
        host.tick();
        let floor = match tick {
            0..50 => 0.0,
            50..95 => -1.0,
            _ => -2.0,
        };
        let height = host.world.body_transform(pelvis).unwrap().p.y - floor;
        assert!(height > 0.115, "pelvis tunneled at tick {tick}: {height}");
        if matches!(tick, 55 | 100) {
            assert!(height < 1.0 && host.world.body_velocity(pelvis).unwrap().0.y < -1.8);
        }
        if matches!(tick, 70 | 115 | 149) {
            assert!((height - 0.121).abs() < 0.001);
        }
        let seam = 48.0 + f64::from(shifts) * SIDE;
        if before < seam && host.car_pos().z >= seam && shifts < 2 {
            host.terrain.advance(&mut host.world);
            host.rebase(seam);
            shifts += 1;
        }
    }
    assert_eq!(shifts, 2);
    assert_eq!(host.terrain.seen, 80);
    assert_eq!(host.terrain.chunks.len(), 64);
    assert!(host.walk_pos().z > 65.0 && host.car_pos().z > 112.0);
    host.assert_humanoid_awake(false);
    host.world.validate_invariants().unwrap();
    roundtrip(host);
}

fn roundtrip(mut host: Host) {
    let mut registry = CustomConstraintRegistry3d::new();
    registry
        .register(VehicleCodec3d::<DVec3>::default())
        .unwrap();
    let mut wire = Vec::new();
    host.world
        .encode_binary_state_with_registry(&mut wire, &registry)
        .unwrap();
    // BARYXWLD v1 including the solver options section (humanoid settles cleanly
    // to sleep after both cuts, so the optional awake sleep-drift section is omitted).
    assert_eq!(wire.len(), 81_075);
    let mut budget = BinaryBudget::new(BinaryLimits::default());
    decode_frame_with_budget(&wire, WorldKind::World3dF64, &mut budget).unwrap();
    assert_eq!(budget.used(BinaryLimitKind::Sections), 5);
    let bones = host.pool.as_ref().unwrap().instance(0).unwrap();
    let bodies = host.terrain.chunks.len() + bones.body_ids().len() + 1; // chassis
    let limits = BinaryLimits {
        max_bodies: bodies,
        max_shapes: bodies,                      // one shape per body
        max_joints: bones.joint_ids().len() + 1, // vehicle constraint
        // The decoder charges occupancy, six face maps and twelve strips as vertices.
        max_vertices: 64 * (512 + 6 * 32 + 12 * 2),
        max_triangles: 0,
        max_sections: budget.used(BinaryLimitKind::Sections),
        max_total_bytes: wire.len(),
    };
    assert_eq!(host.world.body_count(), limits.max_bodies);
    assert_eq!(host.world.user_constraint_count(), 1);

    let mut peer = World3dF64::new();
    for (kind, requested, tight) in [
        (
            BinaryLimitKind::TotalBytes,
            wire.len(),
            BinaryLimits {
                max_total_bytes: wire.len() - 1,
                ..limits
            },
        ),
        (
            BinaryLimitKind::Vertices,
            limits.max_vertices,
            BinaryLimits {
                max_vertices: limits.max_vertices - 1,
                ..limits
            },
        ),
    ] {
        assert_eq!(
            peer.decode_binary_state_with_registry_and_limits(&wire, &registry, tight),
            Err(PhysicsError::BinaryLimitExceeded {
                kind,
                limit: requested - 1,
                requested
            })
        );
        assert_eq!(peer.body_count(), 0);
    }
    peer.decode_binary_state_with_registry_and_limits(&wire, &registry, limits)
        .unwrap();
    peer.validate_invariants().unwrap();
    assert_eq!(digest(&peer), digest(&host.world));
    host.terrain.probe(&peer, 22, 96, 0);
    host.terrain.probe(&peer, 55, 64, 2);
    let mut reencoded = Vec::new();
    peer.encode_binary_state_with_registry(&mut reencoded, &registry)
        .unwrap();
    assert!(wire == reencoded, "re-encoding changed the world frame");
    let id = peer
        .constraint_handle(host.car.constraint_id().raw())
        .unwrap();
    let car = VehicleController3dF64::rebind(&peer, id, Default::default()).unwrap();
    // Host-owned controller checkpoints are separate from the world frame.
    let mut player = Vec::new();
    let mut ragdoll = Vec::new();
    host.walker.capture_state(&mut player);
    host.pool.as_ref().unwrap().capture_state(&mut ragdoll);
    // Run the two branches sequentially so the host can reuse its pool and command buffer.
    let snap_pool = |pool: &RagdollPool3dF64| {
        let mut out = Vec::new();
        pool.capture_state(&mut out);
        out
    };
    let expected: Vec<_> = (0..20)
        .map(|_| {
            host.tick();
            (
                digest(&host.world),
                host.walker.state_digest(),
                snap_pool(host.pool.as_ref().unwrap()),
                host.car.capture_state(&host.world).unwrap(),
            )
        })
        .collect();
    host.world.validate_invariants().unwrap();
    host.world = peer;
    host.car = car;
    host.walker.restore_state(&player).unwrap();
    host.pool
        .as_mut()
        .unwrap()
        .restore_with_world(&host.world, &ragdoll)
        .unwrap();
    for (step, state) in expected.into_iter().enumerate() {
        host.tick();
        assert_eq!(
            (
                digest(&host.world),
                host.walker.state_digest(),
                snap_pool(host.pool.as_ref().unwrap()),
                host.car.capture_state(&host.world).unwrap(),
            ),
            state,
            "replay step {step}"
        );
    }
    host.world.validate_invariants().unwrap();
}

fn seam_run(mode: SimdMode) -> Vec<([u8; 32], [u8; 32])> {
    let mut host = Host::new(4, mode, 13.5);
    let balls = [1.5, 3.5, 5.5, 7.5, 9.5, 11.5, 13.5, 15.5].map(|x| {
        let mut body = BodyDesc3d::dynamic_at(BASE + DVec3::new(x, 0.5, 13.5));
        body.linear_velocity = Vec3::Z * 6.0;
        body.angular_velocity = Vec3::X * 12.0;
        body.angular_damping = 0.0;
        let id = host.world.create_body(body).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        shape.restitution = 0.0;
        host.world.attach_shape(id, shape).unwrap();
        id
    });
    assert_eq!(host.terrain.chunks.len(), 16);
    let mut states = Vec::new();
    for tick in 0..22 {
        match tick {
            1 => host.terrain.trench(&mut host.world, 16),
            4 => host.terrain.bridge(&mut host.world, 16),
            9 => host.rebase(16.0),
            _ => {}
        }
        if matches!(tick, 1 | 4 | 9) {
            states.push((digest(&host.world), host.walker.state_digest()));
        }
        host.tick();
        for ball in balls {
            let p = host.world.body_transform(ball).unwrap().p - host.terrain.anchor;
            let (v, w) = host.world.body_velocity(ball).unwrap();
            assert!((p.z - (13.5 + f64::from(tick + 1) * 0.2)).abs() < 1e-5);
            assert!((0.4997..=0.5).contains(&p.y));
            assert!(v.y.abs() < 1e-6, "{mode:?} tick {tick}: {v:?}");
            assert!((w.x - 12.0).abs() < 1e-5 && (v.z - 6.0).abs() < 1e-5);
            // The contact crosses z=16 from 15.9 to 16.1 on this step. Require
            // exactly zero vertical velocity here, including at the previous sample.
            if matches!(tick, 11 | 12) {
                assert_eq!(p.z > SIDE, tick == 12);
                assert_eq!(v.y, 0.0, "seam impulse on {ball:?}");
            }
            assert!(p.is_finite() && v.is_finite() && w.is_finite());
        }
        states.push((digest(&host.world), host.walker.state_digest()));
    }
    host.world.validate_invariants().unwrap();
    states
}

#[test]
fn voxel_open_world_halo_seam_and_cross_simd_parity_f64() {
    let _guard = crate::MEASURE.lock().unwrap();
    let scalar = seam_run(SimdMode::Scalar4);
    assert_eq!(scalar.len(), 22 + 3);
    for mode in [
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
        SimdMode::Auto,
    ] {
        let observed = seam_run(mode);
        assert_eq!(observed.len(), scalar.len());
        for (sample, (a, b)) in scalar.iter().zip(&observed).enumerate() {
            assert_eq!(a, b, "{mode:?} divergence at sample {sample}");
        }
    }
}

#[test]
fn voxel_open_world_local_hot_update_wakes_only_affected_island_f64() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut world = World3dF64::try_with_config(
        GRAVITY_3D,
        SolverConfig {
            sleep_time_threshold: 0.1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut terrain = Terrain::new(&mut world, 4);
    let near_box = world
        .create_body(BodyDesc3d::dynamic_at(BASE + DVec3::new(15.5, 0.5, 8.5)))
        .unwrap();
    world
        .attach_shape(
            near_box,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.45)).unwrap())),
        )
        .unwrap();
    let far_box = world
        .create_body(BodyDesc3d::dynamic_at(BASE + DVec3::new(56.5, 0.5, 56.5)))
        .unwrap();
    world
        .attach_shape(
            far_box,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.45)).unwrap())),
        )
        .unwrap();
    for _ in 0..30 {
        world.step(DT).unwrap();
    }
    assert_eq!(world.is_body_awake(near_box), Some(false));
    assert_eq!(world.is_body_awake(far_box), Some(false));

    // Carve right under `near_box` at the x=15|16 chunk seam using the incremental
    // `modify_voxel_cells_with_halo` + neighbor `set_voxel_boundary_halo` hot-update path.
    let mut edits = Vec::new();
    for y in (N - 3)..N {
        for z in 7..10 {
            edits.push(([N - 1, y, z], false));
        }
    }
    let edited_shape = terrain.chunks[&(0, 0)].shape;
    let neighbor_shape = terrain.chunks[&(1, 0)].shape;
    {
        let grid = Arc::make_mut(&mut terrain.chunks.get_mut(&(0, 0)).unwrap().grid);
        grid.try_modify_cells(&edits).unwrap();
    }
    let edited_halo = terrain.halo((0, 0));
    let neighbor_halo = terrain.halo((1, 0));
    world
        .modify_voxel_cells_with_halo(edited_shape, &edits, Some(edited_halo))
        .unwrap();
    world
        .set_voxel_boundary_halo(neighbor_shape, Some(neighbor_halo))
        .unwrap();
    world.sync_queries().unwrap();
    world.validate_invariants().unwrap();
    terrain.probe(&world, 15, 8, 3);

    // Local hot update must wake the box above the carved seam without waking the distant sleeper.
    assert_eq!(world.is_body_awake(near_box), Some(true));
    assert_eq!(world.is_body_awake(far_box), Some(false));
    let y_before = world.body_transform(near_box).unwrap().p.y;
    for _ in 0..20 {
        world.step(DT).unwrap();
    }
    let y_after = world.body_transform(near_box).unwrap().p.y;
    assert!(
        y_after < y_before - 0.5,
        "near_box did not fall into locally carved pit: before={y_before}, after={y_after}"
    );
    assert_eq!(world.is_body_awake(far_box), Some(false));
    world.validate_invariants().unwrap();
}
