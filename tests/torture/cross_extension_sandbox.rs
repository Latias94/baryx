//! "Combined Arms Chaos": full cross-extension 3D & f64-world sandbox testing rollback rings,
//! origin shifts, SIMD/worker invariance, reconcile policies, and `BARYXWLD` mid-chaos forking.

use core::f32::consts::FRAC_PI_2;

#[cfg(feature = "f64-world")]
use baryx::character::CharacterVirtual3dF64;
use baryx::character::{
    CharacterSettings3d, CharacterShapeId, CharacterVirtual3d, GroundState, UpdateSettings,
};
use baryx::d3::{
    BodyDesc3d, BodyId, BodyPose3d, Box3d, BuoyancySurface3d, Capsule3d, CommandBuffer3d,
    CompoundChildId, CompoundHandle3d, DVec3, DigestMode, InlineScheduler, JointDesc3d,
    JointDrive3d, JointFrame3d, JointId, MutableCompoundShape3d, Quat, ReconcileOutcome,
    ReconcilePolicy, ResidentThreadPool, RollbackRing, ScopedThreadScheduler, Shape3d, ShapeDesc3d,
    SimdMode, SolverConfig, TaskScheduler, Transform3, Vec3, World3dCore, World3dSnapshot,
    WorldPos3, prepare_static_chunk_heightfield,
};
#[cfg(feature = "f64-world")]
use baryx::d3::{BuoyancySurface3dF64, World3dF64, World3dF64Snapshot};
#[cfg(feature = "f64-world")]
use baryx::ragdoll::RagdollPool3dF64;
#[cfg(feature = "articulation")]
use baryx::ragdoll::{ArticulatedRagdoll3d, RagdollDrive3d};
use baryx::ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
#[cfg(feature = "f64-world")]
use baryx::softbody::SoftBodyController3dF64;
use baryx::softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};
use baryx::vehicle::{
    MotorcycleController3d, MotorcycleDesc3d, MotorcycleInput3d, MotorcycleTelemetry3d,
    TrackedVehicleController3d, TrackedVehicleDesc3d, TrackedVehicleInput3d,
    TrackedVehicleTelemetry3d, VehicleController3d, VehicleInput, WheelCorrection3d, WheelState3d,
};
#[cfg(feature = "f64-world")]
use baryx::vehicle::{
    MotorcycleController3dF64, TrackedVehicleController3dF64, VehicleController3dF64,
};

use crate::helpers::{
    assert_world_all_finite, boat_compound, build_heightfield_chunk, build_ramp_trimesh,
    build_terraced_voxel_stairs, cook_concave_boat_hulls, four_wheel_car_desc,
    spawn_vehicle_chassis,
};
use crate::{DT, GRAVITY_3D};

const CAR_ORDER: u32 = 101;
const BIKE_ORDER: u32 = 102;
const TANK_ORDER: u32 = 103;
use crate::helpers::{HostState, host_digest};
use baryx::RollbackParticipant;

#[derive(Clone, Debug, PartialEq)]
struct TickSignature<P> {
    world_digest: [u8; 32],
    host_digest: [u8; 32],
    cloth_digest: [u8; 32],
    tet_digest: [u8; 32],
    car_wheels: Vec<WheelState3d<P>>,
    bike_telemetry: MotorcycleTelemetry3d<P>,
    tank_telemetry: TrackedVehicleTelemetry3d<P>,
    ragdoll_slot_a_mode: RagdollMode,
    ragdoll_slot_a_poses: Vec<Transform3>,
    ragdoll_slot_b_poses: Vec<Transform3>,
    #[cfg(feature = "articulation")]
    articulated_poses: Vec<Transform3>,
    character_pos: P,
    character_ground: GroundState,
    character_ground_body: Option<BodyId>,
    broken_joints: Vec<JointId>,
}

struct CombinedArmsScene<P: WorldPos3 + 'static> {
    world: World3dCore<P>,
    origin: P,
    buoyancy_surface: BuoyancySurface3d<P>,
    boat_body: BodyId,
    boat_compound: CompoundHandle3d,
    boat_children: Vec<CompoundChildId>,
    bridge_planks: [BodyId; 3],
    gear_b: BodyId,
    pulley_b: BodyId,
    moving_platform: BodyId,
    car_chassis: BodyId,
    car: VehicleController3d<P>,
    bike_chassis: BodyId,
    bike: MotorcycleController3d<P>,
    tank_chassis: BodyId,
    tank: TrackedVehicleController3d<P>,
    character_proxy: BodyId,
    character: CharacterVirtual3d<P>,
    crouch_shape: CharacterShapeId,
    char_commands: CommandBuffer3d<P>,
    ragdoll_asset: RagdollAsset3d,
    ragdoll_pool: RagdollPool3d<P>,
    ragdoll_slot_a: usize,
    ragdoll_slot_b: usize,
    #[cfg(feature = "articulation")]
    articulated_ragdoll: ArticulatedRagdoll3d<P>,
    cloth: SoftBodyController3d<P>,
    tet_soft: SoftBodyController3d<P>,
}

impl<P: WorldPos3 + 'static> CombinedArmsScene<P> {
    fn participants(&self) -> Vec<&dyn RollbackParticipant<P>> {
        vec![
            &self.character,
            &self.ragdoll_pool,
            &self.cloth,
            &self.tet_soft,
            #[cfg(feature = "articulation")]
            &self.articulated_ragdoll,
        ]
    }
    fn restore_host(&mut self, saved: &HostState) {
        saved.restore::<P>(&mut [
            &mut self.character,
            &mut self.ragdoll_pool,
            &mut self.cloth,
            &mut self.tet_soft,
            #[cfg(feature = "articulation")]
            &mut self.articulated_ragdoll,
        ]);
    }
    fn build(origin: P, cfg: SolverConfig, live_cook_vhacd: bool) -> Self {
        let mut world = World3dCore::<P>::try_with_config(GRAVITY_3D, cfg)
            .expect("world construction must succeed");

        let at = |offset: Vec3| origin.add_f32(offset);

        // 1. HalfSpace3d seabed.
        let seabed = world
            .create_body(BodyDesc3d::static_at(at(Vec3::new(0.0, -2.5, 0.0))))
            .unwrap();
        let half_space = baryx::d3::HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap();
        world
            .attach_shape(seabed, ShapeDesc3d::new(Shape3d::HalfSpace(half_space)))
            .unwrap();

        // 2. Flat approach apron and far landing pad (leaving x in [2, 8] open water).
        let apron = world
            .create_body(BodyDesc3d::static_at(at(Vec3::new(-8.0, -0.25, 0.0))))
            .unwrap();
        world
            .attach_shape(
                apron,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(10.0, 0.25, 10.0)).unwrap(),
                )),
            )
            .unwrap();
        let far_pad = world
            .create_body(BodyDesc3d::static_at(at(Vec3::new(16.0, -0.25, 7.0))))
            .unwrap();
        world
            .attach_shape(
                far_pad,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(8.0, 0.25, 5.0)).unwrap(),
                )),
            )
            .unwrap();

        // 3. VoxelGrid3d terraced shoreline for character stair climbing.
        let voxel_body = world
            .create_body(BodyDesc3d::static_at(at(Vec3::new(-2.0, 0.0, -5.0))))
            .unwrap();
        world
            .attach_shape(
                voxel_body,
                ShapeDesc3d::new(Shape3d::Voxels(build_terraced_voxel_stairs())),
            )
            .unwrap();

        // 4. TriMesh3d ramp rising from apron (x=-2, y=0) to bridge approach (x=2, y=1).
        let ramp_body = world
            .create_body(BodyDesc3d::static_at(at(Vec3::new(-2.0, 0.0, 0.0))))
            .unwrap();
        world
            .attach_shape(
                ramp_body,
                ShapeDesc3d::new(Shape3d::TriMesh(build_ramp_trimesh())),
            )
            .unwrap();

        // 5. Streamed HeightField3d chunk mounted deterministically on tick 0 (z in [-10, 2]).
        let hf_origin = origin.to_dvec3() + DVec3::new(8.5, -0.05, -10.0);
        let hf_blob =
            prepare_static_chunk_heightfield(build_heightfield_chunk(), hf_origin).unwrap();
        world.queue_static_chunk_mount(0, 1001, 1, hf_blob).unwrap();
        world.commit_static_chunks().unwrap();

        // 6. BuoyancySurface3d water plane.
        let mut buoyancy_surface =
            BuoyancySurface3d::try_new(at(Vec3::new(0.0, -0.4, 0.0)), Vec3::Y, 1000.0).unwrap();
        buoyancy_surface.fluid_velocity = Vec3::new(0.35, 0.0, 0.15);
        buoyancy_surface.linear_drag = 1.2;
        buoyancy_surface.angular_drag = 0.8;

        // 7. Pure-Rust VHACD concave boat cooked into MutableCompoundShape3d::from_hulls.
        let boat_desc = if live_cook_vhacd {
            let hulls = cook_concave_boat_hulls();
            MutableCompoundShape3d::from_hulls_with_density(&hulls, 350.0).unwrap()
        } else {
            boat_compound(350.0)
        };
        let boat_children: Vec<CompoundChildId> = boat_desc.children().map(|(id, _)| id).collect();
        assert!(
            boat_children.len() >= 2,
            "VHACD boat compound must have >= 2 removable children"
        );
        let boat_body = world
            .create_body(BodyDesc3d::dynamic_at(at(Vec3::new(5.0, -0.55, 3.2))))
            .unwrap();
        let boat_compound = world
            .attach_mutable_compound(boat_body, &boat_desc)
            .unwrap();

        // 8. Breakable Revolute/Fixed 3-plank bridge + GearJoint3d + PulleyJoint3d.
        let pier_a = world
            .create_body(BodyDesc3d::static_at(at(Vec3::new(2.0, 0.45, 0.0))))
            .unwrap();
        world
            .attach_shape(
                pier_a,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(0.25, 0.45, 2.0)).unwrap(),
                )),
            )
            .unwrap();
        let pier_b = world
            .create_body(BodyDesc3d::static_at(at(Vec3::new(8.0, 0.45, 0.0))))
            .unwrap();
        world
            .attach_shape(
                pier_b,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(0.25, 0.45, 2.0)).unwrap(),
                )),
            )
            .unwrap();

        let plank_shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.95, 0.08, 1.8)).unwrap());
        let mut bridge_planks = [BodyId::NULL; 3];
        for (i, x) in [3.0_f32, 5.0, 7.0].into_iter().enumerate() {
            let plank = world
                .create_body(BodyDesc3d::dynamic_at(at(Vec3::new(x, 0.92, 0.0))))
                .unwrap();
            let mut sdesc = ShapeDesc3d::new(plank_shape.clone());
            sdesc.density = 400.0;
            world.attach_shape(plank, sdesc).unwrap();
            bridge_planks[i] = plank;
        }
        let hinge_rot = Quat::from_axis_angle(Vec3::Y, FRAC_PI_2);
        let j_p0 = JointDesc3d::revolute(
            pier_a,
            bridge_planks[0],
            JointFrame3d {
                local_anchor_a: Vec3::new(0.05, 0.47, 0.0),
                local_anchor_b: Vec3::new(-0.95, 0.0, 0.0),
                local_rot_a: hinge_rot,
                local_rot_b: hinge_rot,
            },
            None,
            None,
        )
        .with_break_force(45_000.0);
        let j_01 = JointDesc3d::fixed(
            bridge_planks[0],
            bridge_planks[1],
            JointFrame3d {
                local_anchor_a: Vec3::new(1.0, 0.0, 0.0),
                local_anchor_b: Vec3::new(-1.0, 0.0, 0.0),
                ..Default::default()
            },
        )
        .with_break_force(6_000.0)
        .with_break_torque(4_000.0);
        let j_12 = JointDesc3d::fixed(
            bridge_planks[1],
            bridge_planks[2],
            JointFrame3d {
                local_anchor_a: Vec3::new(1.0, 0.0, 0.0),
                local_anchor_b: Vec3::new(-1.0, 0.0, 0.0),
                ..Default::default()
            },
        )
        .with_break_force(6_000.0)
        .with_break_torque(4_000.0);
        let j_2b = JointDesc3d::revolute(
            bridge_planks[2],
            pier_b,
            JointFrame3d {
                local_anchor_a: Vec3::new(0.95, 0.0, 0.0),
                local_anchor_b: Vec3::new(-0.05, 0.47, 0.0),
                local_rot_a: hinge_rot,
                local_rot_b: hinge_rot,
            },
            None,
            None,
        )
        .with_break_force(45_000.0);
        for desc in [j_p0, j_01, j_12, j_2b] {
            world.create_joint(desc).unwrap();
        }

        // Mechanical GearJoint3d assembly.
        let gear_frame = world
            .create_body(BodyDesc3d::static_at(at(Vec3::new(5.0, 3.5, -5.0))))
            .unwrap();
        let shaft_shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.25, 0.35, 0.25)).unwrap());
        let gear_a = world
            .create_body(BodyDesc3d::dynamic_at(at(Vec3::new(4.2, 3.5, -5.0))))
            .unwrap();
        let gear_b = world
            .create_body(BodyDesc3d::dynamic_at(at(Vec3::new(5.8, 3.5, -5.0))))
            .unwrap();
        for g in [gear_a, gear_b] {
            world
                .attach_shape(g, ShapeDesc3d::new(shaft_shape.clone()))
                .unwrap();
        }
        world
            .create_joint(JointDesc3d::revolute(
                gear_frame,
                gear_a,
                JointFrame3d {
                    local_anchor_a: Vec3::new(-0.8, 0.0, 0.0),
                    local_anchor_b: Vec3::ZERO,
                    ..Default::default()
                },
                None,
                Some(JointDrive3d {
                    speed: 3.0,
                    max_effort: 200.0,
                }),
            ))
            .unwrap();
        world
            .create_joint(JointDesc3d::revolute(
                gear_frame,
                gear_b,
                JointFrame3d {
                    local_anchor_a: Vec3::new(0.8, 0.0, 0.0),
                    local_anchor_b: Vec3::ZERO,
                    ..Default::default()
                },
                None,
                None,
            ))
            .unwrap();
        world
            .create_joint(JointDesc3d::gear(gear_a, gear_b, Vec3::X, Vec3::X, -0.5))
            .unwrap();

        // Mechanical PulleyJoint3d counterweight pair (DVec3 anchors rebased on shift_origin).
        let pulley_a = world
            .create_body(BodyDesc3d::dynamic_at(at(Vec3::new(2.0, 2.2, -5.0))))
            .unwrap();
        let pulley_b = world
            .create_body(BodyDesc3d::dynamic_at(at(Vec3::new(8.0, 2.2, -5.0))))
            .unwrap();
        let mut pa_shape =
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.3)).unwrap()));
        pa_shape.density = 400.0;
        let mut pb_shape =
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.3)).unwrap()));
        pb_shape.density = 750.0;
        world.attach_shape(pulley_a, pa_shape).unwrap();
        world.attach_shape(pulley_b, pb_shape).unwrap();
        let ground_a = origin.to_dvec3() + DVec3::new(2.0, 4.5, -5.0);
        let ground_b = origin.to_dvec3() + DVec3::new(8.0, 4.5, -5.0);
        world
            .create_joint(JointDesc3d::pulley(
                pulley_a,
                pulley_b,
                ground_a,
                ground_b,
                Vec3::ZERO,
                Vec3::ZERO,
                1.0,
                4.8,
                true,
            ))
            .unwrap();

        // 9. Moving kinematic platform beside top of voxel stairs.
        let moving_platform = world
            .create_body(BodyDesc3d::kinematic_at(at(Vec3::new(3.2, 0.95, -3.5))))
            .unwrap();
        world
            .attach_shape(
                moving_platform,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(1.0, 0.1, 1.2)).unwrap(),
                )),
            )
            .unwrap();

        // 10. All three vehicle controllers registered on the same world.
        let mut car_desc_body = BodyDesc3d::dynamic_at(at(Vec3::new(-6.5, 0.85, 0.0)));
        car_desc_body.rotation = Quat::from_axis_angle(Vec3::Y, FRAC_PI_2);
        let car_chassis = world.create_body(car_desc_body).unwrap();
        let mut car_hull = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.85, 0.25, 1.55)).unwrap(),
        ));
        car_hull.density = 500.0;
        world.attach_shape(car_chassis, car_hull).unwrap();
        let car = VehicleController3d::register(
            &mut world,
            CAR_ORDER,
            car_chassis,
            four_wheel_car_desc(),
        )
        .unwrap();

        let bike_chassis = spawn_vehicle_chassis(
            &mut world,
            at(Vec3::new(-6.5, 0.85, 4.5)),
            Vec3::new(0.25, 0.3, 0.95),
            450.0,
        );
        let bike = MotorcycleController3d::register(
            &mut world,
            BIKE_ORDER,
            bike_chassis,
            MotorcycleDesc3d::default(),
        )
        .unwrap();

        let tank_chassis = spawn_vehicle_chassis(
            &mut world,
            at(Vec3::new(14.5, 0.95, -4.5)),
            Vec3::new(1.0, 0.35, 1.6),
            650.0,
        );
        let tank = TrackedVehicleController3d::register(
            &mut world,
            TANK_ORDER,
            tank_chassis,
            TrackedVehicleDesc3d::default(),
        )
        .unwrap();

        // 11. Host-owned CharacterVirtual3d with inner kinematic proxy.
        let char_start = at(Vec3::new(-2.4, 0.85, -3.5));
        let character_proxy = world
            .create_body(BodyDesc3d::kinematic_at(char_start))
            .unwrap();
        world
            .attach_shape(
                character_proxy,
                ShapeDesc3d::new(Shape3d::Capsule(Capsule3d {
                    a: Vec3::new(0.0, -0.5, 0.0),
                    b: Vec3::new(0.0, 0.5, 0.0),
                    radius: 0.3,
                })),
            )
            .unwrap();
        let char_settings = CharacterSettings3d {
            enable_inner_body: Some(character_proxy),
            step_forward_test: 0.35,
            ..Default::default()
        };
        let mut character = CharacterVirtual3d::new(char_settings, char_start).unwrap();
        let crouch_shape = character
            .register_shape(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.28, 0.35, 0.28)).unwrap(),
            ))
            .unwrap();

        // 12. RagdollPool3d (2 slots) + optional ArticulatedRagdoll3d.
        let ragdoll_asset = RagdollAsset3d::humanoid_preset().unwrap();
        let pool_park_origin = BodyPose3d::new(at(Vec3::new(14.0, 2.0, 6.0)), Quat::IDENTITY);
        let mut ragdoll_pool =
            RagdollPool3d::new(&mut world, ragdoll_asset.clone(), 2, pool_park_origin).unwrap();
        let mut poses_a =
            vec![BodyPose3d::new(origin, Quat::IDENTITY); ragdoll_asset.bones().len()];
        ragdoll_asset
            .write_bind_poses(
                BodyPose3d::new(at(Vec3::new(13.0, 1.35, 4.0)), Quat::IDENTITY),
                &mut poses_a,
            )
            .unwrap();
        let ragdoll_slot_a = ragdoll_pool
            .spawn(&mut world, RagdollMode::Kinematic, &poses_a, &poses_a, DT)
            .unwrap();

        let mut poses_b =
            vec![BodyPose3d::new(origin, Quat::IDENTITY); ragdoll_asset.bones().len()];
        ragdoll_asset
            .write_bind_poses(
                BodyPose3d::new(at(Vec3::new(16.0, 1.45, 4.0)), Quat::IDENTITY),
                &mut poses_b,
            )
            .unwrap();
        let active_mode = RagdollMode::ActiveDrive {
            stiffness: 180.0,
            damping: 22.0,
            max_torque: 90.0,
        };
        let ragdoll_slot_b = ragdoll_pool
            .spawn(&mut world, active_mode, &poses_b, &poses_b, DT)
            .unwrap();
        let local_bind: Vec<Transform3> =
            ragdoll_asset.bones().iter().map(|b| b.bind_pose).collect();
        ragdoll_pool
            .set_active_target(ragdoll_slot_b, &local_bind)
            .unwrap();

        #[cfg(feature = "articulation")]
        let articulated_ragdoll = {
            let art = ArticulatedRagdoll3d::spawn(
                &mut world,
                ragdoll_asset.clone(),
                BodyPose3d::new(at(Vec3::new(18.5, 1.45, 4.0)), Quat::IDENTITY),
            )
            .unwrap();
            art.set_active_target(
                &mut world,
                &local_bind,
                RagdollDrive3d {
                    stiffness: 160.0,
                    damping: 18.0,
                    max_torque: 80.0,
                },
            )
            .unwrap();
            art
        };

        // 13. SoftBodyController3d cloth net attached to bridge plank 1 + tetrahedral soft body.
        let cloth_asset = SoftBodyAsset3d::cloth_grid(4, 4, 0.25, 0.05, 1e-5, 1e-3).unwrap();
        let cloth_pose = BodyPose3d::new(at(Vec3::new(5.0, 1.02, 1.6)), Quat::IDENTITY);
        let mut cloth =
            SoftBodyController3d::new(cloth_asset, cloth_pose, SoftBodyConfig3d::default())
                .unwrap();
        cloth
            .attach_particle_to_body(0, bridge_planks[1], Vec3::new(0.0, 0.10, 1.6))
            .unwrap();
        cloth.clear_particle_pin(1).unwrap();
        cloth.clear_particle_pin(2).unwrap();
        cloth
            .attach_particle_to_body(3, bridge_planks[1], Vec3::new(0.75, 0.10, 1.6))
            .unwrap();
        cloth.set_wind(Vec3::new(0.5, 0.0, 1.8)).unwrap();

        let tet_asset = SoftBodyAsset3d::tetrahedral_box(2, 2, 2, 0.25, 0.12, 1e-5, 1e-5).unwrap();
        let tet_pose = BodyPose3d::new(at(Vec3::new(4.75, 0.25, 2.95)), Quat::IDENTITY);
        let tet_soft =
            SoftBodyController3d::new(tet_asset, tet_pose, SoftBodyConfig3d::default()).unwrap();

        world.sync_queries().unwrap();

        Self {
            world,
            origin,
            buoyancy_surface,
            boat_body,
            boat_compound,
            boat_children,
            bridge_planks,
            gear_b,
            pulley_b,
            moving_platform,
            car_chassis,
            car,
            bike_chassis,
            bike,
            tank_chassis,
            tank,
            character_proxy,
            character,
            crouch_shape,
            char_commands: CommandBuffer3d::new(0, 0, 1),
            ragdoll_asset,
            ragdoll_pool,
            ragdoll_slot_a,
            ragdoll_slot_b,
            #[cfg(feature = "articulation")]
            articulated_ragdoll,
            cloth,
            tet_soft,
        }
    }

    fn shift_origin(&mut self, delta: P) {
        self.world.shift_origin(delta).unwrap();
        self.buoyancy_surface.shift_origin(delta).unwrap();
        self.character.shift_origin(delta).unwrap();
        self.ragdoll_pool.shift_origin(delta).unwrap();
        #[cfg(feature = "articulation")]
        self.articulated_ragdoll.shift_origin(delta).unwrap();
        self.cloth.shift_origin(delta).unwrap();
        self.tet_soft.shift_origin(delta).unwrap();
        self.car.shift_origin(&mut self.world, delta).unwrap();
        self.bike.shift_origin(&mut self.world, delta).unwrap();
        self.tank.shift_origin(&mut self.world, delta).unwrap();
        self.origin = P::from_dvec3(self.origin.to_dvec3() - delta.to_dvec3());
    }

    fn step_tick(
        &mut self,
        tick: u64,
        scheduler: &dyn TaskScheduler,
        enable_chaos_events: bool,
        shift_delta: Option<P>,
    ) {
        let at = |offset: Vec3| self.origin.add_f32(offset);

        // Drive ragdoll slot A through Kinematic -> ActiveDrive -> Dynamic -> Parked -> respawn.
        let local_bind: Vec<Transform3> = self
            .ragdoll_asset
            .bones()
            .iter()
            .map(|b| b.bind_pose)
            .collect();
        match tick {
            0..=3 => {
                let mut prev = vec![
                    BodyPose3d::new(self.origin, Quat::IDENTITY);
                    self.ragdoll_asset.bones().len()
                ];
                let mut curr = prev.clone();
                let x_prev = 13.0 + (tick as f32) * 0.04;
                let x_curr = 13.0 + ((tick + 1) as f32) * 0.04;
                self.ragdoll_asset
                    .write_bind_poses(
                        BodyPose3d::new(at(Vec3::new(x_prev, 1.35, 4.0)), Quat::IDENTITY),
                        &mut prev,
                    )
                    .unwrap();
                self.ragdoll_asset
                    .write_bind_poses(
                        BodyPose3d::new(at(Vec3::new(x_curr, 1.35, 4.0)), Quat::IDENTITY),
                        &mut curr,
                    )
                    .unwrap();
                self.ragdoll_pool
                    .drive_kinematic(&mut self.world, self.ragdoll_slot_a, &prev, &curr, DT)
                    .unwrap();
            }
            4 => {
                self.ragdoll_pool
                    .set_mode(
                        &mut self.world,
                        self.ragdoll_slot_a,
                        RagdollMode::ActiveDrive {
                            stiffness: 150.0,
                            damping: 20.0,
                            max_torque: 80.0,
                        },
                    )
                    .unwrap();
                self.ragdoll_pool
                    .set_active_target(self.ragdoll_slot_a, &local_bind)
                    .unwrap();
            }
            8 => {
                self.ragdoll_pool
                    .set_mode(&mut self.world, self.ragdoll_slot_a, RagdollMode::Dynamic)
                    .unwrap();
            }
            12 => {
                self.ragdoll_pool
                    .park(&mut self.world, self.ragdoll_slot_a)
                    .unwrap();
            }
            14 => {
                let mut respawn = vec![
                    BodyPose3d::new(self.origin, Quat::IDENTITY);
                    self.ragdoll_asset.bones().len()
                ];
                self.ragdoll_asset
                    .write_bind_poses(
                        BodyPose3d::new(at(Vec3::new(13.2, 1.5, 4.2)), Quat::IDENTITY),
                        &mut respawn,
                    )
                    .unwrap();
                let slot = self
                    .ragdoll_pool
                    .spawn(
                        &mut self.world,
                        RagdollMode::ActiveDrive {
                            stiffness: 160.0,
                            damping: 20.0,
                            max_torque: 85.0,
                        },
                        &respawn,
                        &respawn,
                        DT,
                    )
                    .unwrap();
                assert_eq!(slot, self.ragdoll_slot_a);
                self.ragdoll_pool
                    .set_active_target(slot, &local_bind)
                    .unwrap();
            }
            _ => {}
        }

        if enable_chaos_events {
            // Tick 9: drop a heavy VHACD compound directly onto breakable bridge plank 1.
            if tick == 9 {
                let mut drop_desc = BodyDesc3d::dynamic_at(at(Vec3::new(5.0, 2.0, 0.0)));
                drop_desc.linear_velocity = Vec3::new(0.0, -14.0, 0.0);
                let heavy = self.world.create_body(drop_desc).unwrap();
                let heavy_compound = boat_compound(2800.0);
                self.world
                    .attach_mutable_compound(heavy, &heavy_compound)
                    .unwrap();
            }
            // Tick 11: remove one hull child from the floating VHACD boat while buoyancy + softbody act.
            if tick == 11 {
                self.world
                    .remove_compound_child(self.boat_compound, self.boat_children[0])
                    .unwrap();
            }
            // Tick 12: shift floating origin mid-chaos.
            if tick == 12
                && let Some(delta) = shift_delta
            {
                self.shift_origin(delta);
            }
        }

        // Update moving kinematic platform target.
        let plat_x = 3.2 + ((tick % 16) as f32) * 0.03;
        let plat_y = 0.95 + (((tick % 8) as f32) - 4.0) * 0.01;
        self.world
            .set_kinematic_target(
                self.moving_platform,
                self.origin.add_f32(Vec3::new(plat_x, plat_y, -3.5)),
                Quat::IDENTITY,
            )
            .unwrap();

        // Apply hydrostatic buoyancy & drag to the floating VHACD boat.
        let buoy = self
            .world
            .apply_buoyancy_impulse(self.boat_body, &self.buoyancy_surface, DT)
            .unwrap();
        assert!(
            buoy.buoyancy_impulse.is_finite()
                && buoy.linear_drag_impulse.is_finite()
                && buoy.angular_drag_impulse.is_finite()
                && buoy.center_of_buoyancy.to_dvec3().is_finite()
        );

        // Character climbing voxel stairs onto moving platform.
        self.world.commit_static_chunks().unwrap();
        let query = self.world.sync_queries().unwrap();
        if tick == 6 {
            let _ = self.character.set_shape(self.crouch_shape, &query).unwrap();
        }
        self.character.update_ground_velocity(&query).unwrap();
        let char_vel = if tick == 13 {
            Vec3::new(2.4, 2.8, 0.0)
        } else {
            Vec3::new(2.4, 0.0, 0.0)
        };
        self.character.set_relative_velocity(char_vel).unwrap();
        self.char_commands.clear(tick);
        self.character
            .extended_update(
                DT,
                GRAVITY_3D,
                UpdateSettings::default(),
                &query,
                &mut self.char_commands,
            )
            .unwrap();
        self.world
            .apply_batch_ordered(core::slice::from_mut(&mut self.char_commands))
            .unwrap();

        // Prepare all extensions in strict deterministic order before the shared world step.
        let car_in = VehicleInput {
            throttle: 0.75,
            steer: if tick < 10 { 0.0 } else { 0.1 },
            ..Default::default()
        };
        let bike_in = MotorcycleInput3d {
            throttle: 0.65,
            brake: 0.0,
            steer: if tick % 20 < 10 { 0.12 } else { -0.12 },
        };
        let tank_in = TrackedVehicleInput3d::from_throttle_steer(0.7, 0.25);

        self.car.prepare_step(&mut self.world, DT, car_in).unwrap();
        self.bike
            .prepare_step(&mut self.world, DT, bike_in)
            .unwrap();
        self.tank
            .prepare_step(&mut self.world, DT, tank_in)
            .unwrap();
        self.ragdoll_pool.prepare_step(&mut self.world, DT).unwrap();
        self.cloth
            .prepare_step(&mut self.world, DT, scheduler)
            .unwrap();
        self.tet_soft
            .prepare_step(&mut self.world, DT, scheduler)
            .unwrap();

        self.world
            .step_with_options(DT, scheduler, &self.ragdoll_pool.collision_filter(), None)
            .unwrap();
    }

    fn signature(&mut self, ctx: &str) -> TickSignature<P> {
        assert_world_all_finite(&self.world, ctx);

        let mut car_wheels = Vec::with_capacity(4);
        for i in 0..4 {
            let w = self.car.wheel_state(&self.world, i).unwrap();
            assert!(
                w.world_wheel_transform.p.to_dvec3().is_finite()
                    && w.world_wheel_transform.q.is_finite()
                    && w.suspension_force.is_finite()
                    && w.angular_velocity.is_finite(),
                "{ctx}: non-finite car wheel {i}"
            );
            car_wheels.push(w);
        }
        let bike_telemetry = self.bike.telemetry(&self.world).unwrap();
        assert!(
            bike_telemetry.lean_angle.is_finite()
                && bike_telemetry.lean_torque.is_finite()
                && bike_telemetry
                    .front
                    .world_wheel_transform
                    .p
                    .to_dvec3()
                    .is_finite()
                && bike_telemetry
                    .rear
                    .world_wheel_transform
                    .p
                    .to_dvec3()
                    .is_finite(),
            "{ctx}: non-finite bike telemetry"
        );
        let tank_telemetry = self.tank.telemetry(&self.world).unwrap();
        assert!(
            tank_telemetry.left.suspension_force.is_finite()
                && tank_telemetry.right.suspension_force.is_finite()
                && tank_telemetry
                    .left
                    .front
                    .world_wheel_transform
                    .p
                    .to_dvec3()
                    .is_finite(),
            "{ctx}: non-finite tank telemetry"
        );

        let bone_count = self.ragdoll_asset.bones().len();
        let mut ragdoll_slot_a_poses = vec![Transform3::IDENTITY; bone_count];
        let mut ragdoll_slot_b_poses = vec![Transform3::IDENTITY; bone_count];
        self.ragdoll_pool
            .instance(self.ragdoll_slot_a)
            .unwrap()
            .read_world_poses_relative_to(&self.world, self.origin, &mut ragdoll_slot_a_poses)
            .unwrap();
        self.ragdoll_pool
            .instance(self.ragdoll_slot_b)
            .unwrap()
            .read_world_poses_relative_to(&self.world, self.origin, &mut ragdoll_slot_b_poses)
            .unwrap();
        for p in ragdoll_slot_a_poses.iter().chain(&ragdoll_slot_b_poses) {
            assert!(
                p.p.is_finite() && p.q.is_finite(),
                "{ctx}: non-finite ragdoll pose"
            );
        }

        #[cfg(feature = "articulation")]
        let articulated_poses = {
            let mut poses = vec![Transform3::IDENTITY; bone_count];
            self.articulated_ragdoll
                .read_world_poses_relative_to(&self.world, self.origin, &mut poses)
                .unwrap();
            for p in &poses {
                assert!(
                    p.p.is_finite() && p.q.is_finite(),
                    "{ctx}: non-finite articulated pose"
                );
            }
            poses
        };

        let character_pos = self.character.position();
        assert!(
            character_pos.to_dvec3().is_finite() && self.character.linear_velocity().is_finite(),
            "{ctx}: non-finite character state"
        );

        for (label, sb) in [("cloth", &mut self.cloth), ("tet", &mut self.tet_soft)] {
            for p in sb.particle_positions() {
                assert!(
                    p.to_dvec3().is_finite(),
                    "{ctx}: non-finite {label} particle pos"
                );
            }
            for v in sb.particle_velocities() {
                assert!(v.is_finite(), "{ctx}: non-finite {label} particle vel");
            }
        }

        TickSignature {
            host_digest: host_digest(&self.participants()),
            world_digest: self.world.state_digest(DigestMode::ExactInternal).unwrap(),
            cloth_digest: self.cloth.state_digest(),
            tet_digest: self.tet_soft.state_digest(),
            car_wheels,
            bike_telemetry,
            tank_telemetry,
            ragdoll_slot_a_mode: self
                .ragdoll_pool
                .instance(self.ragdoll_slot_a)
                .unwrap()
                .mode(),
            ragdoll_slot_a_poses,
            ragdoll_slot_b_poses,
            #[cfg(feature = "articulation")]
            articulated_poses,
            character_pos,
            character_ground: self.character.ground_state(),
            character_ground_body: self.character.ground_body(),
            broken_joints: self
                .world
                .broken_joints()
                .iter()
                .map(|e| e.joint_id)
                .collect(),
        }
    }
}

#[test]
fn combined_arms_all_extensions_rollback_and_shift_origin() {
    let mut scene = CombinedArmsScene::<Vec3>::build(Vec3::ZERO, SolverConfig::default(), true);
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(16).unwrap();
    let shift = Vec3::new(12.5, -2.0, -7.25);

    let mut host_history: Vec<(Vec3, BuoyancySurface3d<Vec3>, HostState)> = Vec::new();
    let mut recorded: Vec<TickSignature<Vec3>> = Vec::new();
    let mut total_broken_events = 0usize;
    let initial_char_pos = scene.character.position();
    let initial_car_pos = scene.world.body_transform(scene.car_chassis).unwrap().p;
    let initial_bike_pos = scene.world.body_transform(scene.bike_chassis).unwrap().p;
    let initial_tank_pos = scene.world.body_transform(scene.tank_chassis).unwrap().p;
    let initial_gear_rot = scene.world.body_transform(scene.gear_b).unwrap().q;
    let initial_pulley_y = scene.world.body_transform(scene.pulley_b).unwrap().p.y;
    let initial_cloth_digest = scene.cloth.state_digest();
    let initial_tet_digest = scene.tet_soft.state_digest();
    let mut saw_car_grounded = false;
    let mut saw_bike_grounded = false;
    let mut saw_tank_grounded = false;
    let mut saw_buoyancy_submerged = false;
    let mut observed_modes: Vec<RagdollMode> = Vec::new();

    // Run 16 ticks, capturing every tick into the 16-slot RollbackRing before stepping.
    for tick in 0..16u64 {
        host_history.push((
            scene.origin,
            scene.buoyancy_surface,
            HostState::capture(&scene.participants()),
        ));
        let slot = ring.capture_slot_for_step(tick);
        scene.world.capture_snapshot(slot);
        scene.step_tick(tick, &InlineScheduler, true, Some(shift));
        let buoy_q = scene
            .world
            .query_buoyancy(scene.boat_body, &scene.buoyancy_surface)
            .unwrap();
        saw_buoyancy_submerged |= buoy_q.submerged_fraction > 0.0;
        let sig = scene.signature(&format!("combined-arms-run-tick-{tick}"));
        total_broken_events += sig.broken_joints.len();
        saw_car_grounded |= sig.car_wheels.iter().any(|w| w.grounded);
        saw_bike_grounded |= sig.bike_telemetry.front.grounded || sig.bike_telemetry.rear.grounded;
        saw_tank_grounded |= sig.tank_telemetry.left.grounded_wheels > 0
            || sig.tank_telemetry.right.grounded_wheels > 0;
        if observed_modes.last() != Some(&sig.ragdoll_slot_a_mode) {
            observed_modes.push(sig.ragdoll_slot_a_mode);
        }
        // Character inner kinematic proxy must stay synchronized with the virtual character.
        let proxy_p = scene.world.body_transform(scene.character_proxy).unwrap().p;
        assert!(
            (proxy_p - sig.character_pos).length() < 1e-4,
            "tick {tick}: inner proxy diverged from character virtual pos"
        );
        recorded.push(sig);
    }

    assert!(
        total_broken_events >= 1,
        "heavy VHACD hull drop must fracture at least one breakable bridge joint"
    );
    assert!(
        saw_buoyancy_submerged,
        "VHACD concave boat must be submerged in BuoyancySurface3d"
    );
    assert!(saw_car_grounded, "car must ground on approach/ramp");
    assert!(saw_bike_grounded, "motorcycle must ground on apron");
    assert!(
        saw_tank_grounded,
        "tracked vehicle must ground on streamed HeightField3d chunk"
    );
    assert!(
        (scene.character.position().x + shift.x) > initial_char_pos.x + 0.15,
        "character should make forward progress climbing the terraced voxel shoreline"
    );
    assert!(
        (scene.world.body_transform(scene.car_chassis).unwrap().p + shift - initial_car_pos)
            .length()
            > 0.05,
        "car chassis must move"
    );
    assert!(
        (scene.world.body_transform(scene.bike_chassis).unwrap().p + shift - initial_bike_pos)
            .length()
            > 0.05,
        "bike chassis must move"
    );
    assert!(
        (scene.world.body_transform(scene.tank_chassis).unwrap().p + shift - initial_tank_pos)
            .length()
            > 0.05,
        "tank chassis must move"
    );
    assert!(
        scene.world.body_transform(scene.gear_b).unwrap().q != initial_gear_rot,
        "GearJoint3d must rotate driven shaft gear_b"
    );
    assert!(
        (scene.world.body_transform(scene.pulley_b).unwrap().p.y + shift.y - initial_pulley_y)
            .abs()
            > 0.02,
        "PulleyJoint3d must move asymmetric counterweights"
    );
    assert_ne!(
        scene.cloth.state_digest(),
        initial_cloth_digest,
        "cloth softbody must deform"
    );
    assert_ne!(
        scene.tet_soft.state_digest(),
        initial_tet_digest,
        "tetrahedral softbody must deform/move"
    );
    assert!(
        observed_modes.contains(&RagdollMode::Kinematic)
            && observed_modes.contains(&RagdollMode::Dynamic)
            && observed_modes.contains(&RagdollMode::Parked)
            && observed_modes
                .iter()
                .filter(|m| matches!(m, RagdollMode::ActiveDrive { .. }))
                .count()
                >= 2,
        "ragdoll slot A must cycle Kinematic -> ActiveDrive -> Dynamic -> Parked -> respawn: {observed_modes:?}"
    );

    // Rewind 8 ticks (from tick 16 back to tick 8), spanning fracture (9), remove_compound_child (11),
    // and shift_origin (12), then replay identical inputs and verify 0-bit parity on every tick.
    let rewind_tick = 8u64;
    let snap = ring
        .find_step(rewind_tick)
        .expect("tick 8 must reside in 16-slot ring");
    scene.world.restore_snapshot(snap).unwrap();
    ring.truncate_after(rewind_tick);
    scene.origin = host_history[rewind_tick as usize].0;
    scene.buoyancy_surface = host_history[rewind_tick as usize].1;
    scene.restore_host(&host_history[rewind_tick as usize].2);

    for tick in rewind_tick..16u64 {
        let slot = ring.capture_slot_for_step(tick);
        scene.world.capture_snapshot(slot);
        scene.step_tick(tick, &InlineScheduler, true, Some(shift));
        let replayed = scene.signature(&format!("combined-arms-replay-tick-{tick}"));
        assert_eq!(
            replayed, recorded[tick as usize],
            "combined-arms 0-bit rollback replay mismatch at tick {tick}"
        );
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn combined_arms_f64_50km_with_all_extensions() {
    // Explicitly exercise every f64-world alias at 50 km coordinates.
    let origin = DVec3::new(50_000.0, 0.0, -50_000.0);
    let mut scene = CombinedArmsScene::<DVec3>::build(origin, SolverConfig::default(), false);

    // Type-check every F64 alias explicitly against the live scene fields.
    let _: &World3dF64 = &scene.world;
    let _: &CharacterVirtual3dF64 = &scene.character;
    let _: &VehicleController3dF64 = &scene.car;
    let _: &MotorcycleController3dF64 = &scene.bike;
    let _: &TrackedVehicleController3dF64 = &scene.tank;
    let _: &RagdollPool3dF64 = &scene.ragdoll_pool;
    let _: &SoftBodyController3dF64 = &scene.cloth;
    let _: &BuoyancySurface3dF64 = &scene.buoyancy_surface;

    let mut ring = RollbackRing::<World3dF64Snapshot>::try_with_capacity(16).unwrap();
    let shift = DVec3::new(256.0, 0.0, -256.0);
    let mut host_history: Vec<(DVec3, BuoyancySurface3dF64, HostState)> = Vec::new();
    let mut recorded: Vec<TickSignature<DVec3>> = Vec::new();
    let mut broken_count = 0usize;

    for tick in 0..16u64 {
        host_history.push((
            scene.origin,
            scene.buoyancy_surface,
            HostState::capture(&scene.participants()),
        ));
        let slot = ring.capture_slot_for_step(tick);
        scene.world.capture_snapshot(slot);
        scene.step_tick(tick, &InlineScheduler, true, Some(shift));
        let sig = scene.signature(&format!("f64-50km-run-tick-{tick}"));
        broken_count += sig.broken_joints.len();
        recorded.push(sig);
    }
    assert!(
        broken_count >= 1,
        "f64 50 km bridge must fracture on heavy drop"
    );

    // Verify sub-millimeter precision of relative readers at ~50 km coordinates.
    let render_origin = scene.origin;
    let n = scene.cloth.particle_count();
    let mut abs_pos = vec![DVec3::ZERO; n];
    let mut rel_pos = vec![Vec3::ZERO; n];
    scene.cloth.read_positions(&mut abs_pos).unwrap();
    scene
        .cloth
        .read_positions_relative_to(render_origin, &mut rel_pos)
        .unwrap();
    for (abs, rel) in abs_pos.iter().zip(&rel_pos) {
        let exact = *abs - render_origin;
        let err = (exact - rel.to_dvec3()).length();
        assert!(
            err < 1e-4,
            "softbody read_positions_relative_to lost precision at 50 km: err={err}"
        );
    }

    let bone_count = scene.ragdoll_asset.bones().len();
    let mut precise_bones = vec![BodyPose3d::new(DVec3::ZERO, Quat::IDENTITY); bone_count];
    let mut rel_bones = vec![Transform3::IDENTITY; bone_count];
    let inst = scene.ragdoll_pool.instance(scene.ragdoll_slot_b).unwrap();
    inst.read_precise_world_poses(&scene.world, &mut precise_bones)
        .unwrap();
    inst.read_world_poses_relative_to(&scene.world, render_origin, &mut rel_bones)
        .unwrap();
    for (abs, rel) in precise_bones.iter().zip(&rel_bones) {
        let exact = abs.p - render_origin;
        let err = (exact - rel.p.to_dvec3()).length();
        assert!(
            err < 1e-4,
            "ragdoll read_world_poses_relative_to lost precision at 50 km: err={err}"
        );
    }

    // Rewind 8 ticks across fracture + remove_compound_child + shift_origin and assert 0-bit parity.
    let rewind_tick = 8u64;
    scene
        .world
        .restore_snapshot(ring.find_step(rewind_tick).unwrap())
        .unwrap();
    ring.truncate_after(rewind_tick);
    scene.origin = host_history[rewind_tick as usize].0;
    scene.buoyancy_surface = host_history[rewind_tick as usize].1;
    scene.restore_host(&host_history[rewind_tick as usize].2);

    for tick in rewind_tick..16u64 {
        let slot = ring.capture_slot_for_step(tick);
        scene.world.capture_snapshot(slot);
        scene.step_tick(tick, &InlineScheduler, true, Some(shift));
        let replayed = scene.signature(&format!("f64-50km-replay-tick-{tick}"));
        assert_eq!(
            replayed, recorded[tick as usize],
            "f64 50 km 0-bit rollback replay mismatch at tick {tick}"
        );
    }
}

fn run_parity_trajectory(
    simd_mode: SimdMode,
    scheduler: &dyn TaskScheduler,
    ticks: u64,
    label: &str,
) -> Vec<TickSignature<Vec3>> {
    let cfg = SolverConfig {
        simd_mode,
        min_parallel_color_constraints: 2,
        ..Default::default()
    };
    let mut scene = CombinedArmsScene::<Vec3>::build(Vec3::ZERO, cfg, false);
    let mut out = Vec::with_capacity(ticks as usize);
    for tick in 0..ticks {
        scene.step_tick(tick, scheduler, true, Some(Vec3::new(6.0, -1.0, -3.5)));
        out.push(scene.signature(&format!("{label}-tick-{tick}")));
    }
    out
}

#[test]
fn combined_arms_simd_and_worker_parity() {
    let ticks = 25u64;
    let baseline = run_parity_trajectory(SimdMode::Scalar4, &InlineScheduler, ticks, "scalar4-1w");

    let simd_modes = [
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ];
    for mode in simd_modes {
        let actual = run_parity_trajectory(mode, &InlineScheduler, ticks, &format!("{mode:?}-1w"));
        assert_eq!(
            actual, baseline,
            "combined-arms 0-bit SIMD mismatch for {mode:?} vs Scalar4"
        );
    }

    for workers in [1usize, 2, 4, 8, 16] {
        let sched = ScopedThreadScheduler::new(workers);
        let actual =
            run_parity_trajectory(SimdMode::Auto, &sched, ticks, &format!("scoped-{workers}w"));
        assert_eq!(
            actual, baseline,
            "combined-arms 0-bit worker parity mismatch for ScopedThreadScheduler({workers})"
        );
    }

    let pool = ResidentThreadPool::new(4);
    let actual = run_parity_trajectory(SimdMode::Auto, &pool, ticks, "resident-4w");
    assert_eq!(
        actual, baseline,
        "combined-arms 0-bit worker parity mismatch for ResidentThreadPool(4)"
    );
}

#[test]
fn soak_cross_extension_worker_parity_1_to_16() {
    let ticks = 25u64;
    let baseline = run_parity_trajectory(SimdMode::Scalar4, &InlineScheduler, ticks, "soak-base");

    for workers in 1..=16usize {
        let sched = ScopedThreadScheduler::new(workers);
        let actual = run_parity_trajectory(
            SimdMode::Auto,
            &sched,
            ticks,
            &format!("soak-scoped-{workers}w"),
        );
        assert_eq!(
            actual, baseline,
            "soak 1..=16 worker parity mismatch at ScopedThreadScheduler({workers})"
        );
    }

    for workers in [2usize, 8, 16] {
        let pool = ResidentThreadPool::new(workers);
        let actual = run_parity_trajectory(
            SimdMode::Auto,
            &pool,
            ticks,
            &format!("soak-resident-{workers}w"),
        );
        assert_eq!(
            actual, baseline,
            "soak resident worker parity mismatch at ResidentThreadPool({workers})"
        );
    }
}

#[test]
fn combined_arms_reconcile_and_baryxwld_mid_chaos_fork() {
    let mut scene = CombinedArmsScene::<Vec3>::build(Vec3::ZERO, SolverConfig::default(), false);
    for tick in 0..12u64 {
        scene.step_tick(tick, &InlineScheduler, true, None);
    }

    let policy = ReconcilePolicy::default();

    // 1. VehicleController3d::reconcile_state (soft + teleport).
    let car_pose = scene.world.body_transform(scene.car_chassis).unwrap();
    let (car_v, car_w) = scene.world.body_velocity(scene.car_chassis).unwrap();
    let car_wheels: Vec<WheelCorrection3d> = (0..4)
        .map(|i| {
            let st = scene.car.wheel_state(&scene.world, i).unwrap();
            WheelCorrection3d {
                spin_angle: st.spin_angle,
                angular_velocity: st.angular_velocity,
                compression: st.compression,
            }
        })
        .collect();
    let soft_car = scene
        .car
        .reconcile_state(
            &mut scene.world,
            BodyPose3d::new(car_pose.p + Vec3::new(0.02, 0.0, 0.0), car_pose.q),
            car_v + Vec3::new(0.1, 0.0, 0.0),
            car_w,
            &car_wheels,
            policy,
        )
        .unwrap();
    assert_eq!(soft_car, ReconcileOutcome::SoftReconciled);
    let tele_car = scene
        .car
        .reconcile_state(
            &mut scene.world,
            BodyPose3d::new(car_pose.p + Vec3::new(0.45, 0.05, 0.0), car_pose.q),
            car_v,
            car_w,
            &car_wheels,
            policy,
        )
        .unwrap();
    assert_eq!(tele_car, ReconcileOutcome::Teleported);

    // Also soft-reconcile motorcycle and tracked controllers.
    let bike_pose = scene.world.body_transform(scene.bike_chassis).unwrap();
    let (bike_v, bike_w) = scene.world.body_velocity(scene.bike_chassis).unwrap();
    let bike_wheels: Vec<WheelCorrection3d> = (0..2)
        .map(|i| {
            let st = scene.bike.wheel_state(&scene.world, i).unwrap();
            WheelCorrection3d {
                spin_angle: st.spin_angle,
                angular_velocity: st.angular_velocity,
                compression: st.compression,
            }
        })
        .collect();
    let bike_out = scene
        .bike
        .reconcile_state(
            &mut scene.world,
            BodyPose3d::new(bike_pose.p + Vec3::new(0.0, 0.0, 0.02), bike_pose.q),
            bike_v,
            bike_w,
            &bike_wheels,
            policy,
        )
        .unwrap();
    assert_eq!(bike_out, ReconcileOutcome::SoftReconciled);

    let tank_pose = scene.world.body_transform(scene.tank_chassis).unwrap();
    let (tank_v, tank_w) = scene.world.body_velocity(scene.tank_chassis).unwrap();
    let n_side = scene.tank.descriptor().roadwheels_per_side;
    let left_w = scene
        .tank
        .wheel_state(&scene.world, 0)
        .unwrap()
        .angular_velocity;
    let right_w = scene
        .tank
        .wheel_state(&scene.world, n_side)
        .unwrap()
        .angular_velocity;
    let tank_wheels: Vec<WheelCorrection3d> = (0..n_side * 2)
        .map(|i| {
            let st = scene.tank.wheel_state(&scene.world, i).unwrap();
            WheelCorrection3d {
                spin_angle: st.spin_angle,
                angular_velocity: if i < n_side { left_w } else { right_w },
                compression: st.compression,
            }
        })
        .collect();
    let tank_out = scene
        .tank
        .reconcile_state(
            &mut scene.world,
            BodyPose3d::new(tank_pose.p + Vec3::new(0.02, 0.0, 0.0), tank_pose.q),
            tank_v,
            tank_w,
            &tank_wheels,
            policy,
        )
        .unwrap();
    assert_eq!(tank_out, ReconcileOutcome::SoftReconciled);

    // 2. Ragdoll pelvis reconcile (soft + teleport).
    let pelvis = scene
        .ragdoll_pool
        .instance(scene.ragdoll_slot_b)
        .unwrap()
        .body_ids()[0];
    let p_pose = scene.world.body_transform(pelvis).unwrap();
    let (p_v, p_w) = scene.world.body_velocity(pelvis).unwrap();
    assert_eq!(
        scene
            .world
            .reconcile_body_state(
                pelvis,
                BodyPose3d::new(p_pose.p + Vec3::new(0.02, 0.01, 0.0), p_pose.q),
                p_v,
                p_w,
                policy,
            )
            .unwrap(),
        ReconcileOutcome::SoftReconciled
    );
    assert_eq!(
        scene
            .world
            .reconcile_body_state(
                pelvis,
                BodyPose3d::new(p_pose.p + Vec3::new(0.35, 0.05, 0.0), p_pose.q),
                p_v,
                p_w,
                policy,
            )
            .unwrap(),
        ReconcileOutcome::Teleported
    );

    // 3. CharacterVirtual3d::reconcile_state (soft + teleport) + inner kinematic proxy body.
    let c_pos = scene.character.position();
    let c_vel = scene.character.linear_velocity();
    assert_eq!(
        scene
            .character
            .reconcile_state(c_pos + Vec3::new(0.02, 0.0, 0.0), c_vel, policy)
            .unwrap(),
        ReconcileOutcome::SoftReconciled
    );
    let new_c_pos = c_pos + Vec3::new(0.3, 0.05, 0.0);
    assert_eq!(
        scene
            .character
            .reconcile_state(new_c_pos, c_vel, policy)
            .unwrap(),
        ReconcileOutcome::Teleported
    );
    assert_eq!(
        scene
            .world
            .reconcile_body_state(
                scene.character_proxy,
                BodyPose3d::new(new_c_pos, scene.character.rotation()),
                c_vel,
                Vec3::ZERO,
                policy,
            )
            .unwrap(),
        ReconcileOutcome::Teleported
    );

    // 4. Softbody-anchored dynamic bridge plank reconcile (soft).
    let plank = scene.bridge_planks[1];
    let plank_pose = scene.world.body_transform(plank).unwrap();
    let (plank_v, plank_w) = scene.world.body_velocity(plank).unwrap();
    assert_eq!(
        scene
            .world
            .reconcile_body_state(
                plank,
                BodyPose3d::new(plank_pose.p + Vec3::new(0.0, 0.02, 0.0), plank_pose.q),
                plank_v,
                plank_w,
                policy,
            )
            .unwrap(),
        ReconcileOutcome::SoftReconciled
    );

    // 5. Floating mutable-compound VHACD boat reconcile (soft + teleport).
    let boat_pose = scene.world.body_transform(scene.boat_body).unwrap();
    let (boat_v, boat_w) = scene.world.body_velocity(scene.boat_body).unwrap();
    assert_eq!(
        scene
            .world
            .reconcile_body_state(
                scene.boat_body,
                BodyPose3d::new(boat_pose.p + Vec3::new(0.02, 0.01, 0.0), boat_pose.q),
                boat_v,
                boat_w,
                policy,
            )
            .unwrap(),
        ReconcileOutcome::SoftReconciled
    );
    assert_eq!(
        scene
            .world
            .reconcile_body_state(
                scene.boat_body,
                BodyPose3d::new(boat_pose.p + Vec3::new(0.3, 0.05, -0.1), boat_pose.q),
                boat_v,
                boat_w,
                policy,
            )
            .unwrap(),
        ReconcileOutcome::Teleported
    );

    scene.world.sync_queries().unwrap();
    // Advance 2 more mid-chaos ticks so warm contacts, active ragdoll, vehicles, and cloth interact.
    for tick in 12..14u64 {
        scene.step_tick(tick, &InlineScheduler, false, None);
    }

    // Encode mid-chaos BARYXWLD frame.
    let mut encoded = Vec::new();
    let mut registry = baryx::d3::CustomConstraintRegistry3d::new();
    scene.car.register_codec(&mut registry).unwrap();
    scene
        .world
        .encode_binary_state_with_registry(&mut encoded, &registry)
        .unwrap();

    let saved = HostState::capture(&scene.participants());
    let mut fork = CombinedArmsScene::<Vec3>::build(Vec3::ZERO, SolverConfig::default(), false);
    fork.origin = scene.origin;
    fork.buoyancy_surface = scene.buoyancy_surface;
    fork.world
        .decode_binary_state_with_registry(&encoded, &registry)
        .unwrap();
    fork.restore_host(&saved);
    // G05. Equal serialized ordinals grant no authority over a different world or instance.
    assert!(scene.car.wheel_state(&fork.world, 0).is_err());
    assert!(fork.car.wheel_state(&fork.world, 0).is_err());
    let local = |id: baryx::d3::UserConstraintId| {
        let handle = fork.world.constraint_handle(id.raw()).unwrap();
        assert_ne!(id, handle);
        handle
    };
    fork.car = VehicleController3d::rebind(
        &fork.world,
        local(scene.car.constraint_id()),
        Default::default(),
    )
    .unwrap();
    fork.bike = MotorcycleController3d::rebind(
        &fork.world,
        local(scene.bike.constraint_id()),
        Default::default(),
    )
    .unwrap();
    fork.tank = TrackedVehicleController3d::rebind(
        &fork.world,
        local(scene.tank.constraint_id()),
        Default::default(),
    )
    .unwrap();
    // Verify byte-identical re-encode immediately after decode.
    let mut reencoded = Vec::new();
    fork.world
        .encode_binary_state_with_registry(&mut reencoded, &registry)
        .unwrap();
    assert_eq!(
        reencoded, encoded,
        "BARYXWLD re-encode after mid-chaos decode must be byte-identical"
    );
    assert_eq!(
        scene.signature("fork-initial-orig"),
        fork.signature("fork-initial-decoded"),
        "initial post-decode state must be 0-bit identical across all extensions"
    );

    // Step BOTH forks 60 ticks with identical inputs and assert 0-bit parity every single tick.
    for tick in 14..74u64 {
        scene.step_tick(tick, &InlineScheduler, false, None);
        fork.step_tick(tick, &InlineScheduler, false, None);
        let sig_orig = scene.signature(&format!("fork-orig-tick-{tick}"));
        let sig_fork = fork.signature(&format!("fork-copy-tick-{tick}"));
        assert_eq!(
            sig_fork, sig_orig,
            "mid-chaos BARYXWLD fork diverged at tick {tick}"
        );
    }
}
