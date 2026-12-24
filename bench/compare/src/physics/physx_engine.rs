use std::ptr::{NonNull, null, null_mut};

use physx::foundation::DefaultAllocator;
use physx::prelude::PhysicsFoundation;
use physx::traits::Class;
use physx_sys::*;

use super::protocol::{BoxSpec, Engine, Error, FRICTION, GRAVITY, Ray, Scene, State};

pub const LABEL: &str = "PhysX 5.1.3 (TGS)";
type Shape = physx::shape::PxShape<(), physx::material::PxMaterial<()>>;
type Foundation = PhysicsFoundation<DefaultAllocator, Shape>;

struct Actor {
    ptr: NonNull<PxRigidActor>,
    dynamic: bool,
}

struct Physx {
    actors: Vec<Actor>,
    scene: Option<NonNull<PxScene>>,
    dispatcher: Option<NonNull<PxDefaultCpuDispatcher>>,
    // The foundation must outlive every SDK object owned by this world.
    foundation: Foundation,
}

fn vector([x, y, z]: [f32; 3]) -> PxVec3 {
    PxVec3 { x, y, z }
}

pub fn build(scene: &Scene, boxes: &[BoxSpec], threads: u32) -> Result<Box<dyn Engine>, Error> {
    let mut world = Physx {
        actors: Vec::with_capacity(boxes.len()),
        scene: None,
        dispatcher: None,
        foundation: Foundation::default(),
    };
    let physics: *mut PxPhysics = world.foundation.physics_mut().as_mut_ptr();
    // SAFETY: The SDK objects belong to this world. An inline dispatcher runs on the caller
    // for 1T; in the 8T run the dispatcher has eight workers and fetchResults waits for them.
    let material = unsafe {
        let cpu_threads = if threads == 1 { 0 } else { threads };
        let dispatcher = NonNull::new(phys_PxDefaultCpuDispatcherCreate(
            cpu_threads,
            null_mut(),
            PxDefaultCpuDispatcherWaitForWorkMode::WaitForWork,
            0,
        ))
        .ok_or("PhysX dispatcher creation failed")?;
        world.dispatcher = Some(dispatcher);
        let mut desc = PxSceneDesc_new(PxPhysics_getTolerancesScale(physics));
        desc.gravity = vector([0.0, GRAVITY, 0.0]);
        desc.cpuDispatcher = dispatcher.as_ptr().cast();
        desc.filterShader = get_default_simulation_filter_shader();
        desc.solverType = PxSolverType::Tgs;
        world.scene = Some(
            NonNull::new(PxPhysics_createScene_mut(physics, &desc))
                .ok_or("PhysX scene creation failed")?,
        );
        NonNull::new(PxPhysics_createMaterial_mut(
            physics, FRICTION, FRICTION, 0.0,
        ))
        .ok_or("PhysX material creation failed")?
    };
    let result = world.populate(scene, physics, material, boxes);
    // SAFETY: Each attached shape retains its own reference. Release the creator's reference.
    unsafe { PxBase_release_mut(material.as_ptr().cast()) };
    result?;
    Ok(Box::new(world))
}

impl Physx {
    fn populate(
        &mut self,
        scene: &Scene,
        physics: *mut PxPhysics,
        material: NonNull<PxMaterial>,
        boxes: &[BoxSpec],
    ) -> Result<(), Error> {
        let native = self.scene.ok_or("PhysX scene missing")?.as_ptr();
        let identity = PxQuat {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        };
        // SAFETY: The scene and material are live. These SDK geometry/transform calls copy
        // their inputs. PxRigidStatic/PxRigidDynamic have PxRigidActor at offset zero.
        unsafe {
            let local = PxTransform {
                p: vector([0.0; 3]),
                q: identity,
            };
            for spec in boxes {
                let [x, y, z] = spec.half;
                let geometry = PxBoxGeometry_new(x, y, z);
                let base_geometry = (&geometry as *const PxBoxGeometry).cast::<PxGeometry>();
                let pose = PxTransform {
                    p: vector(spec.position),
                    q: identity,
                };
                let dynamic = !spec.fixed();
                let ptr = if dynamic {
                    let ptr = phys_PxCreateDynamic(
                        physics,
                        &pose,
                        base_geometry,
                        material.as_ptr(),
                        1.0,
                        &local,
                    );
                    if !ptr.is_null() {
                        PxRigidBody_setLinearDamping_mut(ptr.cast(), 0.0);
                        PxRigidBody_setAngularDamping_mut(ptr.cast(), 0.0);
                        PxRigidDynamic_setSolverIterationCounts_mut(ptr, 4, 1);
                        if !spec.cold() {
                            PxRigidDynamic_setSleepThreshold_mut(ptr, 0.0);
                            PxRigidDynamic_setWakeCounter_mut(ptr, 10_000.0);
                        }
                    }
                    ptr.cast()
                } else {
                    phys_PxCreateStatic(physics, &pose, base_geometry, material.as_ptr(), &local)
                        .cast()
                };
                let ptr = NonNull::new(ptr).ok_or("PhysX actor creation failed")?;
                self.actors.push(Actor { ptr, dynamic });
                if !PxScene_addActor_mut(native, ptr.as_ptr().cast(), null()) {
                    return Err("PhysX could not add actor".into());
                }
            }
            for actor in self.actors.iter().skip(1).take(scene.sleeping as usize) {
                PxRigidDynamic_putToSleep_mut(actor.ptr.as_ptr().cast());
            }
        }
        Ok(())
    }
}

impl Drop for Physx {
    fn drop(&mut self) {
        // SAFETY: All updates complete before returning from step(). Release in dependency order
        // even if setup stops partway through allocation or insertion.
        unsafe {
            for actor in self.actors.drain(..) {
                PxActor_release_mut(actor.ptr.as_ptr().cast());
            }
            if let Some(scene) = self.scene.take() {
                PxScene_release_mut(scene.as_ptr());
            }
            if let Some(dispatcher) = self.dispatcher.take() {
                PxDefaultCpuDispatcher_release_mut(dispatcher.as_ptr());
            }
        }
    }
}

impl Engine for Physx {
    fn step(&mut self, dt: f32) -> Result<(), Error> {
        let scene = self.scene.ok_or("PhysX scene missing")?.as_ptr();
        let mut error = 0;
        // SAFETY: The scene is exclusively borrowed. Fetch blocks until SDK jobs finish.
        unsafe {
            if PxScene_simulate_mut(scene, dt, null_mut(), null_mut(), 0, true)
                && PxScene_fetchResults_mut(scene, true, &mut error)
                && error == 0
            {
                return Ok(());
            }
        }
        Err(format!("PhysX simulate/fetch failed (error flags {error:#x})").into())
    }

    fn read(&mut self, states: &mut [State]) {
        let finite = |v: PxVec3| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
        for (actor, state) in self.actors.iter().zip(states) {
            // SAFETY: Actor handles remain registered and this runs after fetchResults.
            unsafe {
                let pose = PxRigidActor_getGlobalPose(actor.ptr.as_ptr());
                let dynamic = actor.ptr.as_ptr().cast::<PxRigidDynamic>();
                let velocity_ok = !actor.dynamic
                    || (finite(PxRigidDynamic_getLinearVelocity(dynamic))
                        && finite(PxRigidDynamic_getAngularVelocity(dynamic)));
                *state = State {
                    position: [pose.p.x, pose.p.y, pose.p.z],
                    rotation: [pose.q.x, pose.q.y, pose.q.z, pose.q.w],
                    alive_finite: velocity_ok.into(),
                    awake: u32::from(actor.dynamic && !PxRigidDynamic_isSleeping(dynamic)),
                };
            }
        }
    }

    fn cast(&mut self, rays: &[Ray], distances: &mut [f32]) -> Result<(), Error> {
        let scene = self.scene.ok_or("PhysX scene missing")?;
        // SAFETY: The scene is idle and contains only static actors. The hit buffer uses the
        // SDK's POD ABI, with valid zeroed fields. An SDK hit overwrites the distance.
        unsafe {
            let filter = PxQueryFilterData_new();
            let mut hit: PxRaycastHit = std::mem::zeroed();
            for (ray, distance) in rays.iter().zip(distances) {
                let found = PxSceneQueryExt_raycastSingle(
                    scene.as_ptr(),
                    &vector(ray.origin),
                    &vector(ray.direction),
                    ray.length,
                    PxHitFlags::empty(),
                    &mut hit,
                    &filter,
                    null_mut(),
                    null(),
                );
                *distance = if found { hit.distance } else { -1.0 };
            }
        }
        Ok(())
    }
}
