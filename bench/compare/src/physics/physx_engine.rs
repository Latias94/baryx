use super::protocol::*;
use physx::{foundation::DefaultAllocator, prelude::PhysicsFoundation, traits::Class};
use physx_sys::*;
use std::ptr::{self, NonNull, null, null_mut};
type Shape = physx::shape::PxShape<(), physx::material::PxMaterial<()>>;
type Foundation = PhysicsFoundation<DefaultAllocator, Shape>;
struct Actor {
    ptr: NonNull<PxRigidActor>,
    dynamic: bool,
}
impl Drop for Actor {
    fn drop(&mut self) {
        // SAFETY: owns the unique creator reference, also removes the actor from its scene.
        unsafe { PxActor_release_mut(self.ptr.as_ptr().cast()) }
    }
}
struct World {
    matched: bool,
    actors: Vec<Option<Actor>>,
    joints: Vec<NonNull<PxJoint>>,
    scene: *mut PxScene,
    dispatcher: *mut PxDefaultCpuDispatcher,
    foundation: Foundation,
    scratch: Vec<PxOverlapHit>,
}
impl Drop for World {
    fn drop(&mut self) {
        // SAFETY: updates are synchronous. Release joints before actors and their scene before the SDK.
        unsafe {
            for j in self.joints.drain(..) {
                PxJoint_release_mut(j.as_ptr())
            }
            self.actors.clear();
            if !self.scene.is_null() {
                PxScene_release_mut(self.scene)
            }
            if !self.dispatcher.is_null() {
                PxDefaultCpuDispatcher_release_mut(self.dispatcher)
            }
        }
    }
}
fn vec3([x, y, z]: [f32; 3]) -> PxVec3 {
    PxVec3 { x, y, z }
}
fn array(v: PxVec3) -> [f32; 3] {
    [v.x, v.y, v.z]
}
fn pose(p: Pose) -> PxTransform {
    let [x, y, z, w] = p.rotation;
    PxTransform {
        p: vec3(p.position),
        q: PxQuat { x, y, z, w },
    }
}
fn at(position: [f32; 3]) -> PxTransform {
    pose(Pose {
        position,
        rotation: [0., 0., 0., 1.],
    })
}
fn sideways() -> PxQuat {
    let v = std::f32::consts::FRAC_1_SQRT_2;
    PxQuat {
        x: 0.,
        y: 0.,
        z: v,
        w: v,
    }
}
unsafe extern "C" fn filter(info: *mut FilterShaderCallbackInfo) -> PxFilterFlags {
    // SAFETY: SDK supplies a valid pair and writable flags for this callback.
    unsafe {
        let f = &*info;
        let (a, b) = (f.filterData0, f.filterData1);
        if a.word0 & b.word1 == 0 || b.word0 & a.word1 == 0 {
            return PxFilterFlags::Suppress;
        }
        *f.pairFlags = PxPairFlags::ContactDefault;
        if a.word2 | b.word2 != 0 {
            *f.pairFlags |= PxPairFlags::DetectCcdContact;
        }
        PxFilterFlags::empty()
    }
}
pub fn build(f: &Fixture, t: u32) -> Result<Box<dyn Engine>> {
    if f.joint_model != RIGID {
        return Err("missing: reduced-coordinate articulation adapter".into());
    }
    let mut w = World {
        matched: f.preset == MATCHED,
        actors: Vec::with_capacity(f.body_count as usize),
        joints: vec![],
        scene: null_mut(),
        dispatcher: null_mut(),
        foundation: Foundation::default(),
        scratch: vec![unsafe { std::mem::zeroed() }; 4096],
    };
    let physics: *mut PxPhysics = w.foundation.physics_mut().as_mut_ptr();
    // SAFETY: physics, dispatcher and scene stay live until World::drop. All descriptors are copied.
    unsafe {
        w.dispatcher = phys_PxDefaultCpuDispatcherCreate(
            if t == 1 { 0 } else { t },
            null_mut(),
            PxDefaultCpuDispatcherWaitForWorkMode::WaitForWork,
            0,
        );
        if w.dispatcher.is_null() {
            return Err("dispatcher creation failed".into());
        }
        let mut desc = PxSceneDesc_new(PxPhysics_getTolerancesScale(physics));
        desc.gravity = vec3([0., f.gravity, 0.]);
        desc.solverType = PxSolverType::Tgs;
        desc.cpuDispatcher = w.dispatcher.cast();
        enable_custom_filter_shader(&mut desc, filter, 0);
        if f.bullets != 0 {
            desc.flags |= PxSceneFlags::EnableCcd;
        }
        w.scene = PxPhysics_createScene_mut(physics, &desc);
        if w.scene.is_null() {
            return Err("scene creation failed".into());
        }
        for d in f.bodies() {
            let actor = w.add(d)?;
            w.actors.push(Some(actor));
        }
        for j in f.joints() {
            let (a, b) = (w.actor(j.a)?, w.actor(j.b)?);
            let (mut fa, mut fb) = (at(j.anchor_a), at(j.anchor_b));
            let ptr = if j.kind == REVOLUTE {
                let [x, y, z, w] =
                    glam::Quat::from_rotation_arc(glam::Vec3::X, j.axis.into()).to_array();
                fa.q = PxQuat { x, y, z, w };
                fb.q = fa.q;
                let hinge = phys_PxRevoluteJointCreate(physics, a, &fa, b, &fb);
                if !hinge.is_null() && j.enable_limit != 0 {
                    let limits = PxJointAngularLimitPair_new(j.lower_limit, j.upper_limit, -1.);
                    PxRevoluteJoint_setLimit_mut(hinge, &limits);
                    PxRevoluteJoint_setRevoluteJointFlag_mut(
                        hinge,
                        PxRevoluteJointFlag::LimitEnabled,
                        true,
                    );
                }
                hinge.cast::<PxJoint>()
            } else {
                phys_PxSphericalJointCreate(physics, a, &fa, b, &fb).cast()
            };
            let joint = NonNull::new(ptr).ok_or("joint rejected")?;
            PxJoint_setConstraintFlag_mut(
                joint.as_ptr(),
                PxConstraintFlag::CollisionEnabled,
                j.collide != 0,
            );
            w.joints.push(joint);
        }
    }
    Ok(Box::new(w))
}
fn data<T>(src: &[T]) -> PxBoundedData {
    // SAFETY: POD with integer, padding and pointer fields only.
    let mut d: PxBoundedData = unsafe { std::mem::zeroed() };
    d.stride = size_of::<T>() as u32;
    d.count = src.len() as u32;
    d.data = src.as_ptr().cast();
    d
}
impl World {
    fn actor(&self, slot: u32) -> Result<*mut PxRigidActor> {
        Ok(self.actors[slot as usize]
            .as_ref()
            .ok_or("missing actor")?
            .ptr
            .as_ptr())
    }
    fn add(&mut self, d: &Body) -> Result<Actor> {
        let physics: *mut PxPhysics = self.foundation.physics_mut().as_mut_ptr();
        // SAFETY: geometry is copied at creation, exclusive shapes retain mesh and material references.
        // Static and dynamic actors share the PxRigidActor base at offset zero.
        unsafe {
            let dynamic = d.body_type != STATIC;
            let raw: *mut PxRigidActor = if dynamic {
                PxPhysics_createRigidDynamic_mut(physics, &pose(d.pose)).cast()
            } else {
                PxPhysics_createRigidStatic_mut(physics, &pose(d.pose)).cast()
            };
            let actor = Actor {
                ptr: NonNull::new(raw).ok_or("actor creation failed")?,
                dynamic,
            };
            (*raw).userData = d.id as usize as _;
            let mat = PxPhysics_createMaterial_mut(physics, d.friction, d.friction, d.restitution);
            if mat.is_null() {
                return Err("material creation failed".into());
            }
            let attach = |geometry: *const PxGeometry| {
                PxRigidActorExt_createExclusiveShape_1(
                    raw,
                    geometry,
                    mat,
                    PxShapeFlags::SimulationShape | PxShapeFlags::SceneQueryShape,
                )
            };
            for g in d.shapes() {
                let [x, y, z] = g.half;
                let mut local = at(g.offset);
                let shape = match g.kind {
                    BOX => attach(ptr::from_ref(&PxBoxGeometry_new(x, y, z)).cast()),
                    SPHERE => attach(ptr::from_ref(&PxSphereGeometry_new(x)).cast()),
                    CAPSULE => {
                        local.q = sideways();
                        attach(ptr::from_ref(&PxCapsuleGeometry_new(x, y)).cast())
                    }
                    HULL | MESH => {
                        let params = PxCookingParams_new(PxPhysics_getTolerancesScale(physics));
                        let cb = PxPhysics_getPhysicsInsertionCallback_mut(physics);
                        let scale = PxMeshScale_new();
                        if g.kind == HULL {
                            let mut desc = PxConvexMeshDesc_new();
                            desc.points = data(g.vertices());
                            desc.flags = PxConvexFlags::ComputeConvex;
                            let mesh = phys_PxCreateConvexMesh(&params, &desc, cb, null_mut());
                            if mesh.is_null() {
                                null_mut()
                            } else {
                                let shape = attach(
                                    ptr::from_ref(&PxConvexMeshGeometry_new(
                                        mesh,
                                        &scale,
                                        PxConvexMeshGeometryFlags::empty(),
                                    ))
                                    .cast(),
                                );
                                PxConvexMesh_release_mut(mesh);
                                shape
                            }
                        } else {
                            let mut desc = PxTriangleMeshDesc_new();
                            desc.points = data(g.vertices());
                            desc.triangles = data(g.indices());
                            let mesh = phys_PxCreateTriangleMesh(&params, &desc, cb, null_mut());
                            if mesh.is_null() {
                                null_mut()
                            } else {
                                let shape = attach(
                                    ptr::from_ref(&PxTriangleMeshGeometry_new(
                                        mesh,
                                        &scale,
                                        PxMeshGeometryFlags::empty(),
                                    ))
                                    .cast(),
                                );
                                PxTriangleMesh_release_mut(mesh);
                                shape
                            }
                        }
                    }
                    _ => null_mut(),
                };
                if shape.is_null() {
                    PxBase_release_mut(mat.cast());
                    return Err("shape cooking or attachment failed".into());
                }
                PxShape_setLocalPose_mut(shape, &local);
                PxShape_setSimulationFilterData_mut(
                    shape,
                    &PxFilterData {
                        word0: d.group,
                        word1: d.mask,
                        word2: d.is_bullet,
                        word3: 0,
                    },
                );
            }
            PxBase_release_mut(mat.cast());
            if dynamic {
                let body = raw.cast();
                let rb = raw.cast();
                PxRigidBody_setLinearDamping_mut(body, 0.);
                PxRigidBody_setAngularDamping_mut(body, 0.);
                if d.body_type == KINEMATIC {
                    PxRigidBody_setRigidBodyFlag_mut(body, PxRigidBodyFlag::Kinematic, true);
                } else {
                    if self.matched {
                        PxRigidDynamic_setSolverIterationCounts_mut(rb, 8, 4);
                    }
                    if !PxRigidBodyExt_updateMassAndInertia_1(body, d.density, null(), false) {
                        return Err("mass calculation failed".into());
                    }
                    PxRigidBody_setRigidBodyFlag_mut(
                        body,
                        PxRigidBodyFlag::EnableCcd,
                        d.is_bullet != 0,
                    );
                    PxRigidDynamic_setLinearVelocity_mut(rb, &vec3(d.linear), true);
                    PxRigidDynamic_setAngularVelocity_mut(rb, &vec3(d.angular), true);
                    if d.start_asleep == 0 {
                        PxRigidDynamic_setSleepThreshold_mut(rb, 0.);
                        PxRigidDynamic_setWakeCounter_mut(rb, 10000.);
                    }
                }
            }
            if !PxScene_addActor_mut(self.scene, raw.cast(), null()) {
                return Err("actor insertion failed".into());
            }
            if d.start_asleep != 0 {
                PxRigidDynamic_putToSleep_mut(raw.cast())
            }
            Ok(actor)
        }
    }
}
impl Engine for World {
    fn step(&mut self, dt: f32) -> Result {
        let mut error = 0;
        // SAFETY: block for completion before any readback or mutation.
        unsafe {
            let steps = if self.matched { 2 } else { 1 };
            for _ in 0..steps {
                if !PxScene_simulate_mut(
                    self.scene,
                    dt / steps as f32,
                    null_mut(),
                    null_mut(),
                    0,
                    true,
                ) || !PxScene_fetchResults_mut(self.scene, true, &mut error)
                    || error != 0
                {
                    return Err("PhysX simulate/fetch failed".into());
                }
            }
        }
        Ok(())
    }
    fn command(&mut self, c: &Command) -> Result {
        let first = c.first as usize;
        match c.kind {
            // SAFETY: target commands reference the live kinematic actor.
            TARGET => unsafe {
                PxRigidDynamic_setKinematicTarget_mut(self.actor(c.first)?.cast(), &pose(c.target))
            },
            DESTROY => {
                for a in &mut self.actors[first..first + c.count as usize] {
                    *a = None
                }
            }
            APPLY_IMPULSE => {
                for slot in c.first..c.first + c.count {
                    // SAFETY: the fixture addresses live dynamic actors between steps.
                    unsafe {
                        PxRigidBody_addForce_mut(
                            self.actor(slot)?.cast(),
                            &vec3(c.impulse),
                            PxForceMode::Impulse,
                            true,
                        )
                    };
                }
            }
            CREATE => {
                for (i, d) in c.bodies().iter().enumerate() {
                    self.actors[first + i] = Some(self.add(d)?);
                }
            }
            _ => return Err("unknown tick command".into()),
        }
        Ok(())
    }
    fn read(&mut self, out: &mut [State]) -> Result {
        // SAFETY: the scene is idle. Only dynamic actors are cast to PxRigidDynamic.
        unsafe {
            if PxScene_getNbActors(
                self.scene,
                PxActorTypeFlags::RigidStatic | PxActorTypeFlags::RigidDynamic,
            ) as usize
                != out.len()
            {
                return Err("wrong actor count".into());
            }
            for (a, s) in self.actors.iter().zip(out) {
                let actor = a.as_ref().ok_or("lost actor")?;
                let raw = actor.ptr.as_ptr();
                let t = PxRigidActor_getGlobalPose(raw);
                let q = t.q;
                s.pose = Pose {
                    position: array(t.p),
                    rotation: [q.x, q.y, q.z, q.w],
                };
                s.id = (*raw).userData as usize as u32;
                if actor.dynamic {
                    let rb = raw.cast();
                    s.linear = array(PxRigidDynamic_getLinearVelocity(rb));
                    s.angular = array(PxRigidDynamic_getAngularVelocity(rb));
                    s.awake = (!PxRigidDynamic_isSleeping(rb)).into();
                }
            }
        }
        Ok(())
    }
    fn query(&mut self, b: &Batch, hits: &mut [Hit]) -> Result {
        // SAFETY: hit records are POD. The SDK writes at most scratch.len() entries into the live buffer.
        unsafe {
            let filter = PxQueryFilterData_new();
            for (q, h) in b.items().iter().zip(hits) {
                let p = at(q.origin);
                let dir = vec3(q.direction);
                let [x, y, z] = q.half;
                match b.kind {
                    RAY => {
                        let mut hit = std::mem::zeroed();
                        h.distance = if PxSceneQueryExt_raycastSingle(
                            self.scene,
                            &p.p,
                            &dir,
                            q.length,
                            PxHitFlags::empty(),
                            &mut hit,
                            &filter,
                            null_mut(),
                            null(),
                        ) {
                            hit.distance
                        } else {
                            -1.
                        }
                    }
                    SWEEP => {
                        let mut hit = std::mem::zeroed();
                        let geom = PxCapsuleGeometry_new(x, y);
                        h.distance = if PxSceneQueryExt_sweepSingle(
                            self.scene,
                            ptr::from_ref(&geom).cast(),
                            &PxTransform { q: sideways(), ..p },
                            &dir,
                            q.length,
                            PxHitFlags::empty(),
                            &mut hit,
                            &filter,
                            null_mut(),
                            null(),
                            0.,
                        ) {
                            hit.distance
                        } else {
                            -1.
                        }
                    }
                    _ => {
                        let geom = PxBoxGeometry_new(x, y, z);
                        let n = PxSceneQueryExt_overlapMultiple(
                            self.scene,
                            ptr::from_ref(&geom).cast(),
                            &p,
                            self.scratch.as_mut_ptr(),
                            self.scratch.len() as u32,
                            &filter,
                            null_mut(),
                        );
                        if n < 0 {
                            return Err("overlap buffer overflow".into());
                        }
                        h.collect(
                            self.scratch[..n as usize]
                                .iter()
                                .map(|hit| (*hit.actor).userData as usize as u32),
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
