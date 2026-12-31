#include "protocol.h"
#include <Jolt/Jolt.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <algorithm>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace JPH;
// Pack the fixture's two membership and two mask bits into the object layer.
class Layers final : public BroadPhaseLayerInterface {
  public:
    uint GetNumBroadPhaseLayers() const override {
        return 2;
    }
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer layer) const override {
        return BroadPhaseLayer((layer & 2) ? 1 : 0);
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char *GetBroadPhaseLayerName(BroadPhaseLayer layer) const override {
        return layer.GetValue() ? "Moving" : "Fixed";
    }
#endif
};
class Broad final : public ObjectVsBroadPhaseLayerFilter {
    bool ShouldCollide(ObjectLayer a, BroadPhaseLayer b) const override {
        return (a & (4 << b.GetValue())) != 0;
    }
};
class Pairs final : public ObjectLayerPairFilter {
    bool ShouldCollide(ObjectLayer a, ObjectLayer b) const override {
        return (a & (b >> 2)) && (b & (a >> 2));
    }
};
Vec3 vec(const float *v) {
    return Vec3(v[0], v[1], v[2]);
}
Quat rot(const float *q) {
    return Quat(q[0], q[1], q[2], q[3]);
}
RefConst<Shape> cook(const ShapeSettings &settings) {
    auto r = settings.Create();
    if (r.HasError())
        return nullptr;
    return r.Get();
}
RefConst<Shape> primitive(const ShapeDesc &g) {
    const auto h = g.half;
    switch (g.kind) {
    case Box:
        return new BoxShape(vec(h), std::min(cDefaultConvexRadius, .25f * vec(h).ReduceMin()));
    case ::Sphere:
        return new SphereShape(h[0]);
    case Capsule:
        return new CapsuleShape(h[1], h[0]);
    case ConvexHull: {
        Array<Vec3> vertices;
        Vec3 lo = vec(g.vertices[0]), hi = lo;
        for (unsigned i = 0; i < g.vertex_count; i++) {
            Vec3 v = vec(g.vertices[i]);
            vertices.push_back(v);
            lo = Vec3::sMin(lo, v);
            hi = Vec3::sMax(hi, v);
        }
        float radius = std::min(cDefaultConvexRadius, .25f * (hi - lo).ReduceMin());
        return cook(ConvexHullShapeSettings(vertices, radius));
    }
    case TriMesh: {
        VertexList vertices;
        IndexedTriangleList triangles;
        for (unsigned i = 0; i < g.vertex_count; i++) {
            auto v = g.vertices[i];
            vertices.emplace_back(v[0], v[1], v[2]);
        }
        for (unsigned i = 0; i < g.triangle_count; i++) {
            auto t = g.indices[i];
            triangles.emplace_back(t[0], t[1], t[2]);
        }
        return cook(MeshShapeSettings(std::move(vertices), std::move(triangles)));
    }
    default:
        return nullptr;
    }
}
RefConst<Shape> geometry(const BodyDesc &d) {
    if (d.kind != Compound)
        return primitive(*d.shapes);
    StaticCompoundShapeSettings settings;
    for (unsigned i = 0; i < d.shape_count; i++) {
        auto &g = d.shapes[i];
        auto shape = primitive(g);
        if (!shape)
            return nullptr;
        settings.AddShape(vec(g.offset), Quat::sIdentity(), shape.GetPtr());
    }
    return cook(settings);
}
struct World {
    int collision_steps = 1;
    Ref<GroupFilterTable> exclusions;
    Layers layers;
    Broad broad;
    Pairs pairs;
    TempAllocatorImpl temp{128 * 1024 * 1024};
    std::unique_ptr<JobSystem> jobs;
    PhysicsSystem physics;
    std::vector<BodyID> ids;
    bool add(unsigned slot, const BodyDesc &d) {
        auto shape = geometry(d);
        if (!shape)
            return false;
        auto motion = d.body_type == Static    ? EMotionType::Static
                      : d.body_type == Dynamic ? EMotionType::Dynamic
                                               : EMotionType::Kinematic;
        BodyCreationSettings b(shape, RVec3(vec(d.pose.position)), rot(d.pose.rotation), motion,
                               ObjectLayer(d.collision_group | (d.collision_mask << 2)));
        if (exclusions)
            b.mCollisionGroup = CollisionGroup(exclusions, 0, slot);
        b.mUserData = d.id;
        b.mAllowSleeping = d.start_asleep != 0;
        b.mLinearDamping = b.mAngularDamping = 0;
        b.mFriction = d.friction;
        b.mRestitution = d.restitution;
        b.mLinearVelocity = vec(d.linear);
        b.mAngularVelocity = vec(d.angular);
        if (d.is_bullet)
            b.mMotionQuality = EMotionQuality::LinearCast;
        if (d.body_type == Dynamic) {
            b.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
            b.mMassPropertiesOverride.mMass = d.mass;
        }
        ids[slot] = physics.GetBodyInterface().CreateAndAddBody(
            b, d.body_type == Static || d.start_asleep ? EActivation::DontActivate : EActivation::Activate);
        return !ids[slot].IsInvalid();
    }
};
void *create(const Fixture *f, uint32_t threads, char *reason) {
    if (f->joint_model != JointModelRigidConstraints) {
        snprintf(reason, REASON_SIZE, "missing: reduced-coordinate articulation adapter");
        return NULL;
    }
    auto w = std::make_unique<World>();
    if (threads == 1)
        w->jobs = std::make_unique<JobSystemSingleThreaded>(cMaxPhysicsJobs);
    else
        w->jobs =
            std::make_unique<JobSystemThreadPool>(cMaxPhysicsJobs, cMaxPhysicsBarriers, int(threads) - 1);
    w->physics.Init(f->body_count + 64, 0, 200000, 100000, w->layers, w->broad, w->pairs);
    w->physics.SetGravity(Vec3(0, f->gravity, 0));
    w->collision_steps = f->preset == PresetMatched ? 4 : 1;
    // Skip the exclusion table for joint grids whose layer masks already disable contacts.
    for (unsigned i = 0; i < f->joint_count; i++) {
        const auto &j = f->joints[i];
        if (!j.collide_connected && (f->bodies[j.a].collision_mask & f->bodies[j.b].collision_group)) {
            if (!w->exclusions)
                w->exclusions = new GroupFilterTable(f->body_count);
            w->exclusions->DisableCollision(j.a, j.b);
        }
    }
    w->ids.resize(f->body_count);
    for (unsigned i = 0; i < f->body_count; i++)
        if (!w->add(i, f->bodies[i])) {
            std::snprintf(reason, REASON_SIZE, "Jolt shape or body rejected at slot %u", i);
            return nullptr;
        }
    const auto &lock = w->physics.GetBodyLockInterfaceNoLock();
    for (unsigned i = 0; i < f->joint_count; i++) {
        const auto &j = f->joints[i];
        Body &a = *lock.TryGetBody(w->ids[j.a]), &b = *lock.TryGetBody(w->ids[j.b]);
        if (j.kind == Revolute) {
            HingeConstraintSettings h;
            h.mSpace = EConstraintSpace::LocalToBodyCOM;
            h.mPoint1 = RVec3(vec(j.anchor_a));
            h.mPoint2 = RVec3(vec(j.anchor_b));
            h.mHingeAxis1 = h.mHingeAxis2 = vec(j.axis);
            h.mNormalAxis1 = h.mNormalAxis2 = h.mHingeAxis1.GetNormalizedPerpendicular();
            if (j.enable_limit) {
                h.mLimitsMin = j.lower_limit;
                h.mLimitsMax = j.upper_limit;
            }
            w->physics.AddConstraint(h.Create(a, b));
            continue;
        }
        PointConstraintSettings c;
        c.mSpace = EConstraintSpace::LocalToBodyCOM;
        c.mPoint1 = RVec3(vec(j.anchor_a));
        c.mPoint2 = RVec3(vec(j.anchor_b));
        w->physics.AddConstraint(c.Create(a, b));
    }
    w->physics.OptimizeBroadPhase();
    return w.release();
}
void destroy(void *p) {
    delete static_cast<World *>(p);
}
int step(void *p, float dt) {
    auto &w = *static_cast<World *>(p);
    return w.physics.Update(dt, w.collision_steps, &w.temp, w.jobs.get()) == EPhysicsUpdateError::None;
}
int command(void *p, const TickCommand *c) {
    auto &w = *static_cast<World *>(p);
    auto &b = w.physics.GetBodyInterface();
    if (c->kind == KinematicTarget) {
        b.MoveKinematic(w.ids[c->first], RVec3(vec(c->target.position)), rot(c->target.rotation), 1.f / 60);
        return 1;
    }
    switch (c->kind) {
    case DestroyBatch:
        for (unsigned i = 0; i < c->count; i++) {
            b.RemoveBody(w.ids[c->first + i]);
            b.DestroyBody(w.ids[c->first + i]);
        }
        break;
    case CreateBatch:
        for (unsigned i = 0; i < c->count; i++)
            if (!w.add(c->first + i, c->bodies[i]))
                return 0;
        break;
    case ApplyImpulseBatch:
        for (unsigned i = 0; i < c->count; i++)
            b.AddImpulse(w.ids[c->first + i], vec(c->impulse));
        break;
    default:
        return 0;
    }
    return 1;
}
int read_states(void *context, State *out, uint32_t n) {
    const auto &w = *static_cast<World *>(context);
    const auto &b = w.physics.GetBodyInterfaceNoLock();
    if (w.physics.GetNumBodies() != n)
        return 0;
    for (unsigned i = 0; i < n; i++) {
        auto id = w.ids[i];
        RVec3 p;
        Quat q;
        Vec3 v, a;
        b.GetPositionAndRotation(id, p, q);
        b.GetLinearAndAngularVelocity(id, v, a);
        out[i] = State{
            {{float(p.GetX()), float(p.GetY()), float(p.GetZ())}, {q.GetX(), q.GetY(), q.GetZ(), q.GetW()}},
            {v.GetX(), v.GetY(), v.GetZ()},
            {a.GetX(), a.GetY(), a.GetZ()},
            uint32_t(b.GetUserData(id)),
            uint32_t(b.IsActive(id))};
    }
    return 1;
}
class Collect final : public CollideShapeCollector {
    const BodyInterface &b;
    ::Hit &out;

  public:
    Collect(const BodyInterface &bodies, ::Hit &h) : b(bodies), out(h) {
        out.count = 0;
    }
    void AddHit(const CollideShapeResult &r) override {
        if (out.count < out.capacity)
            out.ids[out.count] = uint32_t(b.GetUserData(r.mBodyID2));
        out.count++;
    }
};
int query(void *context, const QueryBatch *batch, ::Hit *hits) {
    auto &w = *static_cast<World *>(context);
    const auto &pipeline = w.physics.GetNarrowPhaseQuery();
    for (unsigned i = 0; i < batch->count; i++) {
        auto &q = batch->items[i];
        auto &h = hits[i];
        RVec3 p(vec(q.origin));
        Vec3 delta = vec(q.direction) * q.length;
        if (batch->kind == Raycast) {
            RayCastResult r;
            h.distance = pipeline.CastRay(RRayCast(p, delta), r) ? r.mFraction * q.length : -1;
        } else if (batch->kind == CapsuleSweep) {
            CapsuleShape cap(q.half[1], q.half[0]);
            cap.SetEmbedded();
            ClosestHitCollisionCollector<CastShapeCollector> collector;
            pipeline.CastShape(RShapeCast(&cap, Vec3::sOne(), RMat44::sTranslation(p), delta),
                               ShapeCastSettings(), RVec3::sZero(), collector);
            h.distance = collector.HadHit() ? collector.mHit.mFraction * q.length : -1;
        } else {
            BoxShape box(vec(q.half), 0);
            box.SetEmbedded();
            Collect collector(w.physics.GetBodyInterfaceNoLock(), h);
            pipeline.CollideShape(&box, Vec3::sOne(), RMat44::sTranslation(p), CollideShapeSettings(),
                                  RVec3::sZero(), collector);
        }
    }
    return 1;
}
int diff_worker() {
    std::string tag;
    unsigned ticks = 0, enable_sleeping = 0, body_count = 0, query_count = 0;
    float gx = 0, gy = -9.81f, gz = 0;
    if (!(std::cin >> tag >> ticks >> enable_sleeping >> gx >> gy >> gz >> body_count >> query_count) ||
        tag != "SCENE3D") {
        std::fprintf(stderr, "jolt diff-worker: bad header\n");
        return 2;
    }
    World w;
    w.jobs = std::make_unique<JobSystemSingleThreaded>(cMaxPhysicsJobs);
    w.physics.Init(body_count + 64, 0, 200000, 100000, w.layers, w.broad, w.pairs);
    w.physics.SetGravity(Vec3(gx, gy, gz));
    w.ids.resize(body_count);
    std::vector<float> masses(body_count, 0.0f);
    std::vector<float> radii(body_count, 0.5f);
    std::vector<bool> statics(body_count, true);
    for (unsigned i = 0; i < body_count; i++) {
        unsigned id = 0, is_static = 0, allow_sleep = 0;
        float px, py, pz, rx, ry, rz, rw, vx, vy, vz, wx, wy, wz, mass, friction, restitution;
        std::string kind;
        if (!(std::cin >> tag >> id >> is_static >> allow_sleep >> px >> py >> pz >> rx >> ry >> rz >> rw >>
              vx >> vy >> vz >> wx >> wy >> wz >> mass >> friction >> restitution >> kind) ||
            tag != "BODY") {
            std::fprintf(stderr, "jolt diff-worker: bad BODY %u\n", i);
            return 2;
        }
        RefConst<Shape> shape;
        float bound_r = 0.5f;
        if (kind == "BOX") {
            float hx, hy, hz;
            std::cin >> hx >> hy >> hz;
            shape = new BoxShape(Vec3(hx, hy, hz), 0.0f);
            bound_r = std::sqrt(hx * hx + hy * hy + hz * hz);
        } else if (kind == "SPHERE") {
            float r;
            std::cin >> r;
            shape = new SphereShape(r);
            bound_r = r;
        } else if (kind == "CAPSULE") {
            float hh, r;
            std::cin >> hh >> r;
            shape = new CapsuleShape(hh, r);
            bound_r = hh + r;
        } else if (kind == "CYLINDER") {
            float hh, r;
            std::cin >> hh >> r;
            shape = new CylinderShape(hh, r, 0.0f);
            bound_r = std::sqrt(hh * hh + r * r);
        } else if (kind == "HULL") {
            unsigned nv = 0;
            std::cin >> nv;
            Array<Vec3> verts;
            bound_r = 0.0f;
            for (unsigned k = 0; k < nv; k++) {
                float x, y, z;
                std::cin >> x >> y >> z;
                verts.push_back(Vec3(x, y, z));
                float r = std::sqrt(x * x + y * y + z * z);
                if (r > bound_r)
                    bound_r = r;
            }
            shape = cook(ConvexHullShapeSettings(verts, 0.0f));
        } else if (kind == "MESH") {
            unsigned nv = 0, nt = 0;
            std::cin >> nv >> nt;
            VertexList verts;
            IndexedTriangleList tris;
            for (unsigned k = 0; k < nv; k++) {
                float x, y, z;
                std::cin >> x >> y >> z;
                verts.emplace_back(x, y, z);
            }
            for (unsigned k = 0; k < nt; k++) {
                uint32_t a, b, c;
                std::cin >> a >> b >> c;
                tris.emplace_back(a, b, c);
            }
            shape = cook(MeshShapeSettings(std::move(verts), std::move(tris)));
        }
        if (!shape) {
            std::fprintf(stderr, "jolt diff-worker: shape creation failed at body %u (%s)\n", i,
                         kind.c_str());
            return 3;
        }
        EMotionType motion = is_static ? EMotionType::Static : EMotionType::Dynamic;
        ObjectLayer layer = is_static ? ObjectLayer(1 | (2 << 2)) : ObjectLayer(2 | (3 << 2));
        BodyCreationSettings b(shape, RVec3(px, py, pz), Quat(rx, ry, rz, rw), motion, layer);
        b.mUserData = id;
        b.mAllowSleeping = (enable_sleeping != 0) && (allow_sleep != 0);
        b.mLinearDamping = 0.0f;
        b.mAngularDamping = 0.0f;
        b.mFriction = friction;
        b.mRestitution = restitution;
        b.mLinearVelocity = Vec3(vx, vy, vz);
        b.mAngularVelocity = Vec3(wx, wy, wz);
        if (!is_static) {
            b.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
            b.mMassPropertiesOverride.mMass = mass;
        }
        w.ids[i] = w.physics.GetBodyInterface().CreateAndAddBody(b, is_static ? EActivation::DontActivate
                                                                              : EActivation::Activate);
        if (w.ids[i].IsInvalid()) {
            std::fprintf(stderr, "jolt diff-worker: CreateAndAddBody failed at %u\n", i);
            return 3;
        }
        masses[i] = mass;
        radii[i] = bound_r;
        statics[i] = is_static != 0;
    }
    w.physics.OptimizeBroadPhase();
    float max_ke = 0.0f;
    for (unsigned t = 0; t < ticks; t++) {
        if (w.physics.Update(1.0f / 60.0f, 1, &w.temp, w.jobs.get()) != EPhysicsUpdateError::None) {
            std::fprintf(stderr, "jolt diff-worker: Update failed at tick %u\n", t);
            return 4;
        }
        const auto &bi = w.physics.GetBodyInterfaceNoLock();
        float step_ke = 0.0f;
        for (unsigned i = 0; i < body_count; i++) {
            if (statics[i])
                continue;
            Vec3 v, a;
            bi.GetLinearAndAngularVelocity(w.ids[i], v, a);
            float i_approx = 0.4f * masses[i] * radii[i] * radii[i];
            step_ke += 0.5f * masses[i] * v.LengthSq() + 0.5f * i_approx * a.LengthSq();
        }
        if (step_ke > max_ke)
            max_ke = step_ke;
    }
    std::printf("MAXKE %.9g\n", max_ke);
    const auto &bi = w.physics.GetBodyInterfaceNoLock();
    for (unsigned i = 0; i < body_count; i++) {
        RVec3 p;
        Quat q;
        Vec3 v, a;
        bi.GetPositionAndRotation(w.ids[i], p, q);
        bi.GetLinearAndAngularVelocity(w.ids[i], v, a);
        std::printf("STATE %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %u\n",
                    uint32_t(bi.GetUserData(w.ids[i])), float(p.GetX()), float(p.GetY()), float(p.GetZ()),
                    q.GetX(), q.GetY(), q.GetZ(), q.GetW(), v.GetX(), v.GetY(), v.GetZ(), a.GetX(), a.GetY(),
                    a.GetZ(), uint32_t(bi.IsActive(w.ids[i])));
    }
    const auto &pipeline = w.physics.GetNarrowPhaseQuery();
    for (unsigned i = 0; i < query_count; i++) {
        std::string qkind;
        float ox, oy, oz, dx, dy, dz, max_t;
        if (!(std::cin >> qkind >> ox >> oy >> oz >> dx >> dy >> dz >> max_t)) {
            std::fprintf(stderr, "jolt diff-worker: bad query %u\n", i);
            return 2;
        }
        RVec3 origin(ox, oy, oz);
        Vec3 delta(dx * max_t, dy * max_t, dz * max_t);
        float dist = -1.0f;
        if (qkind == "RAY") {
            RayCastResult r;
            if (pipeline.CastRay(RRayCast(origin, delta), r))
                dist = r.mFraction * max_t;
        } else if (qkind == "CSWEEP") {
            float hh, r;
            std::cin >> hh >> r;
            CapsuleShape cap(hh, r);
            cap.SetEmbedded();
            ClosestHitCollisionCollector<CastShapeCollector> collector;
            pipeline.CastShape(RShapeCast(&cap, Vec3::sOne(), RMat44::sTranslation(origin), delta),
                               ShapeCastSettings(), RVec3::sZero(), collector);
            if (collector.HadHit())
                dist = collector.mHit.mFraction * max_t;
        }
        std::printf("HIT %.9g\n", dist);
    }
    return 0;
}
} // namespace
int main(int argc, char **argv) {
    JPH::RegisterDefaultAllocator();
    JPH::Factory::sInstance = new JPH::Factory;
    JPH::RegisterTypes();
    int result = 0;
    if (argc >= 2 && std::strcmp(argv[1], "--diff-worker") == 0) {
        result = diff_worker();
    } else {
#ifdef JPH_CROSS_PLATFORM_DETERMINISTIC
        std::fprintf(stderr, "Jolt CROSS_PLATFORM_DETERMINISTIC=ON\n");
#else
        std::fprintf(stderr, "Jolt CROSS_PLATFORM_DETERMINISTIC=OFF\n");
#endif
        const Adapter engine{"jolt", 3, create, destroy, command, step, read_states, query};
        result = benchmark_main(argc, argv, &engine, 1);
    }
    JPH::UnregisterTypes();
    delete JPH::Factory::sInstance;
    JPH::Factory::sInstance = nullptr;
    return result;
}
