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
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>
#include <cstdio>
#include <memory>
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
        return new BoxShape(vec(h), 0);
    case ::Sphere:
        return new SphereShape(h[0]);
    case Capsule:
        return new CapsuleShape(h[1], h[0]);
    case ConvexHull: {
        Array<Vec3> vertices;
        for (unsigned i = 0; i < g.vertex_count; i++)
            vertices.push_back(vec(g.vertices[i]));
        return cook(ConvexHullShapeSettings(vertices, 0));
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
    auto w = std::make_unique<World>();
    if (threads == 1)
        w->jobs = std::make_unique<JobSystemSingleThreaded>(cMaxPhysicsJobs);
    else
        w->jobs =
            std::make_unique<JobSystemThreadPool>(cMaxPhysicsJobs, cMaxPhysicsBarriers, int(threads) - 1);
    w->physics.Init(f->body_count + 64, 0, 200000, 100000, w->layers, w->broad, w->pairs);
    w->physics.SetGravity(Vec3(0, f->gravity, 0));
    w->ids.resize(f->body_count);
    for (unsigned i = 0; i < f->body_count; i++)
        if (!w->add(i, f->bodies[i])) {
            std::snprintf(reason, REASON_SIZE, "Jolt shape or body rejected at slot %u", i);
            return nullptr;
        }
    const auto &lock = w->physics.GetBodyLockInterfaceNoLock();
    for (unsigned i = 0; i < f->joint_count; i++) {
        const auto &j = f->joints[i];
        PointConstraintSettings c;
        c.mSpace = EConstraintSpace::LocalToBodyCOM;
        c.mPoint1 = RVec3(vec(j.anchor_a));
        c.mPoint2 = RVec3(vec(j.anchor_b));
        w->physics.AddConstraint(c.Create(*lock.TryGetBody(w->ids[j.a]), *lock.TryGetBody(w->ids[j.b])));
    }
    w->physics.OptimizeBroadPhase();
    return w.release();
}
void destroy(void *p) {
    delete static_cast<World *>(p);
}
int step(void *p, float dt) {
    auto &w = *static_cast<World *>(p);
    return w.physics.Update(dt, 1, &w.temp, w.jobs.get()) == EPhysicsUpdateError::None;
}
int command(void *p, const TickCommand *c) {
    auto &w = *static_cast<World *>(p);
    auto &b = w.physics.GetBodyInterface();
    if (c->kind == KinematicTarget) {
        b.MoveKinematic(w.ids[c->first], RVec3(vec(c->target.position)), rot(c->target.rotation), 1.f / 60);
        return 1;
    }
    for (unsigned i = 0; i < c->count; i++) {
        unsigned slot = c->first + i;
        if (c->kind == DestroyBatch) {
            b.RemoveBody(w.ids[slot]);
            b.DestroyBody(w.ids[slot]);
        } else if (!w.add(slot, c->bodies[i]))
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
} // namespace
int main(int argc, char **argv) {
    JPH::RegisterDefaultAllocator();
    JPH::Factory::sInstance = new JPH::Factory;
    JPH::RegisterTypes();
    const Adapter engine{"jolt", 3, create, destroy, command, step, read_states, query};
    int result = benchmark_main(argc, argv, &engine, 1);
    JPH::UnregisterTypes();
    delete JPH::Factory::sInstance;
    JPH::Factory::sInstance = nullptr;
    return result;
}
