#include "native.h"

#include <Jolt/Jolt.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#include <cstdio>
#include <memory>
#include <vector>

namespace {
using namespace JPH;

constexpr ObjectLayer fixed = 0, dynamic = 1;

class Layers final : public BroadPhaseLayerInterface {
public:
    uint GetNumBroadPhaseLayers() const override { return 2; }
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer layer) const override {
        return BroadPhaseLayer(static_cast<uint8>(layer));
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char *GetBroadPhaseLayerName(BroadPhaseLayer layer) const override {
        return layer.GetValue() == fixed ? "Fixed" : "Dynamic";
    }
#endif
};

class ObjectVsBroadPhase final : public ObjectVsBroadPhaseLayerFilter {
    bool ShouldCollide(ObjectLayer a, BroadPhaseLayer b) const override {
        return a == dynamic || b.GetValue() == dynamic;
    }
};

class ObjectPairs final : public ObjectLayerPairFilter {
    bool ShouldCollide(ObjectLayer a, ObjectLayer b) const override {
        return a == dynamic || b == dynamic;
    }
};

struct World {
    Layers layers;
    ObjectVsBroadPhase broad;
    ObjectPairs pairs;
    TempAllocatorImpl temp{128 * 1024 * 1024};
    std::unique_ptr<JobSystem> jobs;
    PhysicsSystem physics;
    std::vector<BodyID> ids;
};

void *create(const BenchScene *scene, const BenchBox *boxes, uint32_t threads) {
    auto world = std::make_unique<World>();
    if (threads == 1) world->jobs = std::make_unique<JobSystemSingleThreaded>(cMaxPhysicsJobs);
    else world->jobs = std::make_unique<JobSystemThreadPool>(cMaxPhysicsJobs, cMaxPhysicsBarriers, int(threads) - 1);
    world->physics.Init(scene->box_count, 0, 200000, 100000, world->layers, world->broad, world->pairs);
    world->physics.SetGravity(Vec3(0, BENCH_GRAVITY, 0));
    world->ids.reserve(scene->box_count);
    auto &bodies = world->physics.GetBodyInterface();
    RefConst<Shape> unit = new BoxShape(Vec3::sReplicate(0.5f), 0);
    for (uint32_t i = 0; i < scene->box_count; ++i) {
        const auto &box = boxes[i];
        const auto &p = box.position;
        const auto &h = box.half;
        RefConst<Shape> shape = unit;
        if (h[0] != 0.5f || h[1] != 0.5f || h[2] != 0.5f) shape = new BoxShape(Vec3(h[0], h[1], h[2]), 0);
        const bool is_fixed = (box.flags & BENCH_FIXED) != 0;
        const bool cold = (box.flags & BENCH_COLD) != 0;
        BodyCreationSettings settings(shape, RVec3(p[0], p[1], p[2]), Quat::sIdentity(),
            is_fixed ? EMotionType::Static : EMotionType::Dynamic, is_fixed ? fixed : dynamic);
        settings.mAllowSleeping = cold;
        settings.mLinearDamping = settings.mAngularDamping = 0;
        settings.mFriction = BENCH_FRICTION;
        settings.mRestitution = 0;
        settings.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
        settings.mMassPropertiesOverride.mMass = BENCH_DENSITY;
        BodyID id = bodies.CreateAndAddBody(settings, is_fixed || cold ? EActivation::DontActivate : EActivation::Activate);
        if (id.IsInvalid()) return nullptr;
        world->ids.push_back(id);
    }
    world->physics.OptimizeBroadPhase();
    return world.release();
}

void destroy(void *context) { delete static_cast<World *>(context); }

int step(void *context, float dt) {
    auto &w = *static_cast<World *>(context);
    return w.physics.Update(dt, 1, &w.temp, w.jobs.get()) == EPhysicsUpdateError::None;
}

void read_states(void *context, BenchState *states, size_t count) {
    const auto &w = *static_cast<World *>(context);
    const auto &bodies = w.physics.GetBodyInterfaceNoLock();
    for (size_t i = 0; i < count; ++i) {
        BodyID id = w.ids[i];
        RVec3 p;
        Quat q;
        Vec3 v, omega;
        bodies.GetPositionAndRotation(id, p, q);
        bodies.GetLinearAndAngularVelocity(id, v, omega);
        states[i] = BenchState{ { float(p.GetX()), float(p.GetY()), float(p.GetZ()) },
            { q.GetX(), q.GetY(), q.GetZ(), q.GetW() }, uint32_t(v.IsNaN() == false && omega.IsNaN() == false
                && v.Abs().ReduceMax() <= FLT_MAX && omega.Abs().ReduceMax() <= FLT_MAX), uint32_t(bodies.IsActive(id)) };
    }
}

int cast(void *context, const BenchRay *rays, float *distances, size_t count) {
    const auto &w = *static_cast<World *>(context);
    const auto &query = w.physics.GetNarrowPhaseQuery();
    for (size_t i = 0; i < count; ++i) {
        const BenchRay &r = rays[i];
        RRayCast ray(RVec3(r.origin[0], r.origin[1], r.origin[2]), Vec3(r.direction[0], r.direction[1], r.direction[2]) * r.length);
        RayCastResult hit;
        distances[i] = query.CastRay(ray, hit) ? hit.mFraction * r.length : -1;
    }
    return 1;
}
} // namespace

int main(int argc, char **argv) {
    JPH::RegisterDefaultAllocator();
    JPH::Factory::sInstance = new JPH::Factory;
    JPH::RegisterTypes();
#ifdef JPH_CROSS_PLATFORM_DETERMINISTIC
    const char *mode = "CROSS_PLATFORM_DETERMINISTIC=ON";
#else
    const char *mode = "CROSS_PLATFORM_DETERMINISTIC=OFF";
#endif
    char label[104];
    std::snprintf(label, sizeof label, "Jolt %d.%d.%d (%s, %s)",
        JPH_VERSION_MAJOR, JPH_VERSION_MINOR, JPH_VERSION_PATCH, BENCH_BUILD_CONFIG, mode);
    const NativeEngine engine{label, 3, create, destroy, {step, read_states, cast}};
    int status = native_main(argc, argv, &engine);
    JPH::UnregisterTypes();
    delete JPH::Factory::sInstance;
    JPH::Factory::sInstance = nullptr;
    return status;
}
