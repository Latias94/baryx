#include "native.h"

#include <box3d/box3d.h>
#include <box3d/collision.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { b3WorldId world; b3BodyId ids[]; } Box3World;

static void destroy(void *context) {
    Box3World *box = context;
    b3DestroyWorld(box->world);
    free(box);
}

static void *create(const BenchScene *scene, const BenchBox *boxes, uint32_t threads) {
    Box3World *box = malloc(sizeof *box + scene->box_count * sizeof *box->ids);
    if (!box) return NULL;
    b3WorldDef world = b3DefaultWorldDef();
    world.gravity = (b3Vec3){ 0, BENCH_GRAVITY, 0 };
    world.enableSleep = scene->sleeping != 0;
    world.enableContinuous = false;
    world.workerCount = threads;
    box->world = b3CreateWorld(&world);
    if (!b3World_IsValid(box->world)) { free(box); return NULL; }
    if (b3World_GetWorkerCount(box->world) != (int)threads) { destroy(box); return NULL; }

    b3ShapeDef shape = b3DefaultShapeDef();
    shape.density = BENCH_DENSITY;
    shape.baseMaterial.friction = BENCH_FRICTION;
    shape.baseMaterial.restitution = 0;
    for (uint32_t i = 0; i < scene->box_count; ++i) {
        const BenchBox *spec = &boxes[i];
        b3BodyDef def = b3DefaultBodyDef();
        def.type = (spec->flags & BENCH_FIXED) ? b3_staticBody : b3_dynamicBody;
        def.position = (b3Pos){ spec->position[0], spec->position[1], spec->position[2] };
        def.enableSleep = (spec->flags & BENCH_COLD) != 0;
        def.isAwake = !def.enableSleep;
        def.linearDamping = def.angularDamping = 0;
        b3BodyId id = b3CreateBody(box->world, &def);
        if (!b3Body_IsValid(id)) { destroy(box); return NULL; }
        b3BoxHull geometry = b3MakeBoxHull(spec->half[0], spec->half[1], spec->half[2]);
        if (!b3Shape_IsValid(b3CreateHullShape(id, &shape, &geometry.base))) { destroy(box); return NULL; }
        box->ids[i] = id;
    }
    for (uint32_t i = 1; i <= scene->sleeping; ++i) b3Body_SetAwake(box->ids[i], false);
    if (scene->ray_count) b3World_Step(box->world, 0, 4);
    return box;
}

static int step(void *context, float dt) {
    Box3World *box = context;
    b3World_Step(box->world, dt, 4);
    return 1;
}

static void read_states(void *context, BenchState *states, size_t count) {
    Box3World *box = context;
    for (size_t i = 0; i < count; ++i) {
        b3BodyId id = box->ids[i];
        if (!b3Body_IsValid(id)) { states[i] = (BenchState){ 0 }; continue; }
        b3Pos p = b3Body_GetPosition(id);
        b3Quat q = b3Body_GetRotation(id);
        b3Vec3 v = b3Body_GetLinearVelocity(id);
        b3Vec3 w = b3Body_GetAngularVelocity(id);
        states[i] = (BenchState){ { (float)p.x, (float)p.y, (float)p.z }, { q.v.x, q.v.y, q.v.z, q.s },
            isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(w.x) && isfinite(w.y) && isfinite(w.z),
            b3Body_IsAwake(id) };
    }
}

static int cast(void *context, const BenchRay *rays, float *distances, size_t count) {
    Box3World *box = context;
    b3QueryFilter filter = b3DefaultQueryFilter();
    for (size_t i = 0; i < count; ++i) {
        const BenchRay *r = &rays[i];
        b3Pos origin = { r->origin[0], r->origin[1], r->origin[2] };
        b3Vec3 travel = { r->direction[0] * r->length, r->direction[1] * r->length, r->direction[2] * r->length };
        b3RayResult result = b3World_CastRayClosest(box->world, origin, travel, filter);
        distances[i] = result.hit ? result.fraction * r->length : -1;
    }
    return 1;
}

int main(int argc, char **argv) {
    b3Version v = b3GetVersion();
    char label[80];
    snprintf(label, sizeof label, "Box3D %d.%d.%d (%s)", v.major, v.minor, v.revision, BENCH_BUILD_CONFIG);
    const NativeEngine engine = { label, 3, create, destroy, { step, read_states, cast } };
    return native_main(argc, argv, &engine);
}
