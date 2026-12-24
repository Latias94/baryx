#include "native.h"

#include <box2d/box2d.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { b2WorldId world; b2BodyId ids[]; } Box2World;

static void destroy(void *context) {
    Box2World *box = context;
    b2DestroyWorld(box->world);
    free(box);
}

static void *create(const BenchScene *scene, const BenchBox *boxes, uint32_t threads) {
    Box2World *box = malloc(sizeof *box + scene->box_count * sizeof *box->ids);
    if (!box) return NULL;
    b2WorldDef world = b2DefaultWorldDef();
    world.gravity = (b2Vec2){ 0, BENCH_GRAVITY };
    world.enableSleep = scene->sleeping != 0;
    world.enableContinuous = false;
    world.workerCount = (int)threads;
    box->world = b2CreateWorld(&world);
    if (!b2World_IsValid(box->world)) { free(box); return NULL; }
    if (b2World_GetWorkerCount(box->world) != (int)threads) { destroy(box); return NULL; }

    b2ShapeDef shape = b2DefaultShapeDef();
    shape.density = BENCH_DENSITY;
    shape.material.friction = BENCH_FRICTION;
    shape.material.restitution = 0;
    for (uint32_t i = 0; i < scene->box_count; ++i) {
        const BenchBox *spec = &boxes[i];
        b2BodyDef def = b2DefaultBodyDef();
        def.type = (spec->flags & BENCH_FIXED) ? b2_staticBody : b2_dynamicBody;
        def.position = (b2Pos){ spec->position[0], spec->position[1] };
        def.enableSleep = (spec->flags & BENCH_COLD) != 0;
        def.isAwake = !def.enableSleep;
        def.linearDamping = def.angularDamping = 0;
        b2BodyId id = b2CreateBody(box->world, &def);
        if (!b2Body_IsValid(id)) { destroy(box); return NULL; }
        b2Polygon geometry = b2MakeBox(spec->half[0], spec->half[1]);
        if (!b2Shape_IsValid(b2CreatePolygonShape(id, &shape, &geometry))) { destroy(box); return NULL; }
        box->ids[i] = id;
    }
    for (uint32_t i = 1; i <= scene->sleeping; ++i) b2Body_SetAwake(box->ids[i], false);
    if (scene->ray_count) b2World_Step(box->world, 0, 4);
    return box;
}

static int step(void *context, float dt) {
    Box2World *box = context;
    b2World_Step(box->world, dt, 4);
    return 1;
}

static void read_states(void *context, BenchState *states, size_t count) {
    Box2World *box = context;
    for (size_t i = 0; i < count; ++i) {
        b2BodyId id = box->ids[i];
        if (!b2Body_IsValid(id)) { states[i] = (BenchState){ 0 }; continue; }
        b2Pos p = b2Body_GetPosition(id);
        b2Rot q = b2Body_GetRotation(id);
        b2Vec2 v = b2Body_GetLinearVelocity(id);
        float w = b2Body_GetAngularVelocity(id);
        states[i] = (BenchState){ { (float)p.x, (float)p.y, 0 }, { q.c, q.s, 0, 0 },
            isfinite(v.x) && isfinite(v.y) && isfinite(w), b2Body_IsAwake(id) };
    }
}

static int cast(void *context, const BenchRay *rays, float *distances, size_t count) {
    Box2World *box = context;
    b2QueryFilter filter = b2DefaultQueryFilter();
    for (size_t i = 0; i < count; ++i) {
        const BenchRay *r = &rays[i];
        b2Pos origin = { r->origin[0], r->origin[1] };
        b2Vec2 travel = { r->direction[0] * r->length, r->direction[1] * r->length };
        b2RayResult result = b2World_CastRayClosest(box->world, origin, travel, filter);
        distances[i] = result.hit ? result.fraction * r->length : -1;
    }
    return 1;
}

int main(int argc, char **argv) {
    b2Version v = b2GetVersion();
    char label[80];
    snprintf(label, sizeof label, "Box2D %d.%d.%d (%s)", v.major, v.minor, v.revision, BENCH_BUILD_CONFIG);
    const NativeEngine engine = { label, 2, create, destroy, { step, read_states, cast } };
    return native_main(argc, argv, &engine);
}
