/* Box2D and Box3D share the body, task, joint and query callback model. */
#include <stdio.h>
#include <stdlib.h>
typedef struct {
    API(WorldId) world;
    unsigned joints;
    int substeps;
    MeshStorage mesh;
    API(BodyId) ids[];
} World;
static void destroy(void *p) {
    World *w = p;
    API(DestroyWorld)(w->world);
    release_mesh(w->mesh);
    free(w);
}
static API(Pos) position(const float *v) {
#if DIM == 3
    return (b3Pos){v[0], v[1], v[2]};
#else
    return (b2Pos){v[0], v[1]};
#endif
}
static int add(World *w, unsigned slot, const BodyDesc *d) {
    API(BodyDef) b = API(DefaultBodyDef)();
    b.type = d->body_type == Static      ? API(_staticBody)
             : d->body_type == Kinematic ? API(_kinematicBody)
                                         : API(_dynamicBody);
    b.position = position(d->pose.position);
    b.rotation = rotation(d->pose.rotation);
    b.linearVelocity = vec(d->linear);
#if DIM == 3
    b.angularVelocity = vec(d->angular);
#else
    b.angularVelocity = d->angular[2];
#endif
    b.userData = (void *)(uintptr_t)d->id;
    b.enableSleep = d->start_asleep != 0;
    b.isAwake = !b.enableSleep;
    b.isBullet = d->is_bullet != 0;
    b.linearDamping = b.angularDamping = 0;
    API(BodyId) id = API(CreateBody)(w->world, &b);
    if (!API(Body_IsValid)(id))
        return 0;
    API(ShapeDef) g = API(DefaultShapeDef)();
    g.userData = b.userData;
    g.density = d->density;
    g.MATERIAL.friction = d->friction;
    g.MATERIAL.restitution = d->restitution;
    g.filter.categoryBits = d->collision_group;
    g.filter.maskBits = d->collision_mask;
    for (unsigned i = 0; i < d->shape_count; i++)
        if (!API(Shape_IsValid)(primitive(id, &g, d->shapes + i, &w->mesh)))
            return 0;
    w->ids[slot] = id;
    return 1;
}
static void *create(const Fixture *f, uint32_t threads, char *reason) {
    if (f->joint_model != JointModelRigidConstraints) {
        snprintf(reason, REASON_SIZE, "missing: reduced-coordinate articulation adapter");
        return NULL;
    }
    World *w = malloc(sizeof *w + f->body_count * sizeof *w->ids);
    if (!w)
        return NULL;
    API(WorldDef) def = API(DefaultWorldDef)();
    def.gravity = (Vector){0};
    def.gravity.y = f->gravity;
    def.workerCount = (int)threads;
    def.enableSleep = f->sleeping != 0;
    def.enableContinuous = f->bullets != 0;
    if (f->bullets)
        def.maximumLinearSpeed = 300;
    w->world = API(CreateWorld)(&def);
    w->joints = f->joint_count;
    w->substeps = 4; /* Both presets use the native four-substep budget. */
    w->mesh = NULL;
    if (!API(World_IsValid)(w->world)) {
        free(w);
        return NULL;
    }
    if (API(World_GetWorkerCount)(w->world) != (int)threads) {
        snprintf(reason, REASON_SIZE, "partial: requested workers unavailable");
        goto fail;
    }
    for (unsigned i = 0; i < f->body_count; i++)
        if (!add(w, i, f->bodies + i)) {
            snprintf(reason, REASON_SIZE, "body or shape rejected at slot %u", i);
            goto fail;
        }
    for (unsigned i = 0; i < f->joint_count; i++) {
        const JointDesc *j = f->joints + i;
        API(RevoluteJointDef) hinge = API(DefaultRevoluteJointDef)();
        hinge.enableLimit = j->enable_limit != 0;
        hinge.lowerAngle = j->lower_limit;
        hinge.upperAngle = j->upper_limit;
        API(JointDef) *base = &hinge.base;
#if DIM == 3
        b3SphericalJointDef ball = b3DefaultSphericalJointDef();
        if (j->kind == Spherical)
            base = &ball.base;
        else
            base->localFrameA.q = base->localFrameB.q =
                b3ComputeQuatBetweenUnitVectors(b3Vec3_axisZ, vec(j->axis));
#endif
        base->bodyIdA = w->ids[j->a];
        base->bodyIdB = w->ids[j->b];
        base->collideConnected = j->collide_connected != 0;
        base->localFrameA.p = vec(j->anchor_a);
        base->localFrameB.p = vec(j->anchor_b);
        API(JointId) id;
#if DIM == 3
        if (j->kind == Spherical)
            id = b3CreateSphericalJoint(w->world, &ball);
        else
#endif
            id = API(CreateRevoluteJoint)(w->world, &hinge);
        if (!API(Joint_IsValid)(id)) {
            snprintf(reason, REASON_SIZE, "joint rejected at slot %u", i);
            goto fail;
        }
    }
    for (unsigned i = 0; i < f->body_count; i++)
        if (f->bodies[i].start_asleep)
            API(Body_SetAwake)(w->ids[i], false);
    unsigned fixed = 0;
    while (fixed < f->body_count && f->bodies[fixed].body_type == Static)
        fixed++;
    if (f->queries.count && fixed == f->body_count)
        API(World_Step)(w->world, 0, w->substeps);
    return w;
fail:
    destroy(w);
    return NULL;
}
static int command(void *p, const TickCommand *c) {
    World *w = p;
    if (c->kind == KinematicTarget) {
        API(WorldTransform) target = {position(c->target.position), rotation(c->target.rotation)};
        API(Body_SetTargetTransform)(w->ids[c->first], target, 1.f / 60, true);
        return 1;
    }
    switch (c->kind) {
    case DestroyBatch:
        for (unsigned i = 0; i < c->count; i++)
            API(DestroyBody)(w->ids[c->first + i]);
        break;
    case CreateBatch:
        for (unsigned i = 0; i < c->count; i++)
            if (!add(w, c->first + i, c->bodies + i))
                return 0;
        break;
    case ApplyImpulseBatch:
        for (unsigned i = 0; i < c->count; i++)
            API(Body_ApplyLinearImpulseToCenter)(w->ids[c->first + i], vec(c->impulse), true);
        break;
    default:
        return 0;
    }
    return 1;
}
static int step(void *p, float dt) {
    World *w = p;
    API(World_Step)(w->world, dt, w->substeps);
    return 1;
}
static int read_states(void *p, State *out, unsigned n) {
    World *w = p;
    API(Counters) counts = API(World_GetCounters)(w->world);
    if (counts.bodyCount != (int)n || counts.jointCount != (int)w->joints)
        return 0;
    for (unsigned i = 0; i < n; i++) {
        API(BodyId) id = w->ids[i];
        if (!API(Body_IsValid)(id))
            return 0;
        API(Pos) pos = API(Body_GetPosition)(id);
        Vector v = API(Body_GetLinearVelocity)(id);
#if DIM == 3
        b3Quat q = b3Body_GetRotation(id);
        Vector a = b3Body_GetAngularVelocity(id);
        out[i] = (State){.pose = {{(float)pos.x, (float)pos.y, (float)pos.z}, {q.v.x, q.v.y, q.v.z, q.s}},
                         .linear = {v.x, v.y, v.z},
                         .angular = {a.x, a.y, a.z}};
#else
        b2Rot q = b2Body_GetRotation(id);
        out[i] = (State){.pose = {{(float)pos.x, (float)pos.y, 0}, {q.c, q.s, 0, 0}},
                         .linear = {v.x, v.y, 0},
                         .angular = {0, 0, b2Body_GetAngularVelocity(id)}};
#endif
        out[i].id = (uint32_t)(uintptr_t)API(Body_GetUserData)(id);
        out[i].awake = API(Body_IsAwake)(id);
    }
    return 1;
}
static bool collect(API(ShapeId) id, void *ctx) {
    Hit *h = ctx;
    if (h->count < h->capacity)
        h->ids[h->count] = (uint32_t)(uintptr_t)API(Shape_GetUserData)(id);
    h->count++;
    return true;
}
static float closest(API(ShapeId) id, API(Pos) point, Vector normal, float fraction,
#if DIM == 3
                     uint64_t material, int triangle, int child,
#endif
                     void *ctx) {
    (void)id;
    (void)point;
    (void)normal;
#if DIM == 3
    (void)material;
    (void)triangle;
    (void)child;
#endif
    float *best = ctx;
    if (fraction < *best)
        *best = fraction;
    return *best;
}
static int query(void *p, const QueryBatch *batch, Hit *hits) {
    World *w = p;
    API(QueryFilter) filter = API(DefaultQueryFilter)();
    for (unsigned i = 0; i < batch->count; i++) {
        const Query *q = batch->items + i;
        Hit *h = hits + i;
        API(Pos) origin = position(q->origin);
        Vector travel = API(MulSV)(q->length, vec(q->direction));
        if (batch->kind == Raycast) {
            API(RayResult) r = API(World_CastRayClosest)(w->world, origin, travel, filter);
            h->distance = r.hit ? r.fraction * q->length : -1;
            continue;
        }
        Vector pts[8] = {0};
        int sweep = batch->kind == CapsuleSweep, n = sweep ? 2 : 1 << DIM;
        if (sweep) {
            pts[0].y = -q->half[1];
            pts[1].y = q->half[1];
        } else
            for (int j = 0; j < n; j++) {
                float v[3];
                for (int k = 0; k < 3; k++)
                    v[k] = (j >> k) & 1 ? q->half[k] : -q->half[k];
                pts[j] = vec(v);
            }
#if DIM == 3
        b3ShapeProxy proxy = {pts, n, sweep ? q->half[0] : 0};
#else
        b2ShapeProxy proxy = b2MakeProxy(pts, n, sweep ? q->half[0] : 0);
#endif
        if (sweep) {
            float best = 2;
            API(World_CastShape)(w->world, origin, &proxy, travel, filter, closest, &best);
            h->distance = best > 1 ? -1 : best * q->length;
        } else {
            h->count = 0;
            API(World_OverlapShape)(w->world, origin, &proxy, filter, collect, h);
        }
    }
    return 1;
}
#ifndef BOX_DRIVER_NO_MAIN
int main(int argc, char **argv) {
    const Adapter adapter = {LABEL, DIM, create, destroy, command, step, read_states, query};
    return benchmark_main(argc, (const char *const *)argv, &adapter, 1);
}
#endif
