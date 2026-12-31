#include "protocol.h"
#include <box2d/box2d.h>
#include <math.h>
#include <string.h>
#define BOX_DRIVER_NO_MAIN
#define DIM 2
#define API(x) b2##x
#define MATERIAL material
#define LABEL "box2d"
typedef b2Vec2 Vector;
static Vector vec(const float *v) {
    return (Vector){v[0], v[1]};
}
static b2Rot rotation(const float *v) {
    return (b2Rot){v[0], v[1]};
}
typedef void *MeshStorage;
static void release_mesh(MeshStorage mesh) {
    (void)mesh;
}
static b2ShapeId primitive(b2BodyId id, const b2ShapeDef *def, const ShapeDesc *g, MeshStorage *storage) {
    (void)storage;
    const float *h = g->half;
    Vector center = vec(g->offset);
    if (g->kind == Box) {
        b2Polygon p = b2MakeOffsetBox(h[0], h[1], center, (b2Rot){1, 0});
        return b2CreatePolygonShape(id, def, &p);
    }
    if (g->kind == ConvexHull && g->vertex_count >= 3 && g->vertex_count <= B2_MAX_POLYGON_VERTICES) {
        Vector points[B2_MAX_POLYGON_VERTICES];
        for (unsigned i = 0; i < g->vertex_count; i++)
            points[i] = b2Add(center, vec(g->vertices[i]));
        b2Hull hull = b2ComputeHull(points, (int)g->vertex_count);
        if (hull.count != (int)g->vertex_count)
            return b2_nullShapeId;
        b2Polygon polygon = b2MakePolygon(&hull, 0);
        return b2CreatePolygonShape(id, def, &polygon);
    }
    if (g->kind == Sphere) {
        b2Circle c = {center, h[0]};
        return b2CreateCircleShape(id, def, &c);
    }
    if (g->kind == Capsule) {
        b2Capsule c = {center, center, h[0]};
        c.center1.y -= h[1];
        c.center2.y += h[1];
        return b2CreateCapsuleShape(id, def, &c);
    }
    return b2_nullShapeId;
}
#include "box_driver.h"

static int diff_worker(void) {
    char tag[32];
    unsigned ticks = 0, enable_sleeping = 0, body_count = 0, query_count = 0;
    float gx = 0.0f, gy = -9.81f;
    if (scanf("%31s %u %u %f %f %u %u", tag, &ticks, &enable_sleeping, &gx, &gy, &body_count, &query_count) != 7 ||
        strcmp(tag, "SCENE2D") != 0) {
        fprintf(stderr, "box2d diff-worker: bad header\n");
        return 2;
    }
    b2WorldDef def = b2DefaultWorldDef();
    def.gravity = (b2Vec2){gx, gy};
    def.enableSleep = enable_sleeping != 0;
    def.workerCount = 1;
    b2WorldId world = b2CreateWorld(&def);
    b2BodyId *ids = calloc(body_count ? body_count : 1, sizeof *ids);
    uint32_t *user_ids = calloc(body_count ? body_count : 1, sizeof *user_ids);
    int *statics = calloc(body_count ? body_count : 1, sizeof *statics);
    float *radii = calloc(body_count ? body_count : 1, sizeof *radii);
    if (!ids || !user_ids || !statics || !radii) {
        free(ids);
        free(user_ids);
        free(statics);
        free(radii);
        b2DestroyWorld(world);
        return 3;
    }
    for (unsigned i = 0; i < body_count; i++) {
        unsigned id = 0, is_static = 0, allow_sleep = 0;
        float px, py, rc, rs, vx, vy, w, density, friction, restitution;
        char kind[32];
        if (scanf("%31s %u %u %u %f %f %f %f %f %f %f %f %f %f %31s", tag, &id, &is_static, &allow_sleep, &px, &py,
                  &rc, &rs, &vx, &vy, &w, &density, &friction, &restitution, kind) != 15 ||
            strcmp(tag, "BODY") != 0) {
            fprintf(stderr, "box2d diff-worker: bad BODY %u\n", i);
            goto fail;
        }
        b2BodyDef bd = b2DefaultBodyDef();
        bd.type = is_static ? b2_staticBody : b2_dynamicBody;
        bd.position = (b2Pos){px, py};
        bd.rotation = (b2Rot){rc, rs};
        bd.linearVelocity = (b2Vec2){vx, vy};
        bd.angularVelocity = w;
        bd.enableSleep = (enable_sleeping != 0) && (allow_sleep != 0);
        bd.isAwake = true;
        bd.linearDamping = 0.0f;
        bd.angularDamping = 0.0f;
        bd.userData = (void *)(uintptr_t)id;
        b2BodyId bid = b2CreateBody(world, &bd);
        b2ShapeDef sd = b2DefaultShapeDef();
        sd.density = density;
        sd.material.friction = friction;
        sd.material.restitution = restitution;
        sd.userData = bd.userData;
        float bound_r = 0.5f;
        b2ShapeId sid = b2_nullShapeId;
        if (strcmp(kind, "BOX") == 0) {
            float hx, hy;
            if (scanf("%f %f", &hx, &hy) != 2)
                goto fail;
            b2Polygon poly = b2MakeBox(hx, hy);
            sid = b2CreatePolygonShape(bid, &sd, &poly);
            bound_r = sqrtf(hx * hx + hy * hy);
        } else if (strcmp(kind, "CIRCLE") == 0) {
            float r;
            if (scanf("%f", &r) != 1)
                goto fail;
            b2Circle c = {{0.0f, 0.0f}, r};
            sid = b2CreateCircleShape(bid, &sd, &c);
            bound_r = r;
        } else if (strcmp(kind, "CAPSULE") == 0) {
            float hh, r;
            if (scanf("%f %f", &hh, &r) != 2)
                goto fail;
            b2Capsule c = {{0.0f, -hh}, {0.0f, hh}, r};
            sid = b2CreateCapsuleShape(bid, &sd, &c);
            bound_r = hh + r;
        } else if (strcmp(kind, "POLY") == 0) {
            unsigned nv = 0;
            if (scanf("%u", &nv) != 1 || nv < 3 || nv > 8)
                goto fail;
            b2Vec2 pts[8];
            bound_r = 0.0f;
            for (unsigned k = 0; k < nv; k++) {
                if (scanf("%f %f", &pts[k].x, &pts[k].y) != 2)
                    goto fail;
                float r = sqrtf(pts[k].x * pts[k].x + pts[k].y * pts[k].y);
                if (r > bound_r)
                    bound_r = r;
            }
            b2Hull hull = b2ComputeHull(pts, (int)nv);
            b2Polygon poly = b2MakePolygon(&hull, 0.0f);
            sid = b2CreatePolygonShape(bid, &sd, &poly);
        }
        if (!b2Shape_IsValid(sid)) {
            fprintf(stderr, "box2d diff-worker: invalid shape at body %u (%s)\n", i, kind);
            goto fail;
        }
        ids[i] = bid;
        user_ids[i] = id;
        statics[i] = (int)is_static;
        radii[i] = bound_r;
    }
    if (ticks == 0 && query_count > 0)
        b2World_Step(world, 0.0f, 4);
    float max_ke = 0.0f;
    for (unsigned t = 0; t < ticks; t++) {
        b2World_Step(world, 1.0f / 60.0f, 4);
        float step_ke = 0.0f;
        for (unsigned i = 0; i < body_count; i++) {
            if (statics[i])
                continue;
            float m = b2Body_GetMass(ids[i]);
            b2Vec2 v = b2Body_GetLinearVelocity(ids[i]);
            float w = b2Body_GetAngularVelocity(ids[i]);
            float i_approx = 0.5f * m * radii[i] * radii[i];
            step_ke += 0.5f * m * (v.x * v.x + v.y * v.y) + 0.5f * i_approx * w * w;
        }
        if (step_ke > max_ke)
            max_ke = step_ke;
    }
    printf("MAXKE %.9g\n", max_ke);
    for (unsigned i = 0; i < body_count; i++) {
        b2Pos p = b2Body_GetPosition(ids[i]);
        b2Rot q = b2Body_GetRotation(ids[i]);
        b2Vec2 v = b2Body_GetLinearVelocity(ids[i]);
        float w = b2Body_GetAngularVelocity(ids[i]);
        unsigned awake = b2Body_IsAwake(ids[i]) ? 1u : 0u;
        printf("STATE %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g %u\n", user_ids[i], (float)p.x, (float)p.y, q.c, q.s,
               v.x, v.y, w, awake);
    }
    b2QueryFilter filter = b2DefaultQueryFilter();
    for (unsigned i = 0; i < query_count; i++) {
        char qkind[32];
        float ox, oy, dx, dy, max_t;
        if (scanf("%31s %f %f %f %f %f", qkind, &ox, &oy, &dx, &dy, &max_t) != 6)
            goto fail;
        b2Pos origin = {ox, oy};
        b2Vec2 travel = {dx * max_t, dy * max_t};
        float dist = -1.0f;
        if (strcmp(qkind, "RAY") == 0) {
            b2RayResult r = b2World_CastRayClosest(world, origin, travel, filter);
            if (r.hit)
                dist = r.fraction * max_t;
        } else if (strcmp(qkind, "CSWEEP") == 0) {
            float radius;
            if (scanf("%f", &radius) != 1)
                goto fail;
            /* Box2D's b2CastShape targets (totalRadius - B2_LINEAR_SLOP) with B2_LINEAR_SLOP = 0.005 m;
               compensate by +0.005 m so geometric surface impact matches exact radius sweeps. */
            b2Vec2 pt = {0.0f, 0.0f};
            b2ShapeProxy proxy = b2MakeProxy(&pt, 1, radius + 0.005f);
            float best = 2.0f;
            b2World_CastShape(world, origin, &proxy, travel, filter, closest, &best);
            if (best <= 1.0f)
                dist = best * max_t;
        }
        printf("HIT %.9g\n", dist);
    }
    free(ids);
    free(user_ids);
    free(statics);
    free(radii);
    b2DestroyWorld(world);
    return 0;
fail:
    free(ids);
    free(user_ids);
    free(statics);
    free(radii);
    b2DestroyWorld(world);
    return 2;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--diff-worker") == 0)
        return diff_worker();
    const Adapter adapter = {LABEL, DIM, create, destroy, command, step, read_states, query};
    return benchmark_main(argc, (const char *const *)argv, &adapter, 1);
}
