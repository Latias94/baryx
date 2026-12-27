#include "internal.h"

const Scenario scenarios[] = {
    {"3D-Pyramid-5k", Pyramid, 3, 5001, 8},      {"3D-Stacks-5k", Stacks, 3, 5001, 8},
    {"3D-Sleeping-50k", Sleeping, 3, 50201, 1},  {"3D-JointGrid-10k", Grid, 3, 10000, 8},
    {"3D-ManyIslands-4k", Many, 3, 4352, 8},     {"3D-OneIsland-4k", One, 3, 4352, 8},
    {"3D-Tumbler-2k", Tumbler, 3, 2001, 8},      {"3D-MixedMesh-2k", Mixed, 3, 2049, 8},
    {"3D-MeshDrop-4k", DropMesh, 3, 4097, 8},    {"3D-HeavyOnLight-100", Heavy, 3, 513, 8},
    {"3D-RainChurn-2k", Rain, 3, 2049, 8},       {"3D-CCD-Wall", Wall, 3, 10001, 1},
    {"2D-Pyramid-500", Pyramid, 2, 529, 8},      {"2D-Sleeping-10k", Sleeping, 2, 10201, 1},
    {"2D-JointGrid-10k", Grid, 2, 10000, 8},     {"2D-Tumbler-1k", Tumbler, 2, 1025, 8},
    {"2D-HeavyOnLight-100", Heavy, 2, 513, 8},   {"2D-RainChurn-1k", Rain, 2, 1025, 8},
    {"2D-CCD-Wall", Wall, 2, 10001, 1},          {"3D-Raycast-50k", Rays, 3, 50000, 1},
    {"3D-RayMesh-128k", TerrainRay, 3, 1, 1},    {"3D-CapsuleSweep-50k", Sweep, 3, 50000, 1},
    {"3D-BoxOverlap-50k", Overlap, 3, 50000, 1}, {"2D-Raycast-10k", Rays, 2, 10000, 1},
    {"2D-CapsuleSweep-10k", Sweep, 2, 10000, 1}, {"2D-BoxOverlap-10k", Overlap, 2, 10000, 1}};
const size_t scenario_count = sizeof scenarios / sizeof *scenarios;
static const float octahedron[][3] = {{.4f, 0, 0},  {-.4f, 0, 0}, {0, .4f, 0},
                                      {0, -.4f, 0}, {0, 0, .4f},  {0, 0, -.4f}};

static BodyDesc *body(Scene *s, uint32_t i, BodyType type, float x, float y, float z, ShapeKind k, float a,
                      float b, float c) {
    BodyDesc *d = s->bodies + i;
    ShapeDesc *g = s->shapes + i;
    int three = s->fixture.dimension == 3;
    *g = (ShapeDesc){.kind = k, .half = {a, b, c}};
    *d = (BodyDesc){.pose = {{x, y, z}, {!three, 0, 0, three}},
                    .body_type = type,
                    .kind = k,
                    .id = i + 1,
                    .shapes = g,
                    .shape_count = 1,
                    .friction = .6f,
                    .density = 1,
                    .collision_group = type == Static ? 1 : 2,
                    .collision_mask = 3};
    /* Dynamic mass is authoritative. Supply consistent area/volume densities to density-only APIs. */
    if (type == Dynamic) {
        const double pi = 3.141592653589793;
        double volume = 4.0 * a * b * (three ? 2 * c : 1);
        if (k == Sphere || k == Capsule)
            volume = three ? pi * a * a * (4 * a / 3.0 + 2 * b) : pi * a * a + 4 * a * b;
        if (k == ConvexHull) {
            g->vertices = octahedron;
            g->vertex_count = 6;
            volume = 4.0 * a * a * a / 3;
        }
        d->mass = 1;
        d->density = (float)(1 / volume);
    }
    return d;
}
static void joint(Scene *s, uint32_t a, uint32_t b) {
    JointDesc *j = s->joints + s->fixture.joint_count++;
    j->kind = s->fixture.dimension == 3 ? Spherical : Revolute;
    j->a = a;
    j->b = b;
    for (int k = 0; k < 3; k++) {
        j->anchor_a[k] = (s->bodies[b].pose.position[k] - s->bodies[a].pose.position[k]) * .5f;
        j->anchor_b[k] = -j->anchor_a[k];
    }
}
static void grid(Scene *s) {
    for (unsigned i = 0; i < 10000; i++) {
        body(s, i, i < 100 ? Static : Dynamic, (float)(i % 100), -(float)(i / 100), 0, Sphere, .4f, 0, 0)
            ->collision_mask = 0;
        if (i >= 100) {
            joint(s, i - 100, i);
            if (i % 100)
                joint(s, i - 1, i);
        }
    }
}
static void islands(Scene *s) {
    for (unsigned g = 0; g < 256; g++) {
        float x = (float)(g % 16) * 5, z = (float)(g / 16) * 2;
        body(s, 4096 + g, Static, x, 1, z, Sphere, .4f, 0, 0)->collision_mask = 0;
        for (unsigned j = 0; j < 16; j++) {
            unsigned i = g * 16 + j;
            body(s, i, Dynamic, x + (j % 4), -(float)(j / 4), z, Sphere, .4f, 0, 0)->collision_mask = 0;
            if (j == 0)
                joint(s, 4096 + g, i);
            if (j >= 4)
                joint(s, i - 4, i);
            if (j % 4) {
                /* Exchange one non-bridge edge for each link in a spanning tree. */
                if (s->work == One && g && j == 1)
                    joint(s, i - 1, g % 16 ? i - 14 : i - 257);
                else
                    joint(s, i - 1, i);
            }
        }
    }
}
static int terrain(Scene *s, unsigned n) {
    unsigned stride = n + 1;
    unsigned lips = s->work == Mixed ? 2 : 0;
    s->vertices = calloc(stride * (stride + lips), sizeof *s->vertices);
    s->indices = calloc(2 * n * (n + lips), sizeof *s->indices);
    if (!s->vertices || !s->indices)
        return 0;
    body(s, 0, Static, 0, 0, 0, TriMesh, 0, 0, 0);
    s->shapes[0] = (ShapeDesc){.kind = TriMesh,
                               .vertices = (const float (*)[3])s->vertices,
                               .indices = (const uint32_t (*)[3])s->indices,
                               .vertex_count = stride * (stride + lips),
                               .triangle_count = 2 * n * (n + lips)};
    for (unsigned z = 0; z <= n; z++)
        for (unsigned x = 0; x <= n; x++) {
            unsigned a = z * stride + x, b = a + stride;
            float *v = s->vertices[a];
            v[0] = (float)x;
            v[2] = (float)z;
            int ridge = abs((int)(x % 16) - 8);
            v[1] = (float)(ridge < 2 ? 2 : ridge) / 16;
            if (x < n && z < n) {
                uint32_t even[] = {a, b, a + 1, a + 1, b, b + 1}, odd[] = {a, b, b + 1, a, b + 1, a + 1};
                memcpy(s->indices[2 * (z * n + x)], (x + z) % 2 ? odd : even, sizeof even);
            }
        }
    /* Shared edges and inward winding preserve the ridge samples for the oracle. */
    for (unsigned side = 0; side < lips; side++) {
        unsigned bottom = side * n * stride, top = (stride + side) * stride;
        for (unsigned x = 0; x <= n; x++) {
            float *v = s->vertices[top + x];
            v[0] = (float)x;
            v[1] = s->vertices[bottom + x][1] + 2.f;
            v[2] = (float)(side * n);
            if (x < n) {
                unsigned a = bottom + x + side, b = bottom + x + 1 - side;
                unsigned c = top + x + side, d = top + x + 1 - side;
                uint32_t quad[] = {a, b, c, c, b, d};
                memcpy(s->indices[2 * ((n + side) * n + x)], quad, sizeof quad);
            }
        }
    }
    return 1;
}
static void tumbler(Scene *s, int three) {
    BodyDesc *d = body(s, 0, Kinematic, 0, 0, 0, Compound, 0, 0, 0);
    ShapeDesc *walls = s->shapes + s->fixture.body_count;
    d->shapes = walls;
    d->shape_count = three ? 6 : 4;
    for (unsigned i = 0; i < d->shape_count; i++) {
        walls[i] = (ShapeDesc){.kind = Box, .half = {6, 6, 6}};
        walls[i].half[i / 2] = .25f;
        walls[i].offset[i / 2] = i % 2 ? 6.25f : -6.25f;
    }
    for (unsigned i = 0; i < s->fixture.body_count - 1; i++) {
        float x = three ? ((i % 20) - 9.5f) * .54f : ((i % 32) - 15.5f) * .35f;
        float y = three ? ((i / 20 % 10) - 4.5f) * .55f : ((i / 32) - 15.5f) * .35f;
        float z = three ? ((i / 200) - 4.5f) * .55f : 0;
        ShapeKind k = i % 4 < 2 ? Box : i % 4 == 2 ? Sphere : Capsule;
        body(s, i + 1, Dynamic, x, y, z, k, k == Capsule ? .075f : .15f,
             k == Sphere    ? 0
             : k == Capsule ? .075f
                            : .15f,
             .15f);
    }
}
static void spatial(Scene *s, int three) {
    Fixture *f = &s->fixture;
    f->queries = (QueryBatch){s->work == Sweep     ? CapsuleSweep
                              : s->work == Overlap ? BoxOverlapExact
                                                   : Raycast,
                              BATCH, s->queries};
    unsigned width = three ? 125 : 100;
    if (s->work != TerrainRay)
        for (unsigned i = 0; i < f->body_count; i++) {
            int round = s->work == Overlap && i % 3 == 1;
            body(s, i, Static, 2.f * (i % width), 4.f * (three ? i / 12500 : i / 100),
                 three ? 2.f * (i / 125 % 100) : 0, round ? Sphere : Box, .5f, round ? 0 : .5f, .5f);
        }
    uint32_t rng = 20261224;
    for (unsigned i = 0; i < BATCH; i++) {
        rng = rng * 1664525u + 1013904223u;
        int miss = i % 5 == 0, multi = i % 5 == 1;
        Query *q = s->queries + i;
        *q = (Query){.direction = {0, -1, 0}, .length = multi ? 8 : 3, .half = {.2f, .25f, 0}};
        if (s->work == TerrainRay) {
            q->origin[0] = miss ? -1 : (rng % 256) + .3125f;
            q->origin[1] = 4;
            q->origin[2] = ((rng >> 12) % 256) + .125f;
            q->length = 6;
        } else {
            unsigned layer = 1 + ((rng >> 16) % (three ? 3 : 99));
            unsigned target = three ? layer * 12500 + rng % 12500 : layer * 100 + rng % 100;
            memcpy(q->origin, s->bodies[target].pose.position, sizeof q->origin);
            if (s->work == Overlap) {
                q->half[0] = multi ? .8f : .32f;
                q->half[1] = q->half[2] = .32f;
                q->origin[0] += multi ? 1 : .7f;
                q->origin[1] += miss ? 1.5f : .7f;
            } else {
                q->origin[1] += 2;
                q->origin[0] += miss ? .93f : ((rng >> 8) % 11) * (s->work == Sweep ? .06f : .045f);
            }
        }
    }
}
int generate(Scene *s, const Scenario *r) {
    *s = (Scene){.work = r->work};
    unsigned n = r->count;
    int three = r->dimension == 3;
    s->bodies = calloc(n, sizeof *s->bodies);
    s->shapes = calloc(n + 6, sizeof *s->shapes);
    s->joints = calloc(n * 2, sizeof *s->joints);
    s->queries = calloc(BATCH, sizeof *s->queries);
    if (!s->bodies || !s->shapes || !s->joints || !s->queries)
        return 0;
    s->fixture = (Fixture){.body_count = n,
                           .dimension = r->dimension,
                           .gravity = r->work == Wall ? 0 : -9.81f,
                           .bullets = r->work == Wall,
                           .bodies = s->bodies,
                           .joints = s->joints};
    if (r->work >= Rays) {
        if (r->work == TerrainRay && !terrain(s, 256))
            return 0;
        spatial(s, three);
        return 1;
    }
    body(s, 0, Static, 0, -.5f, 0, Box, three ? 256 : 2048, .5f, 256);
    unsigned next = 1;
    switch (r->work) {
    case Grid:
        grid(s);
        break;
    case One:
    case Many:
        islands(s);
        break;
    case Pyramid:
        for (int y = 0; y < (three ? 16 : 32); y++)
            for (int x = 0; x < (three ? 21 : 32) - y; x++)
                for (int z = 0; z < (three ? 35 - 2 * y : 1); z++)
                    body(s, next++, Dynamic, (x - (three ? 10 : 15.5f) + y * .5f) * 1.05f, y + .5f,
                         three ? (z - 17 + y) * 1.05f : 0, Box, .5f, .5f, .5f);
        return next == n;
    case Stacks:
    case Sleeping:
    case Heavy: {
        unsigned height = r->work == Heavy ? 2 : r->work == Stacks ? 50 : 10;
        unsigned width = r->work == Heavy ? 16 : r->work == Stacks ? 10 : 100;
        if (r->work == Sleeping)
            s->fixture.sleeping = n - 201;
        for (unsigned i = 0; i < n - 1; i++) {
            unsigned g = i / height;
            BodyDesc *d =
                body(s, i + 1, Dynamic, three ? 2.f * (g % width) - width : 2.f * g - (n - 1) / height,
                     (i % height) + .5f, three ? 2.f * (g / width) : 0, Box, .5f, .5f, .5f);
            d->start_asleep = i < s->fixture.sleeping;
            if (r->work == Heavy && i % 2)
                d->mass = d->density = 100;
        }
        break;
    }
    case Tumbler:
        tumbler(s, three);
        break;
    case Mixed:
    case DropMesh:
        if (!terrain(s, 128))
            return 0;
        for (unsigned i = 0; i < n - 1; i++) {
            int drop = r->work == DropMesh;
            ShapeKind k = drop ? Box : (ShapeKind)(i % 4);
            float x = drop ? 1.f + 2 * (i % 64) : 56.f + .95f * (i % 16),
                  z = drop ? 1.f + 2 * (i / 64) : 56.f + .95f * (i / 16 % 16);
            BodyDesc *d = body(s, i + 1, Dynamic, x, 3.f + (drop ? 0 : i / 256), z, k,
                               drop           ? .18f
                               : k == Capsule ? .2f
                                              : .4f,
                               drop           ? .65f
                               : k == Sphere  ? 0
                               : k == Capsule ? .2f
                                              : .4f,
                               drop ? .18f : .4f);
            if (drop)
                d->collision_mask = 1;
        }
        break;
    case Rain:
        for (unsigned i = 0; i < n - 1; i++)
            body(s, i + 1, Dynamic, ((i % (three ? 8 : 32)) - (three ? 3.5f : 15.5f)) * .8f,
                 .3f + .55f * (i / (three ? 64 : 32)), three ? ((i / 8 % 8) - 3.5f) * .8f : 0, Box, .23f,
                 .23f, .23f);
        break;
    case Wall:
        body(s, 0, Static, 0, 0, 0, Box, .01f, three ? 20 : 1500, 20);
        for (unsigned i = 0; i < 10000; i++) {
            BodyDesc *d =
                body(s, i + 1, Dynamic, -1, three ? ((i % 100) - 49.5f) * .25f : (i - 4999.5f) * .25f,
                     three ? ((i / 100) - 49.5f) * .25f : 0, Sphere, .05f, 0, 0);
            d->is_bullet = 1;
            d->linear[0] = i % 2 ? 240 : 120;
            d->collision_mask = 1;
        }
        break;
    default:
        return 0;
    }
    return 1;
}
int commands(Scene *s, uint32_t tick) {
    TickCommand *c = s->commands;
    if (s->work == Tumbler) {
        int three = s->fixture.dimension == 3;
        double angle = tick * 3.141592653589793 / 360;
        *c = (TickCommand){.kind = KinematicTarget, .count = 1};
        c->target.rotation[three ? 3 : 0] = (float)cos(three ? angle / 2 : angle);
        c->target.rotation[three ? 2 : 1] = (float)sin(three ? angle / 2 : angle);
        return 1;
    }
    if (s->work != Rain || tick % 10)
        return 0;
    unsigned n = (s->fixture.body_count - 1) / 32, first = 1 + ((tick / 10 - 1) % 32) * n;
    c[0] = (TickCommand){.kind = DestroyBatch, .first = first, .count = n};
    c[1] = (TickCommand){.kind = CreateBatch, .first = first, .count = n, .bodies = s->replacement};
    for (unsigned i = 0; i < n; i++) {
        BodyDesc *d = s->bodies + first + i;
        d->id += 32 * n;
        d->pose.position[1] = 20;
        d->linear[1] = -3;
        s->replacement[i] = *d;
    }
    return 2;
}
void dispose(Scene *s) {
    free(s->bodies);
    free(s->shapes);
    free(s->queries);
    free(s->joints);
    free(s->vertices);
    free(s->indices);
}
