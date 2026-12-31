#include "internal.h"

const Scenario scenarios[] = {{"3D-Pyramid-5k", Pyramid, 3, 5001, 8},
                              {"3D-Stacks-5k", Stacks, 3, 5001, 8},
                              {"3D-Sleeping-50k", Sleeping, 3, 50201, 1},
                              {"3D-JointGrid-10k", Grid, 3, 10000, 8},
                              {"3D-ManyIslands-4k", Many, 3, 4352, 8},
                              {"3D-OneIsland-4k", One, 3, 4352, 8},
                              {"3D-Tumbler-2k", Tumbler, 3, 2001, 8},
                              {"3D-MixedMesh-2k", Mixed, 3, 2049, 8},
                              {"3D-MeshDrop-4k", DropMesh, 3, 4097, 8},
                              {"3D-HeavyOnLight-100", Heavy, 3, 513, 8},
                              {"3D-RainChurn-2k", Rain, 3, 2049, 8},
                              {"3D-CCD-Wall", Wall, 3, 10001, 1},
                              {"2D-Pyramid-500", Pyramid, 2, 529, 8},
                              {"2D-Sleeping-10k", Sleeping, 2, 10201, 1},
                              {"2D-JointGrid-10k", Grid, 2, 10000, 8},
                              {"2D-Tumbler-1k", Tumbler, 2, 1025, 8},
                              {"2D-HeavyOnLight-100", Heavy, 2, 513, 8},
                              {"2D-RainChurn-1k", Rain, 2, 1025, 8},
                              {"2D-CCD-Wall", Wall, 2, 10001, 1},
                              {"3D-Raycast-50k", Rays, 3, 50000, 1},
                              {"3D-RayMesh-128k", TerrainRay, 3, 1, 1},
                              {"3D-CapsuleSweep-50k", Sweep, 3, 50000, 1},
                              {"3D-BoxOverlap-50k", Overlap, 3, 50000, 1},
                              {"2D-Raycast-10k", Rays, 2, 10000, 1},
                              {"2D-CapsuleSweep-10k", Sweep, 2, 10000, 1},
                              {"2D-BoxOverlap-10k", Overlap, 2, 10000, 1},
                              {"3D-ConvexHullPile-2k", HullPile, 3, 2001, 8},
                              {"3D-CompoundPile-2k", CompoundPile, 3, 2001, 8},
                              {"3D-RagdollPile-100", Ragdolls, 3, 1001, 8},
                              {"3D-HighSpeed-DynamicWall", DynamicWall, 3, 566, 8},
                              {"3D-RayDiagonal-50k", Diagonal, 3, 50000, 1},
                              {"3D-RayMeshDiag-128k", MeshDiagonal, 3, 1, 1},
                              {"3D-QueryChurn-2k", QueryChurn, 3, 2053, 8},
                              {"3D-BroadphaseChurn-10k", BroadphaseChurn, 3, 10000, 8},
                              {"3D-WakeStorm-20k", WakeStorm, 3, 20000, 8},
                              {"3D-IrregularTerrain-2k", IrregularTerrain, 3, 2049, 8},
                              {"3D-JointChain-100", JointChain, 3, 1100, 8},
                              {"3D-ArticulationChain-100", ArticulationChain, 3, 1100, 8},
                              {"2D-SmallScene-100", SmallScene, 2, 101, 1},
                              {"2D-ConvexPolyPile-2k", ConvexPolyPile, 2, 2003, 8}};
const size_t scenario_count = sizeof scenarios / sizeof *scenarios;
static const float octahedron[][3] = {{.4f, 0, 0},  {-.4f, 0, 0}, {0, .4f, 0},
                                      {0, -.4f, 0}, {0, 0, .4f},  {0, 0, -.4f}};

static BodyDesc *body(Scene *s, uint32_t i, BodyType type, float x, float y, float z, ShapeKind k, float a,
                      float b, float c) {
    BodyDesc *d = s->bodies + i;
    ShapeDesc *g = s->shapes + i;
    int three = s->fixture.dimension == 3;
    *g = (ShapeDesc){.kind = k, .half = {a, b, c}};
    *d = (BodyDesc){.pose = {{x, y, z}, {(float)!three, 0, 0, (float)three}},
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
    s->vertices = calloc(stride * (stride + lips) + (s->work == IrregularTerrain ? 512 * 12 : 0), sizeof *s->vertices);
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
static double sample(uint32_t *seed) {
    *seed = *seed * 1664525u + 1013904223u;
    return (*seed >> 8) / 16777216.0;
}
/* Each point lies on a strictly convex ellipsoid. Sum tetrahedra from the
   origin to supporting triangles once per variant for density-only APIs. */
static float hull_density(const float v[][3]) {
    double volume = 0;
    for (int i = 0; i < 30; i++)
        for (int j = i + 1; j < 31; j++)
            for (int k = j + 1; k < 32; k++) {
                double a[3], b[3];
                for (int c = 0; c < 3; c++) {
                    a[c] = (double)v[j][c] - v[i][c];
                    b[c] = (double)v[k][c] - v[i][c];
                }
                double n[] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                              a[0] * b[1] - a[1] * b[0]};
                double d = 0;
                for (int c = 0; c < 3; c++)
                    d += n[c] * v[i][c];
                int face = 1;
                for (int m = 0; m < 32 && face; m++) {
                    if (m == i || m == j || m == k)
                        continue;
                    double p = 0;
                    for (int c = 0; c < 3; c++)
                        p += n[c] * v[m][c];
                    if ((p - d) * d > 0)
                        face = 0;
                }
                if (face)
                    volume += fabs(d) / 6;
            }
    return (float)(1 / volume);
}
static int pile(Scene *s) {
    uint32_t seed = 721;
    float density[16];
    if (s->work == HullPile) {
        s->vertices = calloc(16 * 32, sizeof *s->vertices);
        if (!s->vertices)
            return 0;
        for (unsigned h = 0; h < 16; h++) {
            double rx = .31 + .09 * sample(&seed);
            double ry = .3 + .1 * sample(&seed);
            for (unsigned j = 0; j < 32; j++) {
                double y = (j + .2 + .6 * sample(&seed)) / 16 - 1;
                double angle = 2.399963229728653 * j + .45 * sample(&seed) + h;
                double r = sqrt(1 - y * y);
                float *v = s->vertices[h * 32 + j];
                v[0] = (float)(rx * r * cos(angle));
                v[1] = (float)(ry * y);
                v[2] = (float)(.37 * r * sin(angle));
            }
            density[h] = hull_density((const float (*)[3])(s->vertices + h * 32));
        }
    }
    for (unsigned i = 0; i < 2000; i++) {
        float x = (i % 16 - 7.5f) * .86f + .18f * (i / 256 % 2);
        float z = (i / 16 % 16 - 7.5f) * .86f + .12f * (i / 256 % 3);
        float y = .52f + .88f * (i / 256);
        if (s->work == HullPile) {
            unsigned h = (i * 7 + i / 16) % 16;
            BodyDesc *d = body(s, i + 1, Dynamic, x, y, z, ConvexHull, .4f, 0, 0);
            d->density = density[h];
            s->shapes[i + 1].vertices = (const float (*)[3])(s->vertices + h * 32);
            s->shapes[i + 1].vertex_count = 32;
        } else {
            BodyDesc *d = body(s, i + 1, Dynamic, x, y, z, Compound, .18f, .18f, .23f);
            d->density /= 3;
            d->shape_count = 3;
            ShapeDesc *child = s->shapes + s->fixture.body_count + i * 3;
            d->shapes = child;
            for (int j = 0; j < 3; j++) {
                child[j] = (ShapeDesc){.kind = Box,
                                       .half = {.18f, .18f, .23f},
                                       .offset = {j == 1 ? .24f : -.12f, j == 2 ? .24f : -.12f, 0}};
            }
            d->angular[1] = (float)(sample(&seed) - .5);
        }
    }
    return 1;
}
/* Root is one rigid torso/pelvis with two equal-volume boxes and COM at the origin. */
static void ragdolls(Scene *s) {
    for (unsigned i = 0; i < 100; i++) {
        unsigned root = 1 + 10 * i, layer = i / 25;
        float x = (i % 5 - 2.f) * 1.18f + .32f * (layer % 2);
        float y = 1.27f + layer * 2.1f;
        float z = (i / 5 % 5 - 2.f) * .7f + .21f * (layer % 2);
        BodyDesc *d = body(s, root, Dynamic, x, y, z, Compound, .19f, .15f, .12f);
        ShapeDesc *parts = s->shapes + s->fixture.body_count + 2 * i;
        d->shape_count = 2;
        d->shapes = parts;
        d->mass = 4;
        d->density *= 2;
        for (int j = 0; j < 2; j++)
            parts[j] =
                (ShapeDesc){.kind = Box, .half = {.19f, .15f, .12f}, .offset = {0, j ? .15f : -.15f, 0}};
        d->linear[2] = i % 2 ? .6f : -.6f;
        body(s, root + 1, Dynamic, x, y + .45f, z, Sphere, .14f, 0, 0);
        joint(s, root, root + 1);
        for (unsigned limb = 0; limb < 4; limb++) {
            unsigned upper = root + 2 + 2 * limb;
            int arm = limb < 2;
            float sign = limb % 2 ? 1.f : -1.f;
            float dx = sign * (arm ? .31f : .105f), dy = arm ? .10f : -.5f;
            float r = arm ? .07f : .086f;
            body(s, upper, Dynamic, x + dx, y + dy, z, Capsule, r, .19f - r, 0);
            body(s, upper + 1, Dynamic, x + dx, y + dy - .4f, z, Capsule, r, .19f - r, 0);
            joint(s, root, upper);
            JointDesc *socket = s->joints + s->fixture.joint_count - 1;
            socket->anchor_a[0] = dx;
            socket->anchor_a[1] = dy + .2f;
            socket->anchor_b[0] = 0;
            socket->anchor_b[1] = .2f;
            joint(s, upper, upper + 1);
            JointDesc *hinge = s->joints + s->fixture.joint_count - 1;
            hinge->kind = Revolute;
            hinge->axis[0] = 1;
            hinge->enable_limit = 1;
            hinge->lower_limit = arm ? -2.3f : -.08f;
            hinge->upper_limit = arm ? .08f : 2.3f;
        }
    }
}
static void broadphase_churn(Scene *s) {
    s->fixture.gravity = 0;
    for (unsigned i = 0; i < 10000; i++) {
        unsigned y = i / 20 % 20, z = i / 400;
        BodyDesc *d = body(s, i, Dynamic, (i % 20 - 9.5f) * .75f, (y - 9.5f) * .75f,
                           (z - 12.f) * .75f, Sphere, .25f, 0, 0);
        /* Adjacent lanes pass through each other's X ordering, never each other's spheres. */
        d->linear[0] = (y + z) % 2 ? -22.5f : 22.5f;
        d->linear[1] = .3f * d->pose.position[1];
        d->linear[2] = .3f * d->pose.position[2];
    }
}
static void wake_storm(Scene *s) {
    s->fixture.gravity = 0;
    s->fixture.sleeping = 20000;
    /* Depth-major slots make the roots a single contiguous command. */
    for (unsigned i = 0; i < 20000; i++) {
        BodyDesc *d = body(s, i, Dynamic, .5f * (i / 1000), (float)(i % 40), (float)(i / 40 % 25),
                           Sphere, .25f, 0, 0);
        d->start_asleep = 1;
        d->collision_mask = 0;
        if (i >= 1000)
            joint(s, i - 1000, i);
    }
}
static void chains(Scene *s) {
    s->fixture.joint_model = s->work == ArticulationChain ? JointModelReducedCoordinate
                                                          : JointModelRigidConstraints;
    for (unsigned i = 0; i < 1100; i++) {
        unsigned link = i % 11, chain = i / 11;
        body(s, i, link ? Dynamic : Static, .5f * link, (float)(chain / 10) * 12,
             (float)(chain % 10), Box, .25f, .125f, .125f)->collision_mask = 0;
        if (link) {
            joint(s, i - 1, i);
            JointDesc *j = s->joints + s->fixture.joint_count - 1;
            j->kind = Revolute;
            j->axis[2] = 1;
        }
    }
}
static void small_scene(Scene *s) {
    body(s, 0, Static, 0, -.5f, 0, Box, 35, .5f, 0);
    for (unsigned i = 0; i < 100; i++) {
        unsigned k = i % 10;
        float x = (i / 10 - 4.5f) * 6;
        /* Start 8 cm above the floor so gravity settling is observable by the oracle. */
        if (k < 6)
            body(s, i + 1, Dynamic, x - 1.8f + .65f * (k % 3), .33f + .5f * (k / 3), 0, Box, .25f, .25f, 0);
        else if (k < 9)
            body(s, i + 1, Dynamic, x + .15f + .55f * (k - 6), .33f, 0, Sphere, .25f, 0, 0);
        else
            body(s, i + 1, Dynamic, x + 2, .58f, 0, Capsule, .2f, .3f, 0);
    }
}
static void polygon_body(Scene *s, unsigned slot, float x, float y, unsigned n, double angle) {
    BodyDesc *d = body(s, slot, Dynamic, x, y, 0, ConvexHull, .3f, 0, 0);
    float (*v)[3] = s->vertices + (slot - 3) * 8;
    for (unsigned i = 0; i < n; i++) {
        double a = i * 6.283185307179586 / n;
        v[i][0] = (float)(.30 * cos(a));
        v[i][1] = (float)(.26 * sin(a));
    }
    double twice_area = 0;
    for (unsigned i = 0, j = n - 1; i < n; j = i++)
        twice_area += (double)v[j][0] * v[i][1] - (double)v[j][1] * v[i][0];
    d->density = (float)(2 / twice_area);
    d->pose.rotation[0] = (float)cos(angle);
    d->pose.rotation[1] = (float)sin(angle);
    s->shapes[slot].vertices = (const float (*)[3])v;
    s->shapes[slot].vertex_count = n;
}
static int polygons(Scene *s) {
    s->vertices = calloc(2000 * 8, sizeof *s->vertices);
    if (!s->vertices)
        return 0;
    body(s, 0, Static, 0, -.5f, 0, Box, 65, .5f, 0);
    for (unsigned i = 1; i <= 2; i++)
        body(s, i, Static, i == 1 ? -64.5f : 64.5f, 10, 0, Box, .5f, 10, 0);
    uint32_t seed = 8861;
    for (unsigned i = 0; i < 2000; i++)
        polygon_body(s, i + 3, (i % 200 - 99.5f) * .63f + .1f * (i / 200 % 2), .36f + .63f * (i / 200),
                     4 + 2 * (i % 3), .09 + 1.3 * sample(&seed));
    return 1;
}
static float ridge(double x, double z) {
    return (float)(.6 + .25 * sin(.44 * x + .19 * z) + .2 * cos(.57 * z - .13 * x));
}
static int irregular(Scene *s) {
    if (!terrain(s, 128))
        return 0;
    const float dx[] = {.25f, .5f, 1.25f, 2}, dz[] = {1.25f, .25f, 2, .5f};
    for (unsigned z = 0; z <= 128; z++)
        for (unsigned x = 0; x <= 128; x++) {
            float *v = s->vertices[z * 129 + x];
            v[0] = x ? s->vertices[z * 129 + x - 1][0] + dx[(x - 1) % 4] : 0;
            v[2] = z ? s->vertices[(z - 1) * 129 + x][2] + dz[(z - 1) % 4] : 0;
            v[1] = ridge(v[0], v[2]);
        }
    /* Bipyramids with an equatorial ring and two poles. Store the hull points
       beyond the mesh's counted vertex range, in the same owned allocation. */
    for (unsigned i = 0; i < 2048; i++) {
        float x = 16.25f + 1.5f * (i % 64), z = 17.5f + 3 * (i / 64);
        ShapeKind kind = i < 768 ? Sphere : i < 1536 ? Capsule : ConvexHull;
        BodyDesc *d = body(s, i + 1, Dynamic, x, ridge(x, z) + .4f, z, kind, kind == Capsule ? .2f : .3f,
                           kind == Capsule ? .35f : 0, 0);
        d->collision_mask = 1;
        if (kind == Capsule) {
            d->pose.rotation[0] = d->pose.rotation[3] = .70710678f;
            d->linear[0] = 1;
            d->angular[2] = -5;
        } else if (kind == ConvexHull) {
            unsigned n = 4 + i % 7;
            float (*v)[3] = s->vertices + 129 * 129 + (i - 1536) * 12;
            for (unsigned k = 0; k < n; k++) {
                double angle = 6.283185307179586 * k / n;
                v[k][0] = (float)(.32 * cos(angle));
                v[k][2] = (float)(.32 * sin(angle));
            }
            v[n][1] = .3f;
            v[n + 1][1] = -.3f;
            s->shapes[i + 1].vertices = (const float (*)[3])v;
            s->shapes[i + 1].vertex_count = n + 2;
            d->density = (float)(3 / (.3 * n * .32 * .32 * sin(6.283185307179586 / n)));
        }
    }
    return 1;
}
static void dynamic_wall(Scene *s) {
    body(s, 1, Static, 0, 10, 3, Box, 30, 10, 1);
    for (unsigned i = 0; i < 500; i++)
        body(s, 2 + i, Dynamic, (i % 25 - 12.f) * .8f + .4f * (i / 25 % 2), .2f + .4f * (i / 25), 0, Box,
             .399f, .2f, .22f);
    for (unsigned i = 0; i < 64; i++) {
        BodyDesc *d = body(s, 502 + i, Dynamic, (i % 8 - 3.5f) * 2.4f, .6f + .9f * (i / 8), -3.f,
                           i % 2 ? Sphere : Box, .14f, i % 2 ? 0 : .14f, i % 2 ? 0 : .14f);
        d->is_bullet = 1;
        d->linear[2] = 120;
    }
}
static void diagonal(Scene *s) {
    uint32_t seed = 49197;
    for (unsigned i = 0; i < s->fixture.queries.count; i++) {
        Query *q = s->queries + i;
        double angle = 6.283185307179586 * sample(&seed);
        double slope = s->work == MeshDiagonal ? .085 + .33 * sample(&seed) : .22 + .88 * sample(&seed);
        double scale = 1 / sqrt(1 + slope * slope);
        q->direction[0] = (float)(cos(angle) * scale);
        q->direction[1] = (float)(-slope * scale);
        q->direction[2] = (float)(sin(angle) * scale);
        q->length = (float)(20 + 60 * sample(&seed));
        if (s->work == QueryChurn) {
            q->origin[0] = (float)(12 * sample(&seed) - 6);
            q->origin[1] = 8;
            q->origin[2] = (float)(12 * sample(&seed) - 6);
        } else if (s->work == MeshDiagonal) {
            q->origin[0] = (float)(256 * sample(&seed));
            q->origin[1] = (float)(1 + 6 * sample(&seed));
            q->origin[2] = (float)(256 * sample(&seed));
        } else {
            q->origin[0] = (float)(248 * sample(&seed));
            q->origin[1] = (float)(24 + 5 * sample(&seed));
            q->origin[2] = (float)(198 * sample(&seed));
        }
    }
}
static void churn(Scene *s) {
    uint32_t seed = 6203;
    for (unsigned i = 0; i < 4; i++) {
        float side = i % 2 ? 6.75f : -6.75f;
        body(s, i + 1, Static, i < 2 ? side : 0, 3.5f, i < 2 ? 0 : side, Box, i < 2 ? .25f : 6.5f, 3.5f,
             i < 2 ? 6.5f : .25f);
    }
    for (unsigned i = 0; i < 2048; i++) {
        BodyDesc *d = body(s, i + 5, Dynamic, (i % 16 - 7.5f) * .78f, .45f + .74f * (i / 256),
                           (i / 16 % 16 - 7.5f) * .78f, Box, .29f, .24f, .31f);
        for (int k = 0; k < 3; k++) {
            d->linear[k] = (float)(6 * sample(&seed) - 3);
            d->angular[k] = (float)(4 * sample(&seed) - 2);
        }
    }
    s->fixture.queries = (QueryBatch){Raycast, CHURN_RAYS, s->queries};
    diagonal(s);
}
static void spatial(Scene *s, int three) {
    Fixture *f = &s->fixture;
    f->queries = (QueryBatch){s->work == Sweep     ? CapsuleSweep
                              : s->work == Overlap ? BoxOverlapExact
                                                   : Raycast,
                              BATCH, s->queries};
    unsigned width = three ? 125 : 100;
    if (s->work != TerrainRay && s->work != MeshDiagonal)
        for (unsigned i = 0; i < f->body_count; i++) {
            int round = s->work == Overlap && i % 3 == 1;
            body(s, i, Static, 2.f * (i % width), 4.f * (three ? i / 12500 : i / 100),
                 three ? 2.f * (i / 125 % 100) : 0, round ? Sphere : Box, .5f, round ? 0 : .5f, .5f);
        }
    if (s->work == Diagonal || s->work == MeshDiagonal) {
        diagonal(s);
        return;
    }
    uint32_t rng = 20261224;
    for (unsigned i = 0; i < BATCH; i++) {
        rng = rng * 1664525u + 1013904223u;
        int miss = i % 5 == 0, multi = i % 5 == 1;
        Query *q = s->queries + i;
        *q = (Query){.direction = {0, -1, 0}, .length = multi ? 8.f : 3.f, .half = {.2f, .25f, 0}};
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
    s->shapes = calloc(n + (r->work == CompoundPile ? 6000
                            : r->work == Ragdolls   ? 200
                                                    : 6),
                       sizeof *s->shapes);
    s->joints = calloc(n * 2, sizeof *s->joints);
    s->queries = calloc(BATCH, sizeof *s->queries);
    if (!s->bodies || !s->shapes || !s->joints || !s->queries)
        return 0;
    s->fixture = (Fixture){.body_count = n,
                           .dimension = r->dimension,
                           .gravity = r->work == Wall ? 0 : -9.81f,
                           .bullets = r->work == Wall || r->work == DynamicWall,
                           .bodies = s->bodies,
                           .joints = s->joints};
    if (r->work >= Rays) {
        if ((r->work == TerrainRay || r->work == MeshDiagonal) && !terrain(s, 256))
            return 0;
        spatial(s, three);
        return 1;
    }
    body(s, 0, Static, 0, -.5f, 0, Box, three ? 256.f : 2048.f, .5f, 256);
    unsigned next = 1;
    switch (r->work) {
    case BroadphaseChurn:
        broadphase_churn(s);
        break;
    case WakeStorm:
        wake_storm(s);
        break;
    case IrregularTerrain:
        return irregular(s);
    case JointChain:
    case ArticulationChain:
        chains(s);
        break;
    case SmallScene:
        small_scene(s);
        break;
    case ConvexPolyPile:
        return polygons(s);
    case HullPile:
    case CompoundPile:
        body(s, 0, Static, 0, -.5f, 0, Box, 25, .5f, 25);
        return pile(s);
    case Ragdolls:
        ragdolls(s);
        break;
    case DynamicWall:
        dynamic_wall(s);
        break;
    case QueryChurn:
        churn(s);
        break;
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
        body(s, 0, Static, 0, 0, 0, Box, .01f, three ? 20.f : 1500.f, 20);
        for (unsigned i = 0; i < 10000; i++) {
            BodyDesc *d =
                body(s, i + 1, Dynamic, -1, three ? ((i % 100) - 49.5f) * .25f : (i - 4999.5f) * .25f,
                     three ? ((i / 100) - 49.5f) * .25f : 0, Sphere, .05f, 0, 0);
            d->is_bullet = 1;
            d->linear[0] = i % 2 ? 240.f : 120.f;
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
    if (s->work == WakeStorm && tick == 1) {
        *c = (TickCommand){.kind = ApplyImpulseBatch, .count = 1000, .impulse = {0, 2, 0}};
        return 1;
    }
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
