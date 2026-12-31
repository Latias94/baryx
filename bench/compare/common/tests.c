/* Linked into the Rust test executable. Return the first violated assertion's line. */
#include "internal.h"
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        if (!(x))                                                                                            \
            return __LINE__;                                                                                 \
    } while (0)
int compare_layout(const size_t *sizes, size_t count) {
    const size_t expected[] = {sizeof(Pose),
                               sizeof(ShapeDesc),
                               sizeof(BodyDesc),
                               sizeof(JointDesc),
                               sizeof(TickCommand),
                               sizeof(Query),
                               sizeof(QueryBatch),
                               sizeof(Fixture),
                               sizeof(State),
                               sizeof(Hit),
                               sizeof(Adapter),
                               offsetof(ShapeDesc, vertices),
                               offsetof(BodyDesc, shapes),
                               offsetof(Fixture, queries),
                               offsetof(Fixture, preset),
                               offsetof(JointDesc, axis),
                               offsetof(JointDesc, enable_limit),
                               PresetMatched,
                               Revolute,
                               offsetof(Adapter, query),
                               Box,
                               Sphere,
                               Capsule,
                               ConvexHull,
                               TriMesh,
                               Static,
                               Kinematic,
                               KinematicTarget,
                               DestroyBatch,
                               CreateBatch,
                               ApplyImpulseBatch,
                               offsetof(TickCommand, impulse),
                               offsetof(Fixture, joint_model),
                               JointModelRigidConstraints,
                               JointModelReducedCoordinate,
                               Raycast,
                               CapsuleSweep};
    CHECK(count == sizeof expected / sizeof *expected);
    for (size_t i = 0; i < count; i++)
        CHECK(sizes[i] == expected[i]);
    return 0;
}
static unsigned root(unsigned *parents, unsigned i) {
    while (parents[i] != i)
        i = parents[i];
    return i;
}
static unsigned islands(const Scene *s) {
    unsigned parents[4096], n = 4096;
    for (unsigned i = 0; i < 4096; i++)
        parents[i] = i;
    for (unsigned i = 0; i < s->fixture.joint_count; i++) {
        const JointDesc *j = s->joints + i;
        if (j->a >= 4096 || j->b >= 4096)
            continue;
        unsigned a = root(parents, j->a), b = root(parents, j->b);
        if (a != b) {
            parents[b] = a;
            n--;
        }
    }
    return n;
}
int compare_fixtures(void) {
    CHECK(CORE_COUNT == 26 && scenario_count == CORE_COUNT + 14);
    unsigned queries = 0;
    for (size_t k = 0; k < scenario_count; k++) {
        const Scenario *r = scenarios + k;
        Scene s;
        CHECK(generate(&s, r));
        for (size_t j = 0; j < k; j++)
            CHECK(strcmp(r->name, scenarios[j].name));
        unsigned dynamic = 0, asleep = 0;
        for (unsigned i = 0; i < r->count; i++) {
            const BodyDesc *d = s.bodies + i;
            CHECK(d->id == i + 1 && d->shape_count);
            asleep += d->start_asleep;
            if (d->body_type == Dynamic) {
                dynamic++;
                CHECK(d->mass > 0 && isfinite(d->density) && d->density > 0);
            }
        }
        CHECK(asleep == s.fixture.sleeping);
        CHECK(s.fixture.joint_model == (unsigned)(r->work == ArticulationChain));
        if (r->work == BroadphaseChurn) {
            CHECK(dynamic == 10000 && !s.fixture.gravity);
            for (unsigned i = 0; i < dynamic; i++) {
                const BodyDesc *d = s.bodies + i;
                CHECK(d->kind == Sphere && d->shapes->half[0] == .25f && fabs(d->linear[0]) == 22.5);
                CHECK(d->linear[1] == .3f * d->pose.position[1] && d->linear[2] == .3f * d->pose.position[2]);
            }
        }
        if (r->work == WakeStorm) {
            CHECK(dynamic == 20000 && asleep == dynamic && !s.fixture.gravity && s.fixture.joint_count == 19000);
            CHECK(commands(&s, 1) == 1 && !commands(&s, 2));
            CHECK(s.commands->kind == ApplyImpulseBatch && !s.commands->first && s.commands->count == 1000);
            CHECK(s.commands->impulse[1] == 2 && !s.commands->impulse[0] && !s.commands->impulse[2]);
            for (unsigned i = 0; i < dynamic; i++) {
                CHECK(!s.bodies[i].collision_mask && s.bodies[i].kind == Sphere);
                if (i < 19000)
                    CHECK(s.joints[i].a == i && s.joints[i].b == i + 1000 && s.joints[i].kind == Spherical);
            }
        }
        if (r->work == JointChain || r->work == ArticulationChain) {
            CHECK(dynamic == 1000 && r->count == 1100 && s.fixture.joint_count == 1000);
            for (unsigned i = 0; i < 1000; i++) {
                const JointDesc *j = s.joints + i;
                CHECK(j->kind == Revolute && j->axis[2] == 1 && j->a == i + i / 10 && j->b == j->a + 1);
                CHECK(!s.bodies[j->a].collision_mask && !s.bodies[j->b].collision_mask);
                CHECK((s.bodies[j->a].body_type == Static) == (i % 10 == 0));
            }
        }
        if (r->work == IrregularTerrain) {
            CHECK(dynamic == 2048 && s.shapes->triangle_count == 32768 && s.shapes->vertex_count == 129 * 129);
            CHECK(s.vertices[1][0] == .25f && s.vertices[129][2] == 1.25f);
            unsigned counts[4] = {0};
            for (unsigned i = 1; i <= dynamic; i++) {
                const ShapeDesc *g = s.shapes + i;
                CHECK(s.bodies[i].collision_mask == 1 && g->kind <= ConvexHull);
                counts[g->kind]++;
                if (g->kind == ConvexHull)
                    CHECK(g->vertex_count >= 6 && g->vertex_count <= 12);
            }
            CHECK(counts[Sphere] == 768 && counts[Capsule] == 768 && counts[ConvexHull] == 512);
        }
        if (r->work == SmallScene) {
            CHECK(dynamic == 100 && !asleep && r->threads == 1);
            for (unsigned i = 0; i < 100; i++)
                CHECK(s.bodies[i + 1].kind == (i % 10 < 6 ? Box : i % 10 < 9 ? Sphere : Capsule));
        }
        if (r->work == ConvexPolyPile) {
            CHECK(dynamic == 2000 && r->count == 2003);
            for (unsigned i = 3; i < r->count; i++) {
                const ShapeDesc *g = s.shapes + i;
                CHECK(g->kind == ConvexHull && g->vertex_count == 4 + 2 * (i % 3));
                CHECK(s.bodies[i].pose.rotation[1] != 0);
                double area = 0;
                for (unsigned j = 0; j < g->vertex_count; j++) {
                    const float *a = g->vertices[j], *b = g->vertices[(j + 1) % g->vertex_count];
                    area += .5 * ((double)a[0] * b[1] - (double)a[1] * b[0]);
                }
                CHECK(fabs(area * s.bodies[i].density - 1) < 1e-6);
            }
        }
        if (r->work == Grid)
            CHECK(s.fixture.joint_count == 19701 && dynamic == 9900);
        if (r->work == Many || r->work == One)
            CHECK(dynamic == 4096 && s.fixture.joint_count == 6400 &&
                  islands(&s) == (r->work == One ? 1 : 256));
        if (r->work == Pyramid)
            CHECK(dynamic == (r->dimension == 3 ? 5000 : 528));
        if (r->work == Sleeping)
            CHECK(dynamic == 200 + asleep && r->threads == 1);
        if (r->work == DropMesh)
            CHECK(s.shapes->triangle_count == 32768);
        if (r->work == Mixed) {
            CHECK(s.shapes->triangle_count == 32768 + 512);
            for (unsigned side = 0; side < 2; side++) {
                for (unsigned x = 0; x <= 128; x++) {
                    const float *top = s.vertices[(129 + side) * 129 + x];
                    const float *base = s.vertices[side * 128 * 129 + x];
                    CHECK(top[0] == base[0] && top[2] == base[2] && top[1] - base[1] == 2);
                }
            }
        }
        if (r->work == TerrainRay)
            CHECK(s.shapes->triangle_count == 131072);
        if (r->work == Heavy)
            CHECK(s.bodies[2].density == 100 * s.bodies[1].density);
        if (r->work == Rain) {
            CHECK(!commands(&s, 9));
            for (unsigned t = 10; t <= 320; t += 10) {
                CHECK(commands(&s, t) == 2);
                CHECK(s.commands[1].count == dynamic / 32);
                CHECK(s.commands[0].first == s.commands[1].first);
            }
            for (unsigned i = 1; i <= dynamic; i++)
                CHECK(s.bodies[i].id == i + 1 + dynamic);
        }
        if (r->work == Tumbler) {
            CHECK(s.bodies->shape_count == 2 * r->dimension);
            CHECK(commands(&s, 180) == 1);
        }
        if (r->work == Wall)
            CHECK(dynamic == 10000 && s.fixture.gravity == 0 && r->threads == 1);
        if (r->work == HullPile || r->work == CompoundPile) {
            CHECK(dynamic == 2000 && s.shapes->half[0] == 25 && s.shapes->half[2] == 25);
            for (unsigned i = 1; i <= dynamic; i++) {
                const BodyDesc *b = s.bodies + i;
                if (r->work == HullPile) {
                    CHECK(b->kind == ConvexHull && b->shapes->vertex_count == 32);
                    if (i <= 16)
                        for (unsigned j = 1; j < i; j++)
                            CHECK(memcmp(b->shapes->vertices, s.bodies[j].shapes->vertices,
                                         32 * sizeof *s.vertices));
                } else {
                    CHECK(b->kind == Compound && b->shape_count == 3);
                    for (unsigned j = 0; j < 3; j++)
                        CHECK(b->shapes[j].kind == Box);
                }
            }
        }
        if (r->work == Ragdolls) {
            CHECK(dynamic == 1000 && s.fixture.joint_count == 900);
            unsigned hinges = 0;
            for (unsigned i = 0; i < 900; i++) {
                const JointDesc *j = s.joints + i;
                CHECK(!j->collide_connected && s.bodies[j->a].collision_mask == 3);
                CHECK((j->a - 1) / 10 == i / 9 && (j->b - 1) / 10 == i / 9);
                if (j->kind == Revolute) {
                    hinges++;
                    CHECK(j->enable_limit && j->lower_limit < 0 && j->upper_limit > 0 && j->axis[0] == 1);
                }
            }
            CHECK(hinges == 400);
        } else {
            for (unsigned i = 0; i < s.fixture.joint_count; i++)
                CHECK(!s.joints[i].enable_limit);
        }
        if (r->work == DynamicWall) {
            CHECK(dynamic == 564 && s.fixture.bullets);
            for (unsigned i = 2; i < 566; i++) {
                CHECK(s.bodies[i].collision_mask == 3 && s.bodies[i].is_bullet == (i >= 502));
                if (i >= 502)
                    CHECK(s.bodies[i].linear[2] == 120);
            }
        }
        if (r->work == QueryChurn) {
            CHECK(dynamic == 2048 && r->threads == 8 && s.fixture.queries.count == 1000);
        } else if (s.fixture.queries.count) {
            queries++;
            CHECK(s.fixture.queries.count == 10000 && r->threads == 1);
            Expected *out = calloc(BATCH, sizeof *out);
            CHECK(out);
            query_oracle(&s, out);
            unsigned hits = 0, multi = 0;
            for (unsigned i = 0; i < BATCH; i++) {
                hits += out[i].distance >= 0 || out[i].count;
                multi += out[i].count > 1;
            }
            if (r->work == Diagonal || r->work == MeshDiagonal) {
                CHECK(hits > 0 && hits < BATCH);
                if (r->work == Diagonal)
                    CHECK(hits >= 6000 && hits <= 7000);
                else
                    CHECK(s.shapes->triangle_count == 131072);
                for (unsigned i = 0; i < BATCH; i++) {
                    const Query *q = s.queries + i;
                    CHECK(q->length >= 20 && q->length <= 80);
                    double norm = 0;
                    for (int j = 0; j < 3; j++) {
                        CHECK(q->direction[j] != 0);
                        norm += (double)q->direction[j] * q->direction[j];
                    }
                    CHECK(fabs(1 - norm) < 1e-6);
                }
            } else if (r->work == Overlap)
                CHECK(hits > 0 && hits < BATCH && multi > 0);
            else
                CHECK(hits == 8000);
            free(out);
        }
        dispose(&s);
    }
    CHECK(queries == 9);
    return 0;
}
int compare_queries(void) {
    double error = 0;
    Expected e = {.distance = 2};
    Hit h = {.distance = 2.005f};
    CHECK(!check_hit(&e, &h, Raycast, &error));
    CHECK(check_hit(&e, &h, CapsuleSweep, &error));
    h.distance = NAN;
    CHECK(!check_hit(&e, &h, Raycast, &error));
    h.distance = -1;
    CHECK(!check_hit(&e, &h, Raycast, &error));
    uint32_t ids[] = {5, 2};
    e = (Expected){.count = 2, .ids = {2, 5}};
    h = (Hit){.ids = ids, .count = 2, .capacity = 2};
    CHECK(check_hit(&e, &h, BoxOverlapExact, &error));
    ids[0] = 5;
    CHECK(!check_hit(&e, &h, BoxOverlapExact, &error));
    h.count = 3;
    CHECK(!check_hit(&e, &h, BoxOverlapExact, &error));
    return 0;
}
int compare_quality(void) {
    for (size_t k = 0; k < scenario_count; k++) {
        const Scenario *r = scenarios + k;
        if (r->work >= Rays)
            continue;
        Scene s;
        CHECK(generate(&s, r));
        Oracle *o = oracle_create(&s);
        State *states = calloc(r->count, sizeof *states);
        CHECK(o && states);
        for (unsigned i = 0; i < r->count; i++) {
            BodyDesc *d = s.bodies + i;
            states[i] = (State){.id = d->id, .pose = d->pose, .awake = !d->start_asleep};
        }
        Quality q = {.moving = 1};
        if (r->work == Wall) {
            for (unsigned i = 1; i < r->count; i++)
                states[i].pose.position[0] = -.06f;
            observe(o, &s, states, &q, 1, 1, 1);
            CHECK(!q.failure && q.impacts == 10000);
            q = (Quality){0};
            states[5].pose.position[0] = 1;
        } else if (r->work == Tumbler) {
            CHECK(commands(&s, 1) == 1);
            states[0].pose = s.commands[0].target;
            observe(o, &s, states, &q, 1, 0, 1);
            CHECK(q.failure && q.moving == 0);
            q = (Quality){.moving = 1};
            states[1].pose.position[0] = 8;
        } else if (r->work == Sleeping)
            states[1].awake = 1;
        else if (r->work == Rain)
            states[1].id = 99;
        else if (r->work == Mixed || r->work == DropMesh) {
            states[1].pose.position[1] = -1;
            CHECK(terrain_depth(&s, states + 1, s.shapes + 1) > 1);
        } else if (r->work == Stacks) {
            /* Four millimetres per layer is legal even at the 50th layer. */
            for (unsigned i = 1; i < r->count; i++)
                states[i].pose.position[1] -= .004f * (1 + (i - 1) % 50);
            observe(o, &s, states, &q, 60, 0, 0);
            observe(o, &s, states, &q, 61, 1, 0);
            CHECK(!q.failure && q.drift == 0 && q.tail_mm > 3);
            states[50].pose.position[0] += .11f;
            observe(o, &s, states, &q, 62, 1, 1);
            CHECK(q.failure && q.drift > .1);
        } else if (r->work == DynamicWall) {
            observe(o, &s, states, &q, 1, 0, 1);
            CHECK(q.failure && !q.impacts);
            q = (Quality){0};
            for (unsigned i = 2; i < 22; i++)
                states[i].pose.position[2] = .11f;
            observe(o, &s, states, &q, 1, 0, 1);
            CHECK(!q.failure && q.impacts == 20);
            states[502].pose.position[2] = 5;
        } else if (r->work == HullPile || r->work == CompoundPile) {
            if (r->work == HullPile) {
                observe(o, &s, states, &q, 180, 1, 1);
                CHECK(q.failure && q.final_height > 5);
                q = (Quality){0};
                for (unsigned i = 1; i < r->count; i++)
                    states[i].pose.position[1] *= .5f;
                states[1].linear[0] = 2.1f;
                observe(o, &s, states, &q, 180, 1, 1);
                CHECK(q.failure && q.final_speed > 2);
                q = (Quality){0};
            }
            states[1].pose.position[1] = -1;
        } else if (r->work == QueryChurn) {
            s.fixture.queries.count = 1;
            s.queries[0] = (Query){.origin = {0, 8, 0}, .direction = {0, -1, 0}, .length = 10};
            Hit hit = {.distance = 8};
            observe(o, &s, states, &q, 1, 0, 0);
            check_churn(o, &s, &hit, &q);
            CHECK(!q.failure);
            states[5].pose = (Pose){{0, 4, 0}, {0, 0, .70710678f, .70710678f}};
            observe(o, &s, states, &q, 2, 0, 0);
            check_churn(o, &s, &hit, &q);
            CHECK(q.failure && q.mismatches == 1);
            q = (Quality){0};
            hit.distance = 3.71f;
            check_churn(o, &s, &hit, &q);
            CHECK(!q.failure);
            states[5].id = 0;
        } else if (r->work == BroadphaseChurn) {
            for (unsigned i = 0; i < r->count; i++)
                for (int k = 0; k < 3; k++) {
                    states[i].linear[k] = s.bodies[i].linear[k];
                    states[i].pose.position[k] += states[i].linear[k] * DT * 2;
                }
            observe(o, &s, states, &q, 2, 1, 1);
            CHECK(!q.failure);
            states[0].linear[0] = 0;
        } else if (r->work == WakeStorm) {
            observe(o, &s, states, &q, 0, 0, 0);
            CHECK(!q.failure);
            states[0].awake = 1;
            observe(o, &s, states, &q, 0, 0, 0);
            CHECK(q.failure);
            q = (Quality){0};
            /* Uniform 0.1 m/s across all bodies must fail root-acceleration check on tick 1. */
            for (unsigned i = 0; i < r->count; i++) {
                states[i].awake = 1;
                states[i].linear[1] = .1f;
            }
            observe(o, &s, states, &q, 1, 0, 0);
            CHECK(q.failure);
            q = (Quality){0};
            /* Tail-applied impulse must also fail on tick 1. */
            for (unsigned i = 0; i < r->count; i++)
                states[i].linear[1] = i >= 19000 ? 2.f : 0.f;
            observe(o, &s, states, &q, 1, 0, 0);
            CHECK(q.failure);
            q = (Quality){0};
            /* Valid root impulse accelerating roots > tails with per-chain momentum 2.0 passes. */
            for (unsigned i = 0; i < r->count; i++)
                states[i].linear[1] = i < 1000 ? .4f : i < 19000 ? .1f : -.2f;
            observe(o, &s, states, &q, 1, 0, 0);
            CHECK(!q.failure && fabs(q.momentum_y - 2000) < .01);
            observe(o, &s, states, &q, 2, 1, 1);
            CHECK(!q.failure && fabs(q.momentum_y - 2000) < .01);
            states[0].awake = 0;
            observe(o, &s, states, &q, 2, 1, 1);
            CHECK(q.failure);
            q = (Quality){0};
            states[0].awake = 1;
            states[0].linear[1] = 21;
        } else if (r->work == JointChain || r->work == ArticulationChain) {
            observe(o, &s, states, &q, 1, 0, 0);
            CHECK(!q.failure && q.anchor_mm == 0);
            states[1].angular[2] = 100;
            observe(o, &s, states, &q, 1, 0, 0);
            CHECK(q.failure && q.energy_gain > 100);
            states[1].angular[2] = 0;
            q = (Quality){0}; /* Frozen tips must also fail. */
        } else if (r->work == IrregularTerrain) {
            states[1].pose.position[1] = -.5f;
            observe(o, &s, states, &q, 2, 1, 0);
            CHECK(q.failure && q.tunnels == 1);
            /* A flat patch inside a nonuniform grid cell gives known signed distances.
               This also exercises hull edges against the diagonal and neighboring cells. */
            for (unsigned i = 0; i < s.shapes->vertex_count; i++)
                s.vertices[i][1] = 0;
            const double identity[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
            const double horizontal[3][3] = {{1, 0, 0}, {0, 0, 1}, {0, -1, 0}};
            unsigned slots[] = {1, 769, 1537, 1538, 1539, 1540, 1541, 1542, 1543};
            for (unsigned i = 0; i < sizeof slots / sizeof *slots; i++) {
                const ShapeDesc *g = s.shapes + slots[i];
                const double (*axes)[3] = g->kind == Capsule ? horizontal : identity;
                for (int sign = -1; sign <= 1; sign += 2) {
                    State probe = {.pose = {{67.5f, g->half[0] + sign * .01f, 66.5f}}};
                    int tunnel = 0;
                    double depth = irregular_depth(&s, g, &probe, axes, &tunnel);
                    CHECK(!tunnel && fabs(depth + sign * .01) < 1e-6);
                }
            }
        } else if (r->work == SmallScene || r->work == ConvexPolyPile) {
            /* Frozen spawn poses (or 1 mm hover freeze) must fail the anti-skip checks. */
            observe(o, &s, states, &q, 1, 0, 0);
            CHECK(q.failure);
            q = (Quality){0};
            for (unsigned i = 0; i < r->count; i++)
                if (s.bodies[i].body_type == Dynamic)
                    states[i].pose.position[1] -= .001f;
            observe(o, &s, states, &q, 2, 1, 1);
            CHECK(q.failure);
            q = (Quality){0};
            /* Physically settled positions pass without overlap. */
            for (unsigned i = 0; i < r->count; i++)
                if (s.bodies[i].body_type == Dynamic) {
                    if (r->work == SmallScene)
                        states[i].pose.position[1] = s.bodies[i].pose.position[1] - .08f;
                    else
                        states[i].pose.position[1] =
                            s.bodies[i].pose.position[1] - (.06f + .025f * ((i - 3) / 200));
                }
            observe(o, &s, states, &q, 2, 1, 1);
            CHECK(!q.failure && q.peak_mm < .001);
            states[4].pose.position[0] = states[3].pose.position[0];
            states[4].pose.position[1] = states[3].pose.position[1];
        } else if (s.fixture.joint_count) {
            observe(o, &s, states, &q, 1, 1, 1);
            CHECK(!q.failure && (r->work == Ragdolls ? q.rms_mm < .001 : q.rms_mm == 0));
            if (r->work == Ragdolls) {
                /* A uniform 12 mm error passes, 18 mm fails RMS even before the tail. */
                for (unsigned i = 0; i < s.fixture.joint_count; i++)
                    s.joints[i].anchor_b[2] += .012f;
                observe(o, &s, states, &q, 2, 0, 0);
                CHECK(!q.failure && q.rms_mm > 11);
                for (unsigned i = 0; i < s.fixture.joint_count; i++)
                    s.joints[i].anchor_b[2] += .006f;
                observe(o, &s, states, &q, 3, 0, 0);
                CHECK(q.failure && q.anchor_mm < 19);
                for (unsigned i = 0; i < s.fixture.joint_count; i++)
                    s.joints[i].anchor_b[2] = 0;
                q = (Quality){0};
            }
            states[500].pose.position[0] += r->work == Ragdolls ? .061f : 1;
        } else
            states[1].pose.position[1] -= .04f;
        observe(o, &s, states, &q, 2, 1, 1);
        CHECK(q.failure);
        q = (Quality){0};
        states[1].angular[2] = NAN;
        observe(o, &s, states, &q, 3, 0, 0);
        CHECK(q.failure);
        oracle_free(o);
        free(states);
        dispose(&s);
    }
    return 0;
}
