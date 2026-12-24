#pragma once
#include "protocol.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    Pyramid,
    Stacks,
    Sleeping,
    Grid,
    Many,
    One,
    Tumbler,
    Mixed,
    DropMesh,
    Heavy,
    Rain,
    Wall,
    Rays,
    TerrainRay,
    Sweep,
    Overlap
} Work;
typedef struct {
    const char *name;
    Work work;
    uint32_t dimension, count, threads;
} Scenario;
extern const Scenario scenarios[];
extern const size_t scenario_count;
#define BATCH 10000
#define DT (1.0f / 60.0f)
typedef struct {
    Fixture fixture;
    BodyDesc *bodies;
    ShapeDesc *shapes;
    JointDesc *joints;
    Query *queries;
    float (*vertices)[3];
    uint32_t (*indices)[3];
    BodyDesc replacement[64];
    TickCommand commands[2];
    Work work;
} Scene;
int generate(Scene *, const Scenario *);
void dispose(Scene *);
int commands(Scene *, uint32_t tick);

typedef struct {
    double distance;
    uint32_t count, ids[16];
} Expected;
void query_oracle(const Scene *, Expected *);
int check_hit(const Expected *, Hit *, QueryKind, double *max_error);
double terrain_depth(const Scene *, const State *, const ShapeDesc *);

typedef struct {
    double peak_mm, tail_mm, drift, rms_mm, anchor_mm, moving, speed, error_mm, drop;
    uint32_t awake, escapes, mismatches, stale, tunnels, impacts;
    const char *failure;
} Quality;
typedef struct Oracle Oracle;
Oracle *oracle_create(const Scene *);
void oracle_free(Oracle *);
void observe(Oracle *, const Scene *, const State *, Quality *, uint32_t tick, int tail, int last);
int audit(const Scene *, const Adapter *, void *, Quality *);
