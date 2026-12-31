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
    HullPile,
    CompoundPile,
    Ragdolls,
    DynamicWall,
    QueryChurn,
    BroadphaseChurn,
    WakeStorm,
    IrregularTerrain,
    JointChain,
    ArticulationChain,
    SmallScene,
    ConvexPolyPile,
    Rays,
    Diagonal,
    MeshDiagonal,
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
#define CORE_COUNT 26
#define CHURN_RAYS 1000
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
double ray_box(const double origin[3], const double dir[3], const double half[3], double length);
void query_oracle(const Scene *, Expected *);
int check_hit(const Expected *, Hit *, QueryKind, double *max_error);
double irregular_depth(const Scene *, const ShapeDesc *, const State *, const double axes[3][3], int *);
double terrain_depth(const Scene *, const State *, const ShapeDesc *);

typedef struct {
    double peak_mm, tail_mm, drift, rms_mm, anchor_mm, moving, speed, error_mm, drop;
    double final_height, final_speed, momentum_y, energy_gain;
    uint32_t awake, escapes, mismatches, stale, tunnels, impacts;
    const char *failure;
} Quality;
typedef struct Oracle Oracle;
Oracle *oracle_create(const Scene *);
void check_churn(const Oracle *, const Scene *, Hit *, Quality *);
void oracle_free(Oracle *);
void observe(Oracle *, const Scene *, const State *, Quality *, uint32_t tick, int tail, int last);
int audit_flow(const Scene *, const Adapter *, void *, Quality *, unsigned tick);
int audit(const Scene *, const Adapter *, void *, Quality *);
