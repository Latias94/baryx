#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Cross-engine physics benchmark protocol. SI units, Y up, XY in 2D. Quaternion order XYZW in 3D,
   (cos angle, sin angle, 0, 0) in 2D. All arrays borrowed for the run. */
typedef enum { Box, Sphere, Capsule, ConvexHull, TriMesh, Compound } ShapeKind;
typedef enum { Static, Dynamic, Kinematic } BodyType;
enum { PresetDefault = 0, PresetMatched = 1 };
typedef enum { Spherical, Revolute } JointKind;
typedef enum { KinematicTarget, DestroyBatch, CreateBatch = 2, ApplyImpulseBatch = 3 } CommandKind;
enum { JointModelRigidConstraints = 0, JointModelReducedCoordinate = 1 };
typedef enum { Simulation, Raycast, CapsuleSweep, BoxOverlapExact } QueryKind;
typedef struct {
    float position[3], rotation[4];
} Pose;
typedef struct {
    uint32_t kind;
    /* Box half extents, sphere radius in X, Y-capsule radius and half segment in X,Y. */
    float half[3], offset[3];
    const float (*vertices)[3];
    const uint32_t (*indices)[3];
    uint32_t vertex_count, triangle_count;
} ShapeDesc;
typedef struct {
    Pose pose;
    float linear[3], angular[3], mass, density, friction, restitution;
    uint32_t body_type, start_asleep, is_bullet, collision_group, collision_mask;
    /* id is unique across generations; slot is the index in Fixture.bodies.
       Compound denotes the union of all listed child shapes on one body. */
    uint32_t id, kind, shape_count;
    const ShapeDesc *shapes;
} BodyDesc;
typedef struct {
    uint32_t kind, a, b, collide_connected;
    float anchor_a[3], anchor_b[3];
    /* Unit hinge axis in both local frames (3D), limits in radians. */
    float axis[3], lower_limit, upper_limit;
    uint32_t enable_limit;
} JointDesc;
typedef struct {
    uint32_t kind, first, count;
    Pose target;
    const BodyDesc *bodies;
    /* World-space COM impulse (N*s). Wake slots [first, first + count) in ascending order. */
    float impulse[3];
} TickCommand;
typedef struct {
    float origin[3], direction[3], length, half[3];
} Query;
typedef struct {
    uint32_t kind, count;
    const Query *items;
} QueryBatch;
typedef struct {
    uint32_t dimension, body_count, joint_count, sleeping, bullets;
    float gravity;
    const BodyDesc *bodies;
    const JointDesc *joints;
    QueryBatch queries;
    uint32_t preset;
    uint32_t joint_model;
} Fixture;
typedef struct {
    Pose pose;
    float linear[3], angular[3];
    uint32_t id, awake;
} State;
/* Closest distance in metres, -1 on miss. Overlap returns every fixture ID.
   Signal overflow by count > capacity. */
typedef struct {
    float distance;
    uint32_t count, capacity;
    uint32_t *ids;
} Hit;
#define REASON_SIZE 256
typedef struct {
    const char *name;
    uint32_t dimension;
    /* On setup failure return NULL; prefix reason with missing: or partial:
       for capability limitations. Every successful create owns one destroy. */
    void *(*create)(const Fixture *, uint32_t threads, char *reason);
    void (*destroy)(void *);
    int (*command)(void *, const TickCommand *);
    int (*step)(void *, float dt);
    int (*read)(void *, State *, uint32_t count);
    int (*query)(void *, const QueryBatch *, Hit *);
} Adapter;
int benchmark_main(int argc, const char *const *argv, const Adapter *engines, size_t count);
#ifdef __cplusplus
}
#endif
