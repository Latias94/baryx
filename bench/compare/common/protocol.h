#ifndef BARYX_COMPARE_PROTOCOL_H
#define BARYX_COMPARE_PROTOCOL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BENCH_GRAVITY (-9.81f)
#define BENCH_FRICTION 0.6f
#define BENCH_DENSITY 1.0f

enum BenchBoxFlags { BENCH_FIXED = 1, BENCH_COLD = 2, BENCH_TOP = 4 };

typedef struct {
    const char *name;
    uint32_t dimensions, box_count, sleeping, ray_count, max_threads;
} BenchScene;

typedef struct {
    float position[3], half[3];
    uint32_t flags;
} BenchBox;

typedef struct {
    float origin[3], direction[3], length, expected_distance;
} BenchRay;

typedef struct {
    float position[3];
    /* Quat (x, y, z, w) in 3D, (cos, sin, 0, 0) in 2D. */
    float rotation[4];
    uint32_t alive_finite, awake;
} BenchState;

typedef struct {
    int (*step)(void *world, float dt);
    void (*read)(void *world, BenchState *state, size_t count);
    int (*cast)(void *world, const BenchRay *rays, float *distances, size_t count);
} BenchOperations;

typedef struct {
    double p50_ms, p99_ms, mean_ms, total_ms, ns_per_ray;
    float top_y, tail_drift_m, max_top_drop_m, max_penetration_mm;
    uint32_t alive_finite, min_awake, max_awake, hit_count, ray_mismatches;
    uint32_t passed;
} BenchResult;

const BenchScene *bench_scenes(size_t *count);
void bench_boxes(const BenchScene *scene, BenchBox *boxes);
/* Returns 1 for a completed measurement, or 0 on an execution error. */
int bench_measure(const BenchScene *scene, const BenchBox *boxes, int soak, void *world,
                  BenchOperations operations, BenchResult *result);
void bench_output_begin(int json, int soak);
void bench_output_row(int json, int first, const BenchScene *scene, const char *engine,
                      uint32_t threads, const BenchResult *result);
void bench_output_end(int json);

#ifdef __cplusplus
}
#endif

#endif
