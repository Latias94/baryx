#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "protocol.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

enum SceneIndex { PYRAMID_3D, STACKS_3D, SLEEP_3D, RAY_3D, PYRAMID_2D, SLEEP_2D, RAY_2D };

static const BenchScene scenes[] = {
    { "3D-Pyramid-5k", 3, 5001, 0, 0, 8 },
    { "3D-Stacks-5k", 3, 5001, 0, 0, 8 },
    { "3D-Sleeping-50k", 3, 50201, 50000, 0, 1 },
    { "3D-Raycast-50k", 3, 50000, 0, 10000, 1 },
    { "2D-Pyramid-500", 2, 529, 0, 0, 8 },
    { "2D-Sleeping-10k", 2, 10201, 10000, 0, 1 },
    { "2D-Raycast-10k", 2, 10000, 0, 10000, 1 },
};

const BenchScene *bench_scenes(size_t *count) {
    *count = sizeof scenes / sizeof scenes[0];
    return scenes;
}

static BenchBox box(float x, float y, float z, uint32_t flags) {
    return (BenchBox){ { x, y, z }, { 0.5f, 0.5f, 0.5f }, flags };
}

void bench_boxes(const BenchScene *scene, BenchBox *boxes) {
    size_t next = 0;
    if (!scene->ray_count) {
        boxes[next++] = (BenchBox){ { 0, -0.5f, 0 },
            { scene->sleeping && scene->dimensions == 2 ? 2048.0f : 256.0f, 0.5f, 256.0f }, BENCH_FIXED };
    }

    switch (scene - scenes) {
        case PYRAMID_3D:
            /* Same order and centers as bench/src/arena.rs B1. */
            for (int y = 0; y < 16; ++y)
                for (int x = 0; x < 21 - y; ++x)
                    for (int z = 0; z < 35 - 2 * y; ++z)
                        boxes[next++] = box(((float)x - 10.0f + (float)y * 0.5f) * 1.05f,
                                            (float)y + 0.5f,
                                            ((float)z - 17.0f + (float)y) * 1.05f,
                                            y == 15 ? BENCH_TOP : 0);
            break;
        case STACKS_3D:
            for (int x = 0; x < 10; ++x)
                for (int z = 0; z < 10; ++z)
                    for (int y = 0; y < 50; ++y)
                        boxes[next++] = box((float)x * 2.0f, (float)y + 0.5f, (float)z * 2.0f,
                                            y == 49 ? BENCH_TOP : 0);
            break;
        case SLEEP_3D:
        case SLEEP_2D:
            for (uint32_t i = 0; i < scene->sleeping + 200; ++i) {
                uint32_t stack = i / 10;
                float x = scene->dimensions == 3 ? (float)(stack % 100) * 2.0f - 100.0f
                                                : (float)stack * 2.0f - 1000.0f;
                float z = scene->dimensions == 3 ? (float)(stack / 100) * 2.0f : 0.0f;
                uint32_t flags = i < scene->sleeping ? BENCH_COLD : 0;
                if (i % 10 == 9) flags |= BENCH_TOP;
                boxes[next++] = box(x, (float)(i % 10) + 0.5f, z, flags);
            }
            break;
        case PYRAMID_2D:
            for (int y = 0; y < 32; ++y)
                for (int x = 0; x < 32 - y; ++x)
                    boxes[next++] = box(((float)x - (float)(31 - y) * 0.5f) * 1.05f,
                                        (float)y + 0.5f, 0, y == 31 ? BENCH_TOP : 0);
            break;
        case RAY_3D:
        case RAY_2D:
            for (uint32_t i = 0; i < scene->box_count; ++i) {
                if (scene->dimensions == 3)
                    boxes[next++] = box((float)(i % 250) * 2.0f, (float)(i % 7) * 0.25f,
                                        (float)(i / 250) * 2.0f, BENCH_FIXED);
                else
                    boxes[next++] = box((float)(i % 100) * 2.0f, (float)(i / 100) * 2.0f, 0, BENCH_FIXED);
            }
            break;
    }
    if (next != scene->box_count) abort();
}

static void make_rays(const BenchScene *scene, const BenchBox *boxes, BenchRay *rays) {
    uint32_t rng = 0x82b92d03u;
    for (uint32_t i = 0; i < scene->ray_count; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const BenchBox *target = &boxes[(rng >> 8) % scene->box_count];
        float height = 1.0f + (float)(rng & 7u) * 0.0625f;
        int miss = i % 5 == 0;
        float jitter = (float)((rng >> 3) & 7u) * 0.0625f - 0.25f;
        rays[i] = (BenchRay){
            { target->position[0] + (miss ? 0.875f : jitter),
              target->position[1] + height, target->position[2] },
            { 0, -1, 0 }, 2.0f, miss ? -1.0f : height - 0.5f,
        };
    }
}

static double now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER now, frequency;
    QueryPerformanceCounter(&now);
    QueryPerformanceFrequency(&frequency);
    return (double)now.QuadPart * 1000.0 / (double)frequency.QuadPart;
#else
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) abort();
    return (double)now.tv_sec * 1000.0 + (double)now.tv_nsec / 1e6;
#endif
}

typedef struct {
    double center[3], half[3], axis[3][3], min[3], max[3];
} OrientedBox;

static double dot(const double a[3], const double b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static double radius(const OrientedBox *box, const double axis[3]) {
    return box->half[0] * fabs(dot(box->axis[0], axis))
         + box->half[1] * fabs(dot(box->axis[1], axis))
         + box->half[2] * fabs(dot(box->axis[2], axis));
}

static OrientedBox oriented_box(const BenchBox *box, const BenchState *state, uint32_t dimensions) {
    OrientedBox ob;
    const double x = state->rotation[0], y = state->rotation[1];
    const double z = state->rotation[2], w = state->rotation[3];
    if (dimensions == 2) {
        const double inv = 1.0 / sqrt(x*x + y*y);
        const double columns[3][3] = { { x*inv, y*inv, 0 }, { -y*inv, x*inv, 0 }, { 0, 0, 1 } };
        memcpy(ob.axis, columns, sizeof columns);
    } else {
        const double scale = 2.0 / (x*x + y*y + z*z + w*w);
        const double columns[3][3] = {
            { 1 - scale*(y*y + z*z), scale*(x*y + z*w), scale*(x*z - y*w) },
            { scale*(x*y - z*w), 1 - scale*(x*x + z*z), scale*(y*z + x*w) },
            { scale*(x*z + y*w), scale*(y*z - x*w), 1 - scale*(x*x + y*y) },
        };
        memcpy(ob.axis, columns, sizeof columns);
    }
    for (int i = 0; i < 3; ++i) {
        ob.center[i] = state->position[i];
        ob.half[i] = box->half[i];
    }
    for (int i = 0; i < 3; ++i) {
        double extent = 0;
        for (int j = 0; j < 3; ++j) extent += ob.half[j] * fabs(ob.axis[j][i]);
        ob.min[i] = ob.center[i] - extent;
        ob.max[i] = ob.center[i] + extent;
    }
    return ob;
}

static double overlap(const OrientedBox *a, const OrientedBox *b, const double delta[3], const double axis[3]) {
    return radius(a, axis) + radius(b, axis) - fabs(dot(delta, axis));
}

static double penetration(const OrientedBox *a, const OrientedBox *b, uint32_t dimensions) {
    const double delta[3] = { b->center[0] - a->center[0], b->center[1] - a->center[1],
                              b->center[2] - a->center[2] };
    double depth = DBL_MAX;
    for (uint32_t i = 0; i < dimensions; ++i) {
        depth = fmin(depth, overlap(a, b, delta, a->axis[i]));
        depth = fmin(depth, overlap(a, b, delta, b->axis[i]));
        if (depth <= 0) return 0;
    }
    if (dimensions == 3) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double *u = a->axis[i], *v = b->axis[j];
                double axis[3] = { u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0] };
                double length_sq = dot(axis, axis);
                if (length_sq <= 1e-16) continue;
                depth = fmin(depth, overlap(a, b, delta, axis) / sqrt(length_sq));
                if (depth <= 0) return 0;
            }
        }
    }
    return depth;
}

static int compare_x(const void *left, const void *right) {
    double a = ((const OrientedBox *)left)->min[0], b = ((const OrientedBox *)right)->min[0];
    return (a > b) - (a < b);
}

static double max_penetration(OrientedBox *ob, size_t count, uint32_t dimensions) {
    qsort(ob, count, sizeof *ob, compare_x);
    double peak = 0;
    for (size_t i = 0; i < count; ++i) {
        const OrientedBox *a = &ob[i];
        for (size_t j = i + 1; j < count && ob[j].min[0] < a->max[0]; ++j) {
            const OrientedBox *b = &ob[j];
            if (a->min[1] >= b->max[1] || b->min[1] >= a->max[1]
                || a->min[2] >= b->max[2] || b->min[2] >= a->max[2]) continue;
            peak = fmax(peak, penetration(a, b, dimensions));
        }
    }
    return peak;
}

static int state_finite(const BenchState *state, uint32_t dimensions) {
    if (!state->alive_finite) return 0;
    for (uint32_t i = 0; i < 3; ++i)
        if (!isfinite(state->position[i])) return 0;
    double norm = 0;
    for (uint32_t i = 0; i < (dimensions == 2 ? 2u : 4u); ++i) {
        if (!isfinite(state->rotation[i])) return 0;
        norm += (double)state->rotation[i] * state->rotation[i];
    }
    return norm > 0;
}

/* Sample committed poses identically for all engines, outside the step timer. */
static void observe(const BenchScene *scene, const BenchBox *boxes, const BenchState *states,
                    const BenchState *tail_origin, OrientedBox *ob, BenchResult *r) {
    uint32_t finite = 0, awake = 0, wrong_sleep_state = 0;
    size_t used = 0;
    float top_y = FLT_MAX;
    for (uint32_t i = 0; i < scene->box_count; ++i) {
        const BenchBox *box = &boxes[i];
        const BenchState *state = &states[i];
        if (!state_finite(state, scene->dimensions)) continue;
        ob[used++] = oriented_box(box, state, scene->dimensions);
        if (box->flags & BENCH_FIXED) continue;
        ++finite;
        awake += state->awake != 0;
        wrong_sleep_state += (state->awake != 0) == ((box->flags & BENCH_COLD) != 0);
        if (!(box->flags & BENCH_TOP)) continue;
        top_y = fminf(top_y, state->position[1]);
        r->max_top_drop_m = fmaxf(r->max_top_drop_m, box->position[1] - state->position[1]);
        if (tail_origin && state_finite(&tail_origin[i], scene->dimensions)) {
            float dx = state->position[0] - tail_origin[i].position[0];
            float dy = state->position[1] - tail_origin[i].position[1];
            float dz = state->position[2] - tail_origin[i].position[2];
            r->tail_drift_m = fmaxf(r->tail_drift_m, hypotf(dx, dz) + fabsf(dy));
        }
    }
    r->top_y = top_y;
    if (finite < r->alive_finite) r->alive_finite = finite;
    if (awake < r->min_awake) r->min_awake = awake;
    if (awake > r->max_awake) r->max_awake = awake;
    if (used != scene->box_count || wrong_sleep_state) r->passed = 0;
    if (tail_origin)
        r->max_penetration_mm = fmaxf(r->max_penetration_mm, (float)(max_penetration(ob, used, scene->dimensions) * 1000));
}

static int compare_time(const void *left, const void *right) {
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static int measure_rays(const BenchScene *scene, const BenchBox *boxes, void *world,
                        BenchOperations ops, BenchResult *r) {
    size_t count = scene->ray_count;
    BenchRay *rays = malloc(count * sizeof *rays);
    float *distances = malloc(count * sizeof *distances);
    int measured = 0;
    if (!rays || !distances) goto done;
    make_rays(scene, boxes, rays);
    for (size_t i = 0; i < count; ++i) distances[i] = NAN;
    if (!ops.cast(world, rays, distances, count)) goto done;
    for (size_t i = 0; i < count; ++i) distances[i] = NAN;
    double start = now_ms();
    if (!ops.cast(world, rays, distances, count)) goto done;
    r->total_ms = now_ms() - start;
    r->ns_per_ray = r->total_ms * 1e6 / (double)count;
    for (size_t i = 0; i < count; ++i) {
        float actual = distances[i], expected = rays[i].expected_distance;
        r->hit_count += isfinite(actual) && actual >= 0;
        r->ray_mismatches += !isfinite(actual) || (actual < 0) != (expected < 0)
            || fabsf(actual - expected) > 1e-3f;
    }
    r->passed = r->ray_mismatches == 0;
    measured = 1;
done:
    free(distances);
    free(rays);
    return measured;
}

int bench_measure(const BenchScene *scene, const BenchBox *boxes, int soak, void *world,
                  BenchOperations ops, BenchResult *r) {
    *r = (BenchResult){ 0 };
    if (scene->ray_count) return measure_rays(scene, boxes, world, ops, r);

    const size_t warmup = soak ? 300 : 120, ticks = soak ? 1800 : 300;
    const size_t end = warmup + ticks, tail_start = end - (soak ? 600 : 120);
    const size_t count = scene->box_count;
    int measured = 0;
    double *times = malloc(ticks * sizeof *times);
    BenchState *state = malloc(count * sizeof *state);
    BenchState *tail = malloc(count * sizeof *tail);
    OrientedBox *ob = malloc(count * sizeof *ob);
    if (!times || !state || !tail || !ob) goto done;

    r->alive_finite = scene->box_count - 1;
    r->min_awake = r->alive_finite;
    r->passed = 1;
    for (size_t tick = 1; tick <= end; ++tick) {
        double start = tick > warmup ? now_ms() : 0;
        if (!ops.step(world, 1.0f / 60.0f)) goto done;
        if (tick > warmup) {
            double ms = now_ms() - start;
            times[tick - warmup - 1] = ms;
            r->mean_ms += ms;
        }
        if (tick >= warmup && (tick - warmup) % 30 == 0) {
            ops.read(world, state, count);
            if (tick == tail_start) memcpy(tail, state, count * sizeof *tail);
            observe(scene, boxes, state, tick >= tail_start ? tail : NULL, ob, r);
        }
    }
    qsort(times, ticks, sizeof *times, compare_time);
    r->p50_ms = times[(ticks * 50 + 99) / 100 - 1];
    r->p99_ms = times[(ticks * 99 + 99) / 100 - 1];
    r->mean_ms /= (double)ticks;
    r->passed &= r->max_penetration_mm <= 10 && r->tail_drift_m <= 0.1f && r->max_top_drop_m <= 0.5f;
    measured = 1;
done:
    free(ob);
    free(tail);
    free(state);
    free(times);
    return measured;
}

static const char *json_bool(int value) { return value ? "true" : "false"; }

void bench_output_begin(int json, int soak) {
    if (json) {
        printf("{\"dt_hz\":60,\"warmup_ticks\":%d,\"measured_ticks\":%d,\"rows\":[\n",
               soak ? 300 : 120, soak ? 1800 : 300);
    } else {
        printf("60 Hz, %d warmup steps, %d timed steps. Raycasts use one untimed and one timed batch.\n\n",
               soak ? 300 : 120, soak ? 1800 : 300);
        puts("| Scenario | Engine | Threads | p50 ms | p99 ms | Mean ms | Top Y m | Tail drift m | Max penetration mm | Alive finite | Awake range | Ray total ms | ns/ray | Hits | Gate |");
        puts("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |");
    }
    fflush(stdout);
}

void bench_output_row(int json, int first, const BenchScene *s, const char *engine,
                      uint32_t threads, const BenchResult *r) {
    uint32_t dynamic = s->box_count - 1;
    if (json) {
        printf("%s{\"scenario\":\"%s\",\"engine\":\"%s\",\"threads\":%u,\"passed\":%s",
               first ? "" : ",\n", s->name, engine, threads, json_bool(r->passed));
        if (s->ray_count) {
            printf(",\"box_count\":%u,\"ray_count\":%u,\"total_ms\":%.6f,\"ns_per_ray\":%.3f,"
                   "\"hit_count\":%u,\"ray_mismatches\":%u",
                   s->box_count, s->ray_count, r->total_ms, r->ns_per_ray, r->hit_count, r->ray_mismatches);
        } else {
            printf(",\"dynamic_count\":%u,\"p50_ms\":%.6f,\"p99_ms\":%.6f,\"mean_ms\":%.6f,"
                   "\"max_penetration_mm\":%.6f,\"alive_finite\":%u,\"finite\":%s,"
                   "\"min_awake\":%u,\"max_awake\":%u,\"expected_awake\":%u",
                   dynamic, r->p50_ms, r->p99_ms, r->mean_ms, r->max_penetration_mm, r->alive_finite,
                   json_bool(r->alive_finite == dynamic), r->min_awake, r->max_awake, dynamic - s->sleeping);
            if (r->top_y != FLT_MAX)
                printf(",\"top_y\":%.6f,\"tail_drift_m\":%.6f,\"max_top_drop_m\":%.6f",
                       r->top_y, r->tail_drift_m, r->max_top_drop_m);
        }
        printf("}");
    } else {
        printf("| %s | %s | %u | ", s->name, engine, threads);
        if (s->ray_count) {
            printf("- | - | - | - | - | - | - | - | %.4f | %.2f | %u/%u | ",
                   r->total_ms, r->ns_per_ray, r->hit_count, s->ray_count);
        } else {
            printf("%.4f | %.4f | %.4f | ", r->p50_ms, r->p99_ms, r->mean_ms);
            if (r->top_y == FLT_MAX) printf("- | - | ");
            else printf("%.4f | %.4f | ", r->top_y, r->tail_drift_m);
            printf("%.4f | %u/%u | %u-%u | - | - | - | ", r->max_penetration_mm, r->alive_finite,
                   dynamic, r->min_awake, r->max_awake);
        }
        puts(r->passed ? "Pass |" : "Fail |");
    }
    fflush(stdout);
}

void bench_output_end(int json) {
    if (json) puts("\n]}");
    fflush(stdout);
}
