#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "internal.h"
#include <stdio.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif
static double now_ms(void) {
#ifdef _WIN32
    /* Only the serial driver samples this clock. */
    static LARGE_INTEGER frequency;
    if (!frequency.QuadPart && !QueryPerformanceFrequency(&frequency))
        abort();
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)frequency.QuadPart;
#else
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
        abort();
    return (double)now.tv_sec * 1000.0 + (double)now.tv_nsec / 1e6;
#endif
}

typedef struct {
    Quality quality;
    double p50, p99, mean, mutation, ns, first_ms;
    unsigned samples;
    const char *status;
    char reason[REASON_SIZE];
} Row;
static int compare_time(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static void summarize(Row *r, double *times, unsigned n) {
    qsort(times, n, sizeof(double), compare_time);
    r->samples = n;
    for (unsigned i = 0; i < n; i++)
        r->mean += times[i] / n;
    r->p50 = (times[n / 2] + times[(n - 1) / 2]) / 2;
    r->p99 = times[(99 * n - 1) / 100];
}
static int queries(const Scene *s, const Adapter *a, void *world, Row *r, unsigned batches) {
    const QueryBatch *batch = &s->fixture.queries;
    Hit *hits = calloc(BATCH, sizeof *hits);
    Expected *expected = calloc(BATCH, sizeof *expected);
    uint32_t *ids = calloc(BATCH * 16, sizeof *ids);
    double times[31];
    int ok = 0;
    if (!hits || !expected || !ids)
        goto done;
    query_oracle(s, expected);
    for (unsigned j = 0; j <= batches; j++) {
        for (unsigned i = 0; i < BATCH; i++)
            hits[i] = (Hit){.distance = NAN, .count = UINT32_MAX, .capacity = 16, .ids = ids + i * 16};
        double start = now_ms();
        if (!a->query(world, batch, hits))
            goto done;
        if (j)
            times[j - 1] = now_ms() - start;
        for (unsigned i = 0; i < BATCH; i++)
            if (!check_hit(expected + i, hits + i, batch->kind, &r->quality.error_mm))
                r->quality.mismatches++;
    }
    if (r->quality.mismatches)
        r->quality.failure = "query hit parity, distance or exact ID set mismatch";
    summarize(r, times, batches);
    r->ns = r->p50 * 1e6 / BATCH;
    ok = 1;
done:
    free(hits);
    free(ids);
    free(expected);
    return ok;
}
/* Both chain formulations use the same integration interval and step count. */
static unsigned tick_rate(Work work) {
    return work == JointChain || work == ArticulationChain ? 240 : 60;
}
Oracle *oracle_create_timed(const Scene *, unsigned warmup);
static int simulate(Scene *s, const Adapter *a, void *world, Row *r, int quick, int soak) {
    const float dt = 1.f / tick_rate(s->work);
    unsigned warm = soak ? 300 : quick ? 2 : 60;
    unsigned n = soak ? 1800 : quick ? 12 : 120;
    unsigned tail = soak ? 600 : quick ? 6 : 60;
    if (s->work == Rain && !quick)
        warm = 320;
    if (s->work == Tumbler && !quick && !soak)
        n = 720;
    if (s->work == DynamicWall)
        warm = 0; /* Include the initial impact. */
    if (s->work == Wall) {
        warm = 0;
        n = tail = 1;
    }
    if (s->work == BroadphaseChurn || s->work == WakeStorm) {
        warm = 0;
        n = s->work == BroadphaseChurn || quick ? 20 : 60;
        tail = n / 2;
    }
    if (s->work == JointChain || s->work == ArticulationChain) {
        warm = 0;
        n = 600;
        tail = 60;
    }
    if (s->work == SmallScene) {
        warm = 120;
        n = 1800;
        tail = 600;
    }
    if (s->work == IrregularTerrain || s->work == ConvexPolyPile) {
        warm = 0;
        n = quick ? 90 : soak ? 1800 : 300;
        tail = quick ? 15 : 60;
    }
    const Fixture *f = &s->fixture;
    Oracle *o = oracle_create_timed(s, warm);
    Hit *hits = f->queries.count ? calloc(f->queries.count, sizeof *hits) : NULL;
    State *states = calloc(f->body_count, sizeof *states);
    int ok = 0;
    unsigned changes = 0;
    double times[1800];
    Quality *q = &r->quality;
    if (s->work == Tumbler)
        q->moving = 1;
    if (!o || !states || (f->queries.count && !hits))
        goto done;
    if (s->work == WakeStorm) {
        if (!a->read(world, states, f->body_count)) {
            q->failure = "pre-event readback failed";
            goto failed;
        }
        observe(o, s, states, q, 0, 0, 0);
        if (q->failure)
            goto failed;
    }
    for (unsigned t = 1; t <= warm + n; t++) {
        for (unsigned i = 0; i < f->queries.count; i++)
            hits[i].distance = NAN;
        int count = commands(s, t);
        double start = now_ms();
        for (int i = 0; i < count; i++)
            if (!a->command(world, s->commands + i)) {
                q->failure = "tick command rejected";
                goto failed;
            }
        if (count && t > warm) {
            r->mutation += (now_ms() - start) * 1000;
            changes++;
        }
        if (!a->step(world, dt)) {
            q->failure = "step rejected, quarantine or update error";
            goto failed;
        }
        if (hits && !a->query(world, &f->queries, hits)) {
            q->failure = "post-step ray batch rejected";
            goto failed;
        }
        if (t > warm)
            times[t - warm - 1] = now_ms() - start;
        if (t == warm + 1)
            r->first_ms = times[0];
        memset(states, 0, sizeof *states * f->body_count);
        if (!a->read(world, states, f->body_count)) {
            q->failure = "body readback or live count mismatch";
            goto failed;
        }
        observe(o, s, states, q, t, t > warm + n - tail, t == warm + n);
        if (hits)
            check_churn(o, s, hits, q);
        if (s->work == BroadphaseChurn && (t == 1 || t % 5 == 0)) {
            if (!audit_flow(s, a, world, q, t)) {
                q->failure = "local overlap audit rejected";
                goto failed;
            }
            if (q->stale)
                q->failure = "stale or missing moving proxy";
        }
        if (s->work == Rain) {
            if (!audit(s, a, world, q)) {
                q->failure = "proxy enumeration failed";
                goto failed;
            }
            if (q->stale)
                q->failure = "stale or missing proxy";
        }
    }
    summarize(r, times, n);
    if (changes)
        r->mutation /= changes;
failed:
    ok = 1;
done:
    free(hits);
    free(states);
    oracle_free(o);
    return ok;
}
static void run(Row *r, const Scenario *scenario, const Adapter *a, unsigned threads, int quick, int soak,
                uint32_t preset) {
    Scene s;
    r->status = "failed_setup";
    if (!generate(&s, scenario)) {
        snprintf(r->reason, REASON_SIZE, "fixture construction failed");
        dispose(&s);
        return;
    }
    s.fixture.preset = preset;
    void *world = a->create(&s.fixture, threads, r->reason);
    if (!world) {
        if (!strncmp(r->reason, "missing:", 8))
            r->status = "missing";
        else if (!strncmp(r->reason, "partial:", 8))
            r->status = "partial";
        else if (!*r->reason)
            snprintf(r->reason, REASON_SIZE, "world construction failed");
    } else {
        unsigned batches = soak ? 31 : quick ? 3 : 9;
        int ok = scenario->work >= Rays ? queries(&s, a, world, r, batches)
                                        : simulate(&s, a, world, r, quick, soak);
        if (!ok)
            snprintf(r->reason, REASON_SIZE, "measurement allocation or query execution failed");
        else if (r->quality.failure) {
            r->status = "failed_quality";
            snprintf(r->reason, REASON_SIZE, "%s", r->quality.failure);
        } else
            r->status = "passed";
        a->destroy(world);
    }
    dispose(&s);
}
static void quoted(const char *p) {
    putchar('"');
    for (; *p; p++) {
        if (*p == '"' || *p == '\\')
            putchar('\\');
        putchar((unsigned char)*p < 32 ? ' ' : *p);
    }
    putchar('"');
}
static void output(const Row *r, const Scenario *s, const Adapter *a, unsigned threads, const char *profile,
                   int json, const char *preset) {
    const Quality *q = &r->quality;
    if (!json) {
        printf("| %s | %s | %u | %s | %s | %.4f | %.4f | %.2f | %s |\n", a->name, s->name, threads, preset,
               r->status, r->p50, r->p99, r->ns, r->reason);
        return;
    }
    printf("{\"version\":1,\"workload\":\"%s\",", s->work >= Rays ? "query" : "simulation");
    printf("\"engine\":\"%s\",\"dimension\":%u,\"scenario\":\"%s\",\"threads\":%u,\"preset\":\"%s\","
           "\"profile\":\"%s\",\"status\":\"%s\",\"samples\":%u,",
           a->name, s->dimension, s->name, threads, preset, profile, r->status, r->samples);
    if (s->work < Rays)
        printf("\"tick_hz\":%u,\"first_step_ms\":%.9g,", tick_rate(s->work), r->first_ms);
    printf("\"p50_ms\":%.9g,\"p99_ms\":%.9g,\"mean_ms\":%.9g,\"mutation_us\":%.9g,\"ns_per_query\":%.9g,",
           r->p50, r->p99, r->mean, r->mutation, r->ns);
    printf(
        "\"quality\":{\"peak_pen_mm\":%.9g,\"tail_pen_mm\":%.9g,\"drift_m\":%.9g,\"top_drop_m\":%.9g,"
        "\"awake\":%u,\"anchor_rms_mm\":%.9g,\"max_anchor_mm\":%.9g,\"escapes\":%u,\"moving_fraction\":%.9g,",
        q->peak_mm, q->tail_mm, q->drift, q->drop, q->awake, q->rms_mm, q->anchor_mm, q->escapes, q->moving);
    printf("\"momentum_y_kg_mps\":%.9g,\"max_energy_gain_j\":%.9g,", q->momentum_y, q->energy_gain);
    printf("\"final_max_height_m\":%.9g,\"final_max_speed_mps\":%.9g,", q->final_height, q->final_speed);
    printf("\"tunnels\":%u,\"impacts\":%u,\"normal_speed\":%.9g,\"stale_proxies\":%u,\"mismatches\":%u,\"max_"
           "error_mm\":%.9g},\"gate_reason\":",
           q->tunnels, q->impacts, q->speed, q->stale, q->mismatches, q->error_mm);
    quoted(r->reason);
    putchar('}');
}
static int eq(const char *a, const char *b) {
    return strcmp(a, b) == 0;
}
int benchmark_main(int argc, const char *const *argv, const Adapter *engines, size_t count) {
    const char *name = NULL, *engine = "all", *suite = "core", *preset = "default";
    int soak = 0, json = 0, quick = 0, first = 1, explicit_suite = 0;
    for (int i = 1; i < argc; i++) {
        if (eq(argv[i], "--json"))
            json = 1;
        else if (eq(argv[i], "--soak"))
            soak = 1;
        else if (eq(argv[i], "--quick"))
            quick = 1;
        else if (eq(argv[i], "--scenario") && i + 1 < argc)
            name = argv[++i];
        else if (eq(argv[i], "--engine") && i + 1 < argc)
            engine = argv[++i];
        else if (eq(argv[i], "--preset") && i + 1 < argc)
            preset = argv[++i];
        else if (eq(argv[i], "--suite") && i + 1 < argc) {
            suite = argv[++i];
            explicit_suite = 1;
        } else {
            fprintf(stderr,
                    "Usage: %s [--suite core|quick|queries|sim|extended|all] [--preset default|matched] "
                    "[--scenario NAME] [--engine NAME] [--quick | "
                    "--soak] [--json]\n",
                    argv[0]);
            return !eq(argv[i], "--help");
        }
    }
    if (name && !explicit_suite)
        suite = "all";
    quick |= eq(suite, "quick");
    if ((quick && soak) || (!eq(preset, "default") && !eq(preset, "matched")) ||
        (!eq(suite, "quick") && !eq(suite, "core") && !eq(suite, "queries") && !eq(suite, "sim") &&
         !eq(suite, "extended") && !eq(suite, "all"))) {
        fprintf(stderr, "Invalid profile, suite or preset\n");
        return 1;
    }
    if (json)
        puts("[");
    else
        puts("| Engine | Scenario | Threads | Preset | Status | p50 ms | p99 ms | ns/query | Reason "
             "|\n|---|---|---:|---|---|---:|---:|---:|---|");
    for (size_t i = 0; i < scenario_count; i++) {
        const Scenario *s = scenarios + i;
        if (((eq(suite, "core") || eq(suite, "quick")) && i >= CORE_COUNT) ||
            (eq(suite, "extended") && i < CORE_COUNT) || (name && !eq(name, s->name)) ||
            (eq(suite, "queries") && s->work < Rays) || (eq(suite, "sim") && s->work >= Rays))
            continue;
        for (size_t j = 0; j < count; j++) {
            const Adapter *a = engines + j;
            if (s->dimension != a->dimension || (!eq(engine, "all") && !eq(engine, a->name) &&
                                                 !(eq(engine, "rapier") && !strncmp(a->name, "rapier", 6))))
                continue;
            for (unsigned threads = 1; threads <= s->threads; threads *= 8) {
                Row r = {0};
                run(&r, s, a, threads, quick, soak, eq(preset, "matched") ? PresetMatched : PresetDefault);
                if (json && !first)
                    puts(",");
                first = 0;
                output(&r, s, a, threads, quick ? "quick" : soak ? "soak" : "core", json, preset);
                fflush(stdout);
            }
        }
    }
    if (json)
        puts("\n]");
    if (first)
        fprintf(stderr, "No matching engine and scenario\n");
    return first;
}
