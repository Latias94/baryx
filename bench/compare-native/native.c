#include "native.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int native_main(int argc, char **argv, const NativeEngine *engine) {
    int json = 0, soak = 0, first = 1, ran = 0, status = 0;
    const char *scenario = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--json") == 0) json = 1;
        else if (strcmp(argv[i], "--soak") == 0) soak = 1;
        else if (strcmp(argv[i], "--scenario") == 0 && i + 1 < argc) scenario = argv[++i];
        else {
            printf("Usage: %s [--scenario NAME] [--soak] [--json]\n", argv[0]);
            return strcmp(argv[i], "--help") != 0 && strcmp(argv[i], "-h") != 0;
        }
    }

    size_t count;
    const BenchScene *scenes = bench_scenes(&count);
    bench_output_begin(json, soak);
    for (size_t i = 0; i < count; ++i) {
        const BenchScene *scene = &scenes[i];
        if (scene->dimensions != engine->dimensions || (scenario && strcmp(scenario, scene->name))) continue;
        ran = 1;
        BenchBox *boxes = malloc(scene->box_count * sizeof *boxes);
        if (!boxes) { status = 1; break; }
        bench_boxes(scene, boxes);
        for (uint32_t threads = 1; threads <= scene->max_threads; threads *= 8) {
            fprintf(stderr, "%s %s %uT\n", engine->label, scene->name, threads);
            void *world = engine->create(scene, boxes, threads);
            if (!world) {
                fprintf(stderr, "world creation failed\n");
                status = 1;
                continue;
            }
            BenchResult result;
            if (bench_measure(scene, boxes, soak, world, engine->operations, &result)) {
                bench_output_row(json, first, scene, engine->label, threads, &result);
                first = 0;
                if (!result.passed && status == 0) status = 2;
            } else {
                fprintf(stderr, "measurement failed\n");
                status = 1;
            }
            engine->destroy(world);
        }
        free(boxes);
    }
    bench_output_end(json);
    if (!ran) {
        fprintf(stderr, "no matching scenario for %s\n", engine->label);
        return 1;
    }
    return status;
}
