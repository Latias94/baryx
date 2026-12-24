#ifndef BARYX_COMPARE_NATIVE_H
#define BARYX_COMPARE_NATIVE_H

#include "protocol.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *label;
    uint32_t dimensions;
    void *(*create)(const BenchScene *, const BenchBox *, uint32_t threads);
    void (*destroy)(void *world);
    BenchOperations operations;
} NativeEngine;

int native_main(int argc, char **argv, const NativeEngine *engine);

#ifdef __cplusplus
}
#endif

#endif
