#ifndef FRAME_ABSDIFF_ALGO_H
#define FRAME_ABSDIFF_ALGO_H

#include "../../core/hgt.h"

typedef struct AbsdiffState {
    int frames, rows, row_bytes; /* frames = T - 1 output frames */
    int64_t frame_bytes;
    int64_t dims[4];
} AbsdiffState;

int frame_absdiff_cpu_run(void *state, const HgtCase *c, HgtCpu *cpu, HgtTensorList *out, HgtProfile *p);
int frame_absdiff_gpu_prepare(void *state, const HgtCase *c, HgtGpu *g, void **gstate, char *err, size_t err_len);
int frame_absdiff_gpu_run(void *state, void *gstate, const HgtCase *c, HgtGpu *g, HgtTensorList *out,
                          HgtProfile *p);
void frame_absdiff_gpu_release(void *gstate, HgtGpu *g);

#endif
