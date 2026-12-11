#ifndef CONV1D_F32_ALGO_H
#define CONV1D_F32_ALGO_H

#include "../../core/hgt.h"

/*
 * 1-D FIR on float32: y[i] = sum_k taps[k] * x[clamp(i + k - K/2, 0, N-1)], K = len(taps).
 * Both sides accumulate in the same order, but the GPU compiler may contract into FMA, so
 * the result is compared with a tolerance rather than bit-exactly.
 */
typedef struct Conv1dState {
    int n, k;
    int64_t dims[1];
} Conv1dState;

int conv1d_f32_cpu_run(void *state, const HgtCase *c, HgtCpu *cpu, HgtTensorList *out, HgtProfile *p);
int conv1d_f32_gpu_prepare(void *state, const HgtCase *c, HgtGpu *g, void **gstate, char *err, size_t err_len);
int conv1d_f32_gpu_run(void *state, void *gstate, const HgtCase *c, HgtGpu *g, HgtTensorList *out, HgtProfile *p);
void conv1d_f32_gpu_release(void *gstate, HgtGpu *g);

#endif
