#include <stdio.h>
#include <stdlib.h>

#include "algo.h"

static int init(const HgtCase *c, void **state, char *err, size_t err_len)
{
    const HgtTensor *x = hgt_input(c, "x"), *taps = hgt_input(c, "taps");
    if (!x || !taps || x->dtype != HGT_F32 || taps->dtype != HGT_F32 || x->ndim != 1 || taps->ndim != 1) {
        snprintf(err, err_len, "need f32 inputs x [N] and taps [K]");
        return -1;
    }
    Conv1dState *s = calloc(1, sizeof(*s));
    if (!s)
        return -1;
    s->n = (int)x->dims[0];
    s->k = (int)taps->dims[0];
    s->dims[0] = s->n;
    *state = s;
    return 0;
}

static void release(void *state)
{
    free(state);
}

const HgtAlgorithm hgt_algo_conv1d_f32 = {
    .name = "conv1d_f32",
    .description = "1-D FIR filter on float32 vectors (tolerance compare)",
    /* |y| can reach K (63) for inputs in [-1, 1]; FMA contraction moves the result by a few ulp. */
    .tolerance = { 1e-3, 1.0 },
    .init = init,
    .release = release,
    .cpu_run = conv1d_f32_cpu_run,
    .gpu_prepare = conv1d_f32_gpu_prepare,
    .gpu_run = conv1d_f32_gpu_run,
    .gpu_release = conv1d_f32_gpu_release,
};
