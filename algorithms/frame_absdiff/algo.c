/*
 * Temporal difference of a video: diff[t] = |video[t + 1] - video[t]|, video [T, H, W, C] u8.
 * Purely memory-bound; a reference point for how much host<->device copies cost on a device.
 */
#include <stdio.h>
#include <stdlib.h>

#include "algo.h"

static int init(const HgtCase *c, void **state, char *err, size_t err_len)
{
    const HgtTensor *v = hgt_input(c, "video");
    if (!v || v->dtype != HGT_U8 || v->ndim != 4 || v->dims[0] < 2) {
        snprintf(err, err_len, "need u8 input video [T,H,W,C] with T >= 2");
        return -1;
    }
    AbsdiffState *s = calloc(1, sizeof(*s));
    if (!s)
        return -1;
    s->frames = (int)v->dims[0] - 1;
    s->frame_bytes = (int64_t)v->dims[1] * v->dims[2] * v->dims[3];
    s->row_bytes = (int)(v->dims[2] * v->dims[3]);
    s->rows = (int)v->dims[1];
    s->dims[0] = s->frames;
    for (int i = 1; i < 4; i++)
        s->dims[i] = v->dims[i];
    *state = s;
    return 0;
}

static void release(void *state)
{
    free(state);
}

const HgtAlgorithm hgt_algo_frame_absdiff = {
    .name = "frame_absdiff",
    .description = "|frame[t+1] - frame[t]| over a u8 video [T,H,W,C], memory-bound, bit-exact",
    .tolerance = { 0, 0 },
    .init = init,
    .release = release,
    .cpu_run = frame_absdiff_cpu_run,
    .gpu_prepare = frame_absdiff_gpu_prepare,
    .gpu_run = frame_absdiff_gpu_run,
    .gpu_release = frame_absdiff_gpu_release,
};
