#ifndef SWS_NV12_ALGO_H
#define SWS_NV12_ALGO_H

#include "../../core/hgt.h"
#include "sws_ref.h"

/* Inputs: y [H, W, 1] u8, uv [ceil(H/2), ceil(W/2), 2] u8 (NV12 planes).
 * Params: dst_w, dst_h, scaler (bicubic, bilinear, lanczos, ...), align (c|neon|mmx|native). */
typedef struct SwsState {
    SwsRefNv12 ref;
    int64_t y_dims[3], uv_dims[3];
} SwsState;

int sws_nv12_cpu_run(void *state, const HgtCase *c, HgtCpu *cpu, HgtTensorList *out, HgtProfile *p);
int sws_nv12_gpu_prepare(void *state, const HgtCase *c, HgtGpu *g, void **gstate, char *err, size_t err_len);
int sws_nv12_gpu_run(void *state, void *gstate, const HgtCase *c, HgtGpu *g, HgtTensorList *out, HgtProfile *p);
void sws_nv12_gpu_release(void *gstate, HgtGpu *g);

#endif
