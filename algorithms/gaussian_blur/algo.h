#ifndef GAUSSIAN_BLUR_ALGO_H
#define GAUSSIAN_BLUR_ALGO_H

#include "../../core/hgt.h"

/*
 * Separable Gaussian blur of src [H, W, C] u8, clamp-to-edge borders.
 * Integer arithmetic so CPU and GPU are bit-exact:
 *   weights   Q14, summing to exactly 1 << 14
 *   pass 1    tmp = (sum_k w[k] * src + (1 << 5)) >> 6         -> u16, Q8
 *   pass 2    dst = clamp((sum_k w[k] * tmp + (1 << 21)) >> 22) -> u8
 * Params: radius (taps = 2 * radius + 1), sigma (0 = OpenCV's default for the size).
 */
#define GB_MAX_RADIUS 32

typedef struct GbState {
    int w, h, ch, radius;
    int32_t weights[2 * GB_MAX_RADIUS + 1];
    int64_t dims[3];
    uint16_t *tmp; /* CPU intermediate, [H, W, C] */
} GbState;

int gaussian_blur_cpu_run(void *state, const HgtCase *c, HgtCpu *cpu, HgtTensorList *out, HgtProfile *p);
int gaussian_blur_gpu_prepare(void *state, const HgtCase *c, HgtGpu *g, void **gstate, char *err, size_t err_len);
int gaussian_blur_gpu_run(void *state, void *gstate, const HgtCase *c, HgtGpu *g, HgtTensorList *out,
                          HgtProfile *p);
void gaussian_blur_gpu_release(void *gstate, HgtGpu *g);

#endif
