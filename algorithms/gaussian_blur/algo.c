#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "algo.h"

static int init(const HgtCase *c, void **state, char *err, size_t err_len)
{
    const HgtTensor *src = hgt_input(c, "src");
    if (!src || src->dtype != HGT_U8 || src->ndim < 2 || src->ndim > 3) {
        snprintf(err, err_len, "need u8 input src [H,W] or [H,W,C]");
        return -1;
    }
    int radius = (int)hgt_param_int(c, "radius", 2);
    if (radius < 0 || radius > GB_MAX_RADIUS) {
        snprintf(err, err_len, "radius must be in [0, %d]", GB_MAX_RADIUS);
        return -1;
    }
    double sigma = hgt_param_double(c, "sigma", 0);
    if (sigma <= 0)
        sigma = 0.3 * (radius - 1) + 0.8;

    GbState *s = calloc(1, sizeof(*s));
    if (!s)
        return -1;
    s->h = (int)src->dims[0];
    s->w = (int)src->dims[1];
    s->ch = (int)hgt_dim(src, 2);
    s->radius = radius;
    s->dims[0] = s->h;
    s->dims[1] = s->w;
    s->dims[2] = s->ch;

    double f[2 * GB_MAX_RADIUS + 1], sum = 0;
    for (int k = -radius; k <= radius; k++)
        sum += f[k + radius] = exp(-(k * k) / (2 * sigma * sigma));
    int total = 0;
    for (int k = 0; k <= 2 * radius; k++)
        total += s->weights[k] = (int32_t)lround(f[k] / sum * (1 << 14));
    s->weights[radius] += (1 << 14) - total; /* make the taps sum to exactly 1.0 */

    s->tmp = malloc(sizeof(uint16_t) * (size_t)s->w * s->h * s->ch);
    if (!s->tmp) {
        free(s);
        return -1;
    }
    *state = s;
    return 0;
}

static void release(void *state)
{
    GbState *s = state;
    free(s->tmp);
    free(s);
}

const HgtAlgorithm hgt_algo_gaussian_blur = {
    .name = "gaussian_blur",
    .description = "separable Gaussian blur, u8 [H,W,C], fixed-point, bit-exact",
    .tolerance = { 0, 0 },
    .init = init,
    .release = release,
    .cpu_run = gaussian_blur_cpu_run,
    .gpu_prepare = gaussian_blur_gpu_prepare,
    .gpu_run = gaussian_blur_gpu_run,
    .gpu_release = gaussian_blur_gpu_release,
};
