#include <stdlib.h>

#include "algo.h"

HGT_DECLARE_KERNELS(conv1d_f32);

typedef struct GpuState {
    HgtKernel *k;
    HgtBuf *x, *taps, *y;
} GpuState;

int conv1d_f32_gpu_prepare(void *state, const HgtCase *c, HgtGpu *g, void **gstate, char *err, size_t err_len)
{
    (void)c;
    (void)err;
    (void)err_len;
    Conv1dState *s = state;
    GpuState *d = calloc(1, sizeof(*d));
    if (!d)
        return -1;
    *gstate = d;
    d->k = hgt_gpu_kernel(g, &hgt_kernels_conv1d_f32, "conv1d");
    d->x = hgt_gpu_alloc(g, sizeof(float) * s->n, HGT_MEM_READ);
    d->taps = hgt_gpu_alloc(g, sizeof(float) * s->k, HGT_MEM_READ);
    d->y = hgt_gpu_alloc(g, sizeof(float) * s->n, HGT_MEM_WRITE);
    return d->k && d->x && d->taps && d->y ? 0 : -1;
}

int conv1d_f32_gpu_run(void *state, void *gstate, const HgtCase *c, HgtGpu *g, HgtTensorList *out, HgtProfile *p)
{
    Conv1dState *s = state;
    GpuState *d = gstate;
    HgtTensor *y = hgt_output(out, "y", HGT_F32, 1, s->dims);
    const HgtTensor *x = hgt_input(c, "x"), *taps = hgt_input(c, "taps");
    if (!y)
        return -1;
    int rc = hgt_gpu_write(g, d->x, x->data, x->bytes, p) | hgt_gpu_write(g, d->taps, taps->data, taps->bytes, p);
    rc |= hgt_gpu_arg_buf(d->k, 0, d->x) | hgt_gpu_arg_buf(d->k, 1, d->taps) | hgt_gpu_arg_buf(d->k, 2, d->y);
    rc |= HGT_ARG(d->k, 3, s->n) | HGT_ARG(d->k, 4, s->k);
    rc |= hgt_gpu_launch(g, d->k, 1, (size_t[]){ (size_t)s->n }, NULL);
    rc |= hgt_gpu_finish(g, p);
    rc |= hgt_gpu_read(g, d->y, y->data, y->bytes, p);
    return rc ? -1 : 0;
}

void conv1d_f32_gpu_release(void *gstate, HgtGpu *g)
{
    GpuState *d = gstate;
    hgt_gpu_free(g, d->x);
    hgt_gpu_free(g, d->taps);
    hgt_gpu_free(g, d->y);
    free(d);
}
