#include <stdlib.h>

#include "algo.h"

HGT_DECLARE_KERNELS(gaussian_blur);

typedef struct GpuState {
    HgtKernel *kh, *kv;
    HgtBuf *src, *tmp, *dst, *weights;
} GpuState;

int gaussian_blur_gpu_prepare(void *state, const HgtCase *c, HgtGpu *g, void **gstate, char *err, size_t err_len)
{
    (void)c;
    (void)err;
    (void)err_len;
    GbState *s = state;
    GpuState *d = calloc(1, sizeof(*d));
    if (!d)
        return -1;
    *gstate = d;
    size_t n = (size_t)s->w * s->h * s->ch;
    d->kh = hgt_gpu_kernel(g, &hgt_kernels_gaussian_blur, "blur_h");
    d->kv = hgt_gpu_kernel(g, &hgt_kernels_gaussian_blur, "blur_v");
    d->src = hgt_gpu_alloc(g, n, HGT_MEM_READ);
    d->tmp = hgt_gpu_alloc(g, n * sizeof(uint16_t), HGT_MEM_RW);
    d->dst = hgt_gpu_alloc(g, n, HGT_MEM_WRITE);
    d->weights = hgt_gpu_alloc(g, sizeof(s->weights), HGT_MEM_READ);
    if (!d->kh || !d->kv || !d->src || !d->tmp || !d->dst || !d->weights)
        return -1;
    return hgt_gpu_write(g, d->weights, s->weights, sizeof(s->weights), NULL);
}

int gaussian_blur_gpu_run(void *state, void *gstate, const HgtCase *c, HgtGpu *g, HgtTensorList *out,
                          HgtProfile *p)
{
    GbState *s = state;
    GpuState *d = gstate;
    const HgtTensor *src = hgt_input(c, "src");
    HgtTensor *dst = hgt_output(out, "dst", HGT_U8, 3, s->dims);
    if (!dst)
        return -1;
    size_t global[2] = { (size_t)s->w, (size_t)s->h };
    int rc = hgt_gpu_write(g, d->src, src->data, src->bytes, p);
    for (int pass = 0; pass < 2; pass++) {
        HgtKernel *k = pass ? d->kv : d->kh;
        rc |= hgt_gpu_arg_buf(k, 0, pass ? d->tmp : d->src) | hgt_gpu_arg_buf(k, 1, pass ? d->dst : d->tmp);
        rc |= HGT_ARG(k, 2, s->w) | HGT_ARG(k, 3, s->h) | HGT_ARG(k, 4, s->ch);
        rc |= hgt_gpu_arg_buf(k, 5, d->weights) | HGT_ARG(k, 6, s->radius);
        rc |= hgt_gpu_launch(g, k, 2, global, NULL);
    }
    rc |= hgt_gpu_finish(g, p);
    rc |= hgt_gpu_read(g, d->dst, dst->data, dst->bytes, p);
    return rc ? -1 : 0;
}

void gaussian_blur_gpu_release(void *gstate, HgtGpu *g)
{
    GpuState *d = gstate;
    hgt_gpu_free(g, d->src);
    hgt_gpu_free(g, d->tmp);
    hgt_gpu_free(g, d->dst);
    hgt_gpu_free(g, d->weights);
    free(d);
}
