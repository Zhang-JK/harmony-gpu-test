#include <stdlib.h>

#include "algo.h"

HGT_DECLARE_KERNELS(frame_absdiff);

typedef struct GpuState {
    HgtKernel *k;
    HgtBuf *in, *out;
} GpuState;

int frame_absdiff_gpu_prepare(void *state, const HgtCase *c, HgtGpu *g, void **gstate, char *err, size_t err_len)
{
    (void)err;
    (void)err_len;
    AbsdiffState *s = state;
    GpuState *d = calloc(1, sizeof(*d));
    if (!d)
        return -1;
    *gstate = d;
    d->k = hgt_gpu_kernel(g, &hgt_kernels_frame_absdiff, "absdiff");
    d->in = hgt_gpu_alloc(g, hgt_input(c, "video")->bytes, HGT_MEM_READ);
    d->out = hgt_gpu_alloc(g, (size_t)(s->frames * s->frame_bytes), HGT_MEM_WRITE);
    return d->k && d->in && d->out ? 0 : -1;
}

int frame_absdiff_gpu_run(void *state, void *gstate, const HgtCase *c, HgtGpu *g, HgtTensorList *out,
                          HgtProfile *p)
{
    AbsdiffState *s = state;
    GpuState *d = gstate;
    const HgtTensor *in = hgt_input(c, "video");
    HgtTensor *o = hgt_output(out, "diff", HGT_U8, 4, s->dims);
    if (!o)
        return -1;
    int rc = hgt_gpu_write(g, d->in, in->data, in->bytes, p);
    rc |= hgt_gpu_arg_buf(d->k, 0, d->in) | hgt_gpu_arg_buf(d->k, 1, d->out);
    rc |= HGT_ARG(d->k, 2, s->row_bytes) | HGT_ARG(d->k, 3, s->rows) | HGT_ARG(d->k, 4, s->frames);
    rc |= HGT_ARG(d->k, 5, s->frame_bytes);
    rc |= hgt_gpu_launch(g, d->k, 2, (size_t[]){ (size_t)s->row_bytes, (size_t)s->frames * s->rows }, NULL);
    rc |= hgt_gpu_finish(g, p);
    rc |= hgt_gpu_read(g, d->out, o->data, o->bytes, p);
    return rc ? -1 : 0;
}

void frame_absdiff_gpu_release(void *gstate, HgtGpu *g)
{
    GpuState *d = gstate;
    hgt_gpu_free(g, d->in);
    hgt_gpu_free(g, d->out);
    free(d);
}
