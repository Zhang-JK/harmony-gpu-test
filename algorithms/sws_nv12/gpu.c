/* GPU: the four kernels in kernels.cl, fed with the same filter tables as the CPU path. */
#include <stdlib.h>

#include "algo.h"

HGT_DECLARE_KERNELS(sws_nv12);

typedef struct Filter {
    HgtBuf *coeff, *pos;
} Filter;

typedef struct GpuState {
    HgtKernel *hluma, *hchroma, *vluma, *vchroma;
    HgtBuf *src_y, *src_uv, *tmp_y, *tmp_u, *tmp_v, *dst_y, *dst_uv;
    Filter h_lum, h_chr, v_lum, v_chr;
} GpuState;

static int upload_filter(HgtGpu *g, Filter *d, const SwsRefFilter *f)
{
    size_t cb = sizeof(int16_t) * (size_t)f->dst_len * f->size, pb = sizeof(int32_t) * (size_t)f->dst_len;
    d->coeff = hgt_gpu_alloc(g, cb, HGT_MEM_READ);
    d->pos = hgt_gpu_alloc(g, pb, HGT_MEM_READ);
    if (!d->coeff || !d->pos)
        return -1;
    return hgt_gpu_write(g, d->coeff, f->coeff, cb, NULL) | hgt_gpu_write(g, d->pos, f->pos, pb, NULL);
}

int sws_nv12_gpu_prepare(void *state, const HgtCase *c, HgtGpu *g, void **gstate, char *err, size_t err_len)
{
    (void)c;
    (void)err;
    (void)err_len;
    SwsState *s = state;
    const SwsRefNv12 *r = &s->ref;
    GpuState *d = calloc(1, sizeof(*d));
    if (!d)
        return -1;
    *gstate = d;
    d->hluma = hgt_gpu_kernel(g, &hgt_kernels_sws_nv12, "hscale_luma");
    d->hchroma = hgt_gpu_kernel(g, &hgt_kernels_sws_nv12, "hscale_chroma");
    d->vluma = hgt_gpu_kernel(g, &hgt_kernels_sws_nv12, "vscale_luma");
    d->vchroma = hgt_gpu_kernel(g, &hgt_kernels_sws_nv12, "vscale_chroma");
    d->src_y = hgt_gpu_alloc(g, (size_t)r->src_w * r->src_h, HGT_MEM_READ);
    d->src_uv = hgt_gpu_alloc(g, (size_t)r->chr_src_w * 2 * r->chr_src_h, HGT_MEM_READ);
    d->tmp_y = hgt_gpu_alloc(g, sizeof(int16_t) * (size_t)r->dst_w * r->src_h, HGT_MEM_RW);
    d->tmp_u = hgt_gpu_alloc(g, sizeof(int16_t) * (size_t)r->chr_dst_w * r->chr_src_h, HGT_MEM_RW);
    d->tmp_v = hgt_gpu_alloc(g, sizeof(int16_t) * (size_t)r->chr_dst_w * r->chr_src_h, HGT_MEM_RW);
    d->dst_y = hgt_gpu_alloc(g, (size_t)r->dst_w * r->dst_h, HGT_MEM_WRITE);
    d->dst_uv = hgt_gpu_alloc(g, (size_t)r->chr_dst_w * 2 * r->chr_dst_h, HGT_MEM_WRITE);
    if (!d->hluma || !d->hchroma || !d->vluma || !d->vchroma || !d->src_y || !d->src_uv || !d->tmp_y || !d->tmp_u ||
        !d->tmp_v || !d->dst_y || !d->dst_uv)
        return -1;
    if (upload_filter(g, &d->h_lum, &r->h_lum) || upload_filter(g, &d->h_chr, &r->h_chr) ||
        upload_filter(g, &d->v_lum, &r->v_lum) || upload_filter(g, &d->v_chr, &r->v_chr))
        return -1;
    return 0;
}

int sws_nv12_gpu_run(void *state, void *gstate, const HgtCase *c, HgtGpu *g, HgtTensorList *out, HgtProfile *p)
{
    SwsState *s = state;
    GpuState *d = gstate;
    const SwsRefNv12 *r = &s->ref;
    const HgtTensor *iy = hgt_input(c, "y"), *iuv = hgt_input(c, "uv");
    HgtTensor *oy = hgt_output(out, "y", HGT_U8, 3, s->y_dims);
    HgtTensor *ouv = hgt_output(out, "uv", HGT_U8, 3, s->uv_dims);
    int src_uv_row = r->chr_src_w * 2, dst_uv_row = r->chr_dst_w * 2;
    int rc = 0;
    if (!oy || !ouv)
        return -1;

    rc |= hgt_gpu_write(g, d->src_y, iy->data, iy->bytes, p);
    rc |= hgt_gpu_write(g, d->src_uv, iuv->data, iuv->bytes, p);

    HgtKernel *k = d->hluma;
    rc |= hgt_gpu_arg_buf(k, 0, d->src_y) | HGT_ARG(k, 1, r->src_w) | HGT_ARG(k, 2, r->src_h);
    rc |= hgt_gpu_arg_buf(k, 3, d->tmp_y) | HGT_ARG(k, 4, r->dst_w) | hgt_gpu_arg_buf(k, 5, d->h_lum.coeff);
    rc |= hgt_gpu_arg_buf(k, 6, d->h_lum.pos) | HGT_ARG(k, 7, r->h_lum.size);
    rc |= hgt_gpu_launch(g, k, 2, (size_t[]){ r->dst_w, r->src_h }, NULL);

    k = d->hchroma;
    rc |= hgt_gpu_arg_buf(k, 0, d->src_uv) | HGT_ARG(k, 1, src_uv_row) | HGT_ARG(k, 2, r->chr_src_h);
    rc |= hgt_gpu_arg_buf(k, 3, d->tmp_u) | hgt_gpu_arg_buf(k, 4, d->tmp_v) | HGT_ARG(k, 5, r->chr_dst_w);
    rc |= hgt_gpu_arg_buf(k, 6, d->h_chr.coeff) | hgt_gpu_arg_buf(k, 7, d->h_chr.pos) | HGT_ARG(k, 8, r->h_chr.size);
    rc |= hgt_gpu_launch(g, k, 2, (size_t[]){ r->chr_dst_w, r->chr_src_h }, NULL);

    k = d->vluma;
    rc |= hgt_gpu_arg_buf(k, 0, d->tmp_y) | HGT_ARG(k, 1, r->dst_w) | HGT_ARG(k, 2, r->dst_h);
    rc |= hgt_gpu_arg_buf(k, 3, d->dst_y) | HGT_ARG(k, 4, r->dst_w) | hgt_gpu_arg_buf(k, 5, d->v_lum.coeff);
    rc |= hgt_gpu_arg_buf(k, 6, d->v_lum.pos) | HGT_ARG(k, 7, r->v_lum.size);
    rc |= hgt_gpu_launch(g, k, 2, (size_t[]){ r->dst_w, r->dst_h }, NULL);

    k = d->vchroma;
    rc |= hgt_gpu_arg_buf(k, 0, d->tmp_u) | hgt_gpu_arg_buf(k, 1, d->tmp_v) | HGT_ARG(k, 2, r->chr_dst_w);
    rc |= HGT_ARG(k, 3, r->chr_dst_h) | hgt_gpu_arg_buf(k, 4, d->dst_uv) | HGT_ARG(k, 5, dst_uv_row);
    rc |= hgt_gpu_arg_buf(k, 6, d->v_chr.coeff) | hgt_gpu_arg_buf(k, 7, d->v_chr.pos) | HGT_ARG(k, 8, r->v_chr.size);
    rc |= hgt_gpu_launch(g, k, 2, (size_t[]){ r->chr_dst_w, r->chr_dst_h }, NULL);

    rc |= hgt_gpu_finish(g, p);
    rc |= hgt_gpu_read(g, d->dst_y, oy->data, oy->bytes, p);
    rc |= hgt_gpu_read(g, d->dst_uv, ouv->data, ouv->bytes, p);
    return rc ? -1 : 0;
}

void sws_nv12_gpu_release(void *gstate, HgtGpu *g)
{
    GpuState *d = gstate;
    HgtBuf *bufs[] = { d->src_y, d->src_uv, d->tmp_y, d->tmp_u, d->tmp_v, d->dst_y, d->dst_uv,
                       d->h_lum.coeff, d->h_lum.pos, d->h_chr.coeff, d->h_chr.pos, d->v_lum.coeff,
                       d->v_lum.pos, d->v_chr.coeff, d->v_chr.pos };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++)
        hgt_gpu_free(g, bufs[i]);
    free(d);
}
