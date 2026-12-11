/*
 * CPU: the extracted libswscale C path (sws_ref.c). Rows are independent within each pass,
 * so both passes are split across the pool; with --threads 1 this is exactly
 * sws_ref_nv12_scale(), i.e. what libswscale's C path does single-threaded.
 */
#include <stdlib.h>

#include "algo.h"

static const uint8_t kPb64[8] = { 64, 64, 64, 64, 64, 64, 64, 64 };

typedef struct Job {
    SwsRefNv12 *r;
    const uint8_t *src_y, *src_uv;
    uint8_t *dst_y, *dst_uv;
} Job;

static void hscale_luma(void *ctx, int64_t b, int64_t e)
{
    Job *j = ctx;
    SwsRefNv12 *r = j->r;
    for (int64_t y = b; y < e; y++)
        sws_ref_hscale8to15(r->tmp_y + y * r->dst_w, r->dst_w, j->src_y + y * r->src_w, r->h_lum.coeff, r->h_lum.pos,
                            r->h_lum.size);
}

static void hscale_chroma(void *ctx, int64_t b, int64_t e)
{
    Job *j = ctx;
    SwsRefNv12 *r = j->r;
    uint8_t *u = malloc(r->chr_src_w + 256), *v = malloc(r->chr_src_w + 256);
    for (int64_t y = b; y < e && u && v; y++) {
        sws_ref_nv12_to_uv(u, v, j->src_uv + y * r->chr_src_w * 2, r->chr_src_w);
        sws_ref_hscale8to15(r->tmp_u + y * r->chr_dst_w, r->chr_dst_w, u, r->h_chr.coeff, r->h_chr.pos, r->h_chr.size);
        sws_ref_hscale8to15(r->tmp_v + y * r->chr_dst_w, r->chr_dst_w, v, r->h_chr.coeff, r->h_chr.pos, r->h_chr.size);
    }
    free(u);
    free(v);
}

static void vscale_luma(void *ctx, int64_t b, int64_t e)
{
    Job *j = ctx;
    SwsRefNv12 *r = j->r;
    const int16_t *rows[256];
    for (int64_t y = b; y < e; y++) {
        for (int k = 0; k < r->v_lum.size; k++)
            rows[k] = r->tmp_y + (int64_t)(r->v_lum.pos[y] + k) * r->dst_w;
        uint8_t *dst = j->dst_y + y * r->dst_w;
        if (r->v_lum.size == 1)
            sws_ref_yuv2plane1_8(rows[0], dst, r->dst_w, kPb64, 0);
        else
            sws_ref_yuv2planeX_8(r->v_lum.coeff + y * r->v_lum.size, r->v_lum.size, rows, dst, r->dst_w, kPb64, 0);
    }
}

static void vscale_chroma(void *ctx, int64_t b, int64_t e)
{
    Job *j = ctx;
    SwsRefNv12 *r = j->r;
    const int16_t *ru[256], *rv[256];
    for (int64_t y = b; y < e; y++) {
        for (int k = 0; k < r->v_chr.size; k++) {
            ru[k] = r->tmp_u + (int64_t)(r->v_chr.pos[y] + k) * r->chr_dst_w;
            rv[k] = r->tmp_v + (int64_t)(r->v_chr.pos[y] + k) * r->chr_dst_w;
        }
        sws_ref_yuv2nv12cX(kPb64, r->v_chr.coeff + y * r->v_chr.size, r->v_chr.size, ru, rv,
                           j->dst_uv + y * r->chr_dst_w * 2, r->chr_dst_w);
    }
}

int sws_nv12_cpu_run(void *state, const HgtCase *c, HgtCpu *cpu, HgtTensorList *out, HgtProfile *p)
{
    SwsState *s = state;
    HgtTensor *oy = hgt_output(out, "y", HGT_U8, 3, s->y_dims);
    HgtTensor *ouv = hgt_output(out, "uv", HGT_U8, 3, s->uv_dims);
    if (!oy || !ouv)
        return -1;
    Job j = { &s->ref, hgt_input(c, "y")->data, hgt_input(c, "uv")->data, oy->data, ouv->data };

    double t0 = hgt_now_ms();
    hgt_parallel_for(cpu, s->ref.src_h, hscale_luma, &j);
    hgt_parallel_for(cpu, s->ref.chr_src_h, hscale_chroma, &j);
    double t1 = hgt_now_ms();
    hgt_parallel_for(cpu, s->ref.dst_h, vscale_luma, &j);
    hgt_parallel_for(cpu, s->ref.chr_dst_h, vscale_chroma, &j);
    hgt_prof_add(p, "hscale", t1 - t0);
    hgt_prof_add(p, "vscale", hgt_now_ms() - t1);
    return 0;
}
