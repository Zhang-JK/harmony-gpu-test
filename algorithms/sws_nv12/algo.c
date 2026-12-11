#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "algo.h"

static const struct {
    const char *name;
    int flag;
} kScalers[] = {
    { "bicubic", SWS_REF_BICUBIC }, { "bilinear", SWS_REF_BILINEAR }, { "lanczos", SWS_REF_LANCZOS },
    { "area", SWS_REF_AREA },       { "point", SWS_REF_POINT },       { "bicublin", SWS_REF_BICUBLIN },
    { "spline", SWS_REF_SPLINE },   { "gauss", SWS_REF_GAUSS },       { "sinc", SWS_REF_SINC },
    { "x", SWS_REF_X },
};

static SwsRefCpu parse_align(const char *s)
{
    if (!strcmp(s, "neon"))
        return SWS_REF_CPU_NEON;
    if (!strcmp(s, "mmx"))
        return SWS_REF_CPU_MMX;
    if (!strcmp(s, "native")) {
#if defined(__aarch64__)
        return SWS_REF_CPU_NEON;
#endif
    }
    return SWS_REF_CPU_C;
}

static int init(const HgtCase *c, void **state, char *err, size_t err_len)
{
    const HgtTensor *y = hgt_input(c, "y"), *uv = hgt_input(c, "uv");
    if (!y || !uv || y->dtype != HGT_U8 || uv->dtype != HGT_U8 || hgt_dim(y, 2) != 1 || hgt_dim(uv, 2) != 2) {
        snprintf(err, err_len, "need u8 inputs y [H,W,1] and uv [H/2,W/2,2]");
        return -1;
    }
    int w = (int)y->dims[1], h = (int)y->dims[0];
    if (uv->dims[0] != (h + 1) / 2 || uv->dims[1] != (w + 1) / 2) {
        snprintf(err, err_len, "uv is %lldx%lld, expected %dx%d", (long long)uv->dims[0], (long long)uv->dims[1],
                 (h + 1) / 2, (w + 1) / 2);
        return -1;
    }
    SwsRefOptions o;
    sws_ref_default_options(&o);
    const char *scaler = hgt_param_str(c, "scaler", "bicubic");
    o.flags = 0;
    for (size_t i = 0; i < sizeof(kScalers) / sizeof(kScalers[0]); i++)
        if (!strcmp(scaler, kScalers[i].name))
            o.flags = kScalers[i].flag;
    if (!o.flags) {
        snprintf(err, err_len, "unknown scaler %s", scaler);
        return -1;
    }
    o.cpu = parse_align(hgt_param_str(c, "align", "native"));

    SwsState *s = calloc(1, sizeof(*s));
    int dw = (int)hgt_param_int(c, "dst_w", w), dh = (int)hgt_param_int(c, "dst_h", h);
    if (!s || sws_ref_nv12_init(&s->ref, w, h, dw, dh, &o) < 0) {
        snprintf(err, err_len, "sws_ref_nv12_init(%dx%d -> %dx%d, %s) failed", w, h, dw, dh, scaler);
        free(s);
        return -1;
    }
    s->y_dims[0] = dh;
    s->y_dims[1] = dw;
    s->y_dims[2] = 1;
    s->uv_dims[0] = s->ref.chr_dst_h;
    s->uv_dims[1] = s->ref.chr_dst_w;
    s->uv_dims[2] = 2;
    *state = s;
    return 0;
}

static void release(void *state)
{
    SwsState *s = state;
    sws_ref_nv12_free(&s->ref);
    free(s);
}

const HgtAlgorithm hgt_algo_sws_nv12 = {
    .name = "sws_nv12",
    .description = "libswscale NV12->NV12 rescale (C path extracted from ohos_ffmpeg), bit-exact",
    .tolerance = { 0, 0 },
    .init = init,
    .release = release,
    .cpu_run = sws_nv12_cpu_run,
    .gpu_prepare = sws_nv12_gpu_prepare,
    .gpu_run = sws_nv12_gpu_run,
    .gpu_release = sws_nv12_gpu_release,
};
