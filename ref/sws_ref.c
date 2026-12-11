/*
 * Standalone extraction of the libswscale (ohos_ffmpeg ohos-n8.0) C path for NV12 -> NV12 rescale.
 *
 * initFilter() is libswscale/utils.c:initFilter() with the srcFilter/dstFilter, AltiVec and
 * LoongArch branches removed. The per-frame primitives are copied from swscale.c
 * (hScale8To15_c), input.c (nvXXtoUV_c), output.c (yuv2planeX_8_c, yuv2plane1_8_c,
 * yuv2nv12cX_c); sws_ref_nv12_scale() replays what the legacy slice pipeline
 * (hscale.c + vscale.c) does for this format pair.
 *
 * This file is part of FFmpeg-derived code and is licensed LGPL-2.1-or-later.
 */
#include "sws_ref.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define FFABS(a) ((a) >= 0 ? (a) : (-(a)))
#define FFMIN(a, b) ((a) > (b) ? (b) : (a))
#define FFMAX(a, b) ((a) > (b) ? (a) : (b))
#define ROUNDED_DIV(a, b) (((a) >= 0 ? (a) + ((b) >> 1) : (a) - ((b) >> 1)) / (b))
#define AV_CEIL_RSHIFT(a, b) (-((-(a)) >> (b)))

#define MAX_FILTER_SIZE 256 /* SWS_MAX_FILTER_SIZE from configure */
#define APCK_SIZE 16        /* 64-bit build without SWS_ACCURATE_RND */
#define SWS_MAX_REDUCE_CUTOFF 0.002
#define SWS_FAST_BILINEAR 1

static const uint8_t sws_pb_64[8] = { 64, 64, 64, 64, 64, 64, 64, 64 };

static int av_log2_u(unsigned v)
{
    int n = 0;
    while (v >>= 1)
        n++;
    return n;
}

static uint8_t av_clip_uint8(int a)
{
    if (a & (~0xFF))
        return (uint8_t)((~a) >> 31);
    return (uint8_t)a;
}

static double getSplineCoeff(double a, double b, double c, double d, double dist)
{
    if (dist <= 1.0)
        return ((d * dist + c) * dist + b) * dist + a;
    else
        return getSplineCoeff(0.0, b + 2.0 * c + 3.0 * d, c + 3.0 * d, -b - 3.0 * c - 6.0 * d, dist - 1.0);
}

static int get_local_pos(int chr_subsample, int pos)
{
    if (pos == -1 || pos <= -513)
        pos = (128 << chr_subsample) - 128;
    pos += 128;
    return pos >> chr_subsample;
}

typedef struct {
    int flag;
    int size_factor;
} ScaleAlgorithm;

static const ScaleAlgorithm scale_algorithms[] = {
    { SWS_REF_AREA, 1 },     { SWS_REF_BICUBIC, 4 }, { SWS_REF_BICUBLIN, -1 }, { SWS_REF_BILINEAR, 2 },
    { SWS_FAST_BILINEAR, -1 }, { SWS_REF_GAUSS, 8 },  { SWS_REF_LANCZOS, -1 },  { SWS_REF_POINT, -1 },
    { SWS_REF_SINC, 20 },    { SWS_REF_SPLINE, 20 }, { SWS_REF_X, 8 },
};

static int initFilter(int16_t **outFilter, int32_t **filterPos, int *outFilterSize, int xInc, int srcW,
                      int dstW, int filterAlign, int one, int flags, const double param[2], int srcPos,
                      int dstPos)
{
    int i;
    int filterSize;
    int filter2Size;
    int minFilterSize;
    int64_t *filter = NULL;
    int64_t *filter2 = NULL;
    const int64_t fone = 1LL << (54 - FFMIN(av_log2_u(srcW / dstW), 8));
    int ret = -1;

    *outFilter = NULL;
    *filterPos = malloc(sizeof(**filterPos) * (dstW + 3));
    if (!*filterPos)
        goto fail;

    if (FFABS(xInc - 0x10000) < 10 && srcPos == dstPos) { /* unscaled */
        filterSize = 1;
        filter = calloc((size_t)dstW * filterSize, sizeof(*filter));
        if (!filter)
            goto fail;
        for (i = 0; i < dstW; i++) {
            filter[i * filterSize] = fone;
            (*filterPos)[i] = i;
        }
    } else if (flags & SWS_REF_POINT) {
        int64_t xDstInSrc;
        filterSize = 1;
        filter = malloc(sizeof(*filter) * dstW * filterSize);
        if (!filter)
            goto fail;
        xDstInSrc = ((dstPos * (int64_t)xInc) >> 8) - ((srcPos * 0x8000LL) >> 7);
        for (i = 0; i < dstW; i++) {
            int xx = (xDstInSrc - ((filterSize - 1) << 15) + (1 << 15)) >> 16;
            (*filterPos)[i] = xx;
            filter[i] = fone;
            xDstInSrc += xInc;
        }
    } else if ((xInc <= (1 << 16) && (flags & SWS_REF_AREA)) || (flags & SWS_FAST_BILINEAR)) {
        int64_t xDstInSrc;
        filterSize = 2;
        filter = malloc(sizeof(*filter) * dstW * filterSize);
        if (!filter)
            goto fail;
        xDstInSrc = ((dstPos * (int64_t)xInc) >> 8) - ((srcPos * 0x8000LL) >> 7);
        for (i = 0; i < dstW; i++) {
            int xx = (xDstInSrc - ((filterSize - 1) << 15) + (1 << 15)) >> 16;
            int j;
            (*filterPos)[i] = xx;
            for (j = 0; j < filterSize; j++) {
                int64_t coeff = fone - FFABS((int64_t)xx * (1 << 16) - xDstInSrc) * (fone >> 16);
                if (coeff < 0)
                    coeff = 0;
                filter[i * filterSize + j] = coeff;
                xx++;
            }
            xDstInSrc += xInc;
        }
    } else {
        int64_t xDstInSrc;
        int sizeFactor = -1;

        for (i = 0; i < (int)(sizeof(scale_algorithms) / sizeof(scale_algorithms[0])); i++) {
            if (flags & scale_algorithms[i].flag && scale_algorithms[i].size_factor > 0) {
                sizeFactor = scale_algorithms[i].size_factor;
                break;
            }
        }
        if (flags & SWS_REF_LANCZOS)
            sizeFactor = param[0] != SWS_REF_PARAM_DEFAULT ? ceil(2 * param[0]) : 6;
        if (sizeFactor <= 0)
            goto fail;

        if (xInc <= 1 << 16)
            filterSize = 1 + sizeFactor; /* upscale */
        else
            filterSize = 1 + (sizeFactor * srcW + dstW - 1) / dstW;

        filterSize = FFMIN(filterSize, srcW - 2);
        filterSize = FFMAX(filterSize, 1);

        filter = malloc(sizeof(*filter) * dstW * filterSize);
        if (!filter)
            goto fail;
        xDstInSrc = ((dstPos * (int64_t)xInc) >> 7) - ((srcPos * 0x10000LL) >> 7);
        for (i = 0; i < dstW; i++) {
            int xx = (xDstInSrc - (filterSize - 2) * (1LL << 16)) / (1 << 17);
            int j;
            (*filterPos)[i] = xx;
            for (j = 0; j < filterSize; j++) {
                int64_t d = (FFABS(((int64_t)xx * (1 << 17)) - xDstInSrc)) << 13;
                double floatd;
                int64_t coeff;

                if (xInc > 1 << 16)
                    d = d * dstW / srcW;
                floatd = d * (1.0 / (1 << 30));

                if (flags & SWS_REF_BICUBIC) {
                    int64_t B = (param[0] != SWS_REF_PARAM_DEFAULT ? param[0] : 0) * (1 << 24);
                    int64_t C = (param[1] != SWS_REF_PARAM_DEFAULT ? param[1] : 0.6) * (1 << 24);

                    if (d >= 1LL << 31) {
                        coeff = 0.0;
                    } else {
                        int64_t dd = (d * d) >> 30;
                        int64_t ddd = (dd * d) >> 30;

                        if (d < 1LL << 30)
                            coeff = (12 * (1 << 24) - 9 * B - 6 * C) * ddd +
                                    (-18 * (1 << 24) + 12 * B + 6 * C) * dd + (6 * (1 << 24) - 2 * B) * (1 << 30);
                        else
                            coeff = (-B - 6 * C) * ddd + (6 * B + 30 * C) * dd + (-12 * B - 48 * C) * d +
                                    (8 * B + 24 * C) * (1 << 30);
                    }
                    coeff /= (1LL << 54) / fone;
                } else if (flags & SWS_REF_X) {
                    double A = param[0] != SWS_REF_PARAM_DEFAULT ? param[0] : 1.0;
                    double c;

                    if (floatd < 1.0)
                        c = cos(floatd * M_PI);
                    else
                        c = -1.0;
                    if (c < 0.0)
                        c = -pow(-c, A);
                    else
                        c = pow(c, A);
                    coeff = (c * 0.5 + 0.5) * fone;
                } else if (flags & SWS_REF_AREA) {
                    int64_t d2 = d - (1 << 29);
                    if (d2 * xInc < -(1LL << (29 + 16)))
                        coeff = 1.0 * (1LL << (30 + 16));
                    else if (d2 * xInc < (1LL << (29 + 16)))
                        coeff = -d2 * xInc + (1LL << (29 + 16));
                    else
                        coeff = 0.0;
                    coeff *= fone >> (30 + 16);
                } else if (flags & SWS_REF_GAUSS) {
                    double p = param[0] != SWS_REF_PARAM_DEFAULT ? param[0] : 3.0;
                    coeff = exp2(-p * floatd * floatd) * fone;
                } else if (flags & SWS_REF_SINC) {
                    coeff = (d ? sin(floatd * M_PI) / (floatd * M_PI) : 1.0) * fone;
                } else if (flags & SWS_REF_LANCZOS) {
                    double p = param[0] != SWS_REF_PARAM_DEFAULT ? param[0] : 3.0;
                    coeff = (d ? sin(floatd * M_PI) * sin(floatd * M_PI / p) / (floatd * floatd * M_PI * M_PI / p)
                               : 1.0) *
                            fone;
                    if (floatd > p)
                        coeff = 0;
                } else if (flags & SWS_REF_BILINEAR) {
                    coeff = (1 << 30) - d;
                    if (coeff < 0)
                        coeff = 0;
                    coeff *= fone >> 30;
                } else if (flags & SWS_REF_SPLINE) {
                    double p = -2.196152422706632;
                    coeff = getSplineCoeff(1.0, 0.0, p, -p - 1.0, floatd) * fone;
                } else {
                    goto fail;
                }

                filter[i * filterSize + j] = coeff;
                xx++;
            }
            xDstInSrc += 2LL * xInc;
        }
    }

    filter2Size = filterSize;
    filter2 = calloc((size_t)dstW * filter2Size, sizeof(*filter2));
    if (!filter2)
        goto fail;
    for (i = 0; i < dstW; i++) {
        int j;
        for (j = 0; j < filterSize; j++)
            filter2[i * filter2Size + j] = filter[i * filterSize + j];
        (*filterPos)[i] += (filterSize - 1) / 2 - (filter2Size - 1) / 2;
    }
    free(filter);
    filter = NULL;

    /* try to reduce the filter-size (step1 find size and shift left) */
    minFilterSize = 0;
    for (i = dstW - 1; i >= 0; i--) {
        int min = filter2Size;
        int j;
        int64_t cutOff = 0.0;

        for (j = 0; j < filter2Size; j++) {
            int k;
            cutOff += FFABS(filter2[i * filter2Size]);

            if (cutOff > SWS_MAX_REDUCE_CUTOFF * fone)
                break;

            /* preserve monotonicity because the core can't handle the filter otherwise */
            if (i < dstW - 1 && (*filterPos)[i] >= (*filterPos)[i + 1])
                break;

            for (k = 1; k < filter2Size; k++)
                filter2[i * filter2Size + k - 1] = filter2[i * filter2Size + k];
            filter2[i * filter2Size + k - 1] = 0;
            (*filterPos)[i]++;
        }

        cutOff = 0;
        for (j = filter2Size - 1; j > 0; j--) {
            cutOff += FFABS(filter2[i * filter2Size + j]);

            if (cutOff > SWS_MAX_REDUCE_CUTOFF * fone)
                break;
            min--;
        }

        if (min > minFilterSize)
            minFilterSize = min;
    }

    /* MMX and NEON special-case unscaled vertical filtering; filterAlign == 2 only occurs there. */
    if (minFilterSize == 1 && filterAlign == 2)
        filterAlign = 1;

    filterSize = (minFilterSize + (filterAlign - 1)) & (~(filterAlign - 1));
    filter = malloc(sizeof(*filter) * dstW * filterSize);
    if (!filter)
        goto fail;
    if (filterSize >= MAX_FILTER_SIZE * 16 / APCK_SIZE)
        goto fail; /* libswscale would cascade two contexts here */
    *outFilterSize = filterSize;

    /* try to reduce the filter-size (step2 reduce it) */
    for (i = 0; i < dstW; i++) {
        int j;
        for (j = 0; j < filterSize; j++) {
            if (j >= filter2Size)
                filter[i * filterSize + j] = 0;
            else
                filter[i * filterSize + j] = filter2[i * filter2Size + j];
            if ((flags & SWS_REF_BITEXACT) && j >= minFilterSize)
                filter[i * filterSize + j] = 0;
        }
    }

    /* fix borders */
    for (i = 0; i < dstW; i++) {
        int j;
        if ((*filterPos)[i] < 0) {
            for (j = 1; j < filterSize; j++) {
                int left = FFMAX(j + (*filterPos)[i], 0);
                filter[i * filterSize + left] += filter[i * filterSize + j];
                filter[i * filterSize + j] = 0;
            }
            (*filterPos)[i] = 0;
        }

        if ((*filterPos)[i] + filterSize > srcW) {
            int shift = (*filterPos)[i] + FFMIN(filterSize - srcW, 0);
            int64_t acc = 0;

            for (j = filterSize - 1; j >= 0; j--) {
                if ((*filterPos)[i] + j >= srcW) {
                    acc += filter[i * filterSize + j];
                    filter[i * filterSize + j] = 0;
                }
            }
            for (j = filterSize - 1; j >= 0; j--) {
                if (j < shift)
                    filter[i * filterSize + j] = 0;
                else
                    filter[i * filterSize + j] = filter[i * filterSize + j - shift];
            }

            (*filterPos)[i] -= shift;
            filter[i * filterSize + srcW - 1 - (*filterPos)[i]] += acc;
        }
        if ((*filterPos)[i] < 0 || (*filterPos)[i] >= srcW)
            goto fail;
    }

    *outFilter = calloc((size_t)*outFilterSize * (dstW + 3), sizeof(**outFilter));
    if (!*outFilter)
        goto fail;

    /* normalize & store in outFilter */
    for (i = 0; i < dstW; i++) {
        int j;
        int64_t error = 0;
        int64_t sum = 0;

        for (j = 0; j < filterSize; j++)
            sum += filter[i * filterSize + j];
        sum = (sum + one / 2) / one;
        if (!sum)
            sum = 1;
        for (j = 0; j < *outFilterSize; j++) {
            int64_t v = filter[i * filterSize + j] + error;
            int intV = ROUNDED_DIV(v, sum);
            (*outFilter)[i * (*outFilterSize) + j] = intV;
            error = v - intV * sum;
        }
    }

    (*filterPos)[dstW + 0] = (*filterPos)[dstW + 1] = (*filterPos)[dstW + 2] = (*filterPos)[dstW - 1];
    for (i = 0; i < *outFilterSize; i++) {
        int k = (dstW - 1) * (*outFilterSize) + i;
        (*outFilter)[k + 1 * (*outFilterSize)] = (*outFilter)[k + 2 * (*outFilterSize)] =
            (*outFilter)[k + 3 * (*outFilterSize)] = (*outFilter)[k];
    }

    ret = 0;
    goto done;
fail:
    free(*filterPos);
    *filterPos = NULL;
    free(*outFilter);
    *outFilter = NULL;
done:
    free(filter);
    free(filter2);
    return ret;
}

void sws_ref_hscale8to15(int16_t *dst, int dst_w, const uint8_t *src, const int16_t *filter,
                         const int32_t *filter_pos, int filter_size)
{
    for (int i = 0; i < dst_w; i++) {
        int src_pos = filter_pos[i];
        int val = 0;
        for (int j = 0; j < filter_size; j++)
            val += ((int)src[src_pos + j]) * filter[filter_size * i + j];
        dst[i] = FFMIN(val >> 7, (1 << 15) - 1); /* the cubic equation does overflow ... */
    }
}

void sws_ref_nv12_to_uv(uint8_t *dst_u, uint8_t *dst_v, const uint8_t *src_uv, int width)
{
    for (int i = 0; i < width; i++) {
        dst_u[i] = src_uv[2 * i + 0];
        dst_v[i] = src_uv[2 * i + 1];
    }
}

void sws_ref_yuv2planeX_8(const int16_t *filter, int filter_size, const int16_t **src, uint8_t *dest,
                          int dst_w, const uint8_t *dither, int offset)
{
    for (int i = 0; i < dst_w; i++) {
        int val = dither[(i + offset) & 7] << 12;
        for (int j = 0; j < filter_size; j++)
            val += src[j][i] * filter[j];
        dest[i] = av_clip_uint8(val >> 19);
    }
}

void sws_ref_yuv2plane1_8(const int16_t *src, uint8_t *dest, int dst_w, const uint8_t *dither, int offset)
{
    for (int i = 0; i < dst_w; i++) {
        int val = (src[i] + dither[(i + offset) & 7]) >> 7;
        dest[i] = av_clip_uint8(val);
    }
}

void sws_ref_yuv2nv12cX(const uint8_t *chr_dither, const int16_t *chr_filter, int chr_filter_size,
                        const int16_t **chr_u_src, const int16_t **chr_v_src, uint8_t *dest, int chr_dst_w)
{
    for (int i = 0; i < chr_dst_w; i++) {
        int u = chr_dither[i & 7] << 12;
        int v = chr_dither[(i + 3) & 7] << 12;
        for (int j = 0; j < chr_filter_size; j++) {
            u += (unsigned)(chr_u_src[j][i] * chr_filter[j]);
            v += (unsigned)(chr_v_src[j][i] * chr_filter[j]);
        }
        dest[2 * i] = av_clip_uint8(u >> 19);
        dest[2 * i + 1] = av_clip_uint8(v >> 19);
    }
}

void sws_ref_default_options(SwsRefOptions *o)
{
    memset(o, 0, sizeof(*o));
    o->flags = SWS_REF_BICUBIC;
    o->cpu = SWS_REF_CPU_C;
    o->param[0] = o->param[1] = SWS_REF_PARAM_DEFAULT;
    o->src_h_chr_pos = o->src_v_chr_pos = o->dst_h_chr_pos = o->dst_v_chr_pos = -513;
}

static void free_filter(SwsRefFilter *f)
{
    free(f->coeff);
    free(f->pos);
    memset(f, 0, sizeof(*f));
}

void sws_ref_nv12_free(SwsRefNv12 *c)
{
    free_filter(&c->h_lum);
    free_filter(&c->h_chr);
    free_filter(&c->v_lum);
    free_filter(&c->v_chr);
    free(c->tmp_y);
    free(c->tmp_u);
    free(c->tmp_v);
    free(c->conv_u);
    free(c->conv_v);
    memset(c, 0, sizeof(*c));
}

int sws_ref_nv12_init(SwsRefNv12 *c, int src_w, int src_h, int dst_w, int dst_h, const SwsRefOptions *o)
{
    const int h_align = o->cpu == SWS_REF_CPU_C ? 1 : 4;
    const int v_align = o->cpu == SWS_REF_CPU_C ? 1 : 2;
    /* SWS_BICUBLIN is bicubic luma, bilinear chroma; libswscale ORs the scaler in the same way. */
    const int lum_flags = (o->flags & SWS_REF_BICUBLIN) ? (o->flags | SWS_REF_BICUBIC) : o->flags;
    const int chr_flags = (o->flags & SWS_REF_BICUBLIN) ? (o->flags | SWS_REF_BILINEAR) : o->flags;
    int lum_x_inc, lum_y_inc, chr_x_inc, chr_y_inc;

    memset(c, 0, sizeof(*c));
    if (src_w < 4 || src_h < 4 || dst_w < 2 || dst_h < 2)
        return -1;
    c->src_w = src_w;
    c->src_h = src_h;
    c->dst_w = dst_w;
    c->dst_h = dst_h;
    c->chr_src_w = AV_CEIL_RSHIFT(src_w, 1);
    c->chr_src_h = AV_CEIL_RSHIFT(src_h, 1);
    c->chr_dst_w = AV_CEIL_RSHIFT(dst_w, 1);
    c->chr_dst_h = AV_CEIL_RSHIFT(dst_h, 1);

    lum_x_inc = (((int64_t)src_w << 16) + (dst_w >> 1)) / dst_w;
    lum_y_inc = (((int64_t)src_h << 16) + (dst_h >> 1)) / dst_h;
    chr_x_inc = (((int64_t)c->chr_src_w << 16) + (c->chr_dst_w >> 1)) / c->chr_dst_w;
    chr_y_inc = (((int64_t)c->chr_src_h << 16) + (c->chr_dst_h >> 1)) / c->chr_dst_h;

    if (initFilter(&c->h_lum.coeff, &c->h_lum.pos, &c->h_lum.size, lum_x_inc, src_w, dst_w, h_align, 1 << 14,
                   lum_flags, o->param, get_local_pos(0, 0), get_local_pos(0, 0)) < 0 ||
        initFilter(&c->h_chr.coeff, &c->h_chr.pos, &c->h_chr.size, chr_x_inc, c->chr_src_w, c->chr_dst_w, h_align,
                   1 << 14, chr_flags, o->param, get_local_pos(1, o->src_h_chr_pos),
                   get_local_pos(1, o->dst_h_chr_pos)) < 0 ||
        initFilter(&c->v_lum.coeff, &c->v_lum.pos, &c->v_lum.size, lum_y_inc, src_h, dst_h, v_align, 1 << 12,
                   lum_flags, o->param, get_local_pos(0, 0), get_local_pos(0, 0)) < 0 ||
        initFilter(&c->v_chr.coeff, &c->v_chr.pos, &c->v_chr.size, chr_y_inc, c->chr_src_h, c->chr_dst_h, v_align,
                   1 << 12, chr_flags, o->param, get_local_pos(1, o->src_v_chr_pos),
                   get_local_pos(1, o->dst_v_chr_pos)) < 0)
        goto fail;
    c->h_lum.dst_len = dst_w;
    c->h_chr.dst_len = c->chr_dst_w;
    c->v_lum.dst_len = dst_h;
    c->v_chr.dst_len = c->chr_dst_h;

    c->tmp_y = malloc(sizeof(int16_t) * (size_t)src_h * dst_w);
    c->tmp_u = malloc(sizeof(int16_t) * (size_t)c->chr_src_h * c->chr_dst_w);
    c->tmp_v = malloc(sizeof(int16_t) * (size_t)c->chr_src_h * c->chr_dst_w);
    c->conv_u = malloc(c->chr_src_w + MAX_FILTER_SIZE);
    c->conv_v = malloc(c->chr_src_w + MAX_FILTER_SIZE);
    if (!c->tmp_y || !c->tmp_u || !c->tmp_v || !c->conv_u || !c->conv_v)
        goto fail;
    return 0;
fail:
    sws_ref_nv12_free(c);
    return -1;
}

void sws_ref_nv12_scale(SwsRefNv12 *c,
                        const uint8_t *src_y, int src_y_stride, const uint8_t *src_uv, int src_uv_stride,
                        uint8_t *dst_y, int dst_y_stride, uint8_t *dst_uv, int dst_uv_stride)
{
    const int16_t *rows_a[MAX_FILTER_SIZE];
    const int16_t *rows_b[MAX_FILTER_SIZE];

    for (int y = 0; y < c->src_h; y++)
        sws_ref_hscale8to15(c->tmp_y + (size_t)y * c->dst_w, c->dst_w, src_y + (size_t)y * src_y_stride,
                            c->h_lum.coeff, c->h_lum.pos, c->h_lum.size);
    for (int y = 0; y < c->chr_src_h; y++) {
        sws_ref_nv12_to_uv(c->conv_u, c->conv_v, src_uv + (size_t)y * src_uv_stride, c->chr_src_w);
        sws_ref_hscale8to15(c->tmp_u + (size_t)y * c->chr_dst_w, c->chr_dst_w, c->conv_u, c->h_chr.coeff,
                            c->h_chr.pos, c->h_chr.size);
        sws_ref_hscale8to15(c->tmp_v + (size_t)y * c->chr_dst_w, c->chr_dst_w, c->conv_v, c->h_chr.coeff,
                            c->h_chr.pos, c->h_chr.size);
    }

    /* 8-bit sources never dither: libswscale uses sws_pb_64 for both planes. */
    for (int y = 0; y < c->dst_h; y++) {
        int first = c->v_lum.pos[y];
        for (int j = 0; j < c->v_lum.size; j++)
            rows_a[j] = c->tmp_y + (size_t)(first + j) * c->dst_w;
        if (c->v_lum.size == 1)
            sws_ref_yuv2plane1_8(rows_a[0], dst_y + (size_t)y * dst_y_stride, c->dst_w, sws_pb_64, 0);
        else
            sws_ref_yuv2planeX_8(c->v_lum.coeff + (size_t)y * c->v_lum.size, c->v_lum.size, rows_a,
                                 dst_y + (size_t)y * dst_y_stride, c->dst_w, sws_pb_64, 0);
    }
    for (int y = 0; y < c->chr_dst_h; y++) {
        int first = c->v_chr.pos[y];
        for (int j = 0; j < c->v_chr.size; j++) {
            rows_a[j] = c->tmp_u + (size_t)(first + j) * c->chr_dst_w;
            rows_b[j] = c->tmp_v + (size_t)(first + j) * c->chr_dst_w;
        }
        sws_ref_yuv2nv12cX(sws_pb_64, c->v_chr.coeff + (size_t)y * c->v_chr.size, c->v_chr.size, rows_a, rows_b,
                           dst_uv + (size_t)y * dst_uv_stride, c->chr_dst_w);
    }
}
