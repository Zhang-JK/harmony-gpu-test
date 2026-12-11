/*
 * Standalone extraction of the libswscale (ohos_ffmpeg ohos-n8.0) C path that
 * ff_hwdec_hwenc runs per frame for an NV12 -> NV12 rescale.
 *
 * Derived from libswscale/{utils.c,swscale.c,input.c,output.c,vscale.c}, LGPL-2.1-or-later.
 */
#ifndef SWS_REF_H
#define SWS_REF_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Same bit values as enum SwsFlags in libswscale/swscale.h. */
enum {
    SWS_REF_BILINEAR = 1 << 1,
    SWS_REF_BICUBIC  = 1 << 2,
    SWS_REF_X        = 1 << 3,
    SWS_REF_POINT    = 1 << 4,
    SWS_REF_AREA     = 1 << 5,
    SWS_REF_BICUBLIN = 1 << 6,
    SWS_REF_GAUSS    = 1 << 7,
    SWS_REF_SINC     = 1 << 8,
    SWS_REF_LANCZOS  = 1 << 9,
    SWS_REF_SPLINE   = 1 << 10,
    SWS_REF_BITEXACT = 1 << 19,
};

#define SWS_REF_PARAM_DEFAULT 123456

/*
 * Filter padding that libswscale picks from the CPU flags. It changes the
 * coefficients (a padded filter keeps extra near-zero taps unless BITEXACT), so
 * the prototype must use the same values as the build it is compared against.
 */
typedef enum SwsRefCpu {
    SWS_REF_CPU_C,    /* h=1, v=1: cpu_flags == 0 */
    SWS_REF_CPU_NEON, /* h=4, v=2: aarch64 builds */
    SWS_REF_CPU_MMX,  /* h=4, v=2: x86 builds with HAVE_MMX */
} SwsRefCpu;

typedef struct SwsRefFilter {
    int16_t *coeff; /* dst_len rows of size taps */
    int32_t *pos;   /* first source sample per output sample */
    int size;
    int dst_len;
} SwsRefFilter;

typedef struct SwsRefNv12 {
    int src_w, src_h, dst_w, dst_h;
    int chr_src_w, chr_src_h, chr_dst_w, chr_dst_h;
    SwsRefFilter h_lum, h_chr, v_lum, v_chr;
    /* Horizontally scaled 15-bit intermediates, one row per source row. */
    int16_t *tmp_y, *tmp_u, *tmp_v;
    uint8_t *conv_u, *conv_v;
} SwsRefNv12;

typedef struct SwsRefOptions {
    int flags;                 /* SWS_REF_* scaler, optionally | SWS_REF_BITEXACT */
    SwsRefCpu cpu;
    double param[2];           /* scaler params, SWS_REF_PARAM_DEFAULT for defaults */
    int src_h_chr_pos, src_v_chr_pos, dst_h_chr_pos, dst_v_chr_pos; /* -513 = default */
} SwsRefOptions;

void sws_ref_default_options(SwsRefOptions *o);

/* Returns 0 on success, negative on error (unsupported flags, OOM, filter too large). */
int sws_ref_nv12_init(SwsRefNv12 *c, int src_w, int src_h, int dst_w, int dst_h, const SwsRefOptions *o);
void sws_ref_nv12_free(SwsRefNv12 *c);

void sws_ref_nv12_scale(SwsRefNv12 *c,
                        const uint8_t *src_y, int src_y_stride, const uint8_t *src_uv, int src_uv_stride,
                        uint8_t *dst_y, int dst_y_stride, uint8_t *dst_uv, int dst_uv_stride);

/* The per-frame primitives, as in libswscale's C path. */
void sws_ref_hscale8to15(int16_t *dst, int dst_w, const uint8_t *src, const int16_t *filter,
                         const int32_t *filter_pos, int filter_size);
void sws_ref_nv12_to_uv(uint8_t *dst_u, uint8_t *dst_v, const uint8_t *src_uv, int width);
void sws_ref_yuv2planeX_8(const int16_t *filter, int filter_size, const int16_t **src, uint8_t *dest,
                          int dst_w, const uint8_t *dither, int offset);
void sws_ref_yuv2plane1_8(const int16_t *src, uint8_t *dest, int dst_w, const uint8_t *dither, int offset);
void sws_ref_yuv2nv12cX(const uint8_t *chr_dither, const int16_t *chr_filter, int chr_filter_size,
                        const int16_t **chr_u_src, const int16_t **chr_v_src, uint8_t *dest, int chr_dst_w);

#ifdef __cplusplus
}
#endif

#endif
