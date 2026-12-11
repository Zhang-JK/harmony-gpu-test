/*
 * OpenCL port of the libswscale C path for NV12 -> NV12 rescale (see ref/sws_ref.c).
 *
 * Two separable passes, one work-item per output sample:
 *   hscale_*: source rows -> 15-bit intermediates (hScale8To15_c), chroma read straight
 *             from the interleaved UV plane instead of de-interleaving first (nv12ToUV_c);
 *   vscale_*: intermediates -> 8-bit output (yuv2planeX_8_c / yuv2plane1_8_c / yuv2nv12cX_c).
 * Filter tables come from the CPU init (initFilter), so results are bit-exact with it.
 *
 * Kept to a C-compatible subset (scalar types, no vectors/builtins beyond the shim in
 * host/cl_emu.c) so the same source also runs as plain C where no OpenCL driver exists.
 */

#define SWS_DITHER_Q12 (64 << 12)

static int clip_u8(int v)
{
    return v < 0 ? 0 : (v > 255 ? 255 : v);
}

static short hscale_tap(__global const uchar *src, int step, __global const short *coeff,
                        int src_pos, int filter_size)
{
    int val = 0;
    for (int j = 0; j < filter_size; j++)
        val += (int)src[(src_pos + j) * step] * coeff[j];
    val >>= 7;
    return (short)(val < 32767 ? val : 32767); /* the cubic equation does overflow ... */
}

__kernel void hscale_luma(__global const uchar *src, int src_stride, int src_h,
                          __global short *dst, int dst_w,
                          __global const short *filter, __global const int *filter_pos, int filter_size)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= dst_w || y >= src_h)
        return;
    dst[y * dst_w + x] = hscale_tap(src + y * src_stride, 1, filter + x * filter_size, filter_pos[x], filter_size);
}

__kernel void hscale_chroma(__global const uchar *src_uv, int src_stride, int src_h,
                            __global short *dst_u, __global short *dst_v, int dst_w,
                            __global const short *filter, __global const int *filter_pos, int filter_size)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= dst_w || y >= src_h)
        return;
    __global const uchar *row = src_uv + y * src_stride;
    __global const short *coeff = filter + x * filter_size;
    int pos = filter_pos[x];
    dst_u[y * dst_w + x] = hscale_tap(row, 2, coeff, pos, filter_size);
    dst_v[y * dst_w + x] = hscale_tap(row + 1, 2, coeff, pos, filter_size);
}

__kernel void vscale_luma(__global const short *src, int dst_w, int dst_h,
                          __global uchar *dst, int dst_stride,
                          __global const short *filter, __global const int *filter_pos, int filter_size)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= dst_w || y >= dst_h)
        return;
    __global const short *col = src + filter_pos[y] * dst_w + x;
    int out;
    if (filter_size == 1) {
        out = ((int)col[0] + 64) >> 7;
    } else {
        __global const short *coeff = filter + y * filter_size;
        int val = SWS_DITHER_Q12;
        for (int j = 0; j < filter_size; j++)
            val += (int)col[j * dst_w] * coeff[j];
        out = val >> 19;
    }
    dst[y * dst_stride + x] = (uchar)clip_u8(out);
}

__kernel void vscale_chroma(__global const short *src_u, __global const short *src_v, int dst_w, int dst_h,
                            __global uchar *dst_uv, int dst_stride,
                            __global const short *filter, __global const int *filter_pos, int filter_size)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= dst_w || y >= dst_h)
        return;
    int off = filter_pos[y] * dst_w + x;
    __global const short *coeff = filter + y * filter_size;
    /* yuv2nv12cX_c accumulates in unsigned, i.e. wraps instead of overflowing. */
    uint u = SWS_DITHER_Q12;
    uint v = SWS_DITHER_Q12;
    for (int j = 0; j < filter_size; j++) {
        u += (uint)((int)src_u[off + j * dst_w] * coeff[j]);
        v += (uint)((int)src_v[off + j * dst_w] * coeff[j]);
    }
    __global uchar *out = dst_uv + y * dst_stride + 2 * x;
    out[0] = (uchar)clip_u8((int)u >> 19);
    out[1] = (uchar)clip_u8((int)v >> 19);
}
