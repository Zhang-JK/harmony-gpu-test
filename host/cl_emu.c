/*
 * Runs cl/sws_nv12.cl as plain C, one work-item at a time. Used where no OpenCL driver
 * exists (the HarmonyOS x86_64 emulator) to check the kernel arithmetic itself.
 */
#include <stddef.h>

#include "cl_emu.h"

typedef unsigned char cl_emu_uchar;
typedef unsigned int cl_emu_uint;
#define uchar cl_emu_uchar
#define uint cl_emu_uint
#define __kernel static
#define __global

static size_t g_gid[2];
#define get_global_id(d) g_gid[d]

#include "sws_nv12.cl"

#define FOR_EACH_ITEM(gx, gy, call)                                                                           \
    for (size_t y = 0; y < (gy); y++)                                                                         \
        for (size_t x = 0; x < (gx); x++) {                                                                   \
            g_gid[0] = x;                                                                                     \
            g_gid[1] = y;                                                                                     \
            call;                                                                                             \
        }

void cl_emu_hscale_luma(size_t gx, size_t gy, const uint8_t *src, int src_stride, int src_h, int16_t *dst,
                        int dst_w, const int16_t *filter, const int32_t *filter_pos, int filter_size)
{
    FOR_EACH_ITEM(gx, gy, hscale_luma(src, src_stride, src_h, dst, dst_w, filter, filter_pos, filter_size));
}

void cl_emu_hscale_chroma(size_t gx, size_t gy, const uint8_t *src_uv, int src_stride, int src_h, int16_t *dst_u,
                          int16_t *dst_v, int dst_w, const int16_t *filter, const int32_t *filter_pos,
                          int filter_size)
{
    FOR_EACH_ITEM(gx, gy,
                  hscale_chroma(src_uv, src_stride, src_h, dst_u, dst_v, dst_w, filter, filter_pos, filter_size));
}

void cl_emu_vscale_luma(size_t gx, size_t gy, const int16_t *src, int dst_w, int dst_h, uint8_t *dst,
                        int dst_stride, const int16_t *filter, const int32_t *filter_pos, int filter_size)
{
    FOR_EACH_ITEM(gx, gy, vscale_luma(src, dst_w, dst_h, dst, dst_stride, filter, filter_pos, filter_size));
}

void cl_emu_vscale_chroma(size_t gx, size_t gy, const int16_t *src_u, const int16_t *src_v, int dst_w, int dst_h,
                          uint8_t *dst_uv, int dst_stride, const int16_t *filter, const int32_t *filter_pos,
                          int filter_size)
{
    FOR_EACH_ITEM(gx, gy,
                  vscale_chroma(src_u, src_v, dst_w, dst_h, dst_uv, dst_stride, filter, filter_pos, filter_size));
}
