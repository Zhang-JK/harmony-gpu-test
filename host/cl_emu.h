#ifndef CL_EMU_H
#define CL_EMU_H

#include <stddef.h>
#include <stdint.h>

void cl_emu_hscale_luma(size_t gx, size_t gy, const uint8_t *src, int src_stride, int src_h, int16_t *dst,
                        int dst_w, const int16_t *filter, const int32_t *filter_pos, int filter_size);
void cl_emu_hscale_chroma(size_t gx, size_t gy, const uint8_t *src_uv, int src_stride, int src_h, int16_t *dst_u,
                          int16_t *dst_v, int dst_w, const int16_t *filter, const int32_t *filter_pos,
                          int filter_size);
void cl_emu_vscale_luma(size_t gx, size_t gy, const int16_t *src, int dst_w, int dst_h, uint8_t *dst,
                        int dst_stride, const int16_t *filter, const int32_t *filter_pos, int filter_size);
void cl_emu_vscale_chroma(size_t gx, size_t gy, const int16_t *src_u, const int16_t *src_v, int dst_w, int dst_h,
                          uint8_t *dst_uv, int dst_stride, const int16_t *filter, const int32_t *filter_pos,
                          int filter_size);

#endif
