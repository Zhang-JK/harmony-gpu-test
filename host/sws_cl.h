/*
 * NV12 -> NV12 rescale with the kernels in cl/sws_nv12.cl, using the filter tables of an
 * initialised SwsRefNv12 (so the output can be compared bit-exactly with the CPU prototype).
 */
#ifndef SWS_CL_H
#define SWS_CL_H

#include <stddef.h>
#include <stdint.h>

#include "sws_ref.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum SwsClMode {
    SWS_CL_OPENCL,   /* real OpenCL runtime (Maleoon on device, PoCL on a desktop) */
    SWS_CL_EMULATED, /* the same .cl source compiled as C, see host/cl_emu.c */
} SwsClMode;

typedef struct SwsClConfig {
    SwsClMode mode;
    const char *lib_path; /* OpenCL library override, NULL = SWS_CL_LIB env or built-in list */
    size_t local[2];      /* work-group size, {0,0} = let the driver choose */
} SwsClConfig;

typedef struct SwsClTiming {
    double upload_ms;   /* host -> device copies */
    double kernel_ms;   /* sum of the four kernels (device profiling when available) */
    double download_ms; /* device -> host copies */
    double total_ms;    /* wall clock for the whole call */
} SwsClTiming;

typedef struct SwsCl SwsCl;

int sws_cl_create(SwsCl **out, const SwsRefNv12 *filters, const SwsClConfig *cfg, char *err, size_t err_len);
/* Strides are in bytes; the UV plane is interleaved NV12. */
int sws_cl_scale(SwsCl *c, const uint8_t *src_y, int src_y_stride, const uint8_t *src_uv, int src_uv_stride,
                 uint8_t *dst_y, int dst_y_stride, uint8_t *dst_uv, int dst_uv_stride, SwsClTiming *t);
const char *sws_cl_describe(const SwsCl *c);
void sws_cl_destroy(SwsCl *c);

#ifdef __cplusplus
}
#endif

#endif
