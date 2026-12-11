/*
 * Lets an algorithm's kernels.cl compile as C, for devices without an OpenCL driver (the
 * HarmonyOS x86_64 emulator). Included by the generated <algo>_kernels.c before kernels.cl.
 *
 * Supported: scalar OpenCL C, work-item functions, the builtins below. Not supported:
 * vector types, __local memory and barriers (work-items run one after another), images.
 * Kernels that need those must check `hgt_gpu_is_emulated()` on the host side.
 */
#ifndef HGT_CL_EMU_H
#define HGT_CL_EMU_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef unsigned char hgt_cl_uchar;
typedef unsigned short hgt_cl_ushort;
typedef unsigned int hgt_cl_uint;
typedef unsigned long hgt_cl_ulong;
#define uchar hgt_cl_uchar
#define ushort hgt_cl_ushort
#define uint hgt_cl_uint
#define ulong hgt_cl_ulong

#define __kernel static
#define kernel static
#define __global
#define global
#define __constant const
#define constant const
#define __private
#define private

extern _Thread_local size_t hgt_emu_gid[3];
extern size_t hgt_emu_gsize[3];
extern size_t hgt_emu_lsize[3];

#define get_work_dim() 3u
#define get_global_id(d) hgt_emu_gid[d]
#define get_global_size(d) hgt_emu_gsize[d]
#define get_local_size(d) hgt_emu_lsize[d]
#define get_local_id(d) (hgt_emu_gid[d] % hgt_emu_lsize[d])
#define get_group_id(d) (hgt_emu_gid[d] / hgt_emu_lsize[d])
#define get_num_groups(d) (hgt_emu_gsize[d] / hgt_emu_lsize[d])
#define get_global_offset(d) ((size_t)0)

void hgt_emu_unsupported(const char *what);
#define barrier(flags) hgt_emu_unsupported("barrier")
#define CLK_LOCAL_MEM_FENCE 1
#define CLK_GLOBAL_MEM_FENCE 2

#define min(a, b) ((a) < (b) ? (a) : (b))
#define max(a, b) ((a) > (b) ? (a) : (b))
#define clamp(x, lo, hi) min(max((x), (lo)), (hi))
#define mad(a, b, c) ((a) * (b) + (c))
#define mad24(a, b, c) ((a) * (b) + (c))
#define mul24(a, b) ((a) * (b))
#define native_exp expf
#define native_log logf
#define native_sqrt sqrtf
#define native_recip(x) (1.0f / (x))
#define native_divide(a, b) ((a) / (b))
#define fmin fminf
#define fmax fmaxf

static inline uchar convert_uchar_sat(int v)
{
    return (uchar)(v < 0 ? 0 : (v > 255 ? 255 : v));
}
static inline uchar convert_uchar_sat_rte(float v)
{
    float r = rintf(v);
    return (uchar)(r < 0.f ? 0 : (r > 255.f ? 255 : (int)r));
}
static inline ushort convert_ushort_sat(int v)
{
    return (ushort)(v < 0 ? 0 : (v > 65535 ? 65535 : v));
}

#endif
