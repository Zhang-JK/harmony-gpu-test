#include "sws_cl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cl_api.h"
#include "cl_emu.h"
#include "sws_nv12_cl.h" /* generated: kSwsNv12ClSource */

enum { K_HLUMA, K_HCHROMA, K_VLUMA, K_VCHROMA, K_COUNT };
static const char *const kKernelNames[K_COUNT] = { "hscale_luma", "hscale_chroma", "vscale_luma", "vscale_chroma" };

typedef struct DevFilter {
    cl_mem coeff, pos;
} DevFilter;

struct SwsCl {
    SwsClConfig cfg;
    const SwsRefNv12 *f;
    char desc[512];

    /* SWS_CL_OPENCL */
    ClApi api;
    cl_context ctx;
    cl_command_queue queue;
    cl_program program;
    cl_kernel k[K_COUNT];
    cl_mem src_y, src_uv, tmp_y, tmp_u, tmp_v, dst_y, dst_uv;
    DevFilter h_lum, h_chr, v_lum, v_chr;
    int profiling;

    /* SWS_CL_EMULATED */
    int16_t *e_tmp_y, *e_tmp_u, *e_tmp_v;
};

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

#define FAIL(...)                                                                                             \
    do {                                                                                                      \
        snprintf(err, err_len, __VA_ARGS__);                                                                  \
        goto fail;                                                                                            \
    } while (0)

static cl_mem make_buffer(SwsCl *c, cl_mem_flags flags, size_t size, const void *host, cl_int *rc)
{
    return c->api.clCreateBuffer(c->ctx, flags | (host ? CL_MEM_COPY_HOST_PTR : 0), size, (void *)host, rc);
}

static int upload_filter(SwsCl *c, DevFilter *d, const SwsRefFilter *f, cl_int *rc)
{
    d->coeff = make_buffer(c, CL_MEM_READ_ONLY, sizeof(int16_t) * (size_t)f->dst_len * f->size, f->coeff, rc);
    if (*rc != CL_SUCCESS)
        return -1;
    d->pos = make_buffer(c, CL_MEM_READ_ONLY, sizeof(int32_t) * (size_t)f->dst_len, f->pos, rc);
    return *rc == CL_SUCCESS ? 0 : -1;
}

static int create_opencl(SwsCl *c, char *err, size_t err_len)
{
    const SwsRefNv12 *f = c->f;
    char log[2048];
    cl_int rc = CL_SUCCESS;
    cl_platform_id platforms[8];
    cl_uint n_platforms = 0;
    cl_device_id dev = NULL;
    char plat_name[128] = "", dev_name[128] = "", dev_ver[128] = "", drv_ver[128] = "";

    if (cl_api_load(&c->api, c->cfg.lib_path, log, sizeof(log)) < 0)
        FAIL("no usable OpenCL runtime:\n%s", log);
    if (c->api.clGetPlatformIDs(8, platforms, &n_platforms) != CL_SUCCESS || !n_platforms)
        FAIL("clGetPlatformIDs failed");
    /* Prefer a GPU; PoCL on a desktop only offers a CPU device. */
    for (int pass = 0; pass < 2 && !dev; pass++) {
        cl_device_type type = pass == 0 ? CL_DEVICE_TYPE_GPU : CL_DEVICE_TYPE_ALL;
        for (cl_uint p = 0; p < n_platforms && !dev; p++) {
            cl_uint n = 0;
            if (c->api.clGetDeviceIDs(platforms[p], type, 1, &dev, &n) != CL_SUCCESS || !n)
                dev = NULL;
            else
                c->api.clGetPlatformInfo(platforms[p], CL_PLATFORM_NAME, sizeof(plat_name), plat_name, NULL);
        }
    }
    if (!dev)
        FAIL("no OpenCL device in %s", c->api.lib_path);
    c->api.clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dev_name), dev_name, NULL);
    c->api.clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof(dev_ver), dev_ver, NULL);
    c->api.clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof(drv_ver), drv_ver, NULL);
    snprintf(c->desc, sizeof(c->desc), "opencl lib=%s platform=\"%s\" device=\"%s\" version=\"%s\" driver=\"%s\"",
             c->api.lib_path, plat_name, dev_name, dev_ver, drv_ver);

    c->ctx = c->api.clCreateContext(NULL, 1, &dev, NULL, NULL, &rc);
    if (rc != CL_SUCCESS)
        FAIL("clCreateContext: %d", rc);
    c->queue = c->api.clCreateCommandQueue(c->ctx, dev, CL_QUEUE_PROFILING_ENABLE, &rc);
    c->profiling = rc == CL_SUCCESS;
    if (rc != CL_SUCCESS)
        c->queue = c->api.clCreateCommandQueue(c->ctx, dev, 0, &rc);
    if (rc != CL_SUCCESS)
        FAIL("clCreateCommandQueue: %d", rc);

    const char *src = kSwsNv12ClSource;
    c->program = c->api.clCreateProgramWithSource(c->ctx, 1, &src, NULL, &rc);
    if (rc != CL_SUCCESS)
        FAIL("clCreateProgramWithSource: %d", rc);
    rc = c->api.clBuildProgram(c->program, 1, &dev, "-cl-std=CL1.2", NULL, NULL);
    if (rc != CL_SUCCESS) {
        log[0] = '\0';
        c->api.clGetProgramBuildInfo(c->program, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
        FAIL("clBuildProgram: %d\n%s", rc, log);
    }
    for (int i = 0; i < K_COUNT; i++) {
        c->k[i] = c->api.clCreateKernel(c->program, kKernelNames[i], &rc);
        if (rc != CL_SUCCESS)
            FAIL("clCreateKernel(%s): %d", kKernelNames[i], rc);
    }

    c->src_y = make_buffer(c, CL_MEM_READ_ONLY, (size_t)f->src_w * f->src_h, NULL, &rc);
    if (rc == CL_SUCCESS)
        c->src_uv = make_buffer(c, CL_MEM_READ_ONLY, (size_t)f->chr_src_w * 2 * f->chr_src_h, NULL, &rc);
    if (rc == CL_SUCCESS)
        c->tmp_y = make_buffer(c, CL_MEM_READ_WRITE, sizeof(int16_t) * (size_t)f->dst_w * f->src_h, NULL, &rc);
    if (rc == CL_SUCCESS)
        c->tmp_u = make_buffer(c, CL_MEM_READ_WRITE, sizeof(int16_t) * (size_t)f->chr_dst_w * f->chr_src_h, NULL, &rc);
    if (rc == CL_SUCCESS)
        c->tmp_v = make_buffer(c, CL_MEM_READ_WRITE, sizeof(int16_t) * (size_t)f->chr_dst_w * f->chr_src_h, NULL, &rc);
    if (rc == CL_SUCCESS)
        c->dst_y = make_buffer(c, CL_MEM_WRITE_ONLY, (size_t)f->dst_w * f->dst_h, NULL, &rc);
    if (rc == CL_SUCCESS)
        c->dst_uv = make_buffer(c, CL_MEM_WRITE_ONLY, (size_t)f->chr_dst_w * 2 * f->chr_dst_h, NULL, &rc);
    if (rc != CL_SUCCESS)
        FAIL("clCreateBuffer: %d", rc);
    if (upload_filter(c, &c->h_lum, &f->h_lum, &rc) || upload_filter(c, &c->h_chr, &f->h_chr, &rc) ||
        upload_filter(c, &c->v_lum, &f->v_lum, &rc) || upload_filter(c, &c->v_chr, &f->v_chr, &rc))
        FAIL("filter upload: %d", rc);
    return 0;
fail:
    return -1;
}

int sws_cl_create(SwsCl **out, const SwsRefNv12 *filters, const SwsClConfig *cfg, char *err, size_t err_len)
{
    SwsCl *c = calloc(1, sizeof(*c));
    *out = NULL;
    if (!c) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    c->cfg = *cfg;
    c->f = filters;
    if (cfg->mode == SWS_CL_OPENCL) {
        if (create_opencl(c, err, err_len) < 0) {
            sws_cl_destroy(c);
            return -1;
        }
    } else {
        const SwsRefNv12 *f = filters;
        c->e_tmp_y = malloc(sizeof(int16_t) * (size_t)f->dst_w * f->src_h);
        c->e_tmp_u = malloc(sizeof(int16_t) * (size_t)f->chr_dst_w * f->chr_src_h);
        c->e_tmp_v = malloc(sizeof(int16_t) * (size_t)f->chr_dst_w * f->chr_src_h);
        if (!c->e_tmp_y || !c->e_tmp_u || !c->e_tmp_v) {
            snprintf(err, err_len, "out of memory");
            sws_cl_destroy(c);
            return -1;
        }
        snprintf(c->desc, sizeof(c->desc), "emulated (cl/sws_nv12.cl compiled as C, single thread)");
    }
    *out = c;
    return 0;
}

static size_t round_up(size_t v, size_t m)
{
    return m ? (v + m - 1) / m * m : v;
}

static cl_int write_plane(SwsCl *c, cl_mem buf, const uint8_t *src, int stride, int row_bytes, int rows)
{
    if (stride == row_bytes)
        return c->api.clEnqueueWriteBuffer(c->queue, buf, CL_FALSE, 0, (size_t)row_bytes * rows, src, 0, NULL, NULL);
    for (int y = 0; y < rows; y++) {
        cl_int rc = c->api.clEnqueueWriteBuffer(c->queue, buf, CL_FALSE, (size_t)y * row_bytes, row_bytes,
                                                src + (size_t)y * stride, 0, NULL, NULL);
        if (rc != CL_SUCCESS)
            return rc;
    }
    return CL_SUCCESS;
}

static cl_int read_plane(SwsCl *c, cl_mem buf, uint8_t *dst, int stride, int row_bytes, int rows)
{
    if (stride == row_bytes)
        return c->api.clEnqueueReadBuffer(c->queue, buf, CL_FALSE, 0, (size_t)row_bytes * rows, dst, 0, NULL, NULL);
    for (int y = 0; y < rows; y++) {
        cl_int rc = c->api.clEnqueueReadBuffer(c->queue, buf, CL_FALSE, (size_t)y * row_bytes, row_bytes,
                                               dst + (size_t)y * stride, 0, NULL, NULL);
        if (rc != CL_SUCCESS)
            return rc;
    }
    return CL_SUCCESS;
}

#define ARG(k, i, v) rc |= c->api.clSetKernelArg(k, i, sizeof(v), &(v))

static cl_int launch(SwsCl *c, cl_kernel k, size_t w, size_t h, cl_event *ev)
{
    const size_t *local = c->cfg.local[0] ? c->cfg.local : NULL;
    size_t global[2] = { round_up(w, c->cfg.local[0]), round_up(h, c->cfg.local[1]) };
    return c->api.clEnqueueNDRangeKernel(c->queue, k, 2, NULL, global, local, 0, NULL, ev);
}

static int scale_opencl(SwsCl *c, const uint8_t *src_y, int src_y_stride, const uint8_t *src_uv, int src_uv_stride,
                        uint8_t *dst_y, int dst_y_stride, uint8_t *dst_uv, int dst_uv_stride, SwsClTiming *t)
{
    const SwsRefNv12 *f = c->f;
    cl_event ev[K_COUNT] = { 0 };
    cl_int rc = CL_SUCCESS;
    int chr_src_row = f->chr_src_w * 2, chr_dst_row = f->chr_dst_w * 2;
    double t0 = now_ms();

    rc |= write_plane(c, c->src_y, src_y, src_y_stride, f->src_w, f->src_h);
    rc |= write_plane(c, c->src_uv, src_uv, src_uv_stride, chr_src_row, f->chr_src_h);
    rc |= c->api.clFinish(c->queue);
    double t1 = now_ms();

    cl_kernel k = c->k[K_HLUMA];
    ARG(k, 0, c->src_y); ARG(k, 1, f->src_w); ARG(k, 2, f->src_h); ARG(k, 3, c->tmp_y); ARG(k, 4, f->dst_w);
    ARG(k, 5, c->h_lum.coeff); ARG(k, 6, c->h_lum.pos); ARG(k, 7, f->h_lum.size);
    rc |= launch(c, k, f->dst_w, f->src_h, &ev[K_HLUMA]);

    k = c->k[K_HCHROMA];
    ARG(k, 0, c->src_uv); ARG(k, 1, chr_src_row); ARG(k, 2, f->chr_src_h); ARG(k, 3, c->tmp_u); ARG(k, 4, c->tmp_v);
    ARG(k, 5, f->chr_dst_w); ARG(k, 6, c->h_chr.coeff); ARG(k, 7, c->h_chr.pos); ARG(k, 8, f->h_chr.size);
    rc |= launch(c, k, f->chr_dst_w, f->chr_src_h, &ev[K_HCHROMA]);

    k = c->k[K_VLUMA];
    ARG(k, 0, c->tmp_y); ARG(k, 1, f->dst_w); ARG(k, 2, f->dst_h); ARG(k, 3, c->dst_y); ARG(k, 4, f->dst_w);
    ARG(k, 5, c->v_lum.coeff); ARG(k, 6, c->v_lum.pos); ARG(k, 7, f->v_lum.size);
    rc |= launch(c, k, f->dst_w, f->dst_h, &ev[K_VLUMA]);

    k = c->k[K_VCHROMA];
    ARG(k, 0, c->tmp_u); ARG(k, 1, c->tmp_v); ARG(k, 2, f->chr_dst_w); ARG(k, 3, f->chr_dst_h); ARG(k, 4, c->dst_uv);
    ARG(k, 5, chr_dst_row); ARG(k, 6, c->v_chr.coeff); ARG(k, 7, c->v_chr.pos); ARG(k, 8, f->v_chr.size);
    rc |= launch(c, k, f->chr_dst_w, f->chr_dst_h, &ev[K_VCHROMA]);
    rc |= c->api.clFinish(c->queue);
    double t2 = now_ms();

    rc |= read_plane(c, c->dst_y, dst_y, dst_y_stride, f->dst_w, f->dst_h);
    rc |= read_plane(c, c->dst_uv, dst_uv, dst_uv_stride, chr_dst_row, f->chr_dst_h);
    rc |= c->api.clFinish(c->queue);
    double t3 = now_ms();

    double kernel_ms = 0;
    for (int i = 0; i < K_COUNT; i++) {
        cl_ulong s = 0, e = 0;
        if (!ev[i])
            continue;
        if (c->profiling &&
            c->api.clGetEventProfilingInfo(ev[i], CL_PROFILING_COMMAND_START, sizeof(s), &s, NULL) == CL_SUCCESS &&
            c->api.clGetEventProfilingInfo(ev[i], CL_PROFILING_COMMAND_END, sizeof(e), &e, NULL) == CL_SUCCESS)
            kernel_ms += (e - s) / 1e6;
        c->api.clReleaseEvent(ev[i]);
    }
    if (t) {
        t->upload_ms = t1 - t0;
        t->kernel_ms = c->profiling ? kernel_ms : t2 - t1;
        t->download_ms = t3 - t2;
        t->total_ms = t3 - t0;
    }
    return rc == CL_SUCCESS ? 0 : -1;
}

static int scale_emulated(SwsCl *c, const uint8_t *src_y, int src_y_stride, const uint8_t *src_uv,
                          int src_uv_stride, uint8_t *dst_y, int dst_y_stride, uint8_t *dst_uv, int dst_uv_stride,
                          SwsClTiming *t)
{
    const SwsRefNv12 *f = c->f;
    double t0 = now_ms();
    cl_emu_hscale_luma(f->dst_w, f->src_h, src_y, src_y_stride, f->src_h, c->e_tmp_y, f->dst_w, f->h_lum.coeff,
                       f->h_lum.pos, f->h_lum.size);
    cl_emu_hscale_chroma(f->chr_dst_w, f->chr_src_h, src_uv, src_uv_stride, f->chr_src_h, c->e_tmp_u, c->e_tmp_v,
                         f->chr_dst_w, f->h_chr.coeff, f->h_chr.pos, f->h_chr.size);
    cl_emu_vscale_luma(f->dst_w, f->dst_h, c->e_tmp_y, f->dst_w, f->dst_h, dst_y, dst_y_stride, f->v_lum.coeff,
                       f->v_lum.pos, f->v_lum.size);
    cl_emu_vscale_chroma(f->chr_dst_w, f->chr_dst_h, c->e_tmp_u, c->e_tmp_v, f->chr_dst_w, f->chr_dst_h, dst_uv,
                         dst_uv_stride, f->v_chr.coeff, f->v_chr.pos, f->v_chr.size);
    if (t) {
        memset(t, 0, sizeof(*t));
        t->kernel_ms = t->total_ms = now_ms() - t0;
    }
    return 0;
}

int sws_cl_scale(SwsCl *c, const uint8_t *src_y, int src_y_stride, const uint8_t *src_uv, int src_uv_stride,
                 uint8_t *dst_y, int dst_y_stride, uint8_t *dst_uv, int dst_uv_stride, SwsClTiming *t)
{
    if (c->cfg.mode == SWS_CL_OPENCL)
        return scale_opencl(c, src_y, src_y_stride, src_uv, src_uv_stride, dst_y, dst_y_stride, dst_uv,
                            dst_uv_stride, t);
    return scale_emulated(c, src_y, src_y_stride, src_uv, src_uv_stride, dst_y, dst_y_stride, dst_uv, dst_uv_stride,
                          t);
}

const char *sws_cl_describe(const SwsCl *c)
{
    return c->desc;
}

static void release_filter(SwsCl *c, DevFilter *d)
{
    if (d->coeff)
        c->api.clReleaseMemObject(d->coeff);
    if (d->pos)
        c->api.clReleaseMemObject(d->pos);
}

void sws_cl_destroy(SwsCl *c)
{
    if (!c)
        return;
    if (c->api.handle) {
        cl_mem bufs[] = { c->src_y, c->src_uv, c->tmp_y, c->tmp_u, c->tmp_v, c->dst_y, c->dst_uv };
        for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++)
            if (bufs[i])
                c->api.clReleaseMemObject(bufs[i]);
        release_filter(c, &c->h_lum);
        release_filter(c, &c->h_chr);
        release_filter(c, &c->v_lum);
        release_filter(c, &c->v_chr);
        for (int i = 0; i < K_COUNT; i++)
            if (c->k[i])
                c->api.clReleaseKernel(c->k[i]);
        if (c->program)
            c->api.clReleaseProgram(c->program);
        if (c->queue)
            c->api.clReleaseCommandQueue(c->queue);
        if (c->ctx)
            c->api.clReleaseContext(c->ctx);
        cl_api_unload(&c->api);
    }
    free(c->e_tmp_y);
    free(c->e_tmp_u);
    free(c->e_tmp_v);
    free(c);
}
