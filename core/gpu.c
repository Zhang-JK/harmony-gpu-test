#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "cl_api.h"
#include "internal.h"

_Thread_local size_t hgt_emu_gid[3];
size_t hgt_emu_gsize[3];
size_t hgt_emu_lsize[3];

void hgt_emu_unsupported(const char *what)
{
    fprintf(stderr, "hgt: emulated GPU does not support %s; run on an OpenCL device\n", what);
    abort();
}

#define MAX_PROGRAMS 16
#define MAX_KERNELS 64
#define MAX_PENDING 256
#define MAX_ARGS 32

struct HgtBuf {
    cl_mem mem;
    void *host; /* emulated mode */
    size_t bytes;
};

struct HgtKernel {
    HgtGpu *g;
    const HgtKernelSource *src;
    char name[64];
    cl_kernel k;
    const HgtEmuKernel *emu;
    HgtEmuArg args[MAX_ARGS];
};

typedef struct Program {
    const HgtKernelSource *src;
    cl_program prog;
} Program;

typedef struct Pending {
    cl_event ev;
    const char *name;
    double emu_ms; /* emulated launches are synchronous and timed on the host */
} Pending;

struct HgtGpu {
    HgtGpuConfig cfg;
    HgtGpuInfo info;
    char build_options[256];
    char cache_dir[512];

    ClApi api;
    cl_context ctx;
    cl_command_queue queue;
    cl_device_id dev;
    int profiling;

    Program programs[MAX_PROGRAMS];
    int n_programs;
    HgtKernel *kernels[MAX_KERNELS];
    int n_kernels;
    Pending pending[MAX_PENDING];
    int n_pending;

    HgtCpu *emu_pool;
    char last_error[2048];
};

static void gpu_error(HgtGpu *g, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g->last_error, sizeof(g->last_error), fmt, ap);
    va_end(ap);
    fprintf(stderr, "hgt: %s\n", g->last_error);
}

const char *hgt_gpu_last_error(const HgtGpu *g)
{
    return g ? g->last_error : "";
}

void hgt_gpu_clear_error(HgtGpu *g)
{
    if (g)
        g->last_error[0] = 0;
}

static int open_opencl(HgtGpu *g, char *err, size_t err_len)
{
    char log[2048];
    cl_int rc;
    cl_platform_id platforms[8];
    cl_uint n_platforms = 0;
    char plat[128] = "", name[128] = "", ver[128] = "", drv[128] = "";

    if (cl_api_load(&g->api, g->cfg.lib_path, log, sizeof(log)) < 0) {
        snprintf(err, err_len, "no usable OpenCL runtime:\n%s", log);
        return -1;
    }
    if (g->api.clGetPlatformIDs(8, platforms, &n_platforms) != CL_SUCCESS || !n_platforms) {
        snprintf(err, err_len, "clGetPlatformIDs failed");
        return -1;
    }
    /* Prefer a GPU; a desktop PoCL only offers a CPU device. */
    for (int pass = 0; pass < 2 && !g->dev; pass++)
        for (cl_uint p = 0; p < n_platforms && !g->dev; p++) {
            cl_uint n = 0;
            cl_device_type type = pass == 0 ? CL_DEVICE_TYPE_GPU : CL_DEVICE_TYPE_ALL;
            if (g->api.clGetDeviceIDs(platforms[p], type, 1, &g->dev, &n) != CL_SUCCESS || !n)
                g->dev = NULL;
            else
                g->api.clGetPlatformInfo(platforms[p], CL_PLATFORM_NAME, sizeof(plat), plat, NULL);
        }
    if (!g->dev) {
        snprintf(err, err_len, "no OpenCL device in %s", g->api.lib_path);
        return -1;
    }
    g->api.clGetDeviceInfo(g->dev, CL_DEVICE_NAME, sizeof(name), name, NULL);
    g->api.clGetDeviceInfo(g->dev, CL_DEVICE_VERSION, sizeof(ver), ver, NULL);
    g->api.clGetDeviceInfo(g->dev, CL_DRIVER_VERSION, sizeof(drv), drv, NULL);
    snprintf(g->info.description, sizeof(g->info.description),
             "opencl lib=%s platform=\"%s\" device=\"%s\" version=\"%s\" driver=\"%s\"", g->api.lib_path, plat, name,
             ver, drv);

    g->ctx = g->api.clCreateContext(NULL, 1, &g->dev, NULL, NULL, &rc);
    if (rc != CL_SUCCESS) {
        snprintf(err, err_len, "clCreateContext: %d", rc);
        return -1;
    }
    g->queue = g->api.clCreateCommandQueue(g->ctx, g->dev, CL_QUEUE_PROFILING_ENABLE, &rc);
    g->profiling = rc == CL_SUCCESS;
    if (rc != CL_SUCCESS)
        g->queue = g->api.clCreateCommandQueue(g->ctx, g->dev, 0, &rc);
    if (rc != CL_SUCCESS) {
        snprintf(err, err_len, "clCreateCommandQueue: %d", rc);
        return -1;
    }
    return 0;
}

int hgt_gpu_open(HgtGpu **out, const HgtGpuConfig *cfg, char *err, size_t err_len)
{
    HgtGpu *g = calloc(1, sizeof(*g));
    double t0 = hgt_now_ms();
    *out = NULL;
    if (!g)
        return -1;
    g->cfg = *cfg;
    snprintf(g->build_options, sizeof(g->build_options), "-cl-std=CL1.2 %s",
             cfg->build_options ? cfg->build_options : "");
    if (cfg->cache_dir) {
        snprintf(g->cache_dir, sizeof(g->cache_dir), "%s", cfg->cache_dir);
        mkdir(g->cache_dir, 0755);
    }
    g->cfg.build_options = g->build_options;
    g->cfg.cache_dir = cfg->cache_dir ? g->cache_dir : NULL;

    if (cfg->mode != HGT_GPU_EMU) {
        char why[2048];
        if (open_opencl(g, why, sizeof(why)) == 0)
            goto done;
        if (cfg->mode == HGT_GPU_OPENCL) {
            snprintf(err, err_len, "%s", why);
            hgt_gpu_close(g);
            return -1;
        }
        snprintf(g->info.fallback_reason, sizeof(g->info.fallback_reason), "%s", why);
        cl_api_unload(&g->api);
        g->dev = NULL;
    }
    g->info.emulated = 1;
    g->emu_pool = hgt_cpu_create(cfg->emu_threads);
    snprintf(g->info.description, sizeof(g->info.description),
             "emulated (kernels.cl compiled as C, %d CPU threads)", hgt_cpu_threads(g->emu_pool));
done:
    g->info.open_ms = hgt_now_ms() - t0;
    *out = g;
    return 0;
}

const HgtGpuInfo *hgt_gpu_info(const HgtGpu *g)
{
    return &g->info;
}

int hgt_gpu_is_emulated(const HgtGpu *g)
{
    return g->info.emulated;
}

static uint64_t fnv1a(uint64_t h, const char *s)
{
    for (; *s; s++)
        h = (h ^ (uint8_t)*s) * 1099511628211ull;
    return h;
}

static void cache_path(HgtGpu *g, const HgtKernelSource *src, char *path, size_t len)
{
    uint64_t h = fnv1a(fnv1a(fnv1a(1469598103934665603ull, g->info.description), g->build_options), src->cl_source);
    snprintf(path, len, "%s/%s-%016llx.bin", g->cache_dir, src->algorithm, (unsigned long long)h);
}

static cl_program load_cached(HgtGpu *g, const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *bin = n > 0 ? malloc(n) : NULL;
    size_t size = (size_t)n;
    cl_program p = NULL;
    if (bin && fread(bin, 1, size, f) == size) {
        cl_int st, rc;
        const unsigned char *b = bin;
        p = g->api.clCreateProgramWithBinary(g->ctx, 1, &g->dev, &size, &b, &st, &rc);
        if (rc != CL_SUCCESS || st != CL_SUCCESS ||
            g->api.clBuildProgram(p, 1, &g->dev, g->build_options, NULL, NULL) != CL_SUCCESS) {
            if (p)
                g->api.clReleaseProgram(p);
            p = NULL;
        }
    }
    free(bin);
    fclose(f);
    return p;
}

static void save_cached(HgtGpu *g, cl_program p, const char *path)
{
    size_t size = 0;
    if (g->api.clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof(size), &size, NULL) != CL_SUCCESS || !size)
        return;
    unsigned char *bin = malloc(size);
    if (bin && g->api.clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof(bin), &bin, NULL) == CL_SUCCESS) {
        FILE *f = fopen(path, "wb");
        if (f) {
            fwrite(bin, 1, size, f);
            fclose(f);
        }
    }
    free(bin);
}

static cl_program get_program(HgtGpu *g, const HgtKernelSource *src)
{
    for (int i = 0; i < g->n_programs; i++)
        if (g->programs[i].src == src)
            return g->programs[i].prog;
    if (g->n_programs >= MAX_PROGRAMS)
        return NULL;

    double t0 = hgt_now_ms();
    char path[768] = "";
    cl_program p = NULL;
    if (g->cfg.cache_dir) {
        cache_path(g, src, path, sizeof(path));
        p = load_cached(g, path);
        if (p)
            g->info.cache_hits++;
        else
            g->info.cache_misses++;
    }
    if (!p) {
        cl_int rc;
        const char *text = src->cl_source;
        p = g->api.clCreateProgramWithSource(g->ctx, 1, &text, NULL, &rc);
        if (rc != CL_SUCCESS) {
            gpu_error(g, "clCreateProgramWithSource(%s) failed: %d", src->algorithm, rc);
            return NULL;
        }
        if (g->api.clBuildProgram(p, 1, &g->dev, g->build_options, NULL, NULL) != CL_SUCCESS) {
            char log[8192] = "";
            g->api.clGetProgramBuildInfo(p, g->dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
            gpu_error(g, "%s/kernels.cl failed to build:\n%s", src->algorithm, log);
            g->api.clReleaseProgram(p);
            return NULL;
        }
        if (g->cfg.cache_dir)
            save_cached(g, p, path);
    }
    g->info.compile_ms += hgt_now_ms() - t0;
    g->programs[g->n_programs].src = src;
    g->programs[g->n_programs].prog = p;
    g->n_programs++;
    return p;
}

HgtKernel *hgt_gpu_kernel(HgtGpu *g, const HgtKernelSource *src, const char *name)
{
    for (int i = 0; i < g->n_kernels; i++)
        if (g->kernels[i]->src == src && !strcmp(g->kernels[i]->name, name))
            return g->kernels[i];
    if (g->n_kernels >= MAX_KERNELS)
        return NULL;
    HgtKernel *k = calloc(1, sizeof(*k));
    if (!k)
        return NULL;
    k->g = g;
    k->src = src;
    snprintf(k->name, sizeof(k->name), "%s", name);
    cl_program p = NULL;
    if (g->info.emulated) {
        for (int i = 0; i < src->n_emu; i++)
            if (!strcmp(src->emu[i].name, name))
                k->emu = &src->emu[i];
    } else {
        p = get_program(g, src);
        cl_int rc = CL_INVALID_PROGRAM;
        if (p)
            k->k = g->api.clCreateKernel(p, name, &rc);
        if (rc != CL_SUCCESS)
            k->k = NULL;
    }
    if (!k->k && !k->emu) {
        if (g->info.emulated || p)
            gpu_error(g, "kernel %s not found in %s/kernels.cl", name, src->algorithm);
        free(k);
        return NULL;
    }
    g->kernels[g->n_kernels++] = k;
    return k;
}

HgtBuf *hgt_gpu_alloc(HgtGpu *g, size_t bytes, int flags)
{
    HgtBuf *b = calloc(1, sizeof(*b));
    if (!b)
        return NULL;
    b->bytes = bytes ? bytes : 1;
    if (g->info.emulated) {
        b->host = calloc(1, b->bytes);
        if (b->host)
            return b;
    } else {
        cl_mem_flags f = flags == HGT_MEM_READ ? CL_MEM_READ_ONLY
                         : flags == HGT_MEM_WRITE ? CL_MEM_WRITE_ONLY
                                                  : CL_MEM_READ_WRITE;
        cl_int rc;
        b->mem = g->api.clCreateBuffer(g->ctx, f, b->bytes, NULL, &rc);
        if (rc == CL_SUCCESS)
            return b;
    }
    gpu_error(g, "allocating a %zu-byte buffer failed", b->bytes);
    free(b);
    return NULL;
}

void hgt_gpu_free(HgtGpu *g, HgtBuf *b)
{
    if (!b)
        return;
    if (b->mem)
        g->api.clReleaseMemObject(b->mem);
    free(b->host);
    free(b);
}

int hgt_gpu_write(HgtGpu *g, HgtBuf *b, const void *src, size_t bytes, HgtProfile *p)
{
    double t0 = hgt_now_ms();
    int rc = 0;
    if (!b || bytes > b->bytes) {
        gpu_error(g, "write of %zu bytes into a %zu-byte buffer", bytes, b ? b->bytes : 0);
        return -1;
    }
    if (g->info.emulated)
        memcpy(b->host, src, bytes);
    else
        rc = g->api.clEnqueueWriteBuffer(g->queue, b->mem, CL_TRUE, 0, bytes, src, 0, NULL, NULL);
    if (rc)
        gpu_error(g, "clEnqueueWriteBuffer(%zu bytes) failed: %d", bytes, rc);
    hgt_prof_add(p, "upload", hgt_now_ms() - t0);
    return rc ? -1 : 0;
}

int hgt_gpu_read(HgtGpu *g, HgtBuf *b, void *dst, size_t bytes, HgtProfile *p)
{
    double t0 = hgt_now_ms();
    int rc = 0;
    if (!b || bytes > b->bytes) {
        gpu_error(g, "read of %zu bytes from a %zu-byte buffer", bytes, b ? b->bytes : 0);
        return -1;
    }
    if (g->info.emulated)
        memcpy(dst, b->host, bytes);
    else
        rc = g->api.clEnqueueReadBuffer(g->queue, b->mem, CL_TRUE, 0, bytes, dst, 0, NULL, NULL);
    if (rc)
        gpu_error(g, "clEnqueueReadBuffer(%zu bytes) failed: %d", bytes, rc);
    hgt_prof_add(p, "download", hgt_now_ms() - t0);
    return rc ? -1 : 0;
}

int hgt_gpu_arg_buf(HgtKernel *k, int index, HgtBuf *b)
{
    if (index < 0 || index >= MAX_ARGS)
        return -1;
    if (k->emu) {
        k->args[index].ptr = b->host;
        return 0;
    }
    cl_int rc = k->g->api.clSetKernelArg(k->k, index, sizeof(cl_mem), &b->mem);
    if (rc != CL_SUCCESS)
        gpu_error(k->g, "%s: clSetKernelArg(%d, buffer) failed: %d", k->name, index, rc);
    return rc == CL_SUCCESS ? 0 : -1;
}

int hgt_gpu_arg(HgtKernel *k, int index, size_t size, const void *value)
{
    if (index < 0 || index >= MAX_ARGS)
        return -1;
    if (k->emu) {
        if (size > sizeof(k->args[0].bytes))
            return -1;
        memcpy(k->args[index].bytes, value, size);
        return 0;
    }
    cl_int rc = k->g->api.clSetKernelArg(k->k, index, size, value);
    if (rc != CL_SUCCESS)
        gpu_error(k->g, "%s: clSetKernelArg(%d, %zu bytes) failed: %d", k->name, index, size, rc);
    return rc == CL_SUCCESS ? 0 : -1;
}

typedef struct EmuJob {
    const HgtEmuKernel *kern;
    const HgtEmuArg *args;
    int outer; /* dimension split across threads */
} EmuJob;

static void emu_chunk(void *ctx, int64_t begin, int64_t end)
{
    const EmuJob *j = ctx;
    size_t lo[3] = { 0, 0, 0 }, hi[3] = { hgt_emu_gsize[0], hgt_emu_gsize[1], hgt_emu_gsize[2] };
    lo[j->outer] = (size_t)begin;
    hi[j->outer] = (size_t)end;
    for (size_t z = lo[2]; z < hi[2]; z++)
        for (size_t y = lo[1]; y < hi[1]; y++)
            for (size_t x = lo[0]; x < hi[0]; x++) {
                hgt_emu_gid[0] = x;
                hgt_emu_gid[1] = y;
                hgt_emu_gid[2] = z;
                j->kern->fn(j->args);
            }
}

int hgt_gpu_launch(HgtGpu *g, HgtKernel *k, int work_dims, const size_t *global, const size_t *local)
{
    size_t gsz[3] = { 1, 1, 1 }, lsz[3] = { 1, 1, 1 };
    const size_t *use_local = local ? local : (g->cfg.local[0] ? g->cfg.local : NULL);
    if (work_dims < 1 || work_dims > 3)
        return -1;
    for (int d = 0; d < work_dims; d++) {
        lsz[d] = use_local && use_local[d] ? use_local[d] : 1;
        gsz[d] = (global[d] + lsz[d] - 1) / lsz[d] * lsz[d];
    }
    if (g->n_pending >= MAX_PENDING && hgt_gpu_finish(g, NULL) < 0)
        return -1;
    if (k->emu) {
        double t0 = hgt_now_ms();
        EmuJob j = { k->emu, k->args, work_dims - 1 };
        memcpy(hgt_emu_gsize, gsz, sizeof(gsz));
        memcpy(hgt_emu_lsize, lsz, sizeof(lsz));
        hgt_parallel_for(g->emu_pool, (int64_t)gsz[j.outer], emu_chunk, &j);
        g->pending[g->n_pending].ev = NULL;
        g->pending[g->n_pending].name = k->name;
        g->pending[g->n_pending].emu_ms = hgt_now_ms() - t0;
        g->n_pending++;
        return 0;
    }
    cl_event ev = NULL;
    cl_int rc = g->api.clEnqueueNDRangeKernel(g->queue, k->k, work_dims, NULL, gsz, use_local ? lsz : NULL, 0, NULL,
                                              g->profiling ? &ev : NULL);
    if (rc != CL_SUCCESS) {
        gpu_error(g, "clEnqueueNDRangeKernel(%s, global %zux%zux%zu, local %zux%zux%zu) failed: %d", k->name, gsz[0],
                  gsz[1], gsz[2], lsz[0], lsz[1], lsz[2], rc);
        return -1;
    }
    g->pending[g->n_pending].ev = ev;
    g->pending[g->n_pending].name = k->name;
    g->pending[g->n_pending].emu_ms = 0;
    g->n_pending++;
    return 0;
}

int hgt_gpu_finish(HgtGpu *g, HgtProfile *p)
{
    char label[HGT_NAME_LEN + 8];
    double t0 = hgt_now_ms();
    cl_int frc;
    if (!g->info.emulated && (frc = g->api.clFinish(g->queue)) != CL_SUCCESS) {
        gpu_error(g, "clFinish failed: %d", frc);
        return -1;
    }
    /* Without event profiling only the host-side wait is known. */
    if (!g->info.emulated && !g->profiling)
        hgt_prof_add(p, "gpu_wait", hgt_now_ms() - t0);
    for (int i = 0; i < g->n_pending; i++) {
        cl_event ev = g->pending[i].ev;
        cl_ulong q = 0, s = 0, e = 0;
        if (g->info.emulated) {
            snprintf(label, sizeof(label), "kernel:%s", g->pending[i].name);
            hgt_prof_add(p, label, g->pending[i].emu_ms);
            continue;
        }
        if (!ev)
            continue;
        if (g->api.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_QUEUED, sizeof(q), &q, NULL) == CL_SUCCESS &&
            g->api.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(s), &s, NULL) == CL_SUCCESS &&
            g->api.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(e), &e, NULL) == CL_SUCCESS) {
            snprintf(label, sizeof(label), "kernel:%s", g->pending[i].name);
            hgt_prof_add(p, label, (e - s) / 1e6);
            snprintf(label, sizeof(label), "queue:%s", g->pending[i].name);
            hgt_prof_add(p, label, (s - q) / 1e6);
        }
        g->api.clReleaseEvent(ev);
    }
    g->n_pending = 0;
    return 0;
}

void hgt_gpu_close(HgtGpu *g)
{
    if (!g)
        return;
    if (g->queue)
        hgt_gpu_finish(g, NULL);
    for (int i = 0; i < g->n_kernels; i++) {
        if (g->kernels[i]->k)
            g->api.clReleaseKernel(g->kernels[i]->k);
        free(g->kernels[i]);
    }
    for (int i = 0; i < g->n_programs; i++)
        g->api.clReleaseProgram(g->programs[i].prog);
    if (g->queue)
        g->api.clReleaseCommandQueue(g->queue);
    if (g->ctx)
        g->api.clReleaseContext(g->ctx);
    if (g->api.handle)
        cl_api_unload(&g->api);
    hgt_cpu_destroy(g->emu_pool);
    free(g);
}
