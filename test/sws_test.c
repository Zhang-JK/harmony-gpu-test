/*
 * Correctness check (and rough timing) of the NV12 -> NV12 rescale in three implementations:
 *   ffmpeg : libswscale itself (sws_scale), once forced to its C path and once with native CPU flags
 *   proto  : ref/sws_ref.c, the extracted C path
 *   emu/cl : cl/sws_nv12.cl, compiled as C (emu) and through a real OpenCL runtime (cl)
 *
 * Required to be bit-exact: ffmpeg(C) == proto(C), proto == emu, proto == cl.
 * Informational: ffmpeg(native) vs proto with the matching filter alignment.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <libavutil/cpu.h>
#include <libswscale/swscale.h>

#include "sws_cl.h"
#include "sws_ref.h"

typedef struct Case {
    int sw, sh, dw, dh;
    const char *scaler;
} Case;

static const Case kDefaultCases[] = {
    { 1920, 1080, 1280, 720, "bicubic" }, /* ff_hwdec_hwenc 1080p -> 720p */
    { 1920, 1080, 1280, 720, "bilinear" },
    { 1920, 1080, 1280, 720, "lanczos" },
    { 1920, 1080, 1280, 720, "area" },
    { 1920, 1080, 1280, 720, "point" },
    { 1920, 1080, 1280, 720, "bicublin" },
    { 1920, 1080, 1280, 720, "spline" },
    { 3840, 2160, 1920, 1080, "bicubic" },
    { 1280, 720, 1920, 1080, "bicubic" },  /* upscale */
    { 640, 360, 1920, 1080, "lanczos" },   /* 3x upscale */
    { 1920, 1080, 1920, 540, "bicubic" },  /* vertical only */
    { 1920, 1080, 960, 1080, "bicubic" },  /* horizontal only */
    { 1917, 1079, 853, 481, "bicubic" },   /* odd sizes, ceil'd chroma */
    { 1920, 1080, 426, 240, "bicubic" },   /* large downscale ratio, long filters */
};

typedef struct Frame {
    int w, h, cw, ch;
    uint8_t *y, *uv;
} Frame;

typedef struct Diff {
    long mismatches;
    int max_abs;
} Diff;

static int g_failures;

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int scaler_flags(const char *s)
{
    static const struct {
        const char *name;
        int flag;
    } k[] = {
        { "bicubic", SWS_REF_BICUBIC }, { "bilinear", SWS_REF_BILINEAR }, { "lanczos", SWS_REF_LANCZOS },
        { "area", SWS_REF_AREA },       { "point", SWS_REF_POINT },       { "bicublin", SWS_REF_BICUBLIN },
        { "spline", SWS_REF_SPLINE },   { "gauss", SWS_REF_GAUSS },       { "sinc", SWS_REF_SINC },
        { "x", SWS_REF_X },
    };
    for (size_t i = 0; i < sizeof(k) / sizeof(k[0]); i++)
        if (!strcmp(s, k[i].name))
            return k[i].flag;
    return -1;
}

static int frame_alloc(Frame *f, int w, int h)
{
    f->w = w;
    f->h = h;
    f->cw = (w + 1) / 2;
    f->ch = (h + 1) / 2;
    f->y = malloc((size_t)w * h);
    f->uv = malloc((size_t)f->cw * 2 * f->ch);
    return f->y && f->uv ? 0 : -1;
}

static void frame_free(Frame *f)
{
    free(f->y);
    free(f->uv);
    memset(f, 0, sizeof(*f));
}

static uint32_t lcg(uint32_t *s)
{
    *s = *s * 1664525u + 1013904223u;
    return *s >> 24;
}

/* Quadrants: smooth gradient, 8px 16/235 checker, noise, 1px 0/255 stripes (clip/overshoot stress). */
static uint8_t pattern(int x, int y, int w, int h, uint32_t *rng, int salt)
{
    int qx = x * 2 / w, qy = y * 2 / h;
    switch (qy * 2 + qx) {
    case 0: return (uint8_t)((x * 3 + y * 2 + salt) & 0xFF);
    case 1: return ((x >> 3) ^ (y >> 3)) & 1 ? 235 : 16;
    case 2: return (uint8_t)lcg(rng);
    default: return ((x + salt) & 1) ? 255 : 0;
    }
}

static void fill_pattern(Frame *f)
{
    uint32_t rng = 12345;
    for (int y = 0; y < f->h; y++)
        for (int x = 0; x < f->w; x++)
            f->y[(size_t)y * f->w + x] = pattern(x, y, f->w, f->h, &rng, 0);
    for (int y = 0; y < f->ch; y++)
        for (int x = 0; x < f->cw; x++) {
            f->uv[(size_t)y * f->cw * 2 + 2 * x] = pattern(x, y, f->cw, f->ch, &rng, 7);
            f->uv[(size_t)y * f->cw * 2 + 2 * x + 1] = pattern(f->cw - 1 - x, y, f->cw, f->ch, &rng, 3);
        }
}

static Diff diff_frames(const Frame *a, const Frame *b)
{
    Diff d = { 0, 0 };
    size_t ny = (size_t)a->w * a->h, nuv = (size_t)a->cw * 2 * a->ch;
    for (size_t i = 0; i < ny + nuv; i++) {
        int va = i < ny ? a->y[i] : a->uv[i - ny];
        int vb = i < ny ? b->y[i] : b->uv[i - ny];
        int e = abs(va - vb);
        if (e) {
            d.mismatches++;
            if (e > d.max_abs)
                d.max_abs = e;
        }
    }
    return d;
}

static void report(const char *what, Diff d, int required)
{
    const char *verdict = d.mismatches == 0 ? "bit-exact" : (required ? "MISMATCH" : "differs");
    printf("    %-26s %-9s", what, verdict);
    if (d.mismatches)
        printf(" (%ld samples, max |diff| %d)", d.mismatches, d.max_abs);
    printf("\n");
    if (required && d.mismatches)
        g_failures++;
}

static double run_ffmpeg(const Frame *src, Frame *dst, int flags, int force_c, int iters)
{
    double best = 1e30;
    av_force_cpu_flags(force_c ? 0 : -1);
    struct SwsContext *ctx =
        sws_getContext(src->w, src->h, AV_PIX_FMT_NV12, dst->w, dst->h, AV_PIX_FMT_NV12, flags, NULL, NULL, NULL);
    av_force_cpu_flags(-1);
    if (!ctx) {
        fprintf(stderr, "sws_getContext failed\n");
        g_failures++;
        return -1;
    }
    const uint8_t *s[4] = { src->y, src->uv, NULL, NULL };
    const int ss[4] = { src->w, src->cw * 2, 0, 0 };
    uint8_t *d[4] = { dst->y, dst->uv, NULL, NULL };
    const int ds[4] = { dst->w, dst->cw * 2, 0, 0 };
    for (int i = 0; i < iters; i++) {
        double t0 = now_ms();
        sws_scale(ctx, s, ss, 0, src->h, d, ds);
        double t = now_ms() - t0;
        if (t < best)
            best = t;
    }
    sws_freeContext(ctx);
    return best;
}

static double run_proto(SwsRefNv12 *c, const Frame *src, Frame *dst, int iters)
{
    double best = 1e30;
    for (int i = 0; i < iters; i++) {
        double t0 = now_ms();
        sws_ref_nv12_scale(c, src->y, src->w, src->uv, src->cw * 2, dst->y, dst->w, dst->uv, dst->cw * 2);
        double t = now_ms() - t0;
        if (t < best)
            best = t;
    }
    return best;
}

static int run_cl(SwsCl *cl, const Frame *src, Frame *dst, int iters, SwsClTiming *best)
{
    best->total_ms = 1e30;
    for (int i = 0; i < iters; i++) {
        SwsClTiming t;
        if (sws_cl_scale(cl, src->y, src->w, src->uv, src->cw * 2, dst->y, dst->w, dst->uv, dst->cw * 2, &t) < 0)
            return -1;
        if (t.total_ms < best->total_ms)
            *best = t;
    }
    return 0;
}

static SwsRefCpu native_cpu(void)
{
    int f = av_get_cpu_flags();
#if defined(__aarch64__)
    return (f & AV_CPU_FLAG_NEON) ? SWS_REF_CPU_NEON : SWS_REF_CPU_C;
#elif defined(__x86_64__) || defined(__i386__)
    return (f & AV_CPU_FLAG_MMX) ? SWS_REF_CPU_MMX : SWS_REF_CPU_C;
#else
    (void)f;
    return SWS_REF_CPU_C;
#endif
}

static const char *cpu_name(SwsRefCpu c)
{
    return c == SWS_REF_CPU_NEON ? "neon" : c == SWS_REF_CPU_MMX ? "mmx" : "c";
}

typedef struct Options {
    int iters;
    int want_emu, want_cl, require_cl;
    SwsClConfig cl;
    Case cases[64];
    int n_cases;
} Options;

static void usage(const char *argv0)
{
    printf("usage: %s [--case SWxSH:DWxDH:scaler]... [--iters N] [--backends emu,cl] [--require-cl]\n"
           "          [--cl-lib PATH] [--local WxH]\n"
           "scalers: bicubic bilinear lanczos area point bicublin spline gauss sinc x\n",
           argv0);
}

static int parse(Options *o, int argc, char **argv)
{
    memset(o, 0, sizeof(*o));
    o->iters = 3;
    o->want_emu = o->want_cl = 1;
    o->cl.local[0] = 32;
    o->cl.local[1] = 2;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--case") && v) {
            static char names[64][16];
            Case *c = &o->cases[o->n_cases];
            if (o->n_cases >= 64 || sscanf(v, "%dx%d:%dx%d:%15s", &c->sw, &c->sh, &c->dw, &c->dh, names[o->n_cases]) != 5)
                return -1;
            c->scaler = names[o->n_cases++];
            i++;
        } else if (!strcmp(a, "--iters") && v) {
            o->iters = atoi(v) > 0 ? atoi(v) : 1;
            i++;
        } else if (!strcmp(a, "--backends") && v) {
            o->want_emu = strstr(v, "emu") != NULL;
            o->want_cl = strstr(v, "cl") != NULL;
            i++;
        } else if (!strcmp(a, "--require-cl")) {
            o->require_cl = 1;
        } else if (!strcmp(a, "--cl-lib") && v) {
            o->cl.lib_path = v;
            i++;
        } else if (!strcmp(a, "--local") && v) {
            if (sscanf(v, "%zux%zu", &o->cl.local[0], &o->cl.local[1]) != 2)
                return -1;
            i++;
        } else {
            return -1;
        }
    }
    if (!o->n_cases) {
        o->n_cases = sizeof(kDefaultCases) / sizeof(kDefaultCases[0]);
        memcpy(o->cases, kDefaultCases, sizeof(kDefaultCases));
    }
    return 0;
}

int main(int argc, char **argv)
{
    Options o;
    if (parse(&o, argc, argv) < 0) {
        usage(argv[0]);
        return 2;
    }
    SwsRefCpu cpu = native_cpu();
    printf("swscale %u.%u.%u, native cpu filter alignment: %s, iters %d\n", LIBSWSCALE_VERSION_MAJOR,
           LIBSWSCALE_VERSION_MINOR, LIBSWSCALE_VERSION_MICRO, cpu_name(cpu), o.iters);

    int cl_available = o.want_cl;
    for (int ci = 0; ci < o.n_cases; ci++) {
        const Case *cs = &o.cases[ci];
        int flags = scaler_flags(cs->scaler);
        if (flags < 0) {
            fprintf(stderr, "unknown scaler %s\n", cs->scaler);
            return 2;
        }
        Frame src, ff_c, ff_native, proto_c, proto_native, gpu;
        if (frame_alloc(&src, cs->sw, cs->sh) || frame_alloc(&ff_c, cs->dw, cs->dh) ||
            frame_alloc(&ff_native, cs->dw, cs->dh) || frame_alloc(&proto_c, cs->dw, cs->dh) ||
            frame_alloc(&proto_native, cs->dw, cs->dh) || frame_alloc(&gpu, cs->dw, cs->dh)) {
            fprintf(stderr, "out of memory\n");
            return 1;
        }
        fill_pattern(&src);

        SwsRefOptions opt;
        SwsRefNv12 ref_c, ref_native;
        sws_ref_default_options(&opt);
        opt.flags = flags;
        opt.cpu = SWS_REF_CPU_C;
        int rc = sws_ref_nv12_init(&ref_c, cs->sw, cs->sh, cs->dw, cs->dh, &opt);
        opt.cpu = cpu;
        rc |= sws_ref_nv12_init(&ref_native, cs->sw, cs->sh, cs->dw, cs->dh, &opt);
        printf("\n[%d] %dx%d -> %dx%d %s", ci, cs->sw, cs->sh, cs->dw, cs->dh, cs->scaler);
        if (rc < 0) {
            printf(": prototype init failed\n");
            g_failures++;
            continue;
        }
        printf("  taps: hY=%d hC=%d vY=%d vC=%d (native %d/%d/%d/%d)\n", ref_c.h_lum.size, ref_c.h_chr.size,
               ref_c.v_lum.size, ref_c.v_chr.size, ref_native.h_lum.size, ref_native.h_chr.size,
               ref_native.v_lum.size, ref_native.v_chr.size);

        double t_ff_c = run_ffmpeg(&src, &ff_c, flags, 1, 1);
        double t_ff = run_ffmpeg(&src, &ff_native, flags, 0, o.iters);
        double t_proto = run_proto(&ref_c, &src, &proto_c, o.iters);
        run_proto(&ref_native, &src, &proto_native, 1);
        (void)t_ff_c;

        report("ffmpeg(C) vs proto(C)", diff_frames(&ff_c, &proto_c), 1);
        char label[64];
        snprintf(label, sizeof(label), "ffmpeg(native) vs proto(%s)", cpu_name(cpu));
        report(label, diff_frames(&ff_native, &proto_native), 0);

        printf("    time  ffmpeg(native) %.2f ms  proto(C) %.2f ms\n", t_ff, t_proto);

        for (int b = 0; b < 2; b++) {
            SwsClMode mode = b == 0 ? SWS_CL_EMULATED : SWS_CL_OPENCL;
            if ((mode == SWS_CL_EMULATED && !o.want_emu) || (mode == SWS_CL_OPENCL && !cl_available))
                continue;
            SwsClConfig cfg = o.cl;
            cfg.mode = mode;
            SwsCl *cl = NULL;
            char err[4096];
            if (sws_cl_create(&cl, &ref_native, &cfg, err, sizeof(err)) < 0) {
                printf("    %s backend unavailable: %s\n", mode == SWS_CL_OPENCL ? "cl" : "emu", err);
                if (mode == SWS_CL_OPENCL) {
                    cl_available = 0;
                    if (o.require_cl)
                        g_failures++;
                }
                continue;
            }
            if (ci == 0 || mode == SWS_CL_OPENCL)
                printf("    %s: %s\n", mode == SWS_CL_OPENCL ? "cl" : "emu", sws_cl_describe(cl));
            SwsClTiming t;
            memset(gpu.y, 0xAA, (size_t)gpu.w * gpu.h);
            memset(gpu.uv, 0xAA, (size_t)gpu.cw * 2 * gpu.ch);
            if (run_cl(cl, &src, &gpu, mode == SWS_CL_OPENCL ? o.iters : 1, &t) < 0) {
                printf("    %s: scale failed\n", mode == SWS_CL_OPENCL ? "cl" : "emu");
                g_failures++;
            } else {
                snprintf(label, sizeof(label), "proto(%s) vs %s", cpu_name(cpu), mode == SWS_CL_OPENCL ? "cl" : "emu");
                report(label, diff_frames(&proto_native, &gpu), 1);
                if (mode == SWS_CL_OPENCL)
                    printf("    time  cl total %.2f ms (upload %.2f, kernels %.2f, download %.2f)\n", t.total_ms,
                           t.upload_ms, t.kernel_ms, t.download_ms);
            }
            sws_cl_destroy(cl);
        }

        sws_ref_nv12_free(&ref_c);
        sws_ref_nv12_free(&ref_native);
        frame_free(&src);
        frame_free(&ff_c);
        frame_free(&ff_native);
        frame_free(&proto_c);
        frame_free(&proto_native);
        frame_free(&gpu);
    }

    printf("\n%s: %d required comparison(s) failed%s\n", g_failures ? "FAIL" : "PASS", g_failures,
           o.want_cl && !cl_available ? " (no OpenCL runtime, cl backend skipped)" : "");
    return g_failures ? 1 : 0;
}
