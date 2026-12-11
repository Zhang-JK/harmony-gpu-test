/*
 * hgt_runner: runs one algorithm's CPU and GPU implementations over a set of cases, checks
 * that the outputs agree and writes timings/profiling as JSON. Driven by tools/hgt.py.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>

#include "internal.h"

#define MAX_ITERS 1000

typedef struct Options {
    const char *algo, *data, *json, *save_outputs;
    int iters, warmup, threads, run_cpu, run_gpu, save_all;
    HgtGpuConfig gpu;
    double tol_max_abs, tol_mismatch;
    int list;
} Options;

typedef struct Run {
    int ok;
    char error[2048];
    int n;
    double wall[MAX_ITERS], cpu_time[MAX_ITERS];
    HgtProfile prof[MAX_ITERS];
    HgtTensorList out;
} Run;

static void usage(void)
{
    fprintf(stderr,
            "usage: hgt_runner --algo NAME --data DIR [options]\n"
            "       hgt_runner --list\n"
            "  --iters N            timed iterations per case (default 5)\n"
            "  --warmup N           untimed iterations first (default 1)\n"
            "  --backends cpu,gpu   which implementations to run (default both)\n"
            "  --threads N          CPU implementation threads, 0 = all cores (default 1)\n"
            "  --gpu-mode M         auto | opencl | emu (default auto: OpenCL, else emulated)\n"
            "  --cl-lib PATH        OpenCL library (default: HGT_CL_LIB or the vendor list)\n"
            "  --cl-cache DIR       cache compiled program binaries in DIR\n"
            "  --cl-options STR     extra OpenCL build options\n"
            "  --local X[xY[xZ]]    default work-group size (default 32x2; 0 = driver choice)\n"
            "  --emu-threads N      threads for the emulated GPU, 0 = all cores (default 0)\n"
            "  --tol-max-abs X      override the algorithm's tolerance\n"
            "  --tol-mismatch X     override the allowed fraction of differing elements\n"
            "  --json FILE          write results (default results.json)\n"
            "  --save-outputs DIR   save cpu/gpu outputs of failing cases (--save-all: every case)\n");
}

static int parse(Options *o, int argc, char **argv)
{
    memset(o, 0, sizeof(*o));
    o->iters = 5;
    o->warmup = 1;
    o->threads = 1;
    o->run_cpu = o->run_gpu = 1;
    o->json = "results.json";
    o->gpu.local[0] = 32;
    o->gpu.local[1] = 2;
    o->gpu.local[2] = 1;
    o->tol_max_abs = o->tol_mismatch = -1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
#define OPT(name) (!strcmp(a, name) && v && ++i)
        if (!strcmp(a, "--list"))
            o->list = 1;
        else if (!strcmp(a, "--save-all"))
            o->save_all = 1;
        else if (OPT("--algo"))
            o->algo = v;
        else if (OPT("--data"))
            o->data = v;
        else if (OPT("--iters"))
            o->iters = atoi(v);
        else if (OPT("--warmup"))
            o->warmup = atoi(v);
        else if (OPT("--threads"))
            o->threads = atoi(v);
        else if (OPT("--backends")) {
            o->run_cpu = strstr(v, "cpu") != NULL;
            o->run_gpu = strstr(v, "gpu") != NULL;
        } else if (OPT("--gpu-mode")) {
            o->gpu.mode = !strcmp(v, "opencl") ? HGT_GPU_OPENCL : !strcmp(v, "emu") ? HGT_GPU_EMU : HGT_GPU_AUTO;
        } else if (OPT("--cl-lib"))
            o->gpu.lib_path = v;
        else if (OPT("--cl-cache"))
            o->gpu.cache_dir = v;
        else if (OPT("--cl-options"))
            o->gpu.build_options = v;
        else if (OPT("--local")) {
            memset(o->gpu.local, 0, sizeof(o->gpu.local));
            sscanf(v, "%zux%zux%zu", &o->gpu.local[0], &o->gpu.local[1], &o->gpu.local[2]);
            for (int d = 1; d < 3; d++)
                if (o->gpu.local[0] && !o->gpu.local[d])
                    o->gpu.local[d] = 1;
        } else if (OPT("--emu-threads"))
            o->gpu.emu_threads = atoi(v);
        else if (OPT("--tol-max-abs"))
            o->tol_max_abs = atof(v);
        else if (OPT("--tol-mismatch"))
            o->tol_mismatch = atof(v);
        else if (OPT("--json"))
            o->json = v;
        else if (OPT("--save-outputs"))
            o->save_outputs = v;
        else
            return -1;
#undef OPT
    }
    if (o->iters < 1)
        o->iters = 1;
    if (o->iters > MAX_ITERS)
        o->iters = MAX_ITERS;
    if (o->warmup < 0)
        o->warmup = 0;
    return o->list || (o->algo && o->data) ? 0 : -1;
}

/* ---------------------------------------------------------------- JSON */

static void jstr(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\')
            fprintf(f, "\\%c", *s);
        else if ((unsigned char)*s < 0x20)
            fprintf(f, "\\u%04x", *s);
        else
            fputc(*s, f);
    }
    fputc('"', f);
}

static void jnum(FILE *f, double v)
{
    if (isfinite(v))
        fprintf(f, "%.6g", v);
    else
        fputs("null", f);
}

static void jkey(FILE *f, const char *k)
{
    jstr(f, k);
    fputc(':', f);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static double median(const double *v, int n)
{
    double tmp[MAX_ITERS];
    if (n <= 0)
        return NAN;
    memcpy(tmp, v, sizeof(double) * n);
    qsort(tmp, n, sizeof(double), cmp_double);
    return n % 2 ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

static void write_stats(FILE *f, const char *key, const double *v, int n)
{
    double lo = INFINITY, hi = -INFINITY, sum = 0;
    for (int i = 0; i < n; i++) {
        lo = fmin(lo, v[i]);
        hi = fmax(hi, v[i]);
        sum += v[i];
    }
    jkey(f, key);
    fputs("{", f);
    jkey(f, "median");
    jnum(f, median(v, n));
    fputs(",", f);
    jkey(f, "min");
    jnum(f, lo);
    fputs(",", f);
    jkey(f, "max");
    jnum(f, hi);
    fputs(",", f);
    jkey(f, "mean");
    jnum(f, n ? sum / n : NAN);
    fputs(",", f);
    jkey(f, "samples");
    fputs("[", f);
    for (int i = 0; i < n; i++) {
        if (i)
            fputs(",", f);
        jnum(f, v[i]);
    }
    fputs("]}", f);
}

/* Median per stage across iterations; a stage missing from an iteration counts as 0. */
static void write_stages(FILE *f, const Run *r, double *kernel_sum)
{
    char names[HGT_MAX_STAGES * 2][HGT_NAME_LEN + 8];
    int n = 0;
    *kernel_sum = 0;
    for (int i = 0; i < r->n; i++)
        for (int s = 0; s < r->prof[i].count; s++) {
            int found = 0;
            for (int k = 0; k < n && !found; k++)
                found = !strcmp(names[k], r->prof[i].name[s]);
            if (!found && n < HGT_MAX_STAGES * 2)
                snprintf(names[n++], sizeof(names[0]), "%s", r->prof[i].name[s]);
        }
    jkey(f, "stages");
    fputs("{", f);
    for (int k = 0; k < n; k++) {
        double v[MAX_ITERS];
        for (int i = 0; i < r->n; i++) {
            v[i] = 0;
            for (int s = 0; s < r->prof[i].count; s++)
                if (!strcmp(r->prof[i].name[s], names[k]))
                    v[i] = r->prof[i].ms[s];
        }
        double m = median(v, r->n);
        if (!strncmp(names[k], "kernel:", 7))
            *kernel_sum += m;
        if (k)
            fputs(",", f);
        jkey(f, names[k]);
        jnum(f, m);
    }
    fputs("}", f);
}

static void write_tensor_meta(FILE *f, const HgtTensor *t)
{
    fputs("{", f);
    jkey(f, "name");
    jstr(f, t->name);
    fputs(",", f);
    jkey(f, "dtype");
    jstr(f, hgt_dtype_name(t->dtype));
    fputs(",", f);
    jkey(f, "shape");
    fputs("[", f);
    for (int i = 0; i < t->ndim; i++)
        fprintf(f, "%s%lld", i ? "," : "", (long long)t->dims[i]);
    fputs("]}", f);
}

static void write_run(FILE *f, const char *key, const Run *r, double prepare_ms, double *median_out,
                      double *kernel_out)
{
    jkey(f, key);
    fputs("{", f);
    jkey(f, "ok");
    fputs(r->ok ? "true" : "false", f);
    if (!r->ok) {
        fputs(",", f);
        jkey(f, "error");
        jstr(f, r->error);
    }
    if (prepare_ms >= 0) {
        fputs(",", f);
        jkey(f, "prepare_ms");
        jnum(f, prepare_ms);
    }
    *median_out = NAN;
    *kernel_out = NAN;
    if (r->ok) {
        fputs(",", f);
        write_stats(f, "wall_ms", r->wall, r->n);
        fputs(",", f);
        write_stats(f, "cpu_time_ms", r->cpu_time, r->n);
        fputs(",", f);
        write_stages(f, r, kernel_out);
        *median_out = median(r->wall, r->n);
        fputs(",", f);
        jkey(f, "outputs");
        fputs("[", f);
        for (int i = 0; i < r->out.count; i++) {
            if (i)
                fputs(",", f);
            write_tensor_meta(f, &r->out.t[i]);
        }
        fputs("]", f);
    }
    fputs("}", f);
}

/* ---------------------------------------------------------------- running */

static double cpu_time_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

typedef int (*IterFn)(void *ctx, HgtTensorList *out, HgtProfile *p);

static void run_iters(Run *r, const Options *o, IterFn fn, void *ctx, const HgtGpu *g)
{
    r->ok = 1;
    for (int i = 0; i < o->warmup + o->iters; i++) {
        HgtProfile *p = &r->prof[r->n];
        memset(p, 0, sizeof(*p));
        double c0 = cpu_time_ms(), t0 = hgt_now_ms();
        int rc = fn(ctx, &r->out, p);
        double t1 = hgt_now_ms(), c1 = cpu_time_ms();
        if (rc < 0) {
            r->ok = 0;
            if (!r->error[0] && g && hgt_gpu_last_error(g)[0])
                snprintf(r->error, sizeof(r->error), "%s", hgt_gpu_last_error(g));
            else if (!r->error[0])
                snprintf(r->error, sizeof(r->error), "implementation returned %d", rc);
            return;
        }
        if (i >= o->warmup) {
            r->wall[r->n] = t1 - t0;
            r->cpu_time[r->n] = c1 - c0;
            r->n++;
        }
    }
}

typedef struct Ctx {
    const HgtAlgorithm *a;
    void *state, *gstate;
    const HgtCase *c;
    HgtCpu *cpu;
    HgtGpu *gpu;
} Ctx;

static int cpu_iter(void *p, HgtTensorList *out, HgtProfile *prof)
{
    Ctx *x = p;
    return x->a->cpu_run(x->state, x->c, x->cpu, out, prof);
}

static int gpu_iter(void *p, HgtTensorList *out, HgtProfile *prof)
{
    Ctx *x = p;
    return x->a->gpu_run(x->state, x->gstate, x->c, x->gpu, out, prof);
}

static void save_outputs(const char *root, const char *case_id, const char *side, const HgtTensorList *l)
{
    char path[1024];
    mkdir(root, 0755);
    snprintf(path, sizeof(path), "%s/%s", root, case_id);
    mkdir(path, 0755);
    for (int i = 0; i < l->count; i++) {
        snprintf(path, sizeof(path), "%s/%s/%s.%s.hgt", root, case_id, l->t[i].name, side);
        hgt_tensor_save(&l->t[i], path);
    }
}

static const HgtAlgorithm *find_algo(const char *name)
{
    for (int i = 0; i < hgt_algorithm_count; i++)
        if (!strcmp(hgt_algorithms[i]->name, name))
            return hgt_algorithms[i];
    return NULL;
}

int main(int argc, char **argv)
{
    Options o;
    if (parse(&o, argc, argv) < 0) {
        usage();
        return 2;
    }
    if (o.list) {
        for (int i = 0; i < hgt_algorithm_count; i++)
            printf("%s\t%s\n", hgt_algorithms[i]->name, hgt_algorithms[i]->description);
        return 0;
    }
    const HgtAlgorithm *a = find_algo(o.algo);
    if (!a) {
        fprintf(stderr, "unknown algorithm %s (see --list)\n", o.algo);
        return 2;
    }
    HgtTolerance tol = a->tolerance;
    if (o.tol_max_abs >= 0)
        tol.max_abs = o.tol_max_abs;
    if (o.tol_mismatch >= 0)
        tol.mismatch_ratio = o.tol_mismatch;

    char **cases;
    int n_cases;
    if (hgt_case_list(o.data, &cases, &n_cases) < 0 || n_cases == 0) {
        fprintf(stderr, "no cases under %s\n", o.data);
        return 2;
    }

    HgtCpu *cpu = hgt_cpu_create(o.threads);
    HgtGpu *gpu = NULL;
    char err[2048];
    if (o.run_gpu && hgt_gpu_open(&gpu, &o.gpu, err, sizeof(err)) < 0) {
        fprintf(stderr, "GPU unavailable: %s\n", err);
        return 3;
    }
    const HgtGpuInfo *gi = gpu ? hgt_gpu_info(gpu) : NULL;
    if (gi)
        fprintf(stderr, "gpu: %s\n%s%s", gi->description, gi->fallback_reason[0] ? "  fallback because:\n" : "",
                gi->fallback_reason);

    FILE *f = fopen(o.json, "w");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", o.json);
        return 2;
    }
    fputs("{", f);
    jkey(f, "tool");
    jstr(f, "hgt_runner");
    fputs(",", f);
    jkey(f, "algorithm");
    jstr(f, a->name);
    fputs(",", f);
    jkey(f, "config");
    fprintf(f, "{\"iters\":%d,\"warmup\":%d,\"cpu_threads\":%d,\"cpu_online\":%d,\"local\":[%zu,%zu,%zu],", o.iters,
            o.warmup, hgt_cpu_threads(cpu), hgt_cpu_online(), o.gpu.local[0], o.gpu.local[1], o.gpu.local[2]);
    jkey(f, "tolerance");
    fputs("{", f);
    jkey(f, "max_abs");
    jnum(f, tol.max_abs);
    fputs(",", f);
    jkey(f, "mismatch_ratio");
    jnum(f, tol.mismatch_ratio);
    fputs("}},", f);
    jkey(f, "cases");
    fputs("[", f);

    int passed = 0, failed = 0, errors = 0;
    for (int ci = 0; ci < n_cases; ci++) {
        HgtCase c;
        Ctx x = { a, NULL, NULL, &c, cpu, gpu };
        static Run rc_cpu, rc_gpu;
        memset(&rc_cpu, 0, sizeof(rc_cpu));
        memset(&rc_gpu, 0, sizeof(rc_gpu));
        double init_ms = NAN, prepare_ms = -1;
        char case_err[2048] = "";

        if (ci)
            fputs(",", f);
        fputs("{", f);
        if (hgt_case_load(&c, cases[ci], case_err, sizeof(case_err)) < 0) {
            jkey(f, "id");
            jstr(f, cases[ci]);
            fputs(",", f);
            jkey(f, "error");
            jstr(f, case_err);
            fputs("}", f);
            fprintf(stderr, "%s: %s\n", cases[ci], case_err);
            errors++;
            continue;
        }
        hgt_gpu_clear_error(gpu);
        double t0 = hgt_now_ms();
        if (a->init && a->init(&c, &x.state, case_err, sizeof(case_err)) < 0) {
            if (!case_err[0])
                snprintf(case_err, sizeof(case_err), "init failed");
        } else {
            init_ms = hgt_now_ms() - t0;
            if (o.run_cpu)
                run_iters(&rc_cpu, &o, cpu_iter, &x, NULL);
            if (gpu) {
                t0 = hgt_now_ms();
                if (a->gpu_prepare && a->gpu_prepare(x.state, &c, gpu, &x.gstate, rc_gpu.error, sizeof(rc_gpu.error)) < 0) {
                    rc_gpu.ok = 0;
                    if (!rc_gpu.error[0])
                        snprintf(rc_gpu.error, sizeof(rc_gpu.error), "gpu_prepare failed%s%s",
                                 hgt_gpu_last_error(gpu)[0] ? ": " : "", hgt_gpu_last_error(gpu));
                } else {
                    prepare_ms = hgt_now_ms() - t0;
                    run_iters(&rc_gpu, &o, gpu_iter, &x, gpu);
                }
            }
        }

        jkey(f, "id");
        jstr(f, c.id);
        fputs(",", f);
        jkey(f, "inputs");
        fputs("[", f);
        for (int i = 0; i < c.inputs.count; i++) {
            if (i)
                fputs(",", f);
            write_tensor_meta(f, &c.inputs.t[i]);
        }
        fputs("],", f);
        jkey(f, "params");
        fputs("{", f);
        for (int i = 0; i < c.n_params; i++) {
            if (i)
                fputs(",", f);
            jkey(f, c.keys[i]);
            jstr(f, c.values[i]);
        }
        fputs("}", f);
        if (case_err[0]) {
            fputs(",", f);
            jkey(f, "error");
            jstr(f, case_err);
        }
        fputs(",", f);
        jkey(f, "init_ms");
        jnum(f, init_ms);

        double cpu_med = NAN, gpu_med = NAN, cpu_k, gpu_k = NAN;
        if (o.run_cpu && !case_err[0]) {
            fputs(",", f);
            write_run(f, "cpu", &rc_cpu, -1, &cpu_med, &cpu_k);
        }
        if (gpu && !case_err[0]) {
            fputs(",", f);
            write_run(f, "gpu", &rc_gpu, prepare_ms, &gpu_med, &gpu_k);
        }

        int pass = -1;
        if (rc_cpu.ok && rc_gpu.ok) {
            HgtCompare cmp[HGT_MAX_TENSORS];
            int n_cmp;
            pass = hgt_compare_outputs(&rc_cpu.out, &rc_gpu.out, &tol, cmp, &n_cmp);
            fputs(",", f);
            jkey(f, "compare");
            fprintf(f, "{\"pass\":%s,\"outputs\":[", pass ? "true" : "false");
            for (int i = 0; i < n_cmp; i++) {
                HgtCompare *r = &cmp[i];
                fprintf(f, "%s{\"name\":", i ? "," : "");
                jstr(f, r->name);
                fprintf(f, ",\"shape_ok\":%s,\"pass\":%s,\"elements\":%lld,\"mismatches\":%lld,\"max_abs\":",
                        r->shape_ok ? "true" : "false", r->pass ? "true" : "false", (long long)r->elements,
                        (long long)r->mismatches);
                jnum(f, r->max_abs);
                fputs(",\"max_rel\":", f);
                jnum(f, r->max_rel);
                fputs(",\"rmse\":", f);
                jnum(f, r->rmse);
                fputs(",\"psnr_db\":", f);
                jnum(f, r->psnr_db >= 0 ? r->psnr_db : NAN);
                fputs("}", f);
            }
            fputs("]}", f);
            fputs(",", f);
            jkey(f, "speedup");
            jnum(f, cpu_med / gpu_med);
            fputs(",", f);
            jkey(f, "speedup_kernel_only");
            jnum(f, gpu_k > 0 ? cpu_med / gpu_k : NAN);
            if (o.save_outputs && (o.save_all || !pass)) {
                save_outputs(o.save_outputs, c.id, "cpu", &rc_cpu.out);
                save_outputs(o.save_outputs, c.id, "gpu", &rc_gpu.out);
            }
        }
        fputs("}", f);
        fflush(f);

        if (case_err[0] || (o.run_cpu && !rc_cpu.ok) || (gpu && !rc_gpu.ok))
            errors++;
        else if (pass == 1)
            passed++;
        else if (pass == 0)
            failed++;
        fprintf(stderr, "%-12s cpu %8.3f ms | gpu %8.3f ms (kernels %.3f) | x%-6.2f | %s%s%s\n", c.id, cpu_med,
                gpu_med, gpu_k, cpu_med / gpu_med,
                case_err[0] ? "ERROR " : pass == 1 ? "PASS" : pass == 0 ? "FAIL" : "-",
                case_err[0] ? case_err : (!rc_cpu.ok && o.run_cpu) ? rc_cpu.error : "",
                (gpu && !rc_gpu.ok && !case_err[0]) ? rc_gpu.error : "");

        if (gpu && a->gpu_release && x.gstate)
            a->gpu_release(x.gstate, gpu);
        if (a->release && x.state)
            a->release(x.state);
        hgt_tensor_list_free(&rc_cpu.out);
        hgt_tensor_list_free(&rc_gpu.out);
        hgt_case_free(&c);
    }
    fputs("],", f);

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    jkey(f, "gpu");
    if (gi) {
        fputs("{", f);
        jkey(f, "description");
        jstr(f, gi->description);
        fprintf(f, ",\"emulated\":%s,\"open_ms\":", gi->emulated ? "true" : "false");
        jnum(f, gi->open_ms);
        fputs(",\"compile_ms\":", f);
        jnum(f, gi->compile_ms);
        fprintf(f, ",\"cache_hits\":%d,\"cache_misses\":%d,\"fallback_reason\":", gi->cache_hits, gi->cache_misses);
        jstr(f, gi->fallback_reason);
        fputs("}", f);
    } else {
        fputs("null", f);
    }
    fprintf(f, ",\"summary\":{\"cases\":%d,\"passed\":%d,\"failed\":%d,\"errors\":%d},\"peak_rss_kb\":%ld}\n",
            n_cases, passed, failed, errors, ru.ru_maxrss);
    fclose(f);

    fprintf(stderr, "%d case(s): %d pass, %d fail, %d error -> %s\n", n_cases, passed, failed, errors, o.json);
    hgt_gpu_close(gpu);
    hgt_cpu_destroy(cpu);
    for (int i = 0; i < n_cases; i++)
        free(cases[i]);
    free(cases);
    return failed || errors ? 1 : 0;
}
