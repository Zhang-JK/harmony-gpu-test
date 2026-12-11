/*
 * harmony-gpu-test (hgt): the API an algorithm implements against.
 *
 * An algorithm lives in algorithms/<name>/ and provides
 *   algorithm.json   inputs/params spec, read by tools/hgt.py to generate random cases
 *   cpu.c            CPU implementation
 *   gpu.c + kernels.cl  GPU implementation (OpenCL C; also runs emulated where no driver exists)
 * and defines `const HgtAlgorithm hgt_algo_<name>`. CMake registers every folder automatically.
 */
#ifndef HGT_H
#define HGT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------- tensors */

typedef enum HgtDtype {
    HGT_U8 = 0,
    HGT_I8 = 1,
    HGT_U16 = 2,
    HGT_I16 = 3,
    HGT_U32 = 4,
    HGT_I32 = 5,
    HGT_F32 = 6,
} HgtDtype;

#define HGT_MAX_DIMS 6
#define HGT_MAX_TENSORS 8
#define HGT_NAME_LEN 32

/* Row-major; images are [H, W, C], video [T, H, W, C], parameter vectors [N]. */
typedef struct HgtTensor {
    char name[HGT_NAME_LEN];
    HgtDtype dtype;
    int ndim;
    int64_t dims[HGT_MAX_DIMS];
    void *data;
    size_t bytes;
} HgtTensor;

typedef struct HgtTensorList {
    HgtTensor t[HGT_MAX_TENSORS];
    int count;
} HgtTensorList;

size_t hgt_dtype_size(HgtDtype d);
const char *hgt_dtype_name(HgtDtype d);
int64_t hgt_tensor_elems(const HgtTensor *t);
/* Dimension i, or 1 when the tensor has fewer dimensions (so [H, W] reads as C = 1). */
int64_t hgt_dim(const HgtTensor *t, int i);

/*
 * Returns the output tensor `name`, allocating it on first use. Implementations call this
 * on every iteration; later calls return the same buffer (and fail if the shape changed).
 */
HgtTensor *hgt_output(HgtTensorList *out, const char *name, HgtDtype dtype, int ndim, const int64_t *dims);
void hgt_tensor_list_free(HgtTensorList *l);

/* ---------------------------------------------------------------- cases */

#define HGT_MAX_PARAMS 32

typedef struct HgtCase {
    char id[64];
    HgtTensorList inputs;
    int n_params;
    char keys[HGT_MAX_PARAMS][HGT_NAME_LEN];
    char values[HGT_MAX_PARAMS][128];
} HgtCase;

const HgtTensor *hgt_input(const HgtCase *c, const char *name);
int hgt_param_has(const HgtCase *c, const char *key);
long hgt_param_int(const HgtCase *c, const char *key, long def);
double hgt_param_double(const HgtCase *c, const char *key, double def);
const char *hgt_param_str(const HgtCase *c, const char *key, const char *def);

/* ---------------------------------------------------------------- profiling */

#define HGT_MAX_STAGES 48

/* Named stage timings of one iteration; repeated adds to a name accumulate. */
typedef struct HgtProfile {
    int count;
    char name[HGT_MAX_STAGES][HGT_NAME_LEN + 8];
    double ms[HGT_MAX_STAGES];
} HgtProfile;

double hgt_now_ms(void);
void hgt_prof_add(HgtProfile *p, const char *name, double ms);

/* ---------------------------------------------------------------- CPU */

typedef struct HgtCpu HgtCpu;

int hgt_cpu_threads(const HgtCpu *cpu);
/* Splits [0, n) into contiguous chunks over the pool; fn is called once per non-empty chunk. */
void hgt_parallel_for(HgtCpu *cpu, int64_t n, void (*fn)(void *ctx, int64_t begin, int64_t end), void *ctx);

/* ---------------------------------------------------------------- GPU */

typedef struct HgtGpu HgtGpu;
typedef struct HgtBuf HgtBuf;
typedef struct HgtKernel HgtKernel;

/* Generated per algorithm from kernels.cl (see cmake/gen_kernels.py). */
typedef union HgtEmuArg {
    void *ptr;
    uint8_t bytes[16];
} HgtEmuArg;
typedef struct HgtEmuKernel {
    const char *name;
    void (*fn)(const HgtEmuArg *args);
    int n_args;
} HgtEmuKernel;
typedef struct HgtKernelSource {
    const char *algorithm;
    const char *cl_source;
    const HgtEmuKernel *emu;
    int n_emu;
} HgtKernelSource;

/* The generated source of algorithms/<algo>/kernels.cl: HGT_DECLARE_KERNELS(algo) at file
 * scope, then pass &hgt_kernels_<algo> to hgt_gpu_kernel(). */
#define HGT_DECLARE_KERNELS(algo) extern const HgtKernelSource hgt_kernels_##algo

enum { HGT_MEM_READ = 1, HGT_MEM_WRITE = 2, HGT_MEM_RW = 3 };

int hgt_gpu_is_emulated(const HgtGpu *g);
/* Builds (or loads from the binary cache) the algorithm's program and returns a kernel. */
HgtKernel *hgt_gpu_kernel(HgtGpu *g, const HgtKernelSource *src, const char *name);
HgtBuf *hgt_gpu_alloc(HgtGpu *g, size_t bytes, int flags);
void hgt_gpu_free(HgtGpu *g, HgtBuf *b);
/* Blocking copies, timed into `p` as "upload" / "download" (p may be NULL). */
int hgt_gpu_write(HgtGpu *g, HgtBuf *b, const void *src, size_t bytes, HgtProfile *p);
int hgt_gpu_read(HgtGpu *g, HgtBuf *b, void *dst, size_t bytes, HgtProfile *p);
int hgt_gpu_arg_buf(HgtKernel *k, int index, HgtBuf *b);
int hgt_gpu_arg(HgtKernel *k, int index, size_t size, const void *value);
#define HGT_ARG(k, i, v) hgt_gpu_arg((k), (i), sizeof(v), &(v))
/*
 * Enqueues an NDRange of `work_dims` dimensions. `global` is rounded up to the work-group
 * size, so kernels must bounds-check. `local` NULL uses the runner's --local setting.
 */
int hgt_gpu_launch(HgtGpu *g, HgtKernel *k, int work_dims, const size_t *global, const size_t *local);
/* Waits for all launches; adds "kernel:<name>" device time and "queue:<name>" launch latency. */
int hgt_gpu_finish(HgtGpu *g, HgtProfile *p);

/* ---------------------------------------------------------------- algorithms */

typedef struct HgtTolerance {
    double max_abs;        /* largest allowed |cpu - gpu| per element */
    double mismatch_ratio; /* fraction of elements allowed to differ at all */
} HgtTolerance;

typedef struct HgtAlgorithm {
    const char *name;
    const char *description;
    HgtTolerance tolerance;

    /* Per case, shared by both implementations (e.g. filter tables). Optional. Timed as "init". */
    int (*init)(const HgtCase *c, void **state, char *err, size_t err_len);
    void (*release)(void *state);

    /* One iteration; fill the outputs via hgt_output(). Stages go to `p`. */
    int (*cpu_run)(void *state, const HgtCase *c, HgtCpu *cpu, HgtTensorList *out, HgtProfile *p);

    /* Per case: allocate device buffers, upload constant tables. Optional. Timed as "gpu_prepare". */
    int (*gpu_prepare)(void *state, const HgtCase *c, HgtGpu *g, void **gstate, char *err, size_t err_len);
    /* One iteration: upload inputs, launch, finish, download. */
    int (*gpu_run)(void *state, void *gstate, const HgtCase *c, HgtGpu *g, HgtTensorList *out, HgtProfile *p);
    void (*gpu_release)(void *gstate, HgtGpu *g);
} HgtAlgorithm;

#ifdef __cplusplus
}
#endif

#endif
