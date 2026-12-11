/* Framework internals used by the runner; algorithms only need hgt.h. */
#ifndef HGT_INTERNAL_H
#define HGT_INTERNAL_H

#include <stdio.h>

#include "hgt.h"

/* .hgt tensor file: 64-byte little-endian header, then raw row-major data.
 *   0 "HGT1" | 4 u32 dtype | 8 u32 ndim | 12 u32 reserved | 16 u64 dims[6] | 64 data */
#define HGT_FILE_MAGIC "HGT1"
#define HGT_FILE_HEADER 64

int hgt_tensor_load(HgtTensor *t, const char *path, char *err, size_t err_len);
int hgt_tensor_save(const HgtTensor *t, const char *path);

/* A case is a directory of <input>.hgt files plus an optional params.txt (key=value lines). */
int hgt_case_load(HgtCase *c, const char *dir, char *err, size_t err_len);
void hgt_case_free(HgtCase *c);
/* Lists case directories: `dir` itself if it holds .hgt files, else its case_* subdirectories, sorted. */
int hgt_case_list(const char *dir, char ***paths, int *count);

HgtCpu *hgt_cpu_create(int threads);
void hgt_cpu_destroy(HgtCpu *cpu);
int hgt_cpu_online(void);

typedef enum HgtGpuMode { HGT_GPU_AUTO, HGT_GPU_OPENCL, HGT_GPU_EMU } HgtGpuMode;

typedef struct HgtGpuConfig {
    HgtGpuMode mode;
    const char *lib_path;   /* OpenCL library override; NULL = HGT_CL_LIB env or built-in list */
    const char *cache_dir;  /* program binary cache, NULL = off */
    const char *build_options;
    size_t local[3];        /* default work-group size, {0} = driver's choice */
    int emu_threads;
} HgtGpuConfig;

typedef struct HgtGpuInfo {
    int emulated;
    char description[512];
    char fallback_reason[1024]; /* why auto mode fell back to emulation */
    double open_ms;
    double compile_ms;
    int cache_hits, cache_misses;
} HgtGpuInfo;

int hgt_gpu_open(HgtGpu **g, const HgtGpuConfig *cfg, char *err, size_t err_len);
const HgtGpuInfo *hgt_gpu_info(const HgtGpu *g);
void hgt_gpu_close(HgtGpu *g);
/* Message of the most recent failing GPU call (build log, enqueue error, ...), or "". */
const char *hgt_gpu_last_error(const HgtGpu *g);
void hgt_gpu_clear_error(HgtGpu *g);

typedef struct HgtCompare {
    char name[HGT_NAME_LEN];
    int shape_ok;
    int64_t elements, mismatches;
    double max_abs, max_rel, rmse, psnr_db; /* psnr_db < 0 when not applicable */
    int pass;
} HgtCompare;

/* Compares same-named outputs; returns 1 if every output is within tolerance. */
int hgt_compare_outputs(const HgtTensorList *cpu, const HgtTensorList *gpu, const HgtTolerance *tol,
                        HgtCompare *res, int *n_res);

extern const HgtAlgorithm *const hgt_algorithms[];
extern const int hgt_algorithm_count;

#endif
