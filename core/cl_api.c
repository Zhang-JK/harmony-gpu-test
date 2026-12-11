#include "cl_api.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Maleoon/Mali paths follow MNN's OpenCLWrapper.cpp for __OHOS__. */
static const char *const kCandidates[] = {
#if defined(__OHOS__)
    "/vendor/lib64/chipsetsdk/libhvgr_v200.so",
    "/vendor/lib64/passthrough/libhvgr_v200.so",
    "libhvgr_v200.so",
    "/vendor/lib64/libOpenCL.so",
    "/vendor/lib64/chipsetsdk/libGLES_mali.so",
    "/system/lib64/libGLES_mali.so",
    "libGLES_mali.so",
    "libOpenCL.so",
#else
    "libOpenCL.so.1",
    "libOpenCL.so",
#endif
};

static void append(char *log, size_t log_len, const char *fmt, const char *a, const char *b)
{
    size_t used = strlen(log);
    if (used + 1 < log_len)
        snprintf(log + used, log_len - used, fmt, a, b);
}

static int try_load(ClApi *api, const char *path, char *log, size_t log_len)
{
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char *e = dlerror();
        append(log, log_len, "  %s: %s\n", path, e ? e : "dlopen failed");
        return -1;
    }
    memset(api, 0, sizeof(*api));
    api->handle = h;
#define X(ret, name, args)                                                                                    \
    api->name = (ret(CL_API_CALL *) args)dlsym(h, #name);                                                     \
    if (!api->name) {                                                                                         \
        append(log, log_len, "  %s: missing %s\n", path, #name);                                              \
        dlclose(h);                                                                                           \
        api->handle = NULL;                                                                                   \
        return -1;                                                                                            \
    }
    CL_API_FUNCS(X)
#undef X
    cl_uint n = 0;
    if (api->clGetPlatformIDs(0, NULL, &n) != CL_SUCCESS || n == 0) {
        append(log, log_len, "  %s: %s\n", path, "no OpenCL platform");
        dlclose(h);
        api->handle = NULL;
        return -1;
    }
    snprintf(api->lib_path, sizeof(api->lib_path), "%s", path);
    return 0;
}

int cl_api_load(ClApi *api, const char *override_path, char *log, size_t log_len)
{
    if (log_len)
        log[0] = '\0';
    if (!override_path)
        override_path = getenv("HGT_CL_LIB");
    if (override_path && *override_path)
        return try_load(api, override_path, log, log_len);
    for (size_t i = 0; i < sizeof(kCandidates) / sizeof(kCandidates[0]); i++)
        if (try_load(api, kCandidates[i], log, log_len) == 0)
            return 0;
    return -1;
}

void cl_api_unload(ClApi *api)
{
    if (api->handle)
        dlclose(api->handle);
    memset(api, 0, sizeof(*api));
}
