// Probes which OpenCL runtime (if any) a HarmonyOS device exposes to native code.
#include <dlfcn.h>
#include <stdio.h>

static const char *kCandidates[] = {
    "libOpenCL.so",
    "/vendor/lib64/libOpenCL.so",
    "/system/lib64/libOpenCL.so",
    "/vendor/lib64/chipsetsdk/libhvgr_v200.so",
    "/vendor/lib64/passthrough/libhvgr_v200.so",
    "libhvgr_v200.so",
    "/vendor/lib64/chipsetsdk/libGLES_mali.so",
    "/system/lib64/libGLES_mali.so",
    "libGLES_mali.so",
    "/vendor/lib64/chipsetsdk/libEGL_impl.so",
    "/vendor/lib64/passthrough/libEGL_impl.so",
    "libEGL_impl.so",
};

typedef int (*GetPlatformIDs)(unsigned, void **, unsigned *);

int main(void)
{
    int found = 0;
    for (size_t i = 0; i < sizeof(kCandidates) / sizeof(kCandidates[0]); i++) {
        dlerror();
        void *h = dlopen(kCandidates[i], RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            printf("[miss] %s: %s\n", kCandidates[i], dlerror());
            continue;
        }
        GetPlatformIDs fn = (GetPlatformIDs)dlsym(h, "clGetPlatformIDs");
        unsigned n = 0;
        int err = fn ? fn(0, NULL, &n) : -1;
        printf("[load] %s: clGetPlatformIDs=%s err=%d platforms=%u\n", kCandidates[i],
               fn ? "yes" : "no", err, n);
        found |= fn && err == 0 && n > 0;
        dlclose(h);
    }
    printf("opencl_available=%d\n", found);
    return 0;
}
