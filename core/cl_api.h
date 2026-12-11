/*
 * OpenCL entry points resolved at runtime. HarmonyOS does not ship an OpenCL loader in the
 * NDK; the Maleoon driver exports the API from its vendor library, so it is dlopen'ed.
 */
#ifndef CL_API_H
#define CL_API_H

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CL_API_FUNCS(X)                                                                                       \
    X(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id *, cl_uint *))                                       \
    X(cl_int, clGetPlatformInfo, (cl_platform_id, cl_platform_info, size_t, void *, size_t *))                \
    X(cl_int, clGetDeviceIDs, (cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *))           \
    X(cl_int, clGetDeviceInfo, (cl_device_id, cl_device_info, size_t, void *, size_t *))                      \
    X(cl_context, clCreateContext,                                                                            \
      (const cl_context_properties *, cl_uint, const cl_device_id *,                                          \
       void(CL_CALLBACK *)(const char *, const void *, size_t, void *), void *, cl_int *))                    \
    X(cl_command_queue, clCreateCommandQueue, (cl_context, cl_device_id, cl_command_queue_properties, cl_int *)) \
    X(cl_program, clCreateProgramWithSource, (cl_context, cl_uint, const char **, const size_t *, cl_int *))  \
    X(cl_program, clCreateProgramWithBinary,                                                                  \
      (cl_context, cl_uint, const cl_device_id *, const size_t *, const unsigned char **, cl_int *, cl_int *)) \
    X(cl_int, clGetProgramInfo, (cl_program, cl_program_info, size_t, void *, size_t *))                      \
    X(cl_int, clBuildProgram,                                                                                 \
      (cl_program, cl_uint, const cl_device_id *, const char *, void(CL_CALLBACK *)(cl_program, void *),     \
       void *))                                                                                               \
    X(cl_int, clGetProgramBuildInfo, (cl_program, cl_device_id, cl_program_build_info, size_t, void *, size_t *)) \
    X(cl_kernel, clCreateKernel, (cl_program, const char *, cl_int *))                                        \
    X(cl_mem, clCreateBuffer, (cl_context, cl_mem_flags, size_t, void *, cl_int *))                           \
    X(cl_int, clEnqueueWriteBuffer,                                                                           \
      (cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *)) \
    X(cl_int, clEnqueueReadBuffer,                                                                            \
      (cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *))     \
    X(cl_int, clSetKernelArg, (cl_kernel, cl_uint, size_t, const void *))                                     \
    X(cl_int, clEnqueueNDRangeKernel,                                                                         \
      (cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint,         \
       const cl_event *, cl_event *))                                                                         \
    X(cl_int, clFinish, (cl_command_queue))                                                                   \
    X(cl_int, clWaitForEvents, (cl_uint, const cl_event *))                                                   \
    X(cl_int, clGetEventProfilingInfo, (cl_event, cl_profiling_info, size_t, void *, size_t *))               \
    X(cl_int, clReleaseEvent, (cl_event))                                                                     \
    X(cl_int, clReleaseMemObject, (cl_mem))                                                                   \
    X(cl_int, clReleaseKernel, (cl_kernel))                                                                   \
    X(cl_int, clReleaseProgram, (cl_program))                                                                 \
    X(cl_int, clReleaseCommandQueue, (cl_command_queue))                                                      \
    X(cl_int, clReleaseContext, (cl_context))

typedef struct ClApi {
#define X(ret, name, args) ret(CL_API_CALL *name) args;
    CL_API_FUNCS(X)
#undef X
    void *handle;
    char lib_path[256];
} ClApi;

/*
 * Loads the first OpenCL runtime that exposes at least one platform. `override_path` (or the
 * HGT_CL_LIB environment variable) is tried first. Returns 0 on success; on failure `log`
 * lists every candidate tried.
 */
int cl_api_load(ClApi *api, const char *override_path, char *log, size_t log_len);
void cl_api_unload(ClApi *api);

#ifdef __cplusplus
}
#endif

#endif
