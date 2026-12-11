# harmony-gpu-test

把 `ff_hwdec_hwenc` 路径上唯一值得交给 GPU 的 CPU 工作——libswscale 的 NV12→NV12 缩放——
从 ohos_ffmpeg（`ohos-n8.0`）中抽出 CPU 原型，写成 OpenCL kernel（目标：Maleoon GPU），并验证两者逐比特一致。

当前状态：

| 验证 | 环境 | 结果 |
|---|---|---|
| 抽出的原型 vs libswscale（强制 C 路径 / native CPU flags） | 主机、x86_64 模拟器 | 14 个用例全部 bit-exact |
| 原型 vs kernel（`.cl` 作为 C 编译执行） | 主机、x86_64 模拟器 | 全部 bit-exact |
| 原型 vs kernel（真实 OpenCL 编译器 + 运行时，PoCL 6.0 CPU 设备） | 主机 | 全部 bit-exact |
| 原型 vs kernel（Maleoon GPU） | 真机 | **未验证**：模拟器没有 OpenCL 驱动，需要 Maleoon 手机 |

测试能发现 ±1 的舍入错误（把 kernel 里的 dither 常量 64 改成 63，emu 和 cl 都报 MISMATCH）。

## 目录

```
ref/sws_ref.{h,c}      从 libswscale 抽出的 CPU 原型（LGPL-2.1+）
cl/sws_nv12.cl         OpenCL kernel，可同时作为 C 编译（host/cl_emu.c）
host/cl_api.{h,c}      dlopen 加载 OpenCL 运行时（Maleoon/Mali 厂商库路径）
host/sws_cl.{h,c}      kernel 调度：建 context、传 filter 表、跑 4 个 kernel、计时
host/cl_emu.{h,c}      没有 OpenCL 驱动时，把 .cl 当 C 逐 work-item 执行
test/sws_test.c        对比测试：ffmpeg / proto / emu / cl
tools/build_swscale.sh 从 ohos_ffmpeg 构建最小 libavutil+libswscale（参考实现）
tools/build_all.sh     一键构建某个目标（host / x86_64 / aarch64）
tools/run_device.sh    hdc 推送、探测 OpenCL、运行对比
tools/setup_host_opencl.sh  无 root 在主机上装 PoCL（真实 OpenCL 运行时，CPU 设备）
tools/cl_probe.c       探测设备上哪些 OpenCL 库可以 dlopen
```

## 抽出了什么

NV12→NV12 缩放在 libswscale 里走 legacy slice 流水线：先逐行水平缩放成 15 位中间值，再垂直缩放回 8 位。
每帧的计算只有下面几个函数；滤波系数由 `initFilter` 在初始化时算一次。

| libswscale（ohos-n8.0） | 原型 `ref/sws_ref.c` | kernel `cl/sws_nv12.cl` |
|---|---|---|
| `utils.c: initFilter()`（只在初始化时） | `initFilter()`，去掉 srcFilter/dstFilter、AltiVec、LoongArch 分支 | 不移植：CPU 算好表后上传 |
| `swscale.c: hScale8To15_c()` | `sws_ref_hscale8to15()` | `hscale_luma` |
| `input.c: nv12ToUV_c()` + 色度 `hScale8To15_c()` | `sws_ref_nv12_to_uv()` + `sws_ref_hscale8to15()` | `hscale_chroma`（直接读交织的 UV，省掉解交织） |
| `output.c: yuv2planeX_8_c()` / `yuv2plane1_8_c()` | `sws_ref_yuv2planeX_8()` / `sws_ref_yuv2plane1_8()` | `vscale_luma` |
| `output.c: yuv2nv12cX_c()` | `sws_ref_yuv2nv12cX()` | `vscale_chroma` |
| `hscale.c` + `vscale.c` 的逐行调度 | `sws_ref_nv12_scale()` | 4 次 NDRange |

需要和 libswscale 保持一致的细节：

- **filter 对齐依赖 CPU flags**。C 路径水平/垂直对齐是 1/1，NEON（aarch64）和 MMX（x86）是 4/2。
  没有 `SWS_BITEXACT` 时，对齐后更长的滤波器会保留额外的近零系数，所以原型用 `SwsRefOptions.cpu` 选择和目标构建一致的对齐，
  kernel 用同一套表。
- **8 位输入不做 dither**：libswscale 用全 64 的 `sws_pb_64`，kernel 里是常量 `64 << 12`。
- **色度位置**：默认 `-513`（左对齐），与 benchmark 的 `makeSws()` 一致；调用方显式设了 chroma location 时，要通过 `SwsRefOptions` 传入同样的值。
- 不支持 `SWS_FAST_BILINEAR`（它走另一个水平缩放函数 `hyscale_fast`），也不支持需要级联的超长滤波器。

## Maleoon GPU 怎么调用

HarmonyOS NDK 不提供 OpenCL 头文件和 loader，但 Maleoon 驱动在厂商库里导出了标准 OpenCL API，业界做法是运行时 `dlopen`：

- 库路径（`host/cl_api.c`，和 [MNN 的 OpenCLWrapper](https://github.com/alibaba/MNN/blob/master/source/backend/opencl/core/runtime/OpenCLWrapper.cpp) 对 `__OHOS__` 的列表一致）：
  `/vendor/lib64/chipsetsdk/libhvgr_v200.so`（Maleoon）、`libGLES_mali.so`（Mali）、`libOpenCL.so` 等；可用 `SWS_CL_LIB` 覆盖。
- 头文件：[openharmony/third_party_opencl-headers](https://gitcode.com/openharmony/third_party_opencl-headers)（`tools/build_all.sh` 会自动 clone）。
- 华为[马良 GPU 最佳实践](https://developer.huawei.com/consumer/cn/doc/doccenter-feature-dev/bpta-maleoon-gpu-best-practices)的要点：
  work-group 用 32/64 或其倍数（这里默认 `32x2`，`--local` 可调）；kernel 二进制在启动时编译一次并缓存；
  向量化读取（`vload16` 等）；用 `cl_arm_import_memory_dma_buf` 直接导入 dma-buf，避免拷贝。

注意：`hdc shell` 下运行的进程和应用进程的链接器命名空间可能不同。如果真机上 `cl_probe` 显示所有库都加载失败，
需要把 `host/` 的代码放进应用的 native 模块里（例如 benchmark 的 NAPI 层）再测。

## 构建和运行

依赖：OpenHarmony SDK（`OHOS_SDK=<sdk>/openharmony`，包含 `native/`）、ohos_ffmpeg 源码（`ohos-n8.0`）、CMake ≥ 3.16。

```bash
export OHOS_SDK=~/software/command-line-tools/sdk/default/openharmony
FF=../harmony-3rd/ohos_ffmpeg

# 主机：原型 vs libswscale，kernel 通过 PoCL 跑真实 OpenCL
tools/build_all.sh $FF host
tools/setup_host_opencl.sh && source build/pocl-env.sh
build/host/sws_test --require-cl

# x86_64 模拟器：没有 OpenCL 驱动，只跑 emu
tools/build_all.sh $FF x86_64
tools/run_device.sh 127.0.0.1:5555 x86_64

# Maleoon 手机
tools/build_all.sh $FF aarch64
tools/run_device.sh <serial> aarch64 --require-cl --iters 10
```

`sws_test` 参数：`--case 1920x1080:1280x720:bicubic`（可重复）、`--iters N`、`--backends emu,cl`、
`--require-cl`（没有 OpenCL 时判为失败）、`--cl-lib PATH`、`--local WxH`。

## 计时数据怎么看

主机和模拟器上打印的时间**不代表 GPU 性能**：模拟器的 emu 是单线程 C，PoCL 跑在 x86 CPU 上。
只有真机上 `cl total`（含上传/下载）和 `kernels`（设备端 profiling）有意义，对比对象是同一台机器上的 `ffmpeg(native)`（NEON）。

## 下一步

1. 在 Maleoon 手机上跑 `run_device.sh ... --require-cl`，确认 bit-exact 并拿到 kernel 耗时。
2. 性能优化（保持 bit-exact）：向量化（每个 work-item 输出 4/8 个像素）、水平+垂直融合到一个 kernel 并用 local memory 缓存中间行、
   kernel 二进制缓存、轮询 work-group 大小。
3. 零拷贝：解码器输出 surface → dma-buf → `cl_arm_import_memory_dma_buf` → kernel → 编码器 surface，去掉上传/下载。
   不做这一步，上传和下载的开销可能抵消 GPU 的收益。
