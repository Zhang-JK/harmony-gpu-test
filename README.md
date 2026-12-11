# harmony-gpu-test

在 HarmonyOS 设备上对比图像处理算法 **CPU 实现 vs GPU（OpenCL，目标 Maleoon）实现** 的性能和一致性。

- 主机侧 Python 脚本按算法的数据描述随机生成测试数据（2D 图像 / 视频 / 一维参数，尺寸、通道数、参数均可配置），
  推到设备，跑 CPU 和 GPU 两个实现，拉回结果，输出耗时、分阶段 profiling 和逐元素一致性统计。
- 设备侧是一个 C 程序 `hgt_runner`，内含通用 CPU 线程池、OpenCL 封装（dlopen 厂商驱动）和所有已注册的算法。
- 每个算法一个目录：`algorithms/<name>/` 里放 CPU 实现、GPU 实现（`kernels.cl` + 调度代码）和数据描述 `algorithm.json`。

## 快速开始

```bash
tools/hgt.py list                                    # 算法及其数据描述
tools/hgt.py run gaussian_blur --count 8             # 有 hdc 设备就在设备上跑，否则在主机上跑
tools/hgt.py run sws_nv12 -n 20 --dim W=1920 --dim H=1080 --param scaler=bicubic,lanczos --threads 0
tools/hgt.py run frame_absdiff -n 4 --target host --gpu-mode opencl   # 主机 PoCL，见下文
tools/hgt.py report results/<run>                    # 重新打印某次结果
```

`run` 依次：增量构建对应架构的 `hgt_runner` → 在主机生成 `--count` 组随机数据 → `hdc file send` 推到
`/data/local/tmp/hgt/<run>/` → 设备上运行 → 拉回 `results.json` → 打印汇总表并写 `results/<run>/{results.json,summary.csv}`。
设备架构由 `uname -m` 自动识别（x86_64 模拟器 / aarch64 真机），多台设备时用 `-t <serial>` 指定。

设备插在另一台机器上时，用 `-s IP:PORT` 连接那台机器的 hdc server（等价于 `hdc -s`，所有 list/shell/file 调用都会带上），
也可以设环境变量 `HGT_HDC_SERVER`：

```bash
# 设备所在机器：让 hdc server 监听外部地址（默认端口 8710）
hdc kill && hdc -s 0.0.0.0:8710 -m
# 本机
tools/hgt.py run sws_nv12 -n 8 -s 192.168.1.20:8710 -t <serial>
```

输出示例（PoCL，主机）：

```
case       inputs                       params                              cpu ms  gpu ms  kernels  up     down   speedup  kern-only  max|d|  mismatch   result
case_0002  uv:890x674x2 y:1780x1348x1   scale=2.0 dst_w=2696 dst_h=2304 ... 26.052  6.579   4.746    0.560  0.994  x3.96    x5.49      0       0/9317376  PASS
cpu stages (mean of per-case medians, ms): hscale 6.105, vscale 5.310
gpu stages (mean of per-case medians, ms): queue:vscale_chroma 1.969, kernel:vscale_luma 0.827, kernel:hscale_luma 0.635, upload 0.491, ...
```

- `cpu ms` / `gpu ms`：每次迭代端到端墙钟时间的中位数；GPU 包含上传、所有 kernel、下载。
- `kernels`：设备端 event profiling 的 kernel 执行时间之和（`kernel:<name>` = END−START）；`queue:<name>` 是排队到开始执行的时间。
  驱动不支持 profiling 时退化为 `gpu_wait`（`clFinish` 等待时间）。
- `speedup` = cpu/gpu 墙钟；`kern-only` = cpu / GPU kernel 时间，即消掉拷贝后的上限（零拷贝方案能接近它）。
- `max|d|`、`mismatch`（不完全相等的元素数）以及 `results.json` 里的 `max_rel`、`rmse`、`psnr_db`；
  `PASS` 条件是 `max|d| ≤ tolerance.max_abs` 且 `mismatch/elements ≤ tolerance.mismatch_ratio`（算法定义，可用 `--tol-*` 覆盖）。
- `results.json` 还有每次迭代的样本、进程 CPU 时间、`init_ms`/`prepare_ms`、GPU 打开和编译耗时、二进制缓存命中、峰值内存。

## 目录

```
tools/hgt.py              主机侧入口：list / gen / build / run / report
tools/hgtlib/             数据生成（datagen.py）、algorithm.json 解析（spec.py）、构建与 hdc（device.py）、报表（report.py）
core/hgt.h                算法实现所用的 API：张量、参数、profiling、CPU 线程池、GPU 封装
core/runner.c             hgt_runner：加载用例、计时、对比、写 JSON
core/gpu.c, cl_api.c      OpenCL：dlopen 厂商库、编译和二进制缓存、buffer、launch、event profiling；无驱动时的 C 仿真
core/cl_emu.h             让 kernels.cl 能作为 C 编译（仿真模式）
core/cpu_pool.c           常驻线程池 hgt_parallel_for
core/tensor.c, compare.c  .hgt 文件与用例读写、逐元素比较
cmake/gen_kernels.py      把 kernels.cl 嵌入二进制，并为每个 __kernel 生成仿真入口
algorithms/sws_nv12/      libswscale NV12→NV12 缩放（从 ohos_ffmpeg 抽出的 C 路径），bit-exact
algorithms/gaussian_blur/ 可分离高斯模糊，u8 [H,W,C]，定点，bit-exact
algorithms/conv1d_f32/    一维 FIR，f32 向量（容差比较的示例）
algorithms/frame_absdiff/ 视频相邻帧差 [T,H,W,C]，纯访存（拷贝开销的参照）
tools/build_swscale.sh    构建参考 libswscale（仅 sws_nv12 的 ffmpeg 对比工具需要）
tools/setup_host_opencl.sh 无 root 安装 PoCL，主机上用真实 OpenCL 编译器验证 kernel
tools/cl_probe.c          探测设备上哪些 OpenCL 库能 dlopen
```

## 数据生成

`algorithm.json` 描述一个算法的输入：

```json
{
  "dims":   { "W": {"range": [64, 1920]}, "H": {"range": [64, 1080]}, "C": {"choices": [1, 3, 4]} },
  "params": { "radius": {"range": [1, 8]}, "sigma": {"value": 0} },
  "inputs": [ { "name": "src", "kind": "image", "dtype": "u8", "shape": ["H", "W", "C"] } ]
}
```

- 取值形式：`{"value": v}`、`{"range": [lo, hi], "align": k}`（整数或浮点均匀分布）、`{"choices": [...]}`、
  `{"expr": "W * 2 // 3"}`（可引用 dims 和前面的 params，支持 `min max int round abs ceil floor`）。
- 每组用例先抽 dims，再按顺序抽 params，最后计算各输入的 shape（shape 项可以是表达式，如 `"(H + 1) // 2"`）。
- `kind`：`image` [H,W,C]、`video` [T,H,W,C]、`vector` [N]。dtype：`u8 i8 u16 i16 u32 i32 f32`；可选 `"range": [lo, hi]`。
- u8 图像/视频的内容由 `--pattern` 选：`random`、`gradient`、`checker`、`mixed`（默认：渐变 | 棋盘 / 噪声 | 0/255 竖条四象限，
  覆盖平滑区、强边缘和截断）、`any`（每个输入随机选一种）。视频的各帧是同一张宽图上滑动的窗口，相邻帧相关。其它类型均匀随机。
- 命令行覆盖：`--dim K=v`、`K=lo:hi`、`K=a,b,c`、`K==expr`，`--param` 同理；`--seed` 固定随机种子（不给时按时间生成并打印），
  每组用例的随机流只取决于 `seed` 和用例序号。
- `tools/hgt.py gen ALGO -n 8 -o DIR` 只生成不跑，之后 `run ALGO --data DIR` 复用同一批数据（例如在多台设备上比较）。

磁盘格式：每组用例一个目录 `case_XXXX/`，每个输入一个 `.hgt` 文件（64 字节头：`"HGT1"`、u32 dtype、u32 ndim、u32 保留、
u64 dims[6]，之后行主序数据），参数在 `params.txt`（`key=value`）。数据集根目录的 `manifest.json` 记录每组的 dims/params。

## 运行选项

| 选项 | 说明 |
|---|---|
| `--count/-n N` | 随机用例组数 |
| `--iters N` / `--warmup N` | 每个后端每组的计时迭代 / 预热次数（默认 5 / 1） |
| `--threads N` | CPU 实现的线程数，0 = 全部核（默认 1） |
| `--backends cpu,gpu` | 只跑一侧时不做比较 |
| `--gpu-mode auto\|opencl\|emu` | `auto`：能加载 OpenCL 驱动就用，否则把 `kernels.cl` 当 C 在 CPU 上仿真（结果里标注 EMULATED）|
| `--local XxYxZ` | work-group 大小（默认 32x2x1，Maleoon 建议 32/64 的倍数） |
| `--cl-lib PATH` / `--cl-options` | 指定 OpenCL 库 / 额外编译选项 |
| `--no-cl-cache` | 不使用 kernel 二进制缓存（默认缓存到设备 `/data/local/tmp/hgt/cl_cache`） |
| `--save-outputs` / `--save-all` | 拉回失败用例（或全部用例）的 CPU/GPU 输出 `.hgt` 到 `results/<run>/outputs/` |
| `--wrap CMD` | 在设备上给 runner 加命令前缀，例如 `--wrap 'hiperf stat -e hw-cpu-cycles --'`（需要对应权限） |
| `--keep-remote` / `--keep-data` | 保留设备上的数据 / 保留本地生成的数据 |

`hgt_runner` 退出码：0 全部通过，1 有失败或错误，2 参数错误，3 要求的 GPU 不可用。

## 添加一个算法

在 `algorithms/<name>/` 下放这些文件，重新运行即可（CMake 自动发现目录，生成注册表；Python 读取 `algorithm.json`）：

- `algorithm.json`：数据描述（见上）。
- `algo.c`：定义 `const HgtAlgorithm hgt_algo_<name>`，包括名称、容差、`init`/`release`（解析输入和参数，建公共状态）。
- `cpu.c`：`cpu_run(state, case, cpu, out, prof)`。用 `hgt_parallel_for(cpu, n, fn, ctx)` 并行，
  `hgt_output(out, "name", dtype, ndim, dims)` 分配输出，`hgt_prof_add(prof, "stage", ms)` 记录自定义阶段。
- `gpu.c` + `kernels.cl`：`HGT_DECLARE_KERNELS(<name>);` 引用嵌入的 kernel；`gpu_prepare` 里 `hgt_gpu_kernel` /
  `hgt_gpu_alloc` 并上传不变的数据（不计入迭代时间），`gpu_run` 里 `hgt_gpu_write` → `HGT_ARG`/`hgt_gpu_arg_buf` →
  `hgt_gpu_launch` → `hgt_gpu_finish` → `hgt_gpu_read`（各阶段自动计时）。
- CPU 和 GPU 必须产出同名、同形状的输出；runner 逐个比较。

kernel 的仿真模式只支持标量 OpenCL C（不支持向量类型、`__local`、`barrier`）；用到这些的 kernel 在文件里写
`// hgt: no-emu`，此时只能在真实 OpenCL 设备上跑。注意 OpenCL C 的保留字（如 `half`）在仿真里不报错，用主机 PoCL 编一遍能发现。

## 环境

依赖：Python 3（仅标准库）、CMake ≥ 3.16、OpenHarmony SDK（`OHOS_SDK`，默认
`~/software/command-line-tools/sdk/default/openharmony`，其中 `toolchains/hdc` 也会被自动使用）。
OpenCL 头文件来自 [openharmony/third_party_opencl-headers](https://gitcode.com/openharmony/third_party_opencl-headers)，首次构建时自动 clone。

```bash
tools/hgt.py build --target host            # 或 ohos-x86_64 / ohos-aarch64 / device（按连接的设备）
tools/setup_host_opencl.sh                  # 可选：主机 PoCL，之后 --target host 会自动加载 build/pocl-env.sh
```

sws_nv12 另有一个对比 libswscale 本身和抽出原型的工具（确认原型没有偏离 ffmpeg）：

```bash
tools/build_swscale.sh ../harmony-3rd/ohos_ffmpeg host     # 产出 build/ff-host/install，之后 build 会自动带上
tools/hgt.py build --target host && build/host/sws_ffmpeg_check
```

## Maleoon GPU 怎么调用

HarmonyOS NDK 不提供 OpenCL 头文件和 loader，但 Maleoon 驱动在厂商库里导出了标准 OpenCL API，运行时 `dlopen`：

- 库路径（`core/cl_api.c`，和 [MNN 的 OpenCLWrapper](https://github.com/alibaba/MNN/blob/master/source/backend/opencl/core/runtime/OpenCLWrapper.cpp) 对 `__OHOS__` 的列表一致）：
  `/vendor/lib64/chipsetsdk/libhvgr_v200.so`（Maleoon）、`libGLES_mali.so`（Mali）、`libOpenCL.so` 等；可用 `--cl-lib` 或环境变量 `HGT_CL_LIB` 覆盖。
- 华为[马良 GPU 最佳实践](https://developer.huawei.com/consumer/cn/doc/doccenter-feature-dev/bpta-maleoon-gpu-best-practices)的要点：
  work-group 用 32/64 或其倍数；kernel 二进制编译一次后缓存（runner 已做，按设备+编译选项+源码哈希）；
  向量化读取（`vload16` 等）；用 `cl_arm_import_memory_dma_buf` 直接导入 dma-buf，避免拷贝。

`hdc shell` 下的进程和应用进程的链接器命名空间可能不同。如果真机上 `cl_probe` 显示所有库都加载失败，
需要把 `core/` 放进应用的 native 模块里再测。

## 已验证

| 内容 | 环境 | 结果 |
|---|---|---|
| sws_nv12 原型 vs libswscale（强制 C / native flags） | 主机、x86_64 模拟器 | bit-exact |
| 4 个算法 CPU vs GPU（`kernels.cl` 仿真） | 主机、x86_64 模拟器（hdc） | 全部通过 |
| 4 个算法 CPU vs GPU（真实 OpenCL 编译器，PoCL 6.0 CPU 设备） | 主机 | 全部通过（conv1d_f32 最大误差约 2e-6） |
| CPU vs Maleoon GPU | 真机 | **未验证**：模拟器没有 OpenCL 驱动 |

故意改坏 kernel（高斯模糊舍入常量偏移）会被报 FAIL，`max|d|` = 1。

**主机和模拟器上的耗时不代表 GPU 性能**：仿真模式是 C 逐 work-item 执行，PoCL 跑在 x86 CPU 上。
只有真机上的 `gpu ms`（含拷贝）和 `kernels`（设备端 profiling）有意义。
