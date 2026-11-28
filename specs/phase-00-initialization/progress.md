# Phase 0 Development Progress

Phase 0 验收完成。用户在普通 WSL 终端通过全部三项 CTest，并在 RTX 4060 Laptop GPU 上取得 Vector Add 性能基线。

## 环境实测

| 检查项 | 结果 |
| --- | --- |
| 目录与规格 | `/home/dingj/Projects/nano-infer` 位于 Linux 文件系统。在当前会话可见范围内，初始目录只有隐藏目录入口，未发现已有项目源文件、AGENTS.md 或 .specify。PATH 中未发现 `specify` |
| Git | 2.43.0。`git rev-parse --show-toplevel` 和 `git status --short --branch` 均报告 `not a git repository`。当前会话看得到受保护的空 .git 目录，无法确认普通 WSL 终端的真实仓库状态、分支或未提交变更 |
| 系统 | Ubuntu 24.04.5 LTS，Linux 6.6.87.2-microsoft-standard-WSL2，x86_64；当前 WSL 会话可见约 7.6 GiB 内存 |
| GPU 与驱动 | Codex 会话的 `/dev/dxg` 不可见，NVML 报 `GPU access blocked by the operating system`。用户在普通 WSL 终端的 benchmark 成功枚举 NVIDIA GeForce RTX 4060 Laptop GPU（SM 8.9）。Windows 驱动版本和实际显存尚无输出记录 |
| CUDA 开发工具 | nvcc 12.8.93，Compute Sanitizer 2025.1.0，Nsight Compute 2025.1.1.0，Nsight Systems 2024.6.2 |
| 主机构建工具 | GCC/G++ 13.3.0，CMake 3.28.3，Ninja 1.11.1 |
| Python | 系统 Python 3.12.3；PATH 中未发现 `uv`；`import torch` 返回 `ModuleNotFoundError`，该解释器的 PyTorch CUDA 可用性无法测试 |

## 可行性判断

当前工具链能为目标 SM 89 生成本地设备代码。普通 WSL 终端已在目标 GPU 上执行 Vector Add，Codex 会话仍无法访问该 GPU。

如果目标 GPU 可访问且有预期的 8 GB 显存，进行单请求、短上下文的 FP16 原型具有可行性。按官方模型卡约 4.9 亿参数估算，纯 FP16 参数约 0.98 GB。可用上下文和并发还取决于 CUDA 上下文、临时空间与 KV Cache。实际预算需根据模型配置和 GPU 测量确定。[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

## 验收证据

| 条件 | 执行命令与结果 |
| --- | --- |
| A1 | 完成上表的环境命令。设备枚举、Git 与 PyTorch 导入的失败据实记录 |
| A2 | `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release` 和 `cmake --build build` 通过。用独立目录 `build-sm86` 和 `-DCMAKE_CUDA_ARCHITECTURES=86` 重新配置和构建通过。`cuobjdump --list-elf` 确认两个 `vector_add` 二进制分别包含 `sm_89` 和 `sm_86` cubin |
| A3 | 用户在普通 WSL 终端运行完整 CTest，`hello_cuda` 通过，验证了设备写入和宿主回读。此前 Codex 会话在 `cudaGetDeviceProperties(&device, 0)` 失败 |
| A4 | 普通 WSL 终端的 `vector_add` CTest 通过。benchmark 启动前的六组输入与 CPU 结果一致（0、1、255、256、257、65537） |
| A5 | 默认构建和 `ctest --test-dir build-sm86 -R '^cuda_check$' --output-on-failure` 的错误检查测试均通过。GPU 样例能报告真实 API 失败并退出 |
| A6 | 环境指南中的标准构建命令已执行，添加了 [环境指南](../../docs/development/environment.md) 和 [kernel 指南](../../docs/cuda/phase-00-kernels.md) |
| A7 | 用户在普通 WSL 终端成功运行 `./build/vector_add --benchmark`，原始输出见下方 |

## 普通 WSL 实机输出

`ctest --test-dir build --output-on-failure` 报 `100% tests passed, 0 tests failed out of 3`。三项分别为 `cuda_check`、`hello_cuda` 和 `vector_add`，总用时 0.48 秒。

```text
Vector Add matches CPU for sizes 0, 1, 255, 256, 257, 65537
device=NVIDIA GeForce RTX 4060 Laptop GPU, SM=8.9, elements=4194304, dtype=FP32, threads_per_block=256, warmup=10, iterations=100, total_ms=20.7104, mean_ms=0.207104, effective_GB_per_s=243.026
```

`compute-sanitizer --tool memcheck --error-exitcode 1 ./build/vector_add` 报 `Failed to initialize WDDM debugger interface` 和 `Device not supported`，随后汇总 2 个错误。程序仍打印了 CPU 对照通过。两条错误属于工具初始化，显存访问检查结果仍待验证。[NVIDIA Compute Sanitizer 的 Windows 调试接口说明](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#windows-specific-behavior)

后续可补录 Windows 驱动版本与实际显存。memcheck 是 Phase 0 的额外验证，Phase 3 的 CUDA 内存检查仍需补齐。
