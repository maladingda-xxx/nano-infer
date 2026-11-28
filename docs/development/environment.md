# Phase 0 环境与构建

## 准备工具

1. 在 Windows PowerShell 运行 `wsl --list --verbose`，确认发行版为 WSL 2。运行 `nvidia-smi`，记录 GPU 型号、驱动版本和显存。Windows 端需要支持 WSL GPU 的 NVIDIA 驱动。[Microsoft WSL 命令](https://learn.microsoft.com/en-us/windows/wsl/basic-commands) · [NVIDIA CUDA 12.8 on WSL](https://docs.nvidia.com/cuda/archive/12.8.2/wsl-user-guide/index.html)
2. 在 Ubuntu 安装或确认 C++ 编译器、CMake 3.24 以上、Ninja 和 Git。Ubuntu 24.04 缺少这些基础工具时可用 `sudo apt install build-essential cmake ninja-build git`。
3. 如缺少 `nvcc`，按 NVIDIA CUDA 12.8 WSL-Ubuntu 指南安装 toolkit-only 包 `cuda-toolkit-12-8`。WSL 的 GPU 驱动从 Windows 映射，禁止在 WSL 安装 Linux NVIDIA 驱动或会引入驱动的 `cuda`、`cuda-12-8`、`cuda-drivers` 元包。[NVIDIA 安装步骤](https://docs.nvidia.com/cuda/archive/12.8.2/wsl-user-guide/index.html#cuda-support-for-wsl-2)
4. 在 WSL 的 Linux 文件系统内构建。Python、uv 和 PyTorch 属于后续参考实现的依赖，当前 CMake 示例直接使用 CUDA Runtime。

```bash
cat /etc/os-release
uname -r
ls -l /dev/dxg
/usr/lib/wsl/lib/nvidia-smi
nvcc --version
g++ --version
cmake --version
ninja --version
git status --short --branch
```

如果 `nvcc` 已安装但不在 PATH，可在配置时指定 `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc`。请使用新的构建目录切换编译器。

## 构建与验证

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/vector_add --benchmark
```

构建默认 SM 89。可用 `-DCMAKE_CUDA_ARCHITECTURES=86` 覆盖，亦可用引号包起分号分隔的架构列表。应为实际运行设备选择兼容架构。全部测试通过时，CTest 返回 0，`hello_cuda` 从设备回读标记，`vector_add` 的全部输入尺寸与 CPU 结果一致。

帮助定位 CUDA 访问错误时，可执行 `compute-sanitizer --tool memcheck --error-exitcode 1 ./build/vector_add`。性能数据记录方式见 [kernel 指南](../cuda/phase-00-kernels.md)。

## 设备不可见时定位故障

1. 在普通 WSL 终端执行 `ls -l /dev/dxg` 和 `/usr/lib/wsl/lib/nvidia-smi`。如果终端通过而受限会话失败，在能访问 GPU 的 WSL 终端运行上述 CTest 与 benchmark 命令。Windows GPU 调用经 WSL 的 `/dev/dxg` 转发。[Microsoft WSL FAQ](https://learn.microsoft.com/en-us/windows/wsl/faq)
2. 如果普通 WSL 终端也失败，在 Windows PowerShell 检查 `nvidia-smi`、`wsl --status` 和 `wsl --list --verbose`。Windows 枚举也失败时先排查 Windows 端驱动。Windows 正常且 WSL2 枚举仍失败时，按 Microsoft 步骤检查 WSL 更新，在保存所有 WSL 工作后按需重启 WSL，再复查 GPU 映射。[Microsoft CUDA on WSL](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl) · [Microsoft WSL 命令](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)
3. 仅在会话已能枚举 GPU、样例仍报驱动不足时，再按 CUDA 12.8 的兼容要求核对实际 Windows 驱动与 Runtime，并检查 Linux 用户态库搜索路径是否指向错误的 libcuda。记录 Windows 与 WSL 的输出以及 CTest 日志。[NVIDIA CUDA on WSL 故障排查](https://docs.nvidia.com/cuda/archive/12.8.2/wsl-user-guide/index.html)
