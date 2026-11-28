# Phase 0 Technical Plan

CMake 以 C++17/CUDA C++17 构建本地可执行文件，用 CUDA Runtime 做设备探测、设备分配、双向复制与检查。默认 SM 89 来自目标 GPU，允许在配置时选择架构，因此编译机可以在没有 GPU 的情况下构建。用 CTest 直接驱动小型可执行程序，避免当前阶段引入 Python、GoogleTest 及包管理配置。

Hello CUDA 用单线程写设备值，宿主读取并校验；GPU printf 也能演示 kernel 启动，但回读校验更容易变成确定性的验收条件。Vector Add 用连续全局内存和每线程一个元素，CPU 侧逐元素计算。CUDA 资源使用示例内的局部 RAII 封装，通用 allocator 和 Tensor 留到 Phase 2。

每次启动后检查 `cudaGetLastError`，正确性路径用 `cudaDeviceSynchronize` 确认异步执行成功。benchmark 使用同一 stream 上的 CUDA events 包住重复启动。宿主时钟适合另一项端到端测量，本阶段选择 CUDA event 观察设备区间。

当前目录只增加有内容的文件。教学程序位于 `examples/`，单独的错误检查测试位于 `tests/`，规格位于 `specs/`；等到 CUDA 基础设施有实际使用者时再增加 `include/` 和 `src/`。
