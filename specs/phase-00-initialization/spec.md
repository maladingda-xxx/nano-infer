# Phase 0 Specification

在 WSL2 Ubuntu 上建立可独立构建的最小 CUDA 工程，记录实际工具链、设备可见性与 Git 状态。目标 GPU 是 Ada（SM 8.9），CMake 支持选择其他受当前工具链支持的架构。

## 行为要求

- Hello CUDA 启动一个 GPU 线程并写入标记；宿主校验回读值后报告设备和成功状态。
- Vector Add 接受两个连续 FP32 向量，在设备输出同长的连续向量。测试覆盖空向量、单元素、block 边界两侧和跨多个 block 的尾元素。宿主对每个非空用例逐项对照 CPU。
- CUDA 错误包含失败操作和 Runtime 错误文本，程序返回非零状态。GPU 不可用时，GPU 测试失败并保留诊断。
- 提供向量加法 kernel 的可复现实测入口，单列 CUDA event 计时与算法有效带宽。性能测量前通过正确性用例。
- 初始工程只需 CMake、CUDA Toolkit 与标准 C++，模型、框架、打包和服务实现属于后续阶段。

## 验收标准

| 编号 | 条件 | 验证 |
| --- | --- | --- |
| A1 | 实际环境、CUDA/PyTorch 可用性、Git 和可行性均有记录 | 查阅开发进度 |
| A2 | CMake 正常配置、编译和链接，架构参数可覆盖 | 配置默认值及显式架构并构建 |
| A3 | 实际 GPU 执行 Hello CUDA 并正确回读设备写入 | CTest `hello_cuda` 通过 |
| A4 | Vector Add 全部边界及逐元素比对通过 | CTest `vector_add` 通过 |
| A5 | 错误检查保留上下文、可使失败返回非零 | CTest `cuda_check` 通过，GPU 正常路径也检查 launch 与异步错误 |
| A6 | 文档可复现构建、测试和 GPU 排查；文档包含数学、布局、参考、边界、benchmark 及局限 | 查阅环境和 kernel 指南，执行其中的构建步骤 |
| A7 | 实际 GPU 上跑通 benchmark 并保留可解释的测量条件 | 运行 `vector_add --benchmark` 并记录真实输出 |
