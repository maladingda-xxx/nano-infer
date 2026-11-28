# Phase 0 CUDA 内核

Hello CUDA 检验硬件层的 launch、同步与设备回读。Vector Add 用最简单的逐元素运算走通算子层验证链路，以后可以用同样的方法排查算子是计算错误、拷贝错误还是启动失败。PyTorch 可以用 CUDA Tensor 的 `a + b` 调用逐元素算子，当前示例直接展示线程映射和内存传输。

## Hello CUDA

宿主先在设备全局内存写入 0。网格配置 `<<<1, 1>>>` 启动一个 block、一个线程，写入一个连续的 `int` 标记 42。宿主验证回读值等于参考常量 42。固定大小为 1，游标和多线程竞争均不涉及，时间和空间为 Θ(1)。该样例只验证可执行链路，一个活跃线程的计算量太小，性能主要体现启动与调度开销。

如环境支持 Nsight Systems，可查看单次 kernel 及其前后的 API 调用。以 CUDA kernel 统计中的 `write_marker` 为准，分别保存 kernel 时长与 API 时长。单样本会受首次启动与采集影响；做比较时应在同一环境重复采集。

```bash
nsys profile --trace=cuda --stats=true --output=build/hello_cuda_profile ./build/hello_cuda
```

## Vector Add

两个输入和一个输出均为独立的设备缓冲区，每个存放 `n` 个连续 FP32 元素。每项计算 `out[i] = lhs[i] + rhs[i]`。空向量直接返回，允许传空指针。教学示例只接受内置尺寸，设备分配和 grid 维度使用这些尺寸。

- 正长度用 `ceil(n / 256)` 个 block。线程索引为 `blockIdx.x * blockDim.x + threadIdx.x`，最后一个 block 用 `i < n` 屏蔽越界线程。
- SM 调度 block 内的 warp，每个 warp 有 32 个线程。相邻线程访问连续的 FP32 元素，有利于合并全局内存访问。算法逐元素读取两次、写入一次，计算值可留在寄存器中，没有共享内存或需要复用的中间数据。
- 每个有效线程独占一个输出元素。线程之间没有数据依赖，kernel 内无需 block barrier。宿主用 `cudaGetLastError` 检查启动，用 `cudaDeviceSynchronize` 检查实际执行，随后回读 GPU 写入。生命周期由 RAII 管理，检查路径覆盖错误返回。
- 总工作量为 Θ(n)，三个数组合计占 Θ(n) 空间，kernel 无额外数组。每元素一次加法和 12 字节算法流量，较大规模预期更受内存层次结构带宽约束，较小规模可能主要受启动开销影响。需要 profiler 数据才能确认瓶颈。
- CPU 逐项计算期望值。输入使用小幅有符号整数的二进制分数，两数与其和均精确可表示，因此逐项精确比较。设备输出预置 NaN 以暴露漏写。尺寸 0、1、255、256、257、65537 覆盖空输入、单元素、block 边界与多 block 尾部。

关于线程层次、内存访问和同步，见 [CUDA C++ Programming Guide 12.8](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-c-programming-guide/index.html)。

## Vector Add 性能测量

`./build/vector_add --benchmark` 先通过正确性用例，然后对 4,194,304 个元素预热 10 次、测量 100 次。CUDA events 在同一默认 stream 记录起止时间。输出设备、尺寸、block 大小、预热和迭代数、总时间、平均时间与有效 GB/s。有效带宽分子为每轮 `3 × n × sizeof(float)`，分母为平均时间。分配、清零和 CPU–GPU 传输均位于计时区间之外。这里的带宽基于算法字节数，实际 DRAM 流量需使用 profiler 计数器。保留原始输出，同时记录 `nvidia-smi`、`nvcc --version`、构建参数和 Git commit。

获取基线后，可以用 profiler 看内存事务和利用率，再决定是否尝试向量化访存或在真实推理链路中融合相邻算子。当前代码只提供单一版本。
