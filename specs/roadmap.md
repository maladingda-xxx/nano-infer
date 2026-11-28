# NanoInfer Master Roadmap

NanoInfer 的首个交付目标是在消费级 NVIDIA GPU 上独立运行 Qwen/Qwen2.5-0.5B-Instruct，并提供可复现的正确性和性能数据。目标环境是 WSL2 与 RTX 4060 Laptop GPU（目标显存 8 GB），实际驱动、设备能力和可用显存须测量。

## 架构与依赖

应用层的 CLI、Python SDK 和 HTTP API 共用 InferenceEngine。引擎管理请求、生成和采样。Runtime 管理序列、prefill、decode 与批处理。模型层处理配置、加载、Transformer 模块和权重。内存层承载 Tensor、allocator、workspace、KV cache 和分页映射。算子层调用自研 CUDA kernel 或 cuBLAS，硬件层使用 CUDA Runtime、stream 与 event。

按 Phase 0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 推进。每阶段开始前建立独立规格、方案、任务和验收清单，完成后记录实际证据。

| 阶段 | 交付与关键工作 | 完成条件 |
| --- | --- | --- |
| 0 环境与初始化 | 实测 WSL、GPU、编译器、Python 和 Git。建立 CMake、Hello CUDA、Vector Add、CTest、项目约定和环境指南 | 标准命令构建，GPU 执行与 CPU 对照通过，边界和 CUDA 错误检查通过，文档可用于复现 |
| 1 PyTorch Reference | Tiny Transformer 先验证 RMSNorm、RoPE、GQA、因果掩码、SwiGLU、Block 和 greedy generation。随后读取真实配置和 Safetensors，处理 QKV bias、残差、final norm、LM head 与 tied embeddings | 模块独立测试通过，真实模型逐层和最终 logits 对照 HF，生成可读文本，记录基线 |
| 2 CUDA 基础设施 | Device、Tensor、DType、Shape、allocator、stream、event timer 与错误检查。理解线程、warp、SM、寄存器、全局和共享内存及异步执行 | CPU/GPU Tensor 所有权和释放明确，必要 dtype 与双向传输验证通过，排查非法访问和已知泄漏 |
| 3 自研 CUDA 与混合执行 | 在 Phase 0 Vector Add 基础上，依序实现 Embedding、Reduce Sum/Max、GEMM、Softmax、RMSNorm、RoPE、SiLU、Fused SwiGLU、Attention、Argmax。用 Python extension 逐步接入 Reference，评估 naive、shared memory、warp shuffle、向量化和融合 | PyTorch 对照覆盖边界、非对齐及模型尺寸，保留版本性能对比，运行 Compute Sanitizer，明确自研与库调用范围 |
| 4 原生 Runtime | 解析真实配置，加载并上传权重，用 cuBLAS、自研算子和复用 workspace 完成原生前向与 greedy generation | 从 token IDs 原生生成，中间张量和 logits 对照通过，正常生成中英文，核心前向独立于 PyTorch |
| 5 连续 KV Cache | 实现 contiguous 布局、append、reset、prefill、decode 和位置管理，按 KV heads 储存 GQA 缓存 | 有无缓存 logits 对照通过，可生成至少 256 tokens，重复运行显存稳定，记录 TTFT、TPOT、吞吐和峰值显存并解释复杂度 |
| 6 PagedAttention | 实现 GPU KV block pool、allocator、block table、序列元数据、分页写入与 attention | 非连续物理块与连续 Attention 对照通过，随机回收压力测试和容量不足处理通过，量化利用率 |
| 7 Scheduler | 实现请求与序列、等待和运行队列、FCFS、静态批处理、continuous batching、token budget、取消与回收。用真实批量模型计算 | 异长请求隔离、取消和资源回收正确，目标并发为 8 条短序列并实测可行性，比较调度策略的延迟、吞吐和显存 |
| 8 性能优化 | 基于 profiling 选择融合 RMSNorm/SwiGLU、向量化、FP16/FP32 累加、online softmax、GPU sampling、workspace 复用、CUDA Graph 或 attention tiling | 至少三项有实测依据的优化，保存前后 profiling 与原始数据，通过回归并说明收益、代价和适用范围 |
| 9 SDK 与服务 | pybind11、Python SDK、CLI、FastAPI 与 SSE。支持 greedy、temperature、top-k、top-p、seed、stop tokens、取消和 metrics。默认绑定 localhost | 共用一个引擎，流式、非流式、并发和错误处理通过，实测至少一个 OpenAI SDK 客户端，文档标出兼容范围 |
| 10 Benchmark 与开源交付 | 补齐评测、文档、自动化测试、许可证、变更记录及贡献指南，按授权准备 GitHub Release | 在相同模型、精度、token 数、采样与硬件条件下复现结论，原始数据和运行环境可追溯，交付双语 README、架构、kernel、KV cache、调度、性能、API 与安装文档 |

Phase 9 计划验证 `GET /health`、`GET /v1/models`、`POST /v1/completions`、`POST /v1/chat/completions`、`GET /metrics`。

Phase 10 对照 PyTorch Eager、Hugging Face Transformers、算子级 cuBLAS、llama.cpp CUDA，以及环境支持时的 PyTorch 编译版本和 vLLM。指标包括 TTFT、TPOT、token 间时延、吞吐、端到端时延、P50/P95/P99、峰值显存、KV 利用率、kernel 时延、数值误差、TFLOPS、有效带宽。记录 GPU、驱动、CUDA、模型修订、Git commit、构建参数、预热、重复次数和原始结果。

## 首个稳定版本的范围

范围限单 GPU、单模型架构、自回归推理。INT4/INT8、speculative decoding、多 GPU 与各种并行、分布式推理、prefix cache、chunked prefill、多架构、完整 FlashAttention 实现和 Web Dashboard 延后评估。分页阶段也暂缓 copy-on-write 和 CPU offloading。
