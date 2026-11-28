# NanoInfer

A lightweight, CUDA-native LLM inference engine designed for consumer-grade NVIDIA GPUs.

NanoInfer runs the local Qwen2.5-0.5B-Instruct checkpoint through an independent PyTorch Reference or a C++/CUDA engine. The native path includes cuBLAS projections, custom operators, contiguous and paged KV caches, and FCFS, static and continuous batching. There is an optional Python SDK and local FastAPI adapter.

**Verification status.** CPU Reference generation and checkpoint inspection have been run with the real weights. Host tests and SM89/SM86 builds pass. Target GPU correctness, profiling and service acceptance remain open. [Master Roadmap](specs/roadmap.md)

## Quick start

With the [local model and Python environment](docs/development/pytorch-reference.md) already available in WSL, start an offline CPU chat from the project root.

```bash
./chat.sh
```

Type a message and press Enter. Use `/reset` to clear the conversation and `/exit` to quit.

To build and inspect the native runtime, use the following commands.

```bash
mkdir -p build/nvcc-tmp
export TMPDIR="$PWD/build/nvcc-tmp"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build -L host --output-on-failure
./build/inspect_checkpoint /path/to/Qwen2.5-0.5B-Instruct
```

- [Environment and build](docs/development/environment.md)
- [PyTorch Reference and CPU run](docs/development/pytorch-reference.md)
- [Native runtime, GPU acceptance and profiling](docs/development/native-runtime.md)
- [SDK and service](docs/development/service.md)
- [Benchmarks](docs/development/benchmarks.md)
- [Contributing](CONTRIBUTING.md)

## 中文

NanoInfer 面向消费级 NVIDIA GPU，当前支持 Qwen2.5-0.5B-Instruct。本地权重既可通过 PyTorch Reference 运行，也可用于原生 C++/CUDA 路径。原生实现包含自研算子、cuBLAS 投影、连续与分页 KV Cache、批量调度，以及可选的 Python SDK 和 HTTP 服务。

在 WSL 的项目目录运行 `./chat.sh`，即可用现有本地权重开始 CPU 多轮对话。输入 `/reset` 清空对话，输入 `/exit` 退出。

推荐先用 `inspect_checkpoint` 验证本地权重，再按原生运行手册验收生成、缓存和调度。当前会话已实测真实权重的 CPU 推理。目标 GPU、性能和服务联调仍有待验收。[原生运行手册](docs/development/native-runtime.md) · [项目路线图](specs/roadmap.md)
