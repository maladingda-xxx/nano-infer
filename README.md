# NanoInfer

A lightweight, CUDA-native LLM inference engine designed for consumer-grade NVIDIA GPUs.

NanoInfer runs the local Qwen2.5-0.5B-Instruct checkpoint through an independent PyTorch Reference or a C++/CUDA engine. The native path includes cuBLAS projections, custom operators, contiguous and paged KV caches, and FCFS, static and continuous batching. There is an optional Python SDK and local FastAPI adapter.

**Verification status.** CPU Reference generation and checkpoint inspection have been run with the real weights. Host tests, SM89/SM86 builds, target GPU operator checks and native cached generation pass. Compute Sanitizer diagnostics, performance profiling and service acceptance remain open. [Master Roadmap](specs/roadmap.md)

## Quick start

From the project root, start the native GPU chat. The first run builds `qwen_chat` and then loads the local checkpoint into a resident FP16 KV cache.

```bash
./chat.sh
```

Type a message and press Enter. Use `/reset` to clear the conversation and native cache, and `/exit` to quit. `./chat.sh --cpu` runs the offline CPU Reference instead. The launcher accepts `--max-new-tokens`, `--context`, `--temperature`, `--top-k`, `--top-p`, `--seed` and `--metrics`.

To inspect the native runtime without chatting, use the following commands.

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

在 WSL 的项目目录运行 `./chat.sh`，默认启动原生 GPU 引擎（FP16 + KV cache），首次运行会自动构建 `qwen_chat`；`./chat.sh --cpu` 使用 CPU Reference。输入 `/reset` 清空对话与缓存，输入 `/exit` 退出。可通过 `--max-new-tokens`、`--context`、`--temperature`、`--top-k`、`--top-p`、`--seed` 与 `--metrics` 调整生成。

推荐先用 `inspect_checkpoint` 验证本地权重，再按原生运行手册验收生成、缓存和调度。当前会话已实测真实权重的 GPU 多轮对话、KV cache 复用与 256-token 长生成。Compute Sanitizer、性能分析与服务联调仍有待验收。[原生运行手册](docs/development/native-runtime.md) · [项目路线图](specs/roadmap.md)
