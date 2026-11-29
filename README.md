# NanoInfer

A lightweight, CUDA-native LLM inference engine designed for consumer-grade NVIDIA GPUs.

NanoInfer runs local Qwen2.5 Instruct checkpoints through an independent PyTorch Reference or a C++/CUDA engine. The chat launcher prefers Qwen2.5-1.5B-Instruct in BF16 and falls back to Qwen2.5-0.5B-Instruct in FP16. The native path includes cuBLAS projections, custom operators, contiguous and paged KV caches, and FCFS, static and continuous batching. There is an optional Python SDK and local FastAPI adapter.

**Verification status.** CPU Reference generation and checkpoint inspection have been run with the real weights. Host tests, SM89/SM86 builds, target GPU operator checks and native cached generation pass. The 1.5B checkpoint passes BF16 layer, top-logit, cached and 256-token checks; FP16 is unusable for it because its MLP intermediates exceed the FP16 range, while BF16 shares FP32's exponent range. FP32 remains available as a slower fallback. Compute Sanitizer diagnostics, performance profiling and service acceptance remain open. [Master Roadmap](specs/roadmap.md)

## Quick start

From the project root, start the native GPU chat. The first run builds `qwen_chat` and then loads Qwen2.5-1.5B-Instruct in BF16 into a resident KV cache. If only the 0.5B checkpoint is present, the launcher uses it in FP16.

```bash
./chat.sh
```

Type a message and press Enter. Use `/reset` to clear the conversation and native cache, and `/exit` to quit. `./chat.sh --cpu` runs the offline CPU Reference instead. The launcher accepts `--model-dir`, `--dtype auto|fp16|fp32|bf16`, `--max-new-tokens`, `--context`, `--temperature`, `--top-k`, `--top-p`, `--seed` and `--metrics`. The default `auto` selects BF16 for the 1.5B checkpoint and FP16 for the 0.5B one. On WSL it also enables `iutf8` on the interactive terminal, so Backspace removes a whole multi-byte character instead of leaving an invalid byte sequence.

To inspect the native runtime without chatting, use the following commands.

```bash
mkdir -p build/nvcc-tmp
export TMPDIR="$PWD/build/nvcc-tmp"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build -L host --output-on-failure
./build/inspect_checkpoint /path/to/Qwen2.5-1.5B-Instruct
```

- [Environment and build](docs/development/environment.md)
- [PyTorch Reference and CPU run](docs/development/pytorch-reference.md)
- [Native runtime, GPU acceptance and profiling](docs/development/native-runtime.md)
- [SDK and service](docs/development/service.md)
- [Benchmarks](docs/development/benchmarks.md)
- [Contributing](CONTRIBUTING.md)

## 中文

NanoInfer 面向消费级 NVIDIA GPU，支持 Qwen2.5-0.5B/1.5B-Instruct；聊天默认优先使用 1.5B（BF16），0.5B 作为回退（FP16）。本地权重既可通过 PyTorch Reference 运行，也可用于原生 C++/CUDA 路径。原生实现包含自研算子、cuBLAS 投影、连续与分页 KV Cache、批量调度，以及可选的 Python SDK 和 HTTP 服务。

在 WSL 的项目目录运行 `./chat.sh`，默认启动原生 GPU 引擎（1.5B BF16 + KV cache；仅 0.5B 时使用 FP16），首次运行会自动构建 `qwen_chat`；`./chat.sh --cpu` 使用 CPU Reference。输入 `/reset` 清空对话与缓存，输入 `/exit` 退出。可通过 `--model-dir`、`--dtype auto|fp16|fp32|bf16`、`--max-new-tokens`、`--context`、`--temperature`、`--top-k`、`--top-p`、`--seed` 与 `--metrics` 调整生成；`auto` 会在 1.5B 上选择 BF16、在 0.5B 上选择 FP16。启动器会为交互终端开启 `iutf8`，退格删除中文时按整字符处理，不会残留非法字节。

推荐先用 `inspect_checkpoint` 验证本地权重，再按原生运行手册验收生成、缓存和调度。1.5B 已实测 BF16 逐层/top-64 logits、缓存复用、256-token 长生成和多轮对话（约 60–68 tok/s，显存约 3.58 GB）；它的 MLP 中间值会超出 FP16 范围，Hugging Face FP16 同样产生 NaN，因此 1.5B 默认使用 BF16；`--dtype fp32` 仍可回退（约 35 tok/s，显存约 6.46 GB）。Compute Sanitizer、性能分析与服务联调仍有待验收。[原生运行手册](docs/development/native-runtime.md) · [项目路线图](specs/roadmap.md)
