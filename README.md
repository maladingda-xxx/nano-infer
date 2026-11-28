# NanoInfer

A lightweight, CUDA-native LLM inference engine designed for consumer-grade NVIDIA GPUs.

Phase 0 provides CUDA build and smoke-test examples. Phase 1 provides the verified PyTorch reference for Qwen2.5-0.5B-Instruct. See the [Phase 0](specs/phase-00-initialization/progress.md) and [Phase 1](specs/phase-01-pytorch-reference/progress.md) progress records for the latest verification status.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

- [Environment and build guide](docs/development/environment.md)
- [Hello CUDA and Vector Add walkthrough](docs/cuda/phase-00-kernels.md)
- [Phase 1 PyTorch reference setup and verification](docs/development/pytorch-reference.md)
- [Phase 2 CUDA runtime API and verification](docs/development/cuda-runtime.md)
- [Constitution](specs/constitution.md)
- [Master Roadmap](specs/roadmap.md)
