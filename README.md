# NanoInfer

A lightweight, CUDA-native LLM inference engine designed for consumer-grade NVIDIA GPUs.

Phase 0 provides CUDA build and smoke-test examples. See the [Phase 0 progress record](specs/phase-00-initialization/progress.md) for the latest verification status.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

- [Environment and build guide](docs/development/environment.md)
- [Hello CUDA and Vector Add walkthrough](docs/cuda/phase-00-kernels.md)
- [Phase 1 PyTorch reference setup and verification](docs/development/pytorch-reference.md)
- [Constitution](specs/constitution.md)
- [Master Roadmap](specs/roadmap.md)
