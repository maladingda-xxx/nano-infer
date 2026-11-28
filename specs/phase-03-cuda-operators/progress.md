# Phase 3 Development Progress

The Embedding increment is implemented and verified on the host. Target GPU acceptance remains open. The rest of the operators are pending.

## Implementation

1. Wrote the specification, plan and acceptance conditions before adding operator code.
2. Added `nanoinfer_ops` and an asynchronous native Embedding API using the Phase 2 `Tensor` and `Stream` classes. The gather retains each row's bits and reports out-of-range IDs through a device scalar.
3. Added `nanoinfer_cuda` and a `ctypes` bridge using PyTorch-owned buffers and its current CUDA stream. Added `--cuda-library` to the Reference CLI as an opt-in path, with the same checkpoint keys and tied projection weight.
4. Added native and PyTorch checks, the benchmark and [target GPU run instructions](../../docs/cuda/phase-03-embedding.md).

## Embedding verification

Environment: AIInfra WSL2, GCC 13.3, CMake 3.28.3, CUDA Toolkit 12.8.93. Model files stay at their existing path. Builds and logs stay in the E:-backed WSL filesystem.

| ID | Status | Evidence |
| --- | --- | --- |
| A1 | Build and host pass, target GPU pending | The default Release Ninja build and the `-DCMAKE_CUDA_ARCHITECTURES=86` override succeeded. `cuobjdump --list-elf` confirmed both targets in their respective shared libraries. `ctest --test-dir <build-directory> -L host --output-on-failure` passed 3/3 in each build. The full CTest invocation passed the three host tests and failed in initialization for all four GPU tests before kernel execution. |
| A2 | Host checks pass, GPU comparison pending | `check_embedding.py host` loaded the Python shared library and exercised CPU argument rejection and a native C ABI error. The GPU check exited with `CUDA is unavailable in this process`. |
| A3 | Eager Reference regressions pass, mixed GPU comparison pending | `python -B -m unittest discover -s tests/reference -p 'test_*.py' -v` passed 7/7, including checkpoint loading with an alternate embedding callable. The offline real-checkpoint `check_qwen.py` passed on CPU with max absolute error zero across 27 tensors and matching eight greedy IDs per prompt for two prompts. The default Reference CLI generated four tokens from the real local checkpoint on CPU and rejected `--cuda-library` for `--device cpu`. |
| A4 | Blocked | `compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./build-phase03/embedding_test cuda` exited 255 before the first instrumented API call. The Phase 2 run in the ordinary WSL terminal separately reported a WDDM debugger interface error. |
| A5 | Target performance pending | `cuobjdump --dump-resource-usage build-phase03/libnanoinfer_cuda.so` reported 18 registers per thread and zero shared or local memory for all four SM 89 kernel instantiations. The benchmark invocation stopped at GPU availability. |

The restricted session has no `/dev/dxg` and `nvidia-smi -L` reports `GPU access blocked by the operating system`. Logs are in `build-phase03/acceptance/codex-ctest.log`, `codex-memcheck.log`, `codex-torch-cuda.log` and `codex-embedding-benchmark.log`.

The first SM 86 diagnostic configuration applied `-Wpedantic -Werror` to nvcc's generated host code. GCC rejected the generated line directives during the compiler probe. The rerun retained `-Wall -Wextra -Werror` for nvcc's host compiler and `-Wpedantic` for ordinary C++ files and completed successfully.

The target GPU still needs to run the native cases, FP32/FP16 mixed Qwen comparison, memory checking and measurements. The next implementation is Reduce Sum/Max.
