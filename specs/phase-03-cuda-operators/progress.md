# Phase 3 Development Progress

The Embedding and Reduce Sum/Max increments are implemented and verified on the host. Target GPU acceptance remains open. GEMM is the next operator.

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

## Reduce Sum and Max

Implemented last-axis FP32 and FP16 reduction with FP32 accumulation and output. The two versions share the same block and input mapping. The baseline uses shared-memory tree reduction, and the default warp-based version shares one value per warp. Both use the Phase 2 stream and reuse the Python CUDA bridge. The mixed Qwen execution still uses custom Embedding; reductions are available independently for Softmax and RMSNorm development.

| ID | Status | Evidence |
| --- | --- | --- |
| A1 | Build and host pass, target GPU pending | `cmake --build` succeeded in `build-phase03` and `build-phase03-sm86`. `cuobjdump --list-elf` confirmed SM 89 and SM 86 in the respective artifacts. The host label passed 4/4 in both builds. Full CTest passed four host cases and failed five GPU cases during CUDA initialization. |
| A2 | Host checks pass, GPU comparison pending | `check_reduction.py host` checked Python input validation, the shared library symbol and native error propagation. GPU verification stopped at `CUDA is unavailable in this process`. |
| A3 | Reference regressions pass, mixed GPU acceptance pending | The Embedding bridge host smoke check and all seven Reference unit tests passed. The offline CPU Qwen comparison against Transformers again matched 27 tensors and eight greedy IDs per prompt across two prompts. |
| A4 | Blocked | `compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./build-phase03/reduction_test cuda` exited 255 before the first instrumented API call. |
| A5 | Static resource check pass, target performance pending | SM 89 shared-memory tree kernels use 1,024 bytes of shared memory per block and 16 registers per thread. Warp shuffle kernels use 32 bytes and 16 to 17 registers. These are compile-time values. The timing command stopped at GPU availability. |

Restricted-session logs are under `build-phase03/acceptance/` with the `codex-reduction-` prefix. The [target GPU runbook](../../docs/cuda/phase-03-reduction.md) has the native, PyTorch, sanitizer and timing commands. The target still needs Embedding and reduction evidence before Phase 3 acceptance.
