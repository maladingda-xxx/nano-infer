# Phase 2 Development Progress

Status: complete, verified on the RTX 4060 Laptop GPU on 2026-11-28. All five CTest cases passed on the target. Compute Sanitizer diagnostics were recorded and instrumented memory checking remains blocked.

## Implementation

1. Wrote the specification, plan, tasks and acceptance criteria before implementation.
2. Added the `nanoinfer_runtime` CMake target and public C++17 APIs for `Device`, `Shape`, `DType`, `Buffer` and `Tensor`. Shared CUDA error handling with the Phase 0 samples.
3. Added a nonblocking `Stream`, an event timer that records on one stream and waits for the stop event, and separate host and GPU CTest cases.
4. Documented resource ownership, copy completion and the GPU verification commands in the [CUDA Runtime guide](../../docs/development/cuda-runtime.md).

## Acceptance evidence

Environment: AIInfra WSL2, GCC 13.3, CMake 3.28.3, CUDA Toolkit 12.8.93. Builds and logs are on the E:-backed WSL filesystem. The target run used the ordinary WSL terminal and reported an NVIDIA GeForce RTX 4060 Laptop GPU (SM 8.9).

| ID | Status | Command and result |
| --- | --- | --- |
| A1 | Pass | Built `build-phase02` with `cmake -S . -B build-phase02 -G Ninja -DCMAKE_BUILD_TYPE=Release` and `build-phase02-sm86` with `-DCMAKE_CUDA_ARCHITECTURES=86`. `cuobjdump --list-elf` confirmed the respective device binaries. An initial SM 89 compiler ABI probe failed in a shared nvcc temporary directory. Reconfiguring with `cmake --fresh` and an isolated `TMPDIR` passed. The target run passed `cuda_check`, `hello_cuda` and `vector_add`. |
| A2 | Pass | `ctest --test-dir build-phase02 -L host --output-on-failure` and the equivalent command for `build-phase02-sm86` each passed 2/2 tests. This covers dtype widths, CPU copies, shapes, overflow, empty allocations, CUDA error status and move ownership. |
| A3 | Pass | `ctest --test-dir build-phase02 -V` passed 5/5 on the RTX 4060. `runtime_cuda` passed exact-byte round trips and same-device copies for all five dtypes, device ownership, and 32 repeated allocations of 4 MiB. Device free memory was 7,440,695,296 bytes both before and after that loop. |
| A4 | Pass, with memory-check tool blocked | `runtime_cuda` passed stream ordering, byte comparison, and event timer use and misuse checks. Ten 1 MiB GPU copies after three warm-up copies took 0.115712 ms in total. Compute Sanitizer reported a WDDM debugger interface initialization error followed by `Device not supported`. The memory-check diagnostics are recorded below. |

## Target GPU output

The user saved the complete CTest output in `build-phase02/acceptance/ctest.log`.

```text
device=NVIDIA GeForce RTX 4060 Laptop GPU SM=8.9
timer: copy_bytes=1048576 warmup=3 iterations=10 elapsed_ms=0.115712
allocator: bytes=4194304 repetitions=32 free_before=7440695296 free_after=7440695296 total=8585216000
100% tests passed, 0 tests failed out of 5
```

The event timing measures the GPU interval for the ten copies. The unchanged device-wide free-memory reading is an observation for this allocation test.

The user saved `compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./build-phase02/runtime_test cuda` output in `build-phase02/acceptance/memcheck.log`. It reported `Failed to initialize WDDM debugger interface` and `Device not supported`, with `ERROR SUMMARY: 2 errors`. The leak summary covered zero allocations, so device memory access and leak checking remain unverified. Phase 2 requires recording this diagnostic when initialization fails. Phase 3 retains its Compute Sanitizer verification requirement. See [NVIDIA's Windows debugging interface documentation](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#windows-specific-behavior).

## Additional verification

- A Debug build with `-Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined -fno-omit-frame-pointer` built both host test targets. In this session, `ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-phase02-asan -L host --output-on-failure` failed at LeakSanitizer initialization. The separate `ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-phase02-asan -L host --output-on-failure` diagnostic passed 2/2 host tests for address and undefined behavior checks. Host leak detection remains unverified.
- With the existing AIInfra Python environment, local dependencies and pinned local Qwen checkpoint, `python -B -m unittest discover -s tests/reference -p 'test_*.py' -v` passed 7/7. `python -B -m unittest discover -s tests/reference -p check_qwen.py -v` passed. Both prompts compared 27 tensors with maximum absolute error zero and matched eight greedy tokens.
- In the earlier restricted session, `/dev/dxg` was absent and `nvidia-smi -L` reported GPU access blocked by the operating system. The full CTest run passed 2/5 and failed the three GPU cases at device discovery. Compute Sanitizer exited before the first instrumented API call. The ordinary WSL run above provides the target functional results.

## Next step

Write the Phase 3 specification, plan and tasks for CUDA operators and mixed execution. Resolve or reproduce the Compute Sanitizer issue in a supported environment before Phase 3 memory-check acceptance.
