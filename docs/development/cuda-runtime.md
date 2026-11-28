# Phase 2 CUDA Runtime

`nanoinfer_runtime` is the C++17 library used by later operators and model execution. Its public headers live in `include/nanoinfer` and the CMake target links the CUDA Runtime.

## Storage

| API | Contract |
| --- | --- |
| `Device::cpu()`, `Device::cuda(index)` | Describes CPU placement or a nonnegative CUDA ordinal. CUDA allocation and execution check the real device at use time. |
| `Shape`, `DType` | Describe contiguous row-major storage. The empty dimensions list represents one scalar. Any zero extent makes the tensor empty. Size multiplication is checked before allocation. |
| `Buffer` | Move-only owner of raw bytes. Uses regular host allocation or `cudaMalloc` depending on the device. Empty allocations have a null pointer. |
| `Tensor` | Owns its buffer and records shape and dtype. `copy_from` requires matching shape and dtype and returns after the copy finishes. Moving a tensor transfers allocation ownership; a moved-from tensor may be destroyed or assigned a new value. |
| `CudaError` | Inherits `std::runtime_error` and preserves the original CUDA status. `NANOINFER_CUDA_CHECK` also reports the failed operation. |

`Tensor::data()` returns borrowed storage in the tensor's address space. Host code can fill CPU storage with `std::memcpy`. CUDA addresses go to CUDA APIs and kernels. A tensor must outlive all queued work using its storage. CUDA operations restore the previous device selection on the calling thread. Destructors report cleanup errors to stderr and do not throw.

CPU buffers are pageable. CUDA tensor copies use the explicit legacy default stream and wait for completion. Order any relevant work on a separate nonblocking stream before calling `copy_from`. This phase supports CPU copies, CPU–CUDA copies in both directions, and same-device CUDA copies. On-device conversions, views and pooling can build on these storage primitives. See [CUDA transfer synchronization](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-runtime-api/api-sync-behavior.html).

## Execution

`Stream` creates a nonblocking CUDA stream. `native_handle()` can be passed to CUDA APIs and future kernels on that device. `synchronize()` waits for the queued work. `EventTimer::start(stream)` records an event, and `stop(stream)` records a second event, waits for it and returns elapsed GPU milliseconds. Both events use the same stream. Keep the stream alive through `stop`. The timer is reusable after a completed interval. See [CUDA stream management](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-runtime-api/group__CUDART__STREAM.html) and [CUDA event management](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-runtime-api/group__CUDART__EVENT.html).

## Build and verify

Run GPU acceptance in a WSL terminal with access to the target device. The first command group builds the default SM 89 configuration and runs the full CTest suite, printing the timer and allocator output. The second checks an explicit SM 86 override and runs host checks. The cuda test uses ten 1 MiB device-to-device copies after warm-up, checks the copied bytes, and records free device memory before and after repeated allocations. Free memory is a device-wide observation and can vary with other GPU activity.

```bash
cmake -S . -B build-phase02 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-phase02
ctest --test-dir build-phase02 -V

cmake -S . -B build-phase02-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-phase02-sm86
ctest --test-dir build-phase02-sm86 -L host --output-on-failure
```

Run Compute Sanitizer in the same GPU-enabled terminal and record any initialization failure alongside the test results.

```bash
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./build-phase02/runtime_test cuda
```

Keep the timer smoke measurement separate from a performance benchmark. It measures one GPU stream interval and excludes allocation and host–device transfers. The [progress record](../../specs/phase-02-cuda-infrastructure/progress.md) lists the results recorded so far.
