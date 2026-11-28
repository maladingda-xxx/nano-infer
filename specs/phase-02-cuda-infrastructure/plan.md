# Phase 2 Technical Plan

## Storage and device selection

Build a static `nanoinfer_runtime` CMake target with public headers in `include/nanoinfer`. `Device` represents placement; an internal scoped device guard switches the calling thread for CUDA operations and restores it. `Buffer` owns raw byte storage through a device-aware deleter. `Tensor` composes that buffer with a `Shape` and `DType`. Moving a tensor transfers ownership without copying payload bytes. Pageable host storage and `cudaMalloc` keep allocation and teardown explicit. Pinned host storage and a CUDA memory pool could improve transfers or reuse in a later phase. These alternatives would add allocation modes and new lifetime rules.

Contiguous storage requires the product of the extents times the dtype width. Check the factors before multiplication, and handle zero extents before checking the other products. BF16 stores bytes for the Qwen checkpoint. FP16 and FP32 support inference and correctness checks. INT32 and INT64 cover token IDs and later indexing. Raw storage access is a borrowed pointer and follows CUDA address-space and synchronization rules.

## Execution and timing

Host copies use `std::memcpy`. CUDA copies submit `cudaMemcpyAsync` on the explicit legacy default stream and synchronize it before returning. This gives callers a single completion contract across pageable host transfers and device copies. Callers order competing work on nonblocking streams before using the blocking copy API.

`Stream` owns a nonblocking CUDA stream and exposes its native handle for operators. `EventTimer` records start and stop on that same stream, waits for the stop event and measures the interval on the GPU timeline. A wall clock measures end-to-end time and would include host scheduling. The stream and any buffers referenced by its work must remain valid through completion.

## Verification

Register separate host and GPU CTest cases for the infrastructure. Run host-only tests as a diagnostic when the CUDA device is unavailable. Keep the full suite required for GPU acceptance. The GPU test checks byte equality for H2D/D2H/D2D copies, exercises repeated allocations, and times repeated 1 MiB D2D transfers after a warm-up. The result is a timer smoke check rather than a throughput claim. Attempt Compute Sanitizer memcheck with leak checking and record any environmental failure.

Runtime semantics come from the NVIDIA CUDA documentation for [transfer synchronization](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-runtime-api/api-sync-behavior.html), [streams](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-runtime-api/group__CUDART__STREAM.html) and [events](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-runtime-api/group__CUDART__EVENT.html).
