# Phase 2 Specification

Provide the reusable C++17/CUDA Runtime infrastructure for NanoInfer operators. This phase supplies storage, device and execution primitives for Phase 3 and later runtime work.

## Behavior

- Represent a CPU device or an explicit nonnegative CUDA device ordinal. Preserve the calling thread's selected CUDA device around runtime operations.
- Represent contiguous, row-major tensor storage with a shape and dtype. Support FP32, FP16, BF16, INT32 and INT64. A rank-zero shape is a scalar with one element. A zero extent produces zero elements and no allocation. Check element and byte size overflow before allocation.
- Allocate and release host and CUDA storage using move-only RAII. Provide completed copies for CPU-to-CPU, CPU-to-CUDA, CUDA-to-CPU and same-device CUDA-to-CUDA tensors with matching shapes and dtypes. Reject cross-GPU copies. A copy neither converts dtype nor changes layout.
- Provide a nonblocking CUDA stream, explicit synchronization and an event timer for one interval on the same stream. Reject invalid timer calls. CUDA failures retain the runtime status and operation. Resource cleanup emits a diagnostic if CUDA reports failure.

## Acceptance

| ID | Pass condition |
| --- | --- |
| A1 | CMake builds the reusable runtime, existing samples and tests for the default SM 89 and with an explicit architecture override. Existing Phase 0 tests still pass on the target GPU. |
| A2 | Host tests verify shape and dtype, scalar and empty tensors, overflow, copies, mismatched metadata, move ownership, and CUDA error reporting without requiring a CUDA device. |
| A3 | On the target GPU, verify exact byte round trips for every supported dtype, same-device copies, device ownership, and repeated allocation and release. |
| A4 | On the target GPU, verify that an async copy is ordered within a nonblocking stream, the event timer measures that work and reports a finite nonnegative time, and misuse is rejected. Record GPU and memory-check diagnostics, including any tool initialization errors. |

Phase 2 uses existing CUDA Runtime operations. Tensor views, pinned host memory, pooled storage, cross-device copies, operator kernels and KV caches are later work.
