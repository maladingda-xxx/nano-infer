# Phase 6 Progress

The host allocator uses move-only leases and maintains a bounded free list. The CUDA pool stores head-major K/V planes across all layers. Each request uploads newly leased block IDs into its device table. Both append and attention use the table to map logical tokens to physical positions. On failure the runtime synchronizes before returning newly leased blocks. Reset and destruction return leases to the same pool.

- A1 passed. `kv_block_allocator_host` ran 10,000 seeded acquisition and release steps, checking uniqueness, exhaustion and full recovery. It passed in the SM 89 and strict SM 86 host suites.
- A2 and the utilization part of A3 pass on the target; the memcheck part of A3 remains blocked. `kv_cache_test` includes an interleaved block assignment, paged/contiguous logits in both dtypes, pool exhaustion and a failed append followed by reset and recovery. Target evidence is recorded below.

## Target GPU verification (2026-11-28)

A1 still passes. A2 now passes on the target: `kv_cache_test` interleaved two paged requests, compared paged and contiguous logits in FP32 and FP16, rejected an exhausted pool without changing the request or allocator state, and recovered after reset. A3 recorded paged bytes 147,456 (FP32) and 73,728 (FP16), two leased blocks and full slot utilization. The memcheck half of A3 remains blocked by the Compute Sanitizer WDDM error.
