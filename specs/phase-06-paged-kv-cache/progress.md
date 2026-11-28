# Phase 6 Progress

The host allocator uses move-only leases and maintains a bounded free list. The CUDA pool stores head-major K/V planes across all layers. Each request uploads newly leased block IDs into its device table. Both append and attention use the table to map logical tokens to physical positions. On failure the runtime synchronizes before returning newly leased blocks. Reset and destruction return leases to the same pool.

- A1 passed. `kv_block_allocator_host` ran 10,000 seeded acquisition and release steps, checking uniqueness, exhaustion and full recovery. It passed in the SM 89 and strict SM 86 host suites.
- A2 and A3 remain open. `kv_cache_test` includes an interleaved block assignment and a failed append followed by reset and recovery. It also reports pool bytes and slot utilization. The restricted session cannot initialize CUDA.
