# Phase 5 Progress

The native runtime implements fixed-capacity per-request K/V storage. At append, it projects only the new rows, rotates using the committed absolute position and uses the visible key length with an independent physical stride. A successful synchronization commits the length. Reset retains the contiguous allocation. The native client defaults to cached generation, and `--uncached` selects the full-prefix baseline.

SM 89 and strict SM 86 builds pass. The native cached forward and generation invocations, `kv_cache_test MODEL_DIR`, and the Python target comparison were attempted. In this session they stop at CUDA initialization or availability. Compute Sanitizer exited 255 before any instrumented API. No target cache equivalence, 256-token generation or timing result has been recorded.

The [native runbook](../../docs/development/native-runtime.md) records commands for cache comparisons, repeated timing and sanitizer. The cache's reserved bytes are `2 × layers × kv_heads × capacity × head_dim × dtype_size`. The default greedy mode respects checkpoint EOS IDs. The 256-token stress test explicitly ignores EOS.
