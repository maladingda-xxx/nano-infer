# Phase 5 Progress

The native runtime implements fixed-capacity per-request K/V storage. At append, it projects only the new rows, rotates using the committed absolute position and uses the visible key length with an independent physical stride. A successful synchronization commits the length. Reset retains the contiguous allocation. The native client defaults to cached generation, and `--uncached` selects the full-prefix baseline.

SM 89 and strict SM 86 builds pass. Target cache equivalence, 256-token generation and timing evidence are recorded below. Compute Sanitizer remains blocked by the WDDM debugger interface.

The [native runbook](../../docs/development/native-runtime.md) records commands for cache comparisons, repeated timing and sanitizer. The cache's reserved bytes are `2 × layers × kv_heads × capacity × head_dim × dtype_size`. The default greedy mode respects checkpoint EOS IDs. The 256-token stress test explicitly ignores EOS.

## Target GPU verification (2026-11-28)

T04 now has target evidence. `kv_cache_test MODEL_DIR` passed for FP32 and FP16: contiguous and interleaved paged appends matched full-prefix logits, capacity rejection preserved committed state, and reset reused the allocation. The paged pool reported 147,456 bytes (FP32) and 73,728 bytes (FP16), two leased blocks and slot utilization 1.

Cached generation matched uncached greedy IDs for both prompts in both dtypes. The long run generated 256 tokens three times in FP16 with EOS disabled: TTFT 239.1/249.2/269.6 ms, TPOT 7.40/8.07/9.24 ms, decode 135.1/123.8/108.2 tokens/s, cache 3,403,776 bytes and workspace 1,305,864 bytes. The complete `check_native_qwen.py --cache --long-run` run now finishes.

A4 remains open because Compute Sanitizer initialization is blocked by the WSL/WDDM debugger interface.
