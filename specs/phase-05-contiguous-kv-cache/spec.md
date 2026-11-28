# Phase 5 Contiguous KV Cache Specification

A native request can retain the post-RoPE keys and unrotated values of each decoder layer. Allocate a request-owned CUDA region with a fixed capacity. Each layer stores separate Key and Value planes in `[kv_heads, capacity, head_dim]` order, using FP32 or FP16. The query and head-to-KV grouping match the uncached Qwen runtime. No weight data is duplicated.

Append one or more tokens using absolute positions from the committed length. A causal query may see its corresponding position and every prior key. A failed append must not advance the visible length. Reset sets the visible length to zero for reuse of the allocation. Calls are synchronous and serialize with the owning runtime's stream. A cache cannot be used by another runtime instance.

## Acceptance

| ID | Evidence |
| --- | --- |
| A1 | Prefill and per-step cached logits match full-prefix logits for FP32 and FP16, including chunked append, capacity rejection and reset/reuse. Record first/last block or equivalent alignment checks. |
| A2 | Both execution modes agree on greedy IDs for deterministic prompts. Complete a target run with at least 256 generated tokens, with an explicit EOS policy recorded. |
| A3 | Record TTFT, mean TPOT, throughput, cache bytes and workspace bytes for repeated target runs. A cache reserves its capacity at creation, and repeated steps do not grow its storage. |
| A4 | The GPU memory and buffer validation test runs cleanly under Compute Sanitizer. |
