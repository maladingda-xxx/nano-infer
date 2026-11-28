# Phase 6 Paged KV Cache Specification

Allow multiple native requests to share one preallocated GPU K/V pool on the same runtime. Each physical block reserves a fixed number of token positions for each layer and KV head. A per-request INT32 block table maps logical token blocks to physical blocks. Tables remain private to each request. Blocks are leased on demand, and reset or destruction returns leases to the pool.

Allocation rejects exhaustion atomically. A failed append leaves the committed length and prior block leases unchanged. Attention and cache writes use the same block mapping. Support decode and multi-token append with absolute positions and the same causal mask as the contiguous path. This single-stream baseline still materializes scores and probabilities.

## Acceptance

| ID | Required evidence |
| --- | --- |
| A1 | Host stress tests verify exclusive leases, bounded capacity, exhaustion and recovery. |
| A2 | Force interleaved leases on the target GPU and compare paged and contiguous logits in FP32 and FP16, including reset, exhaustion and recovery. |
| A3 | Record live blocks, physical bytes and allocated slot utilization. Run the native test under memcheck. |
