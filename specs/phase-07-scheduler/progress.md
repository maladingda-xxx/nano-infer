# Phase 7 Progress

The native scheduler and batch command implement three policies over a common paged pool. Each step batches dense projections and MLP over the selected requests' concatenated input rows. Attention uses each request's page table, absolute positions and reused score scratch. Requests reserve their maximum possible page count for admission, then lease actual blocks on demand. This prevents an admitted request from exhausting the pool mid-decode and can limit concurrency when quotas are conservative.

SM 89 and strict SM 86 builds pass, including `qwen_batch` and `scheduler_test`. The test covers FP32 and FP16 serial versus batch generation, mixed input lengths and output limits, an eight-request cohort, cancellation and pool pressure. Target execution now passes for both dtypes; one workload's policy latency and throughput are recorded below. Percentiles, repeated trials and profiling remain open.

## Target GPU verification (2026-11-28)

`kv_cache_test` and `scheduler_test` passed for FP32 and FP16. The scheduler test covered nine mixed-length prompts under FCFS, static and continuous policies, compared every batch sequence with serial generation, cancelled queued and running requests, recovered pool pressure and ran an eight-request cohort.

`qwen_batch` served the documented eight requests (49 tokens) in FP16 with 64 blocks, block size 16, eight active requests and a 128-token budget: FCFS 707.5 ms / 69.3 tokens/s / peak batch 1, static 567.2 ms / 86.4 tokens/s / peak batch 8, continuous 601.1 ms / 81.5 tokens/s / peak batch 8. Workspace was 482,568 bytes for FCFS and 3,362,880 bytes for the batching policies. Policy latency percentiles, repeated trials and profiling remain open.
