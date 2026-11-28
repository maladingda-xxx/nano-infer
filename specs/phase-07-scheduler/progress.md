# Phase 7 Progress

The native scheduler and batch command implement three policies over a common paged pool. Each step batches dense projections and MLP over the selected requests' concatenated input rows. Attention uses each request's page table, absolute positions and reused score scratch. Requests reserve their maximum possible page count for admission, then lease actual blocks on demand. This prevents an admitted request from exhausting the pool mid-decode and can limit concurrency when quotas are conservative.

SM 89 and strict SM 86 builds pass, including `qwen_batch` and `scheduler_test`. The test covers FP32 and FP16 serial versus batch generation, mixed input lengths and output limits, an eight-request cohort, cancellation and pool pressure. Target execution, policy latency and throughput await working CUDA access.
