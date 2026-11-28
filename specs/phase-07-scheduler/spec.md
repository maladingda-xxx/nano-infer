# Phase 7 Scheduler Specification

Serve multiple native requests through one Qwen runtime, one weight set and one paged KV pool. A request owns its prompt, output limit and cache. The scheduler supports FCFS, static batch and continuous batch. Order admission by submission and reserve enough pool blocks for an admitted request's maximum sequence length. Release leases on finish or cancellation. The token budget counts input rows consumed by each step, including prefill and decode.

Compute projection and MLP matrix multiplies over the concatenated input rows of the step. A request's GQA uses its own absolute positions, lengths and page table. Reuse the attention scratch across requests within a layer. Gather the final row for each request and select one next token per request. A failed step leaves the committed caches and visible token counts unchanged.

## Acceptance

| ID | Required evidence |
| --- | --- |
| A1 | A target test compares each batch sequence with the corresponding serial generation, including different prompt lengths, cancellation, slot reuse and pool pressure. |
| A2 | Compare FCFS, static and continuous policies on identical prompts, including an 8-request run. Record step batch sizes, token budget, latency and generation throughput. |
| A3 | Verify errors and cancellation release block reservations and preserve unrelated requests. |
