# Phase 7 Plan

1. Generalize the native runtime step to project a concatenated token batch. Keep per-request packed heads, position tables and cache offsets, and reuse one scratch region for attention.
2. Admit requests with a conservative worst-case block reservation. Use the same executor for all policies. FCFS admits one request, static backfills after the whole cohort completes, and continuous backfills every step.
3. Apply the token budget inside each step, distribute one token to each selected request, and release completed or cancelled requests. Add target tests and a native batch command to reproduce results.
