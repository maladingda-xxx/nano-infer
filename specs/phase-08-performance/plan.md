# Phase 8 Plan

1. Collect cached, uncached and scheduler baselines with the native runbook. Record whether a timing includes context setup, allocations, Python and output writes.
2. Capture a CUDA timeline and inspect representative kernels with Nsight. Compare prefill and decode shapes and active request counts.
3. Select optimizations from the observed bottlenecks and record the hypothesis before changing code. Re-run the operator, model, cache and scheduler test cases after each change.
