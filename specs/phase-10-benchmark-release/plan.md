# Phase 10 Plan

1. Provide one runner for the local PyTorch Reference, Transformers eager and native greedy comparisons. Pin the transcript and exclude checkpoint setup from the reported token intervals.
2. Reuse the native cuBLAS and scheduler harnesses. Preserve logs and record the scenario, model revision, device, dtype and measurement scope for each result.
3. Collect external backend evidence from compatible tools on the target machine. Keep unsupported or missing engines explicit.
4. Verify the bilingual README, runbooks and developer instructions. Prepare release notes after the target gates and owner license decision.
