# Phase 8 Performance Specification

Record a target GPU baseline for native single-request and batch execution. Cover prefill and decode, cached and uncached forward, and all scheduler policies on matching inputs. Attribute costs to operator launches, cuBLAS calls, memory traffic or host synchronization using Nsight Systems and Nsight Compute when supported.

Select at least three improvements from the measured bottlenecks. Re-run the unchanged correctness gates and same-shape target benchmarks after each change. Record hardware, driver, toolkit, compiler, architecture, precision, warm-up, trial count and raw report locations. Keep systems and kernel measurements distinct.

## Acceptance

- Saved baseline timeline, benchmark results and reproducible commands.
- Three changes with baseline evidence, measured deltas and correctness results.
- Target results include latency, throughput and memory with the same model and inputs.
