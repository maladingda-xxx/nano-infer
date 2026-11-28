# Contributing to NanoInfer

Read the [project constitution](specs/constitution.md), [roadmap](specs/roadmap.md) and the current phase documents before editing. Use the target architecture in CMake and keep build products, checkpoint files and raw performance traces out of Git.

- For CUDA changes, describe the math, precision conversions, shapes, stream ownership and launch mapping. Run related host and target comparisons. Record the actual device and results.
- Preserve the eager PyTorch Reference as an independent oracle. Validate model changes on the local checkpoint and compare intermediate values and generated token IDs.
- For performance changes, save a baseline and prove the same workload still passes correctness checks before reporting a delta.

See the [native verification runbook](docs/development/native-runtime.md), [service runbook](docs/development/service.md) and [benchmark guide](docs/development/benchmarks.md) for reproducible commands.
