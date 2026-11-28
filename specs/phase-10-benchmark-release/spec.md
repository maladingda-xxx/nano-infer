# Phase 10 Benchmark and Release Specification

Compare engines on identical local weights, token IDs, precision, output length and sampling policy. Record the device, compiler, driver, model reference and software revisions. Keep raw observations with aggregate statistics. Distinguish cold process setup, warm inference, native allocated buffers and allocator-reported peak memory.

Deliver bilingual entry documentation, commands to reproduce correctness and performance, and guidance for contributors. Release publication is a separate owner action. The distribution license must be selected by the repository owner.

## Acceptance

- Reproducible native, PyTorch Eager, Transformers and cuBLAS comparisons with raw target evidence.
- Record llama.cpp CUDA results using the same checkpoint and comparable precision. Also measure PyTorch compile and vLLM when supported.
- Validate all documented run paths, including the target service and a clean host build.
- Review documentation, license and release notes before publication.
