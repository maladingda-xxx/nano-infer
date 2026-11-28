# Phase 3 Specification

Phase 3 adds standalone CUDA operators and uses them incrementally in the PyTorch Qwen2 Reference. The target is a single RTX 4060 Laptop GPU under WSL2. The operator layer must be callable from C++ and tested against PyTorch on the target GPU. Native checkpoint loading, native end-to-end generation and KV cache belong to later phases.

## Scope

Implement in roadmap order: Embedding, Reduce Sum and Max, GEMM, Softmax, RMSNorm, RoPE, SiLU, Fused SwiGLU, Attention, and Argmax. Start with straightforward kernels and compare relevant shared-memory, warp, vectorized or fused versions where repeatable measurements support the comparison. Include a teaching GEMM baseline and evaluate cuBLAS for dense production-sized projections. Use PyTorch for Reference operations that have yet to migrate. FP32 is the correctness baseline. FP16 is the inference target, with FP32 accumulation for sensitive reductions.

## First increment: Embedding

Given a contiguous row-major weight `[V, H]` and a contiguous signed INT32 or INT64 tensor of token IDs, compute `output[..., j] = weight[token_ids[...], j]`. The output shape appends `H` to the input shape, including scalar and empty input. `V` and `H` must be positive. FP32, FP16 and BF16 weights are copied bit for bit. IDs must be in `[0, V)`.

The native operation takes caller-owned output storage, an INT32 device scalar for validation, and a CUDA stream. The caller keeps storage alive and orders consumers on that stream. The operator resets the status, sets it to one if any ID is invalid and writes zero to those rows without reading the weight table. The caller must check completion and status before using the output. The Python bridge raises an exception on invalid IDs and returns the original tensor dtype, using PyTorch-owned CUDA storage and its current stream. The mixed Reference backend is opt-in and covers inference only.

## Acceptance

| ID | Required evidence |
| --- | --- |
| A1 | Build the native operator targets and Python-loadable shared library with the configured architecture. Existing host and GPU CTests pass on the target. |
| A2 | Each operator matches PyTorch on boundary, non-aligned and model-sized cases. Record comparison rules and FP32/FP16 results. Embedding must be bitwise equal and reject invalid IDs safely. |
| A3 | Compare mixed Qwen2 execution with eager Reference on real local weights, recording intermediate/output comparisons and greedy token IDs. Preserve the independent Transformers oracle check. |
| A4 | Run Compute Sanitizer memcheck on runnable native operator tests with zero reported errors, including invalid ID cases. A tool initialization failure leaves this criterion pending. |
| A5 | Save reproducible baseline and version measurements, with hardware, driver, CUDA/compiler/build settings, shapes, dtype, warm-up and runs. Record the custom versus cuBLAS execution choices and their measurement scope. |
