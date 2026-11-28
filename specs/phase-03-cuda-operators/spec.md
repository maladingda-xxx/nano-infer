# Phase 3 Specification

Phase 3 adds standalone CUDA operators and uses them incrementally in the PyTorch Qwen2 Reference. The target is a single RTX 4060 Laptop GPU under WSL2. The operator layer must be callable from C++ and tested against PyTorch on the target GPU. Native checkpoint loading, native end-to-end generation and KV cache belong to later phases.

## Scope

Implement in roadmap order: Embedding, Reduce Sum and Max, GEMM, Softmax, RMSNorm, RoPE, SiLU, Fused SwiGLU, Attention, and Argmax. Start with straightforward kernels and compare relevant shared-memory, warp, vectorized or fused versions where repeatable measurements support the comparison. Include a teaching GEMM baseline and evaluate cuBLAS for dense production-sized projections. Use PyTorch for Reference operations that have yet to migrate. FP32 is the correctness baseline. FP16 is the inference target, with FP32 accumulation for sensitive reductions.

## First increment: Embedding

Given a contiguous row-major weight `[V, H]` and a contiguous signed INT32 or INT64 tensor of token IDs, compute `output[..., j] = weight[token_ids[...], j]`. The output shape appends `H` to the input shape, including scalar and empty input. `V` and `H` must be positive. FP32, FP16 and BF16 weights are copied bit for bit. IDs must be in `[0, V)`.

The native operation takes caller-owned output storage, an INT32 device scalar for validation, and a CUDA stream. The caller keeps storage alive and orders consumers on that stream. The operator resets the status, sets it to one if any ID is invalid and writes zero to those rows without reading the weight table. The caller must check completion and status before using the output. The Python bridge raises an exception on invalid IDs and returns the original tensor dtype, using PyTorch-owned CUDA storage and its current stream. The mixed Reference backend is opt-in and covers inference only.

## Second increment: Reduce Sum and Max

Reduce the last dimension of contiguous CUDA FP32 or FP16 input of rank at least one. For shape `[..., H]`, each leading index produces one FP32 result. Sum accumulates in FP32 and an empty row sums to positive zero. Max uses negative infinity as its identity and rejects `H = 0`. A zero leading extent with `H > 0` produces an empty output without a kernel launch. Both operations propagate NaN. Infinities follow floating-point arithmetic for Sum and participate normally in Max. The sign of zero from Max is unspecified.

The native entry point accepts caller-owned output and enqueues work on the supplied CUDA stream. The Python bridge uses the current CUDA stream and returns an FP32 tensor without reading it back. Both entry points offer a shared-memory tree and a two-level warp shuffle implementation. Neither has a backward operation. The mixed Qwen2 path still selects custom Embedding. Reductions are standalone building blocks for later Softmax and RMSNorm increments.

Compare against `torch.sum(values, dim=-1, dtype=torch.float32)` and `torch.amax(values.float(), dim=-1)`. For finite random values sampled near unit scale, allow Sum `rtol=1e-5`, `atol=5e-4` to accommodate a different accumulation order. For exactly representable sums, require exact values. Compare Max numerically exactly and check NaN and infinity classification separately. Cover empty and scalar-output shapes, tails around warp and block boundaries, grid-stride rows, and Qwen widths including hidden size, MLP width and vocabulary. Run native sanitizer tests for both versions and benchmark both using the same inputs, preallocated outputs and event timing.

## Third increment: GEMM

Compute `Y = X @ W.T` with contiguous row-major `X[M, K]`, `W[N, K]` and `Y[M, N]`. This matches a bias-free Qwen linear projection. Inputs and output use the same FP32 or FP16 dtype. The dot product accumulates in FP32 and rounds once when written to FP16. The scope is finite inputs, one CUDA device, and 32-bit dimensions shared by the custom and cuBLAS paths. A zero output extent enqueues no work. With `K = 0` and nonempty output, write zeros.

Provide a one-thread-per-output baseline and a 16 × 16 shared-memory tiled implementation, plus a separate native cuBLAS backend using `cublasGemmEx`. All use the caller's stream and preallocated output. The cuBLAS handle is owned by a reusable context bound to one stream. The Python bridge exposes the two custom algorithms for direct PyTorch comparisons. The Reference CLI retains its Embedding integration while GEMM is evaluated as a standalone operator.

Verify exact small cases, non-square and non-aligned dimensions, zero extents, invalid metadata, both dtypes and Qwen projection sizes. Compare both kernels to `torch.nn.functional.linear` on FP32 operands with TF32 disabled, casting to the destination dtype. For inputs sampled with standard deviation 0.25 use `rtol=1e-4`, `atol=1e-4` for FP32 and `rtol=1e-3`, `atol=1e-3` for FP16. Check the native cuBLAS path alongside both custom algorithms with a CPU oracle. Run memcheck and benchmark the three backends using the same GPU buffers and CUDA events. Record setup outside the timed region.

## Fourth increment: Softmax

Normalize the last dimension of a contiguous CUDA tensor of rank at least one. For each nonempty row, compute `exp(x[i] - max(x)) / sum(exp(x - max(x)))` in FP32 and convert the result to the input dtype on store. Supported dtypes are FP32 and FP16. The output has the same shape and dtype in distinct storage. A zero extent returns an empty output without a kernel launch. A masked `-inf` receives exactly zero when the row has a finite maximum. Any NaN, any positive infinity or an all-`-inf` row produces NaN at every position, matching the eager Reference.

Expose caller-owned output and stream in C++, with a PyTorch-owned CUDA output and current-stream launch in Python. The Qwen2 Reference can opt into custom Softmax after `masked_fill` via `--cuda-library` and `--cuda-softmax`. The eager path remains the default. The operator is inference-only and does not create a mask or fuse the attention matrix products.

Compare against `F.softmax(scores, dim=-1, dtype=torch.float32).to(scores.dtype)` on a nondefault CUDA stream. For FP32 use `rtol=2e-5`, `atol=1e-7`. For FP16 use `rtol=1e-3`, `atol=5e-7`. Assert the NaN pattern and exact zeros at masked positions, and check the FP32 sum of stored probabilities for each valid row. Cover rank one, empty dimensions, tails around warp and block boundaries, long rows, grid-stride rows, large logits and Qwen-shaped causal attention. With local Qwen weights, compare first and last decoder block outputs, final logits and eight greedy IDs for two prompts. Use `rtol=5e-4`, `atol=1e-3` for FP32 model tensors. For FP16, compare hidden states with `rtol=2e-2` and an absolute tolerance scaled to one FP16 ulp of the largest activation in the compared stack, and compare logits by identical argmax plus the top-64 values with `rtol=5e-2`, `atol=5e-2`. A fixed absolute tolerance on the near-zero vocabulary tail is below FP16 accumulation noise after 24 layers; greedy decisions and the distribution head are the generation-relevant outputs. Run native memcheck and compare event-timed Python calls using decode and prefill shapes. Record the allocation and submission scope of the timings.

## Fifth increment: RMSNorm, RoPE, SiLU and SwiGLU

Use contiguous FP32 or FP16 tensors on one CUDA device and a caller-owned output of the same shape and dtype. RMSNorm reduces the last dimension, using `x * rsqrt(mean(x²) + eps)` in FP32, rounds that value to the input dtype and multiplies by the corresponding element of the rank-one learned weight. The width and finite epsilon must be positive. RoPE accepts `[..., sequence, head_dim]` and same-dtype cosine/sine tables `[sequence, head_dim]`. The head dimension is positive and even. It computes the split-half Qwen rotation with each product rounded to the input dtype before addition. SiLU computes `x / (1 + exp(-x))`. Fused SwiGLU rounds SiLU to the input dtype before multiplying by the same-shape up projection, avoiding an intermediate tensor. Operations with empty leading extents enqueue no work.

Test the formulas against the corresponding eager Reference operations. Exercise both dtypes, non-aligned tails, the Qwen head, hidden and intermediate dimensions, empty tensors and invalid shape, dtype and stream metadata. Sample finite inputs from a normal distribution and use `rtol=2e-5, atol=2e-6` in FP32 and `rtol=2e-3, atol=2e-5` in FP16. Native tests must run under memcheck. Compare event timings to the eager expressions using the same shapes and precision. Add an opt-in mixed Reference path for all four operators (SwiGLU covers SiLU in the model).

## Sixth increment: GQA attention and Argmax

Causal GQA accepts contiguous `Q[B,Hq,Q,D]`, `K[B,Hkv,K,D]`, and `V[B,Hkv,K,D]` in the same CUDA FP32 or FP16 dtype. Query head `h` reads KV head `h / (Hq / Hkv)`. Query `i` can read keys through `query_start + i`. With nonempty queries, those positions must be within the key sequence. The native call uses two caller-owned `[B,Hq,Q,K]` scratch tensors and a query-shaped output. Use FP32 dot products for scores and weighted values. Round the unscaled scores, scaled scores and probabilities to the tensor dtype at the same boundaries as the eager Reference. Empty batches and query sequences enqueue no work. The Phase 3 implementation materializes causal scores and probabilities, establishing a baseline for later KV cache and fusion.

Argmax reduces the last dimension of a contiguous FP32 or FP16 tensor of rank at least one to an INT64 index tensor. A tie chooses the first index. A row with NaNs chooses the first NaN. A zero-width row is invalid and zero leading extents with nonzero width return empty results. The Python bridge can opt into CUDA Argmax during greedy generation.

Verify causal GQA against eager FP32 dot products cast at the same boundaries, using short, non-aligned, decode-offset and Qwen-shaped cases. Use `rtol=4e-5, atol=4e-6` for FP32 and `rtol=3e-3, atol=3e-4` for FP16. Argmax must match PyTorch exactly in ties, NaNs, wide rows and rank-one inputs. Compare eager and mixed real Qwen intermediate outputs, logits and eight greedy IDs per prompt using the existing model tolerances. Run native memcheck and compare event timings to the eager paths at prefill/decode and vocabulary widths.

## Acceptance

| ID | Required evidence |
| --- | --- |
| A1 | Build the native operator targets and Python-loadable shared library with the configured architecture. Existing host and GPU CTests pass on the target. |
| A2 | Each operator matches PyTorch on boundary, non-aligned and model-sized cases. Record comparison rules and FP32/FP16 results. Embedding must be bitwise equal and reject invalid IDs safely. |
| A3 | Compare mixed Qwen2 execution with eager Reference on real local weights, recording intermediate/output comparisons and greedy token IDs. Preserve the independent Transformers oracle check. |
| A4 | Run Compute Sanitizer memcheck on runnable native operator tests with zero reported errors, including invalid ID cases. A tool initialization failure leaves this criterion pending. |
| A5 | Save reproducible baseline and version measurements, with hardware, driver, CUDA/compiler/build settings, shapes, dtype, warm-up and runs. Record the custom versus cuBLAS execution choices and their measurement scope. |
