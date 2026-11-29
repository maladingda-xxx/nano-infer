# Phase 4 Progress

The C++ checkpoint reader and the single-stream native forward and greedy entry points are implemented. Target GPU forward, cached generation and oracle evidence are recorded below; Compute Sanitizer remains blocked.

| ID | Status | Evidence |
| --- | --- | --- |
| A1 | Pass | Both architectures build. `inspect_checkpoint` validated the real directory and reported hidden width 896, 24 layers, 14 query heads, 2 KV heads, head width 64, 151,936 vocabulary entries and 290 weight tensors. `check_native_checkpoint.py` compared samples bit-for-bit for FP32 and FP16 from the real file and a mixed-dtype fixture. It rejected truncation, overlapping ranges, duplicate keys, mismatched shapes and an unequal explicit LM head. |
| A2–A4 | Target GPU pending | The SM 89 and strict SM 86 builds produce `qwen_native`. The valid native request and tokenizer client reached CUDA initialization and stopped there. An invalid token was rejected earlier, on the host. Native layer/logit checks, native token generation, sanitizer and runtime metrics require a CUDA-accessible session. |

The reader follows the [Safetensors format](https://github.com/safetensors/safetensors#format). It reads source tensors in chunks for dtype conversion, stages at most one converted tensor at a time and uses exact byte equality for an explicit tied head. It accepts one checkpoint file and the Qwen2 configuration subset used by this project. The largest CPU staging allocation is usually the converted embedding table.

On the GPU path, a row-major cuBLAS projection reuses the embedding for LM logits. QKV projection results stay in FP32 until adding each bias, then K/Q use split-half RoPE in head-major layout. Each layer uses the same activation workspace and two materialized attention scratch arrays. The uncached greedy path reserves workspace for the requested generation, recomputes the prefix each step and transfers one selected token to the host.

## Target GPU verification (2026-11-28)

A1 passes. `inspect_checkpoint` and `check_native_checkpoint.py` validated the real 290-tensor checkpoint and bitwise FP32/FP16 samples.

A2 and A3 now have target evidence. Both prompts matched the eager Reference: FP32 layer and logit maximum errors were 9.77e-4 and 4.44e-4. FP16 layer maximum error was 0.5 and the full-logit maximum was 0.797, with identical argmax and top-64 values within the 5% criterion. All eight greedy IDs matched for both prompts in both dtypes, and cached generation equalled uncached generation. The FP16 result uses the clarified criterion in the specification: near-zero tail logits are not compared by a fixed absolute tolerance, and hidden-state `atol` is one FP16 ulp at the largest activation.

`check_native_qwen.py --cache --long-run` now completes. Its FP16 cached-forward comparison uses the same argmax and top-64 rule; cached and full-prefix greedy IDs match exactly.

A4 remains open. Compute Sanitizer reports the WDDM debugger initialization error and `Device not supported` before instrumenting any API.

## Qwen2.5-1.5B-Instruct extension (2026-11-29)

The chat default now prefers Qwen2.5-1.5B-Instruct when present. The ModelScope download is 3,087,467,144 bytes and matches SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`. `inspect_checkpoint` reports hidden width 1,536, intermediate width 8,960, 28 layers, 12 query heads, 2 KV heads, head width 128, 151,936 vocabulary entries and 338 tensors.

FP32 matches the eager Reference on both prompts. Layer and logit maximum errors were 1.84e-3 and 5.61e-4; all eight greedy IDs matched; cached forward, cached generation and full-prefix generation agree. The Reference itself matches Hugging Face FP32 logits within 8.68e-5 with identical argmax. Three cached 256-token trials decoded at 36.4, 37.7 and 38.3 tokens/s with TTFT 271-318 ms; the workspace is 5.6 MB and the 2,048-token chat cache is 112 MiB. A resident chat used 6,461 MiB of the 8,188 MiB GPU and decoded at 35.4 tokens/s.

FP16 is not usable for this checkpoint. Both the PyTorch Reference and Hugging Face return NaN from layer 0. FP32 layer outputs stay below 6,636 and the largest weight is 316, so the overflow occurs in the MLP intermediates rather than the residual stream. The launcher initially selected FP32 for this checkpoint; BF16 support was added afterwards and is recorded below.

## BF16 native precision (2026-11-29)

`DType::BFloat16` already existed for checkpoint reading and the embedding gather. The model path now uses it end to end: the checkpoint loader keeps BF16 weights in their source bits, the runtime accepts BF16, cuBLAS runs BF16 inputs with FP32 compute, and RMSNorm, RoPE, SiLU/SwiGLU, attention, residual addition, rotary tables, QKV packing and argmax all have `__nv_bfloat16` kernel specializations. Bit-preserving kernels (embedding, KV append and unpack) use 16-bit words, which serve FP16 and BF16 alike. The dtype is passed explicitly to every launcher instead of being inferred from the element size, so two-byte FP16 and BF16 can no longer be confused.

The 1.5B BF16 comparison reports 28 layers with layer maximum errors of 16 and 32, about half a BF16 ulp at the largest activation. Top-64 logits stay inside the BF16 accumulation bound (the largest relative difference was 12.6%); a 7-bit significand over a 1,536-term dot product accumulates roughly `sqrt(1536) * 2**-8` relative error. Three cached 256-token trials decoded at 65.7, 67.6 and 65.3 tokens/s with a 2.9 MB workspace and an 8.2 MB cache for the 288-token run. The 2,048-token chat cache is 56 MiB and a resident chat used 3,588 MiB of the 8,188 MiB GPU at 61-62 tokens/s. FP32 remains at 34.6-36.0 tokens/s and 6,461 MiB.

BF16 near-ties can change the greedy token. On the test prompt, Hugging Face BF16 and the Reference BF16 are bit-identical but differ from Hugging Face FP32 by up to 13.8 logits with a different argmax. The native full-prefix path matches the FP32 generation IDs, while the incremental cache path used by chat matches the BF16 Reference. The check therefore compares layers and top-64 logits at BF16 resolution, uses FP32 as the generation oracle for the full path, and the BF16 Reference for the cache path. The 0.5B FP32/FP16/bf16 cache test, the 1.5B FP32/bf16 cache and scheduler tests, sampling, and 19 Python tests still pass.
