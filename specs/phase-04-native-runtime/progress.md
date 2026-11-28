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
