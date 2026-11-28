# Phase 4 Progress

The C++ checkpoint reader and the single-stream native forward and greedy entry points are implemented. Target GPU execution remains pending.

| ID | Status | Evidence |
| --- | --- | --- |
| A1 | Pass | Both architectures build. `inspect_checkpoint` validated the real directory and reported hidden width 896, 24 layers, 14 query heads, 2 KV heads, head width 64, 151,936 vocabulary entries and 290 weight tensors. `check_native_checkpoint.py` compared samples bit-for-bit for FP32 and FP16 from the real file and a mixed-dtype fixture. It rejected truncation, overlapping ranges, duplicate keys, mismatched shapes and an unequal explicit LM head. |
| A2–A4 | Target GPU pending | The SM 89 and strict SM 86 builds produce `qwen_native`. The valid native request and tokenizer client reached CUDA initialization and stopped there. An invalid token was rejected earlier, on the host. Native layer/logit checks, native token generation, sanitizer and runtime metrics require a CUDA-accessible session. |

The reader follows the [Safetensors format](https://github.com/safetensors/safetensors#format). It reads source tensors in chunks for dtype conversion, stages at most one converted tensor at a time and uses exact byte equality for an explicit tied head. It accepts one checkpoint file and the Qwen2 configuration subset used by this project. The largest CPU staging allocation is usually the converted embedding table.

On the GPU path, a row-major cuBLAS projection reuses the embedding for LM logits. QKV projection results stay in FP32 until adding each bias, then K/Q use split-half RoPE in head-major layout. Each layer uses the same activation workspace and two materialized attention scratch arrays. The uncached greedy path reserves workspace for the requested generation, recomputes the prefix each step and transfers one selected token to the host.
