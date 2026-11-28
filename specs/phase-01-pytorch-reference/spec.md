# Phase 1 Specification

Build a PyTorch correctness reference for NanoInfer and run `Qwen/Qwen2.5-0.5B-Instruct` offline on the target RTX 4060 Laptop GPU. Store the Python environment, weights, caches, temporary files and test artifacts on Windows E:, including any files written inside an E:-backed WSL filesystem.

## Behavior

- Provide a seeded two-layer synthetic Qwen2-style model for CPU FP32 tests. Exercise RMSNorm, RoPE, grouped-query attention with a causal mask, SwiGLU, residual blocks and greedy generation with small, independently checkable inputs.
- Read dimensions and architecture flags from the local `config.json`. Load the matching named tensors from the official single-file Safetensors checkpoint, including Q/K/V projection biases. Share the embedding matrix with the output projection. Report missing, unexpected or incompatible weights as errors.
- Expose `python -m nano_infer.reference` for a single unpadded prompt. Use the local Qwen tokenizer and chat template, stop at any configured EOS token or the requested limit, and print the continuation. Support CPU FP32, CUDA FP32 and CUDA FP16. A requested CUDA run fails clearly when CUDA is unavailable.

## Acceptance

| ID | Pass condition |
| --- | --- |
| A1 | Confirm E: storage paths for the environment, artifacts and active WSL backing disk and swap. Verify actual GPU visibility in the terminal used for hardware acceptance. |
| A2 | All CPU tests pass, covering operator math, causal isolation, batch/head mapping, seeded end-to-end generation, context and EOS limits, and Safetensors loading and error paths. |
| A3 | With one pinned official Qwen checkpoint, compare embeddings, every decoder block, final normalization and logits against Hugging Face Transformers in FP32, using `rtol=1e-4` and `atol=1e-4`. Greedy token sequences match exactly on fixed Chinese and English prompts. |
| A4 | Run the local CLI with network access unavailable and confirm nonempty, readable continuations for Chinese and English prompts with CUDA FP16. Record the model revision, environment, input/output token counts, first-token latency, subsequent generation speed and peak allocated VRAM. |

Phase 1 covers untuned, single-request greedy generation. KV caching, batching variable-length prompts, quantization and native CUDA runtime are later-phase work.
