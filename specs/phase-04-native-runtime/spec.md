# Phase 4 Specification

Implement a C++17/CUDA Qwen2 runtime for the local single-file Qwen2.5-0.5B-Instruct checkpoint. Accept pretokenized IDs and generate greedily on one CUDA device. Tokenization and detokenization can use the existing Python tokenizer as a thin optional client. The forward path uses no Python or PyTorch.

Read Qwen2 dimensions and architecture flags from `config.json`, EOS IDs from generation or model configuration and tensor metadata from `model.safetensors`. Support little-endian F32, F16 and BF16 checkpoint tensors. Validate the header, byte ranges, tensor names and exact expected shapes before allocating runtime weights. Convert to FP32 or FP16 and upload one tensor at a time. Use the tied embedding weight for vocabulary projection. Accept an explicit LM head only when it equals the embedding weights.

Execute full-prefix inference with RMSNorm, Q/K/V projections and biases, split-half RoPE, causal GQA, attention projection, residual connections, SwiGLU MLP and final normalization. Use cuBLAS for dense projections and reuse CUDA workspace for a session. Expose logits for correctness tests and allow generation to project only the final token. KV cache is Phase 5 work.

## Acceptance

| ID | Required evidence |
| --- | --- |
| A1 | A local CPU command validates the official checkpoint and rejects malformed metadata. Verify loaded values and FP16/FP32 conversions against the existing Safetensors library. |
| A2 | Run native FP32 and FP16 on the target GPU and compare layer outputs and logits with the eager Reference on real checkpoint prompts. Use the existing mixed-model tolerances as the starting criterion. |
| A3 | Match eager greedy token IDs for both a Chinese and an English prompt and decode the continuations using the existing tokenizer. |
| A4 | Run native smoke tests under Compute Sanitizer and document memory use, warm allocations and timing for representative sequence lengths. |
