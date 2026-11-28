# Phase 1 Technical Plan

## Model and generation

Build the synthetic model and official Qwen2 model from the same configuration and modules. This gives the CPU tests a small version of the path used in real inference. The decoder uses pre-normalization and residual additions around causal grouped-query attention and a SwiGLU feed-forward network. Calculate RMSNorm's mean square, RoPE frequencies and the softmax normalization in FP32 to preserve stability in FP16 inference. Use tied embeddings by calling the output projection with the input embedding tensor, so both operations share storage.

Use explicit PyTorch tensor operations so individual steps remain inspectable and intermediate tensors can be compared with a reference implementation. Fused SDPA would be a viable optimized attention implementation once correctness is established. Full-prefix attention materializes scores proportional to sequence length squared, and generation recomputes the prefix each step. The CLI projects only the last position to vocabulary logits during generation, and acceptance uses short prompts.

## Checkpoint and validation

Use a `meta` model to validate shapes and assign the Safetensors tensors after moving them directly to the requested device and dtype. This avoids allocating random model-size weights before loading and uses one file on disk for FP32 and FP16. Phase 1 supports the official single-file checkpoint. Fast tokenizer and chat template come from Transformers with local files only and remote code disabled. Use Transformers eager attention as the FP32 oracle and compare the same token IDs from the same checkpoint. Validate greedy generation separately from logits and layer outputs.

## Reproducibility

Use pinned PyTorch, Transformers, Safetensors and Hub versions and pin the model revision in the runbook. Synchronize the GPU around measurement boundaries. First-token timing covers generation after tokenization and model load and includes the first prefix forward pass. Subsequent speed excludes the first token. Report peak PyTorch allocated GPU memory after resetting peak counters with model weights already resident.

Architecture and tensor mapping references include the [official Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json) and the [Apache-2.0 Transformers Qwen2 implementation](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/models/qwen2/modeling_qwen2.py). NanoInfer implements its own reference path using PyTorch primitives. The checkpoint and tokenizer remain external assets.
