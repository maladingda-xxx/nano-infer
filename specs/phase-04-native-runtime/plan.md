# Phase 4 Plan

1. Implement a small owned checkpoint reader with bounded JSON parsing and checked shape, offsets, dtype and tied-head validation. Use the public Safetensors format description and no new package installation. Expose CPU inspection and conversion tests without allocating CUDA buffers.
2. Use a reusable cuBLAS context and the Phase 3 launchers for Qwen operations. Keep one workspace per session. Use contiguous head-major Q/K/V for GQA, and token-major activations for projections.
3. Exercise the native C++ entry point with token IDs. Use the current tokenizer for prompt formatting and final text, with a CPU reader test and a native GPU comparison against the eager Reference.
4. Save actual verification and timing logs on the E:-backed filesystem. Keep Phase 3 and Phase 4 GPU acceptance open until the target evidence is available.
