# Phase 9 SDK and Service Specification

Expose the single native scheduler through pybind11. Each request can select greedy or seeded temperature sampling with optional top-k and top-p filters and explicit stop token IDs. Sampling state belongs to the request. The native step keeps the GPU Argmax path for greedy requests and reads logits only for requests that sample.

The Python SDK formats prompts, runs one native scheduler, routes token events and releases a request on completion or cancellation. FastAPI exposes health, models, completion, chat completion and metrics endpoints. The server defaults to localhost and supports a non-streaming response or SSE. One worker owns the model and GPU state. Support one plain-text prompt or one text-only chat history per request and one completion.

## Local CPU Chat

Provide an offline `./chat.sh` entry point for the existing WSL environment and local checkpoint. Load the FP32 Reference model and tokenizer once per process and accept consecutive text turns in the terminal. Apply the checkpoint's chat template to the conversation. `/reset` clears the session and `/exit` closes it. An interrupted or rejected generation preserves the last completed conversation. Bound each generation's input and output together to 1,024 tokens or the model's smaller context limit to limit the Reference attention cost.

Reject malformed UTF-8 terminal input and surface tokenizer input errors as per-turn diagnostics. A subsequent valid message must work in the same session, including after `/reset`.

## Native GPU Chat

Provide a one-command `./chat.sh` path that runs a resident native process with a contiguous KV cache. The launcher prefers Qwen2.5-1.5B-Instruct and selects BF16 for it because its MLP intermediates exceed the FP16 range while BF16 keeps the FP32 exponent range; the 0.5B fallback uses FP16, and FP32 remains available as a fallback. Precision is selected from the checkpoint width unless explicitly overridden. The process loads the checkpoint once, accepts full tokenized conversations, reuses the longest cached prefix, re-prefills when the conversation diverges or after `/reset`, and stops on the checkpoint EOS IDs. Python applies the local chat template and detokenizes the per-token events. A missing `qwen_chat` binary is built on first use with the detected GPU architecture. `--cpu` keeps the CPU Reference path. Context capacity, precision, sampling, generation limit and per-turn cache metrics are configurable.

## Acceptance

- Test greedy ties and the deterministic, filtered sampling paths.
- Test extension build and multi-request SDK dispatch, terminal events, cancellation and errors.
- Exercise both completion endpoints with a real OpenAI SDK client in streaming and non-streaming modes, using a target CUDA session.
- Report compatibility and dependency limits.
- Run the launcher against the real local checkpoint and verify a context-dependent follow-up, reset, and clean exit. Verify an invalid local path and an over-limit message produce actionable errors. Reuse the existing Python environment and keep runtime files on the project filesystem.
- Send a malformed UTF-8 line followed by a valid UTF-8 line through the launcher after `/reset`. Check for an input diagnostic, a reply to the valid line, and a clean exit.
- Run `./chat.sh` for a multi-turn GPU conversation. Confirm the second turn reuses cached tokens, `/reset` clears the cache and history, malformed input recovers, `/exit` is clean, and `--cpu` still runs the Reference. Check greedy and filtered sampling options.
- Run the default Qwen2.5-1.5B checkpoint and confirm automatic BF16 selection, BF16 layer/top-64/cached checks against the Reference and Hugging Face, and that the 0.5B checkpoint still selects FP16.
