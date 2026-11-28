# Phase 9 SDK and Service Specification

Expose the single native scheduler through pybind11. Each request can select greedy or seeded temperature sampling with optional top-k and top-p filters and explicit stop token IDs. Sampling state belongs to the request. The native step keeps the GPU Argmax path for greedy requests and reads logits only for requests that sample.

The Python SDK formats prompts, runs one native scheduler, routes token events and releases a request on completion or cancellation. FastAPI exposes health, models, completion, chat completion and metrics endpoints. The server defaults to localhost and supports a non-streaming response or SSE. One worker owns the model and GPU state. Support one plain-text prompt or one text-only chat history per request and one completion.

## Local CPU Chat

Provide an offline `./chat.sh` entry point for the existing WSL environment and local checkpoint. Load the FP32 Reference model and tokenizer once per process and accept consecutive text turns in the terminal. Apply the checkpoint's chat template to the conversation. `/reset` clears the session and `/exit` closes it. An interrupted or rejected generation preserves the last completed conversation. Bound each generation's input and output together to 1,024 tokens or the model's smaller context limit to limit the Reference attention cost.

## Acceptance

- Test greedy ties and the deterministic, filtered sampling paths.
- Test extension build and multi-request SDK dispatch, terminal events, cancellation and errors.
- Exercise both completion endpoints with a real OpenAI SDK client in streaming and non-streaming modes, using a target CUDA session.
- Report compatibility and dependency limits.
- Run the launcher against the real local checkpoint and verify a context-dependent follow-up, reset, and clean exit. Verify an invalid local path and an over-limit message produce actionable errors. Reuse the existing Python environment and keep runtime files on the project filesystem.
