# Phase 9 SDK and Service Specification

Expose the single native scheduler through pybind11. Each request can select greedy or seeded temperature sampling with optional top-k and top-p filters and explicit stop token IDs. Sampling state belongs to the request. The native step keeps the GPU Argmax path for greedy requests and reads logits only for requests that sample.

The Python SDK formats prompts, runs one native scheduler, routes token events and releases a request on completion or cancellation. FastAPI exposes health, models, completion, chat completion and metrics endpoints. The server defaults to localhost and supports a non-streaming response or SSE. One worker owns the model and GPU state. Support one plain-text prompt or one text-only chat history per request and one completion.

## Acceptance

- Test greedy ties and the deterministic, filtered sampling paths.
- Test extension build and multi-request SDK dispatch, terminal events, cancellation and errors.
- Exercise both completion endpoints with a real OpenAI SDK client in streaming and non-streaming modes, using a target CUDA session.
- Report compatibility and dependency limits.
