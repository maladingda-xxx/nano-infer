# Phase 9 Progress

The native scheduler accepts request-local random seeds, greedy or temperature sampling, top-k, top-p and explicit stop token IDs. The default path selects tokens on the GPU. The sampled path uses CPU logits for supported filters. Sampler state and cache length commit together after a successful batch step.

The optional extension and FastAPI source are implemented. C++ sampling tests pass in both builds. Python routing and text framing tests use a stand-in backend and deterministic dispatcher and pass for completion, cancellation, request isolation and partial UTF-8 handling. The real local tokenizer produced the same chat prompt IDs as the Reference.

The extension configuration stopped at missing Python development headers. The local environment also lacks the pybind11 package, FastAPI, Uvicorn and the OpenAI SDK. The server command stopped at the Uvicorn import. There is no live HTTP or CUDA service result. See the [service runbook](../../docs/development/service.md) for the dependency and verification commands.
