# Phase 9 Plan

1. Keep sampling algorithms independent of CUDA for host tests. Add per-request sampling and stop tokens to the existing scheduler.
2. Build an optional pybind11 module around one runtime and scheduler. Return bounded token events and expose request cancellation and counters.
3. Serialize native work in an SDK worker. Route completion events and decode streamable text with the local tokenizer. Wire the FastAPI routes and validate request options.
4. Build and test on a target session with the optional development dependencies and local model.
5. Wrap the existing Reference entry points in an offline launcher and add a persistent terminal session with a bounded context. Keep prompt and response history in the terminal session so another interface can call the same inference code. Verify the CLI independently of the native HTTP service.
