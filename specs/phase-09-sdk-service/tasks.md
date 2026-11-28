# Phase 9 Tasks

- [x] Specify the native sampling and HTTP compatibility surface.
- [x] Implement sampling and per-request stop IDs.
- [x] Implement optional Python bindings, SDK and HTTP service.
- [ ] Verify the extension and OpenAI client against the target GPU.
- [x] Add the offline CPU chat launcher and interactive session.
- [x] Verify terminal chat with the local checkpoint, error handling, and existing Reference tests.
- [x] Recover the terminal session after malformed input and tokenizer input errors.
- [x] Add a resident native GPU chat process with prefix-reusing KV cache and a Python client.
- [x] Default `./chat.sh` to the native GPU engine, auto-build it, and verify multi-turn chat, reset, sampling and `--cpu` fallback.
