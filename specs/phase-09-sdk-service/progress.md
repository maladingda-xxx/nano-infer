# Phase 9 Progress

The native scheduler accepts request-local random seeds, greedy or temperature sampling, top-k, top-p and explicit stop token IDs. The default path selects tokens on the GPU. The sampled path uses CPU logits for supported filters. Sampler state and cache length commit together after a successful batch step.

The optional extension and FastAPI source are implemented. C++ sampling tests pass in both builds. Python routing and text framing tests use a stand-in backend and deterministic dispatcher and pass for completion, cancellation, request isolation and partial UTF-8 handling. The real local tokenizer produced the same chat prompt IDs as the Reference.

The extension configuration stopped at missing Python development headers. The local environment also lacks the pybind11 package, FastAPI, Uvicorn and the OpenAI SDK. The server command stopped at the Uvicorn import. There is no live HTTP or CUDA service result. See the [service runbook](../../docs/development/service.md) for the dependency and verification commands.

## Local CPU Chat

`./chat.sh` ran with the existing Qwen2.5-0.5B-Instruct checkpoint on E: and the AIInfra Python environment. The two turns below returned `收到` and `蓝莓`. A 3,264-token input was rejected with a context-limit message. After `/reset`, the model answered that it could not determine the code name. `/exit` returned exit code 0. The three replies, startup and remaining input took 15.68 seconds in this single CPU run.

```bash
printf '%s\n' \
  '请记住我的代号是蓝莓。只回答收到。' \
  '我的代号是什么？只回答代号。' \
  '/reset' \
  '我的代号是什么？如果我没告诉你，回答不知道。' \
  '/exit' | ./chat.sh
```

A separate smoke test invoked the launcher from outside the repository with socket creation and connection denied to the child process. Both turns succeeded and end of input exited cleanly. A pseudo-terminal test sent `SIGINT` during generation and verified that the next prompt could still recall the first turn. Missing checkpoint and Python paths and a zero generation limit produced errors. `bash -n chat.sh` and `git diff --check` passed. With the local reference environment, `python -B -m unittest discover -s tests/reference -p 'test_*.py' -v` passed 12 tests. The real-checkpoint `check_qwen.py` comparison passed, with 27 tensors per prompt at zero maximum absolute difference and exact agreement on eight greedy tokens per prompt.
