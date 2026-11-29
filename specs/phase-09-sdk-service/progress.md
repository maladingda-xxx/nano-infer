# Phase 9 Progress

The native scheduler accepts request-local random seeds, greedy or temperature sampling, top-k, top-p and explicit stop token IDs. The default path selects tokens on the GPU. The sampled path uses CPU logits for supported filters. Sampler state and cache length commit together after a successful batch step.

The optional extension and FastAPI source are implemented. C++ sampling tests pass in both builds. Python routing and text framing tests use a stand-in backend and deterministic dispatcher and pass for completion, cancellation, request isolation and partial UTF-8 handling. The real local tokenizer produced the same chat prompt IDs as the Reference.

The extension configuration stopped at missing Python development headers. The local environment also lacks the pybind11 package, FastAPI, Uvicorn and the OpenAI SDK. The server command stopped at the Uvicorn import. There is no live HTTP service result. The native GPU chat CLI is implemented and verified below. See the [service runbook](../../docs/development/service.md) for the dependency and verification commands.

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

The tokenizer crash was reproduced by writing a trailing, incomplete UTF-8 byte `0xe4` after a Chinese prompt sent after `/reset`. The original launcher raised `TypeError: TextEncodeInput` and exited with code 1. The same visible prompt encoded as valid UTF-8 tokenized and generated normally. The repaired launcher rejects the malformed line, accepts subsequent UTF-8 messages and exits with code 0. A second run supplied an inherited `PYTHONIOENCODING=ascii:strict` and verified the launcher still recovered and recalled a code name across two valid turns. The reference unit suite passed 14 tests, including malformed input and simulated tokenizer input errors.

## Native GPU Chat

`./chat.sh` now discovers or builds `qwen_chat` and defaults to the native FP16 engine with a 2,048-token contiguous KV cache. A two-turn session recalled a code name and reused 33 cached tokens on the second turn, reducing TTFT from 0.24 s to 0.05 s. `/reset` cleared the native cache and the following turn did not recall the code name. A malformed UTF-8 line was rejected without committing the turn and the next valid line produced a reply. Filtered sampling with temperature, top-k, top-p and a fixed seed worked, and `--cpu` still ran the Reference. A 128-token greedy reply in the native chat protocol decoded at 113 tokens/s after a 0.38 s first token.

The Python suite passed 16 tests. The new tests cover the reset and close callbacks and the JSON protocol through a stand-in native process, including the context-limit diagnostic. The optional pybind11 extension and the live HTTP/OpenAI client checks remain blocked by the missing Python development headers and service packages.

The native chat now prefers Qwen2.5-1.5B-Instruct and selects BF16 for it with `--dtype auto`. Two turns recalled the name 小明; the second reused 53 cached tokens and reduced TTFT from 0.42 s to 0.02 s at 61-62 tokens/s. `/reset` cleared the cache and the following turn did not recall the name. The resident process used 3,588 MiB of the 8,188 MiB GPU with a 56 MiB cache. Filtered sampling also ran in BF16. The 0.5B checkpoint still selects FP16 with `--model-dir`, and the 0.5B regression check still passes. The default-model and dtype-selection tests bring the Python suite to 19 tests.

### Terminal erase mode (2026-11-28)

Repeated malformed-input diagnostics during Chinese chat were traced to the WSL pseudoterminal starting with `iutf8` off. Backspace then erased one byte of a multi-byte character and left an incomplete UTF-8 sequence, which `input()` returned as surrogate code points. A pty pair reproduced the difference exactly: with `-iutf8`, typing `中文` and pressing Backspace once yielded `'中\udce6\udc96'`; with `iutf8` it yielded `'中'`. `chat.sh` now enables `iutf8` on an interactive stdin before `exec`. In a prompt-synchronized pty run the same keystrokes produced a valid line and a reply, while clearing `iutf8` after startup with the same harness reproduced the rejection without committing the turn. Piped stdin skips the terminal change and still exits cleanly.
