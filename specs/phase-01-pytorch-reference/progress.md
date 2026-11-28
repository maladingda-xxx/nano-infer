# Phase 1 Development Progress

Status: complete, verified 2026-11-28. All acceptance criteria A1-A4 have current evidence.

## Environment

| Item | Actual result |
| --- | --- |
| WSL distribution | `AIInfra`; `ext4.vhdx` at `E:\AIInfra\wsl\AIInfra`; swap at `E:\AIInfra\wsl\swap.vhdx` |
| Project filesystem | ext4 on `/dev/sdd`, the AIInfra virtual disk backed by E: |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, driver 592.82, 8188 MiB, compute capability 8.9 |
| Python | `$HOME/ai_infra/.venv/bin/python`, Python 3.12.3 |
| PyTorch | 2.14.1+cu126, `torch.version.cuda == 12.6`, `torch.cuda.is_available() == True` |
| Reference packages | transformers 4.52.4, safetensors 0.5.3, huggingface_hub 0.32.6, tokenizers 0.21.4, numpy 2.5.5 |
| Dependency location | `.cache/reference/dependencies` on the E:-backed ext4, 211 MiB |
| Checkpoint | `Qwen/Qwen2.5-0.5B-Instruct`, revision `eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2` |
| Weights | `/mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct/model.safetensors`, 988,097,824 bytes |
| Weight hash | SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`, matches the published value |
| Storage policy | Dependencies, caches and test products stay under the project `.cache` on the E:-backed ext4; weights stay directly on E: through `/mnt/e`; project artifacts do not use C: or D: |

`snapshot_download` initially fetched the small files and timed out on `merges.txt`. The remaining files were fetched with `curl --retry` and `--continue-at -` into the same target directory; the final model hash matches. `hf-mirror.com` redirected to `huggingface.co` in this environment, so the direct endpoint was used.

## Acceptance

| ID | Result | Evidence |
| --- | --- | --- |
| A1 | pass | WSL storage paths and GPU visibility were measured in the terminal used for acceptance: ext4.vhdx and swap on E:, RTX 4060 with 8188 MiB and compute capability 8.9 |
| A2 | pass | Full CPU suite: 7 tests, 0 failures, 2.044 s |
| A3 | pass | FP32 parity against Transformers eager attention: 27 tensors per prompt, `max_abs_error=0`, 8 greedy tokens matched exactly for both prompts |
| A4 | pass | CUDA FP16 CLI runs inside an isolated network namespace: readable Chinese and English continuations, metrics recorded below |

## Verification commands and results

### CPU suite

```bash
PYTHONPATH="$reference_cache/dependencies" \
  "$HOME/ai_infra/.venv/bin/python" -B -m unittest discover -s tests/reference -p 'test_*.py' -v
```

Result: `Ran 7 tests in 2.044s`, `OK`. The suite covers configuration validation, RMSNorm/RoPE/SwiGLU/attention math, GQA head mapping and causal isolation, tied logits, greedy generation and EOS/context limits, Safetensors round-trip, missing/unexpected tensor errors and tied-embedding validation.

### FP32 parity

```bash
HF_HUB_OFFLINE=1 NANOINFER_QWEN_MODEL=/mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct \
PYTHONPATH="$reference_cache/dependencies" \
  "$HOME/ai_infra/.venv/bin/python" -B -m unittest discover -s tests/reference -p check_qwen.py -v
```

Result: `Ran 1 test in 11.797s`, `OK`.

```text
prompt=0 compared_tensors=27 max_abs_error=0 greedy_tokens=8
prompt=1 compared_tensors=27 max_abs_error=0 greedy_tokens=8
```

The comparison used the same token IDs, the official single-file checkpoint and Transformers eager attention. It covered the embedding output, all 24 decoder blocks, the final normalization and the logits with `rtol=1e-4` and `atol=1e-4`. Greedy token sequences matched exactly for the Chinese and English prompts.

A 64-token greedy run on the Chinese prompt also matched Transformers exactly: 14 tokens, `GPU是一种专用的计算设备，用于执行复杂的计算任务。`

### CUDA FP16 offline acceptance

Each prompt ran in a new user and network namespace (`unshare -Urn`) with only loopback present and no DNS, with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` also set. The CLI loaded the local tokenizer and checkpoint only.

| Prompt | Input tokens | Output tokens | First token ms | Decode tokens/s | Peak allocated VRAM |
| --- | --- | --- | --- | --- | --- |
| Chinese | 26 | 15 | 261.23 | 51.62 | 959.6 MiB |
| English | 29 | 31 | 245.92 | 57.10 | 960.3 MiB |

Continuations:

```text
GPU是一种专用的中央处理单元，用于执行复杂的计算任务。
```

```text
A GPU (Graphics Processing Unit) is a specialized computer component that is designed to perform complex mathematical calculations and graphics processing tasks more efficiently than a CPU.
```

Both runs stopped at EOS before the 64-token limit. Additional unisolated samples gave Chinese 321.65 ms / 52.21 tokens/s and English 265.68 ms / 45.45 tokens/s; the first Chinese sample was 503.95 ms / 37.45 tokens/s, consistent with a cold process. These are single-process samples; later phases will add warm-up and repeated measurements.

A short CPU FP32 run and a CUDA FP32 run used the same isolated offline setup with an 8-token limit:

| Mode | Input tokens | Output tokens | First token ms | Decode tokens/s | Peak allocated VRAM |
| --- | --- | --- | --- | --- | --- |
| CPU FP32 | 25 | 8 | 115.80 | 11.14 | n/a |
| CUDA FP32 | 25 | 8 | 248.12 | 56.27 | 1895.5 MiB |

Both returned the same truncated continuation (`GPU是一种专用的中央处理单元，`). The CUDA FP32 peak reflects the larger FP32 weight copy.

### Phase 0 regression

`ctest --test-dir build --output-on-failure` passed all 3 tests (`cuda_check`, `hello_cuda`, `vector_add`) on the same GPU. `./build/vector_add --benchmark` measured 246.9 GB/s for 4,194,304 FP32 elements.

## Implementation

The reference code was already present and did not need changes for this verification pass:

- `nano_infer/reference/config.py`: validates the Qwen2 configuration and supported architecture flags.
- `nano_infer/reference/model.py`: RMSNorm, RoPE, GQA with causal masking, SwiGLU, decoder blocks, tied logits and greedy generation.
- `nano_infer/reference/checkpoint.py`: meta-model validation, Safetensors name/shape/dtype checks, tied `lm_head` check and EOS handling.
- `nano_infer/reference/tokenizer.py`: local tokenizer and chat template.
- `nano_infer/reference/__main__.py`: CPU/CUDA, FP32/FP16 CLI, benchmark metrics and error handling.
- `tests/reference/`: configuration, model, checkpoint and official-model parity tests.

## Earlier session baseline

The first attempt ran in a restricted session without GPU access and without DNS. Dependency installation, checkpoint download, parity and GPU acceptance could not run. This pass resolved those environment blockers; no reference code changes were required.

## Remaining issues

- The reference recomputes the full prefix on every generated token and materializes O(T^2) attention scores. KV cache and paged attention are later-phase work.
- Timing samples are single-process and include cold-start variance. Phase 5 and Phase 8 will add warm-up and repeated measurements.
- FP16 greedy can diverge from FP32 because the final vocabulary projection uses FP16 logits. The Phase 1 correctness oracle is the FP32 comparison; a later phase can compute last-position logits in FP32 if exact FP32-equivalent greedy is required.
- An optional Hugging Face FP16 GPU comparison was blocked by Triton's gcc JIT requiring `Python.h`, which is absent from this environment. It is not part of A1-A4.
- Compute Sanitizer memcheck remains blocked by the WDDM/Windows debugger interface recorded in Phase 0; Phase 3 must cover CUDA memory checking.
- The project is not a Git repository, so these changes are not version-controlled.
- The model directory contains a small `huggingface_hub` metadata cache under `.cache`; the seven pinned files are the model artifacts.

## Next step

Write the Phase 2 specification, plan and tasks for CUDA infrastructure: device, tensor, dtype, shape, allocator, stream, event timer and error checking.
