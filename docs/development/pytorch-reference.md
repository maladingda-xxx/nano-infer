# Phase 1 PyTorch Reference

The reference implements unpadded Qwen2 causal inference and greedy generation in PyTorch. Transformers provides tokenization and the parity oracle. See the [acceptance status](../../specs/phase-01-pytorch-reference/progress.md) for results from the development session.

## Offline terminal chat

Once the Python environment and local model are available, run `./chat.sh` from the project root. The launcher uses `$HOME/ai_infra/.venv/bin/python` or the project `.venv/bin/python`, and prefers `/mnt/e/NanoInfer/models/Qwen2.5-1.5B-Instruct` when present, falling back to `/mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct`. The native backend selects BF16 for the 1.5B checkpoint and FP16 for the 0.5B one unless `--dtype` overrides it. It enables offline mode and places cache and temporary files under `.cache/reference`.

Enter a message and press Enter. The session loads the FP32 Reference weights once and includes the conversation history in each prompt. Use `/reset` to clear the history, `/exit` to quit, or Ctrl+C during generation to cancel the current turn. History lives in memory for that session.

Use `--model-dir` or `NANOINFER_QWEN_MODEL` to select a different local checkpoint, and set `NANOINFER_PYTHON` to an absolute executable path to select another Python environment. The CPU Reference always uses FP32; `--dtype` only affects the native backend. `--max-new-tokens` defaults to 64. The formatted conversation and reserved reply must together fit within 1,024 tokens or the checkpoint's smaller context limit. For a long conversation, use `/reset` to start a new one.

## Storage and WSL prerequisites

Use a network-enabled terminal in the `AIInfra` WSL distribution for setup. Its virtual disk is at `E:\AIInfra\wsl\AIInfra\ext4.vhdx` and swap is configured at `E:\AIInfra\wsl\swap.vhdx`. Check the registered location in Windows PowerShell if the distribution has moved. Run `nvidia-smi` in WSL to verify the device, driver and memory before GPU acceptance.

```powershell
Get-ChildItem HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss |
  Where-Object { $_.GetValue('DistributionName') -eq 'AIInfra' } |
  ForEach-Object { $_.GetValue('BasePath') }
```

Keep the Python environment and cache on the Linux filesystem of that distribution, and keep the model directly on E: through `/mnt/e`. This gives Python normal Linux file semantics and makes the model shared between CPU and CUDA runs. Use the project root for the following commands.

```bash
cd ~/Projects/nano-infer
findmnt -T .
findmnt -T /mnt/e
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv

reference_cache="$PWD/.cache/reference"
export TMPDIR="$reference_cache/tmp"
export PIP_CACHE_DIR="$reference_cache/pip"
export XDG_CACHE_HOME="$reference_cache/xdg"
export HF_HOME="$reference_cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export HF_HUB_DISABLE_XET=1
export NANOINFER_QWEN_MODEL=/mnt/e/NanoInfer/models/Qwen2.5-1.5B-Instruct
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$HF_HOME"
```

The `AIInfra` virtual environment already provides PyTorch. Install the other reference packages in a project-local directory and put that directory on `PYTHONPATH` for this terminal. This keeps changes to dependencies inside the project. For a fresh WSL environment, the same commands can create a project-local virtual environment with the [PyTorch CUDA 12.8 wheel](https://pytorch.org/get-started/previous-versions/).

```bash
reference_python="$HOME/ai_infra/.venv/bin/python"
if [ ! -x "$reference_python" ]; then
  python3 -m venv .venv
  reference_python="$PWD/.venv/bin/python"
  "$reference_python" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
fi
"$reference_python" -m pip install --target "$reference_cache/dependencies" -r requirements/reference.txt
export PYTHONPATH="$reference_cache/dependencies${PYTHONPATH:+:$PYTHONPATH}"
"$reference_python" -m pip check
```

The same Python interpreter can execute the CPU tests and the CUDA run. Record its actual package versions and GPU visibility.

```bash
"$reference_python" -m pip list --format=freeze > "$reference_cache/installed-packages.txt"
"$reference_python" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
"$reference_python" -m unittest discover -s tests/reference -p 'test_*.py' -v
```

## Download one pinned checkpoint

The pinned snapshot includes the model, generation configuration and tokenizer. Use `local_dir` to share one copy of these files between NanoInfer and Transformers. The weight hash below is published with the [official pinned weight file](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2/model.safetensors).

```bash
"$reference_python" - <<'PY'
import os

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen2.5-0.5B-Instruct",
    revision="eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2",
    local_dir=os.environ["NANOINFER_QWEN_MODEL"],
    allow_patterns=[
        "config.json", "generation_config.json", "merges.txt", "model.safetensors",
        "tokenizer.json", "tokenizer_config.json", "vocab.json",
    ],
)
PY
(cd "$NANOINFER_QWEN_MODEL" && sha256sum --check <<'SHA256'
fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe  model.safetensors
SHA256
)
```

If `snapshot_download` times out, fetch the remaining pinned files directly with `curl --retry` and `--continue-at -` into `$NANOINFER_QWEN_MODEL`, then rerun the SHA-256 check. In some networks `hf-mirror.com` redirects to `huggingface.co`, so it is not always an independent source.

### Qwen2.5-1.5B-Instruct

The chat launcher prefers this checkpoint when it is present. It is a single `model.safetensors` of 3,087,467,144 bytes with SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`. ModelScope and hf-mirror both serve the file set shown above, including `tokenizer.json`, `vocab.json` and `merges.txt`.

The 1.5B checkpoint runs in BF16 by default. Its MLP intermediates exceed the FP16 range, and both the PyTorch Reference and Hugging Face return NaN in FP16 even though the FP32 residual stream stays below 6,636. BF16 keeps the FP32 exponent range and matches the checkpoint's native precision, so `./chat.sh` selects it automatically when `hidden_size` exceeds 1024. `--dtype fp32` remains a slower fallback; `--dtype fp16` is only valid for the 0.5B checkpoint.

## Precision parity and GPU acceptance

Run the parity test on CPU with the same token IDs and eager attention in Transformers. It compares embeddings, every block, final normalization, all logits and greedy continuation IDs on fixed Chinese and English prompts. Models load sequentially to stay within the WSL memory budget.

The 0.5B checkpoint passes both FP32 and FP16. The 1.5B checkpoint passes FP32 parity (maximum logit difference 8.68e-5 against Hugging Face with identical argmax). Its BF16 Reference matches Hugging Face BF16 bit-for-bit; the native BF16 layer outputs stay within about half a BF16 ulp and its top-64 logits remain inside the BF16 accumulation bound. Its FP16 stage is not applicable because both implementations return NaN.

```bash
export HF_HUB_OFFLINE=1
"$reference_python" -m unittest discover -s tests/reference -p check_qwen.py -v
```

Run the following with networking unavailable for the offline acceptance. Each invocation writes one continuation to stdout and its JSON metrics to a file on E:. The first-token timer starts after loading and tokenization. Decode speed excludes the first token. The token count includes any generated EOS. Peak allocated VRAM includes resident weights and PyTorch tensors. Each invocation is one sample of the full-prefix reference, whose attention scores grow quadratically with context length.

```bash
"$reference_python" -m nano_infer.reference \
  --model-dir "$NANOINFER_QWEN_MODEL" --device cuda --dtype float16 \
  --prompt '用两句话解释什么是 GPU。' --max-new-tokens 64 --benchmark \
  2> "$reference_cache/zh-fp16.json"

"$reference_python" -m nano_infer.reference \
  --model-dir "$NANOINFER_QWEN_MODEL" --device cuda --dtype float16 \
  --prompt 'Explain what a GPU does in two sentences.' --max-new-tokens 64 --benchmark \
  2> "$reference_cache/en-fp16.json"
```

For a CPU smoke run, use `--device cpu --dtype float32`. This exercises the application path while the GPU acceptance uses CUDA FP16.
