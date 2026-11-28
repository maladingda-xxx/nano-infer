# Reproducing NanoInfer Benchmarks

Use the existing local Qwen checkpoint. The comparison runner records its SHA-256 checksum, the exact prompt IDs, precision, output length and software revisions. It emits JSON Lines with each trial, summaries and greedy token agreement. Models run greedily with EOS ignored to keep the output length fixed.

```bash
mkdir -p build-phase03/{python-tmp,acceptance}
export TMPDIR="$PWD/build-phase03/python-tmp"
export PYTHONPATH="$PWD:$PWD/.cache/reference/dependencies"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="$HOME/ai_infra/.venv/bin/python"
model=/mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct
set -o pipefail

"$py" -B benchmarks/compare_qwen.py --model-dir "$model" --device cpu --dtype fp32 \
  --tokens 8 --warmup 1 --trials 3 | tee build-phase03/acceptance/comparison-cpu.jsonl
"$py" -B benchmarks/compare_qwen.py --model-dir "$model" --device cuda --dtype fp16 \
  --binary build-phase03/qwen_native --tokens 64 --warmup 2 --trials 7 \
  | tee build-phase03/acceptance/comparison-cuda.jsonl
```

The PyTorch Reference and Transformers Eager retain their model across trials and recompute the full prefix. Native commands run in new processes. They exclude checkpoint loading and cache/workspace reservation from TTFT and TPOT. Read each result's `scope` and warm-up count before comparing. `torch_peak_allocated_bytes` refers to PyTorch's allocator. Native cache and workspace counters measure explicit reservations and exclude other device allocations.

Build metadata, scheduler trials and profiler commands are in the [native runbook](native-runtime.md). Use the [GEMM runbook](../cuda/phase-03-gemm.md) for same-buffer CUDA/cuBLAS timings and the per-operator runbooks for standalone verification. Target llama.cpp CUDA, PyTorch compile and vLLM comparisons need matching model artifacts and runnable target installations. Record those conditions with any external results.
