# Native Qwen2 Runtime

NanoInfer's native Qwen command reads a local single-file Safetensors checkpoint and consumes token IDs. It uses CUDA operators and cuBLAS for every decoder layer. The optional Python client only formats prompts with the local tokenizer and detokenizes generated IDs. The token-at-a-time path defaults to a contiguous KV cache. The scheduler uses a paged pool and batches projections and MLP across requests.

## Build and inspect

```bash
mkdir -p build-phase03/{nvcc-tmp,acceptance}
export TMPDIR="$PWD/build-phase03/nvcc-tmp"
cmake -S . -B build-phase03 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-phase03
model=/mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct
log="$PWD/build-phase03/acceptance"
export PYTHONPATH="$PWD:$PWD/.cache/reference/dependencies"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="$HOME/ai_infra/.venv/bin/python"

./build-phase03/inspect_checkpoint "$model"
"$py" -B tests/reference/check_native_checkpoint.py --reader build-phase03/inspect_checkpoint --model-dir "$model"
```

The inspection command runs without GPU access. The model remains in its existing location on E:. The checkpoint reader bounds and validates the offset table before reading weights, and native generation uploads one converted tensor at a time. The [Safetensors format specification](https://github.com/safetensors/safetensors#format) defines the source format.

## Run and verify on the target GPU

```bash
set -o pipefail
nvidia-smi -L
"$py" -B -m nano_infer.native --binary build-phase03/qwen_native --model-dir "$model" \
  --prompt "什么是 GPU？" --max-new-tokens 8 --benchmark
printf '%s\n' '1 4 7' | ./build-phase03/qwen_native generate-cached "$model" fp16 8

"$py" -B tests/reference/check_native_qwen.py --binary build-phase03/qwen_native \
  --model-dir "$model" --cache --long-run 2>&1 | tee "$log/native-qwen.log"
./build-phase03/kv_cache_test "$model" 2>&1 | tee "$log/kv-cache.log"
for dtype in fp32 fp16; do
  ./build-phase03/scheduler_test "$model" "$dtype" 2>&1 | tee "$log/scheduler-$dtype.log"
done
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 \
  ./build-phase03/kv_cache_test "$model" 2>&1 | tee "$log/kv-cache-memcheck.log"
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 \
  ./build-phase03/scheduler_test "$model" fp16 2>&1 | tee "$log/scheduler-memcheck.log"
```

The Python comparison checks all decoder blocks, full logits and eight greedy IDs for a Chinese and an English prompt. It also checks the split prefill and decode path against native full-prefix logits. The long run generates 256 tokens three times with EOS disabled. The native cache test checks reset, append, pool exhaustion and interleaved physical pages. The scheduler test checks independent outputs, cancellation, page recovery and an eight-request cohort.

### Qwen2.5-1.5B checkpoint

The chat launcher prefers this checkpoint when present and runs it in BF16. FP16 is unusable: both the PyTorch Reference and Hugging Face return NaN because its MLP intermediates exceed the FP16 range, while BF16 keeps the FP32 exponent range. FP32 remains available with `--dtype fp32`.

```bash
model=/mnt/e/NanoInfer/models/Qwen2.5-1.5B-Instruct
./build-phase03/inspect_checkpoint "$model"
"$py" -B tests/reference/check_native_qwen.py --binary build-phase03/qwen_native \
  --model-dir "$model" --dtypes bf16 --long-dtype bf16 --cache --long-run
./build-phase03/kv_cache_test "$model" bf16
./build-phase03/scheduler_test "$model" bf16
```

The BF16 comparison reports 28 layers, layer maximum error 16-32 (about half a BF16 ulp at the largest activation) and top-64 logits within the BF16 accumulation bound, with three cached 256-token trials at 65.3-67.6 tokens/s. The workspace is 2.9 MB, the 2,048-token chat cache is 56 MiB and a resident chat used 3.6 GB of the 8 GB GPU. The FP32 path remains at 34.6-36.0 tokens/s, 5.6 MB workspace and a 112 MiB cache.

BF16 has a 7-bit stored significand, so a near-tie can change the greedy token. The full-prefix path matches the FP32 generation IDs, while the incremental cache path (the chat path) matches the BF16 Reference; Hugging Face BF16 itself diverges from Hugging Face FP32 (13.8 maximum logit difference) on the same prompt. The check therefore compares layers and top-64 logits at BF16 resolution and uses the matching oracle for each generation path.

## Chat on the GPU

`./chat.sh` resolves `qwen_chat` from an existing build or configures `build-chat` and builds the target on first use. The process loads the checkpoint once and keeps a 2,048-token contiguous KV cache. The default Qwen2.5-1.5B checkpoint uses BF16 (56 MiB cache); the 0.5B fallback uses FP16 (24 MiB), and `--dtype fp32` uses 112 MiB for the 1.5B. Python applies the local chat template, sends the full conversation token IDs each turn, and detokenizes the per-token JSON events. The native process reuses the longest cached prefix; when the conversation diverges from the cache or the user enters `/reset`, it re-prefills from scratch. Ctrl-C stops the current generation and resets the native cache.

```bash
./chat.sh
./chat.sh --cpu
./chat.sh --model-dir /mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct --dtype fp16
./chat.sh --max-new-tokens 256 --temperature 0.7 --top-k 50 --top-p 0.9 --seed 7 --metrics
```

`--dtype auto` reads `hidden_size` from the checkpoint `config.json`: 1,024 or less selects FP16, larger selects BF16. Qwen2.5-1.5B must not be forced to FP16.

The protocol is also usable directly:

```bash
model=/mnt/e/NanoInfer/models/Qwen2.5-1.5B-Instruct
printf '%s\n' 'gen 16 0 0 1 0 3 1 4 7' 'reset' 'exit' | \
  ./build-chat/qwen_chat chat "$model" bf16 --context 2048
```

Each `gen` line is `gen MAX_NEW TEMPERATURE TOP_K TOP_P SEED TOKEN_COUNT TOKEN...`. Standard output carries one JSON object per token and a final object with `tokens`, `reused`, `cache_length`, `finish`, `ttft_ms`, `decode_ms`, `tpot_ms`, `cache_bytes` and `workspace_bytes`. Diagnostics go to standard error.

## Collect baseline metrics and profiles

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$log/native-gpu.csv"
nvcc --version | tee "$log/native-nvcc.log"
cmake -LA -N build-phase03 | tee "$log/native-cmake.log"
git rev-parse HEAD | tee "$log/native-revision.log"
git diff --stat | tee "$log/native-worktree.log"

requests="$log/native-batch-input.txt"
printf '%s\n' '8 1 4 7' '4 5 6' '6 2 4 7 8' '8 3' '5 1 2' '7 6 3 9' '8 4 1' '3 8 1 7 3' > "$requests"
for policy in fcfs static continuous; do
  for trial in 1 2 3; do
    ./build-phase03/qwen_batch "$model" fp16 "$policy" 64 16 8 128 < "$requests" \
      > "$log/batch-$policy-$trial.jsonl" 2> "$log/batch-$policy-$trial-metrics.json"
  done
done

nsys profile --trace=cuda,cublas --sample=none --cpuctxsw=none --stats=true \
  --output="$log/native-timeline" ./build-phase03/qwen_batch "$model" fp16 continuous 64 16 8 128 < "$requests"
ncu --set basic --launch-count 20 --export "$log/native-kernels" \
  ./build-phase03/qwen_batch "$model" fp16 continuous 64 16 8 128 < "$requests"
```

Each batch input line consists of a new-token limit followed by prompt token IDs. The command emits one JSON line per token with the request ID, step, batch width and elapsed time. Scheduler measurements begin after loading the weights and creating the pool. Each trial starts a new process and includes the first inference step. Workspace bytes measure reserved activation storage. Cache bytes measure reserved K/V storage and exclude the weights, CUDA context and cuBLAS internals. For cached single-request generation, TTFT starts after workspace and cache allocation and TPOT averages the remaining decode steps. The profiler captures a separate run.
