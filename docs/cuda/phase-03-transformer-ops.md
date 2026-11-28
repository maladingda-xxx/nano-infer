# Phase 3 CUDA Transformer Operators

The mixed Reference can use RMSNorm at each normalization site, split-half RoPE on projected Q and K, fused SwiGLU inside the MLP, causal grouped-query attention, and Argmax during greedy generation. The projections and residual additions use PyTorch. The custom GQA uses the existing stable Softmax internally. Standalone SiLU uses the same device function as the fused SwiGLU.

| Operator | CUDA mapping | Arithmetic and storage |
| --- | --- | --- |
| RMSNorm | One 256-thread block per row. Each lane strides across the hidden dimension. Eight warp sums and a shared block scale synchronize between reduction and output. | Compute the FP32 mean of squares, add epsilon, take the reciprocal square root, and scale. Round the normalized value to FP16 when applicable before multiplying learned weights. Reads the input twice and uses a small shared reduction buffer. |
| RoPE | Grid-stride threads over output elements. Each thread reads its paired split-half feature and the position's cosine and sine values. | Split-half rotation maps `(x₁, x₂)` to `(-x₂, x₁)`. Round the two products before adding to match the Reference. Tables are reused across batches and heads. |
| SiLU and SwiGLU | Grid-stride threads over elements, with no block synchronization. | Compute `x / (1 + exp(-x))` in FP32, cast to the tensor dtype, and multiply by the up projection for SwiGLU. Fusion saves the intermediate store and reload. |
| Causal GQA | One warp per query–key score, with lane-stride features and a shuffle sum. Softmax runs per score row. The value pass maps threads to adjacent head features. Launch ordering on one stream carries the two intermediates. | With `Hq / Hkv` query heads per group, read each K/V head directly. Scores and probabilities occupy two preallocated tensors of shape `[B,Hq,Q,K]`. The masked baseline performs `O(B × Hq × Q × K × D)` arithmetic. |
| Argmax | One block per row. Threads find local winners, then use a barriered shared-memory tree for score/index pairs. | Prefer NaN, then the largest number, then the smallest index. One output writer emits the INT64 index. One wide vocabulary row can leave other blocks idle. |

Each operation uses the supplied CUDA stream and matching contiguous tensor buffers. Python validates dtype, layout and device and retains input storage use on the current stream. RMSNorm, RoPE, and the activations use linear work in input size. Argmax uses linear work per row. GQA's two scratch buffers scale with query–key pairs, so long prefill can be memory-intensive. Later attention fusion can tile the score and value work to reduce scratch. Short-row and vocabulary reductions warrant timing before changing their block layout.

## Run on the target GPU

```bash
mkdir -p build-phase03/{acceptance,nvcc-tmp}
export TMPDIR="$PWD/build-phase03/nvcc-tmp"
cmake -S . -B build-phase03 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-phase03

set -o pipefail
export PYTHONPATH="$PWD:$PWD/.cache/reference/dependencies"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="$HOME/ai_infra/.venv/bin/python"
model=/mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct
lib="$PWD/build-phase03/libnanoinfer_cuda.so"
log=build-phase03/acceptance

ctest --test-dir build-phase03 --output-on-failure 2>&1 | tee "$log/transformer-ctest.log"
for mode in check model benchmark; do
  "$py" -B tests/cuda/check_transformer_ops.py "$mode" --model-dir "$model" \
    --cuda-library "$lib" 2>&1 | tee "$log/transformer-$mode.log"
done
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 \
  ./build-phase03/transformer_ops_test 2>&1 | tee "$log/transformer-memcheck.log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$log/transformer-gpu.csv"
nvcc --version | tee "$log/transformer-nvcc.log"
cmake -LA -N build-phase03 | tee "$log/transformer-cmake.log"

"$py" -B -m nano_infer.reference --model-dir "$model" --device cuda --dtype float16 \
  --cuda-library "$lib" --cuda-transformer --max-new-tokens 8 --prompt "什么是 GPU？"
```

The native test uses an independent host calculation. Python compares both dtypes against the eager operations on a nondefault stream. It uses dimensions from the local checkpoint and covers an explicit causal query offset, batch isolation, vocabulary ties, and NaNs. The mixed model check compares the first and last blocks, logits and eight greedy token IDs per prompt against the eager model. Benchmarks use five CUDA event trials of 100 calls after 20 warm-up iterations, including allocations and operations performed by each API. The eager GQA benchmark includes K/V repetition, causal mask creation and the FP32 conversions used by the oracle.
