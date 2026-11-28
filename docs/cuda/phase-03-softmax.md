# Phase 3 CUDA Softmax

Qwen attention masks future keys with `-inf`, normalizes each query's scores over keys and uses the resulting probabilities to weight the Value vectors. The operator consumes the already masked, contiguous score tensor. In Qwen its layout is `[batch, query heads, queries, keys]`. Each combination of batch, head and query selects one row. The same API accepts any rank of at least one.

For each row, let `m = max(x)`. The probability at column `i` is `exp(x[i] - m) / sum(exp(x - m))`. Subtracting the same value from every logit leaves the probabilities unchanged. With a finite maximum, every exponential is at most one and at least one is exactly one. A masked `-inf` receives zero probability. An all-`-inf` row, a row containing positive infinity or a row containing NaN yields all NaN, matching the eager Reference. The max, exponentials, sum and division use FP32. The final store converts to the input dtype. Empty inputs enqueue no kernel.

## CUDA implementation

Each block of 256 threads processes one row at a time. A lane visits columns separated by 256, so adjacent lanes read consecutive addresses on each pass. The grid is capped at 65,535 blocks and advances by the grid size when there are more rows. The shared reduction first shuffles within each of eight warps. The first lane of each warp writes one partial to shared memory. Warp zero reduces the eight partials, and thread zero publishes the result in shared memory for the full block.

The block computes the maximum, then the sum of exponentials, then divides each exponential by the shared sum. Direct division avoids rounding a reciprocal before multiplying by it and can increase arithmetic cost. Block barriers separate partial writes from the inter-warp reduction, publish each row statistic, and finish the row before shared memory is reused. Each output element has one writer.

Work scales as `O(rows × width)`. The kernel rereads the input for each of three passes and writes the output once. The final pass recomputes exponentials, so arbitrary row widths fit without a temporary tensor or a fixed-size on-chip row buffer. Separate global max, exponentiation, sum and division launches would expose more intermediate buffers and launches. The current single-launch implementation keeps the statistics on the block. Short rows leave lanes idle, and one long row uses only one block. After timing, a warp-per-row specialization could address short rows and register caching could reduce rereads and exponentials for common widths. The higher-level attention still materializes its score and probability tensors.

## Entry points

In C++, call `softmax_last(input, output, stream)` from `nanoinfer_ops`. The caller allocates same-shape, same-dtype output on the stream's device in distinct contiguous storage and keeps both buffers alive until completion.

In Python, `CudaOperators(Path("build-phase03/libnanoinfer_cuda.so")).softmax(scores)` allocates output through PyTorch. It enqueues on the current CUDA stream and records the input's storage use on that stream. Order any producers on another stream before calling it. The standalone operator and the mixed path support FP32 and FP16 inference.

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

ctest --test-dir build-phase03 -R '^softmax_cuda$' -V 2>&1 | tee "$log/softmax-ctest.log"
"$py" -B tests/cuda/check_softmax.py check --cuda-library "$lib" \
  --model-dir "$model" 2>&1 | tee "$log/softmax-torch.log"
"$py" -B tests/cuda/check_softmax.py model --cuda-library "$lib" \
  --model-dir "$model" 2>&1 | tee "$log/softmax-qwen.log"
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 \
  ./build-phase03/softmax_test 2>&1 | tee "$log/softmax-memcheck.log"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$log/softmax-gpu.csv"
nvcc --version | tee "$log/softmax-nvcc.log"
cmake -LA -N build-phase03 | tee "$log/softmax-cmake.log"
"$py" -B tests/cuda/check_softmax.py benchmark --cuda-library "$lib" \
  --model-dir "$model" 2>&1 | tee "$log/softmax-benchmark.log"

"$py" -B -m nano_infer.reference --model-dir "$model" --device cuda --dtype float16 \
  --cuda-library "$lib" --cuda-softmax --max-new-tokens 8 --prompt "什么是 GPU？"
```

The native test compares both dtypes with an independent double-precision CPU calculation and checks stream, dtype and shape validation. The Python operator check compares with eager FP32 normalization followed by a cast to the input dtype, including causal zeros and nonfinite rows. The model check compares the first and last blocks, logits and greedy token IDs for two prompts and both dtypes with eager execution.

The benchmark uses the head count read from the local configuration. Its decode shapes use one query, and its prefill shapes use a square causal score matrix. Each case records five CUDA-event trials of 200 calls after 20 warm-up calls. Each path allocates its output through PyTorch. The eager FP16 path also computes and casts FP32 probabilities. Timing spans the enqueued work and can include gaps in host submission. Score allocation and mask preparation occur before timing.
