# Phase 3 CUDA Embedding

Embedding converts token IDs into the hidden vectors consumed by the first Transformer block. It gathers rows of the model's existing vocabulary table. Qwen2 also uses that table for the final projection through `F.linear`.

For `N` IDs and a row width `H`, the gather copies `N × H` elements. Its payload reads and writes total `2 × N × H × sizeof(element)` bytes, excluding token IDs and validation. Token IDs may select distant rows, while adjacent lanes in a warp access adjacent columns of the same row. A 256-thread block is eight warps. Each thread advances by 256 columns, and each block advances through token rows by the grid size. Scalar loads and stores support widths such as 257 without extra alignment constraints. Each output element has one writer. Invalid rows skip all weight reads and share only the status scalar, updated atomically by one thread per invalid row.

The kernel uses global memory and has no block barrier or shared-memory tile. The same-stream status reset precedes the gather. A single-token launch uses one block, so decode may leave most SMs idle. The checked Python API waits for `.item()` on the status, so a wall-clock measurement also includes CPU submission, allocations and stream synchronization. These are the two costs to measure before choosing a wider grid or changing validation.

## Native and Python entry points

`nanoinfer::embedding_output_shape(weights_shape, tokens_shape)` computes the output shape. `nanoinfer::embedding(weights, tokens, output, invalid_id, stream)` accepts contiguous Phase 2 tensors on the stream device. Reuse output and scalar storage only after ordering the previous use. Synchronize the stream and examine the scalar before consuming the output. A nonzero scalar means at least one invalid ID. An empty ID tensor still clears the scalar.

`CudaOperators(Path(...)).embedding(tokens, weights)` uses PyTorch's current stream for the tensor device and raises `IndexError` for an out-of-range ID. Order any inputs produced on other streams before the call. The CUDA gather copies FP32, FP16 and BF16 bit patterns. The current shared library is for Linux/WSL inference.

## Build and run on the target

Run from the repository root in the ordinary GPU-enabled WSL terminal. The existing local Python environment and checkpoint paths are used below.

```bash
mkdir -p build-phase03/{acceptance,nvcc-tmp}
export TMPDIR="$PWD/build-phase03/nvcc-tmp"
cmake -S . -B build-phase03 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-phase03

export PYTHONPATH="$PWD:$PWD/.cache/reference/dependencies"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="$HOME/ai_infra/.venv/bin/python"
model=/mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct
lib="$PWD/build-phase03/libnanoinfer_cuda.so"

"$py" -B -m nano_infer.reference --model-dir "$model" \
  --device cuda --dtype float16 --cuda-library "$lib" \
  --prompt '用两句话解释什么是 GPU。' --max-new-tokens 24
```

The custom path is selected by `--cuda-library`. With the flag omitted, the Reference uses the existing PyTorch Embedding. Subsequent layers and the tied output projection use PyTorch in both paths.

## Verification and benchmark

```bash
set -o pipefail
log=build-phase03/acceptance
ctest --test-dir build-phase03 -V 2>&1 | tee "$log/ctest.log"
"$py" -B tests/cuda/check_embedding.py check --cuda-library "$lib" \
  --model-dir "$model" 2>&1 | tee "$log/torch-cuda.log"
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 \
  ./build-phase03/embedding_test cuda 2>&1 | tee "$log/memcheck.log"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$log/gpu.csv"
nvcc --version | tee "$log/nvcc.log"
cmake -LA -N build-phase03 | tee "$log/cmake.log"
"$py" -B tests/cuda/check_embedding.py benchmark --cuda-library "$lib" \
  --model-dir "$model" 2>&1 | tee "$log/embedding-benchmark.jsonl"
```

CTest exercises shape errors, GPU buffer validation, exact bytes, invalid IDs and status reuse. The Python check covers scalar and empty inputs, unaligned widths, repeated IDs, a grid-stride case, a nondefault stream, and mixed FP32/FP16 Qwen checkpoint runs. Those runs compare embedding outputs, logits and up to eight greedy IDs for each of two prompts. A successful memcheck run executes `embedding_test cuda` and reports `ERROR SUMMARY: 0 errors`.

The benchmark uses a synthetic table with dimensions read from the real config. It times preallocated CUDA gathers including the status reset against preallocated `torch.index_select` using CUDA events. Batched event timing can include gaps between host submissions. The second comparison uses wall time for the checked CUDA API against `torch.nn.functional.embedding`, including output allocation and synchronization where applicable. It records five trials following 20 warm-up calls, with 200 calls per trial. The one-token case exposes launch overhead, and the longer inputs show how batching changes the cost.
