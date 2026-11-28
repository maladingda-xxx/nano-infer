# Phase 3 CUDA Reduce Sum and Max

Sum and Max take contiguous FP32 or FP16 input of shape `[..., H]` and produce one FP32 result per leading index. Sum supplies aggregates for operations such as RMSNorm and softmax. Max supplies the offset used to stabilize softmax. The initial scope is the last axis, where adjacent elements are contiguous. FP16 values are converted to FP32 before any arithmetic. Empty rows sum to zero. Max requires a positive last extent. NaNs propagate in both operations. Max compares signed zeros numerically.

```python
from pathlib import Path

from nano_infer.cuda import CudaOperators

ops = CudaOperators(Path("build-phase03/libnanoinfer_cuda.so"))
sums = ops.reduce_sum(values)
maxima = ops.reduce_max(values, algorithm="shared")
```

In C++, call `reduction_output_shape` for the output shape and `reduce_last` with the input, caller-owned FP32 output, `ReductionKind` and stream. Keep both buffers alive through completion. The Python bridge allocates the output with PyTorch and records the input's use on the current CUDA stream. Order any producer or consumer on another stream explicitly. The default `warp` variant uses fewer block barriers by construction. The target GPU benchmark will measure the effect.

## Thread mapping

Each block uses 256 threads for one row at a time. A thread starts at its column index and advances by 256, so neighboring lanes read neighboring values. Widths need no warp or block multiple. Lanes with no values use the appropriate identity. A grid-stride loop lets a block process later rows when there are more than 65,535. Each output element has a single writer.

- `shared` stores 256 thread-local partials in shared memory. At each stride, half the active lanes combine a pair and the block synchronizes before the next stride.
- `warp` exchanges each warp's partials through shuffle instructions. Each warp writes one partial to shared memory. After block synchronization, warp zero reduces the eight shared values, with unused lanes carrying the identity. A barrier before reusing the shared buffer keeps successive rows independent.

For positive `H`, the input traffic is proportional to `rows × H`. Each row performs `O(H + 256)` work and writes four result bytes. With one row, only one block runs, even for vocabulary width. Wider rows may benefit from multiple blocks and a second reduction pass. Benchmark single-row and batched shapes to see where that trade-off matters. Floating-point Sum can differ from PyTorch in the low bits because its reduction order differs.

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
lib="$PWD/build-phase03/libnanoinfer_cuda.so"
model=/mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct
log=build-phase03/acceptance

ctest --test-dir build-phase03 -R '^reduction_' -V 2>&1 | tee "$log/reduction-ctest.log"
"$py" -B tests/cuda/check_reduction.py check --cuda-library "$lib" \
  --model-dir "$model" 2>&1 | tee "$log/reduction-torch.log"
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 \
  ./build-phase03/reduction_test cuda 2>&1 | tee "$log/reduction-memcheck.log"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$log/reduction-gpu.csv"
nvcc --version | tee "$log/reduction-nvcc.log"
cmake -LA -N build-phase03 | tee "$log/reduction-cmake.log"
"$py" -B tests/cuda/check_reduction.py benchmark --cuda-library "$lib" \
  --model-dir "$model" 2>&1 | tee "$log/reduction-benchmark.jsonl"
```

The PyTorch check covers empty and scalar results, negative values, NaN, infinities, grid-stride reuse, contiguous views with an offset, and widths around warp and block boundaries. The checks use dimensions from the local Qwen configuration, including 896, 4,864 and 151,936 in the current checkpoint. Max requires exact numeric agreement. Sum uses exact results for representable cases and `rtol=1e-5`, `atol=5e-4` for random inputs. The synthetic benchmark gives both implementations the same input and output buffers, warms up 20 times, and records five event-timed trials of 200 launches. Event intervals may include gaps between Python submissions.
