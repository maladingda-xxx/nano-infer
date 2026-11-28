# Phase 3 CUDA GEMM

GEMM supplies the matrix product in Qwen's attention projections, MLP and vocabulary projection. The API computes `Y[m, n] = sum(X[m, k] * W[n, k], k)` from contiguous row-major buffers. It reads the checkpoint's `[N, K]` weight layout directly. Q, K and V can add their bias after this operation. Output uses the input dtype. Both FP32 and FP16 paths accumulate in FP32 and the FP16 path converts on the final store. An empty output extent skips execution, and a nonempty output with `K = 0` is zero-filled on the supplied stream.

## CUDA implementations

The custom kernels use 256 threads arranged as a `16 × 16` block. Each thread computes one output element in the current tile. The grid uses a flattened tile index and blocks can advance to subsequent tiles in a grid-stride loop. One thread writes each result.

- `naive` loads a pair from global memory for each step of the dot product. Column-changing lanes read different weight rows with a stride of `K` elements. This is a baseline for reuse and coalescing.
- `tiled` loads an input tile and a weight tile into shared memory. Consecutive lanes load consecutive elements along `K`. Threads synchronize after loading each tile and again before reusing shared storage. An out-of-range tile element is set to zero. A padding column in the weight tile reduces shared-memory bank conflicts when lanes subsequently read across weight rows.

Both kernels do `O(M × N × K)` arithmetic. The tiled kernel reuses each staged element for several output values, at the cost of block barriers, shared memory and padding on tails. Both run scalar FP32 fused multiply-adds, and low `M` leaves many lanes working on padding in the tiled kernel. The benchmark includes low and higher `M` to expose this trade-off.

## Entry points

In C++, use `gemm_output_shape` and `gemm` from `nanoinfer_ops`. Select `GemmAlgorithm::Naive` or `GemmAlgorithm::Tiled`. Link `nanoinfer_cublas` for `CublasGemm` and construct it once per stream. Keep the stream alive for the handle's lifetime and the tensors alive through completion. cuBLAS `cublasGemmEx` uses the same storage to compute `Y.T = W @ X.T` in column-major view. It uses FP32 compute with reduced-precision partial reductions disabled. Handle creation and destruction occur outside the timed loop. [NVIDIA cuBLAS 12.8 documentation](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#cublasgemmex)

```python
from pathlib import Path

from nano_infer.cuda import CudaOperators

ops = CudaOperators(Path("build-phase03/libnanoinfer_cuda.so"))
output = ops.gemm(values, weights, algorithm="tiled")
```

The Python bridge enqueues the custom kernel on the tensors' current PyTorch CUDA stream. Order any inputs produced on another stream before the call. The bridge records input storage use on the current stream and returns an FP32 or FP16 CUDA tensor. The native harness measures cuBLAS separately from the PyTorch binding.

## Run on the target GPU

```bash
mkdir -p build-phase03/{acceptance,nvcc-tmp}
export TMPDIR="$PWD/build-phase03/nvcc-tmp"
cmake -S . -B build-phase03 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-phase03

set -o pipefail
export PYTHONPATH="$PWD:$PWD/.cache/reference/dependencies"
py="$HOME/ai_infra/.venv/bin/python"
model=/mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct
lib="$PWD/build-phase03/libnanoinfer_cuda.so"
log=build-phase03/acceptance

ctest --test-dir build-phase03 -R '^gemm_' -V 2>&1 | tee "$log/gemm-ctest.log"
"$py" -B tests/cuda/check_gemm.py check --cuda-library "$lib" \
  --model-dir "$model" 2>&1 | tee "$log/gemm-torch.log"
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 \
  ./build-phase03/gemm_test cuda 2>&1 | tee "$log/gemm-memcheck.log"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$log/gemm-gpu.csv"
nvcc --version | tee "$log/gemm-nvcc.log"
cmake -LA -N build-phase03 | tee "$log/gemm-cmake.log"

(
  set -e
  for dtype in fp32 fp16; do
    ./build-phase03/gemm_test benchmark "$dtype" 1 128 896
    ./build-phase03/gemm_test benchmark "$dtype" 128 4864 896
    ./build-phase03/gemm_test benchmark "$dtype" 128 896 4864
    ./build-phase03/gemm_test benchmark "$dtype" 1 151936 896
  done
) 2>&1 | tee "$log/gemm-benchmark.log"
```

The native test compares three backends against an exact small-integer CPU oracle, including zero and unaligned shapes. The PyTorch check uses synthetic data at dimensions read from the local Qwen config. It compares both custom versions against `F.linear` on a nondefault stream, with TF32 disabled in the oracle. The timing cases represent a decode key or value projection, prefill MLP expansion and contraction, and decode vocabulary projection. All three backends use the same preallocated buffers, three warm-up calls and three event-timed trials of ten calls. The reported GFLOPS use the nominal `2 × M × N × K` operation count. Host-to-device copies, allocation and handle setup occur before timing. Batched event intervals can include gaps between host submissions.
