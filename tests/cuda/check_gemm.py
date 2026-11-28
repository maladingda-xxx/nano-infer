"""Compare NanoInfer CUDA GEMM against PyTorch linear projections."""

import argparse
import ctypes
from pathlib import Path

import torch
from torch.nn.functional import linear

from nano_infer.cuda import CudaOperators
from nano_infer.reference.config import Qwen2Config
from support import require_raises


def check_host(ops):
    require_raises(ValueError, ops.gemm, torch.zeros(2, 3), torch.zeros(4, 3))
    error = ctypes.create_string_buffer(512)
    status = ops._gemm(None, None, None, 0, 3, 7, 4, 1, 0, None, error, len(error))
    if status != 0:
        raise AssertionError("Empty GEMM output should return without CUDA initialization")
    status = ops._gemm(None, None, None, 2, 3, 7, 4, 1, 0, None, error, len(error))
    if status != 1 or b"valid CUDA buffers" not in error.value:
        raise AssertionError("Native GEMM argument error did not cross the ABI")
    print("Loaded the GEMM symbol and checked argument errors on the host")


def check_product(ops, values, weights, *, exact=False):
    expected = linear(values.float(), weights.float()).to(values.dtype)
    tolerance = 0 if exact else (1e-4 if values.dtype == torch.float32 else 1e-3)
    for algorithm in ("naive", "tiled"):
        actual = ops.gemm(values, weights, algorithm=algorithm)
        case = f"{algorithm} {values.dtype} {tuple(values.shape)} @ {tuple(weights.shape)}.T"
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance, msg=lambda text: f"{case}: {text}")


def check_cuda(ops, config):
    hidden = config.hidden_size
    kv_width = config.num_key_value_heads * config.head_dim
    intermediate = config.intermediate_size
    shapes = (
        (0, 7, 9), (7, 0, 9), (7, 9, 0), (1, 1, 1), (3, 5, 7), (17, 33, 19),
        (1, kv_width, hidden), (16, hidden, hidden), (16, intermediate, hidden),
        (16, hidden, intermediate), (1, config.vocab_size, hidden),
    )
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(23)
    device = torch.device("cuda", torch.cuda.current_device())
    print(f"device={torch.cuda.get_device_name(device)} torch={torch.__version__} CUDA={torch.version.cuda}", flush=True)
    stream = torch.cuda.Stream(device=device)

    with torch.cuda.stream(stream):
        for dtype in (torch.float32, torch.float16):
            for m, n, k in shapes:
                # Outside the leading element, an unaligned view still has a contiguous layout.
                values = torch.randn(m * k + 1, device=device, dtype=dtype).mul_(0.25)[1:].reshape(m, k)
                weights = torch.randn((n, k), device=device, dtype=dtype).mul_(0.25)
                check_product(ops, values, weights, exact=0 in (m, n, k))
            print(f"dtype={dtype} cases={len(shapes)} matched PyTorch on the nondefault stream", flush=True)

        # This requires 65,536 tiles and exercises the first block's second tile.
        values = torch.tensor([[2.0]], device=device)
        weights = torch.arange(65535 * 16 + 1, device=device, dtype=torch.float32).reshape(-1, 1)
        check_product(ops, values, weights, exact=True)
        require_raises(ValueError, ops.gemm, weights, torch.ones(5, 3, device=device))
        require_raises(ValueError, ops.gemm, values.half(), weights)
        require_raises(ValueError, ops.gemm, torch.ones(4, 4, device=device).T, torch.ones(3, 4, device=device))
        require_raises(ValueError, ops.gemm, values, weights, algorithm="unknown")
    print("GEMM grid-stride and input validation checks passed")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("host", "check"))
    parser.add_argument("--cuda-library", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    ops = CudaOperators(args.cuda_library)
    if args.mode == "host":
        check_host(ops)
        return
    if args.model_dir is None:
        parser.error("--model-dir is required to read the Qwen projection shapes")
    if not torch.cuda.is_available():
        parser.exit(1, "CUDA is unavailable in this process\n")
    check_cuda(ops, Qwen2Config.from_file(args.model_dir / "config.json"))


if __name__ == "__main__":
    main()
