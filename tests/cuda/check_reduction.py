"""Compare last-axis CUDA reductions with PyTorch or benchmark both algorithms."""

import argparse
import ctypes
import json
from pathlib import Path

import torch

from nano_infer.cuda import CudaOperators, _MAX, _SUM
from nano_infer.reference.config import Qwen2Config
from support import measure, require_raises


ALGORITHMS = ("shared", "warp")
DTYPES = (torch.float32, torch.float16)


def check_host(ops):
    require_raises(ValueError, ops.reduce_sum, torch.zeros(1, 1))
    require_raises(ValueError, ops.reduce_max, torch.zeros(1, 1), algorithm="unknown")
    error = ctypes.create_string_buffer(512)
    status = ops._reduce_last(None, None, 0, 1, 4, _MAX, 1, 0, None, error, len(error))
    if status != 0:
        raise AssertionError("Empty reduction output should return without CUDA initialization")
    status = ops._reduce_last(None, None, 1, 1, 4, _SUM, 1, 0, None, error, len(error))
    if status != 1 or b"valid, distinct CUDA buffers" not in error.value:
        raise AssertionError("Native reduction error did not cross the ABI")
    print("Loaded the reduction symbol and checked CUDA argument errors on the host")


def check_values(ops, values, *, exact_sum=False):
    expected_sum = values.sum(dim=-1, dtype=torch.float32)
    expected_max = values.float().amax(dim=-1) if values.shape[-1] else None
    rtol, atol = (0, 0) if exact_sum else (1e-5, 5e-4)
    for algorithm in ALGORITHMS:
        case = f"{algorithm} {values.dtype} {tuple(values.shape)}"
        torch.testing.assert_close(
            ops.reduce_sum(values, algorithm=algorithm), expected_sum, rtol=rtol, atol=atol,
            equal_nan=True, msg=lambda msg: f"Sum {case}: {msg}",
        )
        if expected_max is not None:
            torch.testing.assert_close(
                ops.reduce_max(values, algorithm=algorithm), expected_max, rtol=0, atol=0,
                equal_nan=True, msg=lambda msg: f"Max {case}: {msg}",
            )
        else:
            require_raises(ValueError, ops.reduce_max, values, algorithm=algorithm)


def check_operator(ops, device, config):
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        for dtype in DTYPES:
            for width in (1, 31, 32, 33, 255, 256, 257, config.hidden_size, config.intermediate_size, config.vocab_size):
                values = torch.randn((2, 3, width), device=device, dtype=dtype)
                check_values(ops, values)
            check_values(ops, torch.tensor([-7, 3, -1], dtype=dtype, device=device), exact_sum=True)
            check_values(ops, torch.empty((2, 0, 17), dtype=dtype, device=device))
            check_values(ops, torch.empty((2, 0), dtype=dtype, device=device), exact_sum=True)
            check_values(ops, torch.empty((0,), dtype=dtype, device=device), exact_sum=True)
            inf, nan = float("inf"), float("nan")
            values = torch.tensor([[-inf, -inf], [inf, -inf], [1.0, nan], [inf, 13]], dtype=dtype, device=device)
            check_values(ops, values, exact_sum=True)
            values = torch.randn(2 * 257 + 1, dtype=dtype, device=device)[1:].reshape(2, 257)
            check_values(ops, values)

        # Rows 0 and 65535 share a block, and their results must remain independent.
        values = torch.arange(65537 * 5, device=device).remainder(19).reshape(65537, 5).float()
        check_values(ops, values, exact_sum=True)
        require_raises(ValueError, ops.reduce_sum, values[:4].T)
        require_raises(ValueError, ops.reduce_sum, values[0, 0])
        require_raises(ValueError, ops.reduce_max, values.to(torch.int32))
    print("Both reduction algorithms matched PyTorch on the nondefault stream")


def benchmark(ops, device, config):
    warmup, iterations, trials = 20, 200, 5
    shapes = (
        (128, 257), (1, config.hidden_size), (128, config.hidden_size),
        (128, config.intermediate_size), (1, config.vocab_size), (32, config.vocab_size),
    )
    for dtype in DTYPES:
        for rows, width in shapes:
            values = torch.randn((rows, width), device=device, dtype=dtype)
            output = torch.empty(rows, device=device, dtype=torch.float32)
            for name, kind in (("sum", _SUM), ("max", _MAX)):
                for algorithm in ALGORITHMS:
                    def run():
                        ops._enqueue_reduction(values, output, kind, algorithm)

                    print(json.dumps({
                        "operator": name, "algorithm": algorithm, "dtype": str(dtype),
                        "rows": rows, "width": width, "warmup": warmup,
                        "iterations": iterations, "trials": trials,
                        **measure(run, warmup, iterations, trials, cuda=True),
                    }))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("host", "check", "benchmark"))
    parser.add_argument("--cuda-library", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    ops = CudaOperators(args.cuda_library)
    if args.mode == "host":
        check_host(ops)
        return
    if args.model_dir is None:
        parser.error("--model-dir is required for GPU verification and benchmarking")
    if not torch.cuda.is_available():
        parser.exit(1, "CUDA is unavailable in this process\n")

    device = torch.device("cuda", torch.cuda.current_device())
    config = Qwen2Config.from_file(args.model_dir / "config.json")
    torch.manual_seed(17)
    print(json.dumps({
        "device": torch.cuda.get_device_name(device), "sm": torch.cuda.get_device_capability(device),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "library": str(args.cuda_library.resolve()),
    }))
    if args.mode == "check":
        check_operator(ops, device, config)
    else:
        benchmark(ops, device, config)


if __name__ == "__main__":
    main()
