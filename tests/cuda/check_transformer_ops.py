"""Compare the remaining Phase 3 CUDA operators and measure the mixed Reference paths."""

import argparse
import ctypes
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from check_softmax import check_model, eager_softmax
from nano_infer.cuda import CudaOperators
from nano_infer.reference.config import Qwen2Config
from nano_infer.reference.model import apply_rotary, rotary_factors
from support import measure, require_raises


def eager_norm(values, weights, epsilon):
    as_float = values.float()
    return (as_float * torch.rsqrt(as_float.square().mean(dim=-1, keepdim=True) + epsilon)).to(values.dtype) * weights


def eager_gqa(query, key, value, start):
    groups = query.shape[1] // key.shape[1]
    keys = key.repeat_interleave(groups, dim=1).float()
    values = value.repeat_interleave(groups, dim=1).float()
    scores = (query.float() @ keys.transpose(-1, -2)).to(query.dtype) * query.shape[-1] ** -0.5
    q_positions = torch.arange(start, start + query.shape[-2], device=query.device)
    k_positions = torch.arange(key.shape[-2], device=query.device)
    masked = scores.masked_fill(q_positions[:, None] < k_positions[None, :], -float("inf"))
    return (eager_softmax(masked).float() @ values).to(query.dtype)


def check_host(ops):
    cpu = torch.zeros(2, 3)
    for op, args in (
        (ops.rms_norm, (cpu, cpu[0], 1e-6)), (ops.rope, (cpu, cpu, cpu)), (ops.silu, (cpu,)),
        (ops.swiglu, (cpu, cpu)), (ops.argmax, (cpu,)), (ops.gqa_attention, (cpu, cpu, cpu)),
    ):
        require_raises(ValueError, op, *args)

    error = ctypes.create_string_buffer(512)
    for name, args, message in (
        ("rms_norm", (None, None, None, 2, 3, 0.0), b"positive finite epsilon"),
        ("rope", (None, None, None, None, 3, 1, 3), b"even head dimension"),
        ("activation", (None, None, None, 0, 2), b"Unsupported activation"),
        ("argmax", (None, None, 2, 0), b"positive last dimension"),
        ("gqa_attention", (None,) * 6 + (1, 3, 2, 1, 1, 2, 0), b"compatible head counts"),
    ):
        launch = ops._transformer_export(name)
        if launch(*args, 4, 0, None, error, len(error)) != 1 or message not in error.value:
            raise AssertionError(f"Expected native validation failure from {name}: {error.value!r}")
    print("CUDA transformer exports loaded and CPU tensors and invalid ABI arguments rejected")


def make_attention(batch, heads, kv_heads, queries, keys, width, dtype, device):
    return (
        torch.randn((batch, heads, queries, width), dtype=dtype, device=device),
        torch.randn((batch, kv_heads, keys, width), dtype=dtype, device=device),
        torch.randn((batch, kv_heads, keys, width), dtype=dtype, device=device),
    )


def check_operators(ops, device, config):
    torch.set_float32_matmul_precision("highest")
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        for dtype in (torch.float32, torch.float16):
            half = dtype == torch.float16
            rtol, atol = (2e-3, 2e-5) if half else (2e-5, 2e-6)
            eps = config.rms_norm_eps
            for shape in ((1,), (2, 0, 257), (2, 3, 257), (1, 5, config.hidden_size)):
                values = torch.randn(shape, dtype=dtype, device=device)
                weights = torch.randn(shape[-1], dtype=dtype, device=device)
                torch.testing.assert_close(ops.rms_norm(values, weights, eps), eager_norm(values, weights, eps),
                                           rtol=rtol, atol=atol)
            for length, width in ((0, 10), (7, 10), (17, config.head_dim)):
                values = torch.randn((2, 3, length, width), dtype=dtype, device=device)
                tables = rotary_factors(torch.arange(length, device=device), width, config.rope_theta, dtype)
                torch.testing.assert_close(ops.rope(values, *tables), apply_rotary(values, *tables), rtol=rtol, atol=atol)
            for shape in ((), (0, 13), (2, 3, 257), (1, 5, config.intermediate_size)):
                gate = torch.randn(shape, dtype=dtype, device=device)
                up = torch.randn_like(gate)
                torch.testing.assert_close(ops.silu(gate), F.silu(gate), rtol=rtol, atol=atol)
                torch.testing.assert_close(ops.swiglu(gate, up), F.silu(gate) * up, rtol=rtol, atol=atol)
            for values in (
                torch.zeros(1, dtype=dtype, device=device),
                torch.empty(0, 257, dtype=dtype, device=device),
                torch.tensor([[1, 3, 3], [float("nan"), 7, float("nan")]], dtype=dtype, device=device),
                torch.randn((2, config.vocab_size), dtype=dtype, device=device),
            ):
                torch.testing.assert_close(ops.argmax(values), values.argmax(dim=-1), rtol=0, atol=0)
            attention_rtol, attention_atol = (3e-3, 3e-4) if half else (4e-5, 4e-6)
            for batch, heads, kv_heads, queries, keys, width, start in (
                (0, 2, 1, 1, 1, 7, 0),
                (1, 2, 1, 0, 0, 7, 0),
                (2, 4, 2, 3, 5, 7, 1),
                (1, config.num_attention_heads, config.num_key_value_heads, 33, 33, config.head_dim, 0),
                (1, config.num_attention_heads, config.num_key_value_heads, 1, 257, config.head_dim, 256),
            ):
                q, k, v = make_attention(batch, heads, kv_heads, queries, keys, width, dtype, device)
                torch.testing.assert_close(
                    ops.gqa_attention(q, k, v, query_start=start), eager_gqa(q, k, v, start),
                    rtol=attention_rtol, atol=attention_atol,
                )
            print(f"{dtype}: RMSNorm, RoPE, SiLU, SwiGLU, GQA and Argmax match PyTorch")

        test = torch.ones(2, 3, device=device)
        require_raises(ValueError, ops.rms_norm, test, test[0], float("nan"))
        require_raises(ValueError, ops.rope, test, test, test)
        require_raises(ValueError, ops.silu, test.T)
        require_raises(ValueError, ops.swiglu, test, torch.ones(3, 2, device=device))
        require_raises(ValueError, ops.argmax, test[:, :0])
        q, k, v = make_attention(1, 4, 2, 1, 3, 7, torch.float32, device)
        require_raises(ValueError, ops.gqa_attention, q, k, v, query_start=3)
    stream.synchronize()


def benchmark(ops, device, config):
    torch.set_float32_matmul_precision("highest")
    warmup, iterations, trials = 20, 100, 5
    for dtype in (torch.float32, torch.float16):
        for queries, keys in ((1, 257), (129, 129)):
            values = torch.randn((queries, config.hidden_size), dtype=dtype, device=device)
            weights = torch.randn(config.hidden_size, dtype=dtype, device=device)
            gate = torch.randn((queries, config.intermediate_size), dtype=dtype, device=device)
            up = torch.randn_like(gate)
            logits = torch.randn((queries, config.vocab_size), dtype=dtype, device=device)
            q, k, v = make_attention(
                1, config.num_attention_heads, config.num_key_value_heads, queries, keys, config.head_dim, dtype, device,
            )
            start = keys - queries
            eps = config.rms_norm_eps
            tables = rotary_factors(torch.arange(start, keys, device=device), config.head_dim, config.rope_theta, dtype)
            for name, inputs, eager, native in (
                ("rms_norm", values, lambda: eager_norm(values, weights, eps), lambda: ops.rms_norm(values, weights, eps)),
                ("rope", q, lambda: apply_rotary(q, *tables), lambda: ops.rope(q, *tables)),
                ("silu", gate, lambda: F.silu(gate), lambda: ops.silu(gate)),
                ("swiglu", gate, lambda: F.silu(gate) * up, lambda: ops.swiglu(gate, up)),
                ("argmax", logits, lambda: logits.argmax(dim=-1), lambda: ops.argmax(logits)),
                ("gqa", q, lambda: eager_gqa(q, k, v, start), lambda: ops.gqa_attention(q, k, v, query_start=start)),
            ):
                for backend, run in (("torch_eager", eager), ("nanoinfer_cuda", native)):
                    print(json.dumps({
                        "operator": name, "backend": backend, "shape": list(inputs.shape), "dtype": str(dtype),
                        "queries": queries, "keys": keys, "warmup": warmup, "iterations": iterations, "trials": trials,
                        **measure(run, warmup, iterations, trials, cuda=True),
                    }))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("host", "check", "model", "benchmark"))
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
    torch.manual_seed(23)
    print(json.dumps({
        "device": torch.cuda.get_device_name(device), "sm": torch.cuda.get_device_capability(device),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "library": str(args.cuda_library.resolve()),
    }))
    if args.mode == "check":
        check_operators(ops, device, config)
    elif args.mode == "model":
        check_model(ops, device, args.model_dir, transformer=True)
    else:
        benchmark(ops, device, config)


if __name__ == "__main__":
    main()
