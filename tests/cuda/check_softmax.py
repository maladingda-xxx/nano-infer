"""Compare CUDA Softmax with eager PyTorch or benchmark both paths."""

import argparse
import ctypes
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

from nano_infer.cuda import CudaOperators
from nano_infer.reference.config import Qwen2Config
from support import assert_fp16_logits, measure, require_raises


def eager_softmax(scores):
    return F.softmax(scores, dim=-1, dtype=torch.float32).to(scores.dtype)


def check_host(ops):
    require_raises(ValueError, ops.softmax, torch.zeros(2, 3))
    error = ctypes.create_string_buffer(512)
    launch = ops._softmax_last
    for rows, width in ((0, 5), (2, 0)):
        if launch(None, None, rows, width, 4, 0, None, error, len(error)) != 0:
            raise AssertionError("An empty Softmax must succeed without CUDA buffers")
    for args, message in (
        ((None, None, 2, 5, 4), b"distinct CUDA buffers"),
        ((None, None, 0, 5, 1), b"FP32 or FP16"),
        ((1, 2, 2, ctypes.c_size_t(-1).value, 4), b"buffer size exceeds size_t"),
    ):
        if launch(*args, 0, None, error, len(error)) != 1 or message not in error.value:
            raise AssertionError("Softmax argument error did not cross the ABI")
    print("Softmax library loaded, CPU tensors rejected, empty and invalid ABI calls checked")


def compare(ops, scores, rtol, atol):
    actual = ops.softmax(scores)
    expected = eager_softmax(scores)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
    if scores.numel() == 0:
        return 0.0, 0.0

    valid = torch.isfinite(expected).all(dim=-1)
    masked = actual[torch.isneginf(scores) & valid.unsqueeze(-1)]
    torch.testing.assert_close(masked, torch.zeros_like(masked), rtol=0, atol=0)
    sums = actual.float().sum(dim=-1)[valid]
    torch.testing.assert_close(sums, torch.ones_like(sums), rtol=0, atol=rtol)
    max_abs = (actual.float() - expected.float()).abs().nan_to_num(nan=0).max().item()
    row_sum_error = (sums - 1).abs().max().item() if sums.numel() else 0.0
    return max_abs, row_sum_error


def check_operator(ops, device, config):
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        for dtype, rtol, atol in ((torch.float32, 2e-5, 1e-7), (torch.float16, 1e-3, 5e-7)):
            cases = [
                torch.randn(shape, dtype=dtype, device=device)
                for shape in [(1,), (0,), (0, 31), (2, 3, 0), (65537, 3)]
                + [(2, 3, width) for width in (31, 32, 33, 255, 256, 257, 4097)]
            ]
            cases.append(torch.randn(4, 33, dtype=dtype, device=device)[1:])
            cases.append(torch.tensor([
                [10000, 9992, -float("inf")],
                [-10000, -10000, -float("inf")],
                [-float("inf"), -float("inf"), -float("inf")],
                [float("inf"), -1, -float("inf")],
                [1, float("nan"), -float("inf")],
            ], device=device, dtype=dtype))
            length = 129
            scores = torch.randn((1, config.num_attention_heads, length, length), device=device, dtype=dtype)
            mask = torch.ones((length, length), device=device, dtype=torch.bool).triu(1)
            cases.append(scores.masked_fill(mask, -float("inf")))

            errors = [compare(ops, case, rtol, atol) for case in cases]
            max_abs, row_sum_error = map(max, zip(*errors))
            print(f"dtype={dtype} operator_cases={len(cases)} max_abs_error={max_abs:.8g} "
                  f"max_row_sum_error={row_sum_error:.8g}")

        for invalid in (
            torch.zeros((), device=device),
            torch.zeros(2, 3, dtype=torch.int32, device=device),
            torch.zeros(2, 3, device=device).T,
            torch.zeros(2, 3, device=device)._neg_view(),
        ):
            require_raises(ValueError, ops.softmax, invalid)
        with torch.inference_mode(False), torch.enable_grad():
            require_raises(ValueError, ops.softmax, torch.zeros(3, device=device, requires_grad=True))
    stream.synchronize()


def capture(model, ids):
    values = {}

    def save(name):
        def hook(_module, _inputs, output):
            values[name] = output
        return hook

    with ExitStack() as hooks:
        for name, layer in (("first_block", model.model.layers[0]), ("last_block", model.model.layers[-1])):
            hooks.callback(layer.register_forward_hook(save(name)).remove)
        values["logits"] = model(ids)
    return values


def check_model(ops, device, model_dir, *, transformer=False):
    from nano_infer.reference.checkpoint import load_model, read_eos_ids
    from nano_infer.reference.model import greedy_tokens
    from nano_infer.reference.tokenizer import encode_prompt, load_tokenizer

    torch.set_float32_matmul_precision("highest")
    tokenizer = load_tokenizer(model_dir)
    prompts = [encode_prompt(tokenizer, text).to(device) for text in ("什么是 GPU？", "What does a GPU do?")]
    for dtype, rtol, atol in ((torch.float32, 5e-4, 1e-3), (torch.float16, 2e-2, 5e-2)):
        eager = load_model(model_dir, device, dtype)
        eos = read_eos_ids(model_dir, eager.config.vocab_size)
        expected = [(capture(eager, ids), list(greedy_tokens(eager, ids, 8, eos))) for ids in prompts]
        del eager
        mixed = load_model(
            model_dir, device, dtype, embedding=ops.embedding,
            softmax=None if transformer else ops.softmax, operators=ops if transformer else None,
        )
        for index, (ids, (expected_values, expected_tokens)) in enumerate(zip(prompts, expected, strict=True)):
            actual = capture(mixed, ids)
            errors = {}
            for name, output in actual.items():
                target = expected_values[name]
                if name == "logits" and dtype == torch.float16:
                    assert_fp16_logits(output, target)
                elif dtype == torch.float16:
                    # Large FP16 activations propagate absolute error into
                    # near-zero elements of later blocks.
                    scale = max(float(value.abs().max()) for key, value in expected_values.items() if key != "logits")
                    torch.testing.assert_close(
                        output, target, rtol=rtol, atol=max(atol, 2**-10 * scale),
                        msg=lambda msg: f"{dtype} prompt={index} tensor={name}: {msg}",
                    )
                else:
                    torch.testing.assert_close(
                        output, target, rtol=rtol, atol=atol,
                        msg=lambda msg: f"{dtype} prompt={index} tensor={name}: {msg}",
                    )
                errors[name] = (output.float() - target.float()).abs().max().item()
            tokens = list(greedy_tokens(mixed, ids, 8, eos))
            if tokens != expected_tokens:
                raise AssertionError(f"{dtype} prompt={index} greedy token IDs differ: {tokens} != {expected_tokens}")
            print(json.dumps({"dtype": str(dtype), "prompt": index, "max_abs_error": errors, "greedy_tokens": tokens}))
        del mixed


def benchmark(ops, device, config):
    heads = config.num_attention_heads
    warmup, iterations, trials = 20, 200, 5
    for dtype in (torch.float32, torch.float16):
        for queries, keys in ((1, 33), (1, 1025), (129, 129), (512, 512)):
            shape = (1, heads, queries, keys)
            scores = torch.randn(shape, device=device, dtype=dtype)
            if queries == keys:
                mask = torch.ones((queries, keys), device=device, dtype=torch.bool).triu(1)
                scores.masked_fill_(mask, -float("inf"))
            for name, normalize in (("torch_eager", eager_softmax), ("nanoinfer_cuda", ops.softmax)):
                result = measure(lambda: normalize(scores), warmup, iterations, trials, cuda=True)
                print(json.dumps({
                    "case": name, "dtype": str(dtype), "shape": shape, "warmup": warmup,
                    "iterations": iterations, "trials": trials, **result,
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
    torch.manual_seed(17)
    print(json.dumps({
        "device": torch.cuda.get_device_name(device), "sm": torch.cuda.get_device_capability(device),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "library": str(args.cuda_library.resolve()),
    }))
    if args.mode == "check":
        check_operator(ops, device, config)
    elif args.mode == "model":
        check_model(ops, device, args.model_dir)
    else:
        benchmark(ops, device, config)


if __name__ == "__main__":
    main()
