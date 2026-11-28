"""Check CUDA Embedding against PyTorch or benchmark it with CUDA events."""

import argparse
import ctypes
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn.functional import embedding

from nano_infer.cuda import CudaOperators
from nano_infer.reference.config import Qwen2Config


def require_raises(error_type, fn, *args):
    try:
        fn(*args)
    except error_type:
        return
    raise AssertionError(f"Expected {error_type.__name__}")


def check_operator(ops, device):
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        for dtype, bits in ((torch.float32, torch.int32), (torch.float16, torch.int16), (torch.bfloat16, torch.int16)):
            for width in (1, 257, 896):
                weights = torch.randn(19, width, device=device, dtype=dtype)
                weights[0, 0] = -0.0
                weights[-1, -1] = float("nan")
                for token_dtype in (torch.int32, torch.int64):
                    for tokens in (
                        torch.tensor(0, device=device, dtype=token_dtype),
                        torch.empty((2, 0), device=device, dtype=token_dtype),
                        torch.tensor([[18, 0, 18], [3, 1, 9]], device=device, dtype=token_dtype),
                    ):
                        actual = ops.embedding(tokens, weights)
                        expected = embedding(tokens, weights)
                        if not torch.equal(actual.view(bits), expected.view(bits)):
                            raise AssertionError(f"Embedding bits differ for {dtype}, {token_dtype}, {width}, {tokens.shape}")
        weights = torch.randn(5, 3, device=device)
        tokens = torch.arange(65537, device=device).remainder(5)
        torch.testing.assert_close(ops.embedding(tokens, weights), embedding(tokens, weights), rtol=0, atol=0)
        for value in (-1, 5, 1 << 40):
            require_raises(IndexError, ops.embedding, torch.tensor([value], device=device), weights)
        require_raises(ValueError, ops.embedding, tokens[:4].reshape(2, 2).T, weights)
        require_raises(ValueError, ops.embedding, tokens, weights.T)
    print("Embedding matches PyTorch bit for bit on a nondefault stream")


def capture(model, ids):
    values = []
    hook = model.model.embed_tokens.register_forward_hook(lambda _module, _inputs, output: values.append(output))
    try:
        logits = model(ids)
    finally:
        hook.remove()
    (embeddings,) = values
    return embeddings, logits


def check_model(ops, device, model_dir):
    from nano_infer.reference.checkpoint import load_model, read_eos_ids
    from nano_infer.reference.model import greedy_tokens
    from nano_infer.reference.tokenizer import encode_prompt, load_tokenizer

    tokenizer = load_tokenizer(model_dir)
    prompts = [encode_prompt(tokenizer, text).to(device) for text in ("什么是 GPU？", "What does a GPU do?")]
    for dtype in (torch.float32, torch.float16):
        eager = load_model(model_dir, device, dtype)
        eos = read_eos_ids(model_dir, eager.config.vocab_size)
        expected = [(capture(eager, ids), list(greedy_tokens(eager, ids, 8, eos))) for ids in prompts]
        del eager
        mixed = load_model(model_dir, device, dtype, embedding=ops.embedding)
        for index, (ids, ((embed_ref, logits_ref), tokens_ref)) in enumerate(zip(prompts, expected, strict=True)):
            embed, logits = capture(mixed, ids)
            torch.testing.assert_close(embed, embed_ref, rtol=0, atol=0)
            torch.testing.assert_close(logits, logits_ref, rtol=0, atol=0)
            tokens = list(greedy_tokens(mixed, ids, 8, eos))
            if tokens != tokens_ref:
                raise AssertionError(f"Greedy tokens differ for {dtype}, prompt {index}")
            print(f"dtype={dtype} prompt={index} embedding_max_error=0 logits_max_error=0 greedy_tokens={tokens}")
        del mixed


def measure(run, warmup, iterations, trials, cuda):
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    elapsed_us = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(trials):
        if cuda:
            start.record()
        else:
            begin = perf_counter()
        for _ in range(iterations):
            run()
        if cuda:
            end.record()
            end.synchronize()
            total_us = start.elapsed_time(end) * 1000
        else:
            torch.cuda.synchronize()
            total_us = (perf_counter() - begin) * 1_000_000
        elapsed_us.append(total_us / iterations)
    return {"median_us": median(elapsed_us), "trial_us": elapsed_us}


def benchmark(ops, device, model_dir):
    config = Qwen2Config.from_file(model_dir / "config.json")
    width = config.hidden_size
    warmup, iterations, trials = 20, 200, 5
    for dtype in (torch.float32, torch.float16):
        weights = torch.randn(config.vocab_size, width, device=device, dtype=dtype)
        for count in (1, 17, 128, 512):
            tokens = torch.randint(config.vocab_size, (count,), device=device)
            output = torch.empty((count, width), device=device, dtype=dtype)
            invalid = torch.empty((), device=device, dtype=torch.int32)
            operations = (
                ("torch_preallocated", "event", lambda: torch.index_select(weights, 0, tokens, out=output)),
                ("cuda_preallocated", "event", lambda: ops._enqueue_embedding(tokens, weights, output, invalid)),
                ("torch_embedding", "wall", lambda: embedding(tokens, weights)),
                ("cuda_embedding_checked", "wall", lambda: ops.embedding(tokens, weights)),
            )
            for name, clock, run in operations:
                print(json.dumps({
                    "case": name, "clock": clock, "dtype": str(dtype), "tokens": count,
                    "width": width, "vocab": config.vocab_size, "warmup": warmup,
                    "iterations": iterations, "trials": trials,
                    **measure(run, warmup, iterations, trials, cuda=clock == "event"),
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
        require_raises(ValueError, ops.embedding, torch.tensor([0]), torch.zeros(1, 1))
        error = ctypes.create_string_buffer(512)
        status = ops._embedding(None, None, None, None, 1, 1, 1, 4, 8, 0, None, error, len(error))
        if status != 1 or b"valid CUDA buffers" not in error.value:
            raise AssertionError("Native argument error did not cross the ABI")
        print("Shared library loaded, CPU tensors rejected and native argument errors returned")
        return
    if args.model_dir is None:
        parser.error("--model-dir is required for GPU verification and benchmarking")
    if not torch.cuda.is_available():
        parser.exit(1, "CUDA is unavailable in this process\n")

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(17)
    print(json.dumps({
        "device": torch.cuda.get_device_name(device), "sm": torch.cuda.get_device_capability(device),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "library": str(args.cuda_library.resolve()),
    }))
    if args.mode == "check":
        check_operator(ops, device)
        check_model(ops, device, args.model_dir)
    else:
        benchmark(ops, device, args.model_dir)


if __name__ == "__main__":
    main()
