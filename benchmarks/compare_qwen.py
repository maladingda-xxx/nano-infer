"""Collect comparable single-request Qwen latency samples and token IDs."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import time
from pathlib import Path

import torch

from nano_infer.native import run_native
from nano_infer.reference.checkpoint import load_model
from nano_infer.reference.config import Qwen2Config
from nano_infer.reference.tokenizer import encode_prompt, load_tokenizer


def revision():
    result = subprocess.run(("git", "rev-parse", "HEAD"), capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def measure_torch(forward, ids, count):
    prefix = ids
    result = []
    if ids.is_cuda:
        torch.cuda.synchronize(ids.device)
        torch.cuda.reset_peak_memory_stats(ids.device)
    start = time.perf_counter()
    first = start
    for index in range(count):
        token = forward(prefix)[:, -1].argmax(dim=-1, keepdim=True)
        result.append(token.item())
        if index == 0:
            first = time.perf_counter()
        if index + 1 < count:
            prefix = torch.cat((prefix, token), dim=-1)
    end = time.perf_counter()
    return {
        "tokens": result, "ttft_ms": (first - start) * 1000,
        "tpot_ms": (end - first) * 1000 / (count - 1) if count > 1 else None,
        "decode_tokens_per_second": (count - 1) / (end - first) if count > 1 else None,
        "wall_ms": (end - start) * 1000,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(ids.device) if ids.is_cuda else None,
    }


def report(name, measurements, *, warmup, scope, count):
    for index, data in enumerate(measurements):
        if len(data["tokens"]) != count:
            raise AssertionError(f"{name} did not generate the fixed output length")
        print(json.dumps({"record": "trial", "backend": name, "trial": index + 1, "warmup": warmup,
                          "scope": scope, **data}), flush=True)
    latencies = sorted(data["ttft_ms"] for data in measurements)
    print(json.dumps({
        "record": "summary", "backend": name, "trials": len(latencies), "ttft_p50_ms": statistics.median(latencies),
        "ttft_p95_ms": latencies[math.ceil(len(latencies) * 0.95) - 1],
        "ttft_p99_ms": latencies[math.ceil(len(latencies) * 0.99) - 1],
        "deterministic_ids": all(data["tokens"] == measurements[0]["tokens"] for data in measurements),
    }), flush=True)
    return measurements[0]["tokens"]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--binary", type=Path, help="Include native cached and uncached CUDA trials")
    parser.add_argument("--prompt", default="什么是 GPU？")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.tokens < 1 or args.warmup < 0 or args.trials < 1 or not args.prompt.strip():
        parser.error("Provide a prompt, positive token and trial counts and nonnegative warm-up")
    if args.device == "cpu" and (args.binary is not None or args.dtype != "fp32"):
        parser.error("CPU comparisons use FP32 PyTorch and Transformers")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.exit(1, "CUDA is unavailable in this process\n")

    from transformers import AutoModelForCausalLM, __version__ as transformers_version

    config = Qwen2Config.from_file(args.model_dir / "config.json")
    dtype = torch.float32 if args.dtype == "fp32" else torch.float16
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    ids = encode_prompt(load_tokenizer(args.model_dir), args.prompt).to(device)
    prompt_tokens = ids[0].tolist()
    if len(prompt_tokens) + args.tokens > config.max_position_embeddings:
        parser.error("Prompt and output exceed the context window")
    with (args.model_dir / "model.safetensors").open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    print(json.dumps({
        "record": "environment", "git_revision": revision(), "device": args.device,
        "gpu": torch.cuda.get_device_name(device) if ids.is_cuda else None,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "transformers": transformers_version,
        "checkpoint_sha256": fingerprint, "prompt_ids": prompt_tokens, "dtype": args.dtype,
        "output_tokens": args.tokens, "sampling": "greedy", "ignore_eos": True,
    }), flush=True)

    selected = {}
    reference = load_model(args.model_dir, device, dtype)
    for _ in range(args.warmup):
        measure_torch(lambda tokens: reference(tokens, last_only=True), ids, args.tokens)
    selected["torch_reference"] = report(
        "torch_reference", [measure_torch(lambda tokens: reference(tokens, last_only=True), ids, args.tokens)
                            for _ in range(args.trials)],
        warmup=args.warmup, scope="resident_model_full_prefix", count=args.tokens,
    )
    del reference
    if ids.is_cuda:
        torch.cuda.empty_cache()

    oracle = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=dtype, attn_implementation="eager", local_files_only=True,
        trust_remote_code=False, use_safetensors=True,
    ).to(device).eval()
    def hf_forward(tokens):
        return oracle(tokens, use_cache=False, logits_to_keep=1).logits

    for _ in range(args.warmup):
        measure_torch(hf_forward, ids, args.tokens)
    selected["transformers_eager"] = report(
        "transformers_eager", [measure_torch(hf_forward, ids, args.tokens) for _ in range(args.trials)],
        warmup=args.warmup, scope="resident_model_full_prefix", count=args.tokens,
    )
    del oracle
    if ids.is_cuda:
        torch.cuda.empty_cache()

    if args.binary is not None:
        for mode, name in (("generate", "native_uncached"), ("generate-cached", "native_cached")):
            observations = []
            for _ in range(args.trials):
                result = run_native(args.binary, args.model_dir, prompt_tokens, mode, args.dtype,
                                    str(args.tokens), "--ignore-eos")
                observations.append({**json.loads(result.stderr), "tokens": json.loads(result.stdout)})
            selected[name] = report(
                name, observations, warmup=0, scope="new_process_inference_after_load_and_reserve", count=args.tokens,
            )
    oracle_ids = selected["transformers_eager"]
    print(json.dumps({"record": "correctness", "matches_transformers_greedy_ids": {
        name: tokens == oracle_ids for name, tokens in selected.items()
    }}), flush=True)


if __name__ == "__main__":
    main()
