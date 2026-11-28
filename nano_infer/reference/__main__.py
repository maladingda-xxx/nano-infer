"""Generate a Qwen2 continuation from a local checkpoint."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--cuda-library", type=Path, help="Use NanoInfer CUDA embedding from this shared library")
    parser.add_argument("--cuda-softmax", action="store_true", help="Use NanoInfer CUDA attention softmax")
    parser.add_argument("--cuda-transformer", action="store_true", help="Use NanoInfer CUDA transformer operators")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--benchmark", action="store_true", help="Write generation metrics as JSON to stderr")
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("--prompt must contain text")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.device == "cpu" and args.dtype == "float16":
        parser.error("CPU inference requires --dtype float32")
    if args.cuda_library is not None and args.device != "cuda":
        parser.error("--cuda-library requires --device cuda")
    if args.cuda_softmax and args.cuda_library is None:
        parser.error("--cuda-softmax requires --cuda-library")
    if args.cuda_transformer and args.cuda_library is None:
        parser.error("--cuda-transformer requires --cuda-library")

    try:
        import torch
        from safetensors import SafetensorError

        from .checkpoint import load_model, read_eos_ids
        from .model import greedy_tokens
        from .tokenizer import encode_prompt, load_tokenizer
    except ImportError as error:
        parser.exit(1, f"Cannot import reference dependencies: {error}. See docs/development/pytorch-reference.md.\n")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.exit(1, "CUDA is unavailable. Run in a WSL terminal that can access the NVIDIA GPU.\n")
    try:
        embedding = None
        softmax = None
        operators = None
        if args.cuda_library is not None:
            from nano_infer.cuda import CudaOperators

            operators = CudaOperators(args.cuda_library)
            embedding = operators.embedding
            if args.cuda_softmax:
                softmax = operators.softmax
        tokenizer = load_tokenizer(args.model_dir)
        prompt = encode_prompt(tokenizer, args.prompt).to(device)
        model = load_model(
            args.model_dir, device, getattr(torch, args.dtype), embedding=embedding, softmax=softmax,
            operators=operators if args.cuda_transformer else None,
        )
        eos_ids = read_eos_ids(args.model_dir, model.config.vocab_size)
        tokens = greedy_tokens(model, prompt, args.max_new_tokens, eos_ids)
        if args.benchmark:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            first_token = next(tokens)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            first_end = perf_counter()
            output = [first_token, *tokens]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            end = perf_counter()
        else:
            output = list(tokens)
        print(tokenizer.decode(output, skip_special_tokens=True))
        if args.benchmark:
            decode_s = end - first_end
            metrics = {
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "dtype": args.dtype,
                "input_tokens": prompt.shape[1],
                "output_tokens": len(output),
                "first_token_ms": (first_end - start) * 1000,
                "decode_tokens_per_second": (len(output) - 1) / decode_s if len(output) > 1 else None,
                "peak_allocated_vram_bytes": (
                    torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
                ),
            }
            print(json.dumps(metrics, sort_keys=True), file=sys.stderr)
    except (OSError, ValueError, RuntimeError, IndexError, SafetensorError) as error:
        parser.exit(1, f"Reference inference failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
