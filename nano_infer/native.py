"""Tokenize locally and run the independent C++/CUDA Qwen engine."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_native(binary: Path, model_dir: Path, ids: list[int], mode: str, dtype: str, *args: str):
    return subprocess.run(
        [binary.resolve(), mode, model_dir.resolve(), dtype, *args],
        input=(" ".join(map(str, ids)) + "\n").encode(), capture_output=True, check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp16")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--uncached", action="store_true", help="Recompute the whole prefix at each step")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if not args.prompt.strip() or args.max_new_tokens < 1:
        parser.error("Provide a nonempty prompt and a positive token limit")

    try:
        from .reference.tokenizer import encode_prompt, load_tokenizer

        tokenizer = load_tokenizer(args.model_dir)
        ids = encode_prompt(tokenizer, args.prompt)[0].tolist()
        mode = "generate" if args.uncached else "generate-cached"
        result = run_native(args.binary, args.model_dir, ids, mode, args.dtype, str(args.max_new_tokens))
        print(tokenizer.decode(json.loads(result.stdout), skip_special_tokens=True))
        if args.benchmark:
            print(result.stderr.decode().strip(), file=sys.stderr)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"Native generation failed: {error.stderr.decode(errors='replace').strip()}\n")
    except (OSError, ImportError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Native client failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
