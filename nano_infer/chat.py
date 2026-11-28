"""Chat with the local Qwen checkpoint using the CPU Reference."""

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path


# The Reference materializes attention scores for the entire prefix on each step.
CONTEXT_LIMIT = 1024
Reply = Callable[[list[dict[str, str]]], str]


def load_reference_chat(model_dir: Path, max_new_tokens: int) -> Reply:
    import torch
    from safetensors import SafetensorError

    from .reference.checkpoint import load_model, read_eos_ids
    from .reference.model import greedy_tokens
    from .reference.tokenizer import encode_messages, load_tokenizer

    tokenizer = load_tokenizer(model_dir)
    try:
        model = load_model(model_dir, torch.device("cpu"), torch.float32)
    except SafetensorError as error:
        raise ValueError(f"Could not read {model_dir / 'model.safetensors'}: {error}") from error
    eos_ids = read_eos_ids(model_dir, model.config.vocab_size)
    context_limit = min(CONTEXT_LIMIT, model.config.max_position_embeddings)

    def reply(messages: list[dict[str, str]]) -> str:
        prompt = encode_messages(tokenizer, messages)
        input_tokens = prompt.shape[1]
        if input_tokens + max_new_tokens > context_limit:
            raise ValueError(
                f"输入有 {input_tokens} 个 token，加上预留的 {max_new_tokens} 个生成 token，"
                f"超过本轮上限 {context_limit}。请缩短输入或输入 /reset 清空历史。",
            )
        tokens = list(greedy_tokens(model, prompt, max_new_tokens, eos_ids))
        return tokenizer.decode(tokens, skip_special_tokens=True)

    return reply


def run_chat(reply: Reply) -> None:
    messages: list[dict[str, str]] = []
    print("输入问题后按回车。/reset 清空历史，/exit 退出。", flush=True)
    while True:
        try:
            prompt = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not prompt:
            continue
        if prompt == "/exit":
            return
        if prompt == "/reset":
            messages.clear()
            print("已开启新对话。", flush=True)
            continue

        pending = [*messages, {"role": "user", "content": prompt}]
        try:
            answer = reply(pending)
        except ValueError as error:
            print(error, file=sys.stderr, flush=True)
        except KeyboardInterrupt:
            print("\n已取消本轮生成。", flush=True)
        else:
            print(f"AI > {answer or '（模型没有生成可显示的文字）'}", flush=True)
            messages = [*pending, {"role": "assistant", "content": answer}]


def main() -> int:
    parser = argparse.ArgumentParser(prog="./chat.sh", description=__doc__)
    default_model = os.environ.get("NANOINFER_QWEN_MODEL") or "/mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct"
    parser.add_argument("--model-dir", type=Path, default=default_model, help="Local checkpoint directory")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Maximum new tokens per reply (default: 64)")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens < CONTEXT_LIMIT:
        parser.error(f"--max-new-tokens must be between 1 and {CONTEXT_LIMIT - 1}")
    for name in ("config.json", "model.safetensors"):
        path = args.model_dir / name
        if not path.is_file():
            parser.error(f"找不到本地模型文件 {path}。请用 --model-dir 指定模型目录。")

    try:
        print(f"NanoInfer · {args.model_dir.resolve().name} · CPU FP32\n正在加载本地模型…", flush=True)
        run_chat(load_reference_chat(args.model_dir, args.max_new_tokens))
    except ImportError as error:
        parser.exit(1, f"Reference dependencies are unavailable: {error}. See docs/development/pytorch-reference.md.\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Chat failed: {error}\n")
    except KeyboardInterrupt:
        print()
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
