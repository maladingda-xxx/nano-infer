"""Chat with the local Qwen checkpoint on the native GPU engine or CPU Reference."""

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Protocol


# The CPU Reference materializes attention scores for the entire prefix on each step.
CONTEXT_LIMIT = 1024
NATIVE_CONTEXT_LIMIT = 2048
DEFAULT_MODEL_DIRS = (
    Path("/mnt/e/NanoInfer/models/Qwen2.5-1.5B-Instruct"),
    Path("/mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct"),
)
Reply = Callable[[list[dict[str, str]]], str]


def default_model_dir() -> Path:
    """Prefer the 1.5B checkpoint and fall back to the 0.5B one."""
    override = os.environ.get("NANOINFER_QWEN_MODEL")
    if override:
        return Path(override)
    for candidate in DEFAULT_MODEL_DIRS:
        if (candidate / "model.safetensors").is_file():
            return candidate
    return DEFAULT_MODEL_DIRS[-1]


def resolve_dtype(model_dir: Path, dtype: str) -> str:
    """Select BF16 for checkpoints whose MLP intermediates overflow FP16.

    Qwen2.5-1.5B keeps its residual stream below the FP16 range but its MLP
    intermediates exceed it, so both the PyTorch Reference and Hugging Face
    produce NaN in FP16. BF16 shares FP32's exponent range and matches the
    checkpoint's native precision, so hidden widths above 1024 default to it.
    The 0.5B checkpoint (hidden 896) stays on FP16.
    """
    if dtype != "auto":
        return dtype
    try:
        config = json.loads((model_dir / "config.json").read_text())
        hidden = int(config["hidden_size"])
    except (OSError, ValueError, TypeError, KeyError):
        return "bf16"
    return "fp16" if 0 < hidden <= 1024 else "bf16"


class ChatSession(Protocol):
    cache_bytes: int
    workspace_bytes: int

    def reply(self, messages: list[dict[str, str]]) -> str: ...

    def reset(self) -> None: ...

    def close(self) -> None: ...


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
        try:
            prompt = encode_messages(tokenizer, messages)
        except TypeError as error:
            raise ValueError(f"本轮分词失败（{error}）。请重新输入或粘贴消息。") from error
        input_tokens = prompt.shape[1]
        if input_tokens + max_new_tokens > context_limit:
            raise ValueError(
                f"输入有 {input_tokens} 个 token，加上预留的 {max_new_tokens} 个生成 token，"
                f"超过本轮上限 {context_limit}。请缩短输入或输入 /reset 清空历史。",
            )
        tokens = list(greedy_tokens(model, prompt, max_new_tokens, eos_ids))
        return tokenizer.decode(tokens, skip_special_tokens=True)

    return reply


def load_native_chat(
    binary: Path,
    model_dir: Path,
    *,
    dtype: str,
    context: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    seed: int,
) -> ChatSession:
    from .native_chat import NativeChatSession

    return NativeChatSession(
        binary,
        model_dir,
        dtype=dtype,
        context=context,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
    )


def run_chat(
    reply: Reply,
    reset: Callable[[], None] | None = None,
    close: Callable[[], None] | None = None,
    after_reply: Callable[[], None] | None = None,
) -> None:
    messages: list[dict[str, str]] = []
    print("输入问题后按回车。/reset 清空历史，/exit 退出。", flush=True)
    try:
        while True:
            try:
                prompt = input("你 > ").strip()
                # WSL stdin may retain malformed bytes as surrogate code points.
                prompt.encode("utf-8")
            except UnicodeError:
                print(
                    "本轮输入含有无效的 UTF-8 字节，已丢弃本轮输入。"
                    "若反复出现，请确认终端编码为 UTF-8 并执行 stty iutf8 后重试。",
                    file=sys.stderr, flush=True,
                )
                continue
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not prompt:
                continue
            if prompt == "/exit":
                return
            if prompt == "/reset":
                messages.clear()
                if reset is not None:
                    try:
                        reset()
                    except (OSError, RuntimeError, ValueError) as error:
                        print(f"清空 GPU KV cache 失败：{error}", file=sys.stderr, flush=True)
                        continue
                print("已开启新对话。", flush=True)
                continue

            pending = [*messages, {"role": "user", "content": prompt}]
            try:
                answer = reply(pending)
            except ValueError as error:
                print(error, file=sys.stderr, flush=True)
            except RuntimeError as error:
                print(f"本轮生成失败：{error}", file=sys.stderr, flush=True)
            except KeyboardInterrupt:
                print("\n已取消本轮生成。", flush=True)
            else:
                print(f"AI > {answer or '（模型没有生成可显示的文字）'}", flush=True)
                messages = [*pending, {"role": "assistant", "content": answer}]
                if after_reply is not None:
                    after_reply()
    finally:
        if close is not None:
            try:
                close()
            except (OSError, RuntimeError) as error:
                print(f"关闭原生 GPU 进程失败：{error}", file=sys.stderr, flush=True)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="./chat.sh", description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=default_model_dir(),
        help="Local checkpoint directory (default: 1.5B when present, otherwise 0.5B)",
    )
    parser.add_argument(
        "--backend", choices=("native", "cpu"), default=os.environ.get("NANOINFER_CHAT_BACKEND", "native"),
        help="Use the native GPU engine with KV cache or the CPU Reference (default: native)",
    )
    parser.add_argument("--binary", type=Path, help="Native qwen_chat executable")
    parser.add_argument(
        "--dtype", choices=("auto", "fp16", "fp32", "bf16"), default="auto",
        help="Native weight precision; auto uses FP16 up to hidden 1024 and BF16 above",
    )
    parser.add_argument("--context", type=int, default=NATIVE_CONTEXT_LIMIT, help="Native KV cache capacity")
    parser.add_argument("--max-new-tokens", type=int, help="Maximum new tokens per reply")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature; 0 selects greedily")
    parser.add_argument("--top-k", type=int, default=0, help="Native sampling top-k; 0 keeps all tokens")
    parser.add_argument("--top-p", type=float, default=1.0, help="Native nucleus sampling threshold")
    parser.add_argument("--seed", type=int, default=0, help="Native sampling seed")
    parser.add_argument("--metrics", action="store_true", help="Print cache reuse and decode metrics per turn")
    args = parser.parse_args(argv)
    args.dtype = resolve_dtype(args.model_dir, args.dtype)
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.max_new_tokens is None:
        args.max_new_tokens = 256 if args.backend == "native" else 64
    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be positive")
    if args.backend == "cpu" and args.max_new_tokens >= CONTEXT_LIMIT:
        raise SystemExit(f"--max-new-tokens must be below {CONTEXT_LIMIT} for the CPU Reference")
    if args.backend == "native":
        if args.binary is None:
            raise SystemExit("--binary is required for the native GPU backend; chat.sh discovers or builds it")
        if args.context < 1:
            raise SystemExit("--context must be positive")
        if args.max_new_tokens > args.context:
            raise SystemExit("--max-new-tokens must not exceed --context")
        if not 0 <= args.temperature <= 2 or args.temperature != args.temperature:
            raise SystemExit("--temperature must be between 0 and 2")
        if args.top_k < 0:
            raise SystemExit("--top-k must be nonnegative")
        if not 0 < args.top_p <= 1:
            raise SystemExit("--top-p must be greater than 0 and at most 1")
        if args.seed < 0:
            raise SystemExit("--seed must be nonnegative")
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        path = args.model_dir / name
        if not path.is_file():
            raise SystemExit(f"找不到本地模型文件 {path}。请用 --model-dir 指定模型目录。")

    try:
        model_name = args.model_dir.resolve().name
        if args.backend == "native":
            print(
                f"NanoInfer · {model_name} · GPU {args.dtype.upper()} · "
                f"KV cache {args.context} tokens\n正在加载本地 GPU 模型…",
                flush=True,
            )
            session = load_native_chat(
                args.binary, args.model_dir,
                dtype=args.dtype, context=args.context, max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, seed=args.seed,
            )
            print(f"已就绪 · KV cache {session.cache_bytes / (1 << 20):.1f} MiB", flush=True)
            after_reply = None
            if args.metrics:
                after_reply = lambda: print(session.metrics_line(), file=sys.stderr, flush=True)
            run_chat(session.reply, session.reset, session.close, after_reply)
        else:
            print(f"NanoInfer · {model_name} · CPU FP32\n正在加载本地模型…", flush=True)
            run_chat(load_reference_chat(args.model_dir, args.max_new_tokens))
    except ImportError as error:
        raise SystemExit(f"Reference dependencies are unavailable: {error}. See docs/development/pytorch-reference.md.") from error
    except KeyboardInterrupt:
        print()
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Chat failed: {error}") from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
