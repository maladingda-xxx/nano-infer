"""Drive the native GPU Qwen engine with a persistent KV cache over a JSON protocol."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
from pathlib import Path

from .reference.tokenizer import load_tokenizer


class NativeChatError(RuntimeError):
    """Raised when the native GPU chat process rejects a request or exits."""


class NativeChatSession:
    """One resident native process that keeps its KV cache across chat turns."""

    def __init__(
        self,
        binary: Path,
        model_dir: Path,
        *,
        dtype: str = "fp16",
        context: int = 2048,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int = 0,
        tokenizer=None,
    ) -> None:
        if dtype not in ("fp16", "fp32", "bf16"):
            raise ValueError("Native chat dtype must be fp16, fp32 or bf16")
        if type(context) is not int or context < 1:
            raise ValueError("Native chat context must be a positive integer")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Native chat max_new_tokens must be a positive integer")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be a finite nonnegative number")
        if type(top_k) is not int or top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if type(top_p) not in (int, float) or not 0 < top_p <= 1:
            raise ValueError("top_p must be greater than 0 and at most 1")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        binary = Path(binary)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise FileNotFoundError(f"Native chat binary is missing or not executable: {binary}")

        self.binary = binary
        self.model_dir = Path(model_dir)
        self.dtype = dtype
        self.context = context
        self.max_new_tokens = max_new_tokens
        self.temperature = float(temperature)
        self.top_k = top_k
        self.top_p = float(top_p)
        self.seed = seed
        self.tokenizer = tokenizer or load_tokenizer(self.model_dir)
        self.last_metrics: dict | None = None
        self.cache_bytes = 0
        self.workspace_bytes = 0
        self._process: subprocess.Popen | None = None
        self._start()

    def _start(self) -> None:
        command = [
            str(self.binary), "chat", str(self.model_dir), self.dtype, "--context", str(self.context),
        ]
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="strict",
            bufsize=1,
            start_new_session=True,
        )
        try:
            line = self._read_line()
            try:
                ready = json.loads(line)
            except json.JSONDecodeError as error:
                raise NativeChatError(f"原生 GPU 进程返回了无效的启动信息：{line.strip()}") from error
            if not isinstance(ready, dict) or not ready.get("ready"):
                raise NativeChatError(f"原生 GPU 进程启动失败：{ready}")
        except BaseException:
            self.close()
            raise
        self.context = int(ready.get("context", self.context))
        self.cache_bytes = int(ready.get("cache_bytes", 0))
        self.workspace_bytes = int(ready.get("workspace_bytes", 0))

    def _read_line(self) -> str:
        process = self._process
        if process is None or process.stdout is None:
            raise NativeChatError("原生 GPU 进程尚未启动")
        line = process.stdout.readline()
        if not line:
            code = process.poll()
            raise NativeChatError(f"原生 GPU 进程已退出（退出码 {code}）")
        return line

    def _read_event(self) -> dict:
        line = self._read_line()
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise NativeChatError(f"原生 GPU 进程返回了无效的 JSON：{line.strip()}") from error
        if not isinstance(event, dict):
            raise NativeChatError(f"原生 GPU 进程返回了非对象事件：{line.strip()}")
        return event

    def _write(self, line: str) -> None:
        process = self._process
        if process is None or process.stdin is None or process.poll() is not None:
            raise NativeChatError("原生 GPU 进程不可用")
        try:
            process.stdin.write(line + "\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as error:
            raise NativeChatError(f"无法向原生 GPU 进程发送请求：{error}") from error

    def _encode(self, messages: list[dict[str, str]]) -> list[int]:
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=False,
            )
        except TypeError as error:
            raise ValueError(f"本轮分词失败（{error}）。请重新输入或粘贴消息。") from error
        if hasattr(prompt, "tolist"):
            prompt = prompt.tolist()
        if prompt and isinstance(prompt[0], (list, tuple)):
            prompt = list(prompt[0])
        return [int(token) for token in prompt]

    def _request_cancel(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            try:
                os.kill(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass

    def _drain_cancel(self) -> None:
        try:
            while True:
                event = self._read_event()
                if "error" in event or event.get("done"):
                    if event.get("done"):
                        self.last_metrics = event
                    return
        except (NativeChatError, OSError):
            return

    def reply(self, messages: list[dict[str, str]], *, max_new_tokens: int | None = None) -> str:
        """Send one full conversation and return the decoded assistant reply."""
        limit = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        if type(limit) is not int or limit < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        prompt = self._encode(messages)
        if not prompt:
            raise ValueError("Chat template produced an empty prompt")
        if len(prompt) + limit - 1 > self.context:
            raise ValueError(
                f"输入已有 {len(prompt)} 个 token，加上最多 {limit} 个生成 token，"
                f"超过 GPU KV cache 的 {self.context} 上下文上限。请缩短输入或输入 /reset 清空历史。",
            )
        payload = " ".join(str(token) for token in prompt)
        self._write(
            f"gen {limit} {self.temperature} {self.top_k} {self.top_p} {self.seed} {len(prompt)} {payload}",
        )
        tokens: list[int] = []
        try:
            while True:
                event = self._read_event()
                if "error" in event:
                    raise NativeChatError(str(event["error"]))
                if "token" in event:
                    tokens.append(int(event["token"]))
                if event.get("done"):
                    self.last_metrics = event
                    if "tokens" in event:
                        tokens = [int(token) for token in event["tokens"]]
                    break
        except KeyboardInterrupt:
            self._request_cancel()
            self._drain_cancel()
            raise
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def reset(self) -> None:
        """Drop the resident KV cache and conversation tokens."""
        self._write("reset")
        while True:
            event = self._read_event()
            if "error" in event:
                raise NativeChatError(str(event["error"]))
            if event.get("reset"):
                self.last_metrics = None
                return

    def metrics_line(self) -> str:
        metrics = self.last_metrics
        if not metrics:
            return ""
        decode_rate = metrics.get("decode_tokens_per_second")
        rate = f"{float(decode_rate):.0f} tok/s" if decode_rate else "n/a"
        return (
            f"[GPU {self.dtype.upper()} · 复用 {metrics.get('reused', 0)} tokens · "
            f"首 token {float(metrics.get('ttft_ms', 0)) / 1000:.2f} s · {rate}]"
        )

    def close(self) -> None:
        process = self._process
        if process is None:
            return
        self._process = None
        try:
            if process.poll() is None and process.stdin is not None:
                process.stdin.write("exit\n")
                process.stdin.flush()
                process.wait(timeout=5)
        except (BrokenPipeError, OSError, ValueError, subprocess.TimeoutExpired):
            process.kill()
            process.wait()
        finally:
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def __enter__(self) -> NativeChatSession:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
