import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nano_infer.chat import default_model_dir, load_reference_chat, resolve_dtype, run_chat
from nano_infer.native_chat import NativeChatSession


class StubTokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        return [1, 2] + [65] * sum(len(message["content"]) for message in messages)

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(token) for token in tokens)


FAKE_NATIVE_CHAT = """#!/usr/bin/env python3
import json
import sys

print(json.dumps({"ready": True, "context": 64, "cache_bytes": 1024, "workspace_bytes": 2048}), flush=True)
cached = []
for line in sys.stdin:
    parts = line.split()
    if not parts:
        continue
    if parts[0] == "exit":
        break
    if parts[0] == "reset":
        cached.clear()
        print(json.dumps({"reset": True}), flush=True)
        continue
    if parts[0] != "gen":
        continue
    limit = int(parts[1])
    count = int(parts[6])
    prompt = [int(value) for value in parts[7:7 + count]]
    reused = 0
    while reused < min(len(cached), len(prompt)) and cached[reused] == prompt[reused]:
        reused += 1
    generated = [65, 66][:limit]
    cached[:] = prompt + generated[:-1]
    for token in generated:
        print(json.dumps({"token": token}), flush=True)
    print(json.dumps({
        "done": True, "tokens": generated, "reused": reused, "prompt_tokens": len(prompt),
        "generated_tokens": len(generated), "cache_length": len(cached), "finish": "length",
        "ttft_ms": 1.5, "decode_ms": 2.0, "tpot_ms": 2.0, "decode_tokens_per_second": 500.0,
        "cache_bytes": 1024, "workspace_bytes": 2048, "reset": False,
    }), flush=True)
"""


class ChatTest(unittest.TestCase):
    def test_rejected_and_cancelled_turns_preserve_history_until_reset(self):
        requests = []

        def reply(messages):
            requests.append(messages)
            prompt = messages[-1]["content"]
            if prompt == "Too long":
                raise ValueError("Context limit reached")
            if prompt == "Interrupt":
                raise KeyboardInterrupt
            return "Reply"

        prompts = [" ", "First", "Too long", "Interrupt", "Follow-up", "/reset", "New", "/exit"]
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch("builtins.input", side_effect=prompts), redirect_stdout(stdout), redirect_stderr(stderr):
            run_chat(reply)

        first_turn = [{"role": "user", "content": "First"}, {"role": "assistant", "content": "Reply"}]
        self.assertEqual(requests, [
            first_turn[:1],
            [*first_turn, {"role": "user", "content": "Too long"}],
            [*first_turn, {"role": "user", "content": "Interrupt"}],
            [*first_turn, {"role": "user", "content": "Follow-up"}],
            [{"role": "user", "content": "New"}],
        ])
        self.assertEqual(stdout.getvalue().count("AI > Reply"), 3)
        self.assertIn("已取消本轮生成", stdout.getvalue())
        self.assertIn("已开启新对话", stdout.getvalue())
        self.assertIn("Context limit reached", stderr.getvalue())

    def test_invalid_stdin_bytes_can_be_retried_after_reset(self):
        requests = []

        def reply(messages):
            requests.append(messages)
            return "收到"

        invalid_bytes = "在0-30之间随机输生成一个数字".encode("utf-8") + b"\xe4"
        invalid_line = invalid_bytes.decode("utf-8", errors="surrogateescape")
        strict_error = UnicodeDecodeError("utf-8", b"\xe4", 0, 1, "unexpected end of data")
        prompts = ["/reset", invalid_line, strict_error, "你好", "/exit"]
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch("builtins.input", side_effect=prompts), redirect_stdout(stdout), redirect_stderr(stderr):
            run_chat(reply)

        self.assertEqual(requests, [[{"role": "user", "content": "你好"}]])
        self.assertEqual(stderr.getvalue().count("无效的 UTF-8 字节"), 2)
        self.assertIn("AI > 收到", stdout.getvalue())

    def test_tokenizer_type_error_rejects_only_the_current_turn(self):
        config = SimpleNamespace(vocab_size=32, max_position_embeddings=128)
        diagnostic = "TextEncodeInput must be Union[TextInputSequence, Tuple[InputSequence, InputSequence]]"
        with (
            patch("nano_infer.reference.checkpoint.load_model", return_value=SimpleNamespace(config=config)),
            patch("nano_infer.reference.checkpoint.read_eos_ids"),
            patch("nano_infer.reference.tokenizer.load_tokenizer"),
            patch("nano_infer.reference.tokenizer.encode_messages", side_effect=TypeError(diagnostic)),
            patch("builtins.input", side_effect=["你好", "/exit"]) as read_input,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as stderr,
        ):
            run_chat(load_reference_chat(Path("."), max_new_tokens=8))

        self.assertIn("本轮分词失败", stderr.getvalue())
        self.assertIn(diagnostic, stderr.getvalue())
        self.assertEqual(read_input.call_count, 2)

    def test_reset_and_close_callbacks_run(self):
        events = []

        def reply(_messages):
            return "ok"

        with (
            patch("builtins.input", side_effect=["/reset", "hello", "/exit"]),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            run_chat(reply, reset=lambda: events.append("reset"), close=lambda: events.append("close"))

        self.assertEqual(events, ["reset", "close"])

    def test_native_chat_session_uses_the_json_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "qwen_chat"
            binary.write_text(FAKE_NATIVE_CHAT, encoding="utf-8")
            binary.chmod(0o755)
            session = NativeChatSession(
                binary, Path(directory), tokenizer=StubTokenizer(), context=64, max_new_tokens=2,
            )
            try:
                self.assertEqual(session.reply([{"role": "user", "content": "hi"}]), "AB")
                self.assertEqual(session.last_metrics["reused"], 0)
                self.assertEqual(session.last_metrics["generated_tokens"], 2)
                self.assertIn("复用 0 tokens", session.metrics_line())
                with self.assertRaises(ValueError):
                    session.reply([{"role": "user", "content": "x" * 100}])
                session.reset()
                self.assertIsNone(session.last_metrics)
            finally:
                session.close()


class ModelSelectionTests(unittest.TestCase):
    def test_auto_dtype_follows_hidden_width(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps({"hidden_size": 896}), encoding="utf-8")
            self.assertEqual(resolve_dtype(root, "auto"), "fp16")
            (root / "config.json").write_text(json.dumps({"hidden_size": 1536}), encoding="utf-8")
            self.assertEqual(resolve_dtype(root, "auto"), "bf16")
            self.assertEqual(resolve_dtype(root, "fp32"), "fp32")

    def test_explicit_dtype_wins_and_missing_config_defaults_to_bf16(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(resolve_dtype(root, "auto"), "bf16")
            self.assertEqual(resolve_dtype(root, "fp16"), "fp16")

    def test_model_dir_environment_override(self):
        with patch.dict(os.environ, {"NANOINFER_QWEN_MODEL": "/tmp/model"}):
            self.assertEqual(default_model_dir(), Path("/tmp/model"))
