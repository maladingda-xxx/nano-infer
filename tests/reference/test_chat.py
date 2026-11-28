import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from nano_infer.chat import run_chat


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
