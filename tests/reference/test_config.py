import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from nano_infer.reference.config import Qwen2Config


def tiny_config() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
        rms_norm_eps=1e-6, rope_theta=10_000,
    )


def checkpoint_config() -> dict:
    return {
        **asdict(tiny_config()),
        "model_type": "qwen2",
        "hidden_act": "silu",
        "tie_word_embeddings": True,
        "eos_token_id": 31,
    }


class ConfigTests(unittest.TestCase):
    def test_dimensions_and_head_groups(self) -> None:
        self.assertEqual(tiny_config().head_dim, 4)
        for overrides in ({"hidden_size": 12}, {"num_key_value_heads": 3}, {"vocab_size": True}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                replace(tiny_config(), **overrides)

    def test_checkpoint_config_requires_supported_architecture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = checkpoint_config()
            path.write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(Qwen2Config.from_file(path), tiny_config())
            for flag, value in (("use_sliding_window", True), ("rope_scaling", {}), ("tie_word_embeddings", False)):
                with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, flag):
                    path.write_text(json.dumps({**config, flag: value}), encoding="utf-8")
                    Qwen2Config.from_file(path)
            del config["vocab_size"]
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "vocab_size"):
                Qwen2Config.from_file(path)
