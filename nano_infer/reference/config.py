"""Configuration for the Qwen2 decoder reference."""

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Qwen2Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float

    def __post_init__(self) -> None:
        for name in (
            "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "max_position_embeddings",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("rms_norm_eps", "rope_theta"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.hidden_size % self.num_attention_heads or self.head_dim % 2:
            raise ValueError("hidden_size must divide into even-sized attention heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_file(cls, path: Path) -> "Qwen2Config":
        config = read_json_object(path)
        expected_flags = {
            "model_type": "qwen2",
            "hidden_act": "silu",
            "tie_word_embeddings": True,
            "use_sliding_window": False,
            "rope_scaling": None,
        }
        for name, expected in expected_flags.items():
            value = config.get(name, False if name == "use_sliding_window" else None)
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"Unsupported Qwen2 configuration: {name} must be {expected!r}")
        try:
            dimensions = cls(**{field.name: config[field.name] for field in fields(cls)})
        except KeyError as error:
            raise ValueError(f"Missing Qwen2 configuration field: {error.args[0]}") from error
        if config.get("head_dim", dimensions.head_dim) != dimensions.head_dim:
            raise ValueError("head_dim must match hidden_size divided by num_attention_heads")
        return dimensions


def read_json_object(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value
