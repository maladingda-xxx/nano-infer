"""Load the official single-file Qwen2 Safetensors checkpoint."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open

from .config import Qwen2Config, read_json_object
from .model import Qwen2Reference

if TYPE_CHECKING:
    from nano_infer.cuda import CudaOperators


@torch.no_grad()
def load_model(
    model_dir: Path, device: torch.device, dtype: torch.dtype,
    *, embedding: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    softmax: Callable[[torch.Tensor], torch.Tensor] | None = None,
    operators: CudaOperators | None = None,
) -> Qwen2Reference:
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Reference checkpoints can be loaded in FP32, FP16 or BF16")
    config = Qwen2Config.from_file(model_dir / "config.json")
    with torch.device("meta"):
        model = Qwen2Reference(config, embedding=embedding, softmax=softmax, operators=operators).requires_grad_(False)
    expected = model.state_dict()
    weight_path = model_dir / "model.safetensors"
    if not weight_path.is_file():
        raise FileNotFoundError(f"Missing local checkpoint: {weight_path}")
    with safe_open(str(weight_path), framework="pt", device="cpu") as checkpoint:
        actual_keys = set(checkpoint.keys())
        missing = sorted(expected.keys() - actual_keys)
        unexpected = sorted(actual_keys - expected.keys() - {"lm_head.weight"})
        if missing or unexpected:
            raise ValueError(f"Checkpoint tensor names do not match; missing={missing}; unexpected={unexpected}")
        if "lm_head.weight" in actual_keys:
            head = checkpoint.get_tensor("lm_head.weight")
            embedding = checkpoint.get_tensor("model.embed_tokens.weight")
            if head.dtype != embedding.dtype or not torch.equal(head, embedding):
                raise ValueError("lm_head.weight must match the tied embedding weight")

        weights = {}
        for name, target in expected.items():
            tensor = checkpoint.get_tensor(name)
            if tensor.shape != target.shape or tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError(f"Invalid checkpoint tensor {name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}")
            weights[name] = tensor.to(device=device, dtype=dtype)
    model.load_state_dict(weights, assign=True)
    return model.eval()


def read_eos_ids(model_dir: Path, vocab_size: int) -> frozenset[int]:
    generation_path = model_dir / "generation_config.json"
    generation = read_json_object(generation_path) if generation_path.is_file() else {}
    eos = generation.get("eos_token_id")
    if eos is None:
        eos = read_json_object(model_dir / "config.json").get("eos_token_id")
    ids = eos if isinstance(eos, list) else [eos]
    if not ids or any(type(token_id) is not int or not 0 <= token_id < vocab_size for token_id in ids):
        raise ValueError("Checkpoint must specify valid EOS token IDs")
    return frozenset(ids)
