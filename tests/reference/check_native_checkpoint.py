"""Verify the independent C++ checkpoint reader against Safetensors."""

import argparse
import json
import struct
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from nano_infer.reference.checkpoint import read_eos_ids
from nano_infer.reference.config import Qwen2Config
from nano_infer.reference.model import Qwen2Reference


def run(reader, root, *args):
    return subprocess.run((reader, root, *args), capture_output=True, text=True)


def inspect(reader, root, *args):
    result = run(reader, root, *args)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def reject(reader, root, message, *args):
    result = run(reader, root, *args)
    if result.returncode == 0 or message not in result.stderr:
        raise AssertionError(f"Expected {message!r}, received {result}")


def check_samples(reader, root, samples):
    config = Qwen2Config.from_file(root / "config.json")
    actual = inspect(reader, root)
    for field, value in asdict(config).items():
        if isinstance(value, int) and actual[field] != value:
            raise AssertionError(f"Config field {field}: {actual[field]} != {value}")
    assert actual["head_dim"] == config.head_dim
    assert set(actual["eos_token_id"]) == read_eos_ids(root, config.vocab_size)

    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as weights:
        assert actual["weights"] == len(weights.keys())
        for name in samples:
            source = weights.get_tensor(name).reshape(-1)
            for dtype, integer, tag in ((torch.float32, torch.int32, "fp32"), (torch.float16, torch.int16, "fp16")):
                count = min(64, source.numel())
                offset = source.numel() - count
                expected = source[offset:].to(dtype).view(integer).tolist()
                mask = (1 << (8 * dtype.itemsize)) - 1
                native = inspect(reader, root, "--weight", name, tag, str(offset), str(count))
                if native != [bits & mask for bits in expected]:
                    raise AssertionError(f"Weight bits differ for {name} converted to {tag}")
    print(f"{root.name}: validated {actual['weights']} tensors and read {len(samples)} bitwise samples in both dtypes")


def check_fixture(reader, root):
    config = Qwen2Config(32, 16, 24, 2, 4, 2, 32, 1e-6, 10000.)
    fields = {
        **asdict(config), "model_type": "qwen2", "hidden_act": "silu",
        "tie_word_embeddings": True, "eos_token_id": 31,
    }
    (root / "config.json").write_text(json.dumps(fields), encoding="utf-8")
    torch.manual_seed(23)
    tensors = Qwen2Reference(config).state_dict()
    types = (torch.bfloat16, torch.float16, torch.float32)
    state = {name: tensor.to(types[i % len(types)]) for i, (name, tensor) in enumerate(tensors.items())}
    state["lm_head.weight"] = state["model.embed_tokens.weight"].clone()
    path = root / "model.safetensors"
    save_file(state, path)
    check_samples(reader, root, list(state)[:4])
    reject(reader, root, "Unknown checkpoint tensor", "--weight", "invalid", "fp32", "0", "1")

    raw = path.read_bytes()
    header_size = struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8:8 + header_size])
    payload = raw[8 + header_size:]
    path.write_bytes(raw[:-1])
    reject(reader, root, "file bounds")

    first, second = sorted(header, key=lambda name: header[name]["data_offsets"][0])[:2]
    begin, end = header[second]["data_offsets"]
    header[second]["data_offsets"] = [begin - 1, end - 1]
    malformed = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(malformed)) + malformed + payload)
    reject(reader, root, "overlaps or gaps")
    assert header[first]["data_offsets"][0] == 0

    duplicates = b'{"duplicate":0,"duplicate":1}'
    path.write_bytes(struct.pack("<Q", len(duplicates)) + duplicates)
    reject(reader, root, "Duplicate name")

    wrong_shape = dict(state)
    wrong_shape["model.norm.weight"] = state["model.norm.weight"].reshape(4, 4)
    save_file(wrong_shape, path)
    reject(reader, root, "incorrectly shaped")
    bad_head = dict(state)
    bad_head["lm_head.weight"] = torch.zeros_like(state["lm_head.weight"])
    save_file(bad_head, path)
    reject(reader, root, "differs from the tied embedding")
    print("Rejected truncated and overlapping ranges, duplicate JSON keys, invalid shape and unequal LM head")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    reader = args.reader.resolve()
    with tempfile.TemporaryDirectory() as directory:
        check_fixture(reader, Path(directory))
    if args.model_dir is not None:
        check_samples(reader, args.model_dir, (
            "model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.bias", "model.norm.weight",
        ))


if __name__ == "__main__":
    main()
