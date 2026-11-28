import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from nano_infer.reference.checkpoint import load_model, read_eos_ids
from test_config import checkpoint_config
from test_model import seeded_model


class CheckpointTests(unittest.TestCase):
    @torch.no_grad()
    def test_safetensors_round_trip_and_errors(self) -> None:
        model = seeded_model()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(checkpoint_config()), encoding="utf-8")
            path = root / "model.safetensors"
            state = model.state_dict()
            q_bias = "model.layers.0.self_attn.q_proj.bias"
            save_file(state, path)
            loaded = load_model(root, torch.device("cpu"), torch.float32)
            self.assertFalse(loaded.training)
            self.assertFalse(any(parameter.requires_grad for parameter in loaded.parameters()))
            prompt = torch.tensor([[4, 9]])
            torch.testing.assert_close(model(prompt), loaded(prompt), rtol=0, atol=0)

            calls = []
            masked_scores = []

            def gather(ids, weights):
                calls.append(weights)
                return weights[ids]

            def normalize(scores):
                masked_scores.append(scores)
                return torch.softmax(scores, dim=-1, dtype=torch.float32).to(scores.dtype)

            mixed = load_model(root, torch.device("cpu"), torch.float32, embedding=gather, softmax=normalize)
            torch.testing.assert_close(loaded(prompt), mixed(prompt), rtol=0, atol=0)
            self.assertEqual(len(calls), 1)
            self.assertIs(calls[0], mixed.model.embed_tokens.weight)
            self.assertEqual(len(masked_scores), model.config.num_hidden_layers)
            for scores in masked_scores:
                self.assertEqual(scores.shape, (1, model.config.num_attention_heads, 2, 2))
                self.assertTrue(scores.is_contiguous())
                self.assertTrue(torch.isneginf(scores[..., 0, 1]).all())
                self.assertTrue(torch.isfinite(scores[..., 1, :]).all())
            self.assertEqual(loaded.state_dict().keys(), mixed.state_dict().keys())

            self.assertEqual(read_eos_ids(root, model.config.vocab_size), frozenset({31}))
            (root / "generation_config.json").write_text('{"eos_token_id": [30, 31]}', encoding="utf-8")
            self.assertEqual(read_eos_ids(root, model.config.vocab_size), frozenset({30, 31}))

            save_file({key: val for key, val in state.items() if key != q_bias}, path)
            with self.assertRaisesRegex(ValueError, "missing=.*q_proj"):
                load_model(root, torch.device("cpu"), torch.float32)
            save_file({**state, q_bias: torch.zeros(1)}, path)
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint tensor.*q_proj"):
                load_model(root, torch.device("cpu"), torch.float32)
            save_file({**state, "lm_head.weight": torch.zeros_like(model.model.embed_tokens.weight)}, path)
            with self.assertRaisesRegex(ValueError, "tied embedding"):
                load_model(root, torch.device("cpu"), torch.float32)
