import math
import unittest
from collections import Counter
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from nano_infer.reference.model import (
    DecoderBlock, GroupedQueryAttention, Qwen2Reference, RMSNorm, SwiGLU, apply_rotary,
    greedy_tokens, rotary_factors,
)
from test_config import tiny_config


def seeded_model() -> Qwen2Reference:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return Qwen2Reference(tiny_config()).eval()


class OperatorTests(unittest.TestCase):
    @torch.no_grad()
    def test_rmsnorm_and_rope_match_scalar_calculations(self) -> None:
        norm = RMSNorm(2, 0.5)
        norm.weight.copy_(torch.tensor([2.0, 0.5]))
        expected = torch.tensor([[6.0, 2.0]]) / math.sqrt(13)
        torch.testing.assert_close(norm(torch.tensor([[3.0, 4.0]])), expected)

        values = torch.tensor([[1.0, 2.0, 3.0, 4.0]]).expand(2, -1)
        cosine, sine = rotary_factors(torch.tensor([0, 2]), 4, 100.0, torch.float32)
        angles = [2.0, 0.2]
        rotated = torch.tensor([
            math.cos(angles[0]) - 3 * math.sin(angles[0]),
            2 * math.cos(angles[1]) - 4 * math.sin(angles[1]),
            3 * math.cos(angles[0]) + math.sin(angles[0]),
            4 * math.cos(angles[1]) + 2 * math.sin(angles[1]),
        ])
        torch.testing.assert_close(apply_rotary(values, cosine, sine), torch.stack((values[0], rotated)))

    @torch.no_grad()
    def test_swiglu_and_residual(self) -> None:
        mlp = SwiGLU(tiny_config())
        hidden = torch.zeros(1, 1, 16)
        hidden[0, 0, 0] = 2
        for parameter in mlp.parameters():
            parameter.zero_()
        mlp.gate_proj.weight[0, 0] = 1
        mlp.up_proj.weight[0, 0] = 3
        mlp.down_proj.weight[0, 0] = 2
        expected = torch.zeros_like(hidden)
        expected[0, 0, 0] = 24 / (1 + math.exp(-2))
        torch.testing.assert_close(mlp(hidden), expected)

        block = DecoderBlock(tiny_config())
        for parameter in block.parameters():
            parameter.zero_()
        allowed = torch.ones(1, 1, dtype=torch.bool)
        cosine, sine = torch.ones(1, 4), torch.zeros(1, 4)
        torch.testing.assert_close(block(hidden, allowed, cosine, sine), hidden)

    @torch.no_grad()
    def test_gqa_groups_causality_and_batch_isolation(self) -> None:
        attention = GroupedQueryAttention(tiny_config())
        for parameter in attention.parameters():
            parameter.zero_()
        attention.v_proj.weight[:, :8].copy_(torch.eye(8))
        attention.o_proj.weight.copy_(torch.eye(16))
        hidden = torch.arange(64, dtype=torch.float32).reshape(2, 2, 16)
        allowed = torch.tensor([[True, False], [True, True]])
        cosine, sine = torch.ones(2, 4), torch.zeros(2, 4)
        pooled = torch.stack((hidden[:, 0, :8], hidden[:, :, :8].mean(dim=1)), dim=1)
        first_group, second_group = pooled.chunk(2, dim=-1)
        expected = torch.cat((first_group, first_group, second_group, second_group), dim=-1)
        torch.testing.assert_close(attention(hidden, allowed, cosine, sine), expected)


class ModelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_mixed_operators_receive_qwen_layout_and_tied_logits(self) -> None:
        calls = Counter()

        def record(name, operator):
            def run(*inputs):
                self.assertTrue(all(value.is_contiguous() for value in inputs if isinstance(value, torch.Tensor)))
                calls[name] += 1
                return operator(*inputs)
            return run

        def gqa(q, k, v):
            self.assertEqual(q.shape[1], 4)
            self.assertEqual(k.shape[1], 2)
            keys = k.repeat_interleave(2, dim=1)
            values = v.repeat_interleave(2, dim=1)
            scores = (q @ keys.transpose(-1, -2)) * q.shape[-1] ** -0.5
            mask = torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1)
            return scores.masked_fill(mask, -float("inf")).softmax(dim=-1) @ values

        def norm(values, weight, eps):
            return values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps) * weight

        operators = SimpleNamespace(
            rms_norm=record("rms_norm", norm), rope=record("rope", apply_rotary),
            gqa_attention=record("gqa", gqa), swiglu=record("swiglu", lambda gate, up: F.silu(gate) * up),
            argmax=record("argmax", lambda logits: logits.argmax(dim=-1)),
        )
        eager = seeded_model()
        mixed = Qwen2Reference(eager.config, operators=operators).eval()
        mixed.load_state_dict(eager.state_dict())
        prompt = torch.tensor([[1, 5, 8]])
        torch.testing.assert_close(mixed(prompt), eager(prompt), rtol=0, atol=0)
        layers = eager.config.num_hidden_layers
        self.assertEqual(calls, {"rms_norm": 2 * layers + 1, "rope": 2 * layers, "gqa": layers, "swiglu": layers})
        self.assertEqual(list(greedy_tokens(mixed, prompt, 4)), list(greedy_tokens(eager, prompt, 4)))
        self.assertEqual(calls["argmax"], 4)

    @torch.inference_mode()
    def test_forward_tied_logits_and_greedy_decode(self) -> None:
        model = seeded_model()
        prompt = torch.tensor([[1, 5, 8]])
        full = model(prompt)
        self.assertEqual(tuple(full.shape), (1, 3, model.config.vocab_size))
        self.assertTrue(full.isfinite().all().item())
        torch.testing.assert_close(full, model.model(prompt) @ model.model.embed_tokens.weight.T)
        torch.testing.assert_close(full[:, -1:], model(prompt, last_only=True))
        torch.testing.assert_close(full[:, :2], model(prompt[:, :2]))

        expected = []
        prefix = prompt
        for _ in range(4):
            token = model(prefix)[0, -1].argmax().item()
            expected.append(token)
            prefix = torch.cat((prefix, torch.tensor([[token]])), dim=1)
        self.assertEqual(list(greedy_tokens(model, prompt, 4)), expected)
        self.assertEqual(list(greedy_tokens(seeded_model(), prompt, 4)), expected)
        self.assertEqual(list(greedy_tokens(model, prompt, 4, frozenset({expected[0]}))), expected[:1])
        with self.assertRaisesRegex(ValueError, "context length"):
            list(greedy_tokens(model, prompt, model.config.max_position_embeddings))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            list(greedy_tokens(model, prompt, 0))
        with self.assertRaisesRegex(ValueError, "nonempty"):
            model(torch.empty(1, 0, dtype=torch.long))

