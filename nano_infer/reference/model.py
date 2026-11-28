"""Unpadded, full-prefix Qwen2 inference with explicit tensor operations."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Qwen2Config

if TYPE_CHECKING:
    from nano_infer.cuda import CudaOperators


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float, *, operators: CudaOperators | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps
        self.operators = operators

    def forward(self, hidden: Tensor) -> Tensor:
        if self.operators is not None:
            return self.operators.rms_norm(hidden.contiguous(), self.weight, self.eps)
        values = hidden.float()
        scale = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (values * scale).to(hidden.dtype) * self.weight


def rotary_factors(positions: Tensor, head_dim: int, theta: float, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    exponents = torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim
    angles = torch.outer(positions.float(), 1.0 / (theta ** exponents))
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rotary(hidden: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    first, second = hidden.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return hidden * cosine + rotated * sine


class GroupedQueryAttention(nn.Module):
    def __init__(
        self, config: Qwen2Config, *, softmax: Callable[[Tensor], Tensor] | None = None,
        operators: CudaOperators | None = None,
    ) -> None:
        super().__init__()
        self.softmax = softmax
        self.operators = operators
        self.head_dim = config.head_dim
        self.groups = config.num_attention_heads // config.num_key_value_heads
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=True)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, hidden: Tensor, allowed: Tensor | None, cosine: Tensor, sine: Tensor) -> Tensor:
        batch, length, width = hidden.shape
        # Head-major layout exposes sequence-by-sequence score matrices.
        query = self.q_proj(hidden).view(batch, length, -1, self.head_dim).transpose(1, 2)
        key = self.k_proj(hidden).view(batch, length, -1, self.head_dim).transpose(1, 2)
        value = self.v_proj(hidden).view(batch, length, -1, self.head_dim).transpose(1, 2)
        if allowed is None:
            if self.operators is None:
                raise ValueError("A missing attention mask requires CUDA transformer operators")
            query = self.operators.rope(query.contiguous(), cosine, sine)
            key = self.operators.rope(key.contiguous(), cosine, sine)
            attended = self.operators.gqa_attention(query, key, value.contiguous())
            return self.o_proj(attended.transpose(1, 2).reshape(batch, length, width))

        query = apply_rotary(query, cosine, sine)
        key = apply_rotary(key, cosine, sine).repeat_interleave(self.groups, dim=1)
        value = value.repeat_interleave(self.groups, dim=1)

        scores = (query @ key.transpose(-2, -1)) * self.head_dim ** -0.5
        scores = scores.masked_fill(~allowed, float("-inf"))
        probabilities = (
            F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
            if self.softmax is None else self.softmax(scores.contiguous())
        )
        attended = (probabilities @ value).transpose(1, 2).reshape(batch, length, width)
        return self.o_proj(attended)


class SwiGLU(nn.Module):
    def __init__(self, config: Qwen2Config, *, operators: CudaOperators | None = None) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.operators = operators

    def forward(self, hidden: Tensor) -> Tensor:
        gate, up = self.gate_proj(hidden), self.up_proj(hidden)
        activated = F.silu(gate) * up if self.operators is None else self.operators.swiglu(gate, up)
        return self.down_proj(activated)


class DecoderBlock(nn.Module):
    def __init__(
        self, config: Qwen2Config, *, softmax: Callable[[Tensor], Tensor] | None = None,
        operators: CudaOperators | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, operators=operators)
        self.self_attn = GroupedQueryAttention(config, softmax=softmax, operators=operators)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, operators=operators)
        self.mlp = SwiGLU(config, operators=operators)

    def forward(self, hidden: Tensor, allowed: Tensor | None, cosine: Tensor, sine: Tensor) -> Tensor:
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), allowed, cosine, sine)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class _TokenEmbedding(nn.Embedding):
    def __init__(self, config: Qwen2Config, gather: Callable[[Tensor, Tensor], Tensor]) -> None:
        super().__init__(config.vocab_size, config.hidden_size)
        self.gather = gather

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.gather(token_ids, self.weight)


class Qwen2Decoder(nn.Module):
    def __init__(
        self, config: Qwen2Config, embedding: Callable[[Tensor, Tensor], Tensor] | None = None,
        *, softmax: Callable[[Tensor], Tensor] | None = None, operators: CudaOperators | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.operators = operators
        self.embed_tokens = (
            nn.Embedding(config.vocab_size, config.hidden_size)
            if embedding is None else _TokenEmbedding(config, embedding)
        )
        self.layers = nn.ModuleList(
            DecoderBlock(config, softmax=softmax, operators=operators) for _ in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, operators=operators)

    def forward(self, token_ids: Tensor) -> Tensor:
        hidden = self.embed_tokens(token_ids)
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        allowed = positions[:, None] >= positions[None, :] if self.operators is None else None
        cosine, sine = rotary_factors(positions, self.config.head_dim, self.config.rope_theta, hidden.dtype)
        for layer in self.layers:
            hidden = layer(hidden, allowed, cosine, sine)
        return self.norm(hidden)


class Qwen2Reference(nn.Module):
    def __init__(
        self, config: Qwen2Config, *, embedding: Callable[[Tensor, Tensor], Tensor] | None = None,
        softmax: Callable[[Tensor], Tensor] | None = None, operators: CudaOperators | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.operators = operators
        self.model = Qwen2Decoder(config, embedding, softmax=softmax, operators=operators)

    def forward(self, token_ids: Tensor, *, last_only: bool = False) -> Tensor:
        if token_ids.ndim != 2 or 0 in token_ids.shape or token_ids.dtype != torch.long:
            raise ValueError("token_ids must be a nonempty [batch, sequence] int64 tensor")
        if token_ids.shape[1] > self.config.max_position_embeddings:
            raise ValueError("Input exceeds the model context length")
        hidden = self.model(token_ids)
        if last_only:
            hidden = hidden[:, -1:]
        return F.linear(hidden, self.model.embed_tokens.weight)


def greedy_tokens(
    model: Qwen2Reference,
    prompt: Tensor,
    max_new_tokens: int,
    eos_ids: frozenset[int] = frozenset(),
) -> Iterator[int]:
    """Yield the generated token IDs for a single prompt, including any terminal EOS."""
    if prompt.ndim != 2 or prompt.shape[0] != 1 or prompt.shape[1] == 0 or prompt.dtype != torch.long:
        raise ValueError("Greedy generation requires one nonempty int64 prompt")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if prompt.shape[1] + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt plus requested new tokens exceed the model context length")

    prefix = prompt
    for step in range(max_new_tokens):
        with torch.inference_mode():
            logits = model(prefix, last_only=True)[:, -1]
            indices = logits.argmax(dim=-1) if model.operators is None else model.operators.argmax(logits.contiguous())
            next_token = indices.unsqueeze(-1)
            token_id = int(next_token.item())
        yield token_id
        if token_id in eos_ids or step + 1 == max_new_tokens:
            break
        prefix = torch.cat((prefix, next_token), dim=1)
