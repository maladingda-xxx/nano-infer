"""Inference-only bridge from PyTorch tensors to NanoInfer CUDA operators."""

import ctypes
import math
from functools import cached_property
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor


ReductionAlgorithm = Literal["shared", "warp"]
GemmAlgorithm = Literal["naive", "tiled"]
_REDUCTION_ALGORITHMS = {"shared": 0, "warp": 1}
_GEMM_ALGORITHMS = {"naive": 0, "tiled": 1}
_SUM = 0
_MAX = 1
_PTR = ctypes.c_void_p
_SIZE = ctypes.c_size_t
_TRANSFORMER_ARGUMENTS = {
    "rms_norm": [_PTR] * 3 + [_SIZE] * 2 + [ctypes.c_float],
    "rope": [_PTR] * 4 + [_SIZE] * 3,
    "activation": [_PTR] * 3 + [_SIZE, ctypes.c_int],
    "argmax": [_PTR] * 2 + [_SIZE] * 2,
    "gqa_attention": [_PTR] * 6 + [_SIZE] * 7,
}


class CudaOperators:
    def __init__(self, library: Path) -> None:
        self._library = ctypes.CDLL(str(library.resolve()))
        self._transformer_exports = {}
        self._embedding = self._library.nanoinfer_embedding
        self._embedding.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_char), ctypes.c_size_t,
        ]
        self._embedding.restype = ctypes.c_int

    @cached_property
    def _reduce_last(self):
        launch = self._library.nanoinfer_reduce_last
        launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_char), ctypes.c_size_t,
        ]
        launch.restype = ctypes.c_int
        return launch

    @cached_property
    def _gemm(self):
        launch = self._library.nanoinfer_gemm
        launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_char), ctypes.c_size_t,
        ]
        launch.restype = ctypes.c_int
        return launch

    @cached_property
    def _softmax_last(self):
        try:
            launch = self._library.nanoinfer_softmax_last
        except AttributeError as error:
            raise RuntimeError("The CUDA library does not export Softmax. Rebuild nanoinfer_cuda.") from error
        launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_char), ctypes.c_size_t,
        ]
        launch.restype = ctypes.c_int
        return launch

    def _enqueue_embedding(self, tokens: Tensor, weights: Tensor, output: Tensor, invalid_id: Tensor) -> None:
        stream = torch.cuda.current_stream(weights.device)
        error = ctypes.create_string_buffer(512)
        result = self._embedding(
            weights.data_ptr(), tokens.data_ptr(), output.data_ptr(), invalid_id.data_ptr(),
            weights.shape[0], weights.shape[1], tokens.numel(), weights.element_size(),
            tokens.element_size(), stream.device_index, stream.cuda_stream, error, len(error),
        )
        if result:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))

    def embedding(self, tokens: Tensor, weights: Tensor) -> Tensor:
        """Gather CUDA embedding rows on the current PyTorch stream and check the IDs."""
        if not weights.is_cuda or tokens.device != weights.device:
            raise ValueError("Embedding tokens and weights must use the same CUDA device")
        if weights.ndim != 2 or 0 in weights.shape or not weights.is_contiguous() or weights.is_neg():
            raise ValueError("Embedding weights must be contiguous [vocab, width] with positive dimensions")
        if weights.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Embedding weights must be FP32, FP16 or BF16")
        if tokens.dtype not in (torch.int32, torch.int64) or not tokens.is_contiguous() or tokens.is_neg():
            raise ValueError("Embedding token IDs must be contiguous INT32 or INT64")
        if torch.is_grad_enabled() and weights.requires_grad:
            raise ValueError("CUDA embedding supports inference only")

        output = weights.new_empty((*tokens.shape, weights.shape[1]))
        invalid_id = torch.empty((), dtype=torch.int32, device=weights.device)
        self._enqueue_embedding(tokens, weights, output, invalid_id)
        if invalid_id.item():
            raise IndexError("Embedding token ID is outside the vocabulary")
        return output

    def _enqueue_reduction(
        self, values: Tensor, output: Tensor, kind: int, algorithm: ReductionAlgorithm,
    ) -> None:
        stream = torch.cuda.current_stream(values.device)
        if values.numel():
            values.record_stream(stream)
        error = ctypes.create_string_buffer(512)
        result = self._reduce_last(
            values.data_ptr(), output.data_ptr(), output.numel(), values.shape[-1], values.element_size(),
            kind, _REDUCTION_ALGORITHMS[algorithm], stream.device_index, stream.cuda_stream, error, len(error),
        )
        if result:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))

    def _reduce(self, values: Tensor, kind: int, algorithm: ReductionAlgorithm) -> Tensor:
        if algorithm not in _REDUCTION_ALGORITHMS:
            raise ValueError("Reduction algorithm must be 'shared' or 'warp'")
        if not values.is_cuda or values.dtype not in (torch.float32, torch.float16):
            raise ValueError("Reduction requires CUDA FP32 or FP16 input")
        if values.ndim == 0 or not values.is_contiguous() or values.is_neg():
            raise ValueError("Reduction requires contiguous input of rank at least one")
        if kind == _MAX and values.shape[-1] == 0:
            raise ValueError("Max requires a nonempty last dimension")
        if torch.is_grad_enabled() and values.requires_grad:
            raise ValueError("CUDA reductions support inference only")

        output = values.new_empty(values.shape[:-1], dtype=torch.float32)
        self._enqueue_reduction(values, output, kind, algorithm)
        return output

    def reduce_sum(self, values: Tensor, *, algorithm: ReductionAlgorithm = "warp") -> Tensor:
        """Sum the last dimension in FP32 on the current CUDA stream."""
        return self._reduce(values, _SUM, algorithm)

    def reduce_max(self, values: Tensor, *, algorithm: ReductionAlgorithm = "warp") -> Tensor:
        """Find the last-dimension maximum as FP32 on the current CUDA stream."""
        return self._reduce(values, _MAX, algorithm)

    def gemm(self, values: Tensor, weights: Tensor, *, algorithm: GemmAlgorithm = "tiled") -> Tensor:
        """Compute values @ weights.T asynchronously with FP32 accumulation."""
        if algorithm not in _GEMM_ALGORITHMS:
            raise ValueError("GEMM algorithm must be 'naive' or 'tiled'")
        if not values.is_cuda or weights.device != values.device:
            raise ValueError("GEMM input and weights must use the same CUDA device")
        if values.dtype not in (torch.float32, torch.float16) or values.dtype != weights.dtype:
            raise ValueError("GEMM input and weights must have the same FP32 or FP16 dtype")
        if (values.ndim != 2 or weights.ndim != 2 or values.shape[1] != weights.shape[1]
                or not values.is_contiguous() or not weights.is_contiguous() or values.is_neg() or weights.is_neg()):
            raise ValueError("GEMM expects contiguous [M, K] and [N, K] tensors with matching K")
        if torch.is_grad_enabled() and (values.requires_grad or weights.requires_grad):
            raise ValueError("CUDA GEMM supports inference only")

        rows, inner = values.shape
        columns = weights.shape[0]
        if max(rows, columns, inner) > 2**31 - 1:
            raise ValueError("GEMM dimensions must fit signed 32-bit integers")
        output = values.new_empty((rows, columns))
        stream = torch.cuda.current_stream(values.device)
        if rows and columns and inner:
            values.record_stream(stream)
            weights.record_stream(stream)
        error = ctypes.create_string_buffer(512)
        result = self._gemm(
            values.data_ptr(), weights.data_ptr(), output.data_ptr(), rows, columns, inner, values.element_size(),
            _GEMM_ALGORITHMS[algorithm], stream.device_index, stream.cuda_stream, error, len(error),
        )
        if result:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        return output

    def softmax(self, values: Tensor) -> Tensor:
        """Normalize the last dimension in FP32 and return the original dtype."""
        if not values.is_cuda or values.dtype not in (torch.float32, torch.float16):
            raise ValueError("Softmax requires CUDA FP32 or FP16 input")
        if values.ndim == 0 or not values.is_contiguous() or values.is_neg():
            raise ValueError("Softmax requires contiguous input of rank at least one")
        if torch.is_grad_enabled() and values.requires_grad:
            raise ValueError("CUDA Softmax supports inference only")

        output = values.new_empty(values.shape)
        count = values.numel()
        if count == 0:
            return output

        width = values.shape[-1]
        stream = torch.cuda.current_stream(values.device)
        values.record_stream(stream)
        error = ctypes.create_string_buffer(512)
        result = self._softmax_last(
            values.data_ptr(), output.data_ptr(), count // width, width, values.element_size(),
            stream.device_index, stream.cuda_stream, error, len(error),
        )
        if result:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        return output

    def _transformer_export(self, name):
        if name not in self._transformer_exports:
            try:
                launch = getattr(self._library, f"nanoinfer_{name}")
            except AttributeError as error:
                raise RuntimeError(f"The CUDA library does not export {name}. Rebuild nanoinfer_cuda.") from error
            launch.argtypes = _TRANSFORMER_ARGUMENTS[name] + [
                ctypes.c_int, ctypes.c_int, _PTR, ctypes.POINTER(ctypes.c_char), _SIZE,
            ]
            launch.restype = ctypes.c_int
            self._transformer_exports[name] = launch
        return self._transformer_exports[name]

    @staticmethod
    def _check_transformer_inputs(values, *others):
        if not values.is_cuda or values.dtype not in (torch.float32, torch.float16):
            raise ValueError("Operator requires CUDA FP32 or FP16 input")
        for tensor in (values, *others):
            if tensor.device != values.device or tensor.dtype != values.dtype:
                raise ValueError("Operator tensors must share the input device and dtype")
            if not tensor.is_contiguous() or tensor.is_neg():
                raise ValueError("Operator requires contiguous inputs")
            if torch.is_grad_enabled() and tensor.requires_grad:
                raise ValueError("CUDA operators support inference only")

    def _call_transformer(self, name, inputs, outputs, *sizes):
        result = outputs[-1]
        if result.numel() == 0:
            return result
        values = inputs[0]
        stream = torch.cuda.current_stream(values.device)
        for tensor in inputs:
            if tensor is not None:
                tensor.record_stream(stream)
        pointers = (tensor.data_ptr() if tensor is not None else None for tensor in (*inputs, *outputs))
        error = ctypes.create_string_buffer(512)
        status = self._transformer_export(name)(
            *pointers, *sizes, values.element_size(), stream.device_index, stream.cuda_stream, error, len(error),
        )
        if status:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        return result

    def rms_norm(self, values: Tensor, weight: Tensor, epsilon: float) -> Tensor:
        """Normalize the last axis using its root mean square and learned weight."""
        self._check_transformer_inputs(values, weight)
        if values.ndim == 0 or not values.shape[-1] or weight.shape != values.shape[-1:]:
            raise ValueError("RMSNorm requires a weight vector matching the positive input width")
        eps = ctypes.c_float(epsilon).value
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("RMSNorm epsilon must be positive and finite in FP32")
        width = values.shape[-1]
        return self._call_transformer(
            "rms_norm", (values, weight), (values.new_empty(values.shape),), values.numel() // width, width, eps,
        )

    def rope(self, values: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        """Apply Qwen split-half rotation using position tables for the last two axes."""
        self._check_transformer_inputs(values, cosine, sine)
        if values.ndim < 2 or cosine.shape != values.shape[-2:] or sine.shape != cosine.shape:
            raise ValueError("RoPE tables must match the last two input dimensions")
        length, width = cosine.shape
        if not width or width % 2:
            raise ValueError("RoPE requires a positive even head dimension")
        return self._call_transformer(
            "rope", (values, cosine, sine), (values.new_empty(values.shape),), values.numel(), length, width,
        )

    def silu(self, values: Tensor) -> Tensor:
        """Apply SiLU elementwise on the current CUDA stream."""
        self._check_transformer_inputs(values)
        return self._call_transformer(
            "activation", (values, None), (values.new_empty(values.shape),), values.numel(), 0,
        )

    def swiglu(self, gate: Tensor, up: Tensor) -> Tensor:
        """Compute SiLU(gate) * up with a single elementwise kernel."""
        self._check_transformer_inputs(gate, up)
        if gate.shape != up.shape:
            raise ValueError("SwiGLU gate and up shapes must match")
        return self._call_transformer(
            "activation", (gate, up), (gate.new_empty(gate.shape),), gate.numel(), 1,
        )

    def argmax(self, values: Tensor) -> Tensor:
        """Return last-axis INT64 indices, selecting the first tie or NaN."""
        self._check_transformer_inputs(values)
        if values.ndim == 0 or not values.shape[-1]:
            raise ValueError("Argmax requires a nonempty last dimension")
        width = values.shape[-1]
        return self._call_transformer(
            "argmax", (values,), (values.new_empty(values.shape[:-1], dtype=torch.int64),),
            values.numel() // width, width,
        )

    def gqa_attention(self, query: Tensor, key: Tensor, value: Tensor, *, query_start: int = 0) -> Tensor:
        """Apply causal grouped-query attention to contiguous [batch, head, sequence, head_dim]."""
        self._check_transformer_inputs(query, key, value)
        if query.ndim != 4 or key.ndim != 4 or value.shape != key.shape:
            raise ValueError("Attention expects rank-four query and matching key and value")
        batch, heads, queries, width = query.shape
        key_batch, kv_heads, keys, key_width = key.shape
        if batch != key_batch or width != key_width or not (width and heads and kv_heads) or heads % kv_heads:
            raise ValueError("Attention requires compatible batch, head counts and head width")
        if type(query_start) is not int or not 0 <= query_start <= keys - queries:
            raise ValueError("Attention query positions must fit within the key sequence")
        scratch_shape = (batch, heads, queries, keys)
        return self._call_transformer(
            "gqa_attention", (query, key, value),
            (query.new_empty(scratch_shape), query.new_empty(scratch_shape), query.new_empty(query.shape)),
            batch, heads, kv_heads, queries, keys, width, query_start,
        )
