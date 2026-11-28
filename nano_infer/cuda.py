"""Inference-only bridge from PyTorch tensors to NanoInfer CUDA operators."""

import ctypes
from functools import cached_property
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor


ReductionAlgorithm = Literal["shared", "warp"]
_ALGORITHMS = {"shared": 0, "warp": 1}
_SUM = 0
_MAX = 1


class CudaOperators:
    def __init__(self, library: Path) -> None:
        self._library = ctypes.CDLL(str(library.resolve()))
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
            kind, _ALGORITHMS[algorithm], stream.device_index, stream.cuda_stream, error, len(error),
        )
        if result:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))

    def _reduce(self, values: Tensor, kind: int, algorithm: ReductionAlgorithm) -> Tensor:
        if algorithm not in _ALGORITHMS:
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
