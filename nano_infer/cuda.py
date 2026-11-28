"""Inference-only bridge from PyTorch tensors to NanoInfer CUDA operators."""

import ctypes
from pathlib import Path

import torch
from torch import Tensor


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
