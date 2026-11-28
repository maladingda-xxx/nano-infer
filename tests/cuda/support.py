"""Helpers for CUDA correctness checks and benchmark scripts."""

from statistics import median
from time import perf_counter

import torch


def require_raises(error_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error_type:
        return
    raise AssertionError(f"Expected {error_type.__name__}")


def measure(run, warmup, iterations, trials, cuda):
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    elapsed_us = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(trials):
        if cuda:
            start.record()
        else:
            begin = perf_counter()
        for _ in range(iterations):
            run()
        if cuda:
            end.record()
            end.synchronize()
            total_us = start.elapsed_time(end) * 1000
        else:
            torch.cuda.synchronize()
            total_us = (perf_counter() - begin) * 1_000_000
        elapsed_us.append(total_us / iterations)
    return {"median_us": median(elapsed_us), "trial_us": elapsed_us}


def assert_fp16_logits(actual, expected, *, top_k=64, rtol=5e-2, atol=5e-2):
    """Check FP16 logits by their greedy decision and distribution head.

    After 24 FP16 decoder layers, near-zero tail logits differ by more than a
    fixed absolute tolerance even though the argmax and the top-ranked values
    stay stable. Comparing the head is the meaningful FP16 model-level check.
    """
    actual = actual.float()
    expected = expected.float()
    if not torch.equal(actual.argmax(dim=-1), expected.argmax(dim=-1)):
        raise AssertionError("FP16 logits select a different argmax")
    width = min(top_k, actual.shape[-1])
    actual_top = torch.topk(actual, width, dim=-1).values
    expected_top = torch.topk(expected, width, dim=-1).values
    torch.testing.assert_close(
        actual_top, expected_top, rtol=rtol, atol=atol,
        msg=lambda message: f"FP16 top-{width} logits: {message}",
    )
