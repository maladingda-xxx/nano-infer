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
