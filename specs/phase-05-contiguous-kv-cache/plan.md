# Phase 5 Plan

1. Add an independently owned per-request cache and validate ownership, capacity and visible length on the host. Check all byte products before allocation.
2. Add an append kernel that copies newly projected K and V to physical capacity-strided head planes. Propagate absolute positions to RoPE and extend GQA indexing with a physical key stride. Preserve compact K/V for full-prefix forward.
3. Share the layer execution and projection routines between cached and uncached paths. Give cache writes a commit point after synchronization. Reserve workspace for prefill plus single-token decode, and report allocation and token timing.
4. Add native and eager comparisons, reset/capacity tests, repeated metrics and sanitizer runs on the target GPU.
