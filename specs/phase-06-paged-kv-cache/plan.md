# Phase 6 Plan

1. Separate host block ownership from GPU storage. Use move-only leases and release blocks when a lease is destroyed.
2. Allocate one shared buffer with per-layer K/V planes. Append by translating each logical position through an uploaded block table. Apply the same translation before reading keys or values in GQA.
3. Use the existing cached forward path and commit only after successful stream completion. Roll back any newly leased blocks on append failure.
4. Test randomized host allocation and direct GPU comparison against contiguous cache with interleaved request lifetimes. Preserve cache length and memory accounting.
