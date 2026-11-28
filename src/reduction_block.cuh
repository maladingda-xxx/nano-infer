#pragma once

#include "nanoinfer/reduction.hpp"

#include <math_constants.h>

namespace nanoinfer::detail {

constexpr unsigned reduction_threads = 256;
constexpr unsigned warp_width = 32;
constexpr unsigned reduction_warps = reduction_threads / warp_width;

template <ReductionKind kind>
__device__ float reduction_identity() {
    if constexpr (kind == ReductionKind::Sum) {
        return 0.0f;
    } else {
        return -CUDART_INF_F;
    }
}

template <ReductionKind kind>
__device__ float reduction_combine(float left, float right) {
    if constexpr (kind == ReductionKind::Sum) {
        return left + right;
    } else {
        return isnan(left) || isnan(right) ? CUDART_NAN_F : fmaxf(left, right);
    }
}

template <ReductionKind kind>
__device__ float reduce_warp(float value) {
    for (unsigned offset = warp_width / 2; offset > 0; offset /= 2) {
        value = reduction_combine<kind>(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

// All threads of a reduction_threads block participate. Only thread zero
// receives the block result. Synchronize before reusing partials.
template <ReductionKind kind>
__device__ float reduce_block_warps(float value, float* partials) {
    const unsigned thread = threadIdx.x;
    value = reduce_warp<kind>(value);
    if (thread % warp_width == 0) {
        partials[thread / warp_width] = value;
    }
    __syncthreads();

    if (thread < warp_width) {
        const float partial = thread < reduction_warps ? partials[thread] : reduction_identity<kind>();
        value = reduce_warp<kind>(partial);
    }
    return value;
}

}  // namespace nanoinfer::detail
