#include "nanoinfer/qwen2_runtime.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace nanoinfer;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename T>
void compare_rows(const Tensor& actual, const Tensor& expected, std::size_t expected_row, float rtol, float atol) {
    const auto width = actual.shape().extents().back();
    const auto* a = static_cast<const T*>(actual.data());
    const auto* b = static_cast<const T*>(expected.data()) + expected_row * width;
    for (std::size_t i = 0; i < actual.shape().element_count(); ++i) {
        const auto reference = static_cast<float>(b[i]);
        const auto error = std::abs(static_cast<float>(a[i]) - reference);
        require(error <= atol + rtol * std::abs(reference), "Cached logits differ from full-prefix logits");
    }
}

template <typename T>
void compare_top_rows(const Tensor& actual, const Tensor& expected, std::size_t expected_row,
                      float rtol, float atol, std::size_t count) {
    const auto width = actual.shape().extents().back();
    const auto* a = static_cast<const T*>(actual.data());
    const auto* b = static_cast<const T*>(expected.data()) + expected_row * width;
    std::vector<float> actual_values(width);
    std::vector<float> expected_values(width);
    for (std::size_t i = 0; i < width; ++i) {
        actual_values[i] = static_cast<float>(a[i]);
        expected_values[i] = static_cast<float>(b[i]);
    }
    const auto top = std::min(count, width);
    const auto descending = [](float left, float right) { return left > right; };
    std::nth_element(actual_values.begin(), actual_values.begin() + static_cast<std::ptrdiff_t>(top),
                     actual_values.end(), descending);
    std::nth_element(expected_values.begin(), expected_values.begin() + static_cast<std::ptrdiff_t>(top),
                     expected_values.end(), descending);
    std::sort(actual_values.begin(), actual_values.begin() + static_cast<std::ptrdiff_t>(top), descending);
    std::sort(expected_values.begin(), expected_values.begin() + static_cast<std::ptrdiff_t>(top), descending);
    for (std::size_t i = 0; i < top; ++i) {
        const auto reference = expected_values[i];
        const auto error = std::abs(actual_values[i] - reference);
        if (!(error <= atol + rtol * std::abs(reference))) {
            std::cerr << "top-" << top << " rank " << i << " actual=" << actual_values[i]
                      << " expected=" << reference << " error=" << error << '\n';
            throw std::runtime_error("Cached top logits differ from full-prefix logits");
        }
    }
}

template <typename T>
void check_cache(Qwen2Checkpoint& checkpoint, DType dtype, float rtol, float atol) {
    Qwen2Runtime runtime(checkpoint, Device::cuda(), dtype);
    constexpr std::size_t capacity = 5;
    auto cache = runtime.make_cache(capacity);
    const auto bytes = cache.size_bytes();
    const auto& config = checkpoint.config();
    const bool top_only = dtype == DType::BFloat16;
    const auto compare = [&](const Tensor& actual, const Tensor& expected, std::size_t row) {
        if (top_only) {
            compare_top_rows<T>(actual, expected, row, rtol, atol, 64);
        } else {
            compare_rows<T>(actual, expected, row, rtol, atol);
        }
    };
    require(cache.length() == 0 && cache.capacity() == capacity, "Wrong initial cache bounds");
    require(bytes == 2 * config.num_hidden_layers * config.kv_width() * capacity * sizeof(T), "Wrong cache size");

    const auto full = runtime.forward({1, 4, 7, 10});
    {
        auto probe = runtime.make_cache(4);
        const auto greedy = runtime.forward_cached_greedy(probe, {1, 4, 7, 10});
        const auto* last = static_cast<const T*>(full.data()) + 3 * config.vocab_size;
        std::size_t best = 0;
        for (std::size_t i = 1; i < config.vocab_size; ++i) {
            if (static_cast<float>(last[i]) > static_cast<float>(last[best])) {
                best = i;
            }
        }
        require(greedy == static_cast<std::int64_t>(best), "Cached greedy token differs from the full-prefix argmax");
        require(probe.length() == 4, "Cached greedy forward did not commit its tokens");
    }
    compare(runtime.forward_cached(cache, {1, 4}), full, 0);
    compare(runtime.forward_cached(cache, {7, 10}), full, 2);
    require(cache.length() == 4 && cache.size_bytes() == bytes, "Append did not retain the allocation");
    bool rejected = false;
    try {
        runtime.forward_cached(cache, {1, 4});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && cache.length() == 4, "Capacity failure committed a cache append");

    cache.reset();
    require(cache.length() == 0 && cache.size_bytes() == bytes, "Reset did not retain the allocation");
    const auto reversed = runtime.forward({10, 7, 4, 1});
    compare(runtime.forward_cached(cache, {10, 7, 4}), reversed, 0);
    compare(runtime.forward_cached(cache, {1}, true), reversed, 3);

    auto pool = runtime.make_paged_pool(3, 2);
    auto paged = runtime.make_paged_cache(pool, 5);
    auto competitor = runtime.make_paged_cache(pool, 5);
    compare(runtime.forward_cached(paged, {1, 4}), full, 0);
    compare(runtime.forward_cached(competitor, {10, 7}), reversed, 0);
    compare(runtime.forward_cached(paged, {7, 10}), full, 2);
    require(pool.blocks_available() == 0 && paged.blocks_used() == 2 && competitor.blocks_used() == 1,
            "Unexpected paged block usage");
    rejected = false;
    try {
        runtime.forward_cached(competitor, {4, 1});
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected && competitor.length() == 2 && pool.blocks_available() == 0,
            "An exhausted pool changed a request or allocator state");
    paged.reset();
    require(pool.blocks_available() == 2 && paged.blocks_used() == 0, "Paged reset did not free its blocks");
    compare(runtime.forward_cached(competitor, {4, 1}), reversed, 2);
    require(competitor.size_bytes() == pool.size_bytes() / pool.block_count() * competitor.blocks_used(),
            "Incorrect paged byte accounting");
    const double utilization = static_cast<double>(competitor.length()) /
                               static_cast<double>(pool.block_size() * competitor.blocks_used());
    std::cout << "paged_bytes=" << pool.size_bytes() << " leased_blocks=" << competitor.blocks_used()
              << " slot_utilization=" << utilization << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 3) {
            throw std::invalid_argument("Usage: kv_cache_test MODEL_DIR [fp32|fp16|bf16|all]");
        }
        const std::string_view selection = argc == 3 ? argv[2] : "all";
        if (selection != "all" && selection != "fp32" && selection != "fp16" && selection != "bf16") {
            throw std::invalid_argument("Usage: kv_cache_test MODEL_DIR [fp32|fp16|bf16|all]");
        }
        Qwen2Checkpoint checkpoint(argv[1]);
        if (selection == "all" || selection == "fp32") {
            std::cout << "checking fp32\n";
            check_cache<float>(checkpoint, DType::Float32, 5e-4f, 1e-3f);
        }
        if (selection == "all" || selection == "fp16") {
            std::cout << "checking fp16\n";
            check_cache<__half>(checkpoint, DType::Float16, 2e-2f, 5e-2f);
        }
        if (selection == "all" || selection == "bf16") {
            std::cout << "checking bf16\n";
            check_cache<__nv_bfloat16>(checkpoint, DType::BFloat16, 2e-1f, 2e-1f);
        }
        std::cout << "Contiguous and interleaved paged appends match full-prefix logits\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
