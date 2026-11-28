#include "nanoinfer/qwen2_runtime.hpp"

#include <cuda_fp16.h>

#include <cmath>
#include <iostream>
#include <stdexcept>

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
void check_cache(Qwen2Checkpoint& checkpoint, DType dtype, float rtol, float atol) {
    Qwen2Runtime runtime(checkpoint, Device::cuda(), dtype);
    constexpr std::size_t capacity = 5;
    auto cache = runtime.make_cache(capacity);
    const auto bytes = cache.size_bytes();
    const auto& config = checkpoint.config();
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
    compare_rows<T>(runtime.forward_cached(cache, {1, 4}), full, 0, rtol, atol);
    compare_rows<T>(runtime.forward_cached(cache, {7, 10}), full, 2, rtol, atol);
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
    compare_rows<T>(runtime.forward_cached(cache, {10, 7, 4}), reversed, 0, rtol, atol);
    compare_rows<T>(runtime.forward_cached(cache, {1}, true), reversed, 3, rtol, atol);

    auto pool = runtime.make_paged_pool(3, 2);
    auto paged = runtime.make_paged_cache(pool, 5);
    auto competitor = runtime.make_paged_cache(pool, 5);
    compare_rows<T>(runtime.forward_cached(paged, {1, 4}), full, 0, rtol, atol);
    compare_rows<T>(runtime.forward_cached(competitor, {10, 7}), reversed, 0, rtol, atol);
    compare_rows<T>(runtime.forward_cached(paged, {7, 10}), full, 2, rtol, atol);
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
    compare_rows<T>(runtime.forward_cached(competitor, {4, 1}), reversed, 2, rtol, atol);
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
        if (argc != 2) {
            throw std::invalid_argument("Usage: kv_cache_test MODEL_DIR");
        }
        Qwen2Checkpoint checkpoint(argv[1]);
        check_cache<float>(checkpoint, DType::Float32, 5e-4f, 1e-3f);
        check_cache<__half>(checkpoint, DType::Float16, 2e-2f, 5e-2f);
        std::cout << "Contiguous and interleaved paged appends match full-prefix logits\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
