#pragma once

#include "nanoinfer/qwen2_checkpoint.hpp"
#include "nanoinfer/sampling.hpp"

namespace nanoinfer {

class Qwen2PagedPool {
public:
    Qwen2PagedPool(Qwen2PagedPool&&) noexcept = default;
    Qwen2PagedPool& operator=(Qwen2PagedPool&&) noexcept = default;

    std::size_t block_size() const noexcept;
    std::size_t blocks_available() const noexcept;
    std::size_t block_count() const noexcept;
    std::size_t size_bytes() const noexcept;

private:
    friend class Qwen2Runtime;
    friend class Qwen2KvCache;
    struct Impl;
    explicit Qwen2PagedPool(std::shared_ptr<Impl> impl);
    std::shared_ptr<Impl> impl_;
};

class Qwen2KvCache {
public:
    Qwen2KvCache(Qwen2KvCache&&) noexcept;
    Qwen2KvCache& operator=(Qwen2KvCache&&) noexcept;
    ~Qwen2KvCache();

    std::size_t length() const noexcept;
    std::size_t capacity() const noexcept;
    std::size_t size_bytes() const noexcept;
    std::size_t blocks_used() const noexcept;
    void reset() noexcept;

private:
    friend class Qwen2Runtime;
    struct Impl;
    explicit Qwen2KvCache(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

struct GenerationMetrics {
    double ttft_ms = 0;
    double decode_ms = 0;
    std::size_t cache_bytes = 0;
};

struct Qwen2DecodeInput {
    Qwen2KvCache& cache;
    const std::vector<std::int64_t>& tokens;
    Sampler* sampler = nullptr;
};

// A single-stream Qwen2 session. Weights and workspace live on one CUDA device.
// Serialize calls on one session. Forward is synchronous and returns CPU logits.
class Qwen2Runtime {
public:
    Qwen2Runtime(Qwen2Checkpoint& checkpoint, Device device, DType dtype);
    ~Qwen2Runtime();
    Qwen2Runtime(const Qwen2Runtime&) = delete;
    Qwen2Runtime& operator=(const Qwen2Runtime&) = delete;

    const Qwen2Config& config() const noexcept;
    bool is_eos(std::int64_t token) const noexcept;
    std::size_t workspace_bytes() const noexcept;
    Tensor forward(const std::vector<std::int64_t>& tokens, bool last_only = false,
                   std::vector<Tensor>* decoder_outputs = nullptr);
    std::vector<std::int64_t> generate(const std::vector<std::int64_t>& prompt, std::size_t max_new_tokens,
                                       GenerationMetrics* metrics = nullptr, bool ignore_eos = false);
    Qwen2KvCache make_cache(std::size_t capacity) const;
    Qwen2PagedPool make_paged_pool(std::size_t block_count, std::size_t block_size) const;
    Qwen2KvCache make_paged_cache(Qwen2PagedPool& pool, std::size_t capacity) const;
    Tensor forward_cached(Qwen2KvCache& cache, const std::vector<std::int64_t>& tokens, bool last_only = false,
                          std::vector<Tensor>* decoder_outputs = nullptr);
    // Appends tokens to the cache and returns the greedy next token selected on the device.
    std::int64_t forward_cached_greedy(Qwen2KvCache& cache, const std::vector<std::int64_t>& tokens);
    std::vector<std::int64_t> generate_cached(const std::vector<std::int64_t>& prompt, std::size_t max_new_tokens,
                                              GenerationMetrics* metrics = nullptr, bool ignore_eos = false);
    std::vector<std::int64_t> decode_batch(const std::vector<Qwen2DecodeInput>& inputs);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nanoinfer
