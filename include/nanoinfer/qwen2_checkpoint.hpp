#pragma once

#include "nanoinfer/tensor.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace nanoinfer {

struct Qwen2Config {
    std::size_t vocab_size;
    std::size_t hidden_size;
    std::size_t intermediate_size;
    std::size_t num_hidden_layers;
    std::size_t num_attention_heads;
    std::size_t num_key_value_heads;
    std::size_t max_position_embeddings;
    float rms_norm_eps;
    float rope_theta;

    std::size_t head_dim() const { return hidden_size / num_attention_heads; }
    std::size_t kv_width() const { return num_key_value_heads * head_dim(); }
};

// Owns a read-only single-file checkpoint and validates it before weight allocation.
class Qwen2Checkpoint {
public:
    explicit Qwen2Checkpoint(const std::filesystem::path& model_dir);
    ~Qwen2Checkpoint();
    Qwen2Checkpoint(const Qwen2Checkpoint&) = delete;
    Qwen2Checkpoint& operator=(const Qwen2Checkpoint&) = delete;

    const Qwen2Config& config() const noexcept;
    const std::vector<std::int64_t>& eos_ids() const noexcept;
    std::size_t weight_count() const noexcept;

    // Returns owned FP32 or FP16 storage on the requested device. Reads are serialized by the caller.
    Tensor load_weight(std::string_view name, DType dtype, Device device = Device::cpu());

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nanoinfer
