#include "nanoinfer/qwen2_checkpoint.hpp"

#include <charconv>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {

std::size_t parse_size(std::string_view value) {
    std::size_t result{};
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
        throw std::invalid_argument("Weight sample offset and count must be nonnegative integers");
    }
    return result;
}

void print_weight(nanoinfer::Qwen2Checkpoint& checkpoint, const char* name, std::string_view type,
                  std::size_t offset, std::size_t count) {
    using nanoinfer::DType;
    if (type != "fp32" && type != "fp16") {
        throw std::invalid_argument("Sample dtype must be fp32 or fp16");
    }
    const auto tensor = checkpoint.load_weight(name, type == "fp32" ? DType::Float32 : DType::Float16);
    const auto elements = tensor.shape().element_count();
    if (offset > elements || count > elements - offset) {
        throw std::invalid_argument("Weight sample range is outside the tensor");
    }
    const auto stride = nanoinfer::dtype_size(tensor.dtype());
    const auto* bytes = static_cast<const char*>(tensor.data());
    std::cout << '[';
    for (std::size_t i = 0; i < count; ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, bytes + (offset + i) * stride, stride);
        if (i) {
            std::cout << ',';
        }
        std::cout << bits;
    }
    std::cout << "]\n";
}

void print_config(const nanoinfer::Qwen2Checkpoint& checkpoint) {
    const auto& config = checkpoint.config();
    std::cout << "{\"hidden_size\":" << config.hidden_size
              << ",\"intermediate_size\":" << config.intermediate_size
              << ",\"num_hidden_layers\":" << config.num_hidden_layers
              << ",\"num_attention_heads\":" << config.num_attention_heads
              << ",\"num_key_value_heads\":" << config.num_key_value_heads
              << ",\"head_dim\":" << config.head_dim()
              << ",\"max_position_embeddings\":" << config.max_position_embeddings
              << ",\"vocab_size\":" << config.vocab_size
              << ",\"weights\":" << checkpoint.weight_count() << ",\"eos_token_id\":[";
    const auto& eos = checkpoint.eos_ids();
    for (std::size_t i = 0; i < eos.size(); ++i) {
        if (i) {
            std::cout << ',';
        }
        std::cout << eos[i];
    }
    std::cout << "]}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2 && (argc != 7 || std::string_view(argv[2]) != "--weight")) {
            throw std::invalid_argument("Usage: inspect_checkpoint MODEL_DIR [--weight NAME fp32|fp16 OFFSET COUNT]");
        }
        nanoinfer::Qwen2Checkpoint checkpoint(argv[1]);
        if (argc == 2) {
            print_config(checkpoint);
        } else {
            print_weight(checkpoint, argv[3], argv[4], parse_size(argv[5]), parse_size(argv[6]));
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
