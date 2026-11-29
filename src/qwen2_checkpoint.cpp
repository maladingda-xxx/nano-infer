#include "nanoinfer/qwen2_checkpoint.hpp"

#include "checkpoint_json.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace nanoinfer {
namespace {

using detail::CheckpointJsonParser;
using detail::Json;
using detail::required;

constexpr std::size_t max_header_bytes = 100'000'000;
constexpr std::size_t max_config_bytes = 1'000'000;
constexpr std::size_t read_chunk = 64 * 1024;
constexpr std::string_view embedding_name = "model.embed_tokens.weight";

struct WeightRecord {
    DType dtype;
    Shape shape;
    std::size_t begin;
    std::size_t end;
};

using WeightRecords = std::map<std::string, WeightRecord, std::less<>>;

std::ifstream open_binary(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Cannot open checkpoint file: " + path.string());
    }
    return stream;
}

std::size_t file_size(std::ifstream& stream) {
    stream.seekg(0, std::ios::end);
    const auto end = stream.tellg();
    if (end < 0 || static_cast<std::uintmax_t>(end) > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("Cannot determine checkpoint file size");
    }
    stream.seekg(0);
    return static_cast<std::size_t>(end);
}

void read_bytes(std::ifstream& stream, char* output, std::size_t bytes) {
    if (bytes > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) ||
        !stream.read(output, static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("Could not read the expected checkpoint bytes");
    }
}

Json read_json_file(const std::filesystem::path& path) {
    auto stream = open_binary(path);
    const auto size = file_size(stream);
    if (size == 0 || size > max_config_bytes) {
        throw std::invalid_argument("Unsupported checkpoint configuration file size");
    }
    std::string text(size, '\0');
    read_bytes(stream, text.data(), text.size());
    return CheckpointJsonParser(text).parse();
}

std::size_t positive_dimension(const Json::Object& object, std::string_view name) {
    const auto value = required(object, name).number<std::size_t>();
    if (value == 0 || value > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Invalid Qwen2 dimension: " + std::string(name));
    }
    return value;
}

float positive_float(const Json::Object& object, std::string_view name) {
    const auto value = required(object, name).number<float>();
    if (!std::isfinite(value) || value <= 0.0f) {
        throw std::invalid_argument("Invalid Qwen2 parameter: " + std::string(name));
    }
    return value;
}

Qwen2Config parse_config(const Json::Object& object) {
    const auto sliding = object.find("use_sliding_window");
    const auto rope_scaling = object.find("rope_scaling");
    if (required(object, "model_type").as<std::string>() != "qwen2" ||
        required(object, "hidden_act").as<std::string>() != "silu" ||
        !required(object, "tie_word_embeddings").as<bool>() ||
        (sliding != object.end() && sliding->second.as<bool>()) ||
        (rope_scaling != object.end() && !std::holds_alternative<std::nullptr_t>(rope_scaling->second.data))) {
        throw std::invalid_argument("Unsupported Qwen2 architecture configuration");
    }
    const Qwen2Config config{
        positive_dimension(object, "vocab_size"),
        positive_dimension(object, "hidden_size"),
        positive_dimension(object, "intermediate_size"),
        positive_dimension(object, "num_hidden_layers"),
        positive_dimension(object, "num_attention_heads"),
        positive_dimension(object, "num_key_value_heads"),
        positive_dimension(object, "max_position_embeddings"),
        positive_float(object, "rms_norm_eps"),
        positive_float(object, "rope_theta"),
    };
    if (config.hidden_size % config.num_attention_heads || config.head_dim() % 2 ||
        config.num_attention_heads % config.num_key_value_heads) {
        throw std::invalid_argument("Qwen2 requires compatible head counts and an even head dimension");
    }
    const auto explicit_width = object.find("head_dim");
    if (explicit_width != object.end() && explicit_width->second.number<std::size_t>() != config.head_dim()) {
        throw std::invalid_argument("Qwen2 head_dim differs from the calculated head width");
    }
    return config;
}

std::vector<std::int64_t> parse_eos(const Json::Object& config, const std::filesystem::path& path, std::size_t vocab) {
    const auto find_eos = [](const Json::Object& object) -> const Json* {
        const auto field = object.find("eos_token_id");
        return field == object.end() || std::holds_alternative<std::nullptr_t>(field->second.data)
            ? nullptr : &field->second;
    };
    Json generation;
    const Json* ids = nullptr;
    if (std::filesystem::exists(path)) {
        generation = read_json_file(path);
        ids = find_eos(generation.as<Json::Object>());
    }
    if (ids == nullptr) {
        ids = find_eos(config);
    }
    if (ids == nullptr) {
        throw std::invalid_argument("Checkpoint requires EOS token IDs");
    }
    std::vector<std::int64_t> result;
    const auto append = [&](const Json& value) {
        const auto id = value.number<std::int64_t>();
        if (id < 0 || static_cast<std::size_t>(id) >= vocab) {
            throw std::invalid_argument("Checkpoint EOS token ID is outside the vocabulary");
        }
        result.push_back(id);
    };
    if (const auto* array = std::get_if<Json::Array>(&ids->data)) {
        for (const auto& value : *array) {
            append(value);
        }
    } else {
        append(*ids);
    }
    if (result.empty()) {
        throw std::invalid_argument("Checkpoint requires at least one EOS token ID");
    }
    return result;
}

DType read_dtype(const Json& value) {
    const auto& dtype = value.as<std::string>();
    if (dtype == "F32") {
        return DType::Float32;
    }
    if (dtype == "F16") {
        return DType::Float16;
    }
    if (dtype == "BF16") {
        return DType::BFloat16;
    }
    throw std::invalid_argument("Unsupported checkpoint tensor dtype: " + dtype);
}

WeightRecord parse_record(const Json& value, std::size_t payload_size) {
    const auto& object = value.as<Json::Object>();
    const auto dtype = read_dtype(required(object, "dtype"));
    std::vector<std::size_t> extents;
    for (const auto& extent : required(object, "shape").as<Json::Array>()) {
        extents.push_back(extent.number<std::size_t>());
    }
    Shape shape(std::move(extents));
    const auto& offsets = required(object, "data_offsets").as<Json::Array>();
    if (offsets.size() != 2) {
        throw std::invalid_argument("Checkpoint tensor requires two byte offsets");
    }
    const auto begin = offsets[0].number<std::size_t>();
    const auto end = offsets[1].number<std::size_t>();
    const auto size = dtype_size(dtype);
    if (begin > end || end > payload_size || (end - begin) % size || (end - begin) / size != shape.element_count()) {
        throw std::invalid_argument("Checkpoint tensor byte range differs from its shape or file bounds");
    }
    return {dtype, std::move(shape), begin, end};
}

void validate_weight_shapes(const WeightRecords& weights, const Qwen2Config& config) {
    // There are 12 weight/bias entries per layer and two shared model weights.
    const auto layers = config.num_hidden_layers;
    const auto head = weights.find("lm_head.weight");
    const std::size_t shared = head == weights.end() ? 2 : 3;
    if (weights.size() < shared || (weights.size() - shared) / 12 != layers ||
        (weights.size() - shared) % 12 != 0) {
        throw std::invalid_argument("Checkpoint tensor count differs from the Qwen2 configuration");
    }
    const auto require_shape = [&](std::string_view key, const Shape& expected) {
        const auto tensor = weights.find(key);
        if (tensor == weights.end() || tensor->second.shape != expected) {
            throw std::invalid_argument("Missing or incorrectly shaped checkpoint tensor: " + std::string(key));
        }
    };
    const auto hidden = config.hidden_size;
    const auto kv = config.kv_width();
    const auto mlp = config.intermediate_size;
    require_shape(embedding_name, {config.vocab_size, hidden});
    require_shape("model.norm.weight", {hidden});
    for (std::size_t i = 0; i < layers; ++i) {
        const std::string prefix = "model.layers." + std::to_string(i) + ".";
        require_shape(prefix + "input_layernorm.weight", {hidden});
        require_shape(prefix + "post_attention_layernorm.weight", {hidden});
        for (const auto* projection : {"q", "k", "v"}) {
            const std::string name = prefix + "self_attn." + projection + "_proj.";
            const auto out = *projection == 'q' ? hidden : kv;
            require_shape(name + "weight", {out, hidden});
            require_shape(name + "bias", {out});
        }
        require_shape(prefix + "self_attn.o_proj.weight", {hidden, hidden});
        require_shape(prefix + "mlp.gate_proj.weight", {mlp, hidden});
        require_shape(prefix + "mlp.up_proj.weight", {mlp, hidden});
        require_shape(prefix + "mlp.down_proj.weight", {hidden, mlp});
    }
    if (head != weights.end()) {
        require_shape("lm_head.weight", {config.vocab_size, hidden});
    }
}

void seek_bytes(std::ifstream& stream, std::size_t position) {
    if (position > static_cast<std::size_t>(std::numeric_limits<std::streamoff>::max()) ||
        !stream.seekg(static_cast<std::streamoff>(position), std::ios::beg)) {
        throw std::runtime_error("Cannot seek to checkpoint tensor data");
    }
}

float read_float(const char* bytes, DType dtype) {
    if (dtype == DType::Float32) {
        float value{};
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    std::uint16_t bits{};
    std::memcpy(&bits, bytes, sizeof(bits));
    if (dtype == DType::Float16) {
        const __half_raw raw{bits};
        return __half2float(__half(raw));
    }
    const std::uint32_t float_bits = static_cast<std::uint32_t>(bits) << 16;
    float value{};
    std::memcpy(&value, &float_bits, sizeof(value));
    return value;
}

void read_weight(std::ifstream& stream, const WeightRecord& record, Tensor& host) {
    if (record.dtype == host.dtype()) {
        read_bytes(stream, static_cast<char*>(host.data()), host.size_bytes());
        return;
    }
    std::array<char, read_chunk> chunk{};
    const auto source_stride = dtype_size(record.dtype);
    const auto destination_stride = dtype_size(host.dtype());
    auto* output = static_cast<char*>(host.data());
    for (std::size_t offset = 0; offset < record.end - record.begin;) {
        const auto size = std::min(chunk.size(), record.end - record.begin - offset);
        read_bytes(stream, chunk.data(), size);
        for (std::size_t i = 0; i < size; i += source_stride) {
            const auto value = read_float(chunk.data() + i, record.dtype);
            if (host.dtype() == DType::Float32) {
                std::memcpy(output, &value, sizeof(value));
            } else if (host.dtype() == DType::Float16) {
                const auto half = __float2half_rn(value);
                std::memcpy(output, &half, sizeof(half));
            } else {
                const auto bfloat = __float2bfloat16_rn(value);
                std::memcpy(output, &bfloat, sizeof(bfloat));
            }
            output += destination_stride;
        }
        offset += size;
    }
}

}  // namespace

struct Qwen2Checkpoint::Impl {
    explicit Impl(const std::filesystem::path& root) : weights_file(open_binary(root / "model.safetensors")) {
        const std::uint16_t endian = 1;
        if (*reinterpret_cast<const unsigned char*>(&endian) != 1) {
            throw std::runtime_error("Checkpoint loading requires a little-endian host");
        }
        const auto config_json = read_json_file(root / "config.json");
        const auto& object = config_json.as<Json::Object>();
        config = parse_config(object);
        eos = parse_eos(object, root / "generation_config.json", config.vocab_size);

        const auto size = file_size(weights_file);
        std::array<char, 8> prefix{};
        read_bytes(weights_file, prefix.data(), prefix.size());
        std::uint64_t header_size = 0;
        for (unsigned i = 0; i < prefix.size(); ++i) {
            header_size |= static_cast<std::uint64_t>(static_cast<unsigned char>(prefix[i])) << (8 * i);
        }
        if (header_size == 0 || header_size > max_header_bytes || header_size > size - prefix.size()) {
            throw std::invalid_argument("Safetensors header length is invalid");
        }
        std::string header(static_cast<std::size_t>(header_size), '\0');
        read_bytes(weights_file, header.data(), header.size());
        if (header.front() != '{') {
            throw std::invalid_argument("Safetensors header must start with an object");
        }
        data_start = prefix.size() + header.size();
        const auto header_json = CheckpointJsonParser(header).parse();
        for (const auto& [name, record] : header_json.as<Json::Object>()) {
            if (name == "__metadata__") {
                for (const auto& entry : record.as<Json::Object>()) {
                    entry.second.as<std::string>();
                }
            } else {
                weights.emplace(name, parse_record(record, size - data_start));
            }
        }
        validate_ranges(size - data_start);
        validate_weight_shapes(weights, config);
        validate_tied_head();
    }

    void validate_ranges(std::size_t payload_size) const {
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        ranges.reserve(weights.size());
        for (const auto& entry : weights) {
            ranges.emplace_back(entry.second.begin, entry.second.end);
        }
        std::sort(ranges.begin(), ranges.end());
        std::size_t offset = 0;
        for (const auto& [begin, end] : ranges) {
            if (begin != offset) {
                throw std::invalid_argument("Safetensors tensor data has overlaps or gaps");
            }
            offset = end;
        }
        if (offset != payload_size) {
            throw std::invalid_argument("Safetensors tensor data does not cover the file payload");
        }
    }

    void validate_tied_head() {
        const auto head = weights.find("lm_head.weight");
        if (head == weights.end()) {
            return;
        }
        const auto& embedding = weights.find(embedding_name)->second;
        const auto& lm = head->second;
        if (lm.dtype != embedding.dtype) {
            throw std::invalid_argument("Explicit LM head dtype differs from the tied embedding");
        }
        std::array<char, read_chunk> first{};
        std::array<char, read_chunk> second{};
        for (std::size_t offset = 0; offset < lm.end - lm.begin;) {
            const auto bytes = std::min(first.size(), lm.end - lm.begin - offset);
            seek_bytes(weights_file, data_start + embedding.begin + offset);
            read_bytes(weights_file, first.data(), bytes);
            seek_bytes(weights_file, data_start + lm.begin + offset);
            read_bytes(weights_file, second.data(), bytes);
            if (std::memcmp(first.data(), second.data(), bytes) != 0) {
                throw std::invalid_argument("Explicit LM head differs from the tied embedding");
            }
            offset += bytes;
        }
    }

    Qwen2Config config{};
    std::vector<std::int64_t> eos;
    std::ifstream weights_file;
    WeightRecords weights;
    std::size_t data_start = 0;
};

Qwen2Checkpoint::Qwen2Checkpoint(const std::filesystem::path& model_dir) : impl_(std::make_unique<Impl>(model_dir)) {}
Qwen2Checkpoint::~Qwen2Checkpoint() = default;

const Qwen2Config& Qwen2Checkpoint::config() const noexcept { return impl_->config; }
const std::vector<std::int64_t>& Qwen2Checkpoint::eos_ids() const noexcept { return impl_->eos; }
std::size_t Qwen2Checkpoint::weight_count() const noexcept { return impl_->weights.size(); }

Tensor Qwen2Checkpoint::load_weight(std::string_view name, DType dtype, Device device) {
    if (dtype != DType::Float32 && dtype != DType::Float16 && dtype != DType::BFloat16) {
        throw std::invalid_argument("Runtime weights must use FP32, FP16 or BF16");
    }
    const auto record = impl_->weights.find(name);
    if (record == impl_->weights.end()) {
        throw std::invalid_argument("Unknown checkpoint tensor: " + std::string(name));
    }
    const auto& tensor = record->second;
    Tensor host(Device::cpu(), dtype, tensor.shape);
    seek_bytes(impl_->weights_file, impl_->data_start + tensor.begin);
    read_weight(impl_->weights_file, tensor, host);
    if (device.is_cuda()) {
        Tensor uploaded(device, dtype, tensor.shape);
        uploaded.copy_from(host);
        return uploaded;
    }
    return host;
}

}  // namespace nanoinfer
