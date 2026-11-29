#include "nanoinfer/qwen2_runtime.hpp"

#include "attention_launcher.hpp"
#include "cuda_device_guard.hpp"
#include "embedding_launcher.hpp"
#include "nanoinfer/cublas_gemm.hpp"
#include "nanoinfer/kv_block_allocator.hpp"
#include "operator_checks.hpp"
#include "qwen2_kernels.hpp"
#include "transformer_launcher.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace nanoinfer {
namespace {

using detail::checked_product;
using detail::launch_rms_norm;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

enum class Slot : unsigned {
    Tokens, Status, Hidden, Normalized, Projection, Packed, Query, Key, Value,
    Attended, Delta, Gate, Up, Activated, Scores, Probabilities, Cosine, Sine,
    Logits, Next, Count,
};

class Layout {
public:
    void add(Slot slot, std::size_t elements, std::size_t bytes) {
        const auto size = checked_product(elements, bytes);
        constexpr std::size_t alignment = 256;
        const auto limit = std::numeric_limits<std::size_t>::max();
        if (size_ > limit - (alignment - 1)) {
            throw std::overflow_error("Qwen workspace alignment exceeds size_t");
        }
        const auto offset = (size_ + alignment - 1) / alignment * alignment;
        if (size > limit - offset) {
            throw std::overflow_error("Qwen workspace exceeds size_t");
        }
        offsets_[static_cast<unsigned>(slot)] = offset;
        size_ = offset + size;
    }

    std::size_t size() const noexcept { return size_; }
    std::size_t offset(Slot slot) const noexcept { return offsets_[static_cast<unsigned>(slot)]; }

private:
    std::array<std::size_t, static_cast<unsigned>(Slot::Count)> offsets_{};
    std::size_t size_ = 0;
};

std::size_t attention_elements(const Qwen2Config& config, std::size_t tokens, std::size_t keys) {
    return checked_product(checked_product(tokens, keys), config.num_attention_heads);
}

Layout batch_workspace(const Qwen2Config& config, std::size_t tokens, std::size_t output_rows,
                       std::size_t attention, std::size_t bytes) {
    const auto hidden = checked_product(tokens, config.hidden_size);
    const auto kv = checked_product(tokens, config.kv_width());
    const auto mlp = checked_product(tokens, config.intermediate_size);
    const auto positions = checked_product(tokens, config.head_dim());
    Layout layout;
    layout.add(Slot::Tokens, tokens, sizeof(std::int64_t));
    layout.add(Slot::Status, 1, sizeof(std::int32_t));
    layout.add(Slot::Projection, hidden, sizeof(float));

    for (const auto item : {Slot::Hidden, Slot::Normalized, Slot::Packed, Slot::Query, Slot::Attended, Slot::Delta}) {
        layout.add(item, hidden, bytes);
    }
    for (const auto item : {Slot::Key, Slot::Value}) {
        layout.add(item, kv, bytes);
    }
    for (const auto item : {Slot::Gate, Slot::Up, Slot::Activated}) {
        layout.add(item, mlp, bytes);
    }
    layout.add(Slot::Scores, attention, bytes);
    layout.add(Slot::Probabilities, attention, bytes);
    layout.add(Slot::Cosine, positions, bytes);
    layout.add(Slot::Sine, positions, bytes);
    layout.add(Slot::Logits, checked_product(output_rows, config.vocab_size), bytes);
    layout.add(Slot::Next, output_rows, sizeof(std::int64_t));
    return layout;
}

Layout workspace_layout(const Qwen2Config& config, std::size_t tokens, std::size_t keys,
                        std::size_t output_rows, std::size_t bytes) {
    return batch_workspace(config, tokens, output_rows, attention_elements(config, tokens, keys), bytes);
}

int precision_bytes(DType dtype) {
    if (dtype != DType::Float32 && dtype != DType::Float16 && dtype != DType::BFloat16) {
        throw std::invalid_argument("Qwen runtime requires FP32, FP16 or BF16");
    }
    return static_cast<int>(dtype_size(dtype));
}

struct LayerWeights {
    Tensor attention_norm;
    Tensor query;
    Tensor query_bias;
    Tensor key;
    Tensor key_bias;
    Tensor value;
    Tensor value_bias;
    Tensor attention_out;
    Tensor mlp_norm;
    Tensor gate;
    Tensor up;
    Tensor down;
};

LayerWeights load_layer(Qwen2Checkpoint& checkpoint, std::size_t index, Device device, DType dtype) {
    const std::string prefix = "model.layers." + std::to_string(index) + ".";
    const auto read = [&](const char* name) { return checkpoint.load_weight(prefix + name, dtype, device); };
    return {
        read("input_layernorm.weight"),
        read("self_attn.q_proj.weight"), read("self_attn.q_proj.bias"),
        read("self_attn.k_proj.weight"), read("self_attn.k_proj.bias"),
        read("self_attn.v_proj.weight"), read("self_attn.v_proj.bias"),
        read("self_attn.o_proj.weight"),
        read("post_attention_layernorm.weight"),
        read("mlp.gate_proj.weight"), read("mlp.up_proj.weight"), read("mlp.down_proj.weight"),
    };
}

}  // namespace

struct Qwen2PagedPool::Impl {
    Impl(Device device, const Qwen2Config& config, int bytes, std::size_t count, std::size_t tokens,
         std::shared_ptr<const int> identity)
        : owner(std::move(identity)), allocator(count), block_size(tokens), capacity(checked_product(count, tokens)),
          plane_bytes(checked_product(checked_product(capacity, config.kv_width()), bytes)),
          storage(device, checked_product(checked_product(config.num_hidden_layers, 2), plane_bytes)) {}

    std::shared_ptr<const int> owner;
    KvBlockAllocator allocator;
    std::size_t block_size;
    std::size_t capacity;
    std::size_t plane_bytes;
    Buffer storage;
};

Qwen2PagedPool::Qwen2PagedPool(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
std::size_t Qwen2PagedPool::block_size() const noexcept { return impl_ ? impl_->block_size : 0; }
std::size_t Qwen2PagedPool::blocks_available() const noexcept { return impl_ ? impl_->allocator.available() : 0; }
std::size_t Qwen2PagedPool::block_count() const noexcept { return impl_ ? impl_->allocator.capacity() : 0; }
std::size_t Qwen2PagedPool::size_bytes() const noexcept { return impl_ ? impl_->storage.size_bytes() : 0; }

struct Qwen2KvCache::Impl {
    Impl(Device device, std::size_t token_capacity, std::size_t layers, std::size_t kv_width,
         int bytes, std::shared_ptr<const int> identity)
        : owner(std::move(identity)), capacity(token_capacity),
          plane_bytes(checked_product(checked_product(capacity, kv_width), bytes)),
          storage(device, checked_product(checked_product(layers, 2), plane_bytes)), device_table(device, 0) {}

    Impl(std::shared_ptr<Qwen2PagedPool::Impl> shared_pool, std::size_t token_capacity)
        : owner(shared_pool->owner), capacity(token_capacity), plane_bytes(shared_pool->plane_bytes),
          storage(shared_pool->storage.device(), 0), pool(std::move(shared_pool)),
          device_table(pool->storage.device(), checked_product(blocks_for(token_capacity), sizeof(std::int32_t))) {
        const auto max_pages = blocks_for(token_capacity);
        blocks.reserve(max_pages);
        leases.reserve(max_pages);
    }

    void* plane(std::size_t i) {
        auto* data = pool ? pool->storage.data() : storage.data();
        return static_cast<std::byte*>(data) + i * plane_bytes;
    }

    std::size_t physical_stride() const noexcept { return pool ? pool->capacity : capacity; }
    std::size_t page_size() const noexcept { return pool ? pool->block_size : 0; }
    const std::int32_t* block_table() const noexcept {
        return static_cast<const std::int32_t*>(device_table.data());
    }

    std::size_t blocks_for(std::size_t positions) const noexcept {
        return positions == 0 ? 0 : 1 + (positions - 1) / pool->block_size;
    }

    void prepare_append(std::size_t count, cudaStream_t stream) {
        if (!pool) {
            return;
        }
        const auto required = blocks_for(length + count);
        if (required <= blocks.size()) {
            return;
        }
        const auto previous = blocks.size();
        leases.push_back(pool->allocator.acquire(required - previous));
        const auto& added = leases.back().blocks();
        blocks.insert(blocks.end(), added.begin(), added.end());
        auto* table = static_cast<std::int32_t*>(device_table.data());
        NANOINFER_CUDA_CHECK(cudaMemcpyAsync(table + previous, blocks.data() + previous,
                                            added.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    }

    void rollback(std::size_t committed_blocks) noexcept {
        while (blocks.size() > committed_blocks) {
            blocks.resize(blocks.size() - leases.back().blocks().size());
            leases.pop_back();
        }
    }

    std::size_t allocated_bytes() const noexcept {
        if (!pool) {
            return storage.size_bytes();
        }
        return blocks.size() * (pool->storage.size_bytes() / pool->allocator.capacity());
    }

    std::shared_ptr<const int> owner;
    std::size_t length = 0;
    std::size_t capacity;
    std::size_t plane_bytes;
    Buffer storage;
    std::shared_ptr<Qwen2PagedPool::Impl> pool;
    Buffer device_table;
    std::vector<std::int32_t> blocks;
    std::vector<KvBlockAllocator::Lease> leases;
};

Qwen2KvCache::Qwen2KvCache(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Qwen2KvCache::Qwen2KvCache(Qwen2KvCache&&) noexcept = default;
Qwen2KvCache& Qwen2KvCache::operator=(Qwen2KvCache&&) noexcept = default;
Qwen2KvCache::~Qwen2KvCache() = default;
std::size_t Qwen2KvCache::length() const noexcept { return impl_ ? impl_->length : 0; }
std::size_t Qwen2KvCache::capacity() const noexcept { return impl_ ? impl_->capacity : 0; }
std::size_t Qwen2KvCache::size_bytes() const noexcept { return impl_ ? impl_->allocated_bytes() : 0; }
std::size_t Qwen2KvCache::blocks_used() const noexcept { return impl_ ? impl_->blocks.size() : 0; }
void Qwen2KvCache::reset() noexcept {
    if (impl_) {
        impl_->length = 0;
        impl_->rollback(0);
    }
}

struct Qwen2Runtime::Impl {
    struct Step {
        std::size_t offset;
        std::size_t tokens;
        Qwen2KvCache::Impl* cache;

        std::size_t start() const noexcept { return cache == nullptr ? 0 : cache->length; }
    };

    Impl(Qwen2Checkpoint& checkpoint, Device device, DType precision)
        : config(checkpoint.config()), eos(checkpoint.eos_ids()), dtype(precision), bytes(precision_bytes(precision)),
          stream(device), gemm(stream), embedding(checkpoint.load_weight("model.embed_tokens.weight", dtype, device)),
          final_norm(checkpoint.load_weight("model.norm.weight", dtype, device)), workspace(device, 0) {
        layers.reserve(config.num_hidden_layers);
        for (std::size_t index = 0; index < config.num_hidden_layers; ++index) {
            layers.push_back(load_layer(checkpoint, index, device, dtype));
        }
    }

    void validate_tokens(const std::vector<std::int64_t>& tokens) const {
        if (tokens.empty() || tokens.size() > config.max_position_embeddings) {
            throw std::invalid_argument("Qwen runtime prompt length is outside the context window");
        }
        for (auto token : tokens) {
            if (token < 0 || static_cast<std::size_t>(token) >= config.vocab_size) {
                throw std::invalid_argument("Qwen runtime token ID is outside the vocabulary");
            }
        }
    }

    void* pointer(Slot slot, std::size_t element_offset = 0) {
        return static_cast<std::byte*>(workspace.data()) + layout.offset(slot) + element_offset * bytes;
    }

    Tensor download(Slot slot, const Shape& shape, std::size_t element_offset = 0) {
        Tensor result(Device::cpu(), dtype, shape);
        NANOINFER_CUDA_CHECK(cudaMemcpyAsync(result.data(), pointer(slot, element_offset), result.size_bytes(),
                                            cudaMemcpyDeviceToHost, stream.native_handle()));
        stream.synchronize();
        return result;
    }

    void project_heads(const Tensor& weight, const Tensor& bias, std::size_t tokens, std::size_t heads,
                       Slot output, bool rotary, const std::vector<Step>& steps) {
        const auto width = config.head_dim();
        const auto columns = heads * width;
        const auto handle = stream.native_handle();
        auto* projection = static_cast<float*>(pointer(Slot::Projection));
        gemm.run(pointer(Slot::Normalized), weight.data(), projection, tokens, columns, config.hidden_size, dtype, true);
        for (const auto& step : steps) {
            const auto offset = step.offset * columns;
            auto* result = pointer(output, offset);
            auto* packed = rotary ? pointer(Slot::Packed, offset) : result;
            detail::qwen_pack_projection(projection + offset, bias.data(), packed, step.tokens, heads, width, dtype,
                                         handle);
            if (rotary) {
                const auto table_offset = step.offset * width;
                detail::launch_rope(packed, pointer(Slot::Cosine, table_offset), pointer(Slot::Sine, table_offset),
                                    result, step.tokens * columns, step.tokens, width, dtype, stream.device(), handle);
            }
        }
    }

    void attend(std::size_t layer_index, const Step& step) {
        const auto width = config.head_dim();
        const auto heads = config.num_attention_heads;
        const auto kv_heads = config.num_key_value_heads;
        const auto hidden_offset = step.offset * config.hidden_size;
        const auto kv_offset = step.offset * config.kv_width();
        const auto device = stream.device();
        const auto handle = stream.native_handle();
        const auto tokens = step.tokens;
        auto* cache = step.cache;
        auto* query = pointer(Slot::Query, hidden_offset);
        auto* key = pointer(Slot::Key, kv_offset);
        auto* value = pointer(Slot::Value, kv_offset);
        auto* attended = pointer(Slot::Attended, hidden_offset);
        const auto start = step.start();
        const auto keys = start + tokens;
        const auto key_stride = cache == nullptr ? tokens : cache->physical_stride();
        const auto* block_table = cache == nullptr ? nullptr : cache->block_table();
        const auto block_size = cache == nullptr ? 0 : cache->page_size();
        if (cache != nullptr) {
            auto* key_plane = cache->plane(2 * layer_index);
            auto* value_plane = cache->plane(2 * layer_index + 1);
            detail::qwen_append_cache(key, value, key_plane, value_plane, kv_heads, tokens, width, start,
                                       key_stride, dtype, handle, block_table, block_size);
            key = key_plane;
            value = value_plane;
        }
        detail::launch_attention(query, key, value, pointer(Slot::Scores), pointer(Slot::Probabilities), attended,
                                 {1, heads, kv_heads, tokens, keys, width, start, key_stride, block_table, block_size},
                                 dtype, device, handle);
        detail::qwen_unpack_attention(attended, pointer(Slot::Packed, hidden_offset), tokens, heads, width, dtype, handle);
    }

    void run_decoder_layer(std::size_t layer_index, std::size_t tokens, const std::vector<Step>& steps) {
        const auto& layer = layers[layer_index];
        const auto device = stream.device();
        const auto handle = stream.native_handle();
        const auto hidden = config.hidden_size;
        const auto heads = config.num_attention_heads;
        const auto kv_heads = config.num_key_value_heads;
        const auto mlp = config.intermediate_size;

        auto* activations = pointer(Slot::Hidden);
        auto* normalized = pointer(Slot::Normalized);
        auto* delta = pointer(Slot::Delta);

        launch_rms_norm(activations, layer.attention_norm.data(), normalized, tokens, hidden, config.rms_norm_eps,
                        dtype, device, handle);
        project_heads(layer.query, layer.query_bias, tokens, heads, Slot::Query, true, steps);
        project_heads(layer.key, layer.key_bias, tokens, kv_heads, Slot::Key, true, steps);
        project_heads(layer.value, layer.value_bias, tokens, kv_heads, Slot::Value, false, steps);
        for (const auto& step : steps) {
            attend(layer_index, step);
        }
        gemm.run(pointer(Slot::Packed), layer.attention_out.data(), delta, tokens, hidden, hidden, dtype);
        detail::qwen_add_residual(activations, delta, tokens * hidden, dtype, handle);

        launch_rms_norm(activations, layer.mlp_norm.data(), normalized, tokens, hidden, config.rms_norm_eps,
                        dtype, device, handle);
        auto* gate = pointer(Slot::Gate);
        auto* up = pointer(Slot::Up);
        auto* activated = pointer(Slot::Activated);
        gemm.run(normalized, layer.gate.data(), gate, tokens, mlp, hidden, dtype);
        gemm.run(normalized, layer.up.data(), up, tokens, mlp, hidden, dtype);
        detail::launch_activation(gate, up, activated, tokens * mlp, true, dtype, device, handle);
        gemm.run(activated, layer.down.data(), delta, tokens, hidden, mlp, dtype);
        detail::qwen_add_residual(activations, delta, tokens * hidden, dtype, handle);
    }

    void reserve(std::size_t size) {
        if (size > workspace.size_bytes()) {
            workspace = Buffer(stream.device(), size);
        }
    }

    void enqueue_steps(const std::vector<std::int64_t>& ids, std::size_t output_rows, std::vector<Tensor>* trace,
                       const std::vector<Step>& steps) {
        const auto tokens = ids.size();
        const auto hidden = config.hidden_size;
        const auto device = stream.device();
        const auto handle = stream.native_handle();
        std::size_t attention = 0;
        for (const auto& step : steps) {
            attention = std::max(attention, attention_elements(config, step.tokens, step.start() + step.tokens));
        }
        const auto required = batch_workspace(config, tokens, output_rows, attention, bytes);
        reserve(required.size());
        layout = required;
        NANOINFER_CUDA_CHECK(cudaMemcpyAsync(pointer(Slot::Tokens), ids.data(), tokens * sizeof(std::int64_t),
                                            cudaMemcpyHostToDevice, handle));
        detail::launch_embedding(embedding.data(), pointer(Slot::Tokens), pointer(Slot::Hidden),
                                 static_cast<std::int32_t*>(pointer(Slot::Status)), config.vocab_size, hidden, tokens,
                                 bytes, sizeof(std::int64_t), device, handle);
        for (const auto& step : steps) {
            const auto table_offset = step.offset * config.head_dim();
            detail::qwen_rotary_tables(pointer(Slot::Cosine, table_offset), pointer(Slot::Sine, table_offset),
                                       step.tokens, config.head_dim(), step.start(), config.rope_theta, dtype, handle);
        }
        for (std::size_t i = 0; i < layers.size(); ++i) {
            run_decoder_layer(i, tokens, steps);
            if (trace != nullptr) {
                trace->push_back(download(Slot::Hidden, {tokens, hidden}));
            }
        }

        launch_rms_norm(pointer(Slot::Hidden), final_norm.data(), pointer(Slot::Normalized), tokens, hidden,
                        config.rms_norm_eps, dtype, device, handle);
        const auto* projected = pointer(Slot::Normalized, (tokens - output_rows) * hidden);
        if (steps.size() > 1) {
            for (std::size_t i = 0; i < steps.size(); ++i) {
                const auto& step = steps[i];
                const auto row = step.offset + step.tokens - 1;
                NANOINFER_CUDA_CHECK(cudaMemcpyAsync(pointer(Slot::Packed, i * hidden),
                                                    pointer(Slot::Normalized, row * hidden),
                                                    hidden * bytes, cudaMemcpyDeviceToDevice, handle));
            }
            projected = pointer(Slot::Packed);
        }
        gemm.run(projected, embedding.data(), pointer(Slot::Logits), output_rows, config.vocab_size, hidden, dtype);
    }

    void enqueue(const std::vector<std::int64_t>& ids, std::size_t output_rows, std::vector<Tensor>* trace,
                 Qwen2KvCache::Impl* cache = nullptr) {
        enqueue_steps(ids, output_rows, trace, {{0, ids.size(), cache}});
    }

    void select_tokens(std::int64_t* output, std::size_t rows) {
        const auto handle = stream.native_handle();
        auto* next = static_cast<std::int64_t*>(pointer(Slot::Next));
        detail::launch_argmax(pointer(Slot::Logits), next, rows, config.vocab_size, dtype, stream.device(), handle);
        NANOINFER_CUDA_CHECK(cudaMemcpyAsync(output, next, rows * sizeof(std::int64_t), cudaMemcpyDeviceToHost, handle));
        stream.synchronize();
    }

    std::int64_t select_token() {
        std::int64_t token = 0;
        select_tokens(&token, 1);
        return token;
    }

    std::int64_t sample_row(std::size_t row, Sampler& sampler) {
        const auto count = config.vocab_size;
        const auto host = download(Slot::Logits, {count}, row * count);
        if (dtype == DType::Float32) {
            return sampler.select(static_cast<const float*>(host.data()), count);
        }
        std::vector<float> values(count);
        if (dtype == DType::Float16) {
            const auto* half = static_cast<const __half*>(host.data());
            std::transform(half, half + count, values.begin(), [](const __half value) { return __half2float(value); });
        } else {
            const auto* bfloat = static_cast<const __nv_bfloat16*>(host.data());
            std::transform(bfloat, bfloat + count, values.begin(), [](const __nv_bfloat16 value) {
                return __bfloat162float(value);
            });
        }
        return sampler.select(values.data(), count);
    }

    bool is_eos(std::int64_t token) const {
        return std::find(eos.begin(), eos.end(), token) != eos.end();
    }

    template <typename Operation>
    auto with_device(Operation operation) {
        const detail::CudaDeviceGuard guard(stream.device());
        try {
            return operation();
        } catch (...) {
            detail::report_cuda_cleanup(cudaStreamSynchronize(stream.native_handle()), "wait for failed Qwen request");
            throw;
        }
    }

    Qwen2Config config;
    std::vector<std::int64_t> eos;
    DType dtype;
    int bytes;
    Stream stream;
    CublasGemm gemm;
    Tensor embedding;
    Tensor final_norm;
    std::vector<LayerWeights> layers;
    std::shared_ptr<const int> identity = std::make_shared<const int>(0);
    Buffer workspace;
    Layout layout;
};

Qwen2Runtime::Qwen2Runtime(Qwen2Checkpoint& checkpoint, Device device, DType dtype)
    : impl_(std::make_unique<Impl>(checkpoint, device, dtype)) {}
Qwen2Runtime::~Qwen2Runtime() = default;
const Qwen2Config& Qwen2Runtime::config() const noexcept { return impl_->config; }
bool Qwen2Runtime::is_eos(std::int64_t token) const noexcept { return impl_->is_eos(token); }
std::size_t Qwen2Runtime::workspace_bytes() const noexcept { return impl_->workspace.size_bytes(); }

Tensor Qwen2Runtime::forward(const std::vector<std::int64_t>& tokens, bool last_only,
                             std::vector<Tensor>* decoder_outputs) {
    impl_->validate_tokens(tokens);
    return impl_->with_device([&] {
        std::vector<Tensor> trace;
        const auto rows = last_only ? 1 : tokens.size();
        impl_->enqueue(tokens, rows, decoder_outputs == nullptr ? nullptr : &trace);
        auto logits = impl_->download(Slot::Logits, {rows, impl_->config.vocab_size});
        if (decoder_outputs != nullptr) {
            *decoder_outputs = std::move(trace);
        }
        return logits;
    });
}

std::vector<std::int64_t> Qwen2Runtime::generate(const std::vector<std::int64_t>& prompt, std::size_t max_new_tokens,
                                                GenerationMetrics* metrics, bool ignore_eos) {
    impl_->validate_tokens(prompt);
    if (max_new_tokens == 0 || max_new_tokens > impl_->config.max_position_embeddings - prompt.size()) {
        throw std::invalid_argument("Qwen runtime generation length is outside the context window");
    }
    auto prefix = prompt;
    prefix.reserve(prefix.size() + max_new_tokens);
    std::vector<std::int64_t> result;
    result.reserve(max_new_tokens);
    return impl_->with_device([&] {
        const auto longest = prompt.size() + max_new_tokens - 1;
        impl_->reserve(workspace_layout(impl_->config, longest, longest, 1, impl_->bytes).size());
        const auto start = Clock::now();
        auto first = start;
        for (std::size_t step = 0; step < max_new_tokens; ++step) {
            impl_->enqueue(prefix, 1, nullptr);
            const auto token = impl_->select_token();
            result.push_back(token);
            if (step == 0) {
                first = Clock::now();
            }
            if (!ignore_eos && impl_->is_eos(token)) {
                break;
            }
            prefix.push_back(token);
        }
        if (metrics != nullptr) {
            *metrics = {elapsed_ms(start, first), elapsed_ms(first, Clock::now()), 0};
        }
        return result;
    });
}

Qwen2KvCache Qwen2Runtime::make_cache(std::size_t capacity) const {
    if (capacity == 0 || capacity > impl_->config.max_position_embeddings) {
        throw std::invalid_argument("Qwen cache capacity is outside the context window");
    }
    return Qwen2KvCache(std::make_unique<Qwen2KvCache::Impl>(
        impl_->stream.device(), capacity, impl_->layers.size(), impl_->config.kv_width(), impl_->bytes, impl_->identity));
}

Qwen2PagedPool Qwen2Runtime::make_paged_pool(std::size_t block_count, std::size_t block_size) const {
    if (block_size == 0 || block_size > impl_->config.max_position_embeddings) {
        throw std::invalid_argument("Qwen paged pool has an invalid block size");
    }
    return Qwen2PagedPool(std::make_shared<Qwen2PagedPool::Impl>(
        impl_->stream.device(), impl_->config, impl_->bytes, block_count, block_size, impl_->identity));
}

Qwen2KvCache Qwen2Runtime::make_paged_cache(Qwen2PagedPool& pool, std::size_t capacity) const {
    if (!pool.impl_ || pool.impl_->owner != impl_->identity) {
        throw std::invalid_argument("Qwen paged pool belongs to a different runtime");
    }
    if (capacity == 0 || capacity > impl_->config.max_position_embeddings || capacity > pool.impl_->capacity) {
        throw std::invalid_argument("Qwen cache capacity is outside the paged pool or context window");
    }
    return Qwen2KvCache(std::make_unique<Qwen2KvCache::Impl>(pool.impl_, capacity));
}

Tensor Qwen2Runtime::forward_cached(Qwen2KvCache& cache, const std::vector<std::int64_t>& tokens, bool last_only,
                                    std::vector<Tensor>* decoder_outputs) {
    impl_->validate_tokens(tokens);
    if (!cache.impl_ || cache.impl_->owner != impl_->identity) {
        throw std::invalid_argument("Qwen cache belongs to a different runtime");
    }
    if (tokens.size() > cache.capacity() - cache.length()) {
        throw std::invalid_argument("Qwen cache has insufficient capacity for the append");
    }
    const auto committed = cache.blocks_used();
    try {
        return impl_->with_device([&] {
            std::vector<Tensor> trace;
            const auto rows = last_only ? 1 : tokens.size();
            cache.impl_->prepare_append(tokens.size(), impl_->stream.native_handle());
            impl_->enqueue(tokens, rows, decoder_outputs == nullptr ? nullptr : &trace, cache.impl_.get());
            auto logits = impl_->download(Slot::Logits, {rows, impl_->config.vocab_size});
            cache.impl_->length += tokens.size();
            if (decoder_outputs != nullptr) {
                *decoder_outputs = std::move(trace);
            }
            return logits;
        });
    } catch (...) {
        cache.impl_->rollback(committed);
        throw;
    }
}

std::int64_t Qwen2Runtime::forward_cached_greedy(Qwen2KvCache& cache,
                                                const std::vector<std::int64_t>& tokens) {
    impl_->validate_tokens(tokens);
    if (!cache.impl_ || cache.impl_->owner != impl_->identity) {
        throw std::invalid_argument("Qwen cache belongs to a different runtime");
    }
    if (tokens.size() > cache.capacity() - cache.length()) {
        throw std::invalid_argument("Qwen cache has insufficient capacity for the append");
    }
    const auto committed = cache.blocks_used();
    try {
        return impl_->with_device([&] {
            cache.impl_->prepare_append(tokens.size(), impl_->stream.native_handle());
            impl_->enqueue(tokens, 1, nullptr, cache.impl_.get());
            const auto token = impl_->select_token();
            cache.impl_->length += tokens.size();
            return token;
        });
    } catch (...) {
        cache.impl_->rollback(committed);
        throw;
    }
}

std::vector<std::int64_t> Qwen2Runtime::generate_cached(const std::vector<std::int64_t>& prompt,
                                                       std::size_t max_new_tokens, GenerationMetrics* metrics,
                                                       bool ignore_eos) {
    impl_->validate_tokens(prompt);
    if (max_new_tokens == 0 || max_new_tokens > impl_->config.max_position_embeddings - prompt.size()) {
        throw std::invalid_argument("Qwen runtime generation length is outside the context window");
    }
    auto cache = make_cache(prompt.size() + max_new_tokens - 1);
    std::vector<std::int64_t> result;
    result.reserve(max_new_tokens);
    return impl_->with_device([&] {
        const auto prefill_size = workspace_layout(impl_->config, prompt.size(), prompt.size(), 1, impl_->bytes).size();
        const auto decode_size = workspace_layout(impl_->config, 1, cache.capacity(), 1, impl_->bytes).size();
        impl_->reserve(std::max(prefill_size, decode_size));
        const auto start = Clock::now();
        impl_->enqueue(prompt, 1, nullptr, cache.impl_.get());
        result.push_back(impl_->select_token());
        cache.impl_->length = prompt.size();
        const auto first = Clock::now();
        std::vector<std::int64_t> next(1);
        while (result.size() < max_new_tokens && (ignore_eos || !impl_->is_eos(result.back()))) {
            next[0] = result.back();
            impl_->enqueue(next, 1, nullptr, cache.impl_.get());
            result.push_back(impl_->select_token());
            ++cache.impl_->length;
        }
        if (metrics != nullptr) {
            *metrics = {elapsed_ms(start, first), elapsed_ms(first, Clock::now()), cache.size_bytes()};
        }
        return result;
    });
}

std::vector<std::int64_t> Qwen2Runtime::decode_batch(const std::vector<Qwen2DecodeInput>& inputs) {
    if (inputs.empty()) {
        return {};
    }
    std::vector<Impl::Step> steps;
    std::vector<std::size_t> committed;
    std::unordered_set<const Qwen2KvCache::Impl*> used;
    std::unordered_set<Sampler*> used_samplers;
    steps.reserve(inputs.size());
    committed.reserve(inputs.size());
    std::size_t total = 0;
    for (const auto& input : inputs) {
        impl_->validate_tokens(input.tokens);
        auto* cache = input.cache.impl_.get();
        if (cache == nullptr || cache->owner != impl_->identity || !used.insert(cache).second) {
            throw std::invalid_argument("Batch caches must be distinct and belong to the runtime");
        }
        if (input.tokens.size() > cache->capacity - cache->length) {
            throw std::invalid_argument("Qwen cache has insufficient capacity for a batch append");
        }
        if (input.tokens.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) - total) {
            throw std::invalid_argument("Batch token count exceeds the supported GEMM dimensions");
        }
        if (input.sampler != nullptr && !input.sampler->greedy() && !used_samplers.insert(input.sampler).second) {
            throw std::invalid_argument("Batch requests must use distinct sampling state");
        }
        steps.push_back({total, input.tokens.size(), cache});
        committed.push_back(cache->blocks.size());
        total += input.tokens.size();
    }
    std::vector<std::int64_t> ids;
    ids.reserve(total);
    for (const auto& input : inputs) {
        ids.insert(ids.end(), input.tokens.begin(), input.tokens.end());
    }
    std::vector<std::int64_t> results(inputs.size());
    std::vector<std::pair<Sampler*, Sampler>> updated_samplers;
    updated_samplers.reserve(used_samplers.size());
    try {
        impl_->with_device([&] {
            for (const auto& step : steps) {
                step.cache->prepare_append(step.tokens, impl_->stream.native_handle());
            }
            impl_->enqueue_steps(ids, inputs.size(), nullptr, steps);
            impl_->select_tokens(results.data(), results.size());
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                auto* sampler = inputs[i].sampler;
                if (sampler != nullptr && !sampler->greedy()) {
                    updated_samplers.emplace_back(sampler, *sampler);
                    results[i] = impl_->sample_row(i, updated_samplers.back().second);
                }
            }
        });
    } catch (...) {
        for (std::size_t i = 0; i < steps.size(); ++i) {
            steps[i].cache->rollback(committed[i]);
        }
        throw;
    }
    for (const auto& step : steps) {
        step.cache->length += step.tokens;
    }
    for (auto& [original, updated] : updated_samplers) {
        *original = std::move(updated);
    }
    return results;
}

}  // namespace nanoinfer
