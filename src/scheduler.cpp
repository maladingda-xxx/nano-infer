#include "nanoinfer/scheduler.hpp"

#include <algorithm>
#include <limits>
#include <list>
#include <optional>
#include <stdexcept>

namespace nanoinfer {
namespace {

SchedulerConfig checked_config(SchedulerConfig config) {
    if (config.max_active == 0 || config.token_budget < config.max_active ||
        config.token_budget > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Scheduler requires a positive active limit and a compatible token budget");
    }
    if (config.policy != SchedulingPolicy::Fcfs && config.policy != SchedulingPolicy::StaticBatch &&
        config.policy != SchedulingPolicy::ContinuousBatch) {
        throw std::invalid_argument("Unsupported scheduling policy");
    }
    return config;
}

struct Request {
    std::uint64_t id;
    std::vector<std::int64_t> input;
    std::size_t limit;
    std::size_t capacity;
    std::size_t blocks;
    bool ignore_eos;
    Sampler sampler;
    std::vector<std::int64_t> stop_ids;
    std::size_t generated = 0;
    std::optional<Qwen2KvCache> cache;
};

}  // namespace

struct QwenScheduler::Impl {
    Impl(Qwen2Runtime& model, SchedulerConfig settings)
        : runtime(model), config(checked_config(settings)), pool(runtime.make_paged_pool(config.block_count, config.block_size)) {}

    void admit() {
        if (config.policy == SchedulingPolicy::StaticBatch && !active.empty()) {
            return;
        }
        const auto limit = config.policy == SchedulingPolicy::Fcfs ? 1 : config.max_active;
        while (!pending.empty() && active.size() < limit) {
            auto& request = pending.front();
            if (request.blocks > pool.block_count() - reserved) {
                break;
            }
            request.cache.emplace(runtime.make_paged_cache(pool, request.capacity));
            reserved += request.blocks;
            active.splice(active.end(), pending, pending.begin());
        }
    }

    Qwen2Runtime& runtime;
    SchedulerConfig config;
    Qwen2PagedPool pool;
    std::list<Request> pending;
    std::list<Request> active;
    std::uint64_t next_id = 1;
    std::size_t reserved = 0;
};

QwenScheduler::QwenScheduler(Qwen2Runtime& runtime, SchedulerConfig config)
    : impl_(std::make_unique<Impl>(runtime, config)) {}
QwenScheduler::~QwenScheduler() = default;

std::uint64_t QwenScheduler::submit(std::vector<std::int64_t> prompt, std::size_t max_new_tokens, bool ignore_eos,
                                    SamplingConfig sampling, std::vector<std::int64_t> stop_ids) {
    const auto& model = impl_->runtime.config();
    if (prompt.empty() || prompt.size() > model.max_position_embeddings ||
        max_new_tokens == 0 || max_new_tokens > model.max_position_embeddings - prompt.size()) {
        throw std::invalid_argument("Scheduler request is outside the model context window");
    }
    if (prompt.size() > impl_->config.token_budget) {
        throw std::invalid_argument("Scheduler prompt exceeds the step token budget");
    }
    for (auto id : prompt) {
        if (id < 0 || static_cast<std::size_t>(id) >= model.vocab_size) {
            throw std::invalid_argument("Scheduler token ID is outside the vocabulary");
        }
    }
    for (auto id : stop_ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= model.vocab_size) {
            throw std::invalid_argument("Scheduler stop token ID is outside the vocabulary");
        }
    }
    const auto capacity = prompt.size() + max_new_tokens - 1;
    const auto blocks = 1 + (capacity - 1) / impl_->pool.block_size();
    if (blocks > impl_->pool.block_count()) {
        throw std::invalid_argument("Scheduler request exceeds the entire KV pool");
    }
    if (impl_->next_id == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("Scheduler request IDs exhausted");
    }
    const auto id = impl_->next_id;
    impl_->pending.push_back(
        {id, std::move(prompt), max_new_tokens, capacity, blocks, ignore_eos, Sampler(sampling), std::move(stop_ids), 0, {}});
    ++impl_->next_id;
    return id;
}

bool QwenScheduler::cancel(std::uint64_t id) noexcept {
    const auto matches = [id](const Request& request) { return request.id == id; };
    const auto active = std::find_if(impl_->active.begin(), impl_->active.end(), matches);
    if (active != impl_->active.end()) {
        impl_->reserved -= active->blocks;
        impl_->active.erase(active);
        return true;
    }
    const auto pending = std::find_if(impl_->pending.begin(), impl_->pending.end(), matches);
    if (pending != impl_->pending.end()) {
        impl_->pending.erase(pending);
        return true;
    }
    return false;
}

std::vector<GenerationEvent> QwenScheduler::step() {
    impl_->admit();
    std::vector<std::list<Request>::iterator> selected;
    std::vector<Qwen2DecodeInput> inputs;
    std::vector<GenerationEvent> events;
    selected.reserve(impl_->active.size());
    inputs.reserve(impl_->active.size());
    events.reserve(impl_->active.size());
    auto budget = impl_->config.token_budget;
    for (auto request = impl_->active.begin(); request != impl_->active.end(); ++request) {
        if (request->input.size() <= budget) {
            budget -= request->input.size();
            selected.push_back(request);
            inputs.push_back({*request->cache, request->input, &request->sampler});
        }
    }
    const auto tokens = impl_->runtime.decode_batch(inputs);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        auto request = selected[i];
        ++request->generated;
        const bool stop = (!request->ignore_eos && impl_->runtime.is_eos(tokens[i])) ||
            std::find(request->stop_ids.begin(), request->stop_ids.end(), tokens[i]) != request->stop_ids.end();
        const auto finish = stop ? FinishReason::Eos
            : request->generated == request->limit ? FinishReason::Length : FinishReason::None;
        events.push_back({request->id, tokens[i], finish});
        if (finish == FinishReason::None) {
            request->input.resize(1);
            request->input[0] = tokens[i];
        } else {
            impl_->reserved -= request->blocks;
            impl_->active.erase(request);
        }
    }
    return events;
}

std::size_t QwenScheduler::pending() const noexcept { return impl_->pending.size(); }
std::size_t QwenScheduler::active() const noexcept { return impl_->active.size(); }
std::size_t QwenScheduler::blocks_available() const noexcept { return impl_->pool.blocks_available(); }
std::size_t QwenScheduler::reserved_blocks() const noexcept { return impl_->reserved; }

}  // namespace nanoinfer
