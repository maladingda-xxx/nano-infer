#include "nanoinfer/qwen2_runtime.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using nanoinfer::DType;
using nanoinfer::Qwen2Checkpoint;
using nanoinfer::Qwen2KvCache;
using nanoinfer::Qwen2Runtime;
using nanoinfer::Sampler;
using nanoinfer::SamplingConfig;
using nanoinfer::Tensor;

volatile std::sig_atomic_t g_interrupted = 0;
volatile std::sig_atomic_t g_generating = 0;

void handle_interrupt(int) {
    if (g_generating) {
        g_interrupted = 1;
    }
}

std::string escape_json(std::string_view text) {
    std::string escaped;
    escaped.reserve(text.size());
    for (const char character : text) {
        switch (character) {
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            case '\n': escaped += "\\n"; break;
            case '\r': escaped += "\\r"; break;
            case '\t': escaped += "\\t"; break;
            default:
                if (static_cast<unsigned char>(character) < 0x20) {
                    constexpr char hex[] = "0123456789abcdef";
                    escaped += "\\u00";
                    escaped += hex[(static_cast<unsigned char>(character) >> 4) & 0xf];
                    escaped += hex[static_cast<unsigned char>(character) & 0xf];
                } else {
                    escaped += character;
                }
        }
    }
    return escaped;
}

void write_line(const std::string& line) {
    std::cout << line << '\n';
    std::cout.flush();
    if (!std::cout) {
        throw std::runtime_error("Could not write the native chat response");
    }
}

void write_error(std::string_view message, bool reset) {
    write_line("{\"error\":\"" + escape_json(message) + "\",\"reset\":" + (reset ? "true" : "false") + "}");
}

template <typename T>
T parse_integer(std::string_view text) {
    T value{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        throw std::invalid_argument("Invalid integer: " + std::string(text));
    }
    return value;
}

double parse_real(std::string_view text) {
    std::size_t consumed = 0;
    const auto value = std::stod(std::string(text), &consumed);
    if (consumed != text.size() || !std::isfinite(value)) {
        throw std::invalid_argument("Invalid number: " + std::string(text));
    }
    return value;
}

struct Request {
    std::size_t max_new_tokens = 0;
    double temperature = 0.0;
    std::size_t top_k = 0;
    double top_p = 1.0;
    std::uint64_t seed = 0;
    std::vector<std::int64_t> tokens;
};

Request parse_request(const std::string& line) {
    std::istringstream input(line);
    std::string command;
    Request request;
    if (!(input >> command) || command != "gen") {
        throw std::invalid_argument("Expected a gen command");
    }
    if (!(input >> request.max_new_tokens >> request.temperature >> request.top_k >> request.top_p >> request.seed)) {
        throw std::invalid_argument("Usage: gen MAX_NEW TEMPERATURE TOP_K TOP_P SEED TOKEN_COUNT TOKEN...");
    }
    std::size_t count = 0;
    if (!(input >> count) || count == 0) {
        throw std::invalid_argument("A gen command requires at least one prompt token");
    }
    request.tokens.resize(count);
    for (auto& token : request.tokens) {
        if (!(input >> token)) {
            throw std::invalid_argument("The gen command has fewer tokens than its token count");
        }
    }
    std::string extra;
    if (input >> extra) {
        throw std::invalid_argument("The gen command has more tokens than its token count");
    }
    return request;
}

std::size_t common_prefix(const std::vector<std::int64_t>& left, const std::vector<std::int64_t>& right) {
    const auto limit = std::min(left.size(), right.size());
    std::size_t length = 0;
    while (length < limit && left[length] == right[length]) {
        ++length;
    }
    return length;
}

std::int64_t select_token(const Tensor& logits, DType dtype, Sampler& sampler) {
    const auto count = logits.shape().extents().back();
    std::vector<float> values(count);
    if (dtype == DType::Float32) {
        const auto* data = static_cast<const float*>(logits.data());
        std::copy(data, data + count, values.begin());
    } else if (dtype == DType::Float16) {
        const auto* data = static_cast<const __half*>(logits.data());
        std::transform(data, data + count, values.begin(), [](__half value) { return __half2float(value); });
    } else {
        const auto* data = static_cast<const __nv_bfloat16*>(logits.data());
        std::transform(data, data + count, values.begin(), [](__nv_bfloat16 value) {
            return __bfloat162float(value);
        });
    }
    return sampler.select(values.data(), count);
}

double elapsed_ms(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

std::string ready_line(const Qwen2KvCache& cache, const Qwen2Runtime& runtime) {
    std::ostringstream output;
    output << "{\"ready\":true,\"context\":" << cache.capacity()
           << ",\"cache_bytes\":" << cache.size_bytes()
           << ",\"workspace_bytes\":" << runtime.workspace_bytes() << '}';
    return output.str();
}

std::string done_line(const Request& request, const std::vector<std::int64_t>& generated,
                      std::size_t reused, std::string_view finish, const Qwen2KvCache& cache,
                      const Qwen2Runtime& runtime, double ttft_ms, double decode_ms) {
    std::ostringstream output;
    output << "{\"done\":true,\"tokens\":[";
    for (std::size_t i = 0; i < generated.size(); ++i) {
        if (i) {
            output << ',';
        }
        output << generated[i];
    }
    output << "],\"reused\":" << reused << ",\"prompt_tokens\":" << request.tokens.size()
           << ",\"generated_tokens\":" << generated.size()
           << ",\"cache_length\":" << cache.length()
           << ",\"finish\":\"" << finish << "\""
           << ",\"ttft_ms\":" << ttft_ms
           << ",\"decode_ms\":" << decode_ms;
    if (generated.size() > 1 && decode_ms > 0.0) {
        output << ",\"tpot_ms\":" << decode_ms / static_cast<double>(generated.size() - 1)
               << ",\"decode_tokens_per_second\":"
               << (generated.size() - 1) * 1000.0 / decode_ms;
    }
    output << ",\"cache_bytes\":" << cache.size_bytes()
           << ",\"workspace_bytes\":" << runtime.workspace_bytes()
           << ",\"reset\":" << (finish == "cancelled" ? "true" : "false") << '}';
    return output.str();
}

void check_tokens(const Qwen2Checkpoint& checkpoint, const Request& request) {
    if (request.max_new_tokens == 0) {
        throw std::invalid_argument("MAX_NEW must be positive");
    }
    const auto& config = checkpoint.config();
    for (const auto token : request.tokens) {
        if (token < 0 || static_cast<std::size_t>(token) >= config.vocab_size) {
            throw std::invalid_argument("Prompt token is outside the vocabulary");
        }
    }
    if (request.tokens.size() > config.max_position_embeddings ||
        request.max_new_tokens > config.max_position_embeddings - request.tokens.size()) {
        throw std::invalid_argument("Prompt plus requested tokens exceed the model context window");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::signal(SIGINT, handle_interrupt);
        if (argc < 4 || std::string_view(argv[1]) != "chat") {
            throw std::invalid_argument(
                "Usage: qwen_chat chat MODEL_DIR fp32|fp16|bf16 [--context MAX_TOKENS]\n"
                "Commands on standard input: gen MAX_NEW TEMPERATURE TOP_K TOP_P SEED TOKEN_COUNT TOKEN...\n"
                "                           reset | exit");
        }
        const std::string_view precision = argv[3];
        if (precision != "fp16" && precision != "fp32" && precision != "bf16") {
            throw std::invalid_argument("Qwen runtime precision must be fp32, fp16 or bf16");
        }
        std::size_t context = 2048;
        for (int index = 4; index < argc; ++index) {
            const std::string_view argument = argv[index];
            if (argument == "--context" && index + 1 < argc) {
                context = parse_integer<std::size_t>(argv[++index]);
            } else {
                throw std::invalid_argument("Unknown qwen_chat argument: " + std::string(argument));
            }
        }

        Qwen2Checkpoint checkpoint(argv[2]);
        const auto dtype = precision == "fp32" ? DType::Float32
                         : precision == "bf16" ? DType::BFloat16
                                               : DType::Float16;
        Qwen2Runtime runtime(checkpoint, nanoinfer::Device::cuda(), dtype);
        const auto& config = runtime.config();
        if (context == 0 || context > config.max_position_embeddings) {
            throw std::invalid_argument("Chat context must be positive and within the model position limit");
        }
        auto cache = runtime.make_cache(context);
        std::vector<std::int64_t> cached_tokens;
        write_line(ready_line(cache, runtime));

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) {
                continue;
            }
            std::string command;
            {
                std::istringstream input(line);
                input >> command;
            }
            if (command == "exit") {
                break;
            }
            if (command == "reset") {
                cache.reset();
                cached_tokens.clear();
                write_line("{\"reset\":true}");
                continue;
            }
            if (command != "gen") {
                write_error("Unknown command", false);
                continue;
            }

            try {
                const auto request = parse_request(line);
                check_tokens(checkpoint, request);
                if (request.tokens.size() + request.max_new_tokens - 1 > cache.capacity()) {
                    throw std::invalid_argument("Conversation exceeds the configured chat context");
                }
                Sampler sampler(SamplingConfig{request.temperature, request.top_k, request.top_p, request.seed});

                std::size_t reused = common_prefix(cached_tokens, request.tokens);
                if (reused < cached_tokens.size() || reused == request.tokens.size()) {
                    cache.reset();
                    cached_tokens.clear();
                    reused = 0;
                }
                const std::vector<std::int64_t> suffix(request.tokens.begin() + static_cast<std::ptrdiff_t>(reused),
                                                       request.tokens.end());
                const bool greedy = sampler.greedy();
                const auto start = std::chrono::steady_clock::now();
                g_interrupted = 0;
                g_generating = 1;
                std::int64_t token = greedy
                    ? runtime.forward_cached_greedy(cache, suffix)
                    : select_token(runtime.forward_cached(cache, suffix, true), dtype, sampler);
                cached_tokens.insert(cached_tokens.end(), suffix.begin(), suffix.end());
                const auto first = std::chrono::steady_clock::now();

                std::vector<std::int64_t> generated;
                generated.reserve(request.max_new_tokens);
                std::string finish = "length";
                while (true) {
                    generated.push_back(token);
                    write_line("{\"token\":" + std::to_string(token) + "}");
                    if (runtime.is_eos(token)) {
                        finish = "eos";
                        break;
                    }
                    if (generated.size() >= request.max_new_tokens) {
                        finish = "length";
                        break;
                    }
                    if (g_interrupted) {
                        finish = "cancelled";
                        break;
                    }
                    token = greedy
                        ? runtime.forward_cached_greedy(cache, {token})
                        : select_token(runtime.forward_cached(cache, {token}, true), dtype, sampler);
                    cached_tokens.push_back(generated.back());
                }
                g_generating = 0;
                if (finish == "cancelled") {
                    cache.reset();
                    cached_tokens.clear();
                }
                const auto end = std::chrono::steady_clock::now();
                write_line(done_line(request, generated, reused, finish, cache, runtime,
                                     elapsed_ms(start, first), elapsed_ms(first, end)));
            } catch (const std::exception& error) {
                g_generating = 0;
                cache.reset();
                cached_tokens.clear();
                write_error(error.what(), true);
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
