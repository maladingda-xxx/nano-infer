#include "nanoinfer/qwen2_runtime.hpp"

#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

using nanoinfer::DType;
using nanoinfer::Tensor;

template <typename T>
T parse_number(std::string_view text) {
    T number{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), number);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        throw std::invalid_argument("Invalid integer: " + std::string(text));
    }
    return number;
}

std::vector<std::int64_t> read_tokens(const nanoinfer::Qwen2Config& config) {
    std::vector<std::int64_t> tokens;
    std::string input;
    while (std::cin >> input) {
        const auto token = parse_number<std::int64_t>(input);
        if (token < 0 || static_cast<std::size_t>(token) >= config.vocab_size) {
            throw std::invalid_argument("Input token is outside the model vocabulary");
        }
        if (tokens.size() == config.max_position_embeddings) {
            throw std::invalid_argument("Input exceeds the context window");
        }
        tokens.push_back(token);
    }
    if (!std::cin.eof() || tokens.empty()) {
        throw std::invalid_argument("Expected nonempty whitespace-separated token IDs on standard input");
    }
    return tokens;
}

void write_tensor(std::ostream& output, const Tensor& tensor) {
    const auto count = static_cast<std::streamsize>(tensor.size_bytes());
    if (count < 0 || static_cast<std::size_t>(count) != tensor.size_bytes() ||
        !output.write(static_cast<const char*>(tensor.data()), count)) {
        throw std::runtime_error("Could not write tensor data");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc >= 2 ? argv[1] : "";
        const bool generation = (mode == "generate" || mode == "generate-cached") &&
            (argc == 5 || (argc == 6 && std::string_view(argv[5]) == "--ignore-eos"));
        const bool cached_generation = generation && mode == "generate-cached";
        const bool forward = mode == "forward" && (argc == 4 || argc == 5);
        const bool cached_forward = mode == "cached-forward" && argc == 5;
        if (!generation && !forward && !cached_forward) {
            throw std::invalid_argument(
                "Usage: qwen_native generate MODEL_DIR fp32|fp16|bf16 MAX_NEW_TOKENS [--ignore-eos]\n"
                "       qwen_native generate-cached MODEL_DIR fp32|fp16|bf16 MAX_NEW_TOKENS [--ignore-eos]\n"
                "       qwen_native forward MODEL_DIR fp32|fp16|bf16 [TRACE_PATH]\n"
                "       qwen_native cached-forward MODEL_DIR fp32|fp16|bf16 PREFILL_TOKENS\n"
                "Input is whitespace-separated token IDs on standard input");
        }
        const std::string_view precision = argv[3];
        if (precision != "fp16" && precision != "fp32" && precision != "bf16") {
            throw std::invalid_argument("Qwen runtime precision must be fp32, fp16 or bf16");
        }
        const auto dtype = precision == "fp32" ? DType::Float32
                         : precision == "bf16" ? DType::BFloat16
                                               : DType::Float16;
        const auto max_new_tokens = generation ? parse_number<std::size_t>(argv[4]) : 0;
        nanoinfer::Qwen2Checkpoint checkpoint(argv[2]);
        const auto tokens = read_tokens(checkpoint.config());
        if (generation && (!max_new_tokens || max_new_tokens > checkpoint.config().max_position_embeddings - tokens.size())) {
            throw std::invalid_argument("Generation length is outside the context window");
        }
        const auto split = cached_forward ? parse_number<std::size_t>(argv[4]) : 0;
        if (cached_forward && (split == 0 || split > tokens.size())) {
            throw std::invalid_argument("Cached forward requires a nonempty prefill inside the input");
        }

        nanoinfer::Qwen2Runtime runtime(checkpoint, nanoinfer::Device::cuda(), dtype);
        const auto begin = std::chrono::steady_clock::now();
        nanoinfer::GenerationMetrics metrics;
        std::size_t generated_count = 0;
        if (generation) {
            const auto generated = cached_generation
                ? runtime.generate_cached(tokens, max_new_tokens, &metrics, argc == 6)
                : runtime.generate(tokens, max_new_tokens, &metrics, argc == 6);
            generated_count = generated.size();
            std::cout << '[';
            for (std::size_t i = 0; i < generated.size(); ++i) {
                if (i) {
                    std::cout << ',';
                }
                std::cout << generated[i];
            }
            std::cout << "]\n";
        } else if (cached_forward) {
            auto cache = runtime.make_cache(tokens.size());
            const auto prefill_end = tokens.begin() + static_cast<std::ptrdiff_t>(split);
            write_tensor(std::cout, runtime.forward_cached(cache, {tokens.begin(), prefill_end}));
            for (auto token = prefill_end; token != tokens.end(); ++token) {
                write_tensor(std::cout, runtime.forward_cached(cache, {*token}, true));
            }
        } else {
            std::vector<Tensor> layers;
            const auto logits = runtime.forward(tokens, false, argc == 5 ? &layers : nullptr);
            if (argc == 5) {
                std::ofstream trace(argv[4], std::ios::binary);
                if (!trace) {
                    throw std::runtime_error("Could not open the trace output");
                }
                for (const auto& layer : layers) {
                    write_tensor(trace, layer);
                }
                trace.close();
                if (!trace) {
                    throw std::runtime_error("Could not close the trace output");
                }
            }
            write_tensor(std::cout, logits);
        }
        std::cout.flush();
        if (!std::cout) {
            throw std::runtime_error("Could not write native model output");
        }
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - begin;
        std::cerr << "{\"workspace_bytes\":" << runtime.workspace_bytes() << ",\"wall_ms\":" << elapsed.count();
        if (generation) {
            std::cerr << ",\"cache_bytes\":" << metrics.cache_bytes << ",\"ttft_ms\":" << metrics.ttft_ms
                      << ",\"decode_ms\":" << metrics.decode_ms << ",\"generated_tokens\":" << generated_count;
            if (generated_count > 1 && metrics.decode_ms > 0.0) {
                const auto count = generated_count - 1;
                std::cerr << ",\"tpot_ms\":" << metrics.decode_ms / count
                          << ",\"decode_tokens_per_second\":" << count * 1000.0 / metrics.decode_ms;
            }
        }
        std::cerr << "}\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
