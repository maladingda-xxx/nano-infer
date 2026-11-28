#include "nanoinfer/attention.hpp"
#include "nanoinfer/transformer_ops.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace nanoinfer;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Operation>
void require_invalid(Operation operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected operator validation to fail");
}

template <typename T>
float rounded(float value) {
    return static_cast<float>(static_cast<T>(value));
}

template <typename T>
Tensor filled(DType dtype, const Shape& shape, int seed) {
    Tensor tensor(Device::cpu(), dtype, shape);
    auto* values = static_cast<T*>(tensor.data());
    for (std::size_t i = 0; i < tensor.size_bytes() / sizeof(T); ++i) {
        values[i] = static_cast<T>(static_cast<float>(static_cast<int>((i * 7 + seed) % 29) - 14) / 8.0f);
    }
    return tensor;
}

Tensor upload(const Tensor& host, const Stream& stream) {
    Tensor device(stream.device(), host.dtype(), host.shape());
    device.copy_from(host);
    return device;
}

Tensor download(const Tensor& device, const Stream& stream) {
    Tensor host(Device::cpu(), device.dtype(), device.shape());
    stream.synchronize();
    host.copy_from(device);
    return host;
}

template <typename T, typename Formula>
void check_output(const Tensor& output, const Stream& stream, Formula expected, const char* message,
                  bool attention = false) {
    const auto host = download(output, stream);
    const auto* actual = static_cast<const T*>(host.data());
    const bool half = output.dtype() == DType::Float16;
    const float rtol = attention ? (half ? 3e-3f : 4e-5f) : (half ? 2e-3f : 2e-5f);
    const float atol = attention ? (half ? 3e-4f : 4e-6f) : (half ? 2e-5f : 2e-6f);
    for (std::size_t i = 0; i < host.size_bytes() / sizeof(T); ++i) {
        const float oracle = expected(i);
        require(std::abs(static_cast<float>(actual[i]) - oracle) <= atol + rtol * std::abs(oracle), message);
    }
}

template <typename T>
void check_rms_norm(const Stream& stream, DType dtype) {
    constexpr std::size_t width = 896;
    constexpr float epsilon = 1e-6f;
    const auto x_host = filled<T>(dtype, {2, 3, width}, 4);
    const auto w_host = filled<T>(dtype, {width}, 13);
    const auto x = upload(x_host, stream);
    const auto w = upload(w_host, stream);
    Tensor out(stream.device(), dtype, x.shape());
    rms_norm(x, w, epsilon, out, stream);

    const auto* values = static_cast<const T*>(x_host.data());
    const auto* weight = static_cast<const T*>(w_host.data());
    float scales[6]{};
    for (std::size_t row = 0; row < 6; ++row) {
        double square_sum = 0;
        for (std::size_t col = 0; col < width; ++col) {
            const double value = static_cast<float>(values[row * width + col]);
            square_sum += value * value;
        }
        scales[row] = static_cast<float>(1.0 / std::sqrt(square_sum / width + epsilon));
    }
    check_output<T>(out, stream, [&](std::size_t i) {
        const float normalized = rounded<T>(static_cast<float>(values[i]) * scales[i / width]);
        return rounded<T>(normalized * static_cast<float>(weight[i % width]));
    }, "RMSNorm differs from CPU calculation");
    require_invalid([&] { rms_norm(x, w, 0.0f, out, stream); });
}

template <typename T>
void check_rope(const Stream& stream, DType dtype) {
    constexpr std::size_t length = 7;
    constexpr std::size_t width = 10;
    const auto x_host = filled<T>(dtype, {2, 3, length, width}, 5);
    const auto c_host = filled<T>(dtype, {length, width}, 3);
    const auto s_host = filled<T>(dtype, {length, width}, 22);
    const auto x = upload(x_host, stream);
    const auto cos = upload(c_host, stream);
    const auto sin = upload(s_host, stream);
    Tensor out(stream.device(), dtype, x.shape());
    apply_rope(x, cos, sin, out, stream);
    const auto* v = static_cast<const T*>(x_host.data());
    const auto* c = static_cast<const T*>(c_host.data());
    const auto* s = static_cast<const T*>(s_host.data());
    check_output<T>(out, stream, [&](std::size_t i) {
        const bool first = i % width < width / 2;
        const float rotated = first ? -static_cast<float>(v[i + width / 2]) : static_cast<float>(v[i - width / 2]);
        const auto j = i % (length * width);
        return rounded<T>(rounded<T>(static_cast<float>(v[i]) * static_cast<float>(c[j])) +
                          rounded<T>(rotated * static_cast<float>(s[j])));
    }, "RoPE differs from CPU calculation");
}

template <typename T>
void check_activations(const Stream& stream, DType dtype) {
    const auto gate_host = filled<T>(dtype, {3, 4864}, 12);
    const auto up_host = filled<T>(dtype, {3, 4864}, 4);
    const auto gate = upload(gate_host, stream);
    const auto up = upload(up_host, stream);
    Tensor out(stream.device(), dtype, gate.shape());
    const auto* g = static_cast<const T*>(gate_host.data());
    const auto* u = static_cast<const T*>(up_host.data());
    const auto activate = [&](std::size_t i) {
        const float x = static_cast<float>(g[i]);
        return rounded<T>(static_cast<float>(x / (1.0 + std::exp(-static_cast<double>(x)))));
    };
    silu(gate, out, stream);
    check_output<T>(out, stream, activate, "SiLU differs from CPU calculation");
    swiglu(gate, up, out, stream);
    check_output<T>(out, stream, [&](std::size_t i) {
        return rounded<T>(activate(i) * static_cast<float>(u[i]));
    }, "SwiGLU differs from CPU calculation");
}

template <typename T>
void check_argmax(const Stream& stream, DType dtype) {
    constexpr std::size_t width = 151936;
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    Tensor host(Device::cpu(), dtype, {3, width});
    auto* values = static_cast<T*>(host.data());
    std::fill_n(values, 3 * width, static_cast<T>(-inf));
    values[500] = values[width - 1] = static_cast<T>(42.0f);
    values[width + 19] = static_cast<T>(inf);
    values[width + 1025] = values[2 * width - 1] = static_cast<T>(nan);
    const auto input = upload(host, stream);
    Tensor output(stream.device(), DType::Int64, {3});
    argmax_last(input, output, stream);
    const auto result = download(output, stream);
    const auto* indices = static_cast<const std::int64_t*>(result.data());
    require(indices[0] == 500 && indices[1] == 1025 && indices[2] == 0, "Argmax ties or NaNs are incorrect");
}

template <typename T>
void check_attention(const Stream& stream, DType dtype) {
    constexpr std::size_t batch = 2, heads = 4, kv_heads = 2, queries = 3, keys = 5, width = 7, offset = 1;
    const auto q_host = filled<T>(dtype, {batch, heads, queries, width}, 5);
    const auto k_host = filled<T>(dtype, {batch, kv_heads, keys, width}, 3);
    const auto v_host = filled<T>(dtype, k_host.shape(), 22);
    const auto q = upload(q_host, stream);
    const auto k = upload(k_host, stream);
    const auto v = upload(v_host, stream);
    Tensor scores(stream.device(), dtype, {batch, heads, queries, keys});
    Tensor probabilities(stream.device(), dtype, scores.shape());
    Tensor output(stream.device(), dtype, q.shape());
    gqa_attention(q, k, v, offset, scores, probabilities, output, stream);

    const auto* q_values = static_cast<const T*>(q_host.data());
    const auto* k_values = static_cast<const T*>(k_host.data());
    const auto* v_values = static_cast<const T*>(v_host.data());
    std::vector<float> expected(q_host.shape().element_count());
    for (std::size_t row = 0; row < batch * heads * queries; ++row) {
        const auto last_key = offset + row % queries;
        const auto head = row / queries % heads;
        const auto kv = ((row / queries / heads) * kv_heads + head / (heads / kv_heads)) * keys * width;
        double logits[keys]{};
        for (std::size_t j = 0; j <= last_key; ++j) {
            float dot = 0;
            for (std::size_t d = 0; d < width; ++d) {
                dot += static_cast<float>(q_values[row * width + d]) * static_cast<float>(k_values[kv + j * width + d]);
            }
            logits[j] = rounded<T>(rounded<T>(dot) / std::sqrt(static_cast<float>(width)));
        }
        const double maximum = *std::max_element(logits, logits + last_key + 1);
        double sum = 0;
        for (std::size_t j = 0; j <= last_key; ++j) {
            logits[j] = std::exp(logits[j] - maximum);
            sum += logits[j];
        }
        for (std::size_t j = 0; j <= last_key; ++j) {
            const float p = rounded<T>(static_cast<float>(logits[j] / sum));
            for (std::size_t d = 0; d < width; ++d) {
                expected[row * width + d] += p * static_cast<float>(v_values[kv + j * width + d]);
            }
        }
    }
    check_output<T>(output, stream, [&](std::size_t i) { return rounded<T>(expected[i]); },
                    "Causal GQA differs from CPU calculation", true);
    require_invalid([&] { gqa_attention(q, k, v, keys, scores, probabilities, output, stream); });
    require_invalid([&] { gqa_attention(q, k, v, offset, scores, scores, output, stream); });
}

template <typename T>
void check_dtype(const Stream& stream, DType dtype) {
    check_rms_norm<T>(stream, dtype);
    check_rope<T>(stream, dtype);
    check_activations<T>(stream, dtype);
    check_argmax<T>(stream, dtype);
    check_attention<T>(stream, dtype);
}

}  // namespace

int main() {
    try {
        const Stream stream(Device::cuda());
        check_dtype<float>(stream, DType::Float32);
        check_dtype<__half>(stream, DType::Float16);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
