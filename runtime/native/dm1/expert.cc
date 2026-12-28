#include "expert.h"
#include "prefill.h"

#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>

namespace dm1 {

namespace {

constexpr int kLayers = 8;
constexpr int kSteps = 10;
constexpr int kHorizon = 50;
constexpr int kAction = 64;
constexpr int kHidden = 2048;
constexpr int kIntermediate = 8192;
constexpr int kHeadDim = 256;
constexpr int kQueryHeads = 16;
constexpr int kKvHeads = 4;
constexpr int kPrefixCapacity = 4096;
constexpr int kRotaryDim = 64;

const std::string kExpert = "model.action_expert.";

Tensor checked_weight(const Weights& weights, const std::string& name,
                      std::initializer_list<int64_t> shape) {
    Tensor tensor = weights.get(name);
    TORCH_CHECK(tensor.device().is_cpu() && tensor.scalar_type() == at::kFloat &&
                    tensor.sizes().equals(shape),
                "Unexpected checkpoint tensor ", name, ": ", tensor.sizes(), " ", tensor.options());
    return tensor;
}

struct Linear {
    Tensor weight, bias;

    Tensor operator()(const Tensor& x) const {
        return at::linear(x, weight, bias);
    }
};

Linear load_fp32_linear(const Weights& weights, const std::string& name, int in, int out,
                        at::Device device) {
    return {checked_weight(weights, name + ".weight", {out, in}).to(device, at::kFloat),
            checked_weight(weights, name + ".bias", {out}).to(device, at::kFloat)};
}

struct Layer {
    Tensor qkv, o, gate_up, down;
    Tensor input_norm, post_norm, q_norm, k_norm;
};

struct Modulations {
    std::array<Tensor, kLayers> input, mlp;
    Tensor final;
};

Tensor load_norm(const Weights& weights, const std::string& name, int width, at::Device device) {
    return checked_weight(weights, name + ".weight", {width}).to(device, at::kFloat);
}

Layer load_layer(const Weights& weights, const Rank& rank, int index, int query_heads,
                 int kv_heads) {
    const std::string prefix = kExpert + "layers." + std::to_string(index) + ".";
    const std::string attn = prefix + "self_attn.";
    const std::string mlp = prefix + "mlp.";
    const int q_width = query_heads * kHeadDim;
    const int kv_width = kv_heads * kHeadDim;
    const int kv_rank = rank.index / std::max(1, rank.size / kKvHeads);
    const int intermediate = kIntermediate / rank.size;
    const auto options = at::TensorOptions().device(rank.device).dtype(at::kBFloat16);

    const auto rows = [&](const std::string& key, int full, int start, int count) {
        return checked_weight(weights, key + ".weight", {full, kHidden})
            .narrow(0, start, count)
            .to(at::kBFloat16);
    };
    const auto columns = [&](const std::string& key, int full, int start, int count) {
        return checked_weight(weights, key + ".weight", {kHidden, full})
            .narrow(1, start, count)
            .to(at::kBFloat16)
            .to(rank.device);
    };

    Layer layer;
    layer.qkv = at::empty({2 * q_width + 2 * kv_width, kHidden}, options);
    layer.qkv.narrow(0, 0, 2 * q_width)
        .copy_(rows(attn + "q_proj", 2 * kQueryHeads * kHeadDim, rank.index * 2 * q_width,
                    2 * q_width));
    layer.qkv.narrow(0, 2 * q_width, kv_width)
        .copy_(rows(attn + "k_proj", kKvHeads * kHeadDim, kv_rank * kv_width, kv_width));
    layer.qkv.narrow(0, 2 * q_width + kv_width, kv_width)
        .copy_(rows(attn + "v_proj", kKvHeads * kHeadDim, kv_rank * kv_width, kv_width));
    layer.o = columns(attn + "o_proj", kQueryHeads * kHeadDim, rank.index * q_width, q_width);
    layer.gate_up = at::empty({2 * intermediate, kHidden}, options);
    layer.gate_up.narrow(0, 0, intermediate)
        .copy_(rows(mlp + "gate_proj", kIntermediate, rank.index * intermediate, intermediate));
    layer.gate_up.narrow(0, intermediate, intermediate)
        .copy_(rows(mlp + "up_proj", kIntermediate, rank.index * intermediate, intermediate));
    layer.down = columns(mlp + "down_proj", kIntermediate, rank.index * intermediate, intermediate);
    layer.input_norm = load_norm(weights, prefix + "input_layernorm", kHidden, rank.device);
    layer.post_norm = load_norm(weights, prefix + "post_attention_layernorm", kHidden, rank.device);
    layer.q_norm = load_norm(weights, attn + "q_norm", kHeadDim, rank.device).add_(1.0);
    layer.k_norm = load_norm(weights, attn + "k_norm", kHeadDim, rank.device).add_(1.0);
    return layer;
}

void check_prefix(const Tensor& tensor, const Rank& rank, int kv_heads) {
    TORCH_CHECK(
        tensor.device() == rank.device && tensor.scalar_type() == at::kBFloat16 &&
            tensor.dim() == 4 && tensor.size(0) == 1 && tensor.size(1) == kv_heads &&
            tensor.size(2) >= kPrefixCapacity && tensor.size(3) == kHeadDim &&
            tensor.stride(3) == 1 && tensor.stride(2) == kHeadDim && tensor.stride(1) % 16 == 0,
        "DM1 Expert expects BF16 KV [1, ", kv_heads, ", capacity >= 4096, 256] on ", rank.device);
}

} // namespace

struct Expert::Impl {
    Rank rank;
    int query_heads;
    int kv_heads;
    Linear action_in, action_out;
    std::unique_ptr<ExpertKernels> kernels;
    std::array<Layer, kLayers> layers;
    std::array<Modulations, kSteps> mods;
    Tensor final_norm, inverse_freq, offsets;

    Impl(const Weights& weights, const Rank& rank) : rank(rank) {
        TORCH_CHECK(rank.size == 1 || rank.size == 2 || rank.size == 4 || rank.size == 8,
                    "Unsupported DM1 Expert tensor parallel size ", rank.size);
        TORCH_CHECK(rank.device.is_cuda() && rank.index >= 0 && rank.index < rank.size,
                    "Invalid DM1 Expert rank");
        query_heads = kQueryHeads / rank.size;
        kv_heads = std::max(1, kKvHeads / rank.size);
        c10::InferenceMode inference;
        c10::cuda::CUDAGuard device_guard(rank.device);
        kernels = std::make_unique<ExpertKernels>(rank.size);
        const auto fp32 = at::TensorOptions().device(rank.device).dtype(at::kFloat);
        const auto longs = fp32.dtype(at::kLong);
        offsets = at::arange(kHorizon, longs);
        const auto cpu_float = at::TensorOptions().device(at::kCPU).dtype(at::kFloat);
        inverse_freq = at::pow(10000000.0, at::arange(0, kRotaryDim, 2, cpu_float) / kRotaryDim)
                           .reciprocal()
                           .to(rank.device);

        action_in =
            load_fp32_linear(weights, "model.action_in_proj", kAction, kHidden, rank.device);
        action_out =
            load_fp32_linear(weights, "model.action_out_proj", kHidden, kAction, rank.device);
        final_norm = load_norm(weights, kExpert + "norm", kHidden, rank.device);
        for (int idx = 0; idx < kLayers; ++idx)
            layers[idx] = load_layer(weights, rank, idx, query_heads, kv_heads);

        // The step times are identical across the action horizon. Cache their
        // per-layer FP32 scale, shift and residual gate before graph capture.
        std::array<Tensor, kSteps> condition;
        {
            const Linear time_in =
                load_fp32_linear(weights, "model.time_mlp_in", kHidden, kHidden, rank.device);
            const Linear time_out =
                load_fp32_linear(weights, "model.time_mlp_out", kHidden, kHidden, rank.device);
            const Tensor fractions = at::linspace(0.0, 1.0, kHidden / 2, fp32);
            const Tensor periods = 0.004 * at::pow(4.0 / 0.004, fractions);
            const Tensor frequency = periods.reciprocal() * (2.0 * 3.14159265358979323846);
            for (int step = 0; step < kSteps; ++step) {
                const Tensor time = at::full({kHorizon, 1}, 1.0 - double(step) / kSteps, fp32);
                const Tensor angle = time * frequency;
                const Tensor embedding = at::cat({angle.sin(), angle.cos()}, -1).unsqueeze(0);
                condition[step] = at::silu(time_out(at::silu(time_in(embedding))).narrow(1, 0, 1));
            }
        }
        const auto modulations = [&](const std::string& name, auto set) {
            const Linear linear =
                load_fp32_linear(weights, kExpert + name, kHidden, 3 * kHidden, rank.device);
            for (int step = 0; step < kSteps; ++step)
                set(mods[step], linear(condition[step]));
        };
        for (int idx = 0; idx < kLayers; ++idx) {
            modulations(
                "input_time_modulators." + std::to_string(idx),
                [idx](Modulations& step, Tensor value) { step.input[idx] = std::move(value); });
            modulations(
                "mlp_time_modulators." + std::to_string(idx),
                [idx](Modulations& step, Tensor value) { step.mlp[idx] = std::move(value); });
        }
        modulations("final_time_modulator",
                    [](Modulations& step, Tensor value) { step.final = std::move(value); });
    }

    Tensor run(const Tensor& noise, const KV& kv, const Tensor& visible, const Tensor& suffix_pos,
               const Tensor& invalid_action) const {
        TORCH_CHECK(noise.device() == rank.device && noise.scalar_type() == at::kFloat &&
                        noise.sizes().equals({1, kHorizon, kAction}),
                    "DM1 Expert expects FP32 noise [1, 50, 64] on ", rank.device);
        TORCH_CHECK(invalid_action.device() == rank.device &&
                        invalid_action.scalar_type() == at::kBool &&
                        invalid_action.sizes().equals({kAction}),
                    "DM1 Expert expects a 64-element bool mask on ", rank.device);
        TORCH_CHECK(kv.k.size() == kLayers && kv.v.size() == kLayers,
                    "DM1 Expert expects eight full-attention KV layers");
        for (int idx = 0; idx < kLayers; ++idx) {
            check_prefix(kv.k[idx], rank, kv_heads);
            check_prefix(kv.v[idx], rank, kv_heads);
            TORCH_CHECK(kv.k[idx].stride(1) == kv.v[idx].stride(1),
                        "Mismatched DM1 KV head strides");
        }
        for (const Tensor& scalar : {visible, suffix_pos}) {
            TORCH_CHECK(scalar.device() == rank.device && scalar.scalar_type() == at::kLong &&
                            scalar.sizes().equals({1}),
                        "DM1 Expert expects visible and suffix_pos as int64 [1] on ", rank.device);
        }
        c10::InferenceMode inference;
        c10::cuda::CUDAGuard device_guard(rank.device);
        const auto bf16 = noise.options().dtype(at::kBFloat16);
        // All three mRoPE coordinates are equal for action tokens.
        const Tensor angles = (suffix_pos + offsets).to(at::kFloat).unsqueeze(-1) * inverse_freq;
        const Tensor cos = angles.cos(), sin = angles.sin();
        const Tensor normed = at::empty({1, kHorizon, kHidden}, bf16);
        const Tensor final_h = at::empty({1, kHorizon, kHidden}, noise.options());
        Tensor x = noise.masked_fill(invalid_action, 0.0);
        for (const auto& modulation : mods) {
            Tensor hidden = action_in(x);
            kernels->adapt(hidden, layers[0].input_norm, modulation.input[0], normed);
            for (int idx = 0; idx < kLayers; ++idx) {
                const auto& layer = layers[idx];
                const Tensor projected = at::linear(normed, layer.qkv);
                auto gated = kernels->attend(projected, layer.q_norm, layer.k_norm, cos, sin,
                                             kv.k[idx], kv.v[idx], visible);
                Tensor o = at::linear(gated, layer.o);
                rank.reduce(o, true);
                kernels->adapt(hidden, layer.post_norm, modulation.mlp[idx], normed, o,
                               modulation.input[idx]);
                const Tensor gate_up = at::linear(normed, layer.gate_up);
                auto activated = kernels->swiglu(gate_up);
                Tensor down = at::linear(activated, layer.down);
                rank.reduce(down, true);

                if (idx + 1 < kLayers) {
                    kernels->adapt(hidden, layers[idx + 1].input_norm, modulation.input[idx + 1],
                                   normed, down, modulation.mlp[idx]);
                } else {
                    kernels->adapt(hidden, final_norm, modulation.final, final_h, down,
                                   modulation.mlp[idx]);
                }
            }
            x = (x - action_out(final_h) * (1.0 / kSteps)).masked_fill(invalid_action, 0.0);
        }
        return x;
    }
};

Expert::Expert(const Weights& weights, const Rank& rank)
    : impl_(std::make_unique<Impl>(weights, rank)) {}
Expert::~Expert() = default;

Tensor Expert::run(const Tensor& noise, const KV& kv, const Tensor& visible,
                   const Tensor& suffix_pos, const Tensor& invalid_action) {
    return impl_->run(noise, kv, visible, suffix_pos, invalid_action);
}

} // namespace dm1
