#include "vlm.h"
#include "commit.h"
#include "prefill.h"

#include <ATen/ops/scaled_dot_product_attention.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <initializer_list>
#include <string>
#include <utility>

namespace dm1 {
namespace vlm_cuda {

Tensor decode_normalize(Tensor& input, const Tensor& weight, const Tensor& delta, bool parallel);
Tensor exchange_normalize(Tensor& input, const Tensor& weight, const Tensor& delta,
                          const Rank& rank, Tensor& epoch);
void quantize(const Tensor& weight, Tensor& values, Tensor& scales);
Tensor convolve(const Tensor& projected, const Tensor& weight, Tensor& tail);
} // namespace vlm_cuda

namespace {

constexpr int kHidden = 2560;
constexpr int kIntermediate = 9216;
constexpr int kLayers = 32;
constexpr int kQueryHeads = 16;
constexpr int kKvHeads = 4;
constexpr int kAttentionDim = 256;
constexpr int kDeltaValueHeads = 32;
constexpr int kDeltaDim = 128;
constexpr int kVocab = 248320;
constexpr int kCapacity = 4096;

constexpr int kRotaryHalf = 32;

const std::string kText = "model.vlm.model.language_model.";

Tensor to_weight(const Tensor& value, at::Device device, at::ScalarType dtype) {
    return value.to(device, dtype).contiguous();
}

Tensor fused_weights(std::initializer_list<Tensor> parts, at::Device device) {
    std::vector<Tensor> device_parts;
    device_parts.reserve(parts.size());
    for (const auto& part : parts) {
        device_parts.push_back(to_weight(part, device, at::kBFloat16));
    }
    return at::cat(device_parts);
}

struct Linear {
    Tensor weight;
    Tensor quantized;
    Tensor scale;

    void quantize(const Tensor& source) {
        quantized = at::empty(source.sizes(), source.options().dtype(at::kChar));
        scale = at::empty({source.size(0)}, source.options().dtype(at::kFloat));
        vlm_cuda::quantize(source, quantized, scale);
    }

    void init(Tensor bf16, bool cot) {
        weight = std::move(bf16);
        if (cot) {
            quantize(weight);
        }
    }

    Tensor operator()(const Tensor& x, bool decode, vlm_cuda::W8Mode mode) const {
        return decode ? vlm_cuda::gemv(x, quantized, scale, false, mode) : at::linear(x, weight);
    }
};

struct Layer {
    Tensor input_norm;
    Tensor post_norm;
    Tensor q_norm;
    Tensor k_norm;
    Tensor conv_weight;
    Tensor gated_norm;
    Tensor neg_a;
    Tensor dt_bias;
    Tensor conv_tail;
    Tensor tail_snapshots;
    Tensor state;
    Tensor snapshots;
    Linear mix_in;
    Linear mix_out;
    Linear gate_up;
    Linear down;
    Tensor ba;
};

struct Rotary {
    Tensor cos;
    Tensor sin;
};

Rotary make_rotary(const Tensor& positions, const Tensor& frequencies, bool decode) {
    Tensor angles;
    if (decode) {
        angles = positions.reshape({-1, 1}).to(at::kFloat) * frequencies;
    } else {
        auto axes = positions.to(at::kFloat);
        auto selected = axes.select(0, 0).unsqueeze(1).expand({-1, kRotaryHalf}).contiguous();
        selected.slice(1, 1, 33, 3).copy_(axes.select(0, 1).unsqueeze(1));
        selected.slice(1, 2, 30, 3).copy_(axes.select(0, 2).unsqueeze(1));
        angles = selected * frequencies;
    }
    return {angles.cos(), angles.sin()};
}

bool verifier_width(int64_t rows) {
    return rows == 2 || rows == 3 || rows == 4 || rows == 6 || rows == 8;
}

} // namespace

void Vlm::validate_weights(const Weights& weights) {
    // GEMV, RMSNorm and recurrent kernels use fixed strides. Check the original
    // shape, not just the byte count or a shard that narrow() could accept.
    const auto check = [&](const std::string& name, at::IntArrayRef shape) {
        const auto key = kText + name;
        const auto value = weights.get(key);
        TORCH_CHECK(value.sizes().equals(shape), "Unexpected DM1 weight shape for ", key,
                    ": expected ", shape, ", got ", value.sizes());
    };
    constexpr int query = kQueryHeads * kAttentionDim;
    constexpr int kv = kKvHeads * kAttentionDim;
    constexpr int delta = kDeltaValueHeads * kDeltaDim;
    for (int i = 0; i < kLayers; ++i) {
        const auto prefix = "layers." + std::to_string(i) + ".";
        check(prefix + "input_layernorm.weight", {kHidden});
        check(prefix + "post_attention_layernorm.weight", {kHidden});
        check(prefix + "mlp.gate_proj.weight", {kIntermediate, kHidden});
        check(prefix + "mlp.up_proj.weight", {kIntermediate, kHidden});
        check(prefix + "mlp.down_proj.weight", {kHidden, kIntermediate});
        if (i % 4 == 3) {
            const auto name = prefix + "self_attn.";
            check(name + "k_norm.weight", {kAttentionDim});
            check(name + "q_norm.weight", {kAttentionDim});
            check(name + "k_proj.weight", {kv, kHidden});
            check(name + "v_proj.weight", {kv, kHidden});
            check(name + "q_proj.weight", {2 * query, kHidden});
            check(name + "o_proj.weight", {kHidden, query});
        } else {
            const auto name = prefix + "linear_attn.";
            check(name + "norm.weight", {kDeltaDim});
            check(name + "in_proj_qkv.weight", {2 * delta, kHidden});
            check(name + "in_proj_z.weight", {delta, kHidden});
            check(name + "in_proj_b.weight", {kDeltaValueHeads, kHidden});
            check(name + "in_proj_a.weight", {kDeltaValueHeads, kHidden});
            check(name + "conv1d.weight", {2 * delta, 1, 4});
            check(name + "A_log", {kDeltaValueHeads});
            check(name + "dt_bias", {kDeltaValueHeads});
            check(name + "out_proj.weight", {kHidden, delta});
        }
    }
    check("embed_tokens.weight", {kVocab, kHidden});
    check("norm.weight", {kHidden});
}

struct Vlm::Impl {
    Rank rank;
    bool cot;
    bool mixed;
    vlm_cuda::W8Mode mode = vlm_cuda::W8Mode::Standard;
    int query_heads;
    int kv_heads;
    int delta_heads;
    KV cache;
    std::unique_ptr<PrefillKernels> kernels;
    Tensor embedding;
    Tensor frequencies;
    Tensor final_norm;
    Tensor attention_partial;
    Tensor attention_lse;
    Tensor epoch;
    Linear head;
    std::vector<Layer> layers;
    // A contiguous snapshot per proposed prefix lets all 24 layers commit
    // the chosen recurrent state with one device-to-device copy.
    Tensor states, snapshots;
    Tensor tails, tail_snapshots;

    Impl(const Weights& weights, const Rank& r, int width, bool mixed)
        : rank(r), cot(width > 0), mixed(mixed), query_heads(kQueryHeads / std::max(1, r.size)),
          kv_heads(std::max(1, kKvHeads / std::max(1, r.size))),
          delta_heads(kDeltaValueHeads / std::max(1, r.size)) {
        TORCH_CHECK(rank.device.is_cuda() &&
                        (rank.size == 1 || rank.size == 2 || rank.size == 4 || rank.size == 8) &&
                        0 <= rank.index && rank.index < rank.size,
                    "DM1 VLM requires CUDA TP1/2/4/8");
        Vlm::validate_weights(weights);
        const c10::cuda::CUDAGuard guard(rank.device);
        const c10::InferenceMode inference;
        kernels = std::make_unique<PrefillKernels>(rank.size, cot, mixed);
        const auto opts = at::TensorOptions().device(rank.device);
        auto load = [&](const std::string& key, at::ScalarType dtype) {
            return to_weight(weights.get(kText + key), rank.device, dtype);
        };
        auto cached = [&](const std::string& key) { return weights.get(kText + key); };
        const auto bf16 = opts.dtype(at::kBFloat16);
        const auto fp32 = opts.dtype(at::kFloat);
        embedding = load("embed_tokens.weight", at::kFloat);
        frequencies = at::pow(10000000.0, at::arange(kRotaryHalf, at::kFloat) / kRotaryHalf)
                          .reciprocal()
                          .to(rank.device);
        if (cot) {
            cudaDeviceProp props{};
            C10_CUDA_CHECK(cudaGetDeviceProperties(&props, rank.device.index()));
            mode = vlm_cuda::w8_mode(props.major * 10 + props.minor, rank.size);
            if (rank.exchange)
                epoch = at::zeros({width}, opts.dtype(at::kInt));
            final_norm = load("norm.weight", at::kFloat).add_(1.0);
            const int vocab_rows = kVocab / rank.size;
            head.quantize(embedding.narrow(0, rank.index * vocab_rows, vocab_rows));
            attention_partial = at::empty(
                {width, query_heads, kCapacity / (rank.size == 1 ? 64 : 32), kAttentionDim}, fp32);
            attention_lse =
                at::empty({width, query_heads, kCapacity / (rank.size == 1 ? 64 : 32)}, fp32);
        }

        constexpr int recurrent = kLayers - kLayers / 4;
        states = at::zeros({recurrent, delta_heads, kDeltaDim, kDeltaDim}, fp32);
        tails = at::zeros({recurrent, 3, 2 * delta_heads * kDeltaDim}, bf16);
        if (cot) {
            snapshots = at::empty({width - 1, recurrent, delta_heads, kDeltaDim, kDeltaDim}, fp32);
            tail_snapshots =
                at::empty({width - 1, recurrent, 3, 2 * delta_heads * kDeltaDim}, bf16);
        }
        layers.resize(kLayers);
        for (int i = 0; i < kLayers; ++i) {
            auto& layer = layers[i];
            const auto prefix = "layers." + std::to_string(i) + ".";
            layer.input_norm = load(prefix + "input_layernorm.weight", at::kFloat).add_(1.0);
            const bool last_kv_only = (i == kLayers - 1 && !cot);
            if (i % 4 == 3) {
                const int q_width = query_heads * kAttentionDim;
                const int kv_width = kv_heads * kAttentionDim;
                const int kv_rank = rank.size <= kKvHeads ? rank.index : rank.index / 2;
                const auto name = prefix + "self_attn.";
                auto wk = cached(name + "k_proj.weight").narrow(0, kv_rank * kv_width, kv_width);
                auto wv = cached(name + "v_proj.weight").narrow(0, kv_rank * kv_width, kv_width);
                layer.k_norm = load(name + "k_norm.weight", at::kFloat).add_(1.0);
                cache.k.push_back(at::empty({1, kv_heads, kCapacity, kAttentionDim}, bf16));
                cache.v.push_back(at::empty_like(cache.k.back()));
                if (last_kv_only) {
                    layer.mix_in.init(fused_weights({wk, wv}, rank.device), false);
                    continue;
                }
                auto wq =
                    cached(name + "q_proj.weight").narrow(0, rank.index * 2 * q_width, 2 * q_width);
                layer.q_norm = load(name + "q_norm.weight", at::kFloat).add_(1.0);
                layer.mix_in.init(fused_weights({wq, wk, wv}, rank.device), cot);
                auto wo = cached(name + "o_proj.weight").narrow(1, rank.index * q_width, q_width);
                layer.mix_out.init(to_weight(wo, rank.device, at::kBFloat16), cot);
            } else {
                const int value_width = delta_heads * kDeltaDim;
                const int key_width = value_width / 2;
                const int key_total = kDeltaValueHeads * kDeltaDim / 2;
                const int head_start = rank.index * delta_heads;
                const int value_start = rank.index * value_width;
                const auto name = prefix + "linear_attn.";
                const auto select_qkv = [&](const Tensor& w) {
                    return std::array<Tensor, 3>{
                        w.narrow(0, rank.index * key_width, key_width),
                        w.narrow(0, key_total + rank.index * key_width, key_width),
                        w.narrow(0, 2 * key_total + value_start, value_width)};
                };
                auto qkv = select_qkv(cached(name + "in_proj_qkv.weight"));
                auto wz = cached(name + "in_proj_z.weight").narrow(0, value_start, value_width);
                auto wb = cached(name + "in_proj_b.weight").narrow(0, head_start, delta_heads);
                auto wa = cached(name + "in_proj_a.weight").narrow(0, head_start, delta_heads);
                if (cot) {
                    auto packed = fused_weights({qkv[0], qkv[1], qkv[2], wz, wb, wa}, rank.device);
                    layer.mix_in.quantize(packed);
                    layer.mix_in.weight = packed.narrow(0, 0, 3 * value_width);
                    layer.ba = packed.narrow(0, 3 * value_width, 2 * delta_heads);
                } else {
                    layer.mix_in.init(fused_weights({qkv[0], qkv[1], qkv[2], wz}, rank.device),
                                      false);
                    layer.ba = fused_weights({wb, wa}, rank.device);
                }
                auto convolution = select_qkv(cached(name + "conv1d.weight"));
                auto wc = at::cat({convolution[0], convolution[1], convolution[2]});
                layer.conv_weight =
                    to_weight(wc.squeeze(1).transpose(0, 1), rank.device, at::kFloat);
                const int index = i - i / 4;
                layer.conv_tail = tails[index];
                layer.state = states[index];
                if (cot) {
                    layer.snapshots = snapshots.select(1, index);
                    layer.tail_snapshots = tail_snapshots.select(1, index);
                }
                layer.gated_norm = load(name + "norm.weight", at::kFloat);
                layer.neg_a =
                    to_weight(cached(name + "A_log").narrow(0, head_start, delta_heads).exp().neg(),
                              rank.device, at::kFloat);
                layer.dt_bias =
                    to_weight(cached(name + "dt_bias").narrow(0, head_start, delta_heads),
                              rank.device, at::kFloat);
                auto wo = cached(name + "out_proj.weight").narrow(1, value_start, value_width);
                layer.mix_out.init(to_weight(wo, rank.device, at::kBFloat16), cot);
            }
            layer.post_norm =
                load(prefix + "post_attention_layernorm.weight", at::kFloat).add_(1.0);
            const int n = kIntermediate / rank.size;
            const int begin = rank.index * n;
            const auto gate = cached(prefix + "mlp.gate_proj.weight").narrow(0, begin, n);
            const auto up = cached(prefix + "mlp.up_proj.weight").narrow(0, begin, n);
            layer.gate_up.init(fused_weights({gate, up}, rank.device), cot);
            if (mode == vlm_cuda::W8Mode::HopperSingle)
                layer.gate_up.quantized = vlm_cuda::pack_gate_up(layer.gate_up.quantized);
            auto down = cached(prefix + "mlp.down_proj.weight").narrow(1, begin, n);
            layer.down.init(to_weight(down, rank.device, at::kBFloat16), cot);
        }
    }

    Tensor predict(const Tensor& normed) const {
        auto logits = head(normed, true, mode);

        auto [score, id] = logits.max(1);
        if (rank.size == 1) {
            return id;
        }
        id.add_(rank.index * (kVocab / rank.size));
        auto best = at::zeros({rank.size, normed.size(0), 2}, score.options().dtype(at::kFloat));
        best.select(0, rank.index).copy_(at::stack({score.to(at::kFloat), id.to(at::kFloat)}, 1));
        rank.sum(best);
        auto winner = best.select(2, 0).argmax(0).unsqueeze(0);
        return best.select(2, 1).gather(0, winner).squeeze(0).to(at::kLong);
    }

    Tensor reduce_normalize(Tensor& residual, const Tensor& weight, Tensor& delta) {
        if (rank.exchange)
            return vlm_cuda::exchange_normalize(residual, weight, delta, rank, epoch);
        if (rank.size > 2)
            return vlm_cuda::decode_normalize(residual, weight, rank.gather(delta), true);
        rank.sum(delta);
        return vlm_cuda::decode_normalize(residual, weight, delta, rank.size > 1);
    }

    Tensor forward(Tensor residual, const Rotary& rotary, const Tensor& offset, bool decode,
                   bool request_cot) {
        const auto length = residual.size(0);
        Tensor normed;
        if (decode)
            normed = vlm_cuda::decode_normalize(residual, layers.front().input_norm, {}, false);
        for (int i = 0; i < kLayers; ++i) {
            auto& layer = layers[i];
            if (!decode)
                normed = kernels->normalize(residual, layer.input_norm);
            const bool only_kv = i == kLayers - 1 && !request_cot;
            auto projected =
                only_kv && cot
                    ? at::linear(normed,
                                 layer.mix_in.weight.narrow(0, 2 * query_heads * kAttentionDim,
                                                            2 * kv_heads * kAttentionDim))
                    : layer.mix_in(normed, decode, mode);
            Tensor attended;
            if (i % 4 == 3) {
                auto& k = cache.k[i / 4];
                auto& v = cache.v[i / 4];
                if (decode) {
                    attended = kernels->decode_attention(projected, layer.q_norm, layer.k_norm,
                                                         rotary.cos, rotary.sin, k, v, query_heads,
                                                         offset, attention_partial, attention_lse);
                } else {
                    auto q = kernels->pack(projected, layer.q_norm, layer.k_norm, rotary.cos,
                                           rotary.sin, k, v, only_kv ? 0 : query_heads);
                    if (only_kv)
                        return {};
                    auto a = at::scaled_dot_product_attention(q, k.narrow(2, 0, length),
                                                              v.narrow(2, 0, length), {}, 0.0, true,
                                                              1.0 / 16.0, true);
                    attended = kernels->attention(a, projected, request_cot);
                }
            } else {
                Tensor core;
                if (decode) {
                    core = kernels->advance(projected, layer.conv_weight, layer.conv_tail,
                                            layer.tail_snapshots, layer.neg_a, layer.dt_bias,
                                            layer.state, layer.snapshots);
                } else {
                    auto conv = vlm_cuda::convolve(projected, layer.conv_weight, layer.conv_tail);
                    core = kernels->delta(conv, at::linear(normed, layer.ba), layer.neg_a,
                                          layer.dt_bias, layer.state);
                }
                auto z = projected.narrow(1, 2 * delta_heads * kDeltaDim, delta_heads * kDeltaDim)
                             .view({length, delta_heads, kDeltaDim});
                attended = kernels->gated(core, z, layer.gated_norm, request_cot)
                               .view({length, delta_heads * kDeltaDim});
            }
            auto mixed = layer.mix_out(attended, decode, mode);
            Tensor mlpn;
            if (decode) {
                mlpn = reduce_normalize(residual, layer.post_norm, mixed);
            } else {
                rank.reduce(mixed, false);
                residual.add_(mixed);
                mlpn = kernels->normalize(residual, layer.post_norm);
            }
            auto up = decode ? vlm_cuda::gemv(mlpn, layer.gate_up.quantized, layer.gate_up.scale,
                                              true, mode)
                             : kernels->swiglu(layer.gate_up(mlpn, false, mode), request_cot);
            auto down = layer.down(up, decode, mode);
            if (decode) {
                auto& weight = i + 1 == kLayers ? final_norm : layers[i + 1].input_norm;
                normed = reduce_normalize(residual, weight, down);
            } else {
                rank.reduce(down, false);
                residual.add_(down);
            }
        }
        if (!decode)
            normed = kernels->normalize(residual.narrow(0, length - 1, 1), final_norm);
        return predict(normed);
    }
};

Vlm::Vlm(const Weights& weights, const Rank& rank, int width, bool mixed)
    : impl_(std::make_unique<Impl>(weights, rank, width, mixed)) {}

Vlm::~Vlm() = default;

Tensor Vlm::prefill(const Tensor& ids, const Tensor& positions, const Tensor& img_idx,
                    const Tensor& vid_idx, const Tensor& images, const Tensor& videos, bool cot) {
    const c10::cuda::CUDAGuard guard(impl_->rank.device);
    const c10::InferenceMode inference;
    TORCH_CHECK(ids.dim() == 1 && ids.size(0) > 0 && ids.size(0) <= kCapacity &&
                    positions.sizes() == at::IntArrayRef({3, ids.size(0)}),
                "Invalid DM1 VLM prompt shape");
    TORCH_CHECK(impl_->mixed || cot == impl_->cot, "DM1 VLM prefill mode is unavailable");
    auto hidden = impl_->embedding.index_select(0, ids);
    if (img_idx.defined() && img_idx.numel()) {
        hidden.index_copy_(0, img_idx, images.to(at::kFloat));
    }
    if (vid_idx.defined() && vid_idx.numel()) {
        hidden.index_copy_(0, vid_idx, videos.to(at::kFloat));
    }
    return impl_->forward(std::move(hidden), make_rotary(positions, impl_->frequencies, false), {},
                          false, cot);
}

Tensor Vlm::step(const Tensor& token, const Tensor& offset, const Tensor& mrope) {
    const c10::cuda::CUDAGuard guard(impl_->rank.device);
    const c10::InferenceMode inference;
    TORCH_CHECK(impl_->cot, "DM1 VLM decode requires CoT");
    TORCH_CHECK(token.sizes() == at::IntArrayRef({1}) && offset.sizes() == token.sizes() &&
                    mrope.sizes() == token.sizes() && token.scalar_type() == at::kLong &&
                    offset.scalar_type() == at::kLong && mrope.scalar_type() == at::kLong &&
                    token.device() == impl_->rank.device && offset.device() == impl_->rank.device &&
                    mrope.device() == impl_->rank.device,
                "Invalid DM1 VLM decode tensors");
    auto hidden = impl_->embedding.index_select(0, token);
    return impl_->forward(std::move(hidden), make_rotary(mrope, impl_->frequencies, true), offset,
                          true, true);
}

Tensor Vlm::verify(const Tensor& tokens, const Tensor& offset, const Tensor& mrope) {
    const c10::cuda::CUDAGuard guard(impl_->rank.device);
    const c10::InferenceMode inference;
    TORCH_CHECK(impl_->cot && tokens.dim() == 1 && verifier_width(tokens.numel()) &&
                    tokens.numel() <= impl_->snapshots.size(0) + 1 &&
                    offset.sizes() == at::IntArrayRef({1}) && mrope.sizes() == offset.sizes() &&
                    tokens.scalar_type() == at::kLong && offset.scalar_type() == at::kLong &&
                    mrope.scalar_type() == at::kLong && tokens.device() == impl_->rank.device &&
                    offset.device() == impl_->rank.device && mrope.device() == impl_->rank.device,
                "invalid DM1 verification block");
    auto positions = at::arange(tokens.numel(), tokens.options()) + mrope;
    return impl_->forward(impl_->embedding.index_select(0, tokens),
                          make_rotary(positions, impl_->frequencies, true), offset, true, true);
}

const KV& Vlm::kv() const {
    return impl_->cache;
}

void Vlm::commit(const Tensor& packet, const Tensor& predictions, Tensor& token, Tensor& slot,
                 Tensor& pos, Tensor& reply) {
    commit_verified(packet, predictions, impl_->states, impl_->snapshots, impl_->tails,
                    impl_->tail_snapshots, token, slot, pos, reply);
}

void Vlm::accept(int count, int width) {
    TORCH_CHECK(impl_->cot && verifier_width(width) && count >= 1 && count <= width &&
                    width <= impl_->snapshots.size(0) + 1,
                "invalid DM1 accepted length");
    if (count < width) {
        impl_->states.copy_(impl_->snapshots[count - 1]);
        impl_->tails.copy_(impl_->tail_snapshots[count - 1]);
    }
}

} // namespace dm1
