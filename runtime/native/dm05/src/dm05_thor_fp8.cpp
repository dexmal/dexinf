#include "dm05_thor_fp8.h"
#include "dm05_device_buffer.h"
#include "dm05_thor_aot.h"
#include "dm05_kernels.h"
#include "dexinf/cuda/scaled_gemm.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <vector>

extern "C" {
#include "dm05_suffix_qkv_qknorm_rope_linked.h"
#include "dm05_suffix_post_ffn_norm_residual_linked.h"
int dexinf_norm_bf16(const void*, const void*, void*, int, int, int, float, cudaStream_t);
int dexinf_qknorm_rope(const void*, const void*, const void*, const void*, const void*, void*,
                       void*, void*, void*, void*, int, int, float, int, cudaStream_t);
}
int dm05_prefix_attention_fa2(const void*, const void*, const void*, const void*, void*, void*, int,
                              float, cudaStream_t);
int dm05_prepare_prefix_attention_metadata(const void*, const void*, void*, int, cudaStream_t);
int dm05_w8a8_linear_rows_int8(const void*, const void*, const void*, const void*, void*, int, int,
                               int, int, int, int, cudaStream_t);
int dm05_w8a8_geglu_ffn_rows_int8(const void*, const void*, const void*, const void*, const void*,
                                  const void*, void*, void*, void*, int, int, int, int, int, int,
                                  int, int, cudaStream_t);

namespace dm05 {
namespace {
std::mutex kernel_mutex;
std::size_t kernel_users = 0;
CUdeviceptr Ptr(const void* p) {
    return reinterpret_cast<CUdeviceptr>(p);
}
void Driver(CUresult result) {
    if (result != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(result, &name);
        throw std::runtime_error(std::string("thorFP8 kernel: ") + (name ? name : "unknown error"));
    }
}
void Cuda(int result) {
    if (result != 0)
        throw std::runtime_error(std::string("thorFP8 CUDA: ") +
                                 cudaGetErrorString(static_cast<cudaError_t>(result)));
}
void RunScaledGemm(const dexinf::cuda::ScaledGemmPlan& plan, const void* input, const void* weight,
                   void* output, cudaStream_t stream) {
    std::string error;
    if (!plan.Run(input, weight, output, stream, &error)) {
        throw std::runtime_error("thorFP8 " + error);
    }
}
const void* Base(const DeviceWeightPack& weights, const std::string& name) {
    const auto* view = weights.Find(name);
    if (!view)
        throw std::runtime_error("missing weight " + name);
    return view->data;
}
CUdeviceptr Offset(const void* base, std::size_t elements) {
    return Ptr(base) + elements * 2;
}
std::array<int, 5> PrefixGemmHeuristics(int bucket) {
    // Thor/cuBLASLt 13.0.0 measurements: QKV, O, gate, up, down.
    // Heuristic ranks can change between library releases. Other versions retain
    // the original default until their candidates have been measured and checked.
    if (cublasLtGetVersion() != 130000)
        return {0, 0, 0, 0, 0};
    switch (bucket) {
    case 576:
        return {2, 0, 0, 0, 0};
    case 1024:
        return {6, 0, 0, 0, 0};
    default:
        return {0, 0, 0, 0, 0};
    }
}
void ValidateQuantizedPack(const WeightPack& pack, std::size_t suffix_length) {
    if (pack.tensors().size() != 34 * 23 + 4) {
        throw std::invalid_argument("thorFP8 pack must contain exactly 34 complete layers");
    }
    auto require = [&](const std::string& name, PackedDtype dtype,
                       std::initializer_list<std::uint64_t> dimensions) {
        const auto* tensor = pack.Find(name);
        if (!tensor || tensor->dtype != dtype ||
            !std::equal(tensor->shape.begin(), tensor->shape.end(), dimensions.begin(),
                        dimensions.end())) {
            throw std::invalid_argument("thorFP8 tensor dtype/shape mismatch: " + name);
        }
        if (dtype == PackedDtype::kF32) {
            for (std::size_t i = 0; i < tensor->bytes / sizeof(float); ++i) {
                float value;
                std::memcpy(&value,
                            static_cast<const unsigned char*>(tensor->data) + i * sizeof(float),
                            sizeof(float));
                if (!std::isfinite(value) || value <= 0) {
                    throw std::invalid_argument("thorFP8 scales must be finite and positive: " +
                                                name);
                }
            }
        }
    };
    for (const char* kind : {"sliding", "full"}) {
        for (const char* name : {"cos", "sin"})
            require(std::string("rope.") + kind + "." + name, PackedDtype::kBf16,
                    {1024 + suffix_length, 256});
    }
    for (int layer = 0; layer < 34; ++layer) {
        const auto prefix = "prefix." + std::to_string(layer) + ".";
        require(prefix + "qkv.weight", PackedDtype::kByte, {4096, 2560});
        require(prefix + "o.weight", PackedDtype::kByte, {2560, 2048});
        for (const char* name : {"qkv.scale", "o.scale", "input_global", "down_input_global"})
            require(prefix + name, PackedDtype::kF32, {1});
        for (const char* name : {"gate", "up", "down"}) {
            const bool down = std::strcmp(name, "down") == 0;
            const std::uint64_t rows = down ? 2560 : 10240;
            const std::uint64_t inner = down ? 10240 : 2560;
            require(prefix + name + ".weight", PackedDtype::kByte, {rows, inner / 2});
            require(prefix + name + ".scale", PackedDtype::kByte, {rows * inner / 16});
            require(prefix + name + ".global", PackedDtype::kF32, {1});
        }
        const auto suffix = "suffix." + std::to_string(layer) + ".";
        for (const auto& [name, rows, inner] :
             std::array<std::tuple<const char*, std::uint64_t, std::uint64_t>, 4>{
                 {{"qkv", 4096, 1024},
                  {"o", 1024, 2048},
                  {"gate_up", 8192, 1024},
                  {"down", 1024, 4096}}}) {
            require(suffix + name + ".weight", PackedDtype::kByte, {rows, inner});
            require(suffix + name + ".scale", PackedDtype::kF32, {rows});
        }
    }
}
} // namespace

ThorFp8Weights::ThorFp8Weights(const char* path, std::size_t suffix_length, cudaStream_t stream) {
    if (!path || !*path)
        throw std::invalid_argument("thorFP8 requires a quantized weight pack");
    std::string error;
    host_ = WeightPack::Open(path, &error);
    if (!host_)
        throw std::runtime_error(error);
    ValidateQuantizedPack(*host_, suffix_length);
    device_ = DeviceWeightPack::Upload(*host_, stream, &error);
    if (!device_)
        throw std::runtime_error(error);
    std::lock_guard<std::mutex> lock(kernel_mutex);
    if (kernel_users++ == 0)
        LoadThorKernels();
}
ThorFp8Weights::~ThorFp8Weights() {
    std::lock_guard<std::mutex> lock(kernel_mutex);
    if (--kernel_users == 0)
        UnloadThorKernels();
}
const DeviceTensorView& ThorFp8Weights::Get(const std::string& name) const {
    const auto* view = device_->Find(name);
    if (!view)
        throw std::runtime_error("thorFP8 missing packed tensor " + name);
    return *view;
}
float ThorFp8Weights::Scalar(const std::string& name) const {
    const auto* view = host_->Find(name);
    if (!view || view->dtype != PackedDtype::kF32 || view->bytes != 4)
        throw std::runtime_error("thorFP8 invalid scalar " + name);
    float value;
    std::memcpy(&value, view->data, sizeof(value));
    return value;
}
std::vector<std::uint16_t> ThorFp8Weights::Rope(const char* kind, const char* function) const {
    const auto* tensor = host_->Find(std::string("rope.") + kind + "." + function);
    if (!tensor)
        throw std::invalid_argument("thorFP8 pack is missing its exact RoPE table");
    std::vector<std::uint16_t> values(tensor->bytes / sizeof(std::uint16_t));
    std::memcpy(values.data(), tensor->data, tensor->bytes);
    return values;
}

struct ThorFp8Profile::Impl {
    int bucket;
    int suffix_length;
    bool grouped_prefix_attention;
    const SuffixKernels& suffix;
    ThorFp8Weights& weights;
    const ThorKernels& kernels;
    DeviceBuffer hidden, normalized, qkv, query, key, value, attention, projection, residual;
    DeviceBuffer quant_input, quant_attn, input_scale, attn_scale, amax;
    DeviceBuffer mlp_input, mlp_input_scale, gate, up, mlp_hidden, mlp_hidden_scale, mlp_out;
    DeviceBuffer metadata, lse, rstd;
    DeviceBuffer sqkv, sq, sk, sv, slogits, sprobs, sresidual, sout;
    DeviceBuffer sint8, sint8scale, sattn8, sattnscale, shidden8, shiddenscale;
    std::array<std::array<std::unique_ptr<dexinf::cuda::ScaledGemmPlan>, 5>, 34> plans;

    Impl(int b, int n, int images, ThorFp8Weights& w, CublasLtContext& context, cudaStream_t stream)
        : bucket(b), suffix_length(n), grouped_prefix_attention(images != 2),
          suffix(*FindSuffixKernels(n)), weights(w), kernels(GetThorKernels(b, n)),
          hidden(b * 2560 * 2), normalized(b * 2560 * 2), qkv(b * 4096 * 2), query(b * 2048 * 2),
          key(b * 1024 * 2), value(b * 1024 * 2), attention(b * 2048 * 2), projection(b * 2560 * 2),
          residual(b * 2560 * 2), quant_input(b * 2560), quant_attn(b * 2048), input_scale(4),
          attn_scale(4), amax(((b * 2560 + 4095) / 4096) * 4), mlp_input(b * 2560 / 2),
          mlp_input_scale(((b + 127) / 128) * 128 * 160), gate(b * 10240 * 2), up(b * 10240 * 2),
          mlp_hidden(b * 10240 / 2), mlp_hidden_scale(((b + 127) / 128) * 128 * 640),
          mlp_out(b * 2560 * 2), metadata(8 * 4), lse(8 * b * 4), rstd(b * 4), sqkv(n * 4096 * 2),
          sq(n * 2048 * 2), sk(n * 1024 * 2), sv(n * 1024 * 2), slogits(8 * n * (b + n) * 4),
          sprobs(8 * n * (b + n) * 2), sresidual(n * 1024 * 2), sout(n * 1024 * 2), sint8(n * 1024),
          sint8scale(n * 16 * 4), sattn8(n * 2048), sattnscale(n * 32 * 4), shidden8(n * 4096),
          shiddenscale(n * 64 * 4) {
        Cuda(cudaMemsetAsync(mlp_input_scale.get(), 0, mlp_input_scale.bytes(), stream));
        Cuda(cudaMemsetAsync(mlp_hidden_scale.get(), 0, mlp_hidden_scale.bytes(), stream));
        using dexinf::cuda::ScaledGemmFormat;
        using dexinf::cuda::ScaledGemmOutput;
        // Keep the Thor recipe's formats, scales, outputs and heuristic ranks here.
        // The common primitive only owns the cuBLASLt descriptors and execution.
        const auto create_plan = [&](int columns, int inner, ScaledGemmFormat format,
                                     ScaledGemmOutput output, const void* input_scale,
                                     const void* weight_scale, float alpha, int heuristic_index) {
            dexinf::cuda::ScaledGemmOptions options;
            options.format = format;
            options.output = output;
            options.scalars = dexinf::cuda::ScaledGemmScalars::kHostAlphaZeroBeta;
            options.host_alpha = alpha;
            options.heuristic_index = heuristic_index;
            std::string error;
            auto plan = dexinf::cuda::ScaledGemmPlan::Create(
                context, {b, columns, inner}, {input_scale, weight_scale}, options, &error);
            if (!plan)
                throw std::runtime_error("thorFP8 " + error);
            return plan;
        };
        const auto heuristics = PrefixGemmHeuristics(b);
        for (int l = 0; l < 34; ++l) {
            const auto prefix = "prefix." + std::to_string(l) + ".";
            plans[l][0] = create_plan(4096, 2560, ScaledGemmFormat::kFp8E4M3TensorScale,
                                      ScaledGemmOutput::kBf16, input_scale.get(),
                                      w.Get(prefix + "qkv.scale").data, 1.0F, heuristics[0]);
            plans[l][1] = create_plan(2560, 2048, ScaledGemmFormat::kFp8E4M3TensorScale,
                                      ScaledGemmOutput::kFp16, attn_scale.get(),
                                      w.Get(prefix + "o.scale").data, 1.0F, heuristics[1]);
            for (int i = 0; i < 3; ++i) {
                const std::string name = std::array<std::string, 3>{"gate", "up", "down"}[i];
                const auto input_global =
                    w.Scalar(prefix + (i == 2 ? "down_input_global" : "input_global"));
                plans[l][i + 2] = create_plan(
                    i == 2 ? 2560 : 10240, i == 2 ? 10240 : 2560,
                    ScaledGemmFormat::kNvfp4E2M1Block16Scale, ScaledGemmOutput::kBf16,
                    i == 2 ? mlp_hidden_scale.get() : mlp_input_scale.get(),
                    w.Get(prefix + name + ".scale").data,
                    input_global * w.Scalar(prefix + name + ".global"), heuristics[i + 2]);
            }
        }
    }
};

ThorFp8Profile::ThorFp8Profile(int bucket, int suffix_length, int image_count,
                               ThorFp8Weights& weights, CublasLtContext& context,
                               cudaStream_t stream)
    : impl_(std::make_unique<Impl>(bucket, suffix_length, image_count, weights, context, stream)) {}
ThorFp8Profile::~ThorFp8Profile() = default;

void ThorFp8Profile::Prefix(const DeviceWeightPack& base, void* hidden, void* keys, void* values,
                            const void* cos_sliding, const void* sin_sliding, const void* cos_full,
                            const void* sin_full, const void* mask, const void* types,
                            const void* image_groups, cudaStream_t stream) {
    auto& p = *impl_;
    const auto& k = p.kernels;
    const auto s = reinterpret_cast<CUstream>(stream);
    if (!p.grouped_prefix_attention)
        Cuda(dm05_prepare_prefix_attention_metadata(mask, types, p.metadata.get(), p.bucket,
                                                    stream));
    void* current = hidden;
    void* next = p.hidden.get();
    for (int layer = 0; layer < 34; ++layer) {
        const auto name = "language.layers." + std::to_string(layer) + ".";
        const auto quant = "prefix." + std::to_string(layer) + ".";
        const auto w = [&](const char* suffix) { return p.weights.Get(quant + suffix).data; };
        const int norm_rows = p.bucket == 768 ? 2 : 1;
        const int norm_warps = p.bucket == 768 ? 8 : 4;
        if (p.bucket == 896) {
            Driver(ThorLigerNorm896(s, Ptr(current), Ptr(Base(base, name + "input_norm.weight")),
                                    p.normalized.driver(), p.rstd.driver()));
        } else {
            Cuda(dexinf_norm_bf16(current, Base(base, name + "input_norm.weight"),
                                  p.normalized.get(), p.bucket, norm_rows, norm_warps, 1e-6F,
                                  stream));
        }
        Driver(k.input_amax(s, p.normalized.driver(), p.amax.driver()));
        Driver(k.input_scale(s, p.amax.driver(), p.input_scale.driver()));
        Driver(
            k.input_pack(s, p.normalized.driver(), p.quant_input.driver(), p.input_scale.driver()));
        RunScaledGemm(*p.plans[layer][0], p.quant_input.get(), w("qkv.weight"), p.qkv.get(),
                      stream);
        const bool full = (layer + 1) % 6 == 0;
        const int heads = p.bucket == 704 ? 4 : (p.bucket == 768 || p.bucket == 896) ? 8 : 1;
        Cuda(dexinf_qknorm_rope(p.qkv.get(), Base(base, name + "attn.q_norm.weight"),
                                Base(base, name + "attn.k_norm.weight"),
                                full ? cos_full : cos_sliding, full ? sin_full : sin_sliding,
                                p.query.get(), p.key.get(), p.value.get(),
                                reinterpret_cast<void*>(Offset(keys, layer * 4 * p.bucket * 256)),
                                reinterpret_cast<void*>(Offset(values, layer * 4 * p.bucket * 256)),
                                p.bucket, p.bucket, 1e-6F, heads, stream));
        if (p.grouped_prefix_attention) {
            Driver(k.prefix_image_attention(s, p.query.driver(), p.key.driver(), p.value.driver(),
                                            Ptr(mask), Ptr(types), Ptr(image_groups),
                                            p.attention.driver()));
        } else {
            Cuda(dm05_prefix_attention_fa2(p.query.get(), p.key.get(), p.value.get(),
                                           p.metadata.get(), p.attention.get(), p.lse.get(),
                                           p.bucket, 0.0625F, stream));
        }
        Driver(k.attn_amax(s, p.attention.driver(), p.amax.driver()));
        Driver(k.attn_scale(s, p.amax.driver(), p.attn_scale.driver()));
        Driver(k.attn_pack(s, p.attention.driver(), p.quant_attn.driver(), p.attn_scale.driver()));
        RunScaledGemm(*p.plans[layer][1], p.quant_attn.get(), w("o.weight"), p.projection.get(),
                      stream);
        Driver(k.prefix_norm_pack(s, p.projection.driver(), Ptr(current),
                                  Ptr(Base(base, name + "post_attention_norm.weight")),
                                  Ptr(Base(base, name + "pre_feedforward_norm.weight")),
                                  p.residual.driver(), p.mlp_input.driver(),
                                  p.mlp_input_scale.driver(), Ptr(w("input_global"))));
        RunScaledGemm(*p.plans[layer][2], p.mlp_input.get(), w("gate.weight"), p.gate.get(),
                      stream);
        RunScaledGemm(*p.plans[layer][3], p.mlp_input.get(), w("up.weight"), p.up.get(), stream);
        Driver(k.prefix_geglu(s, p.gate.driver(), p.up.driver(), p.mlp_hidden.driver(),
                              p.mlp_hidden_scale.driver(), Ptr(w("down_input_global"))));
        RunScaledGemm(*p.plans[layer][4], p.mlp_hidden.get(), w("down.weight"), p.mlp_out.get(),
                      stream);
        Driver(k.prefix_post(s, p.mlp_out.driver(), p.residual.driver(),
                             Ptr(Base(base, name + "post_feedforward_norm.weight")), Ptr(next)));
        std::swap(current, next);
    }
}

void ThorFp8Profile::SuffixLayer(int layer, const DeviceWeightPack& base, const void* input,
                                 void* output, const void* input_modulation,
                                 const void* mlp_modulation, const void* next_modulation,
                                 const void* cos, const void* sin, const void* prefix_keys,
                                 const void* prefix_values, const void* prefix_visible,
                                 cudaStream_t stream) {
    auto& p = *impl_;
    const auto& k = p.kernels;
    const auto s = reinterpret_cast<CUstream>(stream);
    const auto name = "action.layers." + std::to_string(layer) + ".";
    const auto quant = "suffix." + std::to_string(layer) + ".";
    const auto w = [&](const char* suffix) { return p.weights.Get(quant + suffix).data; };
    if (layer == 0)
        Driver(k.suffix_input(s, Ptr(input), Ptr(input_modulation), p.sint8.driver(),
                              p.sint8scale.driver()));
    Cuda(dm05_w8a8_linear_rows_int8(p.sint8.get(), p.sint8scale.get(), w("qkv.weight"),
                                    w("qkv.scale"), p.sqkv.get(), 4096, 1024, 16, 1024, 9,
                                    p.suffix_length, stream));
    Driver(p.suffix.qkv_qknorm_rope(s, p.sqkv.driver(),
                                    Ptr(Base(base, name + "attn.q_norm.weight")),
                                    Ptr(Base(base, name + "attn.k_norm.weight")), Ptr(cos),
                                    Ptr(sin), p.sq.driver(), p.sk.driver(), p.sv.driver()));
    Driver(k.suffix_qk(s, p.sq.driver(), Ptr(prefix_keys), p.sk.driver(), Ptr(prefix_visible),
                       p.slogits.driver()));
    Driver(k.suffix_softmax(s, p.slogits.driver(), p.sprobs.driver()));
    Driver(k.suffix_value(s, p.sprobs.driver(), Ptr(prefix_values), p.sv.driver(),
                          p.sattn8.driver(), p.sattnscale.driver()));
    Cuda(dm05_w8a8_linear_rows_int8(p.sattn8.get(), p.sattnscale.get(), w("o.weight"), w("o.scale"),
                                    p.sresidual.get(), 1024, 2048, 32, 64, 8, p.suffix_length,
                                    stream));
    Driver(k.suffix_norm(s, p.sresidual.driver(), Ptr(input), Offset(input_modulation, 2048),
                         Ptr(Base(base, name + "post_attention_norm.weight")), Ptr(mlp_modulation),
                         p.sresidual.driver(), p.sint8.driver(), p.sint8scale.driver()));
    Cuda(dm05_w8a8_geglu_ffn_rows_int8(p.sint8.get(), p.sint8scale.get(), w("gate_up.weight"),
                                       w("gate_up.scale"), w("down.weight"), w("down.scale"),
                                       p.shidden8.get(), p.shiddenscale.get(), p.sout.get(), 4096,
                                       1024, 1024, 16, 64, 1, 8, p.suffix_length, stream));
    if (next_modulation) {
        Driver(k.suffix_post_next(
            s, p.sout.driver(), p.sresidual.driver(), Offset(mlp_modulation, 2048),
            Ptr(Base(base, name + "post_feedforward_norm.weight")), Ptr(next_modulation),
            Ptr(output), p.sint8.driver(), p.sint8scale.driver()));
    } else {
        Driver(p.suffix.post_ffn_norm_residual(
            s, p.sout.driver(), p.sresidual.driver(), Offset(mlp_modulation, 2048),
            Ptr(Base(base, name + "post_feedforward_norm.weight")), Ptr(output)));
    }
}
} // namespace dm05
