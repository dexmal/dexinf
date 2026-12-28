#include "prefill.h"

#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

namespace dm1 {
namespace {

struct Image {
    const char* data;
    const char* name;
    int threads;
    int shared;
};

// Aggregate layout follows compile_set(). Each SM has a separate set of cubins.
struct Images {
    struct Mode {
        Image gated, swiglu;
    };
    struct Decoder {
        Image conv, delta[2];
    };
    struct Attention {
        Image split, merge;
    };
    struct Shard {
        Attention action;
        Image gates, cumsum, solve, recompute, recurrence, output;
    };
    Image rms;
    Mode modes[2];
    Image l2, pack, gate[2], decode_pack;
    Decoder decoders[6]; // 1, 2, 3, 4, 6 and 8 rows
    Attention attention[3];
    Image rope, norm, initial, update, final;
    Shard shards[4];

    const Shard& shard(int tp) const {
        TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8, "Invalid DM1 TP degree");
        return shards[tp == 1 ? 0 : tp == 2 ? 1 : tp == 4 ? 2 : 3];
    }
};
static_assert(sizeof(Images) == 71 * sizeof(Image));

#include "dm1_prefill.inc"

void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        TORCH_CHECK(false, "DM1 CUDA driver error ", int(status), ": ",
                    message ? message : "unknown");
    }
}

struct Module {
    CUmodule handle = nullptr;
    ~Module() {
        if (handle)
            cuModuleUnload(handle);
    }
};

class Kernel {
    Module module_;
    CUfunction function_ = nullptr;
    const Image& image_;

  public:
    explicit Kernel(const Image& image) : image_(image) {
        check(cuModuleLoadData(&module_.handle, image.data));
        check(cuModuleGetFunction(&function_, module_.handle, image.name));
        if (image.shared > 48 * 1024)
            check(cuFuncSetAttribute(function_, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                     image.shared));
    }

    template <typename... Args> void operator()(dim3 grid, Args... args) const {
        // Triton 3.6 appends global and profiling scratch pointers. Both
        // requirements are checked at build time.
        void* scratch = nullptr;
        void* params[] = {(&args)..., &scratch, &scratch};
        check(cuLaunchKernel(function_, grid.x, grid.y, grid.z, image_.threads, 1, 1, image_.shared,
                             c10::cuda::getCurrentCUDAStream(), params, nullptr));
    }
};

const Images* current_images() {
    CUdevice device;
    int major, minor;
    check(cuCtxGetDevice(&device));
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
    auto* result = images(major * 10 + minor);
    TORCH_CHECK(result, "Rebuild DM1 for SM ", major, minor);
    return result;
}
} // namespace

struct PrefillKernels::Impl {
    struct Mode {
        Kernel gated, swiglu, attention;
        Mode(const Images& all, bool cot)
            : gated(all.modes[cot].gated), swiglu(all.modes[cot].swiglu), attention(all.gate[cot]) {
        }
    };
    std::unique_ptr<Mode> modes[2];
    Kernel rms, l2, pack, gates, cumsum, solve, recompute, recurrence, output;

    struct Pair {
        Kernel conv, delta;
        Pair(const Images::Decoder& d, bool parallel) : conv(d.conv), delta(d.delta[parallel]) {}
    };
    bool parallel;
    Pair decoders[6];
    Kernel decode_pack, split, merge;
    Impl(const Images& all, const Images::Shard& group, const Images::Attention& attn, bool cot,
         bool mixed, bool sharded)
        : rms(all.rms), l2(all.l2), pack(all.pack), gates(group.gates), cumsum(group.cumsum),
          solve(group.solve), recompute(group.recompute), recurrence(group.recurrence),
          output(group.output), parallel(sharded),
          decoders{Pair(all.decoders[0], sharded), Pair(all.decoders[1], sharded),
                   Pair(all.decoders[2], sharded), Pair(all.decoders[3], sharded),
                   Pair(all.decoders[4], sharded), Pair(all.decoders[5], sharded)},
          decode_pack(all.decode_pack), split(attn.split), merge(attn.merge) {
        modes[cot] = std::make_unique<Mode>(all, cot);
        if (mixed)
            modes[!cot] = std::make_unique<Mode>(all, !cot);
    }
};

PrefillKernels::PrefillKernels(int tp, bool cot, bool mixed) {
    const auto* all = current_images();
    impl_ = std::make_unique<Impl>(*all, all->shard(tp),
                                   all->attention[tp == 1   ? 0
                                                  : tp == 8 ? 2
                                                            : 1],
                                   cot, mixed, tp > 1);
}
PrefillKernels::~PrefillKernels() = default;

Tensor PrefillKernels::normalize(const Tensor& input, const Tensor& weight) const {
    auto out = at::empty(input.sizes(), input.options().dtype(at::kBFloat16));
    impl_->rms(input.size(0), input.data_ptr(), weight.data_ptr(), out.data_ptr());
    return out;
}

Tensor PrefillKernels::gated(const Tensor& input, const Tensor& gate, const Tensor& weight,
                             bool cot) const {
    auto out = at::empty_like(input);
    const int heads = input.size(1);
    impl_->modes[cot]->gated(input.size(0) * heads, input.data_ptr(), gate.data_ptr(),
                             weight.data_ptr(), out.data_ptr(), heads,
                             int(gate.stride(0) / heads - 384));
    return out;
}

Tensor PrefillKernels::pack(const Tensor& x, const Tensor& qw, const Tensor& kw, const Tensor& cos,
                            const Tensor& sin, Tensor& k, Tensor& v, int heads) const {
    const int n = x.size(0), hk = k.size(1), capacity = k.size(2);
    auto q = at::empty({1, heads, n, 256}, x.options());
    impl_->pack(dim3(n, heads + 2 * hk), x.data_ptr(), (heads ? qw : kw).data_ptr(), kw.data_ptr(),
                cos.data_ptr(), sin.data_ptr(), (heads ? q : k).data_ptr(), k.data_ptr(),
                v.data_ptr(), n, heads, hk, capacity);
    return q;
}

Tensor PrefillKernels::attention(const Tensor& attn, const Tensor& x, bool cot) const {
    const int n = x.size(0), heads = attn.size(1);
    auto out = at::empty({n, heads * 256}, x.options());
    impl_->modes[cot]->attention(dim3(n, heads), attn.data_ptr(), x.data_ptr(), out.data_ptr(),
                                 heads, int(x.stride(0)), int(attn.stride(1)), int(attn.stride(2)));
    return out;
}

Tensor PrefillKernels::swiglu(const Tensor& projected, bool cot) const {
    const int width = projected.size(1) / 2;
    auto out = at::empty({projected.size(0), width}, projected.options());
    impl_->modes[cot]->swiglu(dim3(projected.size(0), (width + 1023) / 1024), projected.data_ptr(),
                              out.data_ptr(), width);
    return out;
}

Tensor PrefillKernels::advance(const Tensor& projected, const Tensor& weight, Tensor& tail,
                               const Tensor& tails, const Tensor& neg, const Tensor& bias,
                               Tensor& state, const Tensor& states) const {
    int rows = projected.size(0), heads = state.size(0);
    auto conv = at::empty({rows, heads * 256}, projected.options());
    auto out = at::empty({rows, heads, 128}, projected.options());
    constexpr int index[] = {-1, 0, 1, 2, 3, -1, 4, -1, 5};
    TORCH_CHECK(rows > 0 && rows <= 8 && index[rows] >= 0, "unsupported DM1 decode width");
    const auto& pair = impl_->decoders[index[rows]];
    pair.conv(heads * 2, projected.data_ptr(), weight.data_ptr(), tail.data_ptr(), tails.data_ptr(),
              conv.data_ptr(), heads, int(tails.stride(0)));
    pair.delta(dim3(impl_->parallel ? 16 : 32, heads), projected.data_ptr(), conv.data_ptr(),
               neg.data_ptr(), bias.data_ptr(), state.data_ptr(), states.data_ptr(), out.data_ptr(),
               heads, int(states.stride(0)));
    return out;
}

Tensor PrefillKernels::decode_attention(const Tensor& x, const Tensor& qw, const Tensor& kw,
                                        const Tensor& cos, const Tensor& sin, Tensor& k, Tensor& v,
                                        int heads, const Tensor& slot, Tensor& parts,
                                        Tensor& lse) const {
    int rows = x.size(0), hk = k.size(1), capacity = k.size(2);
    auto q = at::empty({rows, heads, 256}, x.options());
    auto out = at::empty({rows, heads * 256}, x.options());
    impl_->decode_pack(dim3(rows, heads + 2 * hk), x.data_ptr(), qw.data_ptr(), kw.data_ptr(),
                       cos.data_ptr(), sin.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
                       rows, heads, hk, capacity, slot.data_ptr());
    impl_->split(dim3(lse.size(2), hk, rows), q.data_ptr(), k.data_ptr(), v.data_ptr(),
                 slot.data_ptr(), parts.data_ptr(), lse.data_ptr(), heads, capacity);
    impl_->merge(dim3(heads, rows, 8), parts.data_ptr(), lse.data_ptr(), slot.data_ptr(),
                 x.data_ptr(), out.data_ptr(), heads, int(x.stride(0)));
    return out;
}

Tensor PrefillKernels::delta(const Tensor& conv, const Tensor& gates, const Tensor& neg_a,
                             const Tensor& dt_bias, Tensor& state) const {
    const int n = conv.size(0);
    const int heads = state.size(0);
    const int rows = n * heads;
    const int chunks = (n + 63) / 64;
    const int width = heads * 128;
    const dim3 grid(chunks, heads);
    const auto bf16 = conv.options();
    const auto fp32 = state.options();
    const auto& kernels = *impl_;
    auto beta = at::empty({n, heads}, bf16);
    auto g = at::empty({n, heads}, fp32);
    kernels.gates(n, gates.data_ptr(), neg_a.data_ptr(), dt_bias.data_ptr(), beta.data_ptr(),
                  g.data_ptr());
    auto sums = at::empty_like(g);
    kernels.cumsum(grid, g.data_ptr(), sums.data_ptr(), 1.4426950216f, n);
    auto rstd = at::empty({rows}, fp32);
    auto normalize = [&](int start) {
        auto x = conv.narrow(1, start, width / 2).view({n, heads / 2, 128}).repeat_interleave(2, 1);
        auto y = at::empty_like(x);
        kernels.l2((rows + 7) / 8, x.data_ptr(), y.data_ptr(), rstd.data_ptr(), 1e-6f, rows);
        return y;
    };
    auto q = normalize(0);
    auto k = normalize(width / 2);
    auto v = conv.narrow(1, width, width).contiguous();
    // KKT writes only the lower triangle, WY consumes the full matrix.
    auto a = at::zeros({n, heads, 64}, bf16);
    auto w = at::empty_like(k);
    auto u = at::empty_like(k);
    kernels.solve(grid, k.data_ptr(), sums.data_ptr(), beta.data_ptr(), a.data_ptr(), n);
    kernels.recompute(grid, k.data_ptr(), v.data_ptr(), beta.data_ptr(), w.data_ptr(), u.data_ptr(),
                      a.data_ptr(), sums.data_ptr(), n);
    auto starts = at::empty({chunks, heads, 128, 128}, bf16);
    auto final_state = impl_->parallel ? state : at::empty_like(state);
    auto corrected = at::empty_like(k);
    kernels.recurrence(dim3(4, heads), k.data_ptr(), u.data_ptr(), w.data_ptr(),
                       corrected.data_ptr(), sums.data_ptr(), starts.data_ptr(),
                       final_state.data_ptr(), n);
    if (!impl_->parallel)
        state.copy_(final_state.transpose(1, 2));
    auto out = at::empty_like(k);
    kernels.output(dim3(1, chunks, heads), q.data_ptr(), k.data_ptr(), corrected.data_ptr(),
                   starts.data_ptr(), sums.data_ptr(), out.data_ptr(), 0.08838834764831845f, n);
    return out;
}
struct VisionKernels::Impl {
    Kernel rope, norm;
    explicit Impl(const Images* images) : rope(images->rope), norm(images->norm) {}
};
VisionKernels::VisionKernels() : impl_(std::make_unique<Impl>(current_images())) {}
VisionKernels::~VisionKernels() = default;

void VisionKernels::rope(const Tensor& packed, const Tensor& cos, const Tensor& sin, Tensor& q,
                         Tensor& k, Tensor& v) const {
    impl_->rope(packed.size(0) * packed.size(1), packed.data_ptr(), q.data_ptr(), k.data_ptr(),
                v.data_ptr(), cos.data_ptr(), sin.data_ptr(), int(packed.size(1)));
}
void VisionKernels::norm(const Tensor& hidden, const Tensor& projected, Tensor& residual,
                         Tensor& normalized, const Tensor& weight, const Tensor& bias) const {
    impl_->norm(hidden.numel() / 1024, hidden.data_ptr(), projected.data_ptr(), residual.data_ptr(),
                normalized.data_ptr(), weight.data_ptr(), bias.data_ptr());
}

struct ExpertKernels::Impl {
    Kernel initial, update, final, pack, split, merge, gate, swiglu;
    int heads, kv_heads, splits;
    Tensor q, sk, sv, partial, maxima, sums, attention;
    Impl(const Images& all, const Images::Attention& group, int tp)
        : initial(all.initial), update(all.update), final(all.final), pack(all.pack),
          split(group.split), merge(group.merge), gate(all.gate[1]), swiglu(all.modes[1].swiglu),
          heads(16 / tp), kv_heads(std::max(1, 4 / tp)), splits(8 * tp) {
        const auto bf16 = at::TensorOptions().device(at::kCUDA).dtype(at::kBFloat16);
        q = at::empty({heads, 50, 256}, bf16);
        sk = at::empty({kv_heads, 50, 256}, bf16);
        sv = at::empty_like(sk);
        partial = at::empty({heads * 50, splits, 256}, bf16.dtype(at::kFloat));
        maxima = at::empty({heads * 50, splits}, bf16.dtype(at::kFloat));
        sums = at::empty_like(maxima);
        attention = at::empty_like(q);
    }
};

ExpertKernels::ExpertKernels(int tp) {
    const auto* all = current_images();
    impl_ = std::make_unique<Impl>(*all, all->shard(tp).action, tp);
}
ExpertKernels::~ExpertKernels() = default;

void ExpertKernels::adapt(Tensor& hidden, const Tensor& weight, const Tensor& modulation,
                          const Tensor& output, const Tensor& delta, const Tensor& gates) const {
    if (!delta.defined()) {
        impl_->initial(50, hidden.data_ptr(), weight.data_ptr(), modulation.data_ptr(),
                       output.data_ptr());
        return;
    }
    const auto& kernel = output.scalar_type() == at::kFloat ? impl_->final : impl_->update;
    kernel(50, hidden.data_ptr(), weight.data_ptr(), modulation.data_ptr(), output.data_ptr(),
           delta.data_ptr(), gates.const_data_ptr<float>() + 4096);
}

Tensor ExpertKernels::attend(const Tensor& projected, const Tensor& qw, const Tensor& kw,
                             const Tensor& cos, const Tensor& sin, const Tensor& k, const Tensor& v,
                             const Tensor& visible) const {
    auto& t = *impl_;
    t.pack(dim3(50, t.heads + 2 * t.kv_heads), projected.data_ptr(), qw.data_ptr(), kw.data_ptr(),
           cos.data_ptr(), sin.data_ptr(), t.q.data_ptr(), t.sk.data_ptr(), t.sv.data_ptr(), 50,
           t.heads, t.kv_heads, 50);
    const int grouped = 50 * t.heads / t.kv_heads;
    t.split(dim3((grouped + 63) / 64, t.splits, t.kv_heads), t.q.data_ptr(), k.data_ptr(),
            v.data_ptr(), t.sk.data_ptr(), t.sv.data_ptr(), visible.data_ptr(),
            t.partial.data_ptr(), t.maxima.data_ptr(), t.sums.data_ptr(), int(k.stride(1)));
    t.merge(dim3(50 * t.heads, 4), t.partial.data_ptr(), t.maxima.data_ptr(), t.sums.data_ptr(),
            visible.data_ptr(), t.attention.data_ptr());
    auto out = at::empty({1, 50, t.heads * 256}, projected.options());
    t.gate(dim3(50, t.heads), t.attention.data_ptr(), projected.data_ptr(), out.data_ptr(), t.heads,
           int(projected.size(-1)), 50 * 256, 256);
    return out;
}

Tensor ExpertKernels::swiglu(const Tensor& projected) const {
    const int width = projected.size(-1) / 2;
    auto out = at::empty({1, 50, width}, projected.options());
    impl_->swiglu(dim3(50, (width + 1023) / 1024), projected.data_ptr(), out.data_ptr(), width);
    return out;
}

} // namespace dm1
