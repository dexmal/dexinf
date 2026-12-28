#include "vision.h"
#include "prefill.h"

#include <ATen/ops/_upsample_bicubic2d_aa.h>
#include <ATen/Parallel.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/InferenceMode.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <future>

namespace dm1 {
namespace {

constexpr int kViews = 3;
constexpr int kChannels = 3;
constexpr int kRawHeight = 480;
constexpr int kRawWidth = 640;
constexpr int kMaxHistory = 16;
constexpr int kPatch = 16;
constexpr int kTemporal = 2;
constexpr int kMerge = 2;
constexpr int kHidden = 1024;
constexpr int kOutput = 2560;
constexpr int kDepth = 24;
constexpr int kHeads = 16;
constexpr int kHeadDim = kHidden / kHeads;
constexpr int kPositionSide = 48;
constexpr double kNormEps = 1e-6;
constexpr char kPrefix[] = "model.vlm.model.visual.";

Tensor load(const Weights& weights, const at::Device& device, const std::string& key,
            at::ScalarType dtype) {
    return weights.get(kPrefix + key).to(device, dtype);
}

struct Affine {
    Tensor weight;
    Tensor bias;

    Affine(const Weights& weights, const at::Device& device, const std::string& name,
           at::ScalarType dtype = at::kBFloat16)
        : weight(load(weights, device, name + ".weight", dtype)),
          bias(load(weights, device, name + ".bias", dtype)) {}

    Tensor linear(const Tensor& input) const {
        return at::linear(input.to(at::kBFloat16), weight, bias);
    }

    Tensor layer_norm(const Tensor& input) const {
        return at::layer_norm(input, {kHidden}, weight, bias, kNormEps);
    }
};

// All rows are in spatial merge order: block y, block x, in-block y, in-block x.
Tensor merge_order(const Tensor& grid, int64_t height, int64_t width) {
    return grid.view({height / kMerge, kMerge, width / kMerge, kMerge})
        .permute({0, 2, 1, 3})
        .reshape({height * width});
}

struct Positions {
    Tensor learned;
    Tensor cosine;
    Tensor sine;
};

Positions make_positions(const Tensor& learned_table, int64_t height, int64_t width) {
    const auto device = learned_table.device();
    const auto cpu_float = at::TensorOptions().device(at::kCPU).dtype(at::kFloat);
    const auto y = at::linspace(0, kPositionSide - 1, height, cpu_float).unsqueeze(1);
    const auto x = at::linspace(0, kPositionSide - 1, width, cpu_float).unsqueeze(0);
    const auto y0 = y.to(at::kLong);
    const auto x0 = x.to(at::kLong);
    const auto y1 = (y0 + 1).clamp_max(kPositionSide - 1);
    const auto x1 = (x0 + 1).clamp_max(kPositionSide - 1);
    const auto dy = y - y0;
    const auto dx = x - x0;
    const auto index = at::stack({
                                     merge_order(y0 * kPositionSide + x0, height, width),
                                     merge_order(y0 * kPositionSide + x1, height, width),
                                     merge_order(y1 * kPositionSide + x0, height, width),
                                     merge_order(y1 * kPositionSide + x1, height, width),
                                 })
                           .to(device);
    const auto fraction = at::stack({
                                        merge_order((1 - dy) * (1 - dx), height, width),
                                        merge_order((1 - dy) * dx, height, width),
                                        merge_order(dy * (1 - dx), height, width),
                                        merge_order(dy * dx, height, width),
                                    })
                              .to(device);
    const auto corners = at::embedding(learned_table, index) * fraction.unsqueeze(-1);
    auto learned = corners[0] + corners[1] + corners[2] + corners[3];

    const auto y_pos = at::arange(height, cpu_float).unsqueeze(1).expand({height, width});
    const auto x_pos = at::arange(width, cpu_float).unsqueeze(0).expand({height, width});
    const auto exponent = at::arange(0, kHeadDim / 2, 2, cpu_float) / (kHeadDim / 2);
    const auto inv_freq = at::pow(10000.0, exponent).reciprocal().to(device);
    const auto y_angle = at::outer(merge_order(y_pos, height, width).to(device), inv_freq);
    const auto x_angle = at::outer(merge_order(x_pos, height, width).to(device), inv_freq);
    const auto angle = at::cat({y_angle, x_angle, y_angle, x_angle}, -1);
    return {learned, angle.cos().unsqueeze(1), angle.sin().unsqueeze(1)};
}

Tensor rotate(const Tensor& projection, const Positions& position) {
    const auto x = projection.to(at::kFloat);
    const auto half0 = x.narrow(-1, 0, kHeadDim / 2);
    const auto half1 = x.narrow(-1, kHeadDim / 2, kHeadDim / 2);
    const auto rotated = at::cat({-half1, half0}, -1);
    return (x * position.cosine + rotated * position.sine).to(at::kBFloat16);
}

struct Block {
    Affine norm1;
    Affine norm2;
    Affine qkv;
    Affine projection;
    Affine mlp_up;
    Affine mlp_down;

    Block(const Weights& weights, const at::Device& device, const std::string& name)
        : norm1(weights, device, name + ".norm1", at::kFloat),
          norm2(weights, device, name + ".norm2", at::kFloat),
          qkv(weights, device, name + ".attn.qkv"),
          projection(weights, device, name + ".attn.proj"),
          mlp_up(weights, device, name + ".mlp.linear_fc1"),
          mlp_down(weights, device, name + ".mlp.linear_fc2") {}

    Tensor run(const Tensor& hidden, const Positions& position,
               const VisionKernels* kernels) const {
        const auto segments = hidden.size(0);
        const auto spatial = hidden.size(1);
        const auto packed =
            qkv.linear(norm1.layer_norm(hidden)).view({segments, spatial, 3, kHeads, kHeadDim});
        Tensor q, k, v;
        if (kernels) {
            q = at::empty({segments, kHeads, spatial, kHeadDim}, packed.options());
            k = at::empty_like(q);
            v = at::empty_like(q);
            kernels->rope(packed, position.cosine, position.sine, q, k, v);
        } else {
            q = rotate(packed.select(2, 0), position).contiguous().transpose(1, 2);
            k = rotate(packed.select(2, 1), position).contiguous().transpose(1, 2);
            v = packed.select(2, 2).contiguous().transpose(1, 2);
        }
        // Each image and history tubelet is its own non-causal attention window.
        const auto attention =
            at::scaled_dot_product_attention(q, k, v, {}, 0.0, false, 0.125, true);
        const auto attended = attention.transpose(1, 2).reshape({segments, spatial, kHidden});
        const auto projected = projection.linear(attended);
        Tensor residual, normalized;
        if (kernels) {
            residual = at::empty_like(hidden);
            normalized = at::empty_like(hidden);
            kernels->norm(hidden, projected, residual, normalized, norm2.weight, norm2.bias);
        } else {
            residual = hidden + projected;
            normalized = norm2.layer_norm(residual);
        }
        const auto activated = at::gelu(mlp_up.linear(normalized), "tanh");
        return residual + mlp_down.linear(activated);
    }
};

Tensor patchify(const Tensor& frames) {
    const auto segments = frames.size(0);
    const auto height = frames.size(-2) / kPatch;
    const auto width = frames.size(-1) / kPatch;
    // Fused Qwen rescale/normalize with mean and std 0.5 and rescale 1/255.
    const auto normalized = (frames.to(at::kFloat) - 127.5) / 127.5;
    return normalized
        .reshape({segments, kTemporal, kChannels, height / kMerge, kMerge, kPatch, width / kMerge,
                  kMerge, kPatch})
        .permute({0, 3, 6, 4, 7, 2, 1, 5, 8})
        .reshape({segments * height * width, kChannels, kTemporal, kPatch, kPatch})
        .to(at::kBFloat16);
}

// For the fixed 480x640 source, the pixel budget always requires downsampling.
std::pair<int64_t, int64_t> history_size(int64_t count, int64_t padded_count) {
    constexpr int64_t factor = kPatch * kMerge;
    constexpr int64_t max_pixels = 1048576;
    constexpr int64_t pixels_per_frame = 32 * factor * factor * kTemporal;
    const auto budget = std::min(max_pixels, count * pixels_per_frame);
    const auto beta =
        std::sqrt(static_cast<double>(padded_count * kRawHeight * kRawWidth) / budget);
    return {
        static_cast<int64_t>(kRawHeight / beta / factor) * factor,
        static_cast<int64_t>(kRawWidth / beta / factor) * factor,
    };
}

// Split complete windows in camera-major order, assigning the remainder to
// the first ranks. The local batch size also selects the ViT GEMM algorithm.
struct Windows {
    int64_t base, extra;

    Windows(int64_t total, int workers) : base(total / workers), extra(total % workers) {}
    int64_t start(int rank) const {
        return rank * base + std::min<int64_t>(rank, extra);
    }
    int64_t count(int rank) const {
        return base + (rank < extra);
    }
};

Tensor history_tubelets(const Tensor& pixels, const at::Device& device) {
    auto resized = pixels.to(device).permute({0, 1, 4, 2, 3});
    const auto count = resized.size(0);
    if (count % kTemporal != 0)
        resized = at::cat({resized, resized.narrow(0, count - 1, 1)}, 0);
    return resized.transpose(0, 1).reshape({kViews * resized.size(0) / kTemporal, kTemporal,
                                            kChannels, pixels.size(2), pixels.size(3)});
}

// Input is NCHW, where each view can have a different shape or number of frames.
Tensor tubelets(Tensor frames) {
    const auto count = frames.size(0);
    if (count % kTemporal)
        frames = at::cat({frames, frames.narrow(0, count - 1, 1)}, 0);
    return frames.reshape({-1, kTemporal, kChannels, frames.size(2), frames.size(3)});
}

bool identical(const Tensor& a, const Tensor& b) {
    return a.view(at::kShort).equal(b.view(at::kShort));
}

Tensor merge_tail(const Tensor& old, const Tensor& tail) {
    const auto prior = old.view({kViews, 8, 54, kOutput}).narrow(1, 1, 7);
    const auto last = tail.view({kViews, -1, 54, kOutput}).select(1, -1).unsqueeze(1);
    return at::cat({prior, last}, 1).reshape_as(old);
}

} // namespace

VisionBatch resize_views(const Dm1View* views, int32_t count, int64_t image_rows,
                         int64_t video_rows) {
    constexpr int64_t max_pixels = 2560 * 1440;
    constexpr int64_t factor = kPatch * kMerge;
    const auto dimensions = [&](int64_t h, int64_t w) {
        return h > 0 && w > 0 && h <= max_pixels && w <= max_pixels / h;
    };
    const auto target = [&](int64_t h, int64_t w) {
        return dimensions(h, w) && h % factor == 0 && w % factor == 0;
    };
    TORCH_CHECK(views && count >= 1 && count <= kMaxFleetViews, "Invalid DM1 vision views");
    for (int32_t i = 0; i < count; ++i) {
        const auto& v = views[i];
        TORCH_CHECK(v.current && dimensions(v.current_height, v.current_width) &&
                        target(v.image_height, v.image_width),
                    "Invalid DM1 image geometry");
        image_rows -= v.image_height / factor * (v.image_width / factor);
        TORCH_CHECK(
            v.history_frames >= 0 && v.history_frames <= kMaxHistory &&
                (!v.history_frames || (v.history && dimensions(v.history_height, v.history_width) &&
                                       target(v.video_height, v.video_width))),
            "Invalid DM1 video geometry");
        if (v.history_frames)
            video_rows -= ((v.history_frames + 1) / kTemporal) * (v.video_height / factor) *
                          (v.video_width / factor);
    }
    TORCH_CHECK(image_rows == 0 && video_rows == 0,
                "DM1 vision dimensions do not match the prompt");
    const auto resize = [](const uint8_t* data, int64_t n, int64_t h, int64_t w, int64_t out_h,
                           int64_t out_w) {
        auto input = at::from_blob(const_cast<uint8_t*>(data), {n, h, w, kChannels}, at::kByte)
                         .permute({0, 3, 1, 2});
        return (h == out_h && w == out_w)
                   ? input
                   : at::_upsample_bicubic2d_aa(input, {out_h, out_w}, false);
    };
    VisionBatch batch;
    batch.reserve(count);
    for (int32_t i = 0; i < count; ++i) {
        const auto& v = views[i];
        auto current =
            resize(v.current, 1, v.current_height, v.current_width, v.image_height, v.image_width);
        auto history = v.history_frames ? resize(v.history, v.history_frames, v.history_height,
                                                 v.history_width, v.video_height, v.video_width)
                                        : Tensor{};
        batch.push_back({std::move(current), std::move(history)});
    }
    return batch;
}

void VisionHistory::configure(std::string_view target, int tp, bool cot) {
    TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8, "Invalid DM1 vision group");
    *this = VisionHistory{};
    // Rolling is qualified only on these full-history profiles. TP4 keeps
    // six tubelets per ViT batch by assigning the entire tail to rank 3.
    const bool pro = target == "nvidia/pro6000";
    const bool hopper = target == "nvidia/h100";
    const bool ada = target == "nvidia/rtx4090";
    tp_ = tp;
    const bool roll = (pro && tp <= 4) || (ada && tp == 4) ||
                      (hopper && ((tp == 1 && !cot) || tp == 2 || (tp == 4 && cot)));
    tail_ = roll ? (pro && tp == 2 ? 4 : 2) : 0;
    prefetch_ = !(cot && ((ada && tp == 2) || (hopper && tp == 1))) && !(hopper && tp == 8 && !cot);
}

void VisionHistory::prepare(const uint8_t* data, int64_t count) {
    TORCH_CHECK(count >= 0 && count <= kMaxHistory && (!count || data), "Invalid DM1 history");
    plan_ = Plan::Full;
    if (count != kMaxHistory) {
        snapshots_ = {};
        previous_raw_ = Tensor{};
    }
    if (!count) {
        pixels_ = at::empty({0}, at::kByte);
        return;
    }
    const auto [h, w] = history_size(count, count + count % kTemporal);
    const auto raw = at::from_blob(const_cast<uint8_t*>(data),
                                   {count, kViews, kRawHeight, kRawWidth, kChannels}, at::kByte);
    auto next = at::empty({count, kViews, h, w, kChannels}, at::kByte);
    const auto resize = [&](int start, int length) {
        const c10::InferenceMode guard;
        const auto src = raw.narrow(0, start, length).flatten(0, 1).permute({0, 3, 1, 2});
        auto dst = next.narrow(0, start, length).flatten(0, 1).permute({0, 3, 1, 2});
        at::_upsample_bicubic2d_aa_out(dst, src, {h, w}, false);
    };
    if (prefetch_ && count == kMaxHistory) {
        // HTTP requests may recycle buffers. Match every raw byte before
        // carrying forward the previous fifteen resized RGB triplets.
        constexpr auto bytes = kRawHeight * kRawWidth * kViews * kChannels;
        const bool slide =
            previous_raw_.defined() && std::memcmp(data, previous_raw_.data_ptr(), 15 * bytes) == 0;
        if (slide) {
            auto job = std::async(std::launch::async, resize, 15, 1);
            std::memcpy(next.data_ptr(), pixels_[1].data_ptr(), 15 * next[0].nbytes());
            job.get();
        } else if (at::get_num_threads() == 1) {
            std::array<std::future<void>, 3> jobs;
            for (int i = 0; i < 3; ++i)
                jobs[i] = std::async(std::launch::async, resize, 4 * i, 4);
            resize(12, 4);
            for (auto& job : jobs)
                job.get();
        } else {
            resize(0, count);
        }
        if (!previous_raw_.defined())
            previous_raw_ = at::empty_like(raw.narrow(0, 1, 15));
        std::memcpy(previous_raw_.data_ptr(), data + bytes, 15 * bytes);
    } else {
        resize(0, count);
    }
    pixels_ = std::move(next);
    if (!tail_ || count != kMaxHistory)
        return;

    // Two new frames shift each camera by one complete temporal patch.
    // The two immutable snapshots share storage with the CPU staging buffers.
    const bool hit =
        snapshots_[0].defined() &&
        std::memcmp(pixels_.data_ptr(), snapshots_[0][2].data_ptr(), 14 * pixels_[0].nbytes()) == 0;
    votes_.fill(false);
    plan_ =
        hit ? (audited_ ? Plan::Reuse : Plan::Audit) : (calibrated_ ? Plan::Miss : Plan::Calibrate);
}

void VisionHistory::commit() {
    if (plan_ == Plan::Full)
        return;
    if (plan_ == Plan::Calibrate || plan_ == Plan::Audit) {
        if (!std::all_of(votes_.begin(), votes_.begin() + tp_, [](bool ok) { return ok; })) {
            tail_ = 0;
            snapshots_ = {};
            return;
        }
        calibrated_ = true;
        audited_ = plan_ == Plan::Audit;
    }
    snapshots_[0] = std::move(snapshots_[1]);
    snapshots_[1] = pixels_;
}

struct Vision::Impl {
    Rank rank;
    const at::Device device;
    const Affine patch_embed;
    const Affine merger_norm;
    const Affine merger_up;
    const Affine merger_down;
    std::vector<Block> blocks;
    std::unique_ptr<VisionKernels> kernels;
    std::array<std::array<Tensor, 2>, 2> previous;
    Tensor learned_table;
    Positions image_positions;
    std::array<Positions, 3> video_positions;
    struct Grid {
        int64_t height, width;
        Positions positions;
    };
    std::vector<Grid> grids;

    Impl(const Weights& weights, const Rank& r, bool cot, bool mixed)
        : rank(r), device(r.device), patch_embed(weights, device, "patch_embed.proj"),
          merger_norm(weights, device, "merger.norm", at::kFloat),
          merger_up(weights, device, "merger.linear_fc1"),
          merger_down(weights, device, "merger.linear_fc2") {
        if ((!cot || mixed) && device.is_cuda())
            kernels = std::make_unique<VisionKernels>();
        blocks.reserve(kDepth);
        for (int layer = 0; layer < kDepth; ++layer) {
            blocks.emplace_back(weights, device, "blocks." + std::to_string(layer));
        }

        learned_table = load(weights, device, "pos_embed.weight", at::kFloat);
        image_positions = make_positions(learned_table, kRawHeight / kPatch, kRawWidth / kPatch);
        video_positions = {
            make_positions(learned_table, 8, 12),
            make_positions(learned_table, 12, 16),
            make_positions(learned_table, 12, 18),
        };
    }

    Tensor encode(const Tensor& frames, const Positions& position, bool cot) const {
        if (rank.size == 1)
            return local_encode(frames, position, cot);
        const Windows windows(frames.size(0), rank.size);
        const auto count = windows.count(rank.index);
        const auto rows = position.learned.size(0) / (kMerge * kMerge);
        auto local =
            at::zeros({windows.count(0) * rows, kOutput}, frames.options().dtype(at::kBFloat16));
        if (count) {
            auto input = frames.narrow(0, windows.start(rank.index), count);
            local.narrow(0, 0, count * rows).copy_(local_encode(input, position, cot));
        }
        auto shards = rank.gather(local);
        if (!windows.extra)
            return shards.flatten(0, 1);
        std::vector<Tensor> parts;
        for (int i = 0; i < rank.size; i++)
            parts.push_back(shards[i].narrow(0, 0, windows.count(i) * rows));
        return at::cat(parts);
    }

    // Ranks 0..2 encode one current view each. The rest encode the TP8
    // history or TP4 tail. Pad only the collective, never the ViT input.
    std::pair<Tensor, Tensor> encode_joint(const Tensor& images, const Tensor& history,
                                           const Positions& video_pos, bool cot) const {
        const int workers = rank.size - kViews;
        const auto count = history.size(0);
        const auto padded = count + count % kTemporal;
        const Windows windows(kViews * (padded / kTemporal), workers);
        const auto image_rows = image_positions.learned.size(0) / (kMerge * kMerge);
        const auto video_rows = video_pos.learned.size(0) / (kMerge * kMerge);
        const auto rows = std::max(image_rows, windows.count(0) * video_rows);
        auto local = at::zeros({rows, kOutput}, images.options().dtype(at::kBFloat16));
        if (rank.index < kViews) {
            auto input = images.narrow(0, rank.index, 1);
            local.narrow(0, 0, image_rows).copy_(local_encode(input, image_positions, cot));
        } else {
            const int worker = rank.index - kViews;
            const auto n = windows.count(worker);
            if (n) {
                auto clips = history_tubelets(history, device);
                auto input = clips.narrow(0, windows.start(worker), n);
                local.narrow(0, 0, n * video_rows).copy_(local_encode(input, video_pos, cot));
            }
        }
        // Empty shards still participate when there are fewer tubelets than workers.
        auto shards = rank.gather(local);
        auto current = shards.narrow(0, 0, kViews).narrow(1, 0, image_rows);
        std::vector<Tensor> parts;
        for (int i = 0; i < workers; ++i)
            parts.push_back(shards[kViews + i].narrow(0, 0, windows.count(i) * video_rows));
        return {current.flatten(0, 1), at::cat(parts)};
    }

    Tensor local_encode(const Tensor& frames, const Positions& position, bool cot) const {
        const auto patches = patchify(frames);
        // NoCoT uses the reference's equivalent linear patch projection.
        // CoT preserves Conv3d accumulation order.
        const auto* fused = cot ? nullptr : kernels.get();
        auto projected =
            fused ? at::linear(patches.flatten(1), patch_embed.weight.flatten(1), patch_embed.bias)
                  : at::conv3d(patches, patch_embed.weight, patch_embed.bias,
                               {kTemporal, kPatch, kPatch});
        auto hidden =
            projected.view({frames.size(0), position.learned.size(0), kHidden}) + position.learned;
        for (const auto& block : blocks) {
            hidden = block.run(hidden, position, fused);
        }
        const auto merged = merger_norm.layer_norm(hidden).view({-1, kMerge * kMerge * kHidden});
        return merger_down.linear(at::gelu(merger_up.linear(merged))).contiguous();
    }

    const Positions& positions(int64_t height, int64_t width) {
        for (auto& grid : grids)
            if (grid.height == height && grid.width == width)
                return grid.positions;
        if (grids.size() == 2 * kMaxFleetViews)
            grids.erase(grids.begin());
        return grids.emplace_back(Grid{height, width, make_positions(learned_table, height, width)})
            .positions;
    }

    Tensor encode_views(const std::vector<Tensor>& views, bool cot) {
        std::vector<Tensor> encoded(views.size());
        for (size_t i = 0; i < views.size(); ++i) {
            if (encoded[i].defined())
                continue;
            const int64_t h = views[i].size(3), w = views[i].size(4);
            std::vector<Tensor> group;
            std::vector<size_t> indexes;
            for (size_t j = i; j < views.size(); ++j)
                if (views[j].size(3) == h && views[j].size(4) == w) {
                    group.push_back(views[j]);
                    indexes.push_back(j);
                }
            auto frames = group.size() == 1 ? group.front() : at::cat(group, 0);
            auto output = encode(frames, positions(h / kPatch, w / kPatch), cot);
            const int64_t rows = (h / (kPatch * kMerge)) * (w / (kPatch * kMerge));
            int64_t start = 0;
            for (auto index : indexes) {
                const int64_t n = views[index].size(0) * rows;
                encoded[index] = output.narrow(0, start, n);
                start += n;
            }
        }
        return encoded.empty() ? at::empty({0, kOutput},
                                           at::TensorOptions().device(device).dtype(at::kBFloat16))
                               : at::cat(encoded);
    }
};

Vision::Vision(const Weights& weights, const Rank& rank, bool cot, bool mixed) {
    const c10::InferenceMode inference;
    const c10::DeviceGuard guard(rank.device);
    impl_ = std::make_unique<Impl>(weights, rank, cot, mixed);
}

Vision::~Vision() {
    const c10::DeviceGuard guard(impl_->device);
    impl_.reset();
}

std::pair<Tensor, Tensor> Vision::run(const Tensor& current, VisionHistory& history, bool cot) {
    const c10::InferenceMode inference;
    const c10::DeviceGuard guard(impl_->device);
    const std::array<int64_t, 4> frame_shape{kViews, kRawHeight, kRawWidth, kChannels};
    TORCH_CHECK(current.device().is_cpu() && current.scalar_type() == at::kByte &&
                    current.is_contiguous() && current.sizes() == at::IntArrayRef(frame_shape),
                "DM1 current images must be contiguous CPU RGB8 [3,480,640,3]");

    const auto images = current.to(impl_->device)
                            .permute({0, 3, 1, 2})
                            .unsqueeze(1)
                            .expand({kViews, kTemporal, kChannels, kRawHeight, kRawWidth});
    using Plan = VisionHistory::Plan;
    const auto& pixels = history.pixels();
    const auto count = pixels.size(0);
    const auto& positions = impl_->video_positions[count == 1 ? 0 : (count % 2 ? 1 : 2)];
    auto& previous = impl_->previous[cot];
    const auto plan = history.plan();
    const auto tp = impl_->rank.size;
    if (plan == Plan::Full)
        previous = {};
    if (count && tp == 8)
        return impl_->encode_joint(images, pixels, positions, cot);

    Tensor image, video;
    if (plan != Plan::Reuse || tp != 4)
        image = impl_->encode(images, impl_->image_positions, cot);
    if (!count)
        return {image, at::empty({0, kOutput}, image.options())};
    const auto encode = [&](const Tensor& frames) {
        return impl_->encode(history_tubelets(frames, impl_->device), positions, cot);
    };
    if (plan != Plan::Reuse)
        video = encode(pixels);
    if (plan == Plan::Full)
        return {image, video};

    if (plan != Plan::Miss) {
        const int windows = history.tail();
        const auto frames = pixels.narrow(0, count - 2 * windows, 2 * windows);
        auto [current_image, tail] = tp == 4 ? impl_->encode_joint(images, frames, positions, cot)
                                             : std::make_pair(image, encode(frames));
        if (plan == Plan::Reuse) {
            image = current_image;
            video = merge_tail(previous[0], tail);
        } else {
            // A smaller batch can change the GEMM accumulation order.
            // Return the full path until every rank validates a real hit.
            const auto expected =
                video.view({kViews, 8, 54, kOutput}).narrow(1, 8 - windows, windows);
            bool same = identical(tail.view_as(expected), expected);
            if (tp == 4)
                same = same && identical(current_image, image);
            if (plan == Plan::Audit)
                same = same && identical(merge_tail(previous[0], tail), video);
            history.vote(impl_->rank.index, same);
        }
    }
    previous[0] = std::move(previous[1]);
    previous[1] = video.clone();
    return {image, video};
}

std::pair<Tensor, Tensor> Vision::run(const VisionBatch& views, bool cot) {
    const c10::InferenceMode inference;
    const c10::DeviceGuard guard(impl_->device);
    std::vector<Tensor> images, videos;
    for (const auto& view : views) {
        const auto current = view.current.to(impl_->device);
        images.push_back(current.unsqueeze(1).expand(
            {1, kTemporal, kChannels, current.size(2), current.size(3)}));
        if (view.history.defined())
            videos.push_back(tubelets(view.history.to(impl_->device)));
    }
    return {impl_->encode_views(images, cot), impl_->encode_views(videos, cot)};
}

} // namespace dm1
