#include "abi.h"
#include "common.h"
#include "expert.h"
#include "drafter.h"
#include "vision.h"
#include "vlm.h"

#include <ATen/CPUGeneratorImpl.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <nccl.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <utility>
#include <future>
#include <mutex>

namespace dm1 {
namespace {
void check(ncclResult_t result) {
    TORCH_CHECK(result == ncclSuccess, "DM1 NCCL failure: ", ncclGetErrorString(result));
}
} // namespace

void Rank::sum(Tensor& x) const {
    if (size == 1)
        return;
    TORCH_CHECK(x.is_contiguous() && x.device() == device, "invalid DM1 all-reduce input");
    ncclDataType_t type;
    switch (x.scalar_type()) {
    case at::kBFloat16:
        type = ncclBfloat16;
        break;
    case at::kFloat:
        type = ncclFloat32;
        break;
    case at::kHalf:
        type = ncclFloat16;
        break;
    default:
        TORCH_CHECK(false, "unsupported DM1 all-reduce type");
    }
    arrive(RankGate::Op::Sum, x.nbytes());
    check(ncclAllReduce(x.data_ptr(), x.data_ptr(), x.numel(), type, ncclSum,
                        static_cast<ncclComm_t>(comm), c10::cuda::getCurrentCUDAStream()));
}

namespace {
constexpr int64_t kStop = 248046;
constexpr int64_t kCapacity = 4096;
constexpr uint64_t kLegacyMask =
    (UINT64_C(0x7f) << 7) | (UINT64_C(0x7f) << 21) | (UINT64_C(1) << 63);

void validate_device(int ordinal, const std::string& target) {
    cudaDeviceProp p{};
    C10_CUDA_CHECK(cudaGetDeviceProperties(&p, ordinal));
    const std::string name(p.name);
    const int sm = p.major * 10 + p.minor;
    const bool valid =
        (target == "nvidia/rtx4090" && sm == 89 && name == "NVIDIA GeForce RTX 4090") ||
        (target == "nvidia/h100" && sm == 90 && name == "NVIDIA H100 80GB HBM3") ||
        (target == "nvidia/pro6000" && sm == 120 &&
         (name.rfind("NVIDIA RTX PRO 6000 Blackwell", 0) == 0 || name == "NVIDIA RPBZZZ6"));
    TORCH_CHECK(valid, "DM1 target ", target, " does not match device ", ordinal, " (", name, ")");
}

template <class F> void capture(at::cuda::CUDAGraph& graph, F fn) {
    graph.capture_begin({}, cudaStreamCaptureModeThreadLocal);
    try {
        fn();
    } catch (...) {
        try {
            graph.capture_end();
        } catch (...) {
        }
        throw;
    }
    graph.capture_end();
}

// One bounded graph per rank. A new prompt geometry is first run eagerly so
// changes in instruction length or episode history cannot grow the graph pool.
struct Prefill {
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    std::array<Tensor, 6> inputs;
    Tensor first;
    std::array<int64_t, 6> previous{};
    bool previous_cot = false, graph_cot = false;

    Tensor run(const Rank& rank, Vlm& vlm, const std::array<Tensor, 6>& values, bool cot) {
        auto forward = [&](const auto& x) {
            return vlm.prefill(x[0], x[1], x[2], x[3], x[4], x[5], cot);
        };
        std::array<int64_t, 6> shape;
        bool matches = bool(graph) && cot == graph_cot;
        for (size_t i = 0; i < inputs.size(); ++i) {
            shape[i] = values[i].numel();
            matches = matches && inputs[i].sizes() == values[i].sizes() &&
                      inputs[i].options().type_equal(values[i].options());
        }
        if (shape != previous || cot != previous_cot) {
            previous = shape;
            previous_cot = cot;
            return forward(values);
        }
        if (!matches) {
            graph.reset();
            first = Tensor{};
            for (size_t i = 0; i < inputs.size(); ++i)
                inputs[i] = values[i].clone();
            auto next = std::make_unique<at::cuda::CUDAGraph>();
            capture(*next, [&] { first = forward(inputs); });
            graph = std::move(next);
            graph_cot = cot;
        } else {
            for (size_t i = 0; i < inputs.size(); ++i)
                inputs[i].copy_(values[i]);
        }
        rank.arrive(RankGate::Op::Prefill, shape[0]);
        graph->replay();
        return first;
    }
};

class Policy {
    Rank rank_;
    int width_;
    DraftPolicy policy_;
    bool packet_;
    Vision vision_;
    Vlm vlm_;
    Expert expert_;
    Prefill prefill_;
    Tensor noise_, visible_, suffix_, invalid_action_, actions_;
    uint64_t action_mask_ = 0;
    Tensor token_, slot_, pos_, batch_;
    struct Verification {
        Tensor proposal, host, predictions, reply, response;
        at::cuda::CUDAGraph graph;
    };
    std::array<Verification, 9> blocks_;
    at::cuda::CUDAGraph decode_graph_, step_graph_, action_graph_;
    bool decoded_ = false, denoised_ = false;

    // Record the consumed token before advancing. This includes im_end in the
    // cache. Rows after im_end are hidden from the expert by visible_.
    void advance(int index) {
        batch_.narrow(0, index, 1).copy_(token_);
        token_.copy_(vlm_.step(token_, slot_, pos_));
        slot_.add_(1);
        pos_.add_(1);
    }

    void record(int width) {
        auto& block = blocks_[width];
        auto pinned = at::TensorOptions().dtype(at::kLong).pinned_memory(true);
        block.host = at::zeros({width + 1}, pinned);
        block.proposal = at::empty({width + 1}, token_.options());
        if (packet_) {
            block.reply = at::empty({2}, token_.options());
            block.response = at::empty({2}, pinned);
        }
        capture(block.graph, [&] {
            block.proposal.copy_(block.host, true);
            auto input = block.proposal.narrow(0, 0, width);
            block.predictions = vlm_.verify(input, slot_, pos_);
            if (packet_) {
                vlm_.commit(block.proposal, block.predictions, token_, slot_, pos_, block.reply);
                block.response.copy_(block.reply, true);
            }
        });
    }

    // The first row consumes the known greedy token. The verifier predicts
    // each successor. Only the matching prefix can become history.
    uint32_t verify(Dm1Output& out, uint32_t current, const Proposal& draft) {
        const int width = draft.width;
        TORCH_CHECK(width >= 2 && width <= width_ && blocks_[width].host.defined() &&
                        draft.count >= 1 && draft.count < width &&
                        draft.count <= int(draft.ids.size()) &&
                        out.count + draft.count + 1 <= std::size(out.tokens),
                    "invalid DM1 proposal");
        auto& block = blocks_[width];
        auto* tokens = block.host.data_ptr<int64_t>();
        std::fill_n(tokens, width, current);
        std::copy_n(draft.ids.begin(), draft.count, tokens + 1);
        tokens[width] = draft.count + 1;
        rank_.arrive(RankGate::Op::Verify, width);
        block.graph.replay();
        int accepted = 1;
        int64_t next;
        if (packet_) {
            c10::cuda::getCurrentCUDAStream().synchronize();
            const auto* reply = block.response.data_ptr<int64_t>();
            TORCH_CHECK(reply[0] >= 1 && reply[0] <= draft.count + 1, "invalid DM1 commit");
            accepted = static_cast<int>(reply[0]);
            next = reply[1];
        } else {
            auto host = block.predictions.cpu();
            const auto* predicted = host.data_ptr<int64_t>();
            while (accepted <= draft.count && tokens[accepted - 1] != kStop &&
                   predicted[accepted - 1] == tokens[accepted])
                ++accepted;
            vlm_.accept(accepted, width);
            slot_.add_(accepted);
            pos_.add_(accepted);
            token_.copy_(block.predictions.narrow(0, accepted - 1, 1));
            next = predicted[accepted - 1];
        }
        std::copy_n(tokens, accepted, out.tokens + out.count);
        out.count += accepted;
        return next;
    }

    void decode(const Dm1Input& in, Tensor first, Dm1Output& out) {
        token_.copy_(first.reshape({1}));
        slot_.fill_(in.length);
        pos_.fill_(in.suffix_pos);
        int limit = std::min<int64_t>(kCapacity - in.length, std::size(out.tokens));
        if (!limit)
            return;
        if (!decoded_) {
            advance(0);
            capture(step_graph_, [&] { advance(0); });
            capture(decode_graph_, [&] {
                for (int i = 0; i < width_; ++i)
                    advance(i);
            });
            for (int width : kVerifyWidths)
                if (width <= width_)
                    record(width);
            decoded_ = true;
            out.tokens[out.count++] = batch_[0].item<int64_t>();
            if (out.tokens[0] == kStop)
                return;
        }
        if (in.draft_count > 0 && out.count < limit) {
            Drafter drafter(in, policy_);
            uint32_t current = token_.item<int64_t>();
            while (out.count < limit) {
                if (current == kStop) {
                    rank_.arrive(RankGate::Op::Step);
                    step_graph_.replay();
                    out.tokens[out.count++] = current;
                    return;
                }
                const int available = limit - out.count;
                const auto draft = available < width_ ? Proposal{} : drafter.propose(out, current);
                if (draft.count) {
                    current = verify(out, current, draft);
                    if (out.tokens[out.count - 1] == kStop)
                        return;
                } else {
                    rank_.arrive(RankGate::Op::Step);
                    step_graph_.replay();
                    out.tokens[out.count++] = current;
                    current = token_.item<int64_t>();
                }
            }
            return;
        }
        // Without a previous trajectory, amortize the D2H synchronization.
        while (out.count < limit) {
            const int n = std::min(width_, limit - static_cast<int>(out.count));
            if (n == width_) {
                rank_.arrive(RankGate::Op::Decode);
                decode_graph_.replay();
            } else
                for (int i = 0; i < n; ++i)
                    advance(i);
            auto host = batch_.narrow(0, 0, n).cpu();
            for (int j = 0; j < n; ++j) {
                auto id = host.data_ptr<int64_t>()[j];
                out.tokens[out.count++] = id;
                if (id == kStop)
                    return;
            }
        }
    }

  public:
    Policy(const Weights& weights, Rank rank, int width, DraftPolicy policy, bool packet,
           bool mixed)
        : rank_(rank), width_(width), policy_(policy), packet_(packet),
          vision_(weights, rank, width > 0, mixed), vlm_(weights, rank, width, mixed),
          expert_(weights, rank) {
        auto opts = at::TensorOptions().device(rank.device).dtype(at::kLong);
        noise_ = at::empty({1, 50, 64}, opts.dtype(at::kFloat));
        visible_ = at::empty({1}, opts);
        suffix_ = at::empty({1}, opts);
        invalid_action_ = at::empty({64}, opts.dtype(at::kBool));
        token_ = at::empty({1}, opts);
        slot_ = at::empty({1}, opts);
        pos_ = at::empty({1}, opts);
        batch_ = at::empty({width}, opts);
    }

    void run(const Dm1Input& in, const Tensor& noise, Dm1Output& out, bool cot,
             uint64_t action_mask, VisionHistory& history, const VisionBatch& views) {
        auto longs = [&](const int64_t* p, at::IntArrayRef size) {
            return at::from_blob(const_cast<int64_t*>(p), size, at::kLong).to(rank_.device);
        };
        auto [images, videos] = views.empty()
                                    ? vision_.run(at::from_blob(const_cast<uint8_t*>(in.current),
                                                                {3, 480, 640, 3}, at::kByte),
                                                  history, cot)
                                    : vision_.run(views, cot);
        TORCH_CHECK(images.size(0) == in.image_count && videos.size(0) == in.video_count,
                    "DM1 vision output does not match the prompt");
        auto first = prefill_.run(rank_, vlm_,
                                  {longs(in.ids, {in.length}), longs(in.positions, {3, in.length}),
                                   longs(in.images, {in.image_count}),
                                   longs(in.videos, {in.video_count}), images, videos},
                                  cot);
        out.count = 0;
        if (cot) {
            decode(in, first, out);
            if (out.count == 0 || out.tokens[out.count - 1] != kStop)
                return;
        }
        noise_.copy_(noise);
        visible_.fill_(in.visible + out.count);
        suffix_.fill_(in.suffix_pos + out.count);
        if (action_mask != action_mask_) {
            std::array<bool, 64> invalid;
            for (size_t i = 0; i < invalid.size(); ++i)
                invalid[i] = !(action_mask & (UINT64_C(1) << i));
            // Update the captured graph's mask buffer in place.
            invalid_action_.copy_(at::from_blob(invalid.data(), {64}, at::kBool));
            action_mask_ = action_mask;
        }
        if (!denoised_) {
            auto run = [&] {
                return expert_.run(noise_, vlm_.kv(), visible_, suffix_, invalid_action_);
            };
            // Warm up operator handles before recording the denoising loop.
            run();
            capture(action_graph_, [&] { actions_ = run(); });
            denoised_ = true;
        }
        rank_.arrive(RankGate::Op::Action);
        action_graph_.replay();
        TORCH_CHECK(actions_.numel() == std::size(out.actions) &&
                        actions_.scalar_type() == at::kFloat,
                    "unexpected DM1 action output");
        auto host = actions_.contiguous().cpu();
        std::memcpy(out.actions, host.data_ptr<float>(), sizeof(out.actions));
    }
};

struct Worker {
    c10::cuda::CUDAStream stream;
    std::unique_ptr<Policy> model;
    Tensor rounds;
};

struct Group {
    std::vector<ncclComm_t> comms;
    std::vector<Worker> workers;
    std::unique_ptr<RankGate> gate;
    std::atomic<bool> failed{false};
    bool default_cot = false, mixed = false;
    std::array<VisionHistory, 2> histories;
    std::unique_ptr<Exchange> exchange;

    ~Group() {
        // A failed peer may have queued work that still references shared buffers.
        if (failed)
            for (auto& worker : workers) {
                c10::cuda::CUDAStreamGuard guard(worker.stream);
                (void)cudaStreamSynchronize(worker.stream);
            }
        // CUDA driver modules and captured graphs belong to the rank's context.
        for (auto& worker : workers) {
            c10::cuda::CUDAStreamGuard stream(worker.stream);
            worker.model.reset();
        }
        workers.clear();
        for (auto comm : comms)
            if (comm) {
                if (failed)
                    ncclCommAbort(comm);
                else
                    ncclCommDestroy(comm);
            }
    }

    template <class F> void parallel(F fn) {
        auto call = [&](size_t i) {
            try {
                c10::InferenceMode mode;
                c10::cuda::CUDAStreamGuard stream(workers[i].stream);
                fn(i);
                if (gate) {
                    gate->wait(RankGate::Op::Done);
                    ncclResult_t status;
                    check(ncclCommGetAsyncError(comms[i], &status));
                    check(status);
                }
                workers[i].stream.synchronize();
            } catch (...) {
                // Each worker exclusively owns its communicator. Never abort a
                // peer that may still be using its handle from another thread.
                failed = true;
                if (gate)
                    gate->cancel(std::current_exception());
                if (auto comm = std::exchange(comms[i], nullptr))
                    ncclCommAbort(comm);
                throw;
            }
        };
        if (workers.size() == 1)
            return call(0);
        std::vector<std::future<void>> jobs;
        jobs.reserve(workers.size() - 1);
        // Do not let a TP rank enter a collective before every peer thread exists.
        // A launch failure must also release peers that are waiting to start.
        std::promise<void> start;
        auto ready = start.get_future().share();
        try {
            for (size_t i = 1; i < workers.size(); ++i)
                jobs.emplace_back(std::async(std::launch::async, [&, ready, i] {
                    ready.get();
                    call(i);
                }));
        } catch (...) {
            start.set_exception(std::current_exception());
            throw;
        }
        start.set_value();
        call(0);
        for (auto& job : jobs)
            job.get();
    }

    void init(int fd, const char* target, int first, int tp, int width, bool mixed_modes) {
        TORCH_CHECK(target && first >= 0 && (tp == 1 || tp == 2 || tp == 4 || tp == 8) &&
                        (width == 0 || width == 4 || width == 6 || width == 8),
                    "invalid DM1 topology");
        int count = 0;
        C10_CUDA_CHECK(cudaGetDeviceCount(&count));
        TORCH_CHECK(first <= count - tp, "not enough visible GPUs for DM1");
        std::vector<int> devices;
        for (int i = 0; i < tp; ++i) {
            validate_device(first + i, target);
            devices.push_back(first + i);
            workers.push_back({c10::cuda::getStreamFromPool(false, first + i), nullptr, {}});
        }
        Weights weights(fd);
        comms.resize(tp);
        default_cot = width > 0;
        mixed = mixed_modes;
        const std::string gpu(target);
        const auto policy = draft_policy(gpu, tp);
        TORCH_CHECK(!width || width == max_width(policy),
                    "DM1 speculative width does not match the device and TP");
        if (mixed && !width)
            width = max_width(policy);
        const bool packet = !(gpu == "nvidia/rtx4090" && tp == 2);
        histories[default_cot].configure(target, tp, default_cot);
        if (mixed)
            histories[!default_cot].configure(target, tp, !default_cot);
        if (tp > 1) {
            gate = std::make_unique<RankGate>(tp);
            check(ncclCommInitAll(comms.data(), tp, devices.data()));
            exchange = std::make_unique<Exchange>(devices, width, gpu == "nvidia/h100");
        }
        // LibTorch settings are process-wide, including across replicas.
        static std::once_flag configure;
        std::call_once(configure, [] {
            at::globalContext().setAllowTF32CuBLAS(false);
            at::globalContext().setAllowTF32CuDNN(false);
            // Match the checkpoint backend policy for vision and VLM attention on Hopper.
            at::globalContext().setSDPUseCuDNN(false);
        });
        parallel([&](int i) {
            Rank rank{i, tp, workers[i].stream.device(), comms[i]};
            rank.gate = gate.get();
            if (exchange)
                exchange->bind(rank, workers[i].rounds);
            workers[i].model =
                std::make_unique<Policy>(weights, rank, width, policy, packet, mixed);
        });
    }

    bool run(const Dm1Input& in, Dm1Output& out, bool cot, uint64_t action_mask,
             const Dm1View* views, int32_t view_count) {
        // A failed rank can leave pending work and different epochs on its peer.
        // The enclosing Rust session serializes calls to this group.
        TORCH_CHECK(!failed, "DM1 rank failed, reload the bundle");
        TORCH_CHECK((mixed || cot == default_cot) && action_mask && view_count >= 0 &&
                        view_count <= kMaxFleetViews,
                    "Invalid DM1 request mode");
        TORCH_CHECK(in.draft_count >= 0 && in.draft_count <= 2560 &&
                        (in.draft_count == 0 || in.draft),
                    "invalid draft length");
        TORCH_CHECK(in.length > 0 && in.length <= kCapacity && in.image_count > 0 &&
                        in.image_count <= in.length && in.video_count >= 0 &&
                        in.video_count <= in.length && in.visible > 0 && in.visible <= in.length &&
                        (!cot || in.visible == in.length) && in.suffix_pos >= 0 &&
                        in.suffix_pos <= in.length,
                    "invalid DM1 prompt geometry");
        TORCH_CHECK(in.ids && in.positions && in.images && (!in.video_count || in.videos),
                    "missing DM1 input buffer");
        TORCH_CHECK(view_count || (in.current && in.frames >= 0 && in.frames <= 16 &&
                                   in.image_count == 900 && (!in.frames || in.history)),
                    "invalid DM1 fixed RGB input");
        for (int64_t i = 0; i < in.length; ++i)
            TORCH_CHECK(in.ids[i] >= 0 && in.ids[i] < 248320, "invalid DM1 prompt token");
        for (int64_t i = 0; i < in.draft_count; ++i)
            TORCH_CHECK(in.draft[i] < 248320, "invalid DM1 draft token");
        std::array<bool, kCapacity> used{};
        auto validate_rows = [&](const int64_t* rows, int64_t count) {
            for (int64_t i = 0; i < count; ++i) {
                const auto r = rows[i];
                TORCH_CHECK(r >= 0 && r < in.length && !used[r], "invalid DM1 visual index");
                used[r] = true;
            }
        };
        validate_rows(in.images, in.image_count);
        validate_rows(in.videos, in.video_count);
        c10::InferenceMode mode;
        auto& history = histories[cot];
        VisionBatch batch;
        if (view_count)
            batch = resize_views(views, view_count, in.image_count, in.video_count);
        else
            history.prepare(in.history, in.frames);
        auto noise = at::randn({1, 50, 64}, at::detail::createCPUGenerator(in.seed), at::kFloat);
        std::memcpy(out.noise, noise.data_ptr<float>(), sizeof(out.noise));
        parallel([&](size_t i) {
            Dm1Output other;
            workers[i].model->run(in, noise, i == 0 ? out : other, cot, action_mask, history,
                                  batch);
        });
        if (!view_count)
            history.commit();
        return !cot || (out.count > 0 && out.tokens[out.count - 1] == kStop);
    }
};

template <class F> int guarded(char* error, size_t capacity, F fn) noexcept {
    try {
        fn();
        return 0;
    } catch (const std::exception& e) {
        if (error && capacity)
            std::snprintf(error, capacity, "%s", e.what());
    } catch (...) {
        if (error && capacity)
            std::snprintf(error, capacity, "unknown DM1 inference failure");
    }
    return -1;
}
} // namespace
} // namespace dm1

namespace {

void* create(int fd, const char* target, int first, int tp, int width, bool mixed, char* error,
             size_t capacity) {
    std::unique_ptr<dm1::Group> group;
    if (dm1::guarded(error, capacity, [&] {
            group = std::make_unique<dm1::Group>();
            group->init(fd, target, first, tp, width, mixed);
        }))
        return nullptr;
    return group.release();
}

template <class F> int infer(void* model, Dm1Output* out, char* error, size_t capacity, F fn) {
    bool complete = false;
    if (dm1::guarded(error, capacity, [&] {
            TORCH_CHECK(model && out, "missing DM1 inference argument");
            complete = fn(*static_cast<dm1::Group*>(model));
        }))
        return -1;
    if (!complete) {
        if (error && capacity)
            std::snprintf(error, capacity, "DM1 CoT reached its token limit before im_end");
        return 1;
    }
    return 0;
}

} // namespace

extern "C" uint32_t dexinf_dm1_abi_version_v1(void) {
    return 1;
}

extern "C" void* dexinf_dm1_create_v1(int fd, const char* target, int first, int tp, int width,
                                      char* error, size_t capacity) {
    return create(fd, target, first, tp, width, false, error, capacity);
}

extern "C" int dexinf_dm1_infer_v1(void* model, const Dm1Input* in, Dm1Output* out, char* error,
                                   size_t capacity) {
    return infer(model, out, error, capacity, [&](dm1::Group& group) {
        TORCH_CHECK(in, "missing DM1 inference input");
        return group.run(*in, *out, group.default_cot, dm1::kLegacyMask, nullptr, 0);
    });
}

extern "C" uint32_t dexinf_dm1_abi_version_v2(void) {
    return 2;
}

extern "C" void* dexinf_dm1_create_v2(int fd, const char* target, int first, int tp, int width,
                                      char* error, size_t capacity) {
    return create(fd, target, first, tp, width, true, error, capacity);
}

extern "C" int dexinf_dm1_infer_v2(void* model, const Dm1InputV2* in, Dm1Output* out, char* error,
                                   size_t capacity) {
    return infer(model, out, error, capacity, [&](dm1::Group& group) {
        TORCH_CHECK(in && group.mixed && (in->cot == 0 || in->cot == 1), "invalid DM1 v2 input");
        return group.run(in->base, *out, in->cot, in->action_mask, in->views, in->view_count);
    });
}

extern "C" void dexinf_dm1_destroy_v1(void* model) {
    delete static_cast<dm1::Group*>(model);
}
