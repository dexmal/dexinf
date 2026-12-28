#include "vlm.h"

#include <c10/core/InferenceMode.h>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>

using namespace dm1;

namespace {
void check_projections(at::Device device) {
    using namespace dm1::vlm_cuda;
    static_assert(w8_mode(90, 1) == W8Mode::HopperSingle);
    static_assert(w8_mode(90, 8) == W8Mode::HopperEight);
    static_assert(w8_mode(120, 1) == W8Mode::BlackwellSingle);
    static_assert(w8_mode(90, 4) == W8Mode::Standard);
    static_assert(w8_mode(89, 1) == W8Mode::Standard);
    // Exercise the specialized weight layouts even on a single Ada test GPU.
    const auto opts = at::TensorOptions().device(device);
    at::manual_seed(45);
    for (const int k : {2560, 4096, 9216, 512, 1152}) {
        const int n = k == 4096 ? 2560 : 48;
        const auto input = at::randn({8, k}, opts.dtype(at::kBFloat16));
        const auto q = at::randint(-127, 128, {n, k}, opts.dtype(at::kChar));
        const auto scale = at::rand({n}, opts.dtype(at::kFloat)) / 2048;
        for (int width : {1, 2, 3, 4, 6, 8}) {
            const auto x = input.narrow(0, 0, width);
            const auto expected = gemv(x, q, scale, false, W8Mode::Standard);
            for (const auto mode :
                 {W8Mode::HopperSingle, W8Mode::BlackwellSingle, W8Mode::HopperEight}) {
                TORCH_CHECK(gemv(x, q, scale, false, mode).equal(expected),
                            "W8 mismatch at M=", width, " K=", k);
            }
            if (k == 2560) {
                const auto packed = pack_gate_up(q);
                const auto actual = gemv(x, packed, scale, true, W8Mode::HopperSingle);
                TORCH_CHECK(actual.equal(gemv(x, q, scale, true, W8Mode::Standard)),
                            "packed gate/up mismatch at M=", width);
            }
        }
    }
}

void reject_short_norm() {
    // A valid F32 safetensors record whose 4-byte payload matches its shape.
    // Loading the record succeeds. The VLM must reject it before any GPU work.
    const std::string key = "model.vlm.model.language_model.layers.0.input_layernorm.weight";
    std::string header = "{\"" + key + R"(":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
    header.resize((header.size() + 7) / 8 * 8, ' ');
    const uint64_t length = header.size();
    const float value = 1.0f;
    auto close_file = [](FILE* f) { std::fclose(f); };
    std::unique_ptr<FILE, decltype(close_file)> file(std::tmpfile(), close_file);
    TORCH_CHECK(file && std::fwrite(&length, sizeof(length), 1, file.get()) == 1 &&
                    std::fwrite(header.data(), length, 1, file.get()) == 1 &&
                    std::fwrite(&value, sizeof(value), 1, file.get()) == 1 &&
                    std::fflush(file.get()) == 0,
                "Cannot create test checkpoint");
    Weights malformed(fileno(file.get()));
    TORCH_CHECK(malformed.get(key).numel() == 1, "Malformed fixture");
    try {
        Vlm::validate_weights(malformed);
    } catch (const c10::Error& e) {
        TORCH_CHECK(std::string(e.what()).find(key) != std::string::npos, "Missing tensor key");
        return;
    }
    TORCH_CHECK(false, "VLM accepted a short input norm");
}
} // namespace

// With the same inputs, accepting a prefix of a proposed block must leave
// exactly the same KV and next-token predictions as consuming it serially.
int main(int argc, char** argv) {
    const bool check_only = argc == 3 && std::string(argv[2]) == "--weights-only";
    TORCH_CHECK(argc == 2 || check_only, "expected path to DM1 model.safetensors [--weights-only]");
    c10::InferenceMode inference;
    const int fd = open(argv[1], O_RDONLY);
    TORCH_CHECK(fd >= 0, "cannot open DM1 checkpoint");
    Weights weights(fd);
    close(fd);
    reject_short_norm();
    if (check_only) {
        Vlm::validate_weights(weights);
        return 0;
    }
    const Rank rank{0, 1, at::Device(at::kCUDA, 0)};
    check_projections(rank.device);
    const auto opts = at::TensorOptions().device(rank.device).dtype(at::kLong);
    constexpr int prompt = 2490;
    const auto ids = at::arange(prompt, opts);
    const auto positions = ids.repeat({3, 1});
    const auto tokens = at::arange(173, 183, opts);
    const auto slot = [&](int i) { return at::full({1}, prompt + i, opts); };
    const auto rope = [&](int i) { return at::full({1}, 1335 + i, opts); };
    for (int maximum : {4, 6, 8}) {
        for (int width : {2, 3, 4, 6, 8}) {
            if (width > maximum || (maximum != 8 && width != maximum))
                continue;
            const auto continuation = at::arange(611, 613, opts);
            const auto prefill = [&](Vlm& vlm) { vlm.prefill(ids, positions, {}, {}, {}, {}); };
            const auto step = [&](Vlm& vlm, const Tensor& token, int i) {
                return vlm.step(token, slot(i), rope(i));
            };
            const auto cache = [&](const Vlm& vlm, int count) {
                std::vector<Tensor> slices;
                for (const auto* layers : {&vlm.kv().k, &vlm.kv().v})
                    for (const auto& layer : *layers)
                        slices.push_back(layer.narrow(2, prompt, count));
                return at::cat(slices);
            };

            // Release the serial model before allocating the speculative one.
            std::vector<Tensor> expected, reference;
            {
                Vlm serial(weights, rank, maximum);
                for (int keep = 1; keep <= width; ++keep) {
                    prefill(serial);
                    std::vector<Tensor> result;
                    for (int i = 0; i < keep; ++i)
                        result.push_back(step(serial, tokens.narrow(0, i, 1), i));
                    for (int i = 0; i < 2; ++i)
                        result.push_back(step(serial, continuation.narrow(0, i, 1), keep + i));
                    expected.push_back(at::cat(result));
                    reference.push_back(cache(serial, keep + 2));
                }
            }
            Vlm vlm(weights, rank, maximum);
            for (int keep = 1; keep <= width; ++keep) {
                prefill(vlm);
                const auto poison = [&](int from) {
                    for (const auto* layers : {&vlm.kv().k, &vlm.kv().v})
                        for (const auto& layer : *layers)
                            layer.narrow(2, prompt + from, width + 2 - from).fill_(123.0);
                };
                poison(0);
                auto block = vlm.verify(tokens.narrow(0, 0, width), slot(0), rope(0));
                if (width == 4 || width == 8) {
                    vlm.accept(keep, width);
                } else {
                    // Force an accepted prefix without requiring any particular
                    // model prediction. The final accepted reply remains real.
                    auto packet = at::empty({width + 1}, opts);
                    packet.narrow(0, 0, width).copy_(tokens.narrow(0, 0, width));
                    auto predicted = block.clone();
                    if (keep > 1)
                        predicted.narrow(0, 0, keep - 1).copy_(tokens.narrow(0, 1, keep - 1));
                    packet[width].fill_(width);
                    if (keep < width) {
                        if (width == 2) {
                            packet[0].fill_(248046); // stop, even if successor matches
                            packet[1].copy_(predicted[0]);
                        } else if (width == 3) {
                            packet[width].fill_(keep); // padded proposal
                            packet[keep].copy_(predicted[keep - 1]);
                        } else {
                            packet[keep].copy_((predicted[keep - 1] + 1).remainder(248320));
                        }
                    }
                    auto token = at::empty({1}, opts);
                    auto reply = at::empty({2}, opts);
                    auto position = slot(0);
                    auto mrope = rope(0);
                    vlm.commit(packet, predicted, token, position, mrope, reply);
                    TORCH_CHECK(reply[0].item<int64_t>() == keep &&
                                    reply[1].equal(block[keep - 1]) &&
                                    token.equal(block.narrow(0, keep - 1, 1)) &&
                                    position.equal(slot(keep)) && mrope.equal(rope(keep)),
                                "wrong packet commit for ", keep, " of ", width);
                }
                poison(keep);
                auto result = at::cat({block.narrow(0, 0, keep),
                                       step(vlm, continuation.narrow(0, 0, 1), keep),
                                       step(vlm, continuation.narrow(0, 1, 1), keep + 1)});
                TORCH_CHECK(result.equal(expected[keep - 1]), "wrong token after accepting ", keep,
                            " of ", width);
                TORCH_CHECK(cache(vlm, keep + 2).equal(reference[keep - 1]),
                            "wrong KV after accepting ", keep, " of ", width);
            }
        }
    }
}
