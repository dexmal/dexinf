// Same-process LibTorch execution of the saved PI0.5 vision tower/projector.
// No Python interpreter or upstream model source is loaded by this library.
#include "vision_libtorch.h"

#include <ATen/Context.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/InferenceMode.h>
#include <torch/script.h>

#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
thread_local char error[4096] = {};
constexpr size_t kImageElements = 3 * 224 * 224;
constexpr size_t kOutputElements = 256 * 2048;

struct Vision {
    c10::Device device;
    std::thread::id owner;
    torch::jit::Module module;

    Vision(const char* path, int index)
        : device(c10::kCUDA, index), owner(std::this_thread::get_id()),
          module(torch::jit::load(path, device)) {
        module.eval();
        // Match the frozen Python candidate's numerical backend choices.
        at::globalContext().setAllowTF32CuBLAS(false);
        at::globalContext().setAllowTF32CuDNN(false);
    }

    void check_owner() const {
        if (owner != std::this_thread::get_id())
            throw std::runtime_error("PI0.5 vision handle used from a different thread");
    }
};

template <typename F> int checked(F&& function) noexcept {
    try {
        error[0] = '\0';
        function();
        return 0;
    } catch (const std::exception& exception) {
        std::snprintf(error, sizeof(error), "%s", exception.what());
    } catch (...) {
        std::snprintf(error, sizeof(error), "%s", "Unknown PI0.5 LibTorch exception");
    }
    return -1;
}
} // namespace

extern "C" const char* pi05_vision_last_error(void) {
    return error;
}

extern "C" int pi05_vision_create(const char* artifact, int device, void** handle) {
    if (handle)
        *handle = nullptr;
    return checked([&] {
        if (!artifact || !*artifact || !handle || device < 0 || device > 127)
            throw std::invalid_argument("Invalid PI0.5 vision creation arguments");
        c10::InferenceMode inference;
        c10::DeviceGuard guard(c10::Device(c10::kCUDA, device));
        *handle = new Vision(artifact, device);
    });
}

extern "C" int pi05_vision_forward(void* handle, const float* image, size_t image_elements,
                                   uint16_t* output, size_t output_elements) {
    return checked([&] {
        if (!handle || !image || !output || image_elements != kImageElements ||
            output_elements != kOutputElements)
            throw std::invalid_argument("PI0.5 vision buffer geometry differs");
        auto& vision = *static_cast<Vision*>(handle);
        vision.check_owner();
        c10::InferenceMode inference;
        c10::DeviceGuard guard(vision.device);
        auto input = torch::from_blob(const_cast<float*>(image), {1, 3, 224, 224},
                                      torch::TensorOptions().dtype(torch::kFloat32))
                         .to(vision.device)
                         .contiguous(torch::MemoryFormat::ChannelsLast);
        if (input.strides() != c10::IntArrayRef({150528, 1, 672, 3}))
            throw std::runtime_error("PI0.5 vision channels-last stride differs");
        auto value = vision.module.forward({input}).toTensor();
        if (value.sizes() != c10::IntArrayRef({1, 256, 2048}) ||
            value.scalar_type() != torch::kBFloat16 || value.device() != vision.device)
            throw std::runtime_error("PI0.5 vision output geometry/device differs");
        auto host = value.contiguous().to(torch::kCPU);
        std::memcpy(output, host.const_data_ptr(), kOutputElements * sizeof(uint16_t));
    });
}

extern "C" int pi05_vision_destroy(void* handle) {
    return checked([&] {
        if (!handle)
            return;
        auto* vision = static_cast<Vision*>(handle);
        vision->check_owner();
        c10::DeviceGuard guard(vision->device);
        delete vision;
    });
}
