// Pi05-specific QK and AV tiles, compiled ahead of time for Thor SM110.
// No Triton/Python import is needed at inference time.
#pragma once
#include <cuda.h>
#include <stdexcept>
#include "pi05_attention_aot.cuh"

namespace pi05_expert_attention {
inline void Check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(message ? message : "Pi05 attention driver failure");
    }
}
struct Program {
    CUmodule module = nullptr;
    CUfunction function = nullptr;
    int shared = 0, gx = 0, gy = 0, threads = 0;
    ~Program() {
        if (module)
            cuModuleUnload(module);
    }
    void Load(const void* image, const char* name, int smem, int x, int y, int block_threads) {
        Check(cuModuleLoadData(&module, image));
        Check(cuModuleGetFunction(&function, module, name));
        shared = smem;
        gx = x;
        gy = y;
        threads = block_threads;
        if (smem > 49152)
            Check(cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                     smem));
    }
    void Run(void** args, cudaStream_t stream) {
        Check(cuLaunchKernel(function, gx, gy, 1, threads, 1, 1, shared,
                             reinterpret_cast<CUstream>(stream), args, nullptr));
    }
};
struct Programs {
    Program qk, av, quant;
    Programs() {
        using namespace pi05_attention_aot;
        qk.Load(qk_cubin, qk_name, qk_shared, qk_grid_x, qk_grid_y, qk_threads);
        av.Load(av_cubin, av_name, av_shared, av_grid_x, av_grid_y, av_threads);
        quant.Load(av_int8_cubin, av_int8_name, av_int8_shared, av_int8_grid_x, av_int8_grid_y,
                   av_int8_threads);
    }
    void QK(const void* query, const void* prefix, const void* suffix, void* logits,
            cudaStream_t stream) {
        void* scratch = nullptr;
        void* args[] = {&query, &prefix, &suffix, &logits, &scratch, &scratch};
        qk.Run(args, stream);
    }
    void AV(const void* probs, const void* prefix, const void* suffix, void* output, void* scales,
            cudaStream_t stream) {
        void* scratch = nullptr;
        void* args[] = {&probs, &prefix, &suffix, &output, &scales, &scratch, &scratch};
        (scales ? quant : av).Run(args, stream);
    }
};
} // namespace pi05_expert_attention
