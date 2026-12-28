#include "common.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cstring>
#include <type_traits>
#include <nccl.h>

namespace dm1 {
namespace {
using Bf16 = __nv_bfloat16;
constexpr int kGroup = 16;
constexpr int kThreads = 128;

// Communication rounds the scale to BF16 *before* quantizing the 16 values.
struct Packet {
    int8_t values[kGroup];
    Bf16 scale;
};
static_assert(sizeof(Packet) == 18);

__device__ Packet quantize(const float* x) {
    float peak = 1.e-12f;
#pragma unroll
    for (int i = 0; i < kGroup; i++)
        peak = fmaxf(peak, fabsf(x[i]));
    Packet result;
    result.scale = __float2bfloat16_rn(peak * (1.f / 127.f));
    float inv = __frcp_rn(__bfloat162float(result.scale));
#pragma unroll
    for (int i = 0; i < kGroup; i++)
        result.values[i] = max(-127, min(127, __float2int_rn(x[i] * inv)));
    return result;
}

__device__ void read_group(const Bf16* input, float* x) {
#pragma unroll
    for (int i = 0; i < kGroup; i++)
        x[i] = __bfloat162float(input[i]);
}

__device__ void add_group(float* x, const Packet& packet) {
#pragma unroll
    for (int i = 0; i < kGroup; i++)
        x[i] += float(packet.values[i]) * __bfloat162float(packet.scale);
}

struct Stripe {
    uint4 data[32];
    Bf16 scales[32];
};
static_assert(sizeof(Stripe) == 32 * sizeof(Packet));

__device__ void publish(Stripe* base, int i, const Packet& p) {
    auto& s = base[i / 32];
    uint4 q;
    memcpy(&q, p.values, sizeof(q));
    s.data[i % 32] = q;
    s.scales[i % 32] = p.scale;
}

__device__ Packet receive(const Stripe* base, int i) {
    const auto& s = base[i / 32];
    Packet p;
    const uint4 q = s.data[i % 32];
    memcpy(p.values, &q, sizeof(q));
    p.scale = s.scales[i % 32];
    return p;
}

// Each block owns a fixed range in both slots, independent of the tensor
// size. A rank can enter the next epoch before the last peer has read the
// current one, but cannot reuse a slot until every peer has advanced.
constexpr int kStripes = 96;
constexpr int kMaxGroups = (16 << 20) / (sizeof(Bf16) * kGroup);
constexpr int kExpertGroups = (512 << 10) / (sizeof(Bf16) * kGroup);
constexpr int kFlags = 3 * 8 * 128;
constexpr int kThreadsPerStripe = 256;

template <int Size> struct Layout {
    static constexpr int groups = ((kMaxGroups / Size + kStripes - 1) / kStripes + 31) & ~31;
    // Per destination one packet from each remote rank, then the reduced
    // packet. The one-shot expert uses the final Size regions.
    static constexpr int extent = groups / 32;
    static constexpr int packets = (Size + 1) * Size * extent;
    static constexpr size_t bytes = kFlags + Rank::kSlots * packets * sizeof(Stripe);
    static_assert(groups * kStripes >= kExpertGroups);
};

template <int Size>
__device__ void wait_peer(unsigned char* buffer, int rank, int stage, unsigned epoch) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    __syncthreads();
    auto flags = buffer + stage * 8 * 128;
    if (threadIdx.x == 0) {
        asm volatile("st.release.sys.global.u32 [%0], %1;"
                     :
                     : "l"(flags + rank * 128), "r"(epoch)
                     : "memory");
    }
    if (threadIdx.x < Size && threadIdx.x != rank) {
        unsigned ready;
        const auto start = clock64();
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(ready)
                         : "l"(flags + threadIdx.x * 128)
                         : "memory");
            if (clock64() - start > Rank::kPeerTimeoutCycles)
                __trap();
        } while (int(ready - epoch) < 0);
    }
    __syncthreads();
}

__device__ void write_group(Bf16* output, const float* x) {
#pragma unroll
    for (int j = 0; j < kGroup; ++j)
        output[j] = __float2bfloat16_rn(x[j]);
}

template <int Size, bool Expert>
__global__ void mapped_reduce(Bf16* values, int count, int part, int rank, Rank::Views views,
                              unsigned* steps) {
    using L = Layout<Size>;
    const int b = blockIdx.x;
    auto* buffer = views.base[b % views.tiles] + (b / views.tiles) * L::bytes;
    const int index = b + (Expert ? kStripes : 0);
    const unsigned epoch = steps[index] + 1;
    auto* slot = reinterpret_cast<Stripe*>(buffer + kFlags) + (epoch % Rank::kSlots) * L::packets;
    // The two primitives share a layout. Use disjoint regions for the expert
    // and prefill to protect a final outstanding read from the previous call.
    if constexpr (Expert)
        slot += Size * Size * L::extent;
    const int span = ((part + kStripes - 1) / kStripes + 31) & ~31;
    const int begin = b * span;
    for (int dest = 0; dest < (Expert ? 1 : Size); ++dest) {
        if (!Expert && dest == rank)
            continue;
        const int offset = dest * part + begin;
        const int limit = min(span, min(part - begin, count - offset));
        for (int i = threadIdx.x; i < limit; i += blockDim.x) {
            float x[kGroup];
            read_group(values + (offset + i) * kGroup, x);
            publish(slot + (dest * Size + rank) * L::extent, i, quantize(x));
        }
    }
    wait_peer<Size>(buffer, rank, Expert ? 2 : 0, epoch);
    const int owner = Expert ? 0 : rank;
    const int offset = owner * part + begin;
    const int limit = min(span, min(part - begin, count - offset));
    auto* mine = slot + owner * Size * L::extent;
    for (int i = threadIdx.x; i < limit; i += blockDim.x) {
        float x[kGroup] = {};
        if constexpr (!Expert)
            read_group(values + (offset + i) * kGroup, x);
#pragma unroll
        for (int p = 0; p < Size; ++p)
            if (Expert || p != rank)
                add_group(x, receive(mine + p * L::extent, i));
        if constexpr (!Expert) {
            auto result = quantize(x);
            publish(mine + rank * L::extent, i, result);
#pragma unroll
            for (int j = 0; j < kGroup; ++j)
                x[j] = 0;
            add_group(x, result);
        }
        write_group(values + (offset + i) * kGroup, x);
    }
    if constexpr (!Expert) {
        wait_peer<Size>(buffer, rank, 1, epoch);
        for (int p = 0; p < Size; ++p) {
            if (p == rank)
                continue;
            const int src = p * part + begin;
            const int n = min(span, min(part - begin, count - src));
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                float x[kGroup] = {};
                add_group(x, receive(slot + p * (Size + 1) * L::extent, i));
                write_group(values + (src + i) * kGroup, x);
            }
        }
    }
    if (threadIdx.x == 0)
        steps[index] = epoch;
}
__global__ void pack(const Bf16* src, Packet* out, int count, int padded) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= padded)
        return;
    float x[kGroup] = {};
    if (idx < count)
        read_group(src + idx * kGroup, x);
    out[idx] = quantize(x);
}

// The rank that owns a shard accumulates its own BF16 values unquantized,
// adds quantized peers in rank order, then quantizes the sum once more.
__global__ void combine(const Bf16* src, const Packet* peers, Packet* reduced, int rank, int size,
                        int count, int part) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= part)
        return;
    int idx = rank * part + i;
    float x[kGroup] = {};
    if (idx < count)
        read_group(src + idx * kGroup, x);
    for (int p = 0; p < size; p++)
        if (p != rank)
            add_group(x, peers[p * part + i]);
    reduced[i] = quantize(x);
}

__global__ void unpack(const Packet* data, Bf16* out, int count, int sources) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    float x[kGroup] = {};
    for (int p = 0; p < sources; p++)
        add_group(x, data[p * count + idx]);
#pragma unroll
    for (int i = 0; i < kGroup; i++)
        out[idx * kGroup + i] = __float2bfloat16_rn(x[i]);
}

void check(ncclResult_t status) {
    TORCH_CHECK(status == ncclSuccess, "DM1 NCCL collective failed: ", ncclGetErrorString(status));
}
int blocks(int n) {
    return (n + kThreads - 1) / kThreads;
}
// The BF16 pair and its sequence number are one aligned word. Polling
// consumes exactly that sequence, including the unsigned wrap to zero.
__device__ uint64_t read_pair(const uint64_t* src) {
    uint64_t word;
    asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(word) : "l"(src) : "memory");
    return word;
}

__device__ float warp_sum(float x) {
#pragma unroll
    for (int d = 16; d; d /= 2)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

template <int Size>
__global__ void exchange_norm(float2* input, const float2* weight, __nv_bfloat162* output,
                              const uint32_t* delta, int rank, uint64_t* inbox, uint64_t* cast,
                              unsigned* epochs) {
    constexpr int threads = Rank::kPairs / 2;
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const unsigned epoch = epochs[row] + 1;
    const int start = (row * Rank::kSlots + epoch % Rank::kSlots) * Size * Rank::kPairs;
    auto* src = inbox + start;
    auto* dst = (cast ? cast : inbox) + start + rank * Rank::kPairs;
    uint64_t words[Size][2];
    float2 x[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int lane = t + j * threads;
        const auto word = (uint64_t(epoch) << 32) | delta[row * Rank::kPairs + lane];
        words[rank][j] = word;
#if __CUDA_ARCH__ >= 900
        if (cast) {
            asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;"
                         :
                         : "l"(dst + lane), "l"(word)
                         : "memory");
        } else
#endif
            asm volatile("st.relaxed.sys.global.b64 [%0], %1;"
                         :
                         : "l"(dst + lane), "l"(word)
                         : "memory");
    }
#if __CUDA_ARCH__ >= 900
    if (cast)
        asm volatile("fence.proxy.alias;" ::: "memory");
#endif
#pragma unroll
    for (int p = 0; p < Size; ++p) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (p != rank)
                words[p][j] = read_pair(src + p * Rank::kPairs + t + j * threads);
    }
    float sq = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int lane = t + j * threads;
        float2 sum = {};
#pragma unroll
        for (int p = 0; p < Size; ++p) {
            auto word = words[p][j];
            const auto begin = clock64();
            while (unsigned(word >> 32) != epoch) {
                word = read_pair(src + p * Rank::kPairs + lane);
                if (clock64() - begin > Rank::kPeerTimeoutCycles)
                    __trap();
            }
            __nv_bfloat162 pair;
            const auto bits = unsigned(word);
            memcpy(&pair, &bits, sizeof(pair));
            auto d = __bfloat1622float2(pair);
            sum.x += d.x;
            sum.y += d.y;
        }
        // Round once after rank-ordered accumulation, before the FP32 residual.
        const auto d = __bfloat1622float2(__float22bfloat162_rn(sum));
        const int i = row * Rank::kPairs + lane;
        x[j] = input[i];
        x[j].x += d.x;
        x[j].y += d.y;
        input[i] = x[j];
        sq += __fmaf_rn(x[j].x, x[j].x, __fmul_rn(x[j].y, x[j].y));
    }
    __shared__ float sums[threads / 32];
    sq = warp_sum(sq);
    if (t % 32 == 0)
        sums[t / 32] = sq;
    __syncthreads();
    if (!t)
        epochs[row] = epoch;
    auto inv = rsqrtf(warp_sum(t % 32 < threads / 32 ? sums[t % 32] : 0.f) / 2560.f + 1e-6f);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int lane = t + j * threads;
        auto w = weight[lane];
        output[row * Rank::kPairs + lane] =
            __floats2bfloat162_rn(x[j].x * inv * w.x, x[j].y * inv * w.y);
    }
}

template <class F> void dispatch(int ranks, F fn) {
    if (ranks == 2)
        fn(std::integral_constant<int, 2>{});
    else if (ranks == 4)
        fn(std::integral_constant<int, 4>{});
    else {
        TORCH_CHECK(ranks == 8, "Unsupported DM1 exchange size");
        fn(std::integral_constant<int, 8>{});
    }
}

void driver(CUresult status) {
    if (status == CUDA_SUCCESS)
        return;
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    TORCH_CHECK(false, "DM1 peer mapping failed: ", message ? message : "CUDA driver error");
}

CUmemAllocationProp properties(int device) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    return prop;
}

struct Mapping {
    CUmemGenericAllocationHandle handle{};
    CUdeviceptr ptr{};
    size_t bytes = 0;
    bool mapped = false;

    Mapping() = default;
    Mapping(const Mapping&) = delete;
    ~Mapping() {
        unmap();
        if (handle)
            cuMemRelease(handle);
    }

    void unmap() {
        if (mapped)
            cuMemUnmap(ptr, bytes);
        if (ptr)
            cuMemAddressFree(ptr, bytes);
        mapped = false;
        ptr = 0;
    }

    void map(const std::vector<int>& devices) {
        driver(cuMemAddressReserve(&ptr, bytes, 0, 0, 0));
        driver(cuMemMap(ptr, bytes, 0, handle, 0));
        mapped = true;
        std::vector<CUmemAccessDesc> access(devices.size());
        for (size_t i = 0; i < devices.size(); ++i) {
            access[i].location = properties(devices[i]).location;
            access[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        driver(cuMemSetAccess(ptr, bytes, access.data(), access.size()));
    }

    void allocate(int owner, size_t required, const std::vector<int>& access) {
        c10::cuda::CUDAGuard guard(owner);
        auto prop = properties(owner);
        size_t granularity;
        driver(
            cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        bytes = ((required + granularity - 1) / granularity) * granularity;
        driver(cuMemCreate(&handle, bytes, &prop, 0));
        map(access);
        driver(cuMemsetD8(ptr, 0, bytes));
        driver(cuStreamSynchronize(nullptr));
    }
};
} // namespace

struct Exchange::Impl {
    int rows = 0;
    size_t offset = 0;
    std::vector<int> devices;
    Rank::Views views;
    std::unique_ptr<void, decltype(&cudaFreeHost)> host{nullptr, &cudaFreeHost};
    Mapping tiles[8], inbox[8], team;
    int bound = 0;

    ~Impl() {
        team.unmap();
        for (int i = 0; i < bound; ++i)
            cuMulticastUnbind(team.handle, devices[i], 0, team.bytes);
    }

    void multicast(size_t bytes) {
        CUmulticastObjectProp prop{};
        prop.numDevices = devices.size();
        prop.size = bytes;
        size_t granularity;
        driver(cuMulticastGetGranularity(&granularity, &prop, CU_MULTICAST_GRANULARITY_MINIMUM));
        prop.size = team.bytes = ((bytes + granularity - 1) / granularity) * granularity;
        driver(cuMulticastCreate(&team.handle, &prop));
        // Finish adding every device before any bind or map. The CUDA driver
        // waits for the whole team in those calls.
        for (auto device : devices)
            driver(cuMulticastAddDevice(team.handle, device));
        for (auto device : devices) {
            auto& local = inbox[bound];
            local.allocate(device, team.bytes, {device});
            driver(cuMulticastBindMem(team.handle, 0, local.handle, 0, team.bytes, 0));
            ++bound;
        }
        team.map(devices);
    }
};

Exchange::Exchange(const std::vector<int>& devices, int rows, bool hopper)
    : impl_(std::make_unique<Impl>()) {
    auto& state = *impl_;
    TORCH_CHECK(rows >= 0 && rows <= 24, "Invalid DM1 decode capacity");
    state.rows = rows;
    state.devices = devices;
    const int ranks = devices.size();
    auto& views = state.views;
    views.tiles = hopper && ranks > 2 ? ranks : 1;
    dispatch(ranks, [&](auto size) {
        state.offset = kStripes / views.tiles * Layout<decltype(size)::value>::bytes;
    });
    const bool multicast = hopper && ranks == 8 && rows;
    const size_t decode = rows * Rank::kSlots * ranks * Rank::kPairs * sizeof(uint64_t);
    const size_t bytes = state.offset + (multicast ? 0 : decode);
    c10::cuda::CUDAGuard guard(devices.front());
    if (!hopper) {
        void* buffer = nullptr;
        C10_CUDA_CHECK(cudaHostAlloc(&buffer, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        state.host.reset(buffer);
        std::memset(buffer, 0, bytes);
        return;
    }
    // A guard may leave an already selected ordinal unchanged. Initialize
    // each primary context before passing device addresses to the driver.
    for (int device : devices) {
        c10::cuda::CUDAGuard device_guard(device);
        C10_CUDA_CHECK(cudaFree(nullptr));
    }
    for (int device : devices) {
        for (int peer : devices) {
            if (peer == device)
                continue;
            int capable;
            C10_CUDA_CHECK(cudaDeviceCanAccessPeer(&capable, device, peer));
            TORCH_CHECK(capable, "DM1 H100 requires peer access from ", device, " to ", peer);
        }
        if (multicast) {
            int supported;
            driver(
                cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, device));
            TORCH_CHECK(supported, "DM1 H100 TP8 decode requires multicast support");
        }
    }
    for (int i = 0; i < views.tiles; ++i) {
        auto& tile = state.tiles[i];
        tile.allocate(devices[i], bytes, devices);
        views.base[i] = reinterpret_cast<unsigned char*>(tile.ptr);
    }
    if (multicast)
        state.multicast(decode);
}

Exchange::~Exchange() = default;

void Exchange::bind(Rank& rank, Tensor& rounds) const {
    auto& state = *impl_;
    TORCH_CHECK(rank.index >= 0 && rank.index < rank.size &&
                    rank.size == int(state.devices.size()) &&
                    rank.device == at::Device(at::kCUDA, state.devices[rank.index]),
                "DM1 exchange rank mismatch");
    c10::cuda::CUDAGuard guard(rank.device);
    rank.transport = state.views;
    if (state.host) {
        void* alias = nullptr;
        C10_CUDA_CHECK(cudaHostGetDevicePointer(&alias, state.host.get(), 0));
        rank.transport.base[0] = static_cast<unsigned char*>(alias);
    }
    rounds = at::zeros({2 * kStripes}, at::TensorOptions().device(rank.device).dtype(at::kInt));
    rank.rounds = reinterpret_cast<unsigned*>(rounds.mutable_data_ptr<int>());
    rank.rows = state.rows;
    if (state.team.ptr) {
        rank.multicast = reinterpret_cast<uint64_t*>(state.team.ptr);
        rank.exchange = reinterpret_cast<uint64_t*>(state.inbox[rank.index].ptr);
    } else if (rank.rows) {
        rank.exchange = reinterpret_cast<uint64_t*>(rank.transport.base[0] + state.offset);
    }
}

namespace vlm_cuda {
Tensor exchange_normalize(Tensor& input, const Tensor& weight, const Tensor& delta,
                          const Rank& rank, Tensor& epoch) {
    TORCH_CHECK(rank.exchange && input.dim() == 2 && input.is_contiguous() && input.size(0) > 0 &&
                    input.size(0) <= rank.rows && input.size(0) <= epoch.numel() &&
                    input.size(1) == 2 * Rank::kPairs && weight.numel() == input.size(1) &&
                    weight.is_contiguous() && epoch.is_contiguous() &&
                    input.device() == rank.device && delta.device() == rank.device &&
                    weight.device() == rank.device && epoch.device() == rank.device &&
                    delta.scalar_type() == at::kBFloat16 && delta.is_contiguous() &&
                    delta.sizes() == input.sizes(),
                "Invalid DM1 decode exchange");
    auto out = at::empty(input.sizes(), input.options().dtype(at::kBFloat16));
    auto stream = c10::cuda::getCurrentCUDAStream();
    rank.arrive(RankGate::Op::Decode, input.size(0));
    dispatch(rank.size, [&](auto size) {
        exchange_norm<decltype(size)::value><<<input.size(0), 640, 0, stream>>>(
            reinterpret_cast<float2*>(input.mutable_data_ptr<float>()),
            reinterpret_cast<const float2*>(weight.const_data_ptr<float>()),
            static_cast<__nv_bfloat162*>(out.data_ptr()),
            static_cast<const uint32_t*>(delta.const_data_ptr()), rank.index, rank.exchange,
            rank.multicast, reinterpret_cast<unsigned*>(epoch.mutable_data_ptr<int>()));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
} // namespace vlm_cuda

void Rank::reduce(Tensor& x, bool expert) const {
    if (size == 1)
        return;
    TORCH_CHECK(x.device() == device && x.is_contiguous() && x.scalar_type() == at::kBFloat16,
                "Invalid DM1 communication buffer");
    if (x.nbytes() > 16 * 1024 * 1024 || x.numel() % (expert ? 128 : 512) != 0) {
        sum(x);
        return;
    }
    auto handle = static_cast<ncclComm_t>(comm);
    auto stream = c10::cuda::getCurrentCUDAStream();
    const int count = x.numel() / kGroup;
    // Partition in complete warps of 16-element groups, including a short final shard.
    const int part = expert ? count : 32 * ((count + 32 * size - 1) / (32 * size));
    arrive(expert ? RankGate::Op::Expert : RankGate::Op::Scatter, count);
    if (transport.tiles && (!expert || count <= kExpertGroups)) {
        TORCH_CHECK(rounds, "Invalid DM1 packet epochs");
        auto* data = static_cast<Bf16*>(x.data_ptr());
        dispatch(size, [&](auto ranks) {
            constexpr int n = decltype(ranks)::value;
            if (expert)
                mapped_reduce<n, true><<<kStripes, kThreadsPerStripe, 0, stream>>>(
                    data, count, part, index, transport, rounds);
            else
                mapped_reduce<n, false><<<kStripes, kThreadsPerStripe, 0, stream>>>(
                    data, count, part, index, transport, rounds);
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    const int padded = expert ? count : part * size;
    auto options = x.options().dtype(at::kByte);
    auto local = at::empty({padded * int(sizeof(Packet))}, options);
    auto incoming = at::empty({size * part * int(sizeof(Packet))}, options);
    auto* values = static_cast<Bf16*>(x.data_ptr());
    auto* tx = static_cast<Packet*>(local.data_ptr());
    auto* rx = static_cast<Packet*>(incoming.data_ptr());
    pack<<<blocks(padded), kThreads, 0, stream>>>(values, tx, count, padded);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (!expert) {
        check(ncclAlltoAll(tx, rx, part * sizeof(Packet), ncclUint8, handle, stream));
        combine<<<blocks(part), kThreads, 0, stream>>>(values, rx, tx, index, size, count, part);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (!expert)
        arrive(RankGate::Op::Gather, part * sizeof(Packet));
    check(ncclAllGather(tx, rx, part * sizeof(Packet), ncclUint8, handle, stream));
    unpack<<<blocks(count), kThreads, 0, stream>>>(rx, values, count, expert ? size : 1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Tensor Rank::gather(const Tensor& local) const {
    if (size == 1)
        return local;
    TORCH_CHECK(local.dim() == 2 && local.device() == device && local.is_contiguous() &&
                    local.scalar_type() == at::kBFloat16,
                "Invalid DM1 BF16 shard");
    auto result = at::empty({size, local.size(0), local.size(1)}, local.options());
    arrive(RankGate::Op::Gather, local.nbytes());
    check(ncclAllGather(local.data_ptr(), result.data_ptr(), local.numel(), ncclBfloat16,
                        static_cast<ncclComm_t>(comm), c10::cuda::getCurrentCUDAStream()));
    return result;
}
} // namespace dm1
