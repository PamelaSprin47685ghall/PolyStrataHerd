// hipcc -std=c++20 -O3 -Wall -Wextra -Werror --offload-arch=gfx1030 rocm_tp3_bus_calibration.hip -o bus
// bus --cpu  OR  bus --three-idle-gpus (only inside the exclusive hardware runner).
// Rates count useful bytes, not DRAM transactions, PCIe packets, flags or cache misses.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using U = uint32_t;
using Vec = U __attribute__((ext_vector_type(4)));
using Clock = std::chrono::steady_clock;
constexpr int cards = 3, rows = 4, threads = 256, calls = 80, samples = 7, warm = 2;
constexpr int lanes = 512 * threads, words = lanes * 256, bulk = lanes * 8;
constexpr int full = rows * threads, small = rows;
constexpr size_t bytes(size_t n) {
    return n * sizeof(Vec);
}
static_assert(bytes(full) == 4 * 2048 * 2 && bytes(small) == 64 && bytes(words) == (512u << 20));
static_assert(calls * full < bulk && bulk % lanes == 0 && words % lanes == 0);
void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
void check(hipError_t err, const char *expr) {
    if (err != hipSuccess)
        throw std::runtime_error(std::string(expr) + ": " + hipGetErrorString(err));
}
#define HIP(x) check((x), #x)

// Four independent modulo-2^32 sums per thread. Random input is supplied at
// run time. No source sectors alias and no two ranks use the same allocation.
__host__ __device__ Vec pattern(U i, U seed) {
    U x = i + seed;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    return Vec{x, x * 13u + 17u, x ^ 0x73c54a12u, ~x};
}
__global__ void fill(Vec *src, U seed) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    for (; i < words; i += lanes)
        src[i] = pattern(i, seed);
}
template <bool Copy> __global__ void stream_vram(const Vec *__restrict__ src, Vec *__restrict__ dest, U salt) {
    int t = blockDim.x * blockIdx.x + threadIdx.x;
    Vec sum{};
#pragma unroll 8
    for (int i = t; i < words; i += lanes) {
        Vec x = src[i];
        if constexpr (Copy)
            dest[i] = x ^ salt;
        else
            sum += x;
    }
    if constexpr (!Copy)
        dest[t] = sum ^ salt;
}
__global__ void check_copy(const Vec *dst, U seed, U salt, U *bad) {
    int t = blockDim.x * blockIdx.x + threadIdx.x;
    U mismatch = 0;
    for (int i = t; i < words; i += lanes) {
        Vec diff = (dst[i] ^ salt) ^ pattern(i, seed);
        mismatch |= diff[0] | diff[1] | diff[2] | diff[3];
    }
    bad[t] = mismatch;
}

// Use global volatile vector accesses on the mapped, fine-grained allocation.
// D2H and H2D below name payload direction, not a call to a DMA copy engine.
#if defined(__HIP_DEVICE_COMPILE__)
using Mapped = Vec __attribute__((address_space(1)));
#else
using Mapped = Vec;
#endif
__device__ __forceinline__ Vec fetch(const Vec *p) {
    return *(const volatile Mapped *)p;
}
__device__ __forceinline__ void publish(Vec *p, Vec v) {
    *(volatile Mapped *)p = v;
}
struct alignas(64) Flag {
    U seq;
    U pad[15];
};
struct Mail {
    Vec input[bulk]; // Read only by the two peers. Host changes it between samples.
    Vec out[bulk];   // Only the owner writes here.
    Flag flag[calls][rows];
};
struct Links {
    Mail *mine, *a, *b;
};
enum class Path { Read, Copy, Publish, Fetch, Both, Small, Full };
template <bool Send, bool Receive> __global__ void coherent_bulk(Links m, const Vec *src, Vec *dst, U salt) {
    int t = blockDim.x * blockIdx.x + threadIdx.x;
    for (int i = t; i < bulk; i += lanes) {
        if constexpr (Send)
            publish(m.mine->out + i, src[i] ^ salt);
        if constexpr (Receive) {
            dst[i] = fetch(m.a->input + i) ^ salt;
            dst[i + bulk] = fetch(m.b->input + i) ^ salt;
        }
    }
    if constexpr (Send)
        __threadfence_system();
}

// Distinct storage for every call: a timeout cannot expose a slot being
// recycled by a faster rank. Drain all three streams before resetting flags.
using Ticks = unsigned long long;
__device__ bool acquire(U *flag, U seq, Ticks limit) {
    const Ticks start = wall_clock64();
    do {
        U v = __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (v != 0) {
            __threadfence_system();
            return v == seq;
        }
        __builtin_amdgcn_s_sleep(1);
    } while (wall_clock64() - start < limit);
    return false;
}
__global__ void wait_test(U *seq, U *result, Ticks limit) {
    *result = U(acquire(seq, 1, limit));
    __hip_atomic_store(seq, 2u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    *result |= U(acquire(seq, 1, limit)) << 1;
    *result |= U(acquire(seq, 2, limit)) << 2;
}
template <int Width>
__global__ void exchange(Links m, int rank, int call, const Vec *src, float *reduced, U *failed, Ticks limit) {
    int row = blockIdx.x, t = threadIdx.x;
    if (failed[row])
        return; // Sticky error, written only by this row in the previous launch.
    int i = (call * rows + row) * Width + t;
    Vec own{};
    if (t < Width) {
        own = src[i];
        publish(m.mine->out + i, own);
        __threadfence_system();
    }
    __syncthreads();
    __shared__ U ok;
    if (!t) {
        U seq = call + 1;
        __hip_atomic_store(&m.mine->flag[call][row].seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        ok = acquire(&m.a->flag[call][row].seq, seq, limit) && acquire(&m.b->flag[call][row].seq, seq, limit);
        if (!ok)
            failed[row] = seq;
    }
    __syncthreads();
    if (!ok || t >= Width)
        return;
    Vec a = fetch(m.a->out + i), b = fetch(m.b->out + i);
    // Bit-cast the whole packet. A bit-cast of a subscripted extended
    // vector lvalue can read component zero for all four pairs on clang.
    using Packet = _Float16 __attribute__((ext_vector_type(8)));
    Packet v0 = __builtin_bit_cast(Packet, (rank == 0 ? own : rank == 1 ? b : a));
    Packet v1 = __builtin_bit_cast(Packet, (rank == 0 ? a : rank == 1 ? own : b));
    Packet v2 = __builtin_bit_cast(Packet, (rank == 0 ? b : rank == 1 ? a : own));
#pragma unroll
    for (int j = 0; j < 8; ++j)
        reduced[8 * i + j] = __fadd_rn(__fadd_rn(float(v0[j]), float(v1[j])), float(v2[j]));
}

struct Device {
    hipStream_t stream{};
    hipEvent_t begin{}, end{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    Vec *src{}, *dst{};
    Mail *host{};
    Links links{};
    U *status{};
    int khz{};
};
struct Team {
    std::array<Device, cards> d{};
    bool closed = false;
    Team() = default;
    Team(const Team &) = delete;
    void init() {
        int n = 0;
        HIP(hipGetDeviceCount(&n));
        require(n == cards, "expected exactly three GPUs");
        for (int r = 0; r < cards; ++r) {
            HIP(hipSetDevice(r));
            auto &g = d[r];
            hipDeviceProp_t prop{};
            HIP(hipGetDeviceProperties(&prop, r));
            require(!std::strncmp(prop.gcnArchName, "gfx1030", 7) && prop.canMapHostMemory,
                    "requires gfx1030 with host mapping");
            HIP(hipDeviceGetAttribute(&g.khz, hipDeviceAttributeWallClockRate, r));
            require(g.khz > 0 && g.khz < 500000, "unknown wall clock");
            std::printf("rank=%d name=%s clock_khz=%d\n", r, prop.name, g.khz);
            HIP(hipStreamCreateWithFlags(&g.stream, hipStreamNonBlocking));
            HIP(hipEventCreate(&g.begin));
            HIP(hipEventCreate(&g.end));
            HIP(hipMalloc(&g.src, bytes(words)));
            HIP(hipMalloc(&g.dst, bytes(words)));
            HIP(hipMalloc(&g.status, lanes * sizeof(U)));
            HIP(hipHostMalloc(reinterpret_cast<void **>(&g.host), sizeof(Mail),
                              hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
            std::memset(g.host, 0, sizeof(Mail));
        }
        for (int r = 0; r < cards; ++r) {
            HIP(hipSetDevice(r));
            auto &g = d[r];
            Mail *p[cards]{};
            for (int i = 0; i < cards; ++i)
                HIP(hipHostGetDevicePointer(reinterpret_cast<void **>(&p[i]), d[(r + i) % cards].host, 0));
            g.links = {p[0], p[1], p[2]};
            wait_test<<<1, 1, 0, g.stream>>>(&p[0]->flag[0][0].seq, g.status, Ticks(g.khz));
            HIP(hipGetLastError());
            HIP(hipStreamSynchronize(g.stream));
            U result = 0;
            HIP(hipMemcpy(&result, g.status, sizeof(U), hipMemcpyDeviceToHost));
            require(result == 4 && g.host->flag[0][0].seq == 2, "timeout/future/equal self-test");
        }
    }
    bool close() noexcept {
        if (closed)
            return true;
        closed = true;
        bool ok = true;
        for (int r = 0; r < cards; ++r)
            if (d[r].stream) {
                ok &= hipSetDevice(r) == hipSuccess;
                ok &= hipStreamSynchronize(d[r].stream) == hipSuccess;
            }
        for (int r = 0; r < cards; ++r) {
            auto &g = d[r];
            if (!g.stream)
                continue;
            ok &= hipSetDevice(r) == hipSuccess;
            if (g.exec)
                ok &= hipGraphExecDestroy(g.exec) == hipSuccess;
            if (g.graph)
                ok &= hipGraphDestroy(g.graph) == hipSuccess;
            if (g.begin)
                ok &= hipEventDestroy(g.begin) == hipSuccess;
            if (g.end)
                ok &= hipEventDestroy(g.end) == hipSuccess;
            ok &= hipStreamDestroy(g.stream) == hipSuccess;
            if (g.src)
                ok &= hipFree(g.src) == hipSuccess;
            if (g.dst)
                ok &= hipFree(g.dst) == hipSuccess;
            if (g.status)
                ok &= hipFree(g.status) == hipSuccess;
            if (g.host)
                ok &= hipHostFree(g.host) == hipSuccess;
        }
        return ok;
    }
    ~Team() {
        if (!close())
            std::fprintf(stderr, "cleanup failure\n");
    }
};

// Independent, exactly representable FP16 signals, including a non-associative case.
float signal(int r, int i, int epoch) {
    if (i % 127 == 0)
        return r == 0 ? 2048.f : r == 1 ? -2048.f : 0x1p-14f;
    return (int(pattern(i, 17 * r + epoch)[0] & 2047) - 1024) * 0x1p-5f;
}
Vec packet(int rank, int i, int epoch) {
    std::array<_Float16, 8> x{};
    for (int j = 0; j < 8; ++j)
        x[j] = signal(rank, i * 8 + j, epoch);
    return std::bit_cast<Vec>(x);
}
float expected(int i, int e) {
    return (signal(0, i, e) + signal(1, i, e)) + signal(2, i, e);
}
void cpu() {
    require(expected(0, 0) == 0x1p-14f && (signal(0, 0, 0) + signal(2, 0, 0)) + signal(1, 0, 0) == 0, "cancellation");
    for (int n : {small, full})
        for (int e = 0; e < samples + warm; ++e) {
            for (int i = 0; i < calls * n; ++i) {
                std::array<float, 8> sum{};
                for (int r = 0; r < cards; ++r) {
                    auto v = std::bit_cast<std::array<_Float16, 8>>(packet(r, i, e));
                    for (int j = 0; j < 8; ++j)
                        sum[j] += float(v[j]);
                }
                for (int j = 0; j < 8; ++j)
                    require(sum[j] == expected(i * 8 + j, e), "bad FP16 reference");
            }
        }
    require(bytes(full * calls) == 1310720 && bytes(full * calls * 2) == 2621440, "wrong bus counts");
    std::puts("CPU FP16 payloads and counts PASS");
}
using Times = std::array<double, samples>;
double median(Times a) {
    std::sort(a.begin(), a.end());
    return a[samples / 2];
}
void report(const char *label, size_t rd, size_t wr, int count, const std::array<Times, cards> &event,
            const Times &wall) {
    require(rd + wr > 0 && count > 0, "empty transfer");
    const double t = median(wall);
    std::printf("path=%s per_rank_read_B=%zu per_rank_write_B=%zu calls=%d samples=%d wall_us=%.3f "
                "wall_us_per_call=%.4f aggregate_read_GBs=%.5f aggregate_write_GBs=%.5f\n",
                label, rd, wr, count, samples, t, t / count, cards * rd / (t * 1000.), cards * wr / (t * 1000.));
    for (int r = 0; r < cards; ++r) {
        double us = median(event[r]);
        std::printf("path=%s rank=%d event_us=%.3f read_GBs=%.5f write_GBs=%.5f total_GBs=%.5f\n", label, r, us,
                    rd / (us * 1000.), wr / (us * 1000.), (rd + wr) / (us * 1000.));
    }
}

void measure(Team &team, Path path, const char *label) {
    auto &d = team.d;
    bool graph = path == Path::Full || path == Path::Small;
    bool vram = path == Path::Read || path == Path::Copy;
    bool send = path == Path::Publish || path == Path::Both, receive = path == Path::Fetch || path == Path::Both;
    int n = (path == Path::Small ? small : full) * calls;
    std::vector<Vec> input(n), checksum(lanes), out(2 * bulk);
    std::vector<float> reduced(8 * n);
    std::vector<U> bad(lanes);
    constexpr U seed = 0x84976a1u;
    if (path == Path::Read)
        for (int i = 0; i < words; ++i)
            checksum[i % lanes] += pattern(i, seed);
    for (int r = 0; r < cards; ++r) {
        HIP(hipSetDevice(r));
        auto &g = d[r];
        if (!graph) {
            fill<<<lanes / threads, threads, 0, g.stream>>>(g.src, seed + (vram ? 0 : r));
            HIP(hipGetLastError());
            if (vram) {
                // Fill and host-side validation can leave clocks idle. Warm
                // with a full sweep, never a repeated cache-sized prefix.
                for (int pass = 0; pass < 16; ++pass)
                    stream_vram<false><<<lanes / threads, threads, 0, g.stream>>>(g.src, g.dst, U(pass));
                HIP(hipGetLastError());
            }
        } else {
            HIP(hipStreamBeginCapture(g.stream, hipStreamCaptureModeThreadLocal));
            for (int c = 0; c < calls; ++c) {
                if (path == Path::Small)
                    exchange<1><<<rows, threads, 0, g.stream>>>(g.links, r, c, g.src, reinterpret_cast<float *>(g.dst),
                                                                g.status, Ticks(g.khz) * 100);
                else
                    exchange<threads><<<rows, threads, 0, g.stream>>>(
                        g.links, r, c, g.src, reinterpret_cast<float *>(g.dst), g.status, Ticks(g.khz) * 100);
            }
            HIP(hipStreamEndCapture(g.stream, &g.graph));
            HIP(hipGetLastError());
            size_t k = 0, edges = 0;
            HIP(hipGraphGetNodes(g.graph, nullptr, &k));
            HIP(hipGraphGetEdges(g.graph, nullptr, nullptr, &edges));
            require(k == calls && edges == calls - 1, "wrong graph length");
            HIP(hipGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0));
        }
        HIP(hipStreamSynchronize(g.stream));
    }
    std::array<Times, cards> event{};
    Times wall{};
    for (int e = 0; e < warm + samples; ++e) {
        U salt = 0x12478335u * U(e + 1);
        // A stale mapped read must fail even if the device applies the new salt.
        U source_epoch = 0x10000u * (1 + U(e) + U(path) * (samples + warm));
        for (int r = 0; r < cards; ++r) {
            HIP(hipSetDevice(r));
            auto &g = d[r];
            if (receive)
                for (int i = 0; i < bulk; ++i)
                    g.host->input[i] = pattern(i, source_epoch + r);
            if (graph) {
                std::memset(g.host->flag, 0, sizeof(g.host->flag));
                for (int i = 0; i < n; ++i)
                    input[i] = packet(r, i, e);
                HIP(hipMemcpy(g.src, input.data(), bytes(n), hipMemcpyHostToDevice));
                HIP(hipMemsetAsync(g.status, 0, rows * sizeof(U), g.stream));
                HIP(hipMemsetAsync(g.dst, 255, reduced.size() * sizeof(float), g.stream));
            }
            HIP(hipStreamSynchronize(g.stream));
        }
        const auto start = Clock::now();
        for (int j = 0; j < cards; ++j) {
            int r = (j + e) % cards;
            HIP(hipSetDevice(r));
            auto &g = d[r];
            HIP(hipEventRecord(g.begin, g.stream));
            switch (path) {
            case Path::Read:
                stream_vram<false><<<lanes / threads, threads, 0, g.stream>>>(g.src, g.dst, salt);
                break;
            case Path::Copy:
                stream_vram<true><<<lanes / threads, threads, 0, g.stream>>>(g.src, g.dst, salt);
                break;
            case Path::Publish:
                coherent_bulk<true, false><<<lanes / threads, threads, 0, g.stream>>>(g.links, g.src, g.dst, salt);
                break;
            case Path::Fetch:
                coherent_bulk<false, true><<<lanes / threads, threads, 0, g.stream>>>(g.links, g.src, g.dst, salt);
                break;
            case Path::Both:
                coherent_bulk<true, true><<<lanes / threads, threads, 0, g.stream>>>(g.links, g.src, g.dst, salt);
                break;
            default:
                HIP(hipGraphLaunch(g.exec, g.stream));
                break;
            }
            HIP(hipGetLastError());
            HIP(hipEventRecord(g.end, g.stream));
        }
        for (int r = 0; r < cards; ++r) {
            HIP(hipSetDevice(r));
            HIP(hipEventSynchronize(d[r].end));
        }
        double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        require(us > 0 && us < 1e6, "invalid or stalled wall interval");
        if (e >= warm)
            wall[e - warm] = us;
        for (int r = 0; r < cards; ++r) {
            HIP(hipSetDevice(r));
            auto &g = d[r];
            float ms = 0;
            HIP(hipEventElapsedTime(&ms, g.begin, g.end));
            require(ms > 0 && std::isfinite(ms), "bad event time");
            if (e >= warm)
                event[r][e - warm] = ms * 1000.;
            if (graph) {
                HIP(hipMemcpy(bad.data(), g.status, rows * sizeof(U), hipMemcpyDeviceToHost));
                for (int j = 0; j < rows; ++j)
                    require(!bad[j], "timeout or future sequence");
                for (int c = 0; c < calls; ++c)
                    for (int j = 0; j < rows; ++j)
                        require(g.host->flag[c][j].seq == U(c + 1), "missing publication");
                HIP(hipMemcpy(reduced.data(), g.dst, reduced.size() * sizeof(float), hipMemcpyDeviceToHost));
                for (int i = 0; i < n; ++i) {
                    Vec v = packet(r, i, e);
                    require(!std::memcmp(&v, g.host->out + i, sizeof(v)), "wrong FP16 publication");
                    for (int j = 0; j < 8; ++j)
                        require(std::bit_cast<U>(reduced[i * 8 + j]) == std::bit_cast<U>(expected(i * 8 + j, e)),
                                "AR mismatch");
                }
            } else if (path == Path::Read) {
                HIP(hipMemcpy(out.data(), g.dst, bytes(lanes), hipMemcpyDeviceToHost));
                for (int i = 0; i < lanes; ++i) {
                    Vec v = checksum[i] ^ salt;
                    require(!std::memcmp(&v, &out[i], sizeof(v)), "read checksum");
                }
            } else if (path == Path::Copy) {
                HIP(hipMemsetAsync(g.status, 255, lanes * sizeof(U), g.stream));
                check_copy<<<lanes / threads, threads, 0, g.stream>>>(g.dst, seed, salt, g.status);
                HIP(hipGetLastError());
                HIP(hipStreamSynchronize(g.stream));
                HIP(hipMemcpy(bad.data(), g.status, lanes * sizeof(U), hipMemcpyDeviceToHost));
                require(std::all_of(bad.begin(), bad.end(), [](U x) { return !x; }), "copy mismatch");
            } else {
                if (receive)
                    HIP(hipMemcpy(out.data(), g.dst, bytes(2 * bulk), hipMemcpyDeviceToHost));
                for (int i = 0; i < bulk; ++i) {
                    if (send) {
                        Vec v = pattern(i, seed + r) ^ salt;
                        require(!std::memcmp(&v, g.host->out + i, sizeof(v)), "bad D2H");
                    }
                    if (receive)
                        for (int j = 0; j < 2; ++j) {
                            Vec v = pattern(i, source_epoch + (r + j + 1) % cards) ^ salt;
                            require(!std::memcmp(&v, &out[i + j * bulk], sizeof(v)), "bad H2D");
                        }
                }
            }
        }
    }
    if (graph)
        for (int r = 0; r < cards; ++r) {
            HIP(hipSetDevice(r));
            auto &g = d[r];
            HIP(hipGraphExecDestroy(g.exec));
            g.exec = nullptr;
            HIP(hipGraphDestroy(g.graph));
            g.graph = nullptr;
        }
    size_t rd = graph ? bytes(2 * n) : vram ? bytes(words) : receive ? bytes(2 * bulk) : 0;
    size_t wr = graph ? bytes(n) : vram ? (path == Path::Copy ? bytes(words) : 0) : send ? bytes(bulk) : 0;
    report(label, rd, wr, graph ? calls : 1, event, wall);
}
} // namespace
int main(int argc, char **argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    require(argc == 2, "usage: bus --cpu | --three-idle-gpus");
    if (!std::strcmp(argv[1], "--cpu")) {
        cpu();
        return 0;
    }
    require(!std::strcmp(argv[1], "--three-idle-gpus"), "invalid mode");
    Team team;
    team.init();
    measure(team, Path::Read, "vram_read");
    measure(team, Path::Copy, "vram_read_write");
    measure(team, Path::Publish, "coherent_D2H");
    measure(team, Path::Fetch, "coherent_H2D");
    measure(team, Path::Both, "coherent_duplex");
    measure(team, Path::Small, "exchange_64B");
    measure(team, Path::Full, "exchange_R4");
    require(team.close(), "cleanup failed");
    std::puts("PASS");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
