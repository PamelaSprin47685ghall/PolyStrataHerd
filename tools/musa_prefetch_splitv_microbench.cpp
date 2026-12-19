// O-19 / O-04 narrow microbench: PREFETCH depth matrix + warp-level Split-V ladder.
//
// Purpose (evidence boundary): measure ONLY the parameter cells below on
// MTT S80 (mp_21). A slow cell falsifies that cell, never the whole route:
//   O-19 history: 512T + 4x uint4 4-deep fell 358.2 -> 202.5 GB/s. The open
//     variant is 3/4-deep at <=48 VGPR on 128T/CTA or uint2 tiles.
//   O-04 history: tree-barrier magnitudes (64 CTA 19.35 us, 128 CTA 36.64 us)
//     and writer-count ladders changed load+poll+collect together. This probe
//     keeps per-cell work paired and separates local-barrier cost from the
//     empty-launch floor via an empty-kernel baseline.
//
// Build (host syntax/reference check, this repo machine):
//   g++ -std=c++20 -Wall -Wextra -Werror -fsyntax-only 
//     tools/musa_prefetch_splitv_microbench.cpp
//   g++ -std=c++20 -Wall -Wextra -Werror 
//     tools/musa_prefetch_splitv_microbench.cpp -o /tmp/herd-prefetch-splitv-host
//   /tmp/herd-prefetch-splitv-host        # REF_ONLY rows, device cells SKIP_DEVICE
//
// Build + run (remote 2x MTT S80; watchdog/single-ninja rules are owned by
// the integration scope -- this file is built standalone, never via CMake):
//   mcc -O3 -std=c++20 --offload-arch=mp_21 -D__MUSA_BUILD__ -x musa 
//     tools/musa_prefetch_splitv_microbench.cpp 
//     -o /tmp/herd-prefetch-splitv-probe -lmusart -ldl -pthread
//   /tmp/herd-prefetch-splitv-probe       # device rows, fork-isolated per cell
//
// ELF audit (integration scope, after the real build): for each kernel below,
// record VGPR/SMEM/PRIV/ATOM from the .note section (msgpack fields
// .temp_reg_count/.shared_memory_size/.private_memory_size/
// .global_atomic_count; see AGENTS.md SS7.13.3). The VGPR/SMEM/PRIV/ATOM
// column in this probe's output is a placeholder ("-") until that audit
// fills it.
//
// Timing: prefetch rows time K_ROUNDS launches of the same cell between two
// events (one sync); bytes = vectors * vec_bytes * rounds (reads only).
// Split-V rows report us/call and us/round for the paired writer ladder.
// Every device cell runs in a forked child with a 15 s SIGALRM guard plus a
// 20 s parent poll; a hang prints TIMEOUT for that cell and the probe
// continues with the next cell instead of hanging the whole round.

#if defined(__MUSA_BUILD__)
#include <musa.h>
#include <musa_runtime.h>
#endif

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

// ---------------------------------------------------------------------------
// Shared constants / specs (host + device builds)
// ---------------------------------------------------------------------------

constexpr int kPrefetchVectors = 1 << 20;   // uint2: 8 MiB, uint4: 16 MiB
constexpr int kPerThread = 8;               // vectors per thread per round
constexpr int kPrefetchRounds = 50;
constexpr int kSplitUnits = 8192;           // fixed work for writer ladder
constexpr int kSplitRounds = 50;
constexpr int kEmptyRounds = 50;
constexpr int kChildAlarmSec = 15;
constexpr int kParentPollMs = 20000;

inline uint32_t probe_value(uint32_t i) {
    uint32_t x = i + 0x9e3779b9u;
    x ^= x >> 16;
    x *= 0x7f4a7c15u;
    x ^= x >> 15;
    return x;
}

enum class CellKind { kPrefetch, kSplitV, kEmpty };

struct CellSpec {
    CellKind kind;
    int threads;      // prefetch block size; splitv/empty fixed 256
    int depth;        // prefetch depth 1..4 (splitv/empty: 0)
    int vec_bytes;    // 8 (uint2) or 16 (uint4); splitv/empty: 0
    int writers;      // splitv active CTAs; prefetch/empty: 0
    int grid_blocks;  // splitv/empty grid; prefetch derived from threads
    int total_units;  // splitv fixed work; prefetch/empty: 0
};

std::string cell_name(const CellSpec& s, int idx) {
    char buf[160];
    switch (s.kind) {
        case CellKind::kPrefetch:
            std::snprintf(buf, sizeof(buf), "PREFETCH_T%d_D%d_V%d",
                          s.threads, s.depth, s.vec_bytes);
            break;
        case CellKind::kSplitV:
            std::snprintf(buf, sizeof(buf), "SPLITV_G%d_W%d_U%d",
                          s.grid_blocks, s.writers, s.total_units);
            break;
        case CellKind::kEmpty:
            std::snprintf(buf, sizeof(buf), "EMPTY_G%d_T%d",
                          s.grid_blocks, s.threads);
            break;
    }
    (void)idx;
    return buf;
}

std::vector<CellSpec> make_specs() {
    std::vector<CellSpec> specs;
    // Empty-launch floor (paired baseline for splitv launch+collect cost).
    specs.push_back(CellSpec{CellKind::kEmpty, 256, 0, 0, 0, 128, 0});
    // O-19 matrix: {128,256,512}T x {1,2,3,4}-deep x {uint4,uint2}.
    for (int threads : {128, 256, 512}) {
        for (int vec_bytes : {16, 8}) {
            for (int depth = 1; depth <= 4; ++depth) {
                specs.push_back(CellSpec{CellKind::kPrefetch, threads, depth,
                                         vec_bytes, 0, 0, 0});
            }
        }
    }
    // O-04 writer ladder: fixed total work, grid fixed at 128 CTAs.
    for (int writers : {1, 9, 32, 64}) {
        specs.push_back(CellSpec{CellKind::kSplitV, 256, 0, 0, writers, 128,
                                 kSplitUnits});
    }
    // O-04 CTA ladder: all CTAs active, fixed work per CTA (magnitude only,
    // total work scales with grid -- not a paired comparison).
    for (int grid : {64, 128}) {
        specs.push_back(CellSpec{CellKind::kSplitV, 256, 0, 0, grid, grid,
                                 grid * 64});
    }
    return specs;
}

// Host checksum of the reference result for a cell (independent formula).
uint32_t host_ref_checksum(const CellSpec& s) {
    uint32_t acc = 0;
    if (s.kind == CellKind::kPrefetch) {
        const uint32_t comps = static_cast<uint32_t>(s.vec_bytes / 4);
        const uint32_t words = static_cast<uint32_t>(kPrefetchVectors) * comps;
        for (uint32_t i = 0; i < words; ++i) acc += probe_value(i);
    } else if (s.kind == CellKind::kSplitV) {
        for (int i = 0; i < s.total_units; ++i) {
            acc += probe_value(static_cast<uint32_t>(i));
        }
    }
    return acc;
}

struct CellResult {
    int status = 0;       // 0 ok, 1 mismatch, 2 probe-side error
    double primary = 0;   // GB/s for prefetch, us/call for splitv/empty
    double secondary = 0; // us/round (splitv: per-launch; same as primary)
    uint32_t checksum = 0;
    int bad = 0;          // mismatched output words (prefetch: per-thread)
};

[[maybe_unused]] void on_alarm(int) {
    const char m[] = "[probe] cell alarm timeout\n";
    const ssize_t r = ::write(STDERR_FILENO, m, sizeof(m) - 1);
    (void)r;
    ::_exit(124);
}

[[maybe_unused]] bool write_all(int fd, const void* buf, size_t n) {
    const char* p = static_cast<const char*>(buf);
    while (n > 0) {
        ssize_t w = ::write(fd, p, n);
        if (w <= 0) return false;
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

}  // namespace

#if defined(__MUSA_BUILD__)
namespace {

[[noreturn]] void fail(const char* tag, const char* msg, int rc = 1) {
    std::fprintf(stderr, "[FAIL] %s: %s (rc=%d)\n", tag, msg, rc);
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(rc);
}

void ck_rt(musaError_t e, const char* tag) {
    if (e != musaSuccess) fail(tag, musaGetErrorString(e), int(e));
}

__device__ __forceinline__ uint32_t probe_value_dev(uint32_t i) {
    uint32_t x = i + 0x9e3779b9u;
    x ^= x >> 16;
    x *= 0x7f4a7c15u;
    x ^= x >> 15;
    return x;
}

__device__ __forceinline__ uint32_t sum_vec(uint2 v) { return v.x + v.y; }
__device__ __forceinline__ uint32_t sum_vec(uint4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

// Ring-buffer prefetch probe. NOTE: ring[] is indexed by step % DEPTH; with
// the full unroll below the index is compile-time per iteration, but a
// compiler that keeps it addressable will spill to LMEM -- that PRIV signal
// is part of what the ELF audit must report (production kernels use named
// w_cur/w_nxt registers instead).
template <int THREADS, int DEPTH, int VEC_BYTES>
__global__ void __launch_bounds__(THREADS)
prefetch_ring_kernel(const void* in_v, uint32_t* out, int total_vecs) {
    using Vec = typename std::conditional<VEC_BYTES == 16, uint4, uint2>::type;
    const Vec* inp = reinterpret_cast<const Vec*>(in_v);
    const int tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int stride = int(gridDim.x) * int(blockDim.x);
    Vec ring[4];
#pragma unroll
    for (int d = 0; d < DEPTH; ++d) {
        const int idx = tid + d * stride;
        ring[d] = (idx < total_vecs) ? inp[idx] : inp[0];
    }
    uint32_t acc = 0;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int pos = step % DEPTH;
        acc += sum_vec(ring[pos]);
        const int nstep = step + DEPTH;
        if (nstep < 8) {
            const int idx = tid + nstep * stride;
            ring[pos] = (idx < total_vecs) ? inp[idx] : inp[0];
        }
    }
    out[tid] = acc;
}

__global__ void __launch_bounds__(256)
splitv_probe_kernel(uint32_t* out, uint32_t* partials, uint32_t* counter,
                    int total_units, int writers, int round) {
    __shared__ uint32_t sh[256];
    const int bid = int(blockIdx.x);
    if (bid >= writers) return;
    const int tid = int(threadIdx.x);
    const int chunk = (total_units + writers - 1) / writers;
    const int begin = bid * chunk;
    int end = begin + chunk;
    if (end > total_units) end = total_units;
    uint32_t acc = 0;
    for (int i = begin + tid; i < end; i += 256) {
        acc += probe_value_dev(static_cast<uint32_t>(i));
    }
    sh[tid] = acc;
    __syncthreads();
#pragma unroll
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        partials[bid] = sh[0];
        __threadfence();
        const uint32_t old = atomicAdd(counter, 1u);
        if (old == static_cast<uint32_t>(round * writers + writers - 1)) {
            uint32_t sum = 0;
            for (int i = 0; i < writers; ++i) sum += partials[i];
            out[0] = sum;
        }
    }
}

__global__ void __launch_bounds__(256)
empty_probe_kernel(uint32_t* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = 0u;
}

std::vector<uint32_t> make_input_words(int vec_bytes) {
    const uint32_t comps = static_cast<uint32_t>(vec_bytes / 4);
    const uint32_t words = static_cast<uint32_t>(kPrefetchVectors) * comps;
    std::vector<uint32_t> data(words);
    for (uint32_t i = 0; i < words; ++i) data[i] = probe_value(i);
    return data;
}

std::vector<uint32_t> make_prefetch_ref(const CellSpec& s, int num_threads) {
    const uint32_t comps = static_cast<uint32_t>(s.vec_bytes / 4);
    const int stride = kPrefetchVectors / 8;
    std::vector<uint32_t> ref(static_cast<size_t>(num_threads), 0u);
    for (int g = 0; g < num_threads; ++g) {
        uint32_t acc = 0;
        for (int step = 0; step < 8; ++step) {
            const int idx = g + step * stride;
            if (idx < kPrefetchVectors) {
                const uint32_t base = static_cast<uint32_t>(idx) * comps;
                for (uint32_t c = 0; c < comps; ++c) acc += probe_value(base + c);
            }
        }
        ref[static_cast<size_t>(g)] = acc;
    }
    return ref;
}

template <int THREADS, int DEPTH, int VEC_BYTES>
CellResult run_prefetch_inst(const CellSpec& s) {
    CellResult res;
    const size_t in_bytes =
        static_cast<size_t>(kPrefetchVectors) * static_cast<size_t>(VEC_BYTES);
    const int grid = kPrefetchVectors / (THREADS * 8);
    const int num_threads = grid * THREADS;
    std::vector<uint32_t> host_in = make_input_words(VEC_BYTES);
    std::vector<uint32_t> ref = make_prefetch_ref(s, num_threads);

    void* d_in = nullptr;
    uint32_t* d_out = nullptr;
    ck_rt(musaMalloc(&d_in, in_bytes), "pf_malloc_in");
    ck_rt(musaMalloc(&d_out, static_cast<size_t>(num_threads) * 4u), "pf_malloc_out");
    ck_rt(musaMemcpy(d_in, host_in.data(), in_bytes, musaMemcpyHostToDevice),
          "pf_h2d");
    ck_rt(musaMemset(d_out, 0, static_cast<size_t>(num_threads) * 4u), "pf_zero");

    musaEvent_t ev0 = nullptr;
    musaEvent_t ev1 = nullptr;
    ck_rt(musaEventCreate(&ev0), "pf_ev0");
    ck_rt(musaEventCreate(&ev1), "pf_ev1");
    const dim3 block(static_cast<unsigned>(THREADS));
    const dim3 grid_dim(static_cast<unsigned>(grid));
    ck_rt(musaEventRecord(ev0, nullptr), "pf_rec0");
    for (int r = 0; r < kPrefetchRounds; ++r) {
        prefetch_ring_kernel<THREADS, DEPTH, VEC_BYTES>
            <<<grid_dim, block>>>(d_in, d_out, kPrefetchVectors);
    }
    ck_rt(musaEventRecord(ev1, nullptr), "pf_rec1");
    ck_rt(musaEventSynchronize(ev1), "pf_sync");
    float ms = 0.0f;
    ck_rt(musaEventElapsedTime(&ms, ev0, ev1), "pf_elapsed");

    std::vector<uint32_t> got(static_cast<size_t>(num_threads));
    ck_rt(musaMemcpy(got.data(), d_out, static_cast<size_t>(num_threads) * 4u,
                     musaMemcpyDeviceToHost),
          "pf_d2h");
    musaFree(d_in);
    musaFree(d_out);
    musaEventDestroy(ev0);
    musaEventDestroy(ev1);

    uint32_t cksum = 0;
    int bad = 0;
    for (int i = 0; i < num_threads; ++i) {
        const uint32_t g = got[static_cast<size_t>(i)];
        cksum += g;
        if (g != ref[static_cast<size_t>(i)]) ++bad;
    }
    const double sec = static_cast<double>(ms) / 1000.0;
    const double bytes = static_cast<double>(in_bytes) * kPrefetchRounds;
    res.primary = (sec > 0.0) ? bytes / sec / 1e9 : 0.0;  // GB/s
    res.secondary = static_cast<double>(ms) * 1000.0 / kPrefetchRounds;  // us/round
    res.checksum = cksum;
    res.bad = bad;
    res.status = (bad == 0) ? 0 : 1;
    return res;
}

template <int THREADS, int DEPTH>
CellResult run_prefetch_depth(const CellSpec& s) {
    if (s.vec_bytes == 16) return run_prefetch_inst<THREADS, DEPTH, 16>(s);
    return run_prefetch_inst<THREADS, DEPTH, 8>(s);
}

template <int THREADS>
CellResult run_prefetch_threads(const CellSpec& s) {
    switch (s.depth) {
        case 1: return run_prefetch_depth<THREADS, 1>(s);
        case 2: return run_prefetch_depth<THREADS, 2>(s);
        case 3: return run_prefetch_depth<THREADS, 3>(s);
        default: return run_prefetch_depth<THREADS, 4>(s);
    }
}

CellResult run_prefetch_cell(const CellSpec& s) {
    switch (s.threads) {
        case 128: return run_prefetch_threads<128>(s);
        case 256: return run_prefetch_threads<256>(s);
        default: return run_prefetch_threads<512>(s);
    }
}

CellResult run_splitv_cell(const CellSpec& s) {
    CellResult res;
    uint32_t* d_out = nullptr;
    uint32_t* d_part = nullptr;
    uint32_t* d_cnt = nullptr;
    ck_rt(musaMalloc(&d_out, 4u), "sv_malloc_out");
    ck_rt(musaMalloc(&d_part, 128u * 4u), "sv_malloc_part");
    ck_rt(musaMalloc(&d_cnt, 4u), "sv_malloc_cnt");
    ck_rt(musaMemset(d_out, 0, 4u), "sv_zero_out");
    ck_rt(musaMemset(d_cnt, 0, 4u), "sv_zero_cnt");

    musaEvent_t ev0 = nullptr;
    musaEvent_t ev1 = nullptr;
    ck_rt(musaEventCreate(&ev0), "sv_ev0");
    ck_rt(musaEventCreate(&ev1), "sv_ev1");
    const dim3 grid(static_cast<unsigned>(s.grid_blocks));
    const dim3 block(256u);
    ck_rt(musaEventRecord(ev0, nullptr), "sv_rec0");
    for (int r = 0; r < kSplitRounds; ++r) {
        splitv_probe_kernel<<<grid, block>>>(d_out, d_part, d_cnt,
                                             s.total_units, s.writers, r);
    }
    ck_rt(musaEventRecord(ev1, nullptr), "sv_rec1");
    ck_rt(musaEventSynchronize(ev1), "sv_sync");
    float ms = 0.0f;
    ck_rt(musaEventElapsedTime(&ms, ev0, ev1), "sv_elapsed");

    uint32_t got = 0;
    ck_rt(musaMemcpy(&got, d_out, 4u, musaMemcpyDeviceToHost), "sv_d2h");
    musaFree(d_out);
    musaFree(d_part);
    musaFree(d_cnt);
    musaEventDestroy(ev0);
    musaEventDestroy(ev1);

    uint32_t ref = 0;
    for (int i = 0; i < s.total_units; ++i) {
        ref += probe_value(static_cast<uint32_t>(i));
    }
    res.primary = static_cast<double>(ms) * 1000.0 / kSplitRounds;  // us/call
    res.secondary = res.primary;
    res.checksum = got;
    res.bad = (got == ref) ? 0 : 1;
    res.status = (got == ref) ? 0 : 1;
    return res;
}

CellResult run_empty_cell(const CellSpec& s) {
    CellResult res;
    uint32_t* d_out = nullptr;
    ck_rt(musaMalloc(&d_out, 4u), "em_malloc");
    musaEvent_t ev0 = nullptr;
    musaEvent_t ev1 = nullptr;
    ck_rt(musaEventCreate(&ev0), "em_ev0");
    ck_rt(musaEventCreate(&ev1), "em_ev1");
    const dim3 grid(static_cast<unsigned>(s.grid_blocks));
    const dim3 block(256u);
    ck_rt(musaEventRecord(ev0, nullptr), "em_rec0");
    for (int r = 0; r < kEmptyRounds; ++r) empty_probe_kernel<<<grid, block>>>(d_out);
    ck_rt(musaEventRecord(ev1, nullptr), "em_rec1");
    ck_rt(musaEventSynchronize(ev1), "em_sync");
    float ms = 0.0f;
    ck_rt(musaEventElapsedTime(&ms, ev0, ev1), "em_elapsed");
    musaFree(d_out);
    musaEventDestroy(ev0);
    musaEventDestroy(ev1);
    res.primary = static_cast<double>(ms) * 1000.0 / kEmptyRounds;  // us/call
    res.secondary = res.primary;
    res.checksum = 0u;
    res.bad = 0;
    res.status = 0;
    return res;
}

CellResult run_cell_device(const CellSpec& s) {
    ck_rt(musaSetDevice(0), "set_dev0");
    switch (s.kind) {
        case CellKind::kPrefetch: return run_prefetch_cell(s);
        case CellKind::kSplitV: return run_splitv_cell(s);
        case CellKind::kEmpty: return run_empty_cell(s);
    }
    CellResult res;
    res.status = 2;
    return res;
}

}  // namespace
#endif  // defined(__MUSA_BUILD__)

namespace {

// Fork-isolated device cell runner (device build only). Parent never touches
// CUDA; each child initializes the device, runs one cell, writes its result
// struct to the pipe, and exits. Parent poll timeout kills a hung child.
[[maybe_unused]] bool run_spec_device(const CellSpec& s, CellResult& out, std::string& note) {
#if defined(__MUSA_BUILD__)
    int fds[2];
    if (::pipe(fds) != 0) {
        note = "PIPE_FAIL";
        return false;
    }
    std::signal(SIGALRM, on_alarm);
    std::signal(SIGPIPE, SIG_IGN);
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::close(fds[0]);
        ::alarm(static_cast<unsigned>(kChildAlarmSec));
        CellResult r = run_cell_device(s);
        (void)write_all(fds[1], &r, sizeof(r));
        ::close(fds[1]);
        ::_exit(r.status == 0 ? 0 : 3);
    }
    ::close(fds[1]);
    struct pollfd pfd;
    pfd.fd = fds[0];
    pfd.events = POLLIN;
    pfd.revents = 0;
    const int pr = ::poll(&pfd, 1, kParentPollMs);
    if (pr <= 0) {
        ::kill(pid, SIGKILL);
        int st = 0;
        (void)::waitpid(pid, &st, 0);
        ::close(fds[0]);
        note = "TIMEOUT";
        return false;
    }
    size_t got_bytes = 0;
    char* dst = reinterpret_cast<char*>(&out);
    while (got_bytes < sizeof(out)) {
        ssize_t n = ::read(fds[0], dst + got_bytes, sizeof(out) - got_bytes);
        if (n <= 0) break;
        got_bytes += static_cast<size_t>(n);
    }
    ::close(fds[0]);
    int st = 0;
    (void)::waitpid(pid, &st, 0);
    if (got_bytes < sizeof(out)) {
        note = (WIFEXITED(st) && WEXITSTATUS(st) == 124) ? "TIMEOUT" : "CRASH";
        return false;
    }
    note = (out.status == 0) ? "OK" : "MISMATCH";
    return out.status == 0;
#else
    (void)s;
    (void)out;
    note = "SKIP_DEVICE";
    return false;
#endif
}

const char* primary_unit(const CellSpec& s) {
    return (s.kind == CellKind::kPrefetch) ? "GB/s" : "us/call";
}

void print_header() {
    std::printf("# O-19/O-04 prefetch+splitv microbench (narrow cells only)\n");
    std::printf("# host build: SKIP_DEVICE rows carry host-reference checksums\n");
    std::printf("# device build: fork-isolated cells, 15s child alarm, 20s parent poll\n");
    std::printf("# ELF audit pending: VGPR/SMEM/PRIV/ATOM filled by integration scope\n");
    std::printf("| idx | cell | primary | unit | us/round | checksum | bad | VGPR/SMEM/PRIV/ATOM | note |\n");
    std::printf("|---:|---|---:|---|---:|---|---:|---|---|\n");
    std::fflush(stdout);
}

void print_row(int idx, const CellSpec& s, double primary, double secondary,
               uint32_t cksum, int bad, const std::string& note) {
    std::printf("| %d | %s | %.3f | %s | %.3f | %08x | %d | - | %s |\n", idx,
                cell_name(s, idx).c_str(), primary, primary_unit(s), secondary,
                static_cast<unsigned>(cksum), bad, note.c_str());
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    bool ref_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ref-only") == 0) ref_only = true;
    }
    const std::vector<CellSpec> specs = make_specs();
    print_header();
    int failures = 0;
    for (int i = 0; i < static_cast<int>(specs.size()); ++i) {
        const CellSpec& s = specs[static_cast<size_t>(i)];
#if defined(__MUSA_BUILD__)
        if (!ref_only) {
            CellResult r;
            std::string note;
            const bool ok = run_spec_device(s, r, note);
            if (!ok) ++failures;
            const double prim = (note == "OK" || note == "MISMATCH") ? r.primary : 0.0;
            const double sec =
                (note == "OK" || note == "MISMATCH") ? r.secondary : 0.0;
            const uint32_t cks =
                (note == "OK" || note == "MISMATCH") ? r.checksum
                                                      : host_ref_checksum(s);
            const int bad = (note == "OK" || note == "MISMATCH") ? r.bad : -1;
            print_row(i, s, prim, sec, cks, bad, note);
            continue;
        }
#endif
        (void)ref_only;
        print_row(i, s, 0.0, 0.0, host_ref_checksum(s), 0, "SKIP_DEVICE");
    }
    std::printf("# done: %zu cells, failures=%d\n", specs.size(), failures);
    return failures == 0 ? 0 : 1;
}
