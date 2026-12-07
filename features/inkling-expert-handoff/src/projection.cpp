#include <herd/patch.hpp>
#include "inkling2.hpp"
#include "qwen35.hpp"
#include "qwen4.hpp"
#include "runtime.hpp"
#include "inkling2_kernels.hpp"
#include <cstring>
#include <immintrin.h>
#include "strata/kernels/native_mmvq.hpp"

namespace herd::inkling_expert {
void dense_q8(const void*, const void*, float*, int, int, cudaStream_t);
void dense_bf16(const void*, const float*, float*, int, int, int, cudaStream_t);
void control_down(const float* const*, const float* const*, const void* const*, float* const*,
                  int, int, int, cudaStream_t);

namespace {
using namespace strata::poly;
namespace kernels = strata::kernels;
constexpr auto owner = "inkling-expert-handoff";
constexpr auto seam = "inkling-expert-handoff.scalar-projection";
void (*original)(Engine*, const Dev&, const float*, float*, int, const void*, int);
int hits, ctrl_hits, bell_hits;
bool (*original_ctrl)(Inkling2*, const float* const*, float* const*, const Inkling2::Ctrl*, float* const*, int);
void (*original_bell)(Engine*);

// Keep the sm_86 dispatch per device; the loader can install before CUDA
// device selection. A thread-local cache also covers multiple engine devices.
bool ampere86(int device) {
    thread_local int cached_device = -1;
    thread_local bool supported = false;
    if (cached_device != device) {
        int major = 0, minor = 0;
        supported = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
                    major == 8 && minor == 6;
        cached_device = device;
    }
    return supported;
}

bool supported(const Engine* e) {
    return dynamic_cast<const Inkling2*>(e) || dynamic_cast<const Qwen4*>(e) || dynamic_cast<const Qwen35*>(e);
}

bool dynamic_scalar(const Engine& e) {
    return !e.opt_.batch && e.expert_cap_ < 0 && !e.freeze_experts_asked_ && !e.split_ && ampere86(e.device_);
}

void project(Engine* e, const Dev& w, const float* x, float* y, int rows, const void* xq, int rows_per_x) {
    constexpr int q8_0 = 8;
    const bool q8 = w.type == q8_0 && w.n_in >= 1024 && w.n_in <= 4096 && w.n_in % 32 == 0;
    // sum_threads(n_in) in the pinned native BF16 GEMV chooses 1024 threads here.
    const bool bf16 = w.type == kTypeBF16 && w.n_in > 2048 && w.n_in <= 4096;
    if (!(q8 || bf16) || rows != 1 || w.scale != 1.f ||
        !supported(e) || !dynamic_scalar(*e))
        return original(e, w, x, y, rows, xq, rows_per_x);

    const auto stream = static_cast<cudaStream_t>(e->st_);
    if (q8) {
        // A repacked matrix is owned by the native packed dispatcher. Its
        // pointer may no longer contain GGUF blocks even for a scalar call.
        if (kernels::native_q8_0_packed_lookup(w.p, nullptr, nullptr, nullptr, nullptr))
            return original(e, w, x, y, rows, xq, rows_per_x);
        if (!xq) {
            kernels::native_quantize_q8_1(x, e->q8_, w.n_in, 1, e->st_);
            xq = e->q8_;
        }
        dense_q8(w.p, xq, y, w.n_in, w.n_out, stream);
    } else {
        dense_bf16(w.p, x, y, w.n_in, w.n_out, rows_per_x ? rows_per_x : w.n_out, stream);
    }
    ck(cudaGetLastError(), seam);
    std::atomic_ref(hits).fetch_add(1, std::memory_order_relaxed);
}

bool control(Inkling2* e, const float* const* cur, float* const* msg, const Inkling2::Ctrl* c,
             float* const* out, int rows) {
    static const bool stock_fast = [] {
        const char* setting = std::getenv("STRATA_INK_FAST_CTRL");
        return setting && std::strcmp(setting, "1") == 0;
    }();
    if (rows != 1 || e->n_embd_ != 2304 || e->rank_ >= 128 || stock_fast || !dynamic_scalar(*e))
        return original_ctrl(e, cur, msg, c, out, rows);
    for (int j = 0; j < 3; ++j)
        for (const Dev* d : {&c[j].down, &c[j].gain, &c[j].forget})
            if (d->type != kTypeBF16 || d->scale != 1.f) return original_ctrl(e, cur, msg, c, out, rows);

    const float* m[3] = {msg[0], msg[1], msg[2]};
    const void* w[3] = {c[0].down.p, c[1].down.p, c[2].down.p};
    const void* gain[3] = {c[0].gain.p, c[1].gain.p, c[2].gain.p};
    const void* forget[3] = {c[0].forget.p, c[1].forget.p, c[2].forget.p};
    const float* ch[3] = {e->ch3_[0], e->ch3_[1], e->ch3_[2]};
    control_down(cur, m, w, e->ch3_, 3, e->n_embd_, e->rank_, cs(e->st_));
    ck(cudaGetLastError(), "inkling-expert-handoff.controller-down");
    ink_control3_gate_rows(cur, m, ch, gain, forget, out, e->n_embd_, e->rank_, rows, e->st_, 3, true);
    std::atomic_ref(ctrl_hits).fetch_add(1, std::memory_order_relaxed);
    return true;
}

void serve_bell(Engine* e) {
    if (!supported(e) || !dynamic_scalar(*e) || e->bell_defer_) return original_bell(e);
    const auto event = static_cast<cudaEvent_t>(e->ev_bell_);
    ck(cudaEventRecord(event, cs(e->st_)), "the doorbell");
    auto moved = Clock::now();
    std::atomic_ref(bell_hits).fetch_add(1, std::memory_order_relaxed);
    for (unsigned spins = 0;; ++spins) {
        const uint32_t ring = e->h_bell_->ring;
        if (ring != e->bell_seen_) {
            std::atomic_thread_fence(std::memory_order_acquire);
            e->bell_seen_ = ring;
            bool async_ack = false;
            try {
                async_ack = e->bell_job(ring);
            } catch (...) {
                e->bell_unwind();
                throw;
            }
            if (!async_ack) {
                std::atomic_thread_fence(std::memory_order_release);
                e->h_bell_->ack = ring;
            }
            moved = Clock::now();
            continue;
        }
        // Observe mapped miss rings every spin. Only throttle the CUDA
        // completion query; it cannot provide work or unblock a miss.
        if (spins % 128 == 0) {
            const auto q = cudaEventQuery(event);
            if (q == cudaSuccess) return;
            if (q != cudaErrorNotReady) ck(q, "the doorbell");
        }
        if (spins % 4096 == 0 && Clock::now() - moved > std::chrono::seconds(60)) {
            e->bell_unwind();
            throw std::runtime_error("the doorbell: no ring and no end from the card in 60 s");
        }
        _mm_pause();
    }
}

template <class Fn>
void add(const char* symbol, const char* name, Fn replacement, Fn& fallback, int& count) {
    void* target = herd::resolve(symbol);
    if (!target) { std::fprintf(stderr, "[herd] %s: unresolved %s\n", owner, symbol); std::abort(); }
    (void)herd::add_for(owner, name, target, herd::raw(replacement), reinterpret_cast<void**>(&fallback), &count);
}
}

void register_projection() {
    add("_ZN6strata4poly6Engine3linERKNS0_3DevEPKfPfiPKvi", seam, &project, original, hits);
    add("_ZN6strata4poly8Inkling28control3EPKPKfPKPfPKNS1_4CtrlES8_i", "inkling-expert-handoff.controller-down",
        &control, original_ctrl, ctrl_hits);
    add("_ZN6strata4poly6Engine10bell_serveEv", "inkling-expert-handoff.bell-poll",
        &serve_bell, original_bell, bell_hits);
}
}
