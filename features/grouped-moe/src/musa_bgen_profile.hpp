#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <utility>

namespace herd::grouped_moe::bgen_prof {

inline int level() noexcept {
    const char* value = std::getenv("HERD_MUSA_BGEN_PROF");
    if (!value) return 0;
    if (std::strcmp(value, "1") == 0) return 1;
    return std::strcmp(value, "2") == 0 ? 2 : 0;
}

inline bool trace_enabled() noexcept {
    const char* value = std::getenv("HERD_MUSA_BGEN_TRACE");
    return value && std::strcmp(value, "1") == 0;
}

class GpuSpanRing {
public:
    GpuSpanRing() = default;
    GpuSpanRing(const GpuSpanRing&) = delete;
    GpuSpanRing& operator=(const GpuSpanRing&) = delete;
    ~GpuSpanRing() { release(); }

    void init(int device, cudaStream_t stream) noexcept {
        device_ = device;
        stream_ = stream;
        on_owner([&](bool clean) {
            for (auto& sample : ring_) {
                if (!check(cudaEventCreate(&sample.start), clean) ||
                    !check(cudaEventCreate(&sample.stop), clean)) break;
            }
        });
    }

    template <class Launch>
    bool measure(Launch&& launch) {
        const bool armed = begin();
        const bool submitted = std::forward<Launch>(launch)();
        if (armed) end(submitted);
        return submitted;
    }

    void drain_nonblocking() noexcept {
        if (!healthy_ || device_ < 0) return;
        on_owner([&](bool clean) {
            for (auto& sample : ring_) {
                collect(sample, clean);
                if (!healthy_) break;
            }
        });
    }

    void release() noexcept {
        if (device_ < 0) return;
        on_owner([&](bool clean) {
            for (auto& sample : ring_) {
                if (sample.start) check(cudaEventDestroy(sample.start), clean);
                if (sample.stop) check(cudaEventDestroy(sample.stop), clean);
            }
        }, true);
        device_ = -1;
    }

    bool healthy() const noexcept { return healthy_; }
    unsigned long long samples() const noexcept { return samples_; }
    double mean_us() const noexcept { return samples_ ? total_us_ / double(samples_) : 0.0; }

private:
    struct Sample {
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        bool pending = false;
        bool submitted = false;
    };

    bool check(cudaError_t rc, bool clean) noexcept {
        if (rc == cudaSuccess) return true;
        healthy_ = false;
        // Do not clear an error that was present before the diagnostic call.
        if (clean && cudaPeekAtLastError() == rc) (void)cudaGetLastError();
        return false;
    }

    template <class Op>
    void on_owner(Op&& op, bool cleanup = false) noexcept {
        const bool clean = cudaPeekAtLastError() == cudaSuccess;
        if (!clean && !cleanup) { healthy_ = false; return; }
        int previous = 0;
        if (!check(cudaGetDevice(&previous), clean)) return;
        const bool change = previous != device_;
        if (change && !check(cudaSetDevice(device_), clean)) return;
        op(clean);
        if (change) check(cudaSetDevice(previous), clean);
    }

    void collect(Sample& sample, bool clean) noexcept {
        if (!sample.pending) return;
        const auto status = cudaEventQuery(sample.stop);
        if (status == cudaErrorNotReady || !check(status, clean)) return;
        sample.pending = false;
        if (!sample.submitted) return;
        float ms = 0.0f;
        if (check(cudaEventElapsedTime(&ms, sample.start, sample.stop), clean)) {
            total_us_ += double(ms) * 1000.0;
            ++samples_;
        }
    }

    bool begin() noexcept {
        if (device_ < 0 || !healthy_) return false;
        bool armed = false;
        on_owner([&](bool clean) {
            auto& sample = ring_[next_];
            collect(sample, clean);
            if (healthy_ && !sample.pending) armed = check(cudaEventRecord(sample.start, stream_), clean);
        });
        return armed && healthy_;
    }

    void end(bool submitted) noexcept {
        on_owner([&](bool clean) {
            auto& sample = ring_[next_];
            if (!check(cudaEventRecord(sample.stop, stream_), clean)) return;
            sample.pending = true;
            sample.submitted = submitted;
            next_ = (next_ + 1) % ring_.size();
        });
    }

    std::array<Sample, 4> ring_{};
    int device_ = -1;
    cudaStream_t stream_ = nullptr;
    bool healthy_ = true;
    std::size_t next_ = 0;
    unsigned long long samples_ = 0;
    double total_us_ = 0.0;
};

enum class Host { wait_st1, emit_keep, wait_dr, st0_enq };
enum class Gpu { st1, dr, st0 };
enum class Draft { drwb, drbt, drw2, fallback, drft2 };

class BgenBurstProfile {
    using Clock = std::chrono::steady_clock;
    using Us = std::chrono::duration<double, std::micro>;

    struct Stats {
        bool valid = true;
        bool verified = false;
        bool steady = false;
        unsigned long long beats = 0;
        unsigned long long timed_beats = 0;
        unsigned long long offered = 0;
        unsigned long long accepted = 0;
        std::array<unsigned long long, 4> wlen{};
        std::array<unsigned long long, 5> drafts{};
        std::array<double, 4> lap{};
        std::array<double, 4> host_us{};
        double beat_us = 0.0;
    };

public:
    BgenBurstProfile(const char* mode, int slots, int prof_level, bool trace) noexcept
        : mode_(mode), slots_(slots), trace_(trace) {
        if (prof_level > 0) stats_.emplace();
        if (prof_level == 2) gpu_.emplace();
    }

    void set_mode(const char* mode) noexcept { mode_ = mode; }
    bool tracing() const noexcept { return trace_; }

    void init_gpu(cudaStream_t st0, cudaStream_t st1, int draft_device) noexcept {
        if (!gpu_) return;
        (*gpu_)[unsigned(Gpu::st0)].init(0, st0);
        (*gpu_)[unsigned(Gpu::st1)].init(1, st1);
        (*gpu_)[unsigned(Gpu::dr)].init(draft_device, draft_device == 0 ? st0 : st1);
    }

    template <class Launch>
    bool gpu(Gpu phase, Launch&& launch) {
        if (!gpu_) return std::forward<Launch>(launch)();
        return (*gpu_)[unsigned(phase)].measure(std::forward<Launch>(launch));
    }

    // Only steady beats contribute host timing. Prime and drain still count verified windows.
    class Beat {
    public:
        explicit Beat(Stats* stats) noexcept : stats_(stats) {
            if (!stats_) return;
            stats_->steady = true;
            stats_->verified = false;
            stats_->lap.fill(0.0);
            start_ = Clock::now();
        }
        Beat(const Beat&) = delete;
        Beat& operator=(const Beat&) = delete;
        ~Beat() {
            if (!stats_) return;
            stats_->steady = false;
            if (!stats_->verified) return;
            stats_->beat_us += Us(Clock::now() - start_).count();
            ++stats_->timed_beats;
            for (std::size_t i = 0; i < stats_->lap.size(); ++i) stats_->host_us[i] += stats_->lap[i];
        }

    private:
        Stats* stats_;
        Clock::time_point start_;
    };

    [[nodiscard]] Beat steady_beat() noexcept { return Beat(stats_ ? &*stats_ : nullptr); }

    class Lap {
    public:
        explicit Lap(double* total) noexcept : total_(total) { if (total_) start_ = Clock::now(); }
        Lap(const Lap&) = delete;
        Lap& operator=(const Lap&) = delete;
        ~Lap() { if (total_) *total_ += Us(Clock::now() - start_).count(); }

    private:
        double* total_;
        Clock::time_point start_;
    };

    [[nodiscard]] Lap time(Host phase) noexcept {
        return Lap(stats_ && stats_->steady ? &stats_->lap[unsigned(phase)] : nullptr);
    }

    template <class Op>
    decltype(auto) host(Host phase, Op&& op) {
        const auto lap = time(phase);
        return std::forward<Op>(op)();
    }

    void invalidate() noexcept { if (stats_) stats_->valid = false; }

    void verification_complete(bool ok, int group) noexcept {
        if (stats_) {
            stats_->valid = stats_->valid && ok;
            stats_->verified = stats_->valid;
        }
        if (ok) trace_event("stage1_completed", group);
    }

    void record_beat() noexcept { if (stats_ && stats_->verified) ++stats_->beats; }

    void record_window(int wlen, int kept) noexcept {
        if (!stats_ || !stats_->verified) return;
        const int cw = wlen < 1 ? 1 : wlen;
        const int ck = kept < 1 ? 1 : (kept > cw ? cw : kept);
        const int idx = cw > 4 ? 3 : (cw - 1);
        ++stats_->wlen[unsigned(idx)];
        stats_->offered += unsigned(cw - 1);
        stats_->accepted += unsigned(ck - 1);
    }

    void record_draft(Draft path) noexcept {
        if (stats_) ++stats_->drafts[unsigned(path)];
    }

    void trace_event(const char* phase, int group = -1) const noexcept {
        if (!trace_) return;
        std::fprintf(stderr, "[herd-bgen-trace] mode=%s slots=%d %s group=%d\n", mode_, slots_, phase, group);
        std::fflush(stderr);
    }

    void trace_stage1(int group, int mailbox, const int* wlens, int count, uint64_t replays) const noexcept {
        if (!trace_) return;
        std::fprintf(stderr, "[herd-bgen-trace] mode=%s slots=%d stage1_submitted group=%d mailbox=%d "
                             "wlens=%d/%d/%d/%d graph_hit_delta=%llu\n",
                     mode_, slots_, group, mailbox, wlens[0], count > 1 ? wlens[1] : 0,
                     count > 2 ? wlens[2] : 0, count > 3 ? wlens[3] : 0,
                     static_cast<unsigned long long>(replays));
        std::fflush(stderr);
    }

    void emit_summary() noexcept {
        if (!stats_) return;
        char gpu_text[256]{};
        if (gpu_) {
            char us[3][32];
            bool healthy = true;
            for (std::size_t i = 0; i < gpu_->size(); ++i) {
                auto& ring = (*gpu_)[i];
                ring.drain_nonblocking();
                ring.release();
                healthy = healthy && ring.healthy();
                if (ring.samples()) std::snprintf(us[i], sizeof(us[i]), "%.3f", ring.mean_us());
                else std::strcpy(us[i], "n/a");
            }
            std::snprintf(gpu_text, sizeof(gpu_text), " gpu_us(st1=%s/n=%llu dr=%s/n=%llu st0=%s/n=%llu ok=%d)",
                          us[0], (*gpu_)[0].samples(), us[1], (*gpu_)[1].samples(), us[2], (*gpu_)[2].samples(), int(healthy));
        }
        const auto& s = *stats_;
        char acc_pct[32] = "n/a";
        if (s.offered) std::snprintf(acc_pct, sizeof(acc_pct), "%.3f", 100.0 * double(s.accepted) / double(s.offered));
        const double inv = s.timed_beats ? 1.0 / double(s.timed_beats) : 0.0;
        char wlen_text[96];
        if (s.wlen[3] > 0) {
            std::snprintf(wlen_text, sizeof(wlen_text), "%llu/%llu/%llu/%llu",
                          s.wlen[0], s.wlen[1], s.wlen[2], s.wlen[3]);
        } else {
            std::snprintf(wlen_text, sizeof(wlen_text), "%llu/%llu/%llu",
                          s.wlen[0], s.wlen[1], s.wlen[2]);
        }
        char drft2_text[48]{};
        if (s.drafts[4] > 0) {
            std::snprintf(drft2_text, sizeof(drft2_text), " drft2=%llu", s.drafts[4]);
        }
        std::fprintf(stderr, "[herd-bgen-prof] mode=%s slots=%d valid=%d beats=%llu timed_beats=%llu "
                             "offered=%llu accepted=%llu acc_pct=%s wlen=%s "
                             "drwb=%llu drbt=%llu drw2=%llu fb_dr=%llu%s "
                             "host_us(wait_st1=%.3f emit_keep=%.3f wait_dr=%.3f st0_enq=%.3f beat=%.3f)%s\n",
                     mode_, slots_, int(s.valid), s.beats, s.timed_beats, s.offered, s.accepted, acc_pct,
                     wlen_text, s.drafts[0], s.drafts[1], s.drafts[2], s.drafts[3], drft2_text,
                     s.host_us[0] * inv, s.host_us[1] * inv, s.host_us[2] * inv, s.host_us[3] * inv,
                     s.beat_us * inv, gpu_text);
        std::fflush(stderr);
    }

private:
    const char* mode_;
    int slots_;
    bool trace_;
    std::optional<Stats> stats_;
    std::optional<std::array<GpuSpanRing, 3>> gpu_;
};

} // namespace herd::grouped_moe::bgen_prof
