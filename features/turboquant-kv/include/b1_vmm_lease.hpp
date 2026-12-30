#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <engine.hpp>
#include <qwen4.hpp>
#include <qwen35.hpp>
#include <runtime.hpp>
#include <herd/env.hpp>

namespace herd::turbo_kv::b1_vmm {

struct B1VmmLease {
    int lent_to = -1;
    int64_t prefix_pos = 0;
    bool is_lent() const noexcept { return lent_to >= 1; }
};
using LeaseState = B1VmmLease;

// Chesterton fence #4: trivially-initialized atomic spinlock (never namespace std::mutex).
struct SpinLock {
    std::atomic<bool> locked{false};
    void lock() noexcept {
        while (locked.exchange(true, std::memory_order_acquire)) {
            while (locked.load(std::memory_order_relaxed)) {}
        }
    }
    void unlock() noexcept { locked.store(false, std::memory_order_release); }
};

struct SpinGuard {
    SpinLock& lock;
    explicit SpinGuard(SpinLock& l) noexcept : lock(l) { lock.lock(); }
    ~SpinGuard() { lock.unlock(); }
    SpinGuard(const SpinGuard&) = delete;
    SpinGuard& operator=(const SpinGuard&) = delete;
};

inline SpinLock& lease_lock() noexcept {
    static SpinLock l;
    return l;
}

inline std::unordered_map<const strata::poly::Engine*, B1VmmLease>& lease_table() {
    static auto* t = new std::unordered_map<const strata::poly::Engine*, B1VmmLease>();
    return *t;
}

inline bool enabled_by_env() noexcept {
    return true;
}

inline bool trace_enabled() noexcept {
    static const bool on = herd::seam_trace_enabled();
    return on;
}

inline B1VmmLease get_lease(const strata::poly::Engine* e) {
    SpinGuard g(lease_lock());
    const auto& tbl = lease_table();
    auto it = tbl.find(e);
    return it == tbl.end() ? B1VmmLease{} : it->second;
}

inline void set_lease(const strata::poly::Engine* e, int lent_to, int64_t prefix_pos) {
    SpinGuard g(lease_lock());
    auto& tbl = lease_table();
    if (lent_to < 1) {
        tbl.erase(e);
    } else {
        tbl[e] = B1VmmLease{lent_to, prefix_pos};
    }
}

inline void release_engine(const strata::poly::Engine* e) {
    if (!e) return;
    SpinGuard g(lease_lock());
    lease_table().erase(e);
}

using VmmSwapPlanesFn = void (*)(strata::poly::Engine*, int, int, bool);
using VmmUnmapSeqPlanesFn = void (*)(strata::poly::Engine*, int);
inline VmmSwapPlanesFn g_vmm_swap_planes = nullptr;
inline VmmUnmapSeqPlanesFn g_vmm_unmap_seq_planes = nullptr;
inline void set_vmm_plane_hooks(VmmSwapPlanesFn sw, VmmUnmapSeqPlanesFn un) noexcept {
    g_vmm_swap_planes = sw;
    g_vmm_unmap_seq_planes = un;
}

inline bool eligible(const strata::poly::Engine* cur) noexcept {
    if (!enabled_by_env() || !cur) return false;
    const bool is_q4 = dynamic_cast<const strata::poly::Qwen4*>(cur) != nullptr;
    const bool is_q35 = !is_q4 && dynamic_cast<const strata::poly::Qwen35*>(cur) != nullptr;
    if (!is_q4 && !is_q35) return false;
    if (cur->opt_.batch < 1 || !cur->vmm_ || !cur->opt_.kv_grow || cur->pool_on_) return false;
    if (cur->opt_.batch > 1 && !is_q4) return false;
    const size_t expected_seqs = size_t(cur->opt_.batch) + 1;
    if (cur->seqs_.size() != expected_seqs || cur->bound_ < 0 || cur->bound_ >= int(expected_seqs)) return false;
    const auto& bound_kv = cur->kv_;
    if (bound_kv.empty()) return false;
    for (int s = 0; s < int(expected_seqs); ++s) {
        if (s == cur->bound_) continue;
        const auto& skv = cur->seqs_[size_t(s)].kv;
        if (skv.size() != bound_kv.size()) return false;
        if (cur->seqs_[size_t(s)].bufs.size() != cur->bufs_.size()) return false;
    }
    size_t per_nonzero = 0;
    for (const auto& b : cur->bufs_) {
        if (b.per != 0) ++per_nonzero;
    }
    return per_nonzero == bound_kv.size();
}

struct DeviceGuard {
    int prev = -1;
    bool switched = false;
    explicit DeviceGuard(int target) {
        if (cudaGetDevice(&prev) == cudaSuccess && prev != target) {
            strata::poly::ck(cudaSetDevice(target), "b1_vmm_lease set device");
            switched = true;
        }
    }
    ~DeviceGuard() {
        if (switched && prev >= 0) (void)cudaSetDevice(prev);
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
};

struct HoldGuard {
    strata::poly::Engine* cur;
    int home;
    explicit HoldGuard(strata::poly::Engine* e) noexcept : cur(e), home(e->bound_) {}
    ~HoldGuard() { cur->hold(home); }
    HoldGuard(const HoldGuard&) = delete;
    HoldGuard& operator=(const HoldGuard&) = delete;
};

// Critical: Engine::drop_recordings() skips graphs with rec_made_[g] == rec_call_.
// Always bump ++cur->rec_call_ BEFORE drop_recordings() so every captured graph across
// active and parked sequences is destroyed before VMM virtual addresses swap or unmap.
inline void invalidate_graphs(strata::poly::Engine* cur) {
    ++cur->rec_call_;
    cur->drop_recordings();
    cur->trim_step_graphs(0, true);
    cur->clear_arch_graphs();
}

inline bool seq_has_mapped_kv(const strata::poly::Engine* cur, int seq) noexcept {
    if (!cur || seq < 0 || seq >= cur->sequences()) return false;
    if (seq == cur->bound_) {
        if (cur->kv_rows_ > 0) return true;
        for (const auto& k : cur->kv_) {
            if (k.mapped > 0) return true;
        }
        return false;
    }
    const auto& s = cur->seqs_[size_t(seq)];
    if (s.kv_rows > 0) return true;
    for (const auto& k : s.kv) {
        if (k.mapped > 0) return true;
    }
    return false;
}

inline void unmap_seq_kv(strata::poly::Engine* cur, int seq) {
    if (!cur || seq < 0 || seq >= cur->sequences()) return;
    DeviceGuard dev(cur->device_);
    if (cur->st_) {
        strata::poly::ck(cudaStreamSynchronize(strata::poly::cs(cur->st_)), "b1_vmm_unmap sync");
    }
    invalidate_graphs(cur);
    if (seq == cur->bound_) {
        for (auto& k : cur->kv_) {
            if (k.mapped > 0) cur->vmm_unmap(k, 0);
        }
        cur->kv_rows_ = 0;
        cur->kv_reach_ = 0;
    } else {
        auto& s = cur->seqs_[size_t(seq)];
        for (auto& k : s.kv) {
            if (k.mapped > 0) cur->vmm_unmap(k, 0);
        }
        s.kv_rows = 0;
        s.kv_reach = 0;
    }
    if (g_vmm_unmap_seq_planes) g_vmm_unmap_seq_planes(cur, seq);
}

inline void swap_kv_slabs(strata::poly::Engine* cur, int a, int b, bool unmap_target_first) {
    if (!cur || a == b || a < 0 || b < 0 || a >= cur->sequences() || b >= cur->sequences()) return;
    DeviceGuard dev(cur->device_);
    HoldGuard hold_guard(cur);
    cur->hold(a);
    if (cur->st_) {
        strata::poly::ck(cudaStreamSynchronize(strata::poly::cs(cur->st_)), "b1_vmm_swap sync");
    }
    invalidate_graphs(cur);
    auto& sb = cur->seqs_[size_t(b)];
    if (unmap_target_first) {
        for (auto& k : sb.kv) {
            if (k.mapped > 0) cur->vmm_unmap(k, 0);
        }
        sb.kv_rows = 0;
        sb.kv_reach = 0;
    }
    if (g_vmm_swap_planes) g_vmm_swap_planes(cur, a, b, unmap_target_first);
    std::swap(cur->kv_, sb.kv);
    std::swap(cur->kv_rows_, sb.kv_rows);
    std::swap(cur->kv_reach_, sb.kv_reach);
    const size_t n_buf = std::min(cur->bufs_.size(), sb.bufs.size());
    for (size_t i = 0; i < n_buf; ++i) {
        if (cur->bufs_[i].per != 0) {
            std::swap(cur->bufs_[i].p, sb.bufs[i].p);
        }
    }
    cur->again_ = 0;
    cur->alloc_caches();
    cur->again_ = SIZE_MAX;
}

inline void copy_kv_prefix_from_seq(strata::poly::Engine* cur, int src, int dst, int64_t rows) {
    if (!cur || src == dst || rows <= 0) return;
    if (src < 0 || src >= cur->sequences() || dst < 0 || dst >= cur->sequences()) return;
    DeviceGuard dev(cur->device_);
    HoldGuard hold_guard(cur);
    cur->hold(src);
    if (cur->kv_rows_ < rows) {
        throw std::logic_error(
            "b1_vmm_lease: copy_kv_prefix_from_seq src has fewer mapped rows than requested");
    }
    const std::vector<strata::poly::Engine::Buf> src_bufs = cur->bufs_;
    cur->hold(dst);
    cur->cover(rows);
    if (cur->kv_rows_ < rows) {
        throw std::runtime_error(
            "b1_vmm_lease: copy_kv_prefix_from_seq dst cover mapped fewer rows than requested");
    }
    const size_t n_buf = std::min(cur->bufs_.size(), src_bufs.size());
    for (size_t i = 0; i < n_buf; ++i) {
        const auto& b = src_bufs[i];
        if (b.per == 0) continue;
        const size_t bytes = size_t((rows + b.per - 1) / b.per) * b.bytes;
        if (bytes > 0) {
            strata::poly::ck(
                cudaMemcpyAsync(cur->bufs_[i].p, b.p, bytes,
                                cudaMemcpyDeviceToDevice, strata::poly::cs(cur->st_)),
                "b1_vmm_lease copy_kv_prefix");
        }
    }
    if (cur->st_) {
        strata::poly::ck(cudaStreamSynchronize(strata::poly::cs(cur->st_)),
                         "b1_vmm_lease copy_kv_prefix sync");
    }
}

template <class PreSwapFn, class OnRankCopiedFn>
inline bool try_copy_seq_move(strata::poly::Engine* base, int from, int to,
                              PreSwapFn&& pre_swap, OnRankCopiedFn&& on_rank_copied) {
    if (!base || from == to) return false;
    const bool forward = (from == 0 && to >= 1 && to < base->sequences());
    const bool reverse_b1 = (base->opt_.batch == 1 && from == 1 && to == 0);
    if (base->opt_.batch > 1 && from >= 1) {
        // Multi-slot copy from a live slot must not steal `from`. Clear seq 0's lease
        // if the destination overwrites seq 0 or overwrites the currently-lent slot `to`.
        for (strata::poly::Engine* cur = base; cur != nullptr; cur = cur->next_.get()) {
            if (!eligible(cur)) continue;
            if (to == 0 || get_lease(cur).lent_to == to) {
                set_lease(cur, -1, 0);
            }
        }
        return false;
    }
    if (!forward && !reverse_b1) return false;

    for (strata::poly::Engine* cur = base; cur != nullptr; cur = cur->next_.get()) {
        if (!eligible(cur) || cur->win_ > 0) return false;
        if (reverse_b1 && get_lease(cur).lent_to != 1) return false;
    }

    for (strata::poly::Engine* cur = base; cur != nullptr; cur = cur->next_.get()) {
        DeviceGuard dev(cur->device_);
        const LeaseState st = get_lease(cur);
        int new_lent_to = st.lent_to;
        int64_t new_prefix_pos = st.prefix_pos;
        int64_t pos = 0;
        {
            HoldGuard hold_guard(cur);
            cur->hold(from);
            pos = cur->pos_;

            if (forward) {
                if (!st.is_lent()) {
                    pre_swap(cur, from, pos);
                    swap_kv_slabs(cur, 0, to, /*unmap_target_first=*/true);
                    new_lent_to = to;
                    new_prefix_pos = pos;
                } else if (st.lent_to == to) {
                    if (pos > st.prefix_pos) {
                        throw std::logic_error(
                            "b1_vmm_lease: copy_seq(0,to) pos exceeds lent prefix_pos");
                    }
                    // Identical/shorter repeat prompt on the same slot: `to` already holds valid causal KV [0, pos).
                    if (cur->st_) {
                        strata::poly::ck(cudaStreamSynchronize(strata::poly::cs(cur->st_)),
                                         "b1_vmm_repeat sync");
                    }
                    invalidate_graphs(cur);
                    new_lent_to = to;
                    new_prefix_pos = st.prefix_pos;
                } else {
                    // batch > 1: seq 0's KV was lent to another live slot `st.lent_to` (!= to).
                    // Preserve `st.lent_to` (its [0, prefix_pos) cold KV was already flushed prior to the
                    // original 0->lent_to swap; do NOT flush lent_to's newer hot-tail over [0, pos)),
                    // unmap any stale pages on `to`, and copy [0, pos) directly from `st.lent_to` -> `to`.
                    if (pos > st.prefix_pos) {
                        throw std::logic_error(
                            "b1_vmm_lease: copy_seq(0,to) pos exceeds lent prefix_pos");
                    }
                    if (seq_has_mapped_kv(cur, to)) {
                        unmap_seq_kv(cur, to);
                    }
                    copy_kv_prefix_from_seq(cur, st.lent_to, to, pos);
                    invalidate_graphs(cur);
                    new_lent_to = st.lent_to;
                    new_prefix_pos = st.prefix_pos;
                }
            } else {
                pre_swap(cur, from, pos);
                swap_kv_slabs(cur, 1, 0, /*unmap_target_first=*/true);
                new_lent_to = -1;
                new_prefix_pos = 0;
            }

            // cur->bound_ is still `from`; copy only per==0 buffers (idx_raw_ring) + recurrent state_.
            const std::vector<strata::poly::Engine::Buf> src_bufs = cur->bufs_;
            const float* src_state = cur->state_;
            const auto src_images = cur->images_;
            cur->hold(to);
            for (size_t i = 0; i < cur->bufs_.size(); ++i) {
                const auto& b = src_bufs[i];
                if (b.per == 0 && b.bytes > 0) {
                    strata::poly::ck(
                        cudaMemcpyAsync(cur->bufs_[i].p, b.p, b.bytes,
                                        cudaMemcpyDeviceToDevice, strata::poly::cs(cur->st_)),
                        "b1_vmm_lease copy_seq per=0");
                }
            }
            if (cur->state_n_ > 0 && cur->state_ && src_state) {
                strata::poly::ck(
                    cudaMemcpyAsync(cur->state_, src_state, cur->state_n_ * sizeof(float),
                                    cudaMemcpyDeviceToDevice, strata::poly::cs(cur->st_)),
                    "b1_vmm_lease copy_seq state");
            }
            if (cur->st_) {
                strata::poly::ck(cudaStreamSynchronize(strata::poly::cs(cur->st_)),
                                 "b1_vmm_lease copy_seq sync");
            }
            cur->pos_ = pos;
            cur->images_ = src_images;
            ++cur->images_set_;
            cur->ahead_pos_ = -1;
            cur->on_copy_seq(from, to);
        }

        set_lease(cur, new_lent_to, new_prefix_pos);

        if (trace_enabled()) {
            std::fprintf(stderr,
                         "[herd] b1_vmm_lease: dev=%d copy_seq(%d->%d) pos=%lld lent_to=%d\n",
                         cur->device_, from, to, static_cast<long long>(pos), new_lent_to);
        }
        on_rank_copied(cur);
    }
    return true;
}

template <class OnSwapFn>
inline bool reclaim_on_cover(strata::poly::Engine* cur, OnSwapFn&& on_swapped) {
    if (!eligible(cur) || cur->bound_ != 0) return false;
    const LeaseState st = get_lease(cur);
    if (!st.is_lent()) return false;
    if (cur->opt_.batch == 1) {
        if (cur->pos_ <= st.prefix_pos) {
            swap_kv_slabs(cur, 1, 0, /*unmap_target_first=*/true);
        } else {
            unmap_seq_kv(cur, 1);
        }
        set_lease(cur, -1, 0);
        if (trace_enabled()) {
            std::fprintf(stderr,
                         "[herd] b1_vmm_lease: dev=%d cover reclaim pos=%lld prefix=%lld\n",
                         cur->device_, static_cast<long long>(cur->pos_),
                         static_cast<long long>(st.prefix_pos));
        }
        on_swapped(cur);
        return true;
    }
    // batch > 1: never steal or unmap live slot `st.lent_to`.
    if (cur->pos_ > st.prefix_pos) {
        throw std::logic_error(
            "b1_vmm_lease: reclaim_on_cover seq 0 pos exceeds lent prefix_pos");
    }
    set_lease(cur, -1, 0);
    if (cur->pos_ <= 0) {
        return false;
    }
    copy_kv_prefix_from_seq(cur, st.lent_to, 0, cur->pos_);
    if (trace_enabled()) {
        std::fprintf(stderr,
                     "[herd] b1_vmm_lease: dev=%d cover materialize seq0<-seq%d pos=%lld prefix=%lld\n",
                     cur->device_, st.lent_to, static_cast<long long>(cur->pos_),
                     static_cast<long long>(st.prefix_pos));
    }
    on_swapped(cur);
    return true;
}

template <class OnSwapFn>
inline void reclaim_on_load_state(strata::poly::Engine* base, int64_t pos, OnSwapFn&& on_swapped) {
    for (strata::poly::Engine* cur = base; cur != nullptr; cur = cur->next_.get()) {
        if (!eligible(cur) || cur->bound_ != 0) continue;
        const LeaseState st = get_lease(cur);
        if (!st.is_lent()) continue;
        if (cur->opt_.batch == 1) {
            if (pos <= st.prefix_pos) {
                swap_kv_slabs(cur, 1, 0, /*unmap_target_first=*/true);
            } else {
                unmap_seq_kv(cur, 1);
            }
            set_lease(cur, -1, 0);
            if (trace_enabled()) {
                std::fprintf(stderr,
                             "[herd] b1_vmm_lease: dev=%d load_state reclaim pos=%lld prefix=%lld\n",
                             cur->device_, static_cast<long long>(pos),
                             static_cast<long long>(st.prefix_pos));
            }
            on_swapped(cur);
        } else {
            set_lease(cur, -1, 0);
            if (pos <= 0 || pos > st.prefix_pos) continue;
            copy_kv_prefix_from_seq(cur, st.lent_to, 0, pos);
            if (trace_enabled()) {
                std::fprintf(stderr,
                             "[herd] b1_vmm_lease: dev=%d load_state materialize seq0<-seq%d pos=%lld prefix=%lld\n",
                             cur->device_, st.lent_to, static_cast<long long>(pos),
                             static_cast<long long>(st.prefix_pos));
            }
            on_swapped(cur);
        }
    }
}

template <class OnSwapFn>
inline void release_on_reset(strata::poly::Engine* base, OnSwapFn&& on_swapped) {
    for (strata::poly::Engine* cur = base; cur != nullptr; cur = cur->next_.get()) {
        if (!eligible(cur)) continue;
        const LeaseState st = get_lease(cur);
        if (cur->opt_.batch == 1) {
            if (!st.is_lent()) continue;
            // Reclaim seq 1's already-mapped VMM slabs onto seq 0 (which holds 0 mapped slabs while lent)
            // instead of unmapping them: avoids ROCm's ~10-21s per-buffer address-free + amdgpu 100ms
            // free-wait cycle on disjoint turns while keeping peak mapped VRAM at 1.0x and letting
            // upstream Session::generate() -> engine.trim_kv(n) trim excess slabs when experts need VRAM.
            swap_kv_slabs(cur, 1, 0, /*unmap_target_first=*/true);
            set_lease(cur, -1, 0);
            if (trace_enabled()) {
                std::fprintf(stderr,
                             "[herd] b1_vmm_lease: dev=%d reset release bound=%d\n",
                             cur->device_, cur->bound_);
            }
            on_swapped(cur);
        } else {
            if (cur->bound_ == 0) {
                if (st.is_lent()) set_lease(cur, -1, 0);
            } else {
                if (st.lent_to == cur->bound_) set_lease(cur, -1, 0);
                if (seq_has_mapped_kv(cur, cur->bound_)) {
                    unmap_seq_kv(cur, cur->bound_);
                    if (trace_enabled()) {
                        std::fprintf(stderr,
                                     "[herd] b1_vmm_lease: dev=%d reset unmap seq=%d\n",
                                     cur->device_, cur->bound_);
                    }
                    // No VMM slabs were swapped (vmm_unmap preserves m.base); do NOT call
                    // on_swapped(cur), which on MUSA assumes a 1->0 swap when bound_ == 1.
                }
            }
        }
    }
}

inline int save_source_seq(const strata::poly::Engine* cur, int64_t first, int64_t n) {
    if (!cur) return 0;
    if (!eligible(cur) || cur->bound_ != 0) return cur->bound_;
    const LeaseState st = get_lease(cur);
    if (!st.is_lent()) return cur->bound_;
    if (first + n <= st.prefix_pos) return st.lent_to;
    throw std::runtime_error(
        "b1_vmm_lease: save_card_rows requested rows beyond lent prefix_pos");
}

inline void validate_batch_step(strata::poly::Engine* base, const int* seqs, int n) {
    if (!base || !seqs || n <= 0) return;
    for (strata::poly::Engine* cur = base; cur != nullptr; cur = cur->next_.get()) {
        if (!eligible(cur)) continue;
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            if (s < 0 || s >= cur->sequences()) continue;
            const int64_t pos = (s == cur->bound_) ? cur->pos_ : cur->seqs_[size_t(s)].pos;
            const int64_t kvr = (s == cur->bound_) ? cur->kv_rows_ : cur->seqs_[size_t(s)].kv_rows;
            if (pos > 0 && kvr < pos) {
                throw std::runtime_error(
                    "b1_vmm_lease: batch step attempted on sequence " + std::to_string(s) +
                    " with unmapped KV rows (pos=" + std::to_string(pos) +
                    ", kv_rows=" + std::to_string(kvr) + ")");
            }
        }
    }
}

}  // namespace herd::turbo_kv::b1_vmm
