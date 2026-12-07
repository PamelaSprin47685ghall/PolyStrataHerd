#pragma once
#include "bfla_ink_gpu.hpp"
#include <memory>

namespace herd::vmm { class VmmKvPlane; }

namespace herd::hachi_ink {
using bfla_ink::Visit;
using bfla_ink::Result;
struct Policy { int rank, exact_rows, recent_rows; float max_relative_residual = 0.f; };
// Archive is a rebuild recipe. The owner restores native K/V first and supplies
// the same committed prefix; device addresses and graph state are never saved.
struct Snapshot { Visit visit; Policy policy; int kv_heads; };
class Bank {
public:
    // Stream is non-null and outlives the bank. Owner serializes callbacks,
    // destroys graph executables before retirement, and retires before teardown.
    // Borrowed planes must remain mapped and immutable until retirement.
    explicit Bank(cudaStream_t stream, bool borrow_values = false, bool borrow_exact_keys = false);
    ~Bank();
    Bank(const Bank&) = delete;
    Bank& operator=(const Bank&) = delete;
    Result on_commit(const Visit&, const bfla_ink::Attention&, bool is_swa, Policy);
    // Publish a committed tail without changing the sealed prefix.
    Result advance(const Visit&);
    Result on_rollback(const Visit&, std::uint64_t keep_pos);
    Result on_image_change(const Visit&);
    Result on_reset();
    Result save(const Visit&, Snapshot&) const;
    Result load(const Visit&, const Snapshot&, const bfla_ink::Attention&, bool is_swa);
    Result copy_seq(const Visit&, const Bank& source, const Visit& source_visit,
                    const bfla_ink::Attention&, bool is_swa);
    // Both native planes contain contiguous FP32 rows from absolute position 0.
    // Owner quiesces all other users and retains a way to restore evicted rows.
    Result punch_native(const Visit&, vmm::VmmKvPlane& keys, vmm::VmmKvPlane& values,
                        std::size_t& bytes);
    std::size_t mapped_bytes() const noexcept;
    Result acquire_graph(std::uint64_t epoch);
    Result retire_graph(std::uint64_t epoch);
    // Query interval must end at or before the exclusive committed frontier.
    // Crossing it returns invalid without enqueueing attention.
    Result attend(const Visit&, const bfla_ink::Attention&, bool is_swa,
                  std::uint64_t graph_epoch = 0);
    // The owner supplies a graph's live cursor via device_positions, after
    // writing the live tail on this stream. Recording does not publish KV.
    Result attend_graph_tail(const Visit&, const bfla_ink::Attention&, std::uint64_t graph_epoch);
private:
    Result attend_impl(const Visit&, const bfla_ink::Attention&, bool is_swa, std::uint64_t epoch, bool graph_tail);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
