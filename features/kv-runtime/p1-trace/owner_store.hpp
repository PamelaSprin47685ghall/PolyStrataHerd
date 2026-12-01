#pragma once

#include <saw/gpu.hpp>
#include <saw/fine_key_gpu.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace herd::kv::p1 {

// An experimental, synchronous, single-layer packed store on a single GPU
// compute stream. No native cache bytes are read or written here. The caller
// must bypass native store and attend for this layer and must not consume
// output after an error. Single producer; no copying, graph, reset, restore,
// eviction, rewind, or switching GPU/stream. Destroy on owning GPU.
class SawOwnerStore final {
public:
    static constexpr std::size_t max_rows = 128;
    static constexpr std::size_t kv_heads = 2;
    static constexpr std::size_t query_heads = 16;
    static constexpr std::size_t channels = herd::saw::gpu::channels;
    static constexpr std::size_t kv_width = kv_heads * channels;
    static constexpr std::size_t query_width = query_heads * channels;
    static constexpr std::size_t packed_bytes =
        2 * kv_heads * max_rows * (herd::saw::gpu::code_bytes + sizeof(std::uint16_t));

    SawOwnerStore() = default;
    SawOwnerStore(const SawOwnerStore&) = delete;
    SawOwnerStore& operator=(const SawOwnerStore&) = delete;
    SawOwnerStore(SawOwnerStore&&) = delete;
    SawOwnerStore& operator=(SawOwnerStore&&) = delete;
    ~SawOwnerStore() {
        if (q8_key_) (void)hipFree(q8_key_);
        if (fine_) (void)hipFree(fine_);
        if (q8_) (void)hipFree(q8_);
        if (storage_) (void)hipFree(storage_);
        if (statuses_) (void)hipHostFree(statuses_);
    }

    std::size_t rows() const noexcept { return rows_; }

    struct ExactQ8View {
        const std::int8_t* key_codes = nullptr;
        const std::uint16_t* key_scales = nullptr;
        const std::int8_t* value_codes = nullptr;
        const std::uint16_t* value_scales = nullptr;
        std::size_t rows = 0;
    };
    ExactQ8View exact_q8_view() const noexcept { return q8_view(rows_); }

    struct FineKeyQ8View {
        herd::saw::gpu::ConstFineKeyRows keys[kv_heads]{};
        const std::int8_t* value_codes = nullptr;
        const std::uint16_t* value_scales = nullptr;
        std::size_t rows = 0;
    };
    FineKeyQ8View fine_key_q8_view() const noexcept { return fine_view(rows_); }

    using Q8Write = hipError_t (*)(const float*,std::int8_t*,std::uint16_t*,std::size_t,std::size_t,hipStream_t) noexcept;

    // This guard alone lends the provisional prefix to the selected
    // reader. Any abandonment poisons the store: bytes beyond the old
    // accepted length may already have been touched, and this diagnostic
    // has no rollback/recovery operation. No view may outlive the guard
    // (nor overlap a later use of this layer's GPU backing). Its caller
    // fences any external read on the owning stream, even on error.
    class PreparedAppend final {
    public:
        explicit PreparedAppend(SawOwnerStore& store) noexcept : store_(store) {}
        PreparedAppend(const PreparedAppend&) = delete;
        PreparedAppend& operator=(const PreparedAppend&) = delete;
        PreparedAppend(PreparedAppend&&) = delete;
        PreparedAppend& operator=(PreparedAppend&&) = delete;
        ~PreparedAppend() {
            if (prepared_) {
                store_.poisoned_ = true;
                store_.pending_ = 0;
            }
        }

        template<bool Q8V = false, bool FineKey = false, bool Q8Key = false>
        hipError_t prepare(std::size_t start,std::size_t count,const float* k,const float* v,const float* q,
                           float* out,hipStream_t stream,bool rotate_values = false,Q8Write write_q8 = nullptr) noexcept {
            if (prepared_) return hipErrorInvalidValue;
            const auto result = store_.prepare_attend<Q8V,FineKey,Q8Key>(
                start,count,k,v,q,out,stream,rotate_values,write_q8);
            prepared_ = result == hipSuccess;
            return result;
        }

        ExactQ8View exact_q8_view() const noexcept {
            return prepared_ ? store_.q8_view(store_.rows_+store_.pending_) : ExactQ8View{};
        }
        FineKeyQ8View fine_key_q8_view() const noexcept {
            return prepared_ ? store_.fine_view(store_.rows_+store_.pending_) : FineKeyQ8View{};
        }
        // Dense diagnostic can publish a pair from one owner dispatch.
        // Validate both transactions before either mutation; publish is
        // no-throw, and the caller is the single-threaded owner.
        hipError_t commit(PreparedAppend* secondary = nullptr) noexcept {
            if (!prepared_ || (secondary && (!secondary->prepared_ || &secondary->store_ == &store_ ||
                    secondary->store_.rows_ != store_.rows_ || secondary->store_.pending_ != store_.pending_ ||
                    secondary->store_.stream_ != store_.stream_ || secondary->store_.device_id_ != store_.device_id_)))
                return hipErrorInvalidValue;
            publish();
            if (secondary) secondary->publish();
            return hipSuccess;
        }
    private:
        void publish() noexcept {
            store_.rows_ += store_.pending_;
            store_.rotated_ = store_.pending_rotated_;
            store_.pending_ = 0;
            prepared_ = false;
        }
        SawOwnerStore& store_;
        bool prepared_ = false;
    };

    // Convenience path when the SAW read itself is the only selected
    // reader, with no additional fallible work before publication.
    template<bool Q8V = false, bool FineKey = false, bool Q8Key = false>
    hipError_t append_attend(std::size_t start,std::size_t count,const float* k,const float* v,const float* q,
                            float* out,hipStream_t stream,bool rotate_values = false,Q8Write write_q8 = nullptr) noexcept {
        PreparedAppend append(*this);
        const auto result = append.prepare<Q8V,FineKey,Q8Key>(start,count,k,v,q,out,stream,rotate_values,write_q8);
        return result == hipSuccess ? append.commit() : result;
    }

private:
    ExactQ8View q8_view(std::size_t rows) const noexcept {
        if (poisoned_ || !q8_ || !q8_key_ || !rows) return {};
        return {q8_key_->codes,q8_key_->scales,q8_->codes,q8_->scales,rows};
    }

    FineKeyQ8View fine_view(std::size_t rows) const noexcept {
        if (poisoned_ || !q8_ || !fine_ || !rows) return {};
        FineKeyQ8View view;
        for (std::size_t h=0; h<kv_heads; ++h)
            view.keys[h] = {fine_->heads[h].codes[0],fine_->heads[h].scales[0],rows};
        view.value_codes = q8_->codes;
        view.value_scales = q8_->scales;
        view.rows = rows;
        return view;
    }

    // Contiguous device pointers laid out [token][head][256] and disjoint
    // output. Keys and queries are normalized and already have RoPE applied.
    // Values are projected but not rotated. An unrecorded, bounded append
    // computes each query using prefix [0, start+t] including self, and no
    // future positions, even though the whole input block is encoded first.
    // The optional hybrid uses the exact pinned Qwen35 Q8 value writer on
    // separate backing; invoking it is not a native full-attention write.
    template<bool Q8V, bool FineKey, bool Q8Key>
    hipError_t prepare_attend(std::size_t start, std::size_t count, const float* post_rope_k,
        const float* projected_v, const float* post_rope_q, float* output,
        hipStream_t stream, bool rotate_values = false, Q8Write write_q8 = nullptr) noexcept {
        namespace gpu = herd::saw::gpu;
        static_assert((!FineKey && !Q8Key) || (Q8V && (FineKey != Q8Key)),
                      "alternative K layout requires Q8 V");
        if (poisoned_ || pending_ || (Q8V && (!write_q8 || rotate_values)) || (rows_ && (bool(q8_) != Q8V || bool(fine_) != FineKey ||
                       bool(q8_key_) != Q8Key)) ||
            (rows_ && rotate_values != rotated_) || start != rows_ || start >= max_rows ||
            !count || count > max_rows - start ||
            !overlap_safe(post_rope_k, projected_v, post_rope_q, output, count))
            return hipErrorInvalidValue;
        int device = -1;
        auto err = hipGetDevice(&device);
        if (err != hipSuccess) return err;
        if (storage_ && (device_id_ != device || stream_ != stream)) return hipErrorInvalidValue;
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        err = hipStreamIsCapturing(stream, &capture);
        if (err != hipSuccess) return err;
        if (capture != hipStreamCaptureStatusNone) return hipErrorInvalidValue;
        if (!storage_) {
            err = hipHostMalloc(&statuses_, sizeof(Verification));
            if (err != hipSuccess) return err;
            err = hipMalloc(&storage_, sizeof(Device));
            if (err != hipSuccess) {
                (void)hipHostFree(statuses_);
                statuses_ = nullptr;
                return err;
            }
            device_id_ = device;
            stream_ = stream;
        }

        if constexpr (FineKey) {
            if (!fine_) {
                err = hipMalloc(&fine_,sizeof(FineKeyCache));
                if (err != hipSuccess) return err;
            }
        }

        if constexpr (Q8Key) {
            if (!q8_key_) {
                err = hipMalloc(&q8_key_,sizeof(Q8Values));
                if (err != hipSuccess) return err;
            }
        }

        const auto status_ok = [](gpu::Status x) { return x == gpu::Status::ok; };
        if constexpr (Q8V) {
            if (!q8_) {
                err = hipMalloc(&q8_,sizeof(Q8Values));
                if (err != hipSuccess) return err;
            }
            // The pinned encoder has no nonfinite status, so verify its
            // source on the same stream before any packed payload is used.
            const auto checked_write = [&](const float* data,Q8Values* dest) {
                auto* const verified = storage_->verification.encode[1][0];
                auto rc = gpu::validate_finite_rows(data,count,kv_width,verified,stream);
                if (rc == hipSuccess)
                    rc = hipMemcpyAsync(statuses_->encode[1][0],verified,count*sizeof(*verified),
                                         hipMemcpyDeviceToHost,stream);
                const auto sync = hipStreamSynchronize(stream);
                if (rc != hipSuccess) return rc;
                if (sync != hipSuccess) return sync;
                if (!std::all_of(statuses_->encode[1][0],statuses_->encode[1][0]+count,status_ok))
                    return hipErrorInvalidValue;
                return write_q8(data,dest->codes,dest->scales,start,count,stream);
            };
            err = checked_write(projected_v,q8_);
            if constexpr (Q8Key)
                if (err == hipSuccess) err = checked_write(post_rope_k,q8_key_);
        }

        const float* source[] = {post_rope_k, projected_v};
        for (std::size_t side = 0; side < (Q8Key ? 0u : Q8V ? 1u : 2u) && err == hipSuccess; ++side) {
            for (std::size_t h = 0; h < kv_heads && err == hipSuccess; ++h) {
                auto& dest = storage_->packed[side][h];
                const auto stride = channels * sizeof(float);
                // Gather token-major heads into one contiguous encode input.
                // The same staging is recycled only on the producer stream.
                err = hipMemcpy2DAsync(storage_->stage, stride, source[side] + h * channels,
                                      kv_heads * stride, stride, count,
                                      hipMemcpyDeviceToDevice, stream);
                if (err == hipSuccess) {
                    auto* const status = storage_->verification.encode[side][h];
                    if constexpr (FineKey)
                        err = gpu::encode_fine_key_g64(storage_->stage,
                            {fine_->heads[h].codes[start],fine_->heads[h].scales[start],count},status,stream);
                    else
                        err = gpu::encode(storage_->stage,
                            {dest.codes[start],dest.scales+start,count},side == 0 || rotate_values,status,stream);
                }
            }
        }

        if constexpr (Q8V) {
            if (err == hipSuccess) {
                const auto total = start+count;
                using KeyRows = std::conditional_t<Q8Key,herd::saw::diagnostic::PolyQ8ValueHead,
                    std::conditional_t<FineKey,gpu::ConstFineKeyRows,gpu::ConstRows>>;
                KeyRows keys[kv_heads];
                herd::saw::diagnostic::PolyQ8ValueHead values[kv_heads];
                for (std::size_t h=0; h<kv_heads; ++h) {
                    if constexpr (Q8Key)
                        keys[h] = {q8_key_->codes+h*channels,q8_key_->scales+h*(channels/32),
                                   kv_width,kv_width/32,total};
                    else if constexpr (FineKey)
                        keys[h] = {fine_->heads[h].codes[0],fine_->heads[h].scales[0],total};
                    else {
                        const auto& k = storage_->packed[0][h];
                        keys[h] = {k.codes[0],k.scales,total};
                    }
                    values[h] = {q8_->codes+h*channels,q8_->scales+h*(channels/32),
                                 kv_width,kv_width/32,total};
                }
                if constexpr (Q8Key)
                    err = gpu::attend_span_q8_q8(post_rope_q,keys,values,kv_heads,query_heads,
                        start,count,output,&storage_->verification.attend[0][0],stream);
                else if constexpr (FineKey)
                    err = gpu::attend_span_fine_key_g64_q8_v(post_rope_q,keys,values,kv_heads,query_heads,
                        start,count,output,&storage_->verification.attend[0][0],stream);
                else
                    err = gpu::attend_span_s4_q8_v(post_rope_q,keys,values,kv_heads,query_heads,start,count,
                        output,&storage_->verification.attend[0][0],stream);
            }
        } else {
            for (std::size_t t = 0; t < count && err == hipSuccess; ++t) {
                const auto prefix = start + t + 1;
                for (std::size_t qh = 0; qh < query_heads && err == hipSuccess; ++qh) {
                    const auto h = qh / (query_heads / kv_heads);
                    const auto& k = storage_->packed[0][h];
                    const auto& v = storage_->packed[1][h];
                    const auto offset = t * query_width + qh * channels;
                    err = gpu::attend(post_rope_q + offset,
                        {k.codes[0], k.scales, prefix}, {v.codes[0], v.scales, prefix}, prefix,
                        rotate_values, output + offset, &storage_->verification.attend[t][qh], stream);
                }
            }
        }

        if (err == hipSuccess)
            err = hipMemcpyAsync(statuses_, &storage_->verification, sizeof(Verification),
                                 hipMemcpyDeviceToHost, stream);
        // Fence even on a launch error: a previous kernel may still refer to
        // caller scratch or the partially written rows. Never retry a dirty
        // transaction, expose a failed prefix, or fall back to native Q8.
        const auto sync = hipStreamSynchronize(stream);
        if (err != hipSuccess) { poisoned_ = true; return err; }
        if (sync != hipSuccess) { poisoned_ = true; return sync; }
        for (std::size_t side=0; side<(Q8Key ? 0u : Q8V ? 1u : 2u); ++side)
            for (const auto& head : statuses_->encode[side])
                if (!std::all_of(head, head + count, status_ok)) {
                    poisoned_ = true;
                    return hipErrorInvalidValue;
                }
        for (std::size_t t = 0; t < count; ++t)
            if (!std::all_of(statuses_->attend[t], statuses_->attend[t] + query_heads, status_ok)) {
                poisoned_ = true;
                return hipErrorInvalidValue;
            }
        pending_rotated_ = rotate_values;
        pending_ = count;
        return hipSuccess;
    }

    struct Packed {
        std::uint8_t codes[max_rows][herd::saw::gpu::code_bytes];
        std::uint16_t scales[max_rows];
    };
    struct Verification {
        herd::saw::gpu::Status encode[2][kv_heads][max_rows];
        herd::saw::gpu::Status attend[max_rows][query_heads];
    };
    struct FineKeyCache {
        struct Head {
            std::uint8_t codes[max_rows][herd::saw::gpu::code_bytes];
            std::uint16_t scales[max_rows][channels/64];
        };
        Head heads[kv_heads];
    };
    struct Q8Values {
        std::int8_t codes[max_rows*kv_width];
        std::uint16_t scales[max_rows*(kv_width/32)];
    };
    struct Device {
        Packed packed[2][kv_heads];
        float stage[max_rows * channels];
        Verification verification;
    };
    static_assert(sizeof(Packed) * 2 * kv_heads == packed_bytes);

    static bool overlap_safe(const float* k, const float* v, const float* q, float* output,
                             std::size_t count) noexcept {
        const auto begin = [](const float* p) { return reinterpret_cast<std::uintptr_t>(p); };
        const auto out = begin(output);
        const std::size_t output_bytes = count * query_width * sizeof(float);
        if (!out || out % alignof(float) || std::uintptr_t(-1) - out < output_bytes) return false;
        const auto check = [&](const float* p, std::size_t width) {
            auto in = begin(p);
            const std::size_t bytes = count * width * sizeof(float);
            return in && in % alignof(float) == 0 && std::uintptr_t(-1) - in >= bytes &&
                   (in + bytes <= out || out + output_bytes <= in);
        };
        return check(k, kv_width) && check(v, kv_width) && check(q, query_width);
    }

    Device* storage_ = nullptr;
    Q8Values* q8_ = nullptr;
    Q8Values* q8_key_ = nullptr;
    FineKeyCache* fine_ = nullptr;
    Verification* statuses_ = nullptr;
    hipStream_t stream_ = nullptr;
    std::size_t rows_ = 0, pending_ = 0;
    int device_id_ = -1;
    bool poisoned_ = false, rotated_ = false, pending_rotated_ = false;
};
}  // namespace herd::kv::p1
