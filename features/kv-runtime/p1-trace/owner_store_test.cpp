// Host seam test, intentionally not linked to HIP. Build:
// clang++ -std=c++17 -D__HIP_PLATFORM_AMD__ -isystem "$ROCM_PATH/include"
//   -Ifeatures/saw-int4/include features/kv-runtime/p1-trace/owner_store_test.cpp -o /tmp/owner-store-test
#include "owner_store.hpp"

#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef NDEBUG
#error owner_store_test.cpp must be built with assertions
#endif

using Store = herd::kv::p1::SawOwnerStore;
namespace gpu = herd::saw::gpu;

namespace {
int active_device = 0;
bool capturing = false, bad_encode = false, bad_attend = false, fail_copy = false;
int fences = 0, live_allocations = 0, q8_writes = 0;
bool bad_q8_source = false;
std::vector<std::size_t> observed_prefixes;

hipError_t allocate(void** p, std::size_t n) {
    *p = std::malloc(n);
    if (!*p) return hipErrorOutOfMemory;
    ++live_allocations;
    return hipSuccess;
}
hipError_t release(void* p) {
    if (p) --live_allocations;
    std::free(p);
    return hipSuccess;
}
hipError_t fake_q8_write(const float* v,std::int8_t* codes,std::uint16_t* scales,
                         std::size_t start,std::size_t count,hipStream_t) noexcept {
    ++q8_writes;
    for (std::size_t t=0; t<count; ++t)
        for (std::size_t h=0; h<Store::kv_heads; ++h) {
            codes[(start+t)*Store::kv_width+h*Store::channels] =
                static_cast<std::int8_t>(v[t*Store::kv_width+h*Store::channels]);
            scales[(start+t)*(Store::kv_width/32)+h*(Store::channels/32)] = 3;
        }
    return hipSuccess;
}
}  // namespace

hipError_t hipMalloc(void** p, std::size_t n) { return allocate(p, n); }
hipError_t hipHostMalloc(void** p, std::size_t n, unsigned) { return allocate(p, n); }
hipError_t hipFree(void* p) { return release(p); }
hipError_t hipHostFree(void* p) { return release(p); }
hipError_t hipGetDevice(int* device) { *device = active_device; return hipSuccess; }
hipError_t hipStreamIsCapturing(hipStream_t, hipStreamCaptureStatus* status) {
    *status = capturing ? hipStreamCaptureStatusActive : hipStreamCaptureStatusNone;
    return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) { ++fences; return hipSuccess; }
hipError_t hipMemcpyAsync(void* dst, const void* src, std::size_t n, hipMemcpyKind kind, hipStream_t) {
    assert(kind == hipMemcpyDeviceToHost);
    std::memcpy(dst, src, n);
    return hipSuccess;
}
hipError_t hipMemcpy2DAsync(void* dst, std::size_t dp, const void* src, std::size_t sp,
        std::size_t w, std::size_t h, hipMemcpyKind kind, hipStream_t) {
    assert(kind == hipMemcpyDeviceToDevice);
    if (fail_copy) return hipErrorUnknown;
    for (std::size_t i = 0; i < h; ++i)
        std::memcpy(static_cast<char*>(dst) + i * dp, static_cast<const char*>(src) + i * sp, w);
    return hipSuccess;
}

namespace herd::saw::gpu {
hipError_t encode(const float* data, Rows out, bool key, Status* status, hipStream_t) {
    for (std::size_t t = 0; t < out.count; ++t) {
        const auto row_tag = static_cast<std::uint8_t>(data[t * channels]);
        out.codes[t * code_bytes] = row_tag;
        out.scales[t] = key ? 1 : 2;
        status[t] = bad_encode ? Status::nonfinite_input : Status::ok;
    }
    return hipSuccess;
}
hipError_t attend(const float* q, ConstRows k, ConstRows v, std::size_t visible, bool rotated,
        float* out, Status* status, hipStream_t) {
    assert(!rotated && k.count == visible && v.count == visible);
    observed_prefixes.push_back(visible);
    const auto h = static_cast<std::size_t>(q[0]) / 8;
    for (std::size_t t = 0; t < visible; ++t) {
        assert(k.codes[t * code_bytes] == 1 + t * 2 + h);
        assert(v.codes[t * code_bytes] == 11 + t * 2 + h);
        assert(k.scales[t] == 1 && v.scales[t] == 2);
    }
    out[0] = v.codes[(visible - 1) * code_bytes];
    *status = bad_attend ? Status::invalid_packed : Status::ok;
    return hipSuccess;
}
hipError_t validate_finite_rows(const float*,std::size_t rows,std::size_t width,Status* statuses,hipStream_t) {
    assert(width == Store::kv_width);
    std::fill_n(statuses,rows,bad_q8_source ? Status::nonfinite_input : Status::ok);
    return hipSuccess;
}

hipError_t attend_span_s4_q8_v(const float*, const ConstRows* k,const diagnostic::PolyQ8ValueHead* v,
    std::size_t nh,std::size_t nq,std::size_t start,std::size_t count,float* out,Status* statuses,hipStream_t) {
    assert(nh == Store::kv_heads && nq == Store::query_heads && start+count <= 3);
    for (std::size_t h=0; h<nh; ++h) {
        assert(k[h].count == start+count && v[h].rows == k[h].count);
        assert(v[h].code_row_stride == Store::kv_width && v[h].scale_row_stride == Store::kv_width/32);
        for (std::size_t t=0; t<start+count; ++t) {
            assert(k[h].codes[t*code_bytes] == 1+t*2+h);
            assert(v[h].codes[t*v[h].code_row_stride] == 11+static_cast<int>(t*2+h));
            assert(v[h].scale_bits[t*v[h].scale_row_stride] == 3);
        }
    }
    for (std::size_t t=0; t<count; ++t)
        for (std::size_t qh=0; qh<nq; ++qh) {
            const auto h=qh/(nq/nh);
            out[(t*nq+qh)*channels] = v[h].codes[(start+t)*v[h].code_row_stride];
            statuses[t*nq+qh] = bad_attend ? Status::invalid_packed : Status::ok;
        }
    return hipSuccess;
}
hipError_t encode_fine_key_g64(const float* input, FineKeyRows out, Status* status, hipStream_t) {
    for (std::size_t i=0;i<out.rows;++i) {
        out.codes[i*code_bytes] = static_cast<std::uint8_t>(input[i*channels]);
        std::fill_n(out.scales+i*fine_key_scale_words,fine_key_scale_words,1);
        status[i] = Status::ok;
    }
    return hipSuccess;
}

hipError_t attend_span_fine_key_g64_q8_v(const float*,const ConstFineKeyRows* k,
    const diagnostic::PolyQ8ValueHead* v,std::size_t nh,std::size_t nq,std::size_t start,
    std::size_t count,float* out,Status* statuses,hipStream_t) {
    assert(nh == Store::kv_heads && nq == Store::query_heads);
    for (std::size_t i=0;i<start+count;++i) {
        for (std::size_t h=0;h<nh;++h) {
            assert(k[h].rows == start+count);
            assert(k[h].codes[i*code_bytes] == 1+i*2+h);
            assert(v[h].codes[i*v[h].code_row_stride] == 11+static_cast<int>(i*2+h));
        }
    }
    for (std::size_t t=0;t<count;++t)
        for (std::size_t qh=0;qh<nq;++qh) {
            out[(t*nq+qh)*channels] = v[qh/(nq/nh)].codes[(start+t)*Store::kv_width];
            statuses[t*nq+qh] = Status::ok;
        }
    return hipSuccess;
}
hipError_t attend_span_q8_q8(const float*,const diagnostic::PolyQ8Head* k,
    const diagnostic::PolyQ8Head* v,std::size_t nh,std::size_t nq,std::size_t start,std::size_t count,
    float* out,Status* statuses,hipStream_t) {
    assert(nh == Store::kv_heads && nq == Store::query_heads && start+count <= 3);
    for (std::size_t h=0; h<nh; ++h) {
        assert(k[h].codes != v[h].codes && k[h].scale_bits != v[h].scale_bits);
        for (std::size_t t=0; t<start+count; ++t) {
            assert(k[h].codes[t*k[h].code_row_stride] == 1+static_cast<int>(t*2+h));
            assert(v[h].codes[t*v[h].code_row_stride] == 11+static_cast<int>(t*2+h));
        }
    }
    for (std::size_t t=0; t<count; ++t)
        for (std::size_t qh=0; qh<nq; ++qh) {
            out[(t*nq+qh)*channels] = v[qh/(nq/nh)].codes[(start+t)*Store::kv_width];
            statuses[t*nq+qh] = Status::ok;
        }
    return hipSuccess;
}
}  // namespace herd::saw::gpu

int main() {
    constexpr std::size_t n = 3;
    std::array<float, Store::kv_width * n> k{}, v{};
    std::array<float, Store::query_width * n> q{}, out{};
    for (std::size_t t = 0; t < n; ++t) {
        for (std::size_t h = 0; h < Store::kv_heads; ++h) {
            const auto idx = t * Store::kv_width + h * Store::channels;
            k[idx] = 1 + t * 2 + h;
            v[idx] = 11 + t * 2 + h;
        }
        for (std::size_t h = 0; h < Store::query_heads; ++h)
            q[t * Store::query_width + h * Store::channels] = h;
    }
    {
        Store store;
        auto append = [&](std::size_t start, std::size_t count, hipStream_t stream = nullptr) {
            return store.append_attend(start, count, k.data() + start * Store::kv_width,
                v.data() + start * Store::kv_width, q.data() + start * Store::query_width,
                out.data() + start * Store::query_width, stream);
        };
        assert(append(1, 1) == hipErrorInvalidValue);
        assert(append(0, 0) == hipErrorInvalidValue);
        assert(append(0, Store::max_rows + 1) == hipErrorInvalidValue);
        assert(store.append_attend(0, 1, k.data(), v.data(), q.data(), q.data(), nullptr) == hipErrorInvalidValue);
        capturing = true;
        assert(append(0, 2) == hipErrorInvalidValue && live_allocations == 0);
        capturing = false;
        assert(append(0, 2) == hipSuccess && store.rows() == 2 && fences == 1);
        assert(store.append_attend(2, 1, k.data(), v.data(), q.data(), out.data(), nullptr, true)
               == hipErrorInvalidValue && store.rows() == 2 && fences == 1);
        assert(append(0, 1) == hipErrorInvalidValue);
        assert(append(2, 1, reinterpret_cast<hipStream_t>(1)) == hipErrorInvalidValue);
        active_device = 1;
        assert(append(2, 1) == hipErrorInvalidValue);
        active_device = 0;
        assert(append(2, 1) == hipSuccess && store.rows() == 3 && fences == 2);
        assert(observed_prefixes.size() == n * Store::query_heads);
        for (std::size_t t = 0; t < n; ++t)
            for (std::size_t h = 0; h < Store::query_heads; ++h) {
                assert(observed_prefixes[t * Store::query_heads + h] == t + 1);
                assert(out[t * Store::query_width + h * Store::channels] == 11 + t * 2 + h / 8);
            }
    }
    assert(live_allocations == 0);
    for (bool* fault : {&bad_encode, &bad_attend, &fail_copy}) {
        Store store;
        auto append = [&] {
            return store.append_attend(0, 1, k.data(), v.data(), q.data(), out.data(), nullptr);
        };
        *fault = true;
        const int before = fences;
        assert(append() != hipSuccess && store.rows() == 0 && fences == before + 1);
        *fault = false;
        assert(append() == hipErrorInvalidValue && fences == before + 1);
    }
    {
        Store store;
        auto append = [&](std::size_t start,std::size_t count) {
            return store.append_attend<true>(start,count,k.data()+start*Store::kv_width,
                v.data()+start*Store::kv_width,q.data()+start*Store::query_width,
                out.data()+start*Store::query_width,nullptr,false,&fake_q8_write);
        };
        assert(append(0,2) == hipSuccess && store.rows() == 2 && q8_writes == 1);
        assert(store.append_attend(2,1,k.data(),v.data(),q.data(),out.data(),nullptr) == hipErrorInvalidValue);
        assert(append(2,1) == hipSuccess && store.rows() == 3 && q8_writes == 2);
        for (std::size_t t=0; t<n; ++t)
            for (std::size_t h=0; h<Store::query_heads; ++h)
                assert(out[t*Store::query_width+h*Store::channels] == 11+t*2+h/8);
    }
    {
        Store store;
        bad_q8_source = true;
        assert(store.append_attend<true>(0,1,k.data(),v.data(),q.data(),out.data(),nullptr,false,&fake_q8_write)
               == hipErrorInvalidValue && q8_writes == 2 && store.rows() == 0);
        bad_q8_source = false;
        assert(store.append_attend<true>(0,1,k.data(),v.data(),q.data(),out.data(),nullptr,false,&fake_q8_write)
               == hipErrorInvalidValue && q8_writes == 2);
    }
    {
        Store store;
        auto append = [&](std::size_t start,std::size_t count) {
            return store.append_attend<true,false,true>(start,count,k.data()+start*Store::kv_width,
                v.data()+start*Store::kv_width,q.data()+start*Store::query_width,
                out.data()+start*Store::query_width,nullptr,false,&fake_q8_write);
        };
        assert(append(0,2) == hipSuccess && store.rows() == 2 && q8_writes == 4);
        assert(store.append_attend<true>(2,1,k.data(),v.data(),q.data(),out.data(),nullptr,false,&fake_q8_write)
               == hipErrorInvalidValue);
        assert(append(2,1) == hipSuccess && store.rows() == 3 && q8_writes == 6);
    }

    {
        Store store, peer;
        const auto prepare = [&](Store::PreparedAppend& transaction,std::size_t start,std::size_t count) {
            return transaction.prepare<true,false,true>(
                start,count,k.data()+start*Store::kv_width,v.data()+start*Store::kv_width,
                q.data()+start*Store::query_width,out.data()+start*Store::query_width,
                nullptr,false,&fake_q8_write);
        };
        const auto prepare_fine = [&](Store::PreparedAppend& transaction,std::size_t start,std::size_t count) {
            return transaction.prepare<true,true>(
                start,count,k.data()+start*Store::kv_width,v.data()+start*Store::kv_width,
                q.data()+start*Store::query_width,out.data()+start*Store::query_width,
                nullptr,false,&fake_q8_write);
        };
        {
            Store::PreparedAppend primary(store), secondary(peer), duplicate(store);
            assert(primary.commit() == hipErrorInvalidValue);
            assert(prepare(primary,0,1) == hipSuccess);
            assert(prepare(primary,0,1) == hipErrorInvalidValue);
            assert(prepare(duplicate,0,1) == hipErrorInvalidValue);
            assert(primary.exact_q8_view().rows == 1 && store.exact_q8_view().rows == 0 && store.rows() == 0);
            assert(primary.commit(&secondary) == hipErrorInvalidValue && store.rows() == 0 && peer.rows() == 0);
            assert(primary.commit(&primary) == hipErrorInvalidValue && store.rows() == 0);
            assert(prepare_fine(secondary,0,1) == hipSuccess && secondary.fine_key_q8_view().rows == 1);
            assert(primary.commit(&secondary) == hipSuccess && store.rows() == 1 && peer.rows() == 1);
            assert(primary.commit() == hipErrorInvalidValue && secondary.commit() == hipErrorInvalidValue);
            assert(primary.exact_q8_view().rows == 0 && store.exact_q8_view().rows == 1);
        }
        bool caught = false;
        try {
            Store::PreparedAppend pending(store), pending_peer(peer);
            assert(prepare(pending,1,2) == hipSuccess && prepare_fine(pending_peer,1,2) == hipSuccess);
            assert(pending.exact_q8_view().rows == 3 && pending_peer.fine_key_q8_view().rows == 3);
            assert(store.exact_q8_view().rows == 1 && peer.fine_key_q8_view().rows == 1);
            throw std::runtime_error("injected selected native reader failure");
        } catch (const std::runtime_error&) { caught = true; }
        assert(caught && store.rows() == 1 && peer.rows() == 1);
        assert(!store.exact_q8_view().key_codes && !peer.fine_key_q8_view().value_codes);
        Store::PreparedAppend retry(store), retry_peer(peer);
        assert(prepare(retry,1,2) == hipErrorInvalidValue && prepare_fine(retry_peer,1,2) == hipErrorInvalidValue);
        Store different_primary, different_peer;
        Store::PreparedAppend p(different_primary), q8different(different_peer);
        assert(prepare(p,0,1) == hipSuccess && prepare_fine(q8different,0,2) == hipSuccess);
        assert(p.commit(&q8different) == hipErrorInvalidValue);
        assert(different_primary.rows() == 0 && different_peer.rows() == 0);
    }
    assert(live_allocations == 0);
}
