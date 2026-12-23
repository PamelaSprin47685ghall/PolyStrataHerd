// CPU-only runtime. Async copies read the original pinned address at the fence.
#include <algorithm>
#include <barrier>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

using cudaStream_t = void*;
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaMemcpyHostToDevice = 1;
constexpr int cudaErrorMemoryAllocation = 16;
constexpr int submit_pending = 17, fence_pending = 18;
constexpr int submit_stuck = 19, fence_stuck = 20;
constexpr size_t chunk = 4u << 20;

struct Runtime {
    std::unordered_map<const void*, size_t> pinned;
    int alloc = 0, release = 0, direct = 0, submit = 0, fence = 0;
    int fault = 0, drains = 0;
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
    cudaStream_t stream = nullptr;
};
thread_local Runtime rt;

const char* cudaGetErrorString(int) { return "injected runtime error"; }
int cudaMallocHost(void** p, size_t n) {
    ++rt.alloc;
    if (rt.fault == 11) return 11;
    if (rt.fault == cudaErrorMemoryAllocation) {
        *p = nullptr;
        return cudaSuccess;
    }
    assert(n > 0 && n <= chunk);
    *p = std::malloc(n);
    assert(*p && rt.pinned.emplace(*p, n).second);
    return 0;
}
int cudaFreeHost(void* p) {
    ++rt.release;
    assert(!rt.src && rt.pinned.erase(p) == 1);
    std::free(p);
    return rt.fault == 14 ? 14 : 0;
}
int cudaMemcpy(void* dst, const void* src, size_t n, int kind) {
    ++rt.direct;
    assert(kind == cudaMemcpyHostToDevice && !rt.pinned.count(src));
    if (n) std::memcpy(dst, src, n);
    return 0;
}
int cudaMemcpyAsync(void* dst, const void* src, size_t n, int kind, cudaStream_t stream) {
    assert(stream == rt.stream && kind == cudaMemcpyHostToDevice && !rt.src);
    assert(n && rt.pinned.at(src) >= n);
    if (++rt.submit == 2 && rt.fault == 12) return 12;
    rt.src = src;
    rt.dst = dst;
    rt.bytes = n;
    if (rt.submit == 2 && (rt.fault == submit_pending || rt.fault == submit_stuck)) return 12;
    return 0;
}
void complete_dma() {
    assert(rt.pinned.at(rt.src) >= rt.bytes);
    std::memcpy(rt.dst, rt.src, rt.bytes);
    rt.src = nullptr;
}
int cudaStreamSynchronize(cudaStream_t stream) {
    assert(stream == rt.stream && rt.src);
    ++rt.fence;
    if (rt.fence == 2 && (rt.fault == fence_pending || rt.fault == fence_stuck)) return 13;
    complete_dma();
    return rt.fence == 2 && rt.fault == 13 ? 13 : 0;
}
int cudaDeviceSynchronize() {
    ++rt.drains;
    if (rt.fault == submit_stuck || rt.fault == fence_stuck) return 21;
    if (rt.src) complete_dma();
    return cudaSuccess;
}

constexpr int cudaErrorInvalidValue = 15;
#include "musa_weight_upload.hpp"
using Upload = herd::grouped_moe::MusaWeightUpload;

void exercise(int owner, std::barrier<>* both) {
    rt.stream = &owner;
    int other = owner + 1, out = 0;
    {
        Upload scope(&owner);
        both->arrive_and_wait();
        assert(!Upload::copy(&owner, rt.stream, nullptr, nullptr, 0));
        assert(Upload::copy(&owner, nullptr, &out, &owner, sizeof(owner)) == cudaErrorInvalidValue);
        assert(Upload::copy(&owner, rt.stream, &out, nullptr, sizeof(owner)) == cudaErrorInvalidValue);
        assert(!rt.alloc && !rt.submit);
        assert(!Upload::copy(&other, rt.stream, &out, &other, sizeof(other)));
        assert(out == other && rt.direct == 1);
        assert(!Upload::copy(&owner, rt.stream, &out, &owner, sizeof(owner)));
        assert(out == owner && rt.alloc == 1 && rt.fence == 1);
        {
            Upload nested(&other);
            assert(!Upload::copy(&other, rt.stream, &out, &other, sizeof(other)));
            assert(out == other && rt.alloc == 2 && rt.pinned.size() == 2);
            nested.finish();
        }
        out = 0;
        assert(!Upload::copy(&owner, rt.stream, &out, &owner, sizeof(owner)));
        assert(out == owner && rt.alloc == 2 && rt.fence == 3 && rt.release == 1);
        both->arrive_and_wait();
        scope.finish();
    }
    assert(!Upload::copy(&owner, rt.stream, &out, &other, sizeof(other)));
    assert(out == other && rt.direct == 2 && rt.release == 2 && rt.pinned.empty());
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const int mode = std::atoi(argv[1]);
    if (mode == 2) {
        std::barrier both(2);
        std::thread a(exercise, 3, &both), b(exercise, 7, &both);
        a.join(); b.join();
        return 0;
    }
    int owner = 8;
    rt.stream = &owner;
    if (!mode) {
        int dst = 0;
        Upload scope(&owner);
        assert(!Upload::copy(&owner, rt.stream, &dst, &owner, sizeof(owner)));
        scope.finish();
        assert(dst == owner && rt.direct == 1 && !rt.alloc && !rt.submit);
        return 0;
    }
    if (mode == 1) {
        Upload scope(&owner);
        for (size_t n : {chunk, chunk + 19, size_t(51126272)}) {
            std::vector<uint8_t> src(n), dst(n + 2, 0xfe);
            for (size_t i = 0; i < n; ++i) src[i] = uint8_t(i * 19 + (i >> 20) + n);
            const int before = rt.submit;
            assert(!Upload::copy(&owner, rt.stream, dst.data() + 1, src.data(), n));
            assert(std::equal(src.begin(), src.end(), dst.begin() + 1));
            assert(dst.front() == 0xfe && dst.back() == 0xfe);
            assert(rt.submit - before == int((n + chunk - 1) / chunk));
            assert(rt.fence == rt.submit && rt.alloc == 1 && !rt.src);
        }
        scope.finish();
        assert(rt.release == 1 && !rt.direct && !rt.drains);
        std::vector<uint8_t> lsrc(chunk + 37, 0x5a), ldst(chunk + 37, 0);
        for (size_t i = 0; i < lsrc.size(); ++i) lsrc[i] = uint8_t(i * 7 + 3);
        const int sub0 = rt.submit;
        assert(!Upload::copy_pinned(ldst.data(), lsrc.data(), lsrc.size(), rt.stream));
        assert(ldst == lsrc && rt.submit - sub0 == 2 && rt.alloc == 2 && rt.release == 2 && rt.pinned.empty());
        return 0;
    }
    rt.fault = mode;
    const bool allocation_error = mode == 11 || mode == cudaErrorMemoryAllocation;
    const bool stuck = mode == submit_stuck || mode == fence_stuck;
    const bool submit_error = mode == submit_pending || mode == submit_stuck;
    const bool fence_error = mode == fence_pending || mode == fence_stuck;
    const int first_error = submit_error ? 12 : fence_error ? 13 : mode;
    std::vector<uint8_t> src(chunk * 2 + 5, 23), dst(src.size(), 0);
    std::fill(src.begin() + chunk, src.begin() + 2 * chunk, 41);
    try {
        Upload scope(&owner);
        int rc = Upload::copy(&owner, rt.stream, dst.data(), src.data(), src.size());
        assert(rc == (mode == 14 ? 0 : first_error));
        if (mode == 14) scope.finish();
        else throw rc;
        assert(false);
    } catch (int code) {
        assert(code == first_error && rt.submit == (allocation_error ? 0 : 2));
        assert(dst.back() == 0);
    } catch (const std::runtime_error&) {
        assert(mode == 14 && rt.fence == 3);
    }
    assert(!rt.direct && rt.alloc == 1);
    if (submit_error || fence_error) {
        assert(rt.drains == 1 && rt.fence == (submit_error ? 1 : 2));
        if (stuck) {
            assert(rt.src && rt.pinned.size() == 1 && !rt.release && dst[chunk] == 0);
            // Only the fake runtime can retire this transfer after the adapter unwinds.
            void* buffer = const_cast<void*>(rt.src);
            complete_dma();
            cudaFreeHost(buffer);
        }
        assert(std::equal(src.begin(), src.begin() + 2 * chunk, dst.begin()));
    }
    assert(rt.release == (allocation_error ? 0 : 1) && rt.pinned.empty());
}
