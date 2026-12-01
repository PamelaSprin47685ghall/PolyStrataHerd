// Standalone private differential. This file is not part of any product.
#include "dense_q8_key.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace p1 = herd::kv::p1;
using herd::saw::gpu::Status;
constexpr std::size_t width = p1::dense_q8_key_width, groups = p1::dense_q8_key_scale_width;
constexpr std::size_t rows = 3;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
void ck(hipError_t result) {
    if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}

struct Stream {
    hipStream_t value = nullptr;
    Stream() { ck(hipStreamCreateWithFlags(&value,hipStreamNonBlocking)); }
    ~Stream() { if (value) (void)hipStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

template<class T> struct Device {
    explicit Device(std::size_t n) : count(n) { ck(hipMalloc(&ptr,n*sizeof(T))); }
    ~Device() { if (ptr) (void)hipFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& host) {
        require(host.size()==count,"device copy-in shape");
        ck(hipMemcpy(ptr,host.data(),count*sizeof(T),hipMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> host(count);
        ck(hipMemcpy(host.data(),ptr,count*sizeof(T),hipMemcpyDeviceToHost));
        return host;
    }
    T* ptr = nullptr;
    std::size_t count;
};

// Independent expression-level control from pinned upstream
// d62dfac engine/src/poly/kernels.cu::dequant_q8_kernel. It intentionally
// has no status handling. Compare only valid rows to this control.
__global__ void native_stage_expression(const std::int8_t* codes, const std::uint16_t* scales,
    std::size_t start, std::uint16_t* out) {
    const unsigned channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= width) return;
    const auto row = start+blockIdx.y;
    const float d = __half2float(__ushort_as_half(scales[row*groups+(channel>>5)]));
    out[blockIdx.y*width+channel] =
        __half_as_ushort(__float2half(static_cast<float>(codes[row*width+channel])*d));
}

double decode_half(std::uint16_t word) {
    const auto exponent = (word>>10u)&31u, mantissa = word&1023u;
    const double magnitude = exponent ? std::ldexp(double(1024+mantissa),int(exponent)-25) :
                                        std::ldexp(double(mantissa),-24);
    return (word&0x8000u) ? -magnitude : magnitude;
}

std::uint16_t encode_cpu_half(double x) {
    const double mag = std::abs(x);
    const unsigned sign = std::signbit(x) ? 0x8000u : 0u;
    const auto nearest_even = [](double v) {
        const double lo = std::floor(v), rem = v-lo;
        const auto i = static_cast<unsigned>(lo);
        return i + (rem > .5 || (rem == .5 && (i&1u)) ? 1u : 0u);
    };
    unsigned word;
    if (mag >= 65520.) word=0x7c00u;
    else if (mag < std::ldexp(1.,-14)) word=nearest_even(std::ldexp(mag,24));
    else {
        int exponent = 0;
        std::frexp(mag,&exponent);
        word=(static_cast<unsigned>(exponent+13)<<10u)+nearest_even(std::ldexp(mag,11-exponent));
    }
    return static_cast<std::uint16_t>(sign|word);
}

void run() {
    Stream stream;
    Device<std::int8_t> codes(rows*width);
    Device<std::uint16_t> scales(rows*groups), out(rows*width), control(2*width);
    Device<Status> statuses(rows);
    constexpr std::uint16_t blank=0x53acu;
    std::vector<std::int8_t> hc(rows*width);
    std::vector<std::uint16_t> hs(rows*groups,0x3c00u);
    for (std::size_t i=0;i<hc.size();++i)
        hc[i]=static_cast<std::int8_t>(int((i*31+(i/width)*7)%255)-127);
    for (std::size_t i=groups;i<hs.size();++i)
        hs[i]=static_cast<std::uint16_t>(0x1000u+((i*19)&0x2fffu));
    hs[0]=0x7e00u; // malformed earlier row must not contaminate a later span.
    hs[groups+3]=0x0001u; // positive subnormal and negative/subnormal products
    hs[groups+7]=0x0000u; // preserve signed zero when multiplying negative code
    hs[groups+8]=0x3bffu; // just below 1, varied products around rounding boundaries
    hc[width+8*32]=127;

    codes.put(hc);
    scales.put(hs);
    out.put(std::vector<std::uint16_t>(rows*width,blank));
    const auto apply = [&](std::size_t start,std::size_t count) {
        return p1::decode_native_q8_key_dense_f16(codes.ptr,scales.ptr,rows,start,count,out.ptr,statuses.ptr,
                                                stream.value);
    };
    ck(apply(1,2));
    hipLaunchKernelGGL(native_stage_expression,dim3(static_cast<unsigned>(width/128),2),dim3(128),0,
                       stream.value,codes.ptr,scales.ptr,1,control.ptr);
    ck(hipGetLastError());
    ck(hipStreamSynchronize(stream.value));

    const auto snap=out.get();
    const auto ctrl=control.get();
    const auto state=statuses.get();
    require(state[0]==Status::ok && state[1]==Status::ok,"valid decode row statuses");
    for (std::size_t i=0;i<width;++i)
        require(snap[i]==blank,"wrote outside requested decode span");
    for (std::size_t row=1;row<rows;++row)
        for (std::size_t i=0;i<width;++i) {
            const auto expected=encode_cpu_half(double(hc[row*width+i])*decode_half(hs[row*groups+i/32]));
            require(snap[row*width+i]==expected && snap[row*width+i]==ctrl[(row-1)*width+i],
                    "pinned stage expression / CPU half mismatch across a group boundary");
        }

    // Use one distinct bad lane in each row, including the second half of
    // a CTA's work. Even an otherwise correct lane must not write.
    hs[groups+15]=0x7bffu;
    hc[width+15*32+31]=127;
    scales.put(hs);
    codes.put(hc);
    ck(apply(0,rows));
    ck(hipStreamSynchronize(stream.value));
    const auto fail=statuses.get();
    require(fail[0]==Status::invalid_packed && fail[1]==Status::scale_overflow &&
            fail[2]==Status::ok && out.get()==snap,"bad row committed or poisoned a valid row");

    require(apply(0,0)==hipErrorInvalidValue && apply(rows,1)==hipErrorInvalidValue &&
            apply(1,std::numeric_limits<std::size_t>::max())==hipErrorInvalidValue,
            "invalid span accepted");
    require(p1::decode_native_q8_key_dense_f16(codes.ptr,scales.ptr,p1::dense_q8_key_max_rows+1,0,1,
            out.ptr,statuses.ptr,stream.value)==hipErrorInvalidValue,"cap accepted");
    require(p1::decode_native_q8_key_dense_f16(codes.ptr,scales.ptr,rows,0,1,
            reinterpret_cast<std::uint16_t*>(codes.ptr+2*width),statuses.ptr,stream.value)
            ==hipErrorInvalidValue,"future source aliased output");
    require(p1::decode_native_q8_key_dense_f16(codes.ptr,scales.ptr,rows,0,1,
            out.ptr,reinterpret_cast<Status*>(out.ptr),stream.value)==hipErrorInvalidValue,
            "output aliased status");
    require(p1::decode_native_q8_key_dense_f16(codes.ptr,scales.ptr,rows,0,1,
            reinterpret_cast<std::uint16_t*>(reinterpret_cast<std::uintptr_t>(out.ptr)+1u),
            statuses.ptr,stream.value)==hipErrorInvalidValue,"misaligned half output accepted");
}

}  // namespace

int main() {
    try { run(); }
    catch(const std::exception& failure) { std::cerr<<failure.what()<<'\n'; return 1; }
}
