#include "saw/fine_key_diagnostic.hpp"
#include "saw/fine_key_gpu.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace sg = herd::saw::gpu;
namespace sd = herd::saw::diagnostic;

void require(bool ok, const char* label) {
    if (!ok) throw std::runtime_error(label);
}
void ck(hipError_t result) {
    if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}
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

constexpr std::size_t width = sg::channels;
constexpr std::size_t kvh = 2, qh = 6, rows = 3;
constexpr std::size_t code_stride = width*kvh+7, scale_stride=(width/32)*kvh+3;
static_assert(sg::fine_key_scale_words == 4);

void valid_span_and_errors() {
    Device<float> keys(rows*width), queries(rows*qh*width), output(rows*qh*width);
    Device<sg::Status> status(rows*qh);
    Device<std::uint8_t> kc(rows*kvh*sg::code_bytes);
    Device<std::uint16_t> ks(rows*kvh*sg::fine_key_scale_words);
    Device<std::int8_t> vc(rows*code_stride);
    Device<std::uint16_t> vs(rows*scale_stride);

    sd::FineKey cpu_keys[kvh][rows];
    std::vector<float> raw(rows*width);
    for (std::size_t h=0; h<kvh; ++h) {
        for (std::size_t t=0; t<rows; ++t) {
            sd::DenseRow rotated(width);
            for (std::size_t i=0; i<width; ++i) {
                // Exactly representable mixtures with distinct group peaks,
                // ties, zeros and signs. Give each physical head distinct K.
                const auto power = static_cast<int>(i/64);
                rotated[i] = std::ldexp(double(int((i*13+t*7+h*11)%57)-28),-power-2);
            }
            const auto post_rope = herd::saw::wht(rotated,16);
            std::copy(post_rope.begin(),post_rope.end(),raw.begin()+t*width);
            cpu_keys[h][t] = sd::encode_fine_key(post_rope);
        }
        keys.put(raw);
        const auto c = kc.ptr+h*rows*sg::code_bytes;
        const auto s = ks.ptr+h*rows*sg::fine_key_scale_words;
        ck(sg::encode_fine_key_g64(keys.ptr,{c,s,rows-1},status.ptr,nullptr));
        ck(sg::encode_fine_key_g64(keys.ptr+(rows-1)*width,
            {c+(rows-1)*sg::code_bytes,s+(rows-1)*sg::fine_key_scale_words,1},status.ptr+rows-1,nullptr));
        const auto state = status.get();
        require(std::all_of(state.begin(),state.begin()+rows,
                            [](auto x){return x==sg::Status::ok;}),"encode failed");
    }
    const auto packed = kc.get();
    const auto scales = ks.get();
    for (std::size_t h=0; h<kvh; ++h) for (std::size_t t=0; t<rows; ++t) {
        const auto row = h*rows+t;
        for (std::size_t i=0; i<sg::code_bytes; ++i)
            require(packed[row*sg::code_bytes+i]==cpu_keys[h][t][i],"code mismatch");
        for (std::size_t g=0; g<sg::fine_key_scale_words; ++g) {
            const auto b = sg::code_bytes+2*g;
            const auto expect = cpu_keys[h][t][b] | (unsigned(cpu_keys[h][t][b+1])<<8);
            require(scales[row*sg::fine_key_scale_words+g]==expect,"FP16 bits mismatch");
        }
    }

    std::vector<std::int8_t> value_codes(rows*code_stride);
    std::vector<std::uint16_t> value_scales(rows*scale_stride);
    std::vector<sd::DenseRow> cpu_values[kvh];
    for (std::size_t t=0; t<rows; ++t) for (std::size_t h=0; h<kvh; ++h) {
        std::vector<std::int8_t> c(width);
        std::vector<std::uint16_t> s(width/32);
        for (std::size_t i=0; i<width; ++i) c[i]=static_cast<std::int8_t>(int((i+17*t+23*h)%67)-33);
        for (std::size_t g=0; g<s.size(); ++g) s[g]=(g%2)?0x2c00:0x3000;
        std::copy(c.begin(),c.end(),value_codes.begin()+t*code_stride+h*width);
        std::copy(s.begin(),s.end(),value_scales.begin()+t*scale_stride+h*(width/32));
        cpu_values[h].push_back(sd::decode_poly_q8_v(c,s));
    }
    vc.put(value_codes); vs.put(value_scales);
    std::vector<float> query_host(rows*qh*width);
    for (std::size_t i=0; i<query_host.size(); ++i) query_host[i]=(int((i*73+i/width*11)%67)-33)*0.03125f;
    queries.put(query_host);

    sg::ConstFineKeyRows kh[kvh];
    sd::PolyQ8ValueHead vh[kvh];
    for (std::size_t h=0; h<kvh; ++h) {
        kh[h] = {kc.ptr+h*rows*sg::code_bytes,ks.ptr+h*rows*sg::fine_key_scale_words,rows};
        vh[h] = {vc.ptr+h*width,vs.ptr+h*(width/32),code_stride,scale_stride,rows};
    }
    const auto span = [&](std::size_t start,std::size_t count) {
        return sg::attend_span_fine_key_g64_q8_v(queries.ptr+start*qh*width,kh,vh,kvh,qh,start,count,
            output.ptr+start*qh*width,status.ptr+start*qh,nullptr);
    };
    const auto compare = [&](std::size_t start,std::size_t count) {
        ck(span(start,count));
        const auto gpu = output.get();
        const auto state = status.get();
        for (std::size_t t=start; t<start+count; ++t) for (std::size_t h=0; h<qh; ++h) {
            const auto row = t*qh+h;
            require(state[row]==sg::Status::ok,"valid Q8V span status");
            const sd::DenseRow q(query_host.begin()+row*width,query_host.begin()+(row+1)*width);
            const auto kv = h/(qh/kvh);
            const std::vector<sd::FineKey> kk(cpu_keys[kv],cpu_keys[kv]+rows);
            const auto cpu = sd::attend_fine_key_dense_v(q,kk,cpu_values[kv],{0,1,2},t);
            for (std::size_t i=0; i<width; ++i)
                require(std::abs(gpu[row*width+i]-cpu[i]) <= 1e-5+1e-5*std::abs(cpu[i]),
                        "attention differs from FP64 across groups");
        }
    };
    compare(0,1);
    compare(1,2);  // Distinguishes exact absolute prefix from local split index.

    // A malformed last row for head 1 is invisible to both previous
    // tokens, and faults only queries of that physical head once visible.
    auto bad = value_codes;
    bad[2*code_stride+width] = -128;
    vc.put(bad);
    compare(0,2);
    ck(span(2,1));
    auto state = status.get();
    for (std::size_t i=0; i<qh; ++i)
        require(state[2*qh+i]==(i<qh/kvh?sg::Status::ok:sg::Status::invalid_packed),"bad Q8 future isolation");
    vc.put(value_codes);
    auto broken = scales;
    broken[(rows-1)*sg::fine_key_scale_words+3] = 0x7c00;
    ks.put(broken);
    compare(0,2);
    ck(span(2,1));
    state = status.get();
    for (std::size_t i=0; i<qh; ++i)
        require(state[2*qh+i]==(i<qh/kvh?sg::Status::invalid_packed:sg::Status::ok),"bad G64 future isolation");
    ks.put(scales);

    vh[0].code_row_stride=width-1;
    require(span(0,1)==hipErrorInvalidValue,"bad Q8 stride not rejected");
    vh[0].code_row_stride=std::numeric_limits<std::size_t>::max();
    require(span(1,1)==hipErrorInvalidValue,"extent overflow not rejected");
    vh[0].code_row_stride=code_stride;
    kh[0].rows=2;
    require(span(2,1)==hipErrorInvalidValue,"truncated key cache not rejected");
    kh[0].rows=rows;
    require(sg::attend_span_fine_key_g64_q8_v(queries.ptr,kh,vh,kvh,qh-1,0,1,
        output.ptr,status.ptr,nullptr)==hipErrorInvalidValue,"invalid GQA shape not rejected");
    require(sg::attend_span_fine_key_g64_q8_v(queries.ptr,kh,vh,kvh,qh,0,1,
        queries.ptr,status.ptr,nullptr)==hipErrorInvalidValue,"aliased output not rejected");

    raw[0] = std::numeric_limits<float>::quiet_NaN();
    raw[width] = 1e6f;
    raw[width+1] = 1e6f; // H16 peak gives an out-of-range FP16 scale.
    std::fill(raw.begin()+width+2,raw.begin()+2*width,1e6f);
    keys.put(raw);
    ck(sg::encode_fine_key_g64(keys.ptr,{kc.ptr,ks.ptr,2},status.ptr,nullptr));
    state=status.get();
    require(state[0]==sg::Status::nonfinite_input && state[1]==sg::Status::scale_overflow &&
        kc.get()==packed && ks.get()==scales,"failed write committed data");
    require(sg::encode_fine_key_g64(keys.ptr,{reinterpret_cast<std::uint8_t*>(keys.ptr),ks.ptr,1},
        status.ptr,nullptr)==hipErrorInvalidValue,"aliased key output not rejected");
}

// Independent CPU binary64 -> IEEE binary16 nearest-even for finite
// test inputs. Does not call HIP's conversion or narrow through float.
std::uint16_t expected_half(double x) {
    const unsigned sign = std::signbit(x) ? 0x8000u : 0u;
    const double mag = std::abs(x);
    const auto nearest_even = [](double v) {
        const double lo = std::floor(v), d = v-lo;
        const auto base = static_cast<unsigned>(lo);
        return base+(d>.5 || (d==.5 && (base&1u)) ? 1u : 0u);
    };
    unsigned word;
    if (mag >= 65520.) word=0x7c00u;
    else if (mag < std::ldexp(1.,-14)) word=nearest_even(std::ldexp(mag,24));
    else {
        int exponent = 0;
        std::frexp(mag,&exponent);
        word = (static_cast<unsigned>(exponent+13)<<10u)+nearest_even(std::ldexp(mag,11-exponent));
    }
    return static_cast<std::uint16_t>(sign|word);
}

void decode_into_native() {
    constexpr std::size_t stride = 2*width+7, head_offset = width;
    constexpr std::uint16_t blank = 0x7babu;
    Device<std::uint8_t> kc(rows*sg::code_bytes);
    Device<std::uint16_t> ks(rows*sg::fine_key_scale_words);
    Device<std::uint16_t> dst(rows*stride);
    Device<sg::Status> status(rows);
    std::vector<std::uint8_t> codes(rows*sg::code_bytes,0);
    std::vector<std::uint16_t> scales(rows*sg::fine_key_scale_words,0x3c00u);
    // Earlier and later rows are corrupt on purpose; row-1-only decode
    // never opens them. In row 1 force subnormal halfway cases across
    // three H16 blocks and test preserved negative underflow to -0.
    codes[0]=8;
    scales[2*sg::fine_key_scale_words]=0x7c00u;
    const auto ofs=sg::code_bytes;
    codes[ofs]=2;
    codes[ofs+8]=6;
    codes[ofs+16]=0x0eu;
    scales[sg::fine_key_scale_words]=1u;
    for (std::size_t i=32;i<sg::code_bytes;++i)
        codes[ofs+i]=static_cast<std::uint8_t>(((i%7)+1) | (unsigned(15-i%7)<<4));
    scales[sg::fine_key_scale_words+1]=0x4567u;
    scales[sg::fine_key_scale_words+2]=0x26abu;
    scales[sg::fine_key_scale_words+3]=0x51c5u;
    kc.put(codes);
    ks.put(scales);
    dst.put(std::vector<std::uint16_t>(rows*stride,blank));
    const sg::ConstFineKeyRows src{kc.ptr,ks.ptr,rows};
    const auto decode = [&](std::size_t start,std::size_t count) {
        return sg::decode_fine_key_g64_native_f16(src,start,count,dst.ptr+head_offset,stride,status.ptr,nullptr);
    };
    ck(decode(1,1));
    require(status.get()[0]==sg::Status::ok,"unexpected status for isolated valid row");

    sd::FineKey serialized;
    std::copy(codes.begin()+ofs,codes.begin()+2*ofs,serialized.begin());
    for (std::size_t g=0;g<sg::fine_key_scale_words;++g) {
        const auto word=scales[sg::fine_key_scale_words+g];
        serialized[sg::code_bytes+2*g]=static_cast<std::uint8_t>(word&255u);
        serialized[sg::code_bytes+2*g+1]=static_cast<std::uint8_t>(word>>8);
    }
    const auto cpu=herd::saw::wht(herd::saw::decode(sd::unpack_fine_key(serialized)),16);
    const auto start=stride+head_offset;
    auto snapshot=dst.get();
    for (std::size_t i=0;i<snapshot.size();++i)
        require(snapshot[i]==(i>=start && i<start+width?expected_half(cpu[i-start]):blank),
                "native FP16 bits/offset, padding, or row boundary mismatch");
    require(snapshot[start]==0 && snapshot[start+16]==2 && snapshot[start+32]==0x8000u,
            "binary16 subnormal ties or signed zero mismatch");

    // Valid row reconstructs even in a mixed span; both invalid rows leave
    // the entire native row untouched. Overflow differs from bad packing.
    ck(decode(0,rows));
    auto state=status.get();
    require(state[0]==sg::Status::invalid_packed && state[1]==sg::Status::ok &&
            state[2]==sg::Status::invalid_packed && dst.get()==snapshot,
            "mixed decode corruption was not isolated");
    for (std::size_t g=0;g<sg::fine_key_scale_words;++g)
        scales[2*sg::fine_key_scale_words+g]=0x7bffu;
    std::fill(codes.begin()+2*ofs,codes.end(),0x77);
    kc.put(codes);
    ks.put(scales);
    ck(decode(2,1));
    require(status.get()[0]==sg::Status::scale_overflow && dst.get()==snapshot,
            "native FP16 overflow partially committed a row");
    require(decode(rows,1)==hipErrorInvalidValue && decode(0,0)==hipErrorInvalidValue,
            "out-of-range span");
    require(sg::decode_fine_key_g64_native_f16(src,1,1,dst.ptr,width-1,status.ptr,nullptr)
        ==hipErrorInvalidValue,"undersized native row stride");
    require(sg::decode_fine_key_g64_native_f16(src,1,1,dst.ptr,std::numeric_limits<std::size_t>::max(),
        status.ptr,nullptr)==hipErrorInvalidValue,"overflowed native row stride");
    require(sg::decode_fine_key_g64_native_f16(src,0,1,reinterpret_cast<std::uint16_t*>(kc.ptr),
        width,status.ptr,nullptr)==hipErrorInvalidValue,"packed-code alias");
    require(sg::decode_fine_key_g64_native_f16(src,0,1,dst.ptr,width,reinterpret_cast<sg::Status*>(dst.ptr),
        nullptr)==hipErrorInvalidValue,"status/output alias");
}

}  // namespace

int main() {
    try { valid_span_and_errors(); decode_into_native(); }
    catch(const std::exception& failure) { std::cerr << failure.what() << '\n'; return 1; }
}
