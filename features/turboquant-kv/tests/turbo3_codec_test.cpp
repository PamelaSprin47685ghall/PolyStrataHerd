#include "../include/turbo3_gpu.hpp"
#include "turbo3_reference.hpp"

#include <herd_gpu/runtime.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {
void check(hipError_t e, const char *what) {
    if (e != hipSuccess) { std::fprintf(stderr,"%s: %s\n",what,hipGetErrorString(e)); std::exit(1); }
}
void require(bool ok, const char *what) {
    if (!ok) { std::fprintf(stderr,"FAIL: %s\n",what); std::exit(1); }
}
template<class T> struct Device {
    T *p=nullptr;
    explicit Device(size_t n) { check(hipMalloc(reinterpret_cast<void **>(&p),n*sizeof(T)),"hipMalloc"); }
    ~Device() { if (p) hipFree(p); }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};
void copy_to(void *d, const void *s, size_t n) { check(hipMemcpy(d,s,n,hipMemcpyHostToDevice),"host to device"); }
void copy_from(void *d, const void *s, size_t n) { check(hipMemcpy(d,s,n,hipMemcpyDeviceToHost),"device to host"); }

void run_format_cases() {
    // Probe both sides of every Atomic threshold, and equality in the oracle.
    constexpr int threshold_rows=7*2, code_rows=8*8, rows=threshold_rows+code_rows;
    std::vector<float> input(rows*128), gathered(128);
    for (int i=0;i<7;++i) {
        const float boundary=turbo3_reference::midpoints[i];
        require(turbo3_reference::index(std::nextafter(boundary, -INFINITY))==i,
                "threshold lower side");
        require(turbo3_reference::index(boundary)==i+1,"threshold equality");
        for (int side=0;side<2;++side) {
            float *x=input.data()+(2*i+side)*128;
            x[0]=boundary+(side ? 1e-5f : -1e-5f);
            const float rest=std::sqrt((1.0f-x[0]*x[0])/127.0f);
            std::fill(x+1,x+128,rest);
            turbo3_reference::wht(x,true);
        }
    }
    // Each of the eight indices in every high-plane bit position.
    // Use one target coordinate per unit vector.
    for (int code=0;code<8;++code) for (int slot=0;slot<8;++slot) {
        float *x=input.data()+(threshold_rows+code*8+slot)*128;
        const float c=turbo3_reference::centroids[code];
        const float rest=std::sqrt((1.0f-c*c)/127.0f);
        std::fill(x,x+128,rest);
        x[slot]=c;
        turbo3_reference::wht(x,true);
    }
    Device<float> din(input.size()), dout(128);
    Device<uint8_t> cache(rows*turbo3_reference::bytes);
    std::vector<uint8_t> actual(rows*turbo3_reference::bytes);
    copy_to(din.p,input.data(),input.size()*sizeof(float));
    herd::turbo3::store(din.p,cache.p,128,0,rows,nullptr,0,nullptr);
    check(hipDeviceSynchronize(),"format store synchronize");
    copy_from(actual.data(),cache.p,actual.size());
    for (int i=0;i<7;++i) for (int side=0;side<2;++side) {
        const uint8_t *b=actual.data()+(2*i+side)*turbo3_reference::bytes;
        const int index=(b[2]&3) | ((b[34]&1)<<2);
        require(index==i+side,"GPU threshold selection");
    }
    for (int code=0;code<8;++code) for (int slot=0;slot<8;++slot) {
        const uint8_t *b=actual.data()+(threshold_rows+code*8+slot)*turbo3_reference::bytes;
        const int index=((b[2+slot/4]>>(2*(slot%4)))&3) |
                        (((b[34+slot/8]>>(slot%8))&1)<<2);
        require(index==code,"Turbo3 bit-plane packing");
    }
    const int row=threshold_rows+7*8+7;
    const uint8_t *block=actual.data()+row*turbo3_reference::bytes;
    uint8_t reference[turbo3_reference::bytes];
    turbo3_reference::encode(input.data()+row*128,reference);
    const uint16_t actual_norm=uint16_t(block[0] | (block[1]<<8));
    const uint16_t expected_norm=uint16_t(reference[0] | (reference[1]<<8));
    require(std::abs(int(actual_norm)-int(expected_norm))<=1,"corrected norm");
    // Independently construct a block with all code values, in both halves.
    std::fill(reference,reference+turbo3_reference::bytes,0);
    reference[0]=0; reference[1]=0x3c; // FP16 1.0
    for (int i=0;i<128;++i) {
        const int code=(i+i/8)%8;
        reference[2+i/4] |= uint8_t((code&3)<<(2*(i%4)));
        reference[34+i/8] |= uint8_t((code>>2)<<(i%8));
    }
    copy_to(cache.p,reference,sizeof reference);
    herd::turbo3::gather(cache.p,dout.p,128,0,1,nullptr);
    check(hipDeviceSynchronize(),"format gather synchronize");
    copy_from(gathered.data(),dout.p,128*sizeof(float));
    float decoded[128];
    for (int i=0;i<128;++i) decoded[i]=turbo3_reference::centroids[(i+i/8)%8];
    turbo3_reference::wht(decoded,true);
    for (int i=0;i<128;++i)
        require(std::fabs(gathered[i]-decoded[i])<2e-5f,"all-code gather");
}

void run_key_case(int width, int capacity, int rows, int64_t pos, bool dynamic, int ring, bool zero) {
    constexpr int guard=64;
    const int row_bytes=width+width/16;
    std::vector<float> input(size_t(rows)*width);
    std::mt19937 rng(0x951u+width+rows+pos);
    std::normal_distribution<float> normal(0.0f,1.0f);
    if (!zero) for (float& x:input) x=normal(rng);
    // Include exact ties, extrema and all-zero blocks.
    if (!zero && width>=64) {
        for (int i=0;i<32;++i) input[i]=0;
        input[0]=127.0f; input[1]=0.5f; input[2]=1.5f;
        input[3]=-0.5f; input[4]=-1.5f; input[5]=-127.0f;
        for (int i=32;i<64;++i) input[i]=0;
    }
    std::vector<uint8_t> actual(size_t(capacity)*row_bytes+2*guard,0xa5), expected=actual;
    Device<float> din(input.size());
    Device<uint8_t> cache(actual.size());
    Device<long long> at(1);
    copy_to(din.p,input.data(),input.size()*sizeof(float));
    copy_to(cache.p,actual.data(),actual.size());
    long long device_pos=pos;
    if (dynamic) copy_to(at.p,&device_pos,sizeof device_pos);
    herd::turbo3::store_key(din.p,cache.p+guard,width,dynamic ? 0 : pos,rows,
                            dynamic ? at.p : nullptr,ring,nullptr);
    check(hipDeviceSynchronize(),"key store synchronize");
    copy_from(actual.data(),cache.p,actual.size());
    for (int r=0;r<rows;++r) {
        int64_t slot=pos+r;
        if (ring) slot=((slot%ring)+ring)%ring;
        turbo3_reference::encode_key(input.data()+size_t(r)*width,
                                     expected.data()+guard+size_t(slot)*row_bytes,width);
    }
    for (size_t i=0;i<actual.size();++i) {
        if (actual[i]!=expected[i]) {
            std::fprintf(stderr,"key store mismatch width=%d pos=%lld index=%zu got=%u expected=%u\n",
                         width,static_cast<long long>(pos),i,unsigned(actual[i]),unsigned(expected[i]));
            std::exit(1);
        }
    }
}

void run_case(int width, int capacity, int rows, int64_t pos, bool dynamic, int ring, bool zero) {
    constexpr int guard=64;
    const int row_bytes=width/128*turbo3_reference::bytes;
    const size_t cache_bytes=capacity*row_bytes;
    std::vector<float> input(rows*width), output(rows*width), expected(rows*width);
    std::mt19937 rng(0x12345u+width+pos+rows);
    std::normal_distribution<float> normal(0.0f,1.0f);
    if (!zero) for (float &v:input) v=normal(rng);
    std::vector<uint8_t> cache(cache_bytes+2*guard,0xa5), reference=cache;
    Device<float> din(input.size()), dout(output.size());
    Device<uint8_t> dc(cache.size());
    Device<long long> dat(1);
    copy_to(din.p,input.data(),input.size()*sizeof(float));
    copy_to(dc.p,cache.data(),cache.size());
    long long device_pos=pos;
    if (dynamic) copy_to(dat.p,&device_pos,sizeof device_pos);
    herd::turbo3::store(din.p,dc.p+guard,width,dynamic ? 0 : pos,rows,
                         dynamic ? dat.p : nullptr,ring,nullptr);
    check(hipDeviceSynchronize(),"store synchronize");
    copy_from(cache.data(),dc.p,cache.size());
    for (int r=0;r<rows;++r) {
        int slot=static_cast<int>(pos+r);
        if (ring) slot%=ring;
        for (int b=0;b<width/128;++b)
            turbo3_reference::encode(input.data()+r*width+b*128,
                                     reference.data()+guard+slot*row_bytes+b*turbo3_reference::bytes);
    }
    // Compare every unaddressed byte, including guards and inter-row gaps.
    std::vector<bool> touched(capacity,false);
    for (int r=0;r<rows;++r) touched[ring ? (pos+r)%ring : pos+r]=true;
    for (size_t i=0;i<cache.size();++i) {
        if (i<guard || i>=guard+cache_bytes || !touched[(i-guard)/row_bytes])
            require(cache[i]==0xa5,"store wrote outside addressed rows");
    }
    // Decode GPU bytes with the independent CPU oracle and compare every
    // gathered element. Also compare each store to the CPU encoding's result;
    // reduced GPU norm sums can differ by one half ULP near rounding ties.
    for (int slot=0;slot<capacity;++slot) if (touched[slot]) {
        std::vector<float> gpu_decoded(width), cpu_decoded(width), gathered(width);
        for (int b=0;b<width/128;++b) {
            auto offset=guard+slot*row_bytes+b*turbo3_reference::bytes;
            turbo3_reference::decode(cache.data()+offset,gpu_decoded.data()+b*128);
            turbo3_reference::decode(reference.data()+offset,cpu_decoded.data()+b*128);
        }
        herd::turbo3::gather(dc.p+guard,dout.p,width,slot,1,nullptr);
        check(hipDeviceSynchronize(),"gather synchronize");
        copy_from(gathered.data(),dout.p,width*sizeof(float));
        for (int i=0;i<width;++i) {
            require(std::isfinite(gathered[i]),"nonfinite gather");
            require(std::fabs(gathered[i]-gpu_decoded[i]) <= 2e-5f*(1+std::fabs(gpu_decoded[i])),"GPU gather differs from CPU decode");
            require(std::fabs(gathered[i]-cpu_decoded[i]) <= 0.004f*(1+std::fabs(cpu_decoded[i])),"GPU store differs from CPU encoding");
        }
    }
    // Gather from independently CPU-encoded blocks as well as GPU output.
    copy_to(dc.p,reference.data(),reference.size());
    for (int slot=0;slot<capacity;++slot) if (touched[slot]) {
        herd::turbo3::gather(dc.p+guard,dout.p,width,slot,1,nullptr);
        check(hipDeviceSynchronize(),"CPU-encoded gather synchronize");
        copy_from(output.data(),dout.p,width*sizeof(float));
        for (int b=0;b<width/128;++b)
            turbo3_reference::decode(reference.data()+guard+slot*row_bytes+b*turbo3_reference::bytes,expected.data()+b*128);
        for (int i=0;i<width;++i)
            require(std::fabs(output[i]-expected[i]) <= 2e-5f*(1+std::fabs(expected[i])),"CPU-encoded gather mismatch");
    }
    // Read multiple consecutive physical rows at a nonzero offset.
    if (!ring && rows>1) {
        herd::turbo3::gather(dc.p+guard,dout.p,width,pos,rows,nullptr);
        check(hipDeviceSynchronize(),"multirow gather synchronize");
        copy_from(output.data(),dout.p,output.size()*sizeof(float));
        double error=0, energy=0;
        for (int r=0;r<rows;++r) for (int b=0;b<width/128;++b)
            turbo3_reference::decode(reference.data()+guard+(pos+r)*row_bytes+b*turbo3_reference::bytes,
                                     expected.data()+r*width+b*128);
        for (size_t i=0;i<output.size();++i) {
            require(std::fabs(output[i]-expected[i]) <= 0.004f*(1+std::fabs(expected[i])),"multirow gather order");
            double d=output[i]-input[i]; error+=d*d; energy+=double(input[i])*input[i];
        }
        if (energy>0) require(error/energy<0.12,"excessive quantization distortion");
        else require(error==0,"zero input did not round trip to zero");
    }
}
}
int main() {
    hipDeviceProp_t prop{};
    int device=0; check(hipGetDevice(&device),"hipGetDevice");
    check(hipGetDeviceProperties(&prop,device),"hipGetDeviceProperties");
#if defined(__CUDACC__) && !defined(__HIPCC__)
    require(prop.major == 8 && prop.minor == 6, "requires sm_86");
#else
    require(std::string(prop.gcnArchName).find("gfx1030") == 0,"requires gfx1030");
#endif
    run_format_cases();
    run_key_case(32,6,2,2,false,0,true);
    run_key_case(256,8,3,2,false,0,false);
    run_key_case(384,8,3,3,true,0,false);
    run_key_case(256,7,3,5,true,7,false);
    run_key_case(128,5,3,-1,false,5,false);
    run_case(128,6,2,2,false,0,true);
    run_case(256,8,3,2,false,0,false);
    run_case(384,8,3,3,true,0,false);
    run_case(256,7,3,5,true,7,false);
    run_case(128,5,3,4,false,5,false);
    std::puts("turbo3 codec tests passed");
    return 0;
}
