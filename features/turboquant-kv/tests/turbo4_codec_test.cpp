#include "../include/turbo4_gpu.hpp"
#include "turbo4_reference.hpp"

#include <herd_gpu/runtime.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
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
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};
void copy_to(void *d, const void *s, size_t n) { check(hipMemcpy(d,s,n,hipMemcpyHostToDevice),"host to device"); }
void copy_from(void *d, const void *s, size_t n) { check(hipMemcpy(d,s,n,hipMemcpyDeviceToHost),"device to host"); }

// A unit vector whose rotated image has coordinate slot at target and the rest
// equal. The encoder normalizes, so build the rotated frame and apply the
// inverse rotation to get an input the encoder maps back onto it.
void unit_vector_at(float *x, int slot, float target) {
    const float rest=std::sqrt(std::fmax(0.0f,(1.0f-target*target)/127.0f));
    std::fill(x,x+128,rest);
    x[slot]=target;
    turbo4_reference::wht(x,true);
}

void run_format_cases() {
    constexpr int B=turbo4_reference::bytes;
    constexpr int threshold_rows=15*2, code_rows=16*8, rows=threshold_rows+code_rows;
    std::vector<float> input(size_t(rows)*128), gathered(128);
    for (int i=0;i<15;++i) {
        const float boundary=turbo4_reference::midpoints[i];
        require(turbo4_reference::index(std::nextafter(boundary, -INFINITY))==i,
                "oracle threshold lower side");
        require(turbo4_reference::index(boundary)==i+1,"oracle threshold equality");
        for (int side=0;side<2;++side)
            unit_vector_at(input.data()+(2*i+side)*128,0,
                           boundary+(side ? 1e-5f : -1e-5f));
    }
    // Every code in every nibble position of the packed row.
    for (int code=0;code<16;++code) for (int slot=0;slot<8;++slot)
        unit_vector_at(input.data()+(threshold_rows+code*8+slot)*128,slot,
                       turbo4_reference::centroids[code]);

    Device<float> din(input.size());
    Device<uint8_t> cache(size_t(rows)*B);
    std::vector<uint8_t> actual(size_t(rows)*B);
    copy_to(din.p,input.data(),input.size()*sizeof(float));
    herd::turbo4::store_key(din.p,cache.p,128,0,rows,nullptr,nullptr);
    check(hipDeviceSynchronize(),"format store synchronize");
    copy_from(actual.data(),cache.p,actual.size());

    for (int i=0;i<15;++i) for (int side=0;side<2;++side) {
        const uint8_t *b=actual.data()+(2*i+side)*B;
        require(int(b[2]&15)==i+side,"GPU threshold selection");
    }
    for (int code=0;code<16;++code) for (int slot=0;slot<8;++slot) {
        const uint8_t *b=actual.data()+(threshold_rows+code*8+slot)*B;
        require(int((b[2+slot/2]>>(4*(slot%2)))&15)==code,"Turbo4 nibble packing");
    }

    // Byte-for-byte agreement with the oracle on random and edge rows.
    std::mt19937 rng(0x74u);
    std::normal_distribution<float> normal(0.0f,1.0f);
    std::vector<float> extra(2*128);
    for (float &v:extra) v=normal(rng);
    for (int i=0;i<32;++i) extra[i]=0.0f;
    extra[0]=127.0f; extra[32+1]=-127.0f;
    Device<float> dexn(extra.size());
    Device<uint8_t> ecache(2*B);
    std::vector<uint8_t> eactual(2*B);
    copy_to(dexn.p,extra.data(),extra.size()*sizeof(float));
    herd::turbo4::store_key(dexn.p,ecache.p,128,0,2,nullptr,nullptr);
    check(hipDeviceSynchronize(),"oracle store synchronize");
    copy_from(eactual.data(),ecache.p,eactual.size());
    for (int r=0;r<2;++r) {
        uint8_t reference[B];
        turbo4_reference::encode4(extra.data()+r*128,reference);
        require(std::memcmp(reference,eactual.data()+r*B,B)==0,"GPU block matches oracle bytes");
    }

    // Decode an independently built block that holds every code value.
    uint8_t block[B];
    std::fill(block,block+B,0);
    block[0]=0; block[1]=0x3c;  // FP16 1.0
    for (int i=0;i<128;++i) block[2+i/2] |= uint8_t(((i+i/8)&15)<<((i%2)*4));
    copy_to(cache.p,block,B);
    // gather() writes through a device buffer: handing a host pointer to the decode
    // kernel is an illegal access, not a slow path.
    Device<float> dg(128);
    herd::turbo4::gather(cache.p,dg.p,128,0,1,nullptr);
    check(hipDeviceSynchronize(),"gather synchronize");
    copy_from(gathered.data(),dg.p,128*sizeof(float));
    float decoded[128];
    turbo4_reference::decode4(block,decoded);
    for (int i=0;i<128;++i)
        require(std::fabs(gathered[i]-decoded[i])<2e-5f,"all-code gather");
}

// rotate_query() must move a query into the frame the keys are stored in, so the
// rotated dot product has to equal the dot product against the decoded key.
void run_inner_product() {
    constexpr int B=turbo4_reference::bytes;
    constexpr int width=512, rows=3, groups=width/128;
    std::mt19937 rng(0x9a3u);
    std::normal_distribution<float> normal(0.0f,1.0f);
    std::vector<float> keys(size_t(rows)*width), query(size_t(rows)*width);
    for (float &v:keys) v=normal(rng);
    for (float &v:query) v=normal(rng);

    Device<float> dk(keys.size()), dq(query.size());
    Device<uint8_t> cache(size_t(rows)*groups*B);
    copy_to(dk.p,keys.data(),keys.size()*sizeof(float));
    copy_to(dq.p,query.data(),query.size()*sizeof(float));
    herd::turbo4::store_key(dk.p,cache.p,width,0,rows,nullptr,nullptr);
    herd::turbo4::rotate_query(dq.p,width,rows,nullptr);
    check(hipDeviceSynchronize(),"inner-product synchronize");

    std::vector<uint8_t> blocks(size_t(rows)*groups*B);
    std::vector<float> rotated_query(query.size()), decoded(keys.size());
    copy_from(blocks.data(),cache.p,blocks.size());
    copy_from(rotated_query.data(),dq.p,rotated_query.size()*sizeof(float));
    herd::turbo4::gather(cache.p,dk.p,width,0,rows,nullptr);
    check(hipDeviceSynchronize(),"inner-product gather synchronize");
    copy_from(decoded.data(),dk.p,decoded.size()*sizeof(float));

    for (int r=0;r<rows;++r) {
        double in_frame=0.0, stored_frame=0.0;
        const uint8_t *row=blocks.data()+size_t(r)*groups*B;
        for (int g=0;g<groups;++g) {
            const uint8_t *blk=row+size_t(g)*B;
            const float alpha=turbo4_reference::from_half(uint16_t(blk[0]|(blk[1]<<8)));
            for (int i=0;i<128;++i) {
                const int q=(blk[2+i/2]>>((i%2)*4))&15;
                const int j=g*128+i;
                stored_frame+=double(turbo4_reference::centroids[q])*alpha*rotated_query[size_t(r)*width+j];
                in_frame+=double(decoded[size_t(r)*width+j])*query[size_t(r)*width+j];
            }
        }
        const double scale=std::fmax(1.0,std::fabs(in_frame));
        require(std::fabs(in_frame-stored_frame)/scale<2e-4,
                "rotated query inner product matches decoded key");
    }
}
}  // namespace

int main() {
    require(herd::turbo4::kBlockBytes==66,"Turbo4 block is 66 bytes");
    require(herd::turbo4::kBlockValues==128,"Turbo4 block holds 128 values");
    run_format_cases();
    run_inner_product();
    std::printf("turbo4 codec: PASS\n");
    return 0;
}
