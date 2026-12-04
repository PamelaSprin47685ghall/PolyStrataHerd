#include "../include/attention_gpu.hpp"
#include "turbo3_reference.hpp"

#include <herd_gpu/runtime.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {
void hip_check(hipError_t status, const char *operation) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(status));
        std::exit(1);
    }
}
void require(bool condition, const char *message) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}
template<class T> struct Device {
    T *p = nullptr;
    explicit Device(size_t count) { hip_check(hipMalloc(reinterpret_cast<void **>(&p), count * sizeof(T)), "hipMalloc"); }
    ~Device() { if (p) hipFree(p); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
};
void upload(void *dst, const void *src, size_t n) { hip_check(hipMemcpy(dst, src, n, hipMemcpyHostToDevice), "upload"); }
void download(void *dst, const void *src, size_t n) { hip_check(hipMemcpy(dst, src, n, hipMemcpyDeviceToHost), "download"); }

void run_case(int heads, int kv_heads, int tokens, int pos, int max_keys,
              bool whole, bool dynamic, bool zero, bool large, bool q8 = false) {
    constexpr int dim = 256, groups = dim / 128, guard = 32;
    const int capacity = max_keys;
    const size_t ncache = size_t(capacity) * kv_heads * (q8 ? dim + dim / 16 : groups * turbo3_reference::bytes);
    const int key_width = kv_heads * dim;
    const size_t key_row_bytes = key_width + key_width / 16;
    const size_t nkcache = size_t(capacity) * key_row_bytes;
    const size_t nq = size_t(tokens) * heads * dim;
    std::vector<float> q(nq), key(size_t(capacity)*kv_heads*dim), value(key.size());
    std::mt19937 rng(0x8291u + heads*31 + tokens*7 + pos + whole*101 + dynamic*211 + large*401);
    std::normal_distribution<float> normal(0, 1);
    if (!zero) {
        for (float &x : q) x = normal(rng) * (large ? 40.0f : 1.0f);
        for (float &x : key) x = normal(rng) * (large ? 30.0f : 1.0f);
        for (float &x : value) x = normal(rng) * (large ? 8.0f : 1.0f);
    }
    std::vector<unsigned char> encoded_k(nkcache), encoded_v(ncache);
    std::vector<float> decoded_k(key.size()), decoded_v(value.size());
    for (int t=0; t<capacity; ++t) {
        turbo3_reference::encode_key(key.data()+size_t(t)*key_width,
                                     encoded_k.data()+size_t(t)*key_row_bytes,key_width);
        turbo3_reference::decode_key(encoded_k.data()+size_t(t)*key_row_bytes,
                                     decoded_k.data()+size_t(t)*key_width,key_width);
    }
    if (q8) {
        for (int t=0; t<capacity; ++t) {
            turbo3_reference::encode_key(value.data()+size_t(t)*key_width,
                                         encoded_v.data()+size_t(t)*key_row_bytes,key_width);
            turbo3_reference::decode_key(encoded_v.data()+size_t(t)*key_row_bytes,
                                         decoded_v.data()+size_t(t)*key_width,key_width);
        }
    } else for (int t=0; t<capacity; ++t) for (int h=0; h<kv_heads; ++h) for (int g=0; g<groups; ++g) {
        size_t src = (size_t(t)*kv_heads+h)*dim+g*128;
        size_t dst = ((size_t(t)*kv_heads+h)*groups+g)*turbo3_reference::bytes;
        turbo3_reference::encode(value.data()+src, encoded_v.data()+dst);
        turbo3_reference::decode(encoded_v.data()+dst, decoded_v.data()+src);
    }
    // A hand-packed Turbo3 block exercises every low/high-plane code in the
    // attention kernels independently of the encoder and decoder helpers.
    if (!zero && !q8) {
        unsigned char *b=encoded_v.data();
        std::fill(b,b+turbo3_reference::bytes,0);
        b[0]=0; b[1]=0x3c; // FP16 norm = 1
        for (int i=0;i<128;++i) {
            const int code=(i+i/8)%8;
            b[2+i/4] |= static_cast<unsigned char>((code&3)<<(2*(i%4)));
            b[34+i/8] |= static_cast<unsigned char>((code>>2)<<(i%8));
            decoded_v[i]=turbo3_reference::centroids[code];
        }
        turbo3_reference::wht(decoded_v.data(),true);
    }
    const float scale = 1.0f / std::sqrt(float(dim));
    std::vector<double> expected(nq, 0.0);
    for (int t=0; t<tokens; ++t) for (int h=0; h<heads; ++h) {
        const int end = dynamic ? std::min(capacity, pos + (whole ? tokens : t+1))
                                : pos + (whole ? tokens : t+1);
        const int kh = h / (heads / kv_heads);
        const size_t qb = (size_t(t)*heads+h)*dim;
        std::vector<double> scores(end);
        double maximum = -INFINITY;
        for (int k=0;k<end;++k) {
            const size_t kb=(size_t(k)*kv_heads+kh)*dim;
            double dot=0;
            for (int d=0;d<dim;++d) dot += double(q[qb+d])*decoded_k[kb+d];
            scores[k]=dot*double(scale);
            maximum=std::max(maximum,scores[k]);
        }
        double denom=0;
        for (double &s : scores) { s=std::exp(s-maximum); denom+=s; }
        for (int k=0;k<end;++k) {
            const size_t vb=(size_t(k)*kv_heads+kh)*dim;
            for (int d=0;d<dim;++d) expected[qb+d] += scores[k]*decoded_v[vb+d]/denom;
        }
    }
    Device<float> dq(nq), dout(nq+2*guard), scratch(size_t(2)*heads*capacity);
    Device<unsigned char> dk(nkcache), dv(ncache);
    Device<long long> dat(1);
    std::vector<float> output(nq+2*guard, -12345.0f);
    upload(dq.p,q.data(),nq*sizeof(float));
    upload(dk.p,encoded_k.data(),nkcache);
    upload(dv.p,encoded_v.data(),ncache);
    upload(dout.p,output.data(),output.size()*sizeof(float));
    long long at=pos;
    if (dynamic) upload(dat.p,&at,sizeof(at));
    // Deliberately pass a different host position when the device pointer is used.
    herd::turbo3::attend(dq.p,dk.p,dv.p,dout.p+guard,dim,heads,kv_heads,
                         dynamic ? 0 : pos,tokens,whole,dynamic ? dat.p : nullptr,
                         max_keys,scale,nullptr,q8,scratch.p,2,capacity);
    hip_check(hipDeviceSynchronize(),"attention synchronize");
    download(output.data(),dout.p,output.size()*sizeof(float));
    for (int i=0;i<guard;++i)
        require(output[i]==-12345.0f && output[guard+nq+i]==-12345.0f,"attention wrote beyond output");
    for (size_t i=0;i<nq;++i) {
        double actual=output[guard+i], want=expected[i];
        if (!std::isfinite(actual) || std::fabs(actual-want) > (large ? 0.015 : 0.00015)*(1.0+std::fabs(want))) {
            std::fprintf(stderr,"attention mismatch: heads=%d kv=%d tokens=%d pos=%d whole=%d dynamic=%d zero=%d large=%d index=%zu got=%.9g expected=%.9g\n",
                         heads,kv_heads,tokens,pos,whole,dynamic,zero,large,i,actual,want);
            std::exit(1);
        }
    }
    if (q8) {
        // Emulate the upstream per8 score tree, 256-thread softmax, and
        // 32 independently accumulated value shares in float arithmetic.
        for (int t=0; t<tokens; ++t) for (int h=0; h<heads; ++h) {
            const int end = dynamic ? std::min(capacity, pos + (whole ? tokens : t+1))
                                    : pos + (whole ? tokens : t+1);
            const int kh=h/(heads/kv_heads);
            const size_t qb=(size_t(t)*heads+h)*dim;
            std::vector<float> weights(end);
            for (int k=0;k<end;++k) {
                float lane[32] = {};
                const size_t kb=(size_t(k)*kv_heads+kh)*dim;
                for (int l=0;l<32;++l) for (int step=0;step<2;++step)
                    for (int j=0;j<4;++j) {
                        const int d=step*128+4*l+j;
                        lane[l]=std::fma(q[qb+d],decoded_k[kb+d],lane[l]);
                    }
                for (int off=16;off;off>>=1)
                    for (int l=0;l<off;++l) lane[l]+=lane[l+off];
                weights[k]=lane[0]*scale;
            }
            float partial[256];
            std::fill(partial,partial+256,-INFINITY);
            for (int l=0;l<256;++l)
                for (int k=l;k<end;k+=256) partial[l]=std::fmax(partial[l],weights[k]);
            for (int w=0;w<8;++w) for (int off=16;off;off>>=1)
                for (int l=0;l<off;++l) partial[w*32+l]=std::fmax(partial[w*32+l],partial[w*32+l+off]);
            float mx=partial[0];
            for (int w=1;w<8;++w) mx=std::fmax(mx,partial[w*32]);
            std::fill(partial,partial+256,0.0f);
            for (int l=0;l<256;++l) for (int k=l;k<end;k+=256) {
                weights[k]=std::exp(weights[k]-mx);
                partial[l]+=weights[k];
            }
            for (int w=0;w<8;++w) for (int off=16;off;off>>=1)
                for (int l=0;l<off;++l) partial[w*32+l]+=partial[w*32+l+off];
            float sum=0.0f;
            for (int w=0;w<8;++w) sum+=partial[w*32];
            const float inv=sum>0.0f ? 1.0f/sum : 0.0f;
            for (float& weight:weights) weight*=inv;
            for (int d=0;d<dim;++d) {
                float sumv=0.0f;
                for (int s=0;s<32;++s) {
                    float part=0.0f;
                    for (int k=s;k<end;k+=32)
                        part=std::fma(weights[k],decoded_v[(size_t(k)*kv_heads+kh)*dim+d],part);
                    if (!s) sumv=part; else sumv+=part;
                }
                const float got=output[guard+qb+d];
                require(std::isfinite(got) && std::fabs(got-sumv)<=2e-6f*(1+std::fabs(sumv)),
                        "Q8 attention differs from upstream-order float reference");
            }
        }
    }
    // Exercise online state with uneven local chunks, including a fully
    // masked final chunk. Each prefix is finalized separately and compared
    // against a float64 reference, so both first and last transitions matter.
    if (!dynamic && !whole && pos==2 && tokens==3) {
        Device<float> state(nq+2*guard), ml(size_t(tokens)*heads*2);
        const int chunks[] = {1, 2, 3, 2};
        const int row_bytes=q8 ? int(key_row_bytes) : kv_heads*groups*turbo3_reference::bytes;
        for (int limit=1;limit<=4;++limit) {
            upload(state.p,output.data(),output.size()*sizeof(float));
            int first_key=0;
            for (int c=0;c<limit;++c) {
                herd::turbo3::attend_chunk(dq.p,dk.p+size_t(first_key)*key_row_bytes,
                    dv.p+size_t(first_key)*row_bytes,state.p+guard,ml.p,dim,heads,kv_heads,
                    pos,tokens,false,first_key,chunks[c],c==0,c==limit-1,scale,nullptr,q8);
                first_key+=chunks[c];
            }
            hip_check(hipDeviceSynchronize(),"chunk attention synchronize");
            download(output.data(),state.p,output.size()*sizeof(float));
            for (int i=0;i<guard;++i)
                require(output[i]==-12345.0f && output[guard+nq+i]==-12345.0f,"chunk wrote beyond output");
            for (int t=0;t<tokens;++t) for (int h=0;h<heads;++h) {
                const int end=std::min(first_key,pos+t+1), kh=h/(heads/kv_heads);
                const size_t qb=(size_t(t)*heads+h)*dim;
                std::vector<double> weights(end);
                double max_score=-INFINITY, denom=0;
                for (int k=0;k<end;++k) {
                    double dot=0; size_t kb=(size_t(k)*kv_heads+kh)*dim;
                    for (int d=0;d<dim;++d) dot+=double(q[qb+d])*decoded_k[kb+d];
                    weights[k]=dot*double(scale); max_score=std::max(max_score,weights[k]);
                }
                for (double &w:weights) { w=std::exp(w-max_score); denom+=w; }
                for (int d=0;d<dim;++d) {
                    double want=0;
                    for (int k=0;k<end;++k)
                        want+=weights[k]*decoded_v[(size_t(k)*kv_heads+kh)*dim+d]/denom;
                    double got=output[guard+qb+d];
                    require(std::isfinite(got) && std::fabs(got-want) <=
                        (large ? 0.015 : 0.00015)*(1+std::fabs(want)),"chunk attention mismatch");
                }
            }
        }
        // A first-and-last chunk entirely beyond every causal boundary has
        // an empty softmax, which must produce finite zero, not NaN.
        herd::turbo3::attend_chunk(dq.p,dk.p+size_t(6)*key_row_bytes,
            dv.p+size_t(6)*row_bytes,state.p+guard,ml.p,dim,heads,kv_heads,
            pos,tokens,false,6,2,true,true,scale,nullptr,q8);
        hip_check(hipDeviceSynchronize(),"fully masked chunk synchronize");
        download(output.data(),state.p,output.size()*sizeof(float));
        for (size_t i=0;i<nq;++i)
            require(std::isfinite(output[guard+i]) && output[guard+i]==0.0f,"fully masked chunk must be finite zero");
    }
}
}

int main() {
    int device=0; hipDeviceProp_t prop{};
    hip_check(hipGetDevice(&device),"hipGetDevice");
    hip_check(hipGetDeviceProperties(&prop,device),"hipGetDeviceProperties");
#if defined(__CUDACC__) && !defined(__HIPCC__)
    require(prop.major == 8 && prop.minor == 6, "requires sm_86");
#else
    require(std::string(prop.gcnArchName).find("gfx1030")==0,"requires gfx1030");
#endif
    run_case(4,2,3,2,8,false,false,false,false); // causal GQA
    run_case(4,2,3,2,8,true,false,false,false);  // whole sequence
    run_case(4,2,4,4,6,false,true,false,false); // device position and clamp
    run_case(4,2,3,4,6,true,true,false,false);
    run_case(2,1,3,0,4,false,false,true,false);
    run_case(4,2,3,2,8,false,false,false,true); // stable softmax at large logits
    run_case(4,2,3,2,8,false,false,false,false,true); // Q8 V, including streamed chunks
    run_case(4,2,3,2,8,true,false,false,false,true);
    run_case(4,2,4,4,6,false,true,false,false,true);
    run_case(2,1,3,0,4,false,false,true,false,true);
    run_case(4,2,3,300,304,false,false,false,false,true);

    // Exercise GQA with query ranges straddling successively larger cache
    // boundaries. The same float64 reference checks every output component;
    // these cases do not assume a particular split size or reduction order.
    run_case(16,2,1,0,1,false,false,false,false);
    // One token over a long cache: past the merged kernel's key gate, decode
    // must take the per-head split path, whose grid keeps count=1 harmless.
    run_case(16,2,1,1023,1026,false,false,false,false);
    run_case(16,2,3,127,130,false,false,false,false);
    run_case(16,2,3,255,258,true,false,false,false);
    run_case(16,2,3,511,514,false,false,false,true);
    run_case(16,2,3,1023,1026,false,false,false,false);
    // Device position differs from the host argument and the last queries
    // extend beyond capacity, for both causal and whole attention.
    run_case(16,2,4,511,513,false,true,false,false);
    run_case(16,2,4,1023,1025,true,true,false,false);
    // Keep the Q8 diagnostic path under the same GQA and long-context gate.
    run_case(16,2,3,255,258,false,false,false,false,true);
    std::puts("turbo3 attention tests passed");
    return 0;
}
