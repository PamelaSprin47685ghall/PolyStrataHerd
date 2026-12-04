#include "yarn_rows.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::poly {
void head_norm_rope_yarn(const float*, int, const float*, float*, int, int, int, float, long, int, float, void*, const RopeYarn&, const long long*);
}
#define CK(x) do { hipError_t e=(x); if(e!=hipSuccess) { std::fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,hipGetErrorString(e)); std::exit(1); } } while(0)

int main(int argc, char** argv) {
    int count=0; if (hipGetDeviceCount(&count)!=hipSuccess || !count) return 77;
    constexpr int dim=256, maxheads=16, maxrows=16, stride=512;
    const float theta=std::pow(1e7f,-2.f/64.f), eps=1e-6f;
    const strata::poly::RopeYarn yarn{0.5f,1.f,14.f,22.f,1.f+0.1f*std::log(2.f)};
    float *x,*w,*a,*b; long long* turns;
    CK(hipMalloc(&x,maxrows*maxheads*stride*sizeof(float))); CK(hipMalloc(&w,dim*sizeof(float)));
    CK(hipMalloc(&a,maxrows*maxheads*dim*sizeof(float))); CK(hipMalloc(&b,maxrows*maxheads*dim*sizeof(float)));
    CK(hipMalloc(&turns,2*maxrows*sizeof(long long)));
    std::vector<float> hx(maxrows*maxheads*stride), hw(dim), ha(maxrows*maxheads*dim), hb(ha.size());
    for(size_t i=0;i<hx.size();++i) hx[i]=float(int((i*37)%199)-99)/91.f;
    for(int i=0;i<dim;++i) hw[i]=0.7f+float(i%23)/31.f;
    CK(hipMemcpy(x,hx.data(),hx.size()*sizeof(float),hipMemcpyHostToDevice)); CK(hipMemcpy(w,hw.data(),dim*sizeof(float),hipMemcpyHostToDevice));
    hipStream_t stream; CK(hipStreamCreate(&stream));
    long long pos[2*maxrows];
    const long long positions[]={0,1,262143,262144,262145,524287,12345,524286};
    auto fillpos=[&](int phase) { for(int r=0;r<maxrows;++r) { pos[2*r]=positions[(r+phase)%8]; pos[2*r+1]=-1; } CK(hipMemcpyAsync(turns,pos,sizeof(pos),hipMemcpyHostToDevice,stream)); };
    auto baseline=[&](int rows,int heads,int xs,bool explicit_turns) {
        for(int r=0;r<rows;++r) strata::poly::head_norm_rope_yarn(x+size_t(r)*heads*xs,xs,w,a+size_t(r)*heads*dim,dim,heads,64,theta,r,1,eps,stream,yarn,explicit_turns?turns+2*r:nullptr);
    };
    auto batched=[&](int rows,int heads,int xs,bool explicit_turns) { herd::yarn::rotate_rows(x,xs,w,b,dim,heads,64,theta,rows,eps,stream,yarn,explicit_turns?turns:nullptr); };
    if(argc>1 && std::strcmp(argv[1],"--bench")==0) {
        hipGraph_t graphs[2]; hipGraphExec_t exec[2]; hipEvent_t start,stop; CK(hipEventCreate(&start)); CK(hipEventCreate(&stop));
        for(int rows: {1,4,6,8,10,13,16}) {
            fillpos(0); CK(hipStreamSynchronize(stream));
            for(int mode=0;mode<2;++mode) { CK(hipStreamBeginCapture(stream,hipStreamCaptureModeGlobal)); for(int l=0;l<10;++l) for(int h:{16,2}) { if(mode==0) baseline(rows,h,h==16?512:256,true); else batched(rows,h,h==16?512:256,true); } CK(hipStreamEndCapture(stream,&graphs[mode])); CK(hipGraphInstantiate(&exec[mode],graphs[mode],nullptr,nullptr,0)); }
            for(int mode: {0,1,1,0}) { for(int i=0;i<10;++i) CK(hipGraphLaunch(exec[mode],stream)); CK(hipStreamSynchronize(stream)); CK(hipEventRecord(start,stream)); for(int i=0;i<100;++i) CK(hipGraphLaunch(exec[mode],stream)); CK(hipEventRecord(stop,stream)); CK(hipEventSynchronize(stop)); float ms; CK(hipEventElapsedTime(&ms,start,stop)); std::printf("rows=%d mode=%c ms/round=%.6f\n",rows,mode?'A':'B',ms/100); }
            for(int mode=0;mode<2;++mode) { CK(hipGraphExecDestroy(exec[mode])); CK(hipGraphDestroy(graphs[mode])); }
        } return 0;
    }
    for(int heads: {2,16}) for(int xs: {256,512}) for(bool explicit_turns: {false,true}) for(int rows=1;rows<=16;++rows) {
        fillpos(0); baseline(rows,heads,xs,explicit_turns); batched(rows,heads,xs,explicit_turns);
        size_t bytes=size_t(rows)*heads*dim*sizeof(float);
        CK(hipMemcpyAsync(ha.data(),a,bytes,hipMemcpyDeviceToHost,stream)); CK(hipMemcpyAsync(hb.data(),b,bytes,hipMemcpyDeviceToHost,stream)); CK(hipStreamSynchronize(stream));
        if(std::memcmp(ha.data(),hb.data(),bytes)) { for(size_t i=0;i<bytes/sizeof(float);++i) if(ha[i]!=hb[i]) { std::fprintf(stderr,"parity rows=%d heads=%d stride=%d turns=%d i=%zu ref=%.9g got=%.9g\n",rows,heads,xs,explicit_turns,i,ha[i],hb[i]); break; } return 1; }
        hipGraph_t graph; hipGraphExec_t exec; CK(hipStreamBeginCapture(stream,hipStreamCaptureModeGlobal)); batched(rows,heads,xs,explicit_turns); CK(hipStreamEndCapture(stream,&graph)); CK(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        fillpos(1); baseline(rows,heads,xs,explicit_turns); CK(hipGraphLaunch(exec,stream)); CK(hipMemcpyAsync(ha.data(),a,bytes,hipMemcpyDeviceToHost,stream)); CK(hipMemcpyAsync(hb.data(),b,bytes,hipMemcpyDeviceToHost,stream)); CK(hipStreamSynchronize(stream));
        if(std::memcmp(ha.data(),hb.data(),bytes)) { std::fprintf(stderr,"graph parity rows=%d heads=%d stride=%d turns=%d\n",rows,heads,xs,explicit_turns); return 1; }
        // Replay with changed device positions must agree bit-for-bit with an eager launch.
        batched(rows,heads,xs,explicit_turns);
        CK(hipMemcpyAsync(ha.data(),b,bytes,hipMemcpyDeviceToHost,stream)); CK(hipStreamSynchronize(stream));
        if(std::memcmp(ha.data(),hb.data(),bytes)) { std::fprintf(stderr,"eager/graph mismatch rows=%d heads=%d\n",rows,heads); return 1; }
        // A shorter launch over the same data must preserve every prefix row exactly.
        for(int prefix=1;prefix<rows;++prefix) {
            batched(prefix,heads,xs,explicit_turns);
            size_t prefix_bytes=size_t(prefix)*heads*dim*sizeof(float);
            CK(hipMemcpyAsync(ha.data(),b,prefix_bytes,hipMemcpyDeviceToHost,stream)); CK(hipStreamSynchronize(stream));
            if(std::memcmp(ha.data(),hb.data(),prefix_bytes)) { std::fprintf(stderr,"prefix mismatch rows=%d prefix=%d heads=%d\n",rows,prefix,heads); return 1; }
        }
        CK(hipGraphExecDestroy(exec)); CK(hipGraphDestroy(graph));
    }
    std::puts("upstream row parity and graph replay: PASS");
    return 0;
}
