#include <dflash2/attention_gpu.hpp>
#include <dflash2/attention.hpp>
#include <hip/hip_runtime.h>
#include <vector>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#define HIP(x) do { auto e=(x); if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); } while(0)
template<class T> T* device(const std::vector<T>& x) { T* p; HIP(hipMalloc(&p,x.size()*sizeof(T))); HIP(hipMemcpy(p,x.data(),x.size()*sizeof(T),hipMemcpyHostToDevice)); return p; }
int main() { try {
 constexpr int nq=3,nk=7,nh=4,nkh=2,dim=8;
 std::vector<float> q(nq*nh*dim),k(nk*nkh*dim),v(k.size()),qw(dim),kw(dim),ref(q.size()),out(q.size());
 for(size_t i=0;i<q.size();++i) q[i]=std::sin(i*.19);
 for(size_t i=0;i<k.size();++i) { k[i]=std::cos(i*.13); v[i]=std::sin(i*.09); }
 for(int i=0;i<dim;++i) {qw[i]=1+i*.02;kw[i]=1-i*.01;}
 std::vector<int64_t> qp{10,11,12},kp{5,6,7,8,9,10,11};
 auto dq=device(q),dk=device(k),dv=device(v),dqw=device(qw),dkw=device(kw),dy=device(out);
 auto dqp=device(qp),dkp=device(kp);
 for(bool causal: {false,true}) for(int window: {0,3}) for(int rot: {0,6}) {
  herd::dflash2::attention(q.data(),k.data(),v.data(),nq,nk,nh,nkh,dim,qw.data(),kw.data(),qp.data(),kp.data(),1e-5,rot,10000,causal,window,ref.data());
  herd::dflash2::gpu::attention(dq,dk,dv,nq,nk,nh,nkh,dim,dqw,dkw,dqp,dkp,1e-5,rot,10000,causal,window,dy,nullptr);
  HIP(hipDeviceSynchronize()); HIP(hipMemcpy(out.data(),dy,out.size()*sizeof(float),hipMemcpyDeviceToHost));
  for(size_t i=0;i<out.size();++i) if(std::abs(out[i]-ref[i])>2e-5) throw std::runtime_error("GPU attention differs from CPU reference");
 }
 for(void* p:{(void*)dq,(void*)dk,(void*)dv,(void*)dqw,(void*)dkw,(void*)dqp,(void*)dkp,(void*)dy}) HIP(hipFree(p));
 puts("GPU attention matches CPU reference"); return 0;
 } catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;} }
