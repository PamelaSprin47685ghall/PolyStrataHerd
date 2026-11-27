#include <dflash2/forward_gpu.hpp>
#include <dflash2/gguf_provider.hpp>
#include <dflash2/context_gpu.hpp>
#include <dflash2/attention_gpu.hpp>
#include <dflash2/dynamic_conv_gpu.hpp>
#include <dflash2/elementwise_gpu.hpp>
#include <hip/hip_runtime.h>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace herd::dflash2 {
namespace {
void check(hipError_t e) { if(e!=hipSuccess) throw std::runtime_error(std::string("DFlash2 GPU forward: ")+hipGetErrorString(e)); }
template<class T> struct Buffer {
 T* p=nullptr; size_t n;
 Buffer(const GgufMatrixProvider& provider, size_t slot, size_t count):n(count) {
  if(n) p=static_cast<T*>(provider.forward_workspace(slot,n*sizeof(T)));
 }
 Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
 void upload(const T* src, hipStream_t s) { if(n) check(hipMemcpyAsync(p,src,n*sizeof(T),hipMemcpyHostToDevice,s)); }
};
void require(bool b) { if(!b) throw std::invalid_argument("DFlash2 GPU forward: invalid geometry, weight or pointer"); }
}
std::vector<float> forward_gpu(const ModelWeights& m,const GgufMatrixProvider& p,const float* features,int ctx,const int64_t* cp,const float* emb,int rows,const int64_t* pos) {
 require(m.hidden>0 && m.intermediate>0 && m.taps>0 && m.group_size>0 && m.kernel>0 && m.hidden%m.group_size==0 && m.query_heads>0 && m.kv_heads>0 && m.query_heads%m.kv_heads==0 && m.head_dim>0 && m.rotary_dim>=0 && m.rotary_dim<=m.head_dim && m.rotary_dim%2==0 && m.epsilon>0 && std::isfinite(m.epsilon) && m.rope_theta>0 && std::isfinite(m.rope_theta) && m.sliding_window>=0 && !m.layers.empty() && ctx>=0 && rows>0 && rows<=8 && emb && pos && (!ctx || (features && cp)));
 require(m.hidden<=std::numeric_limits<int>::max()/m.taps && m.query_heads<=std::numeric_limits<int>::max()/m.head_dim && m.kv_heads<=std::numeric_limits<int>::max()/m.head_dim && ctx<=std::numeric_limits<int>::max()-rows && m.kernel<=std::numeric_limits<int>::max()/2/(m.hidden/m.group_size));
 const int h=m.hidden, ff=m.intermediate, qw=m.query_heads*m.head_dim, kw=m.kv_heads*m.head_dim, half=m.kernel*(h/m.group_size), total=ctx+rows;
 const size_t nr=size_t(rows)*h;
 require(m.context_norm.size()==size_t(h) && m.output_norm.size()==size_t(h));
 for(const auto& l:m.layers) require(l.attention_norm.size()==size_t(h) && l.ffn_norm.size()==size_t(h) && l.query_norm.size()==size_t(m.head_dim) && l.key_norm.size()==size_t(m.head_dim) && l.attention_conv_base.size()==size_t(2)*m.kernel*h && l.ffn_conv_base.size()==size_t(2)*m.kernel*h);
 for(int i=0;i<ctx;++i) require(cp[i]>=0); for(int i=0;i<rows;++i) require(pos[i]>=0);
 auto s=static_cast<hipStream_t>(p.stream());
 const bool profile=std::getenv("HERD_DFLASH2_PROFILE")!=nullptr;
 using Clock=std::chrono::steady_clock;
 auto tick=Clock::now();
 auto elapsed=[&]() { check(hipStreamSynchronize(s)); auto now=Clock::now(); double ms=std::chrono::duration<double,std::milli>(now-tick).count(); tick=now; return ms; };
 Buffer<float> feat(p,0,size_t(ctx)*h*m.taps), context(p,1,size_t(ctx)*h), hidden(p,2,nr), x(p,3,nr), conv(p,4,nr), convout(p,5,nr), dyn(p,6,size_t(rows)*2*half), da(p,7,size_t(rows)*half), db(p,8,size_t(rows)*half), query(p,9,size_t(rows)*qw), keys(p,10,size_t(total)*kw), vals(p,11,size_t(total)*kw), att(p,12,size_t(rows)*qw), gate(p,13,size_t(rows)*ff), up(p,14,size_t(rows)*ff), w(p,15,size_t(2)*m.kernel*h), norm(p,16,h), qnorm(p,17,m.head_dim), knorm(p,18,m.head_dim);
 Buffer<int64_t> cpos(p,19,total), bpos(p,20,rows);
 Buffer<float> attention_scratch(p,21,(size_t(rows)*m.query_heads+size_t(total)*m.kv_heads)*m.head_dim);
 feat.upload(features,s); hidden.upload(emb,s); bpos.upload(pos,s);
 if(ctx) check(hipMemcpyAsync(cpos.p,cp,size_t(ctx)*sizeof(int64_t),hipMemcpyHostToDevice,s));
 check(hipMemcpyAsync(cpos.p+ctx,pos,size_t(rows)*sizeof(int64_t),hipMemcpyHostToDevice,s));
 if(ctx) { norm.upload(m.context_norm.data(),s); prepare_context_gpu(p,feat.p,norm.p,context.p,ctx,h,m.taps,m.epsilon); }
 double context_ms=profile?elapsed():0;
 auto copy=[&](float* dst,const float* src,size_t n){ check(hipMemcpyAsync(dst,src,n*sizeof(float),hipMemcpyDeviceToDevice,s)); };
 auto project=[&](Matrix a,int l,const float* in,float* out,int n,int iw,int ow){ if(n) p.project_device(a,l,in,out,n,iw,ow); };
 auto split=[&](){ check(hipMemcpy2DAsync(da.p,size_t(half)*sizeof(float),dyn.p,size_t(2*half)*sizeof(float),size_t(half)*sizeof(float),rows,hipMemcpyDeviceToDevice,s)); check(hipMemcpy2DAsync(db.p,size_t(half)*sizeof(float),dyn.p+half,size_t(2*half)*sizeof(float),size_t(half)*sizeof(float),rows,hipMemcpyDeviceToDevice,s)); };
 for(size_t i=0;i<m.layers.size();++i) {
  const auto& l=m.layers[i]; copy(x.p,hidden.p,nr); norm.upload(l.attention_norm.data(),s); gpu::rms_norm_heads(x.p,rows,1,h,norm.p,m.epsilon,s);
  w.upload(l.attention_conv_base.data(),s); project(Matrix::AttnConv,int(i),x.p,dyn.p,rows,h,2*half); split(); grouped_dynamic_conv_gpu(x.p,da.p,w.p,conv.p,rows,h,m.group_size,m.kernel,s);
  project(Matrix::Query,int(i),conv.p,query.p,rows,h,qw);
  project(Matrix::Key,int(i),context.p,keys.p,ctx,h,kw); project(Matrix::Value,int(i),context.p,vals.p,ctx,h,kw);
  project(Matrix::Key,int(i),conv.p,keys.p+size_t(ctx)*kw,rows,h,kw); project(Matrix::Value,int(i),conv.p,vals.p+size_t(ctx)*kw,rows,h,kw);
  qnorm.upload(l.query_norm.data(),s); knorm.upload(l.key_norm.data(),s); gpu::attention_with_workspace(query.p,keys.p,vals.p,rows,total,m.query_heads,m.kv_heads,m.head_dim,qnorm.p,knorm.p,bpos.p,cpos.p,m.epsilon,m.rotary_dim,m.rope_theta,false,m.sliding_window,att.p,s,attention_scratch.p);
  project(Matrix::Output,int(i),att.p,x.p,rows,qw,h); grouped_dynamic_conv_gpu(x.p,db.p,w.p+size_t(m.kernel)*h,convout.p,rows,h,m.group_size,m.kernel,s); gpu::add_inplace(hidden.p,convout.p,nr,s);
  copy(x.p,hidden.p,nr); norm.upload(l.ffn_norm.data(),s); gpu::rms_norm_heads(x.p,rows,1,h,norm.p,m.epsilon,s);
  w.upload(l.ffn_conv_base.data(),s); project(Matrix::FfnConv,int(i),x.p,dyn.p,rows,h,2*half); split(); grouped_dynamic_conv_gpu(x.p,da.p,w.p,conv.p,rows,h,m.group_size,m.kernel,s);
  project(Matrix::Gate,int(i),conv.p,gate.p,rows,h,ff); project(Matrix::Up,int(i),conv.p,up.p,rows,h,ff); gpu::swiglu(gate.p,up.p,size_t(rows)*ff,s); project(Matrix::Down,int(i),gate.p,x.p,rows,ff,h); grouped_dynamic_conv_gpu(x.p,db.p,w.p+size_t(m.kernel)*h,convout.p,rows,h,m.group_size,m.kernel,s); gpu::add_inplace(hidden.p,convout.p,nr,s);
 }
 double layers_ms=profile?elapsed():0;
 norm.upload(m.output_norm.data(),s); gpu::rms_norm_heads(hidden.p,rows,1,h,norm.p,m.epsilon,s); std::vector<float> result(nr); check(hipMemcpyAsync(result.data(),hidden.p,nr*sizeof(float),hipMemcpyDeviceToHost,s)); check(hipStreamSynchronize(s));
 if(profile) std::fprintf(stderr,"[draft-forward] ctx=%d context=%.3f layers=%.3f output_copy=%.3f ms\n",ctx,context_ms,layers_ms,elapsed());
 return result;
}
}
