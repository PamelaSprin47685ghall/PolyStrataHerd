#include <dflash2/forward_gpu.hpp>
#include <dflash2/gguf_provider.hpp>
#include <dflash2/context_gpu.hpp>
#include <dflash2/attention_gpu.hpp>
#include <dflash2/dynamic_conv_gpu.hpp>
#include <dflash2/elementwise_gpu.hpp>
#include <hip/hip_runtime.h>
#include <array>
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
std::vector<float> forward_gpu(const ModelWeights& m,const GgufMatrixProvider& p,const float* features,int ctx,const int64_t* cp,const float* emb,int rows,const int64_t* pos,const uint64_t revision) {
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
 // One plan for the round: how many prefix rows the cache already holds, and
 // the buffer the round writes into. A round after the first therefore
 // uploads and projects only the prefix rows it added, and the block's own
 // rows. `context` and `feat` shrink to the new rows; the cached rows stay in
 // the provider's Key/Value buffers untouched.
 const GgufMatrixProvider::PrefixPlan plan = p.prefix_plan(cp, ctx, revision, h, kw);
 const int cached = plan.reuse;          // prefix rows served by the cache
 const int fresh = ctx - cached;         // prefix rows this round projects
 // Slots 7, 8 and 15..18 are no longer allocated: the two convolution halves are
 // read in place from slot 6 through its row pitch, and every norm and
 // convolution base is a provider constant uploaded once. Slots 10 and 11 (the
 // Key and Value rows) moved to the provider's prefix cache, which owns one
 // contiguous span for the prefix and the block together. Slot numbers of the
 // remaining buffers are unchanged, so the workspace array keeps its size and
 // the unused entries simply stay null.
 Buffer<float> feat(p,0,size_t(fresh)*h*m.taps), context(p,1,size_t(fresh)*h), hidden(p,2,nr), x(p,3,nr), conv(p,4,nr), convout(p,5,nr), dyn(p,6,size_t(rows)*2*half), query(p,9,size_t(rows)*qw), att(p,12,size_t(rows)*qw), gate(p,13,size_t(rows)*ff), up(p,14,size_t(rows)*ff);
 Buffer<int64_t> cpos(p,19,total), bpos(p,20,rows);
 Buffer<float> attention_scratch(p,21,(size_t(rows)*m.query_heads+size_t(total)*m.kv_heads)*m.head_dim);
 // Only the rows this round adds leave the host: the cached rows were uploaded
 // when they were first projected, and re-uploading them would put the whole
 // prefix on the bus every round.
 hidden.upload(emb,s); bpos.upload(pos,s);
 if(fresh) check(hipMemcpyAsync(feat.p,features+size_t(cached)*h*m.taps,size_t(fresh)*h*m.taps*sizeof(float),hipMemcpyHostToDevice,s));
 if(ctx) check(hipMemcpyAsync(cpos.p,cp,size_t(ctx)*sizeof(int64_t),hipMemcpyHostToDevice,s));
 check(hipMemcpyAsync(cpos.p+ctx,pos,size_t(rows)*sizeof(int64_t),hipMemcpyHostToDevice,s));
 if(fresh) {
  // The context norm is one of the model's constants: uploaded on the first
  // round, and a lookup on every later one.
  prepare_context_gpu(p,feat.p,p.constant(m.context_norm.data(),size_t(h)*sizeof(float)),context.p,fresh,h,m.taps,m.epsilon);
 }
 // The reusable rows move into the buffer this round writes before any new row
 // lands there. Same stream as every projection, so no later read sees a
 // half-moved prefix.
 p.prefix_move(plan);
 double context_ms=profile?elapsed():0;
 auto project=[&](Matrix a,int l,const float* in,float* out,int n,int iw,int ow){ if(n) p.project_device(a,l,in,out,n,iw,ow); };

 for(size_t i=0;i<m.layers.size();++i) {
  const auto& l=m.layers[i];
  gpu::rms_norm_heads_into(hidden.p,x.p,rows,1,h,p.constant(l.attention_norm.data(),size_t(h)*sizeof(float)),m.epsilon,s);
  // Both convolution halves stay in `dyn`: the projection writes A and B
  // interleaved, and the kernel reads each half through the row pitch. Those are
  // the addresses the two split copies used to fill, so no value moves.
  project(Matrix::AttnConv,int(i),x.p,dyn.p,rows,h,2*half);
  grouped_dynamic_conv_gpu(x.p,dyn.p,p.constant(l.attention_conv_base.data(),size_t(2)*m.kernel*h*sizeof(float)),conv.p,rows,h,m.group_size,m.kernel,s,2*half);
  project(Matrix::Query,int(i),conv.p,query.p,rows,h,qw);
  float* const keys_i=p.prefix_keys(plan.target,int(i)); float* const vals_i=p.prefix_vals(plan.target,int(i));
  if(fresh){ project(Matrix::Key,int(i),context.p,keys_i+size_t(cached)*kw,fresh,h,kw); project(Matrix::Value,int(i),context.p,vals_i+size_t(cached)*kw,fresh,h,kw); }
  project(Matrix::Key,int(i),conv.p,keys_i+size_t(ctx)*kw,rows,h,kw); project(Matrix::Value,int(i),conv.p,vals_i+size_t(ctx)*kw,rows,h,kw);
  gpu::attention_with_workspace(query.p,keys_i,vals_i,rows,total,m.query_heads,m.kv_heads,m.head_dim,
      p.constant(l.query_norm.data(),size_t(m.head_dim)*sizeof(float)),
      p.constant(l.key_norm.data(),size_t(m.head_dim)*sizeof(float)),
      bpos.p,cpos.p,m.epsilon,m.rotary_dim,m.rope_theta,false,m.sliding_window,att.p,s,attention_scratch.p);
  project(Matrix::Output,int(i),att.p,x.p,rows,qw,h); grouped_dynamic_conv_gpu(x.p,dyn.p+half,p.constant(l.attention_conv_base.data(),size_t(2)*m.kernel*h*sizeof(float))+size_t(m.kernel)*h,convout.p,rows,h,m.group_size,m.kernel,s,2*half); gpu::add_inplace(hidden.p,convout.p,nr,s);
  gpu::rms_norm_heads_into(hidden.p,x.p,rows,1,h,p.constant(l.ffn_norm.data(),size_t(h)*sizeof(float)),m.epsilon,s);
  project(Matrix::FfnConv,int(i),x.p,dyn.p,rows,h,2*half); grouped_dynamic_conv_gpu(x.p,dyn.p,p.constant(l.ffn_conv_base.data(),size_t(2)*m.kernel*h*sizeof(float)),conv.p,rows,h,m.group_size,m.kernel,s,2*half);
  project(Matrix::Gate,int(i),conv.p,gate.p,rows,h,ff); project(Matrix::Up,int(i),conv.p,up.p,rows,h,ff); gpu::swiglu(gate.p,up.p,size_t(rows)*ff,s); project(Matrix::Down,int(i),gate.p,x.p,rows,ff,h); grouped_dynamic_conv_gpu(x.p,dyn.p+half,p.constant(l.ffn_conv_base.data(),size_t(2)*m.kernel*h*sizeof(float))+size_t(m.kernel)*h,convout.p,rows,h,m.group_size,m.kernel,s,2*half); gpu::add_inplace(hidden.p,convout.p,nr,s);
 }
 // Publish the rows this round projected: every prefix row in the target buffer
 // is now either moved from the previous round or projected just above, and the
 // block's own rows sit past them. A later round plans against this.
 p.prefix_commit(plan,ctx,ctx?cp[0]:int64_t(0),revision);
 double layers_ms=profile?elapsed():0;
 gpu::rms_norm_heads(hidden.p,rows,1,h,p.constant(m.output_norm.data(),size_t(h)*sizeof(float)),m.epsilon,s); std::vector<float> result(nr); check(hipMemcpyAsync(result.data(),hidden.p,nr*sizeof(float),hipMemcpyDeviceToHost,s)); check(hipStreamSynchronize(s));
 if(profile) std::fprintf(stderr,"[draft-forward] ctx=%d reuse=%d compute=%d rev=%llu context=%.3f layers=%.3f output_copy=%.3f ms\n",ctx,plan.reuse,plan.compute,(unsigned long long)revision,context_ms,layers_ms,elapsed());
 return result;
}
}
