#include <dflash2/selector.hpp>
#include <strata/artifact/dequant.hpp>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace herd::dflash2 {
namespace {
void validate(const TensorView& t) {
    if (!t.data || t.shape.size()!=2 || !t.shape[0] || !t.shape[1] ||
        t.shape[0]>INT32_MAX || t.shape[1]>INT32_MAX ||
        (t.type!=0 && t.type!=12 && t.type!=14))
        throw std::invalid_argument("DFlash2 selector: invalid tensor");
    const uint64_t n=t.shape[0];
    if (t.type!=0 && n%256) throw std::invalid_argument("DFlash2 selector: invalid quantized row width");
    const uint64_t b=t.type==0 ? n*4 : n/256*(t.type==12?144:210);
    if (t.shape[1]>UINT64_MAX/b || t.bytes!=b*t.shape[1])
        throw std::invalid_argument("DFlash2 selector: invalid tensor payload");
}
void row(const TensorView& t,int i,float* out) {
    const size_t n=t.shape[0];
    if(t.type==0) { std::memcpy(out,t.data+size_t(i)*n*4,n*4); return; }
    const size_t b=t.type==12?144:210;
    const uint8_t* p=t.data+size_t(i)*(n/256)*b;
    for(size_t j=0;j<n/256;++j) {
        if(t.type==12) strata::dequantize_q4_K(p+j*b,out+j*256);
        else strata::dequantize_q6_K(p+j*b,out+j*256);
    }
}
}
Selector::Selector(const TensorView& p,const TensorView& a,const TensorView& b,int k)
 : predecessor_(a), successor_(b), hidden_(0),rank_(0),vocab_(0),top_k_(k) {
    validate(p); validate(a); validate(b);
    if(p.shape[1]!=a.shape[0] || a.shape!=b.shape || k<=0 || uint64_t(k)>a.shape[1])
        throw std::invalid_argument("DFlash2 selector: inconsistent dimensions");
    hidden_=int(p.shape[0]); rank_=int(p.shape[1]); vocab_=int(a.shape[1]);
    // Projection weights are fixed for the lifetime of this selector. Decode
    // them once, rather than on every proposal's latency-critical path.
    if (size_t(rank_) * size_t(hidden_) > (size_t(1) << 24))
        throw std::invalid_argument("DFlash2 selector: projection exceeds the reference size limit");
    projection_weights_.resize(size_t(rank_) * size_t(hidden_));
    for (int r = 0; r < rank_; ++r)
        row(p, r, projection_weights_.data() + size_t(r) * hidden_);
}
std::vector<SelectorStep> Selector::select(const float* hidden,const float* logits,int positions,
                                            int32_t anchor,float temperature,const float* uniforms) const {
    if(positions<0 || anchor<0 || anchor>=vocab_ || !std::isfinite(temperature) || temperature<0 ||
       (positions && (!hidden || !logits || (temperature>0 && !uniforms))))
        throw std::invalid_argument("DFlash2 selector: invalid inputs");
    using Clock = std::chrono::steady_clock;
    const bool profile = std::getenv("HERD_DFLASH2_PROFILE") != nullptr;
    double sort_ms = 0, project_ms = 0, other_ms = 0;
    const auto begin = profile ? Clock::now() : Clock::time_point{};
    std::vector<SelectorStep> result; result.reserve(positions);
    std::vector<int32_t> ids(top_k_); std::vector<float> projected(rank_), pred(rank_), succ(rank_);
    // Each sum visits hidden coordinates in the same order as a single-row call.
    std::vector<float> projections;
    if (!prepare_) {
        for (size_t i=0; i<size_t(positions)*size_t(hidden_); ++i)
            if (!std::isfinite(hidden[i])) throw std::invalid_argument("DFlash2 selector: nonfinite hidden");
        const auto tick = profile ? Clock::now() : Clock::time_point{};
        projections.resize(size_t(positions)*size_t(rank_));
        std::vector<double> sums(size_t(positions), 0.0);
        for (int r=0; r<rank_; ++r) {
            std::fill(sums.begin(), sums.end(), 0.0);
            const float* w=projection_weights_.data()+size_t(r)*hidden_;
            for (int j=0; j<hidden_; ++j)
                for (int pos=0; pos<positions; ++pos)
                    sums[pos]+=double(w[j])*hidden[size_t(pos)*hidden_+j];
            for (int pos=0; pos<positions; ++pos)
                projections[size_t(pos)*rank_+r]=float(sums[pos]);
        }
        if (profile) project_ms += std::chrono::duration<double,std::milli>(Clock::now()-tick).count();
    }
    for(int pos=0;pos<positions;++pos) {
        const float* h=hidden+size_t(pos)*hidden_; const float* l=logits+size_t(pos)*vocab_;
        for(int i=0;i<hidden_;++i) if(!std::isfinite(h[i])) throw std::invalid_argument("DFlash2 selector: nonfinite hidden");
        auto tick = profile ? Clock::now() : Clock::time_point{};
        auto cmp=[&](int32_t x,int32_t y){ return l[x]==l[y] ? x<y : l[x]>l[y]; };
        if (prepare_) {
            prepare_(l, h, ids, projected);
            if (ids.size() < size_t(top_k_) || projected.size() != size_t(rank_))
                throw std::runtime_error("DFlash2 selector: invalid accelerator result");
        } else {
        for (int32_t id=0;id<top_k_;++id) {
            if (!std::isfinite(l[id])) throw std::invalid_argument("DFlash2 selector: nonfinite logits");
            ids[id]=id;
        }
        // The heap root is the worst selected token. Later IDs lose ties.
        std::make_heap(ids.begin(),ids.end(),cmp);
        for (int32_t id=top_k_;id<vocab_;++id) {
            if (!std::isfinite(l[id])) throw std::invalid_argument("DFlash2 selector: nonfinite logits");
            if (l[id] <= l[ids.front()]) continue;
            std::pop_heap(ids.begin(),ids.end(),cmp);
            ids.back()=id;
            std::push_heap(ids.begin(),ids.end(),cmp);
        }
        std::sort(ids.begin(),ids.end(),cmp);
        if (profile) { sort_ms += std::chrono::duration<double,std::milli>(Clock::now()-tick).count(); tick = Clock::now(); }
        std::copy_n(projections.data()+size_t(pos)*rank_,rank_,projected.data());
        }
        if (profile) project_ms += std::chrono::duration<double,std::milli>(Clock::now()-tick).count();
        row(predecessor_,anchor,pred.data()); SelectorStep s;
        s.candidates.assign(ids.begin(),ids.begin()+top_k_); s.scores.resize(top_k_);
        for(int i=0;i<top_k_;++i) { row(successor_,ids[i],succ.data()); double score=l[ids[i]]; for(int r=0;r<rank_;++r) score+=double(pred[r])*projected[r]*succ[r]; s.scores[i]=float(score); if(!std::isfinite(s.scores[i])) throw std::runtime_error("DFlash2 selector: nonfinite score"); }
        int chosen=0;
        if(temperature>0) {
            if(!(uniforms[pos]>=0 && uniforms[pos]<1)) throw std::invalid_argument("DFlash2 selector: uniform outside [0,1)");
            double sum=0; const float max=*std::max_element(s.scores.begin(),s.scores.end());
            s.probabilities.resize(top_k_); for(int i=0;i<top_k_;++i) { s.probabilities[i]=float(std::exp((double(s.scores[i])-max)/temperature)); sum+=s.probabilities[i]; }
            double c=0; chosen=top_k_-1; for(int i=0;i<top_k_;++i) { s.probabilities[i]=float(s.probabilities[i]/sum); c+=s.probabilities[i]; if(uniforms[pos]<c) {chosen=i; break;} }
            // Normalize all remaining entries too; verifier consumes the whole distribution.
            for(int i=chosen+1;i<top_k_;++i) s.probabilities[i]=float(s.probabilities[i]/sum);
        } else chosen=int(std::max_element(s.scores.begin(),s.scores.end())-s.scores.begin());
        s.token=ids[chosen]; anchor=s.token; result.push_back(std::move(s));
    }
    if(profile) {
        other_ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count()-sort_ms-project_ms;
        std::fprintf(stderr,"[selector-stage] sort=%.3f project=%.3f other=%.3f ms\n",sort_ms,project_ms,other_ms);
    }
    return result;
}
}
