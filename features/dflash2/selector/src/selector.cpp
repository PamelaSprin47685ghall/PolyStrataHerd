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
// Dequantizes only the blocks that cover [0, n_prefix).  Each block decodes
// 256 adjacent values independently of its neighbours, so every value written
// for [0, n_prefix) is bit-identical to a full-row decode.  When the row is
// quantized the output buffer must hold ceil(n_prefix/256)*256 floats: the
// trailing block is written whole.
void row(const TensorView& t,int i,float* out,size_t n_prefix=SIZE_MAX) {
    const size_t n=t.shape[0];
    if(n_prefix>n) n_prefix=n;
    if(t.type==0) { std::memcpy(out,t.data+size_t(i)*n*4,n_prefix*4); return; }
    const size_t b=t.type==12?144:210;
    const uint8_t* p=t.data+size_t(i)*(n/256)*b;
    const size_t blocks=(n_prefix+255)/256;
    for(size_t j=0;j<blocks;++j) {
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
       (positions && (!hidden || (!logits && !prepare_batch_) || (temperature>0 && !uniforms))))
        throw std::invalid_argument("DFlash2 selector: invalid inputs");
    using Clock = std::chrono::steady_clock;
    const bool profile = std::getenv("HERD_DFLASH2_PROFILE") != nullptr;
    double sort_ms = 0, project_ms = 0, other_ms = 0;
    const auto begin = profile ? Clock::now() : Clock::time_point{};
    std::vector<SelectorStep> result; result.reserve(positions);
    std::vector<int32_t> ids(top_k_); std::vector<float> projected(rank_);
    // The selector reads only [0, rank_) of a predecessor/successor row, but
    // row() writes the whole trailing 256-value block, so the scratch is sized
    // to the block-rounded rank.
    const size_t row_cap=(size_t(rank_)+255)/256*256;
    std::vector<float> pred(row_cap), succ(row_cap);
    // Each sum visits hidden coordinates in the same order as a single-row call.
    std::vector<float> projections;
    // One accelerator call covers every position, so this path never touches
    // the host copy of the vocabulary.
    Batch batch;
    if (prepare_batch_) {
        const auto tick = profile ? Clock::now() : Clock::time_point{};
        prepare_batch_(hidden, positions, batch);
        if (batch.positions != positions || batch.ids.size() != size_t(positions)*size_t(top_k_) ||
            batch.logits.size() != size_t(positions)*size_t(top_k_) ||
            batch.projection.size() != size_t(positions)*size_t(rank_))
            throw std::runtime_error("DFlash2 selector: invalid accelerator batch");
        if (profile) project_ms += std::chrono::duration<double,std::milli>(Clock::now()-tick).count();
    }
    if (!prepare_ && !prepare_batch_) {
        for (size_t i=0; i<size_t(positions)*size_t(hidden_); ++i)
            if (!std::isfinite(hidden[i])) throw std::invalid_argument("DFlash2 selector: nonfinite hidden");
        const auto tick = profile ? Clock::now() : Clock::time_point{};
        projections.resize(size_t(positions)*size_t(rank_));
        std::vector<double> sums(size_t(positions), 0.0);
        for (int r=0; r<rank_; ++r) {
            std::fill(sums.begin(), sums.end(), 0.0);
            const float* w=projection_weights_.data()+size_t(r)*hidden_;
            // The additions stay in the same order (j ascending, one add per
            // (pos,j) pair, double accumulation); the weight is only converted
            // to double once per coordinate.
            for (int j=0; j<hidden_; ++j) {
                const double wj=double(w[j]);
                for (int pos=0; pos<positions; ++pos)
                    sums[pos]+=wj*hidden[size_t(pos)*hidden_+j];
            }
            for (int pos=0; pos<positions; ++pos)
                projections[size_t(pos)*rank_+r]=float(sums[pos]);
        }
        if (profile) project_ms += std::chrono::duration<double,std::milli>(Clock::now()-tick).count();
    }
    for(int pos=0;pos<positions;++pos) {
        const float* h=hidden+size_t(pos)*hidden_;
        const float* l=logits ? logits+size_t(pos)*vocab_ : nullptr;
        for(int i=0;i<hidden_;++i) if(!std::isfinite(h[i])) throw std::invalid_argument("DFlash2 selector: nonfinite hidden");
        auto tick = profile ? Clock::now() : Clock::time_point{};
        auto cmp=[&](int32_t x,int32_t y){ return l[x]==l[y] ? x<y : l[x]>l[y]; };
        if (prepare_batch_) {
            const size_t base = size_t(pos)*size_t(top_k_);
            ids.assign(batch.ids.begin()+base, batch.ids.begin()+base+top_k_);
            std::copy_n(batch.projection.data()+size_t(pos)*size_t(rank_), rank_, projected.data());
        } else if (prepare_) {
            prepare_(l, h, ids, projected);
            if (ids.size() < size_t(top_k_) || projected.size() != size_t(rank_))
                throw std::runtime_error("DFlash2 selector: invalid accelerator result");
        } else {
        for (int32_t id=0;id<top_k_;++id) {
            if (!std::isfinite(l[id])) throw std::invalid_argument("DFlash2 selector: nonfinite logits");
            ids[id]=id;
        }
        // Keep the k survivors in descending cmp order and hold the worst
        // score in a scalar, so the common case is one load, one finite test
        // and one compare. The heap this replaces reloaded its root through
        // ids.front() on all vocab_ iterations. Ties still go to the lower id:
        // the scan is ascending and cmp(id, ids[j-1]) is false when the two
        // scores are equal, so a later id lands behind an earlier one.
        std::sort(ids.begin(),ids.end(),cmp);
        float thresh=l[ids[top_k_-1]];
        for (int32_t id=top_k_;id<vocab_;++id) {
            const float v=l[id];
            if (!std::isfinite(v)) throw std::invalid_argument("DFlash2 selector: nonfinite logits");
            if (!(v > thresh)) continue;
            int j=top_k_-1;
            while (j>0 && cmp(id,ids[j-1])) { ids[j]=ids[j-1]; --j; }
            ids[j]=id;
            thresh=l[ids[top_k_-1]];
        }
        if (profile) { sort_ms += std::chrono::duration<double,std::milli>(Clock::now()-tick).count(); tick = Clock::now(); }
        std::copy_n(projections.data()+size_t(pos)*rank_,rank_,projected.data());
        }
        if (profile) project_ms += std::chrono::duration<double,std::milli>(Clock::now()-tick).count();
        tick = profile ? Clock::now() : Clock::time_point{};
        row(predecessor_,anchor,pred.data(),size_t(rank_)); SelectorStep s;
        s.candidates.assign(ids.begin(),ids.begin()+top_k_); s.scores.resize(top_k_);
        for(int i=0;i<top_k_;++i) { row(successor_,ids[i],succ.data(),size_t(rank_)); double score=l ? double(l[ids[i]]) : double(batch.logits[size_t(pos)*size_t(top_k_)+i]); for(int r=0;r<rank_;++r) score+=double(pred[r])*projected[r]*succ[r]; s.scores[i]=float(score); if(!std::isfinite(s.scores[i])) throw std::runtime_error("DFlash2 selector: nonfinite score"); }
        int chosen=0;
        // The first row of a block earns its guess from the target's own logits. The
        // successor/pred correction is fitted on later rows; on a target whose head
        // drifted from the drafter's it moves the argmax away from the token the
        // target would write, and row 0 is the guess a round lives or dies by. Row 0
        // therefore takes ids[0] - the highest raw logit - which is exactly what the
        // target picks under greedy decoding. Verification still decides what is
        // committed, so this can only change the guess, never the output. Unset or
        // 0 (the default) keeps the corrected argmax.
        static const bool first_argmax = [] {
            const char* p = std::getenv("HERD_DFLASH2_FIRST_ARGMAX");
            return p != nullptr && p[0] != '\0' && std::strcmp(p, "0") != 0;
        }();
        if (first_argmax && temperature <= 0 && pos == 0) chosen = 0;
        else if(temperature>0) {
            if(!(uniforms[pos]>=0 && uniforms[pos]<1)) throw std::invalid_argument("DFlash2 selector: uniform outside [0,1)");
            double sum=0; const float max=*std::max_element(s.scores.begin(),s.scores.end());
            s.probabilities.resize(top_k_); for(int i=0;i<top_k_;++i) { s.probabilities[i]=float(std::exp((double(s.scores[i])-max)/temperature)); sum+=s.probabilities[i]; }
            double c=0; chosen=top_k_-1; for(int i=0;i<top_k_;++i) { s.probabilities[i]=float(s.probabilities[i]/sum); c+=s.probabilities[i]; if(uniforms[pos]<c) {chosen=i; break;} }
            // Normalize all remaining entries too; verifier consumes the whole distribution.
            for(int i=chosen+1;i<top_k_;++i) s.probabilities[i]=float(s.probabilities[i]/sum);
        } else chosen=int(std::max_element(s.scores.begin(),s.scores.end())-s.scores.begin());
        s.token=ids[chosen]; anchor=s.token; result.push_back(std::move(s));
    }
    // other_ms holds the row-dequantise and context-correction span; misc
    // is whatever select() spent outside sort, projection and that span.
    // Splitting them names the long-prefix overhead the combined bucket hid.
    if(profile) {
        const double total=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        std::fprintf(stderr,"[selector-stage] sort=%.3f project=%.3f dequant=%.3f misc=%.3f ms\n",sort_ms,project_ms,other_ms,total-sort_ms-project_ms-other_ms);
    }
    return result;
}
}
