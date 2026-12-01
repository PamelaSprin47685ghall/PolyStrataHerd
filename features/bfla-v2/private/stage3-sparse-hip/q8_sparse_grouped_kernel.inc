// Included in the private sparse witness TU to share the exact component,
// support and publication code. One CTA per physical K/V head per query.
__global__ void grouped_tile_kernel(Backing backing,const float* q,const stage2::Occupancy* membership,
                                    Index count,float* tentative,int* invalid) {
    constexpr unsigned heads_per_group=q_heads/kv_heads;
    static_assert(heads_per_group==8 && width==256);
    const unsigned group=blockIdx.x,j=threadIdx.x;
    const Index tile=blockIdx.y;
    const auto* spans=membership+tile*4;
    if (!valid_spans<true>(spans,count,tile_begin+tile+1,128,1,3)) {
        if (!j) atomicOr(invalid,1);
        return;
    }
    const auto base=(tile*q_heads+group*heads_per_group)*width;
    __shared__ double scores[heads_per_group][width], alpha[heads_per_group], beta[heads_per_group],
                      total[heads_per_group];
    double query[heads_per_group], acc[heads_per_group]{}, peak[heads_per_group], mass[heads_per_group]{};
    for (unsigned h=0;h<heads_per_group;++h) {
        const double x=q[base+h*width+j];
        if (!::isfinite(x)) atomicOr(invalid,1);
        query[h]=::isfinite(x)?x:0.0;
        peak[h]=-INFINITY;
    }
    for (Index i=0;i<count;++i) for (Index r=spans[i].first;r<spans[i].exclusive;++r) {
        const double key=component(backing.key,r,group,j,invalid);
        const double value=component(backing.value,r,group,j,invalid);
        for (unsigned h=0;h<heads_per_group;++h) scores[h][j]=query[h]*key;
        __syncthreads();
        for (unsigned n=width/2;n;n/=2) {
            if (j<n) for (unsigned h=0;h<heads_per_group;++h) scores[h][j]+=scores[h][j+n];
            __syncthreads();
        }
        // A single lane computes each head's online max and weights.
        // Keep exactly the original per-head tree and recurrence order.
        // The next dot tree barriers separate old coefficient reads from
        // new writes; its scratch is disjoint from the coefficient arrays.
        if (!j) for (unsigned h=0;h<heads_per_group;++h) {
            double score=scores[h][0]/16.0;
            if (!::isfinite(score)) { atomicOr(invalid,1); score=0.0; }
            const double maximum=peak[h]>score?peak[h]:score;
            alpha[h]=::exp(peak[h]-maximum);
            beta[h]=::exp(score-maximum);
            mass[h]=alpha[h]*mass[h]+beta[h];
            total[h]=mass[h];
            peak[h]=maximum;
        }
        __syncthreads();
        for (unsigned h=0;h<heads_per_group;++h) acc[h]=alpha[h]*acc[h]+beta[h]*value;
    }
    for (unsigned h=0;h<heads_per_group;++h) {
        const auto result=acc[h]/total[h];
        if (!::isfinite(total[h]) || total[h]<=0 || !::isfinite(result) || ::fabs(result)>FLT_MAX)
            atomicOr(invalid,1);
        else
            tentative[base+h*width+j]=static_cast<float>(result);
    }
}
