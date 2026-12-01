#include "qwen35_stage3_pregate.hpp"
#include <hip/hip_runtime.h>
#include <runtime.hpp>
#include <cstdlib>

namespace herd::bfla_v2::stage3::pregate {
static_assert(min_staged_rows==strata::poly::kStageRows,"pinned Stage3 route moved");
Call native_call(strata::poly::Qwen35& q, strata::poly::Qwen35::Block& b,
                 int layer,std::int64_t first,int rows,std::int64_t sample) {
    const auto& o=q.opt_;
    if (layer<3 || layer>39 || layer%4!=3 || &b!=&q.blocks_.at(static_cast<std::size_t>(layer)) || b.gdn ||
        first<0 || first>=static_cast<std::int64_t>(max_context) || rows<=0 || rows>static_cast<int>(max_rows) ||
        rows>static_cast<std::int64_t>(max_context)-first || sample<first || sample-first>=rows ||
        q.pos()!=first || q.max_context()!=static_cast<int>(max_context) || q.max_rows()!=static_cast<int>(max_rows) || !q.st_ ||
        q.sequences()!=1 || q.split_ || q.next_ || q.rows_of_ || q.recording_ || q.fattn_ || q.fdec_ ||
        !q.images_.empty() || q.kv_ring() || q.kv_rs_ || q.n_head_!=16 || q.n_kv_!=2 || q.head_dim_!=256 ||
        q.n_layer_!=40 || q.n_attn_!=10 || !q.codes_read() ||
        o.kv_format!=strata::poly::KvFmt::kQ8_0 || o.kv_grow || o.kv_resident ||
        o.batch || o.graphs || o.draft || q.draft_ || o.window!=1 ||
        !q.q_ || !q.qg_ || !q.att_ || !q.score_ || q.chunk_<=0 ||
        !b.k_codes || !b.k_scales || !b.v_codes || !b.v_scales ||
        (rows>=static_cast<int>(min_staged_rows) && (!q.awork_ || !q.q8w_ || !q.blas_ || !q.work_halves_)) ||
        std::getenv("STRATA_HIP_PREFILL_FP32") || std::getenv("STRATA_HIP_SPLIT_ATTEND"))
        throw std::logic_error("unadmitted Stage3 native pre-gate route");
    hipStreamCaptureStatus status{};
    if (hipStreamIsCapturing(static_cast<hipStream_t>(q.st_),&status)!=hipSuccess || status!=hipStreamCaptureStatusNone)
        throw std::logic_error("Stage3 native capture status unknown/recorded");
    const auto count=static_cast<Index>(first+rows);
    return {&q,&b,q.st_,static_cast<unsigned>(layer),static_cast<unsigned>(first),
            static_cast<unsigned>(rows),static_cast<unsigned>(sample),q.q_,q.qg_,q.att_,
            {{b.k_codes,b.k_scales,count*code_stride,count*scale_stride},
             {b.v_codes,b.v_scales,count*code_stride,count*scale_stride},count}};
}
}
