#pragma once

#include "qwen35_projection_tracepoint.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace herd::leapquant::sage::probe {

class P19StockCandidate;
// Private one-shot non-mutating observer; hook installation, authorization
// of the exact token/trajectory, and model/image attestation remain outside.
class Qwen35P19Observation final {
public:
    using Qwen=Qwen35ProjectionTracepoint::Qwen;
    using Block=Qwen35ProjectionTracepoint::Block;
    using NativeGdn=Qwen35ProjectionTracepoint::NativeGdn;
    using NativeConv=Qwen35ProjectionTracepoint::NativeConv;
    enum Plane : std::size_t {
        start_past, start_matrix, proj, z, alpha, beta, conv_weight, dt, a, norm,
        end_past, end_matrix, gated, count
    };
    static constexpr std::array<std::size_t,count> lengths{
        24576,524288,8192,4096,32,32,8192*4,32,32,128,24576,524288,4096
    };
    static constexpr std::size_t offset(Plane p) noexcept {
        std::size_t n=0;
        for (std::size_t i=0;i<p;++i) n+=lengths[i];
        return n;
    }
    struct Evidence {
        Evidence(const Evidence&)=delete;
        Evidence& operator=(const Evidence&)=delete;
        std::uint64_t generation;
        std::uintptr_t owner,stream,source_recording,terminal_recording;
        std::int32_t token;
        std::uint32_t device,layer,first,accepted;
        std::vector<float> packed;
    private:
        friend class Qwen35P19Observation;
        friend class P19StockCandidate;
        Evidence(std::uint64_t gen,std::uintptr_t own,std::uintptr_t st,std::uintptr_t source,
                 std::uintptr_t terminal,std::int32_t token_id,std::uint32_t dev,
                 const float* begin,NativeConv conv)
            :generation(gen),owner(own),stream(st),source_recording(source),terminal_recording(terminal),
             token(token_id),device(dev),layer(0),first(19),accepted(20),
             packed(begin,begin+offset(count)),original_conv_(conv) {}
        const NativeConv original_conv_;
    };
    using Loan=std::shared_ptr<const Evidence>;

    Qwen35P19Observation(Qwen&,std::uint64_t generation,std::int32_t approved_token,
                        NativeGdn,NativeConv);
    ~Qwen35P19Observation() noexcept;
    Qwen35P19Observation(const Qwen35P19Observation&)=delete;
    Qwen35P19Observation& operator=(const Qwen35P19Observation&)=delete;
    Loan eval(std::int32_t requested_token);
    void gdn(Qwen*,Block&,int);
    void conv(const float*,float*,const float*,float*,int,int,void*,float*,std::size_t,unsigned);

private:
    friend class P19StockCandidate;
    void profile() const;
    void canonical_pair() const;
    void copy(Plane,const float*);
    void cleanup() noexcept;
    Qwen& q_;
    void* const stream_;
    const std::uint64_t generation_;
    const std::int32_t token_;
    const NativeGdn native_gdn_;
    const NativeConv native_conv_;
    int device_=-1;
    float* staging_=nullptr;
    void* source_event_=nullptr;
    void* terminal_event_=nullptr;
    std::weak_ptr<const Evidence> evidence_;
    bool candidate_started_=false;
    bool active_=false,used_=false,in_gdn_=false,selected_=false,seen_conv_=false,seen_gdn_=false,pending_=false;
};

} // namespace herd::leapquant::sage::probe
