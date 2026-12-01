#pragma once

#include "projected_input_capture.hpp"
#include <qwen35.hpp>

namespace herd::leapquant::sage::probe {
// No registrar or alternative kernel is provided. A future isolated driver
// must supply two eligible original trampolines and admit both hooks together.
class Qwen35ProjectionTracepoint final {
 public:
    using Qwen=strata::poly::Qwen35;
    using Block=Qwen::Block;
    using NativeGdn=void (*)(Qwen*,Block&,int);
    using NativeConv=void (*)(const float*,float*,const float*,float*,int,int,void*,float*,std::size_t,unsigned);
    Qwen35ProjectionTracepoint(Qwen&,std::size_t layer,std::uint64_t run,std::uint64_t generation,
                               std::uint64_t capture_serial,NativeGdn,NativeConv);
    ~Qwen35ProjectionTracepoint();
    Qwen35ProjectionTracepoint(const Qwen35ProjectionTracepoint&)=delete;
    Qwen35ProjectionTracepoint& operator=(const Qwen35ProjectionTracepoint&)=delete;
    projection::View eval57(const std::int32_t* ids);
    void gdn(Qwen*,Block&,int);
    void conv(const float*,float*,const float*,float*,int,int,void*,float*,std::size_t,unsigned);
 private:
    void check_runtime() const;
    Qwen& engine_;
    void* stream_;
    NativeGdn gdn_;
    NativeConv conv_;
    projection::Capture capture_;
    Block* running_=nullptr;
    std::uint32_t running_layer_=0;
    int device_;
    float* staging_=nullptr;
    bool pending_=false;
};
}
