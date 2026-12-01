#pragma once
// Private CPU exporter only. Nothing includes this from the V1 runner.
#include "stage3_actual_sparse_shadow.hpp"
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace herd::bfla_v2::stage3::q400_heads_v2 {
namespace a=actual_sparse_shadow;
inline std::string serialize(const a::Report& r) {
    const auto& s=r.shadow;
    if (s.query!=a::query || s.copied_exclusive!=a::first+a::rows ||
        s.causal_exclusive!=a::visible || s.protected_start!=8096 || s.selected.size()!=3 ||
        s.selected[0].block!=0 || s.selected[2].block!=3 ||
        (s.selected[1].block!=1 && s.selected[1].block!=2))
        throw std::invalid_argument("not q400 exact-omission scope");
    for (const auto& b:s.selected)
        if (b.first!=b.block*128 || b.exclusive!=std::min(b.first+128,a::visible))
            throw std::invalid_argument("not canonical q400 support");
    const auto heads=a::per_head_omission(s);
    const auto total=compare_pre_gate(s.kept,s.full);
    if (total.max_abs!=r.kept_vs_cpu_full.max_abs || total.rms!=r.kept_vs_cpu_full.rms)
        throw std::invalid_argument("q400 aggregate differs from same-packed oracles");
    std::ostringstream o;
    o.imbue(std::locale::classic());
    static_assert(std::numeric_limits<long double>::max_digits10<=21,
                  "this wire version pins the 21-digit V1 decimal convention");
    o<<std::setprecision(21)
      <<"{\"schema\":\"bfla-q400-omission-heads-v2\","
      <<"\"comparison\":\"same-packed-causal-q8-pregate-f32-kept-vs-full\","
      <<"\"output_path\":\"original-dense-shadow-only\","
      <<"\"layer\":3,\"begin\":384,\"rows\":128,\"query\":400,"
      <<"\"staged_exclusive\":512,\"causal_exclusive\":401,\"protected_start\":8096,"
      <<"\"omitted_rows\":128,\"forced_captures\":0,\"kept\":[";
    for(std::size_t i=0;i<3;++i) {
        const auto& b=s.selected[i];
        o<<(i?",":"")<<'['<<b.block<<','<<b.first<<','<<b.exclusive<<']';
    }
    const auto missing=3-s.selected[1].block;
    o<<"],\"omitted\":[["<<missing<<','<<missing*128<<','<<(missing+1)*128
      <<"]],\"aggregate\":{\"max_abs\":"<<total.max_abs<<",\"rms\":"<<total.rms
      <<"},\"heads\":[";
    for(std::size_t i=0;i<heads.size();++i) {
        const auto& h=heads[i];
        const auto& p=r.kept_vs_cpu_full_by_head[i];
        if (!(h.mass>0 && h.mass<1) || h.mass!=p.mass || h.rms!=p.rms ||
            h.max_abs!=p.max_abs || h.first_max_channel!=p.first_max_channel)
            throw std::invalid_argument("q400 per-head provenance mismatch");
        o<<(i?",":"")<<"{\"h\":"<<i<<",\"mass\":"<<h.mass<<",\"max_abs\":"<<h.max_abs
          <<",\"rms\":"<<h.rms<<",\"first_max_channel\":";
        if (h.first_max_channel) o<<*h.first_max_channel; else o<<"null";
        o<<'}';
    }
    o<<"]}\n";
    return o.str();
}
} // namespace herd::bfla_v2::stage3::q400_heads_v2
