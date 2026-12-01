#!/usr/bin/env python3
"""Generate one detached first-row admission driver without changing the old image."""
from hashlib import sha256
from pathlib import Path
import sys

from stage_detached_codec_native import SOURCE, SOURCE_PIN


def transform(src):
    def edit(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError(f"wrong pinned transplant anchor: {old}")
        src = src.replace(old, new, 1)

    edit('#include "strata/poly/kernels.hpp"',
         '#include "strata/poly/kernels.hpp"\n#include "p19_restore_handoff.hpp"')
    edit('namespace {\nconstexpr int C=8192,V=4096,H=32,K=16,D=128,N=57,Start=19;',
         'namespace {\nnamespace handoff=herd::leapquant::sage::probe::p19_restore_handoff;\n'
         'constexpr int C=8192,V=4096,H=32,K=16,D=128,N=57,Start=19,End=20;')
    edit('Values=2*Pair+(N-Start)*V','Values=2*Pair+(End-Start)*V')
    edit('Values==1253376','Values==1101824')
    edit('const float* start) {','const float* start,const float* reference_row) {')
    edit('    const int n=N-Start;',
         '    constexpr int n=End-Start;\n    Dev old_p(P),old_m(M);\n    Host old_back(Pair);')
    edit('exclusive(std::array<Span,4>{{{source.p,Pair},{poison.p,Pair},{imported.p,Pair},{terminal.p,Pair+n*V}}});',
         'exclusive(std::array<Span,5>{{{source.p,Pair},{poison.p,Pair},{imported.p,Pair},'
         '{terminal.p,Pair+n*V},{old_back.p,Pair}}});')
    edit('exclusive(std::array<Span,14>{{{p.p,P},{m.p,M}',
         'exclusive(std::array<Span,16>{{{old_p.p,P},{old_m.p,M},{p.p,P},{m.p,M}')
    edit('    std::memset(poison.p,0,bytes(Pair));',
         '    std::memset(poison.p,0,bytes(Pair));\n    std::memset(old_back.p,0xff,bytes(Pair));')
    edit('        upload(p.p,source.p,P,"import B.past");',
         '        // Establish the untouched original in separate private storage.\n'
         '        upload(old_p.p,source.p,P,"seed old private B.past authority");\n'
         '        upload(old_m.p,source.p+P,M,"seed old private B.s authority");\n'
         '        struct RegionOf { handoff::Region operator()(const Dev& d) const {'
         'return {reinterpret_cast<std::uintptr_t>(d.p),bytes(d.n)};} } region;\n'
         '        const auto view=[](const float* ptr,std::size_t count) -> handoff::r::ByteView {\n'
         '            return {reinterpret_cast<const std::uint8_t*>(ptr),bytes(count)};\n'
         '        };\n'
         '        handoff::r::Pin pin{};\n'
         '        const auto hex=[](char c){return c<=\'9\' ? c-\'0\' : c-\'a\'+10;};\n'
         '        for (std::size_t i=0;i<pin.size();++i) pin[i]=static_cast<std::uint8_t>('
         '(hex(PackPin[2*i])<<4)|hex(PackPin[2*i+1]));\n'
         '        const auto stream=reinterpret_cast<std::uintptr_t>(st.id);\n'
         '        const handoff::State old{pin,1,1,stream,0,0,Start,region(old_p),region(old_m)};\n'
         '        const handoff::State draft{pin,1,2,stream,0,0,Start,region(p),region(m)};\n'
         '        const auto active=old; // the isolated original is never replaced\n'
         '        upload(p.p,source.p,P,"import B.past");')
    edit('        out.insert(out.end(),imported.p,imported.p+Pair);',
         '        const auto import_id=reinterpret_cast<std::uintptr_t>(import_done.id);\n'
         '        const handoff::Import import{draft,import_id,handoff::r::Completion::complete,'
         'view(imported.p,P),view(imported.p+P,M)};\n'
         '        out.insert(out.end(),imported.p,imported.p+Pair);')
    edit('        read(terminal.p,p,"read p57 B.past");','        read(terminal.p,p,"read p20 B.past");')
    edit('        read(terminal.p+P,m,"read p57 B.s");','        read(terminal.p+P,m,"read p20 B.s");')
    edit('        read(terminal.p+Pair,gated,"read [19,57) post-RMS/SiLU pre-W_o");',
         '        read(terminal.p+Pair,gated,"read only row 19 post-RMS/SiLU pre-W_o");\n'
         '        read(old_back.p,old_p,"read untouched old B.past");\n'
         '        read(old_back.p+P,old_m,"read untouched old B.s");')
    edit('        causal(terminal.p,in,N);',
         '        causal(terminal.p,in,End);\n'
         '        if(std::memcmp(old_back.p,start,bytes(Pair)))\n'
         '            throw std::runtime_error("original private authority changed");\n'
         '        auto advanced=draft; advanced.frontier=End;\n'
         '        const handoff::FirstRow checked{draft,advanced,import_id,'
         'reinterpret_cast<std::uintptr_t>(terminal_done.id),'
         'handoff::r::Completion::complete,view(terminal.p+Pair,V)};\n'
         '        const auto decision=handoff::audit(old,draft,active,import,checked,'
         'view(start,P),view(start+P,M),view(reference_row,V));\n'
         '        if(decision!=handoff::Status::verified) throw std::runtime_error('
         '"p19 handoff refused, stage="+std::to_string(static_cast<int>(decision)));')
    edit('        if(pre) {',
         '        const auto* row=retained.data()+Pair+Start*V;\n'
         '        const auto* split=retained.data()+Retained-(N-Start)*V;\n'
         '        if(std::memcmp(row,split,bytes(V))) throw std::runtime_error("pinned row controls disagree");\n'
         '        if(pre) {')
    edit('        const auto out=transplant(in,start);','        const auto out=transplant(in,start,row);')
    return src.replace('standalone-stock-gdn-transplant','standalone-p19-first-row').replace(
        'LEAP_STOCK_GDN_TRANSPLANT_PREFLIGHT_OK','LEAP_P19_FIRST_ROW_PREFLIGHT_OK').replace(
        'LEAP_STOCK_GDN_TRANSPLANT_DONE pci=0000:07:00.0 range=19:57',
        'LEAP_P19_FIRST_ROW_DONE pci=0000:07:00.0 range=19:20 untouched_original=verified')


def stage(dest):
    source = SOURCE.read_bytes()
    if sha256(source).hexdigest() != SOURCE_PIN:
        raise ValueError("pinned full-precision driver changed")
    path = dest / "native_p19_first_row.cpp"
    with path.open("xb") as out:
        out.write(transform(source.decode()).encode())
    return path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: stage_p19_first_row.py FRESH_PRIVATE_DIRECTORY")
    try:
        print(stage(Path(sys.argv[1])))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
