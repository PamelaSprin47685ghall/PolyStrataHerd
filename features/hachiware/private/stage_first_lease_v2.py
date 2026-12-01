#!/usr/bin/env python3
"""Emit the V2-only replay TU from the pinned V1 sources; never executes it."""
from hashlib import sha256
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parent
PINS = {
    "hachi_capture_replay_main.cpp": "f2df3886d8342f4fdfb479a2774de6d3e3d513a3d76a5e1c59051397cf694149",
    "qwen35_capture_observer.cpp": "802a265754687dd8ec7f02c768e7f0d4e01e56e78437e502393f5489c99611b0",
    "qwen35_capture_observer.hpp": "8fca9daaa5c6b9aec88ebe958a75ae2d6317d994f19539e4ea26b41809cb3828",
}

def replace_once(src, before, after):
    if src.count(before) != 1:
        raise ValueError(f"unexpected source anchor: {before!r}")
    return src.replace(before, after, 1)

def transform(src):
    require = replace_once
    src = require(src, '#include "qwen35_capture_observer.hpp"', '''#include "qwen35_capture_observer.hpp"
#ifndef HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG
#error "this translation unit requires the previously pinned first-lease observer path"
#endif
#include "first_lease_full_head_v2.hpp"''')
    src = require(src, "    std::array<std::optional<row_gram::AcceptedPrefixDiagnostic>,2> diagnostics;",
                  "    std::optional<row_gram::FirstLeaseFullHeadV2> diagnostic;")
    src = require(src, "    if (state.diagnostics[0] || state.diagnostics[1] || !bridge.publication_ready(t) ||",
                  "    if (state.diagnostic || !bridge.publication_ready(t) ||")
    start = src.index("    row_gram::TextCoordinateRequest request{")
    end = src.index("\n}\n#endif", start)
    src = src[:start] + '''    state.diagnostic=row_gram::diagnose_first_lease_full_head_v2(bridge,t,{
        parse_identity(state.externally_qualified_model),parse_identity(state.policy),
        q.n_rot_,q.theta_scale_,true,false,false,false,false});
    if (!state.diagnostic)
        throw std::runtime_error("private Hachi V2 first lease lacks both full-head certified rank fits");''' + src[end:]
    src = require(src, "constexpr herd::hachiware::TokenId first_query=7;\n", "")
    src = require(src, "if (!first_lease_model.empty() && (!first_lease.diagnostics[0] || !first_lease.diagnostics[1]))",
                  "if (!first_lease_model.empty() && !first_lease.diagnostic)")
    src = require(src, "    if (argc!=first+static_cast<int>(2*names.size()))",
                  '''    if (first_lease_model.empty()) throw std::invalid_argument("V2 requires --first-lease-v2-model-sha");
    if (argc!=first+static_cast<int>(2*names.size()))''')
    src = require(src, 'argv[1])=="--first-lease-model-sha"', 'argv[1])=="--first-lease-v2-model-sha"')
    src = require(src, 'with --first-lease-model-sha', 'with --first-lease-v2-model-sha')
    start = src.index("    if (first_lease.diagnostics[0])")
    end = src.index("\n#endif", start)
    return src[:start] + '''    if (first_lease.diagnostic) {
        const auto& d=*first_lease.diagnostic;
        std::cout << "HACHI_FIRST_LEASE_DIAG_V2 pos=7 layer=39 kv_head=1 q_head=9 width=256"
                  << " support=0,1,2,3,4,5,6,7 support_scope=first-lease-prefix native_route=ordinary-causal"
                  << " base=" << d.source.base.committed << " frontier=" << d.source.frontier.committed
                  << " lease=" << d.source.lease_id << " serial=" << d.source.serial
                  << " model_sha256_external=" << first_lease_model << " rotary_policy_sha256=" << first_lease.policy
                  << std::setprecision(std::numeric_limits<long double>::max_digits10);
        const auto emit=[&](std::size_t rank,const char* arm,const auto& m) {
            const auto p=" rank"+std::to_string(rank)+"_"+arm;
            std::cout << p << "_tv=" << m.observed_weight_tv << p << "_max=" << m.max_abs
                      << p << "_l2=" << m.l2 << p << "_channel="
                      << (m.first_max_channel ? std::to_string(*m.first_max_channel) : "none");
        };
        for (const auto& row:d.ranks) {
            emit(row.rank,"joined",row.joined);
            emit(row.rank,"k",row.key_only);
            emit(row.rank,"v",row.value_only);
        }
        std::cout << std::endl;
    }''' + src[end:]

def stage(directory, source=SRC):
    inputs={name:(source/name).read_bytes() for name in PINS}
    for name,data in inputs.items():
        if sha256(data).hexdigest()!=PINS[name]:
            raise ValueError("pinned V1 source changed: "+name)
    out=directory/"hachi_capture_replay_v2_main.cpp"
    with out.open("xb") as f:
        f.write(transform(inputs["hachi_capture_replay_main.cpp"].decode()).encode())
    return out

if __name__=="__main__":
    if len(sys.argv)!=2:
        sys.exit("usage: stage_first_lease_v2.py FRESH_PRIVATE_DIRECTORY")
    try:
        print(stage(Path(sys.argv[1])))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
