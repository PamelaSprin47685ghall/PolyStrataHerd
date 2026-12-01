#pragma once

#include "native_long_input.hpp"
#include <ostream>
#include <string_view>

namespace herd::bfla_v2::stage1::protocol {

using herd::kv::p1_native_long::Artifact;

struct Effective {
    int context, max_rows, batch;
    bool graphs, draft;
    int window;
    std::string_view kv_format;
    bool kv_grow;
    int kv_resident, vocab, experts;
};

inline void input(std::ostream& out, const Artifact& prompt, const Artifact& forced, unsigned experts) {
    // The artifacts come from read_tokens: the hashes and IDs share one
    // checked file descriptor, and those same vectors are fed to eval.
    out << "BFLA_STAGE1_INPUT prompt_rows=" << prompt.ids.size() << " forced_rows=" << forced.ids.size()
        << " prompt_sha256=" << prompt.raw_sha256 << " forced_sha256=" << forced.raw_sha256
        << " experts=" << experts << " prompt_ids_le32_sha256=" << prompt.ids_le32_sha256
        << " forced_ids_le32_sha256=" << forced.ids_le32_sha256 << std::endl;
}

inline void ready(std::ostream& out, const Effective& a) {
    out << "BFLA_STAGE1_READY {\"context\":" << a.context
        << ",\"max_rows\":" << a.max_rows << ",\"batch\":" << a.batch
        << ",\"graphs\":" << (a.graphs ? "true" : "false")
        << ",\"draft\":" << (a.draft ? "true" : "false") << ",\"window\":" << a.window
        << ",\"kv_format\":\"" << a.kv_format << "\",\"kv_grow\":" << (a.kv_grow ? "true" : "false")
        << ",\"kv_resident\":" << a.kv_resident << ",\"vocab\":" << a.vocab
        << ",\"experts\":" << a.experts << '}' << std::endl;
}

}  // namespace herd::bfla_v2::stage1::protocol
