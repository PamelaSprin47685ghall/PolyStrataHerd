#include "herd_kv/p1_admission.hpp"

#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <vector>

namespace {
using namespace herd::kv;
using A = P1Admission;

void expect(A got, A expected) {
    if (got != expected) {
        std::cerr << "expected " << p1_admission_reason(expected) << ", got "
                  << p1_admission_reason(got) << '\n';
        std::exit(1);
    }
}

P1Profile model() {
    P1Profile p;
    p.hip = true;
    p.architecture = "qwen35moe";
    p.query_heads = 16;
    p.kv_heads = 2;
    p.head_dim = 256;
    return p;
}

std::vector<const char*> native_args() {
    return {"strata-poly", "--model", "/model.gguf", "--tokens", "@prompt.ids",
            "--batch", "0", "--lookup", "0", "--window", "1", "--kv", "q8_0",
            "--no-graphs", "--no-draft", "--max-new", "8", "--temperature", "0",
            "--max-context", "16384", "--vram-reserve-mib", "512",
            "--expert-gpu-reserve-mib", "0"};
}

A inspect(const std::vector<const char*>& cli, P1Profile& profile) {
    return inspect_p1_cli(static_cast<int>(cli.size()), cli.data(), profile);
}

void check_extra(std::initializer_list<const char*> extra, A expected) {
    auto p = model();
    auto cli = native_args();
    cli.insert(cli.end(), extra);
    expect(inspect(cli, p), expected);
    if (expected != A::accepted && (p.text_only || p.offline_tokens || !p.graphs)) std::abort();
}

void test_primary() {
    auto p = model();
    expect(inspect(native_args(), p), A::accepted);
    expect(admit_p1_trace(p1_trace_owner, p), A::accepted);
    for (const auto raw : {"", "none", "default", "turboquant-kv", "-kv-p1-trace"})
        expect(admit_p1_trace(raw, p), A::disabled);
    for (const auto raw : {" kv-p1-trace", "kv-p1-trace ", "kv-p1-trace,none", "kv-p1-trace;turboquant-kv",
                           "turboquant-kv,kv-p1-trace", "+kv-p1-trace", "default,+kv-p1-trace", "all"})
        expect(admit_p1_trace(raw, p), A::not_sole_owner);

    auto bad = p;
    bad.hip = false;
    expect(admit_p1_trace(p1_trace_owner, bad), A::not_hip);
    bad = p;
    bad.architecture = "qwen35";
    expect(admit_p1_trace(p1_trace_owner, bad), A::wrong_geometry);
    bad = p;
    bad.query_heads = 32;
    expect(admit_p1_trace(p1_trace_owner, bad), A::wrong_geometry);
    bad = p;
    bad.kv_heads = 4;
    expect(admit_p1_trace(p1_trace_owner, bad), A::wrong_geometry);
    bad = p;
    bad.head_dim = 128;
    expect(admit_p1_trace(p1_trace_owner, bad), A::wrong_geometry);
    bad = p;
    bad.batch_mtp = true; // post-CLI STRATA_BATCH_MTP=1
    expect(admit_p1_trace(p1_trace_owner, bad), A::batched);
    bad = p;
    bad.external_draft = true;
    expect(admit_p1_trace(p1_trace_owner, bad), A::draft);
    bad = p;
    bad.layer_split = true;
    expect(admit_p1_trace(p1_trace_owner, bad), A::split);
    bad = p;
    bad.offline_tokens = false;
    expect(admit_p1_trace(p1_trace_owner, bad), A::not_offline_text);
    bad = p;
    bad.text_only = false;
    expect(admit_p1_trace(p1_trace_owner, bad), A::not_offline_text);
}

void test_cli() {
    P1Profile p = model();
    expect(inspect_p1_cli(0, nullptr, p), A::malformed_cli);
    expect(inspect({"strata-poly"}, p), A::missing_input);
    expect(inspect({"strata-poly", "--tokens", "--window"}, p), A::malformed_cli);
    for (const auto flag : {"--serve", "--images", "--check-batch", "--batch-mtp", "--draft-model",
                           "--layer-split", "--pinned-session", "--pin-dir", "--conversation-cache-mib",
                           "--attn-requant", "--tail-skip", "--generate", "--lookup=0"})
        check_extra({flag}, A::unsupported_flag);
    check_extra({"--lookup", "3"}, A::duplicate_flag);
    check_extra({"--slots", "0"}, A::duplicate_flag);
    check_extra({"--kv-whole", "--kv-whole"}, A::duplicate_flag);
    check_extra({"--kv-resident", "2048", "--kv-whole"}, A::nonresident);
    check_extra({"--kv-whole", "--kv-resident", "2048"}, A::nonresident);
    check_extra({"--kv-resident", "0", "--kv-whole"}, A::accepted);
    check_extra({"--threads", "2147483648"}, A::malformed_cli);
    check_extra({"--threads", "0x1"}, A::malformed_cli);
    check_extra({"--threads", "-1"}, A::malformed_cli);
    check_extra({"--threads", nullptr}, A::malformed_cli);

    struct Variant { std::size_t index; const char* value; A expected; };
    for (const auto variant : {Variant{6, "1", A::batched}, {8, "3", A::lookup},
                                {10, "0", A::window}, {10, "2", A::window},
                                {12, "fp16", A::not_native_q8}, {12, "", A::malformed_cli},
                                {16, "0", A::malformed_cli}, {18, "0junk", A::malformed_cli}}) {
        auto args = native_args();
        args[variant.index] = variant.value;
        expect(inspect(args, p), variant.expected);
    }
    auto args = native_args();
    args.erase(args.begin() + 13);
    expect(inspect(args, p), A::graphs);
    args = native_args();
    args.erase(args.begin() + 14);
    expect(inspect(args, p), A::draft);
    args = native_args();
    args.erase(args.begin() + 9, args.begin() + 11);
    expect(inspect(args, p), A::window); // upstream default infers a speculative window
    args = native_args();
    args.erase(args.begin() + 7, args.begin() + 9);
    expect(inspect(args, p), A::lookup); // default 3
    args = native_args();
    args.insert(args.begin() + 1, {"--lookup", "3"});
    expect(inspect(args, p), A::duplicate_flag); // a later zero must not hide ambiguous intent
    args = {"strata-poly", "--window", "1", "--no-draft", "--lookup", "0", "--kv", "q8_0",
            "--tokens", "1,2,3", "--no-graphs", "--model", "/m", "--slots", "0"};
    expect(inspect(args, p), A::accepted); // legitimate order is irrelevant
    expect(admit_p1_trace(p1_trace_owner, p), A::accepted);
    auto explicit_env_mtp = model();
    explicit_env_mtp.batch_mtp = true;
    expect(inspect(args, explicit_env_mtp), A::batched);
}
} // namespace

int main() {
    test_primary();
    test_cli();
}
