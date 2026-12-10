"""Generate an opt-in product driver from the exact pinned upstream main TU.

Never write into the upstream checkout. Refuse an unfamiliar source even if
the spellings of its integration anchors happen to match.
"""
import argparse
import hashlib
from pathlib import Path


PIN = "95aa56b169c6261cb28b4e2f5edeb8689c60bcfc277c5892520a19bd2c7c15bc"
CHANGES = (
    ('#include "guesses.hpp"', '#include "guesses.hpp"\n#include "driver_gate.hpp"'),
    ('    unsigned long long seed = 0;',
     '    unsigned long long seed = 0;\n    bool wiki_name_gate = false;'),
    ('        else if (key == "prefill")', '        else if (key == "wiki_name_gate") {\n'
     '            if (tok != "wiki_name_gate=1") return false;\n'
     '            s.wiki_name_gate = true;\n'
     '        }\n        else if (key == "prefill")'),
    ('        const auto pick = [&](const float* logits) {\n',
     '        herd::wiki::DriverGate wiki_gate(s.wiki_name_gate, engine.n_vocab());\n'
     '        const auto pick = [&](const float* logits) {\n'),
    ('return (int32_t) sampler.pick(logits, engine.n_vocab(), s, history, rng);',
     'return (int32_t) sampler.pick(wiki_gate.mask(logits), engine.n_vocab(), s, history, rng);'),
    ('            on_token(t);\n            ++r.produced;',
     '            wiki_gate.observe(t);\n            on_token(t);\n            ++r.produced;'),
    ('            Sampler::greedy(s) && !follow && !reads_logits',
     '            !s.wiki_name_gate && Sampler::greedy(s) && !follow && !reads_logits'),
    ('batch_slots=%d co_read=%d sessions=1 vision_shm=1 bin_tok=1 pinned_tokens=',
     'batch_slots=%d co_read=%d sessions=1 vision_shm=1 bin_tok=1 wiki_name_gate=1 pinned_tokens='),
    ('        r.decode_ms = ms_since(t0);\n        return r;',
     '        if (s.wiki_name_gate) std::fprintf(stderr, "strata-poly: wiki name masked steps=%zu\\n", '
     'wiki_gate.masked_steps());\n        r.decode_ms = ms_since(t0);\n        return r;'),
    ('        std::string wrong;\n        if (file.empty()) pictures = Pictures{};',
     '        if (s.wiki_name_gate && (!slots.empty() || engine.drafts() || ss.look || !file.empty())) {\n'
     '            std::printf("ERR wiki name gate needs text-only single-slot non-speculative generation\\n");\n'
     '            std::fflush(stdout);\n            continue;\n        }\n'
     '        std::string wrong;\n        if (file.empty()) pictures = Pictures{};'),
)


def prepare(raw):
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unrecognized upstream poly/main.cpp")
    text = raw.decode("utf-8")
    for before, after in CHANGES:
        if text.count(before) != 1:
            raise ValueError(f"ambiguous native driver anchor: {before!r}")
        text = text.replace(before, after, 1)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as file:
        file.write(prepare(args.upstream.read_bytes()))


if __name__ == "__main__":
    main()

# These hooks are compiled only into isolated diagnostics; a normal name-gate
# driver never honors state-write environment variables.
KV_PROBE = (
    ("namespace {", r'''namespace {
std::pair<int64_t, int64_t> wiki_probe_interval() {
    const auto parse = [](const char* key) {
        const char* text = std::getenv(key);
        if (!text || !*text) throw std::runtime_error("missing wiki probe row interval");
        char* end = nullptr;
        const auto value = std::strtoll(text, &end, 10);
        if (!end || *end != '\0' || value < 0 || value > 8192 || value % 4)
            throw std::runtime_error("wiki probe row interval must align to four");
        return static_cast<int64_t>(value);
    };
    const auto first = parse("HERD_WIKI_PATCH_FIRST");
    const auto count = parse("HERD_WIKI_PATCH_COUNT");
    if (count < 4 || count > 64) throw std::runtime_error("wiki probe interval must be 4..64 rows");
    return {first, count};
}
'''),
    ('    if (save) {\n        const uint64_t body', r'''    if (save) {
        if (std::getenv("HERD_WIKI_APPLY_CHANGED_ROWS"))
            return refuse(SessionError::invalid, "experimental wiki branch cannot become a persistent archive");
        const uint64_t body'''),
    ("        r.resume = kept.resume(ids);", r'''        if (const char* path = std::getenv("HERD_WIKI_APPLY_CHANGED_ROWS")) {
            const auto [first, count] = wiki_probe_interval();
            const auto& old = kept.seq();
            const int64_t end = (int64_t) old.size();
            if (prefill_only || !pictures.at.empty() || engine.pos() != end || n <= end ||
                first + count > end || !engine.row_bytes() || engine.row_bytes() > (1u << 20))
                throw std::runtime_error("wiki candidate needs an already restored equal-layout prefix");
            bool changed = false;
            for (int64_t i = 0; i < end; ++i) {
                if (old[(size_t) i] == ids[(size_t) i]) continue;
                if (i < first || i >= first + count)
                    throw std::runtime_error("wiki candidate changed outside the donor interval");
                changed = true;
            }
            if (!changed) throw std::runtime_error("wiki candidate has no edited tokens");
            std::vector<uint8_t> rows((size_t) count * engine.row_bytes());
            std::ifstream in(path, std::ios::binary);
            if (!in.read((char*) rows.data(), (std::streamsize) rows.size()) ||
                in.peek() != std::char_traits<char>::eof())
                throw std::runtime_error("invalid wiki candidate row geometry");
            engine.load_rows(rows.data(), first, count, first, count);
            // Branch only. The derived recurrent/causal suffix is still
            // approximate; never publish this as a canonical Wiki archive.
            kept.adopt(std::vector<int32_t>(ids.begin(), ids.begin() + end));
            std::fprintf(stderr, "strata-poly: wiki experimental rows first=%lld count=%lld residual_state=old\n",
                         (long long) first, (long long) count);
        }
        r.resume = kept.resume(ids);
        if (const char* path = std::getenv("HERD_WIKI_KV_APPLY_PAGE0")) {
            if (r.resume != 2051 || n != 2052 || prefill_only || !pictures.at.empty() || !engine.row_bytes())
                throw std::runtime_error("wiki KV probe requires the 2051/1 synthetic replay");
            if (engine.row_bytes() > (1u << 20))
                throw std::runtime_error("wiki KV probe row size is not supported");
            const auto bytes = (std::streamsize) (4 * engine.row_bytes());
            std::vector<uint8_t> rows((size_t) bytes);
            std::ifstream in(path, std::ios::binary);
            if (!in.read((char*) rows.data(), bytes) || in.peek() != std::char_traits<char>::eof())
                throw std::runtime_error("invalid wiki page0 K/V replacement size");
            engine.load_rows(rows.data(), 0, 4, 0, 4);
        }
        if (const char* path = std::getenv("HERD_WIKI_KV_READBACK")) {
            if (r.resume != 2051 || n != 2052 || prefill_only || !pictures.at.empty() || !engine.row_bytes()
                || engine.row_bytes() > (1u << 20))
                throw std::runtime_error("wiki KV readback requires the 2051/1 synthetic replay");
            const auto bytes = (std::streamsize) (4 * engine.row_bytes());
            std::vector<uint8_t> rows((size_t) bytes);
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            for (int first : {0, 4}) {
                engine.save_rows(first, 4, rows.data());
                out.write((const char*) rows.data(), bytes);
            }
            if (!out) throw std::runtime_error("cannot write wiki K/V readback");
        }'''),
    ('        if (prefill_only) {\n            r.finish = "stop";', r'''        if (prefill_only) {
            if (const char* path = std::getenv("HERD_WIKI_CAPTURE_CHANGED_ROWS")) {
                const auto [first, count] = wiki_probe_interval();
                if (n != first + count || r.resume != first || r.read != count ||
                    !pictures.at.empty() || !engine.row_bytes() || engine.row_bytes() > (1u << 20))
                    throw std::runtime_error("wiki donor must encode only the changed aligned interval");
                std::vector<uint8_t> rows((size_t) count * engine.row_bytes());
                engine.save_rows(first, count, rows.data());
                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                out.write((const char*) rows.data(), (std::streamsize) rows.size());
                if (!out) throw std::runtime_error("cannot persist wiki candidate donor interval");
            }
            if (const char* path = std::getenv("HERD_WIKI_KV_CAPTURE_PAGE0")) {
                if (n != 4 || !pictures.at.empty() || !engine.row_bytes() || engine.row_bytes() > (1u << 20))
                    throw std::runtime_error("wiki K/V donor requires a four-token text-only prefill");
                const auto bytes = (std::streamsize) (4 * engine.row_bytes());
                std::vector<uint8_t> rows((size_t) bytes);
                engine.save_rows(0, 4, rows.data());
                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                out.write((const char*) rows.data(), bytes);
                if (!out) throw std::runtime_error("cannot write wiki K/V donor");
            }
            r.finish = "stop";'''),
)


def prepare_state_probe(raw):
    text = prepare(raw)
    for before, after in KV_PROBE:
        if text.count(before) != 1:
            raise ValueError(f"ambiguous native state probe anchor: {before!r}")
        text = text.replace(before, after, 1)
    return text
