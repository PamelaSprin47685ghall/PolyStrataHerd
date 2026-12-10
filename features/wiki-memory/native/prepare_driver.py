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
    ("        r.resume = kept.resume(ids);", r'''        r.resume = kept.resume(ids);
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
