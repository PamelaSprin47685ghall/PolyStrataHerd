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
     '        herd::wiki::DriverGate wiki_gate(s.wiki_name_gate, engine.n_vocab(), eos);\n'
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
int64_t wiki_probe_rows(const char* key, int64_t fallback = -1, bool align = true) {
    const char* text = std::getenv(key);
    if (!text || !*text) {
        if (fallback >= 0) return fallback;
        throw std::runtime_error("missing wiki probe row interval");
    }
    char* end = nullptr;
    const auto value = std::strtoll(text, &end, 10);
    if (!end || *end != '\0' || value < 0 || value > 8192 || (align && value % 4))
        throw std::runtime_error("wiki probe row interval must align to four");
    return static_cast<int64_t>(value);
}
std::pair<int64_t, int64_t> wiki_probe_interval() {
    const auto first = wiki_probe_rows("HERD_WIKI_PATCH_FIRST");
    const auto count = wiki_probe_rows("HERD_WIKI_PATCH_COUNT");
    if (count > 128) throw std::runtime_error("wiki probe interval cannot exceed 128 rows");
    return {first, count};
}
std::vector<uint8_t> wiki_probe_read(const char* path, size_t bytes) {
    if (!path || !bytes || bytes > (256u << 20))
        throw std::runtime_error("invalid wiki probe slab bound");
    std::vector<uint8_t> data(bytes);
    std::ifstream in(path, std::ios::binary);
    if (!in.read((char*) data.data(), (std::streamsize) bytes) ||
        in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("invalid wiki probe slab geometry");
    return data;
}
'''),
    ('        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {',
     r'''        if (line == "WIKI_EXPORT_STATE 1") {
            try {
                const int64_t end = (int64_t) ss.kept.seq().size();
                const char* destination = std::getenv("HERD_WIKI_EXPORT_STATE");
                if (!destination || std::getenv("HERD_WIKI_APPLY_CHANGED_ROWS") || !slots.empty() ||
                    !end || engine.pos() != end || !engine.state_bytes() || engine.state_bytes() > (256u << 20))
                    throw std::runtime_error("invalid wiki diagnostic state export");
                std::vector<uint8_t> state(engine.state_bytes());
                engine.save_state(state.data());
                std::ofstream out(destination, std::ios::binary | std::ios::trunc);
                out.write((const char*) state.data(), (std::streamsize) state.size());
                if (!out) throw std::runtime_error("cannot persist wiki exported state");
                std::printf("WIKI_STATE_EXPORTED %lld %zu\n", (long long) end, state.size());
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("WIKI_EXPORT_ROWS ", 0) == 0) {
            try {
                const auto first = wiki_probe_rows("HERD_WIKI_EXPORT_FIRST", -1, false);
                const auto count = wiki_probe_rows("HERD_WIKI_EXPORT_COUNT", -1, false);
                const auto end = (int64_t) ss.kept.seq().size();
                const char* destination = std::getenv("HERD_WIKI_EXPORT_PATH");
                if (line != "WIKI_EXPORT_ROWS 1" || !destination || !slots.empty() || !count ||
                    first + count > end || engine.pos() != end || !engine.row_bytes() ||
                    engine.row_bytes() > (1u << 20) || (size_t) count * engine.row_bytes() > (256u << 20))
                    throw std::runtime_error("invalid wiki export request");
                std::vector<uint8_t> rows((size_t) count * engine.row_bytes());
                engine.save_rows(first, count, rows.data());
                std::ofstream out(destination, std::ios::binary | std::ios::trunc);
                out.write((const char*) rows.data(), (std::streamsize) rows.size());
                if (!out) throw std::runtime_error("cannot persist wiki exported rows");
                std::printf("WIKI_EXPORTED %lld %zu\n", (long long) count, rows.size());
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {'''),
    ('    if (save) {\n        const uint64_t body', r'''    if (save) {
        if (std::getenv("HERD_WIKI_APPLY_CHANGED_ROWS"))
            return refuse(SessionError::invalid, "experimental wiki branch cannot become a persistent archive");
        const uint64_t body'''),
    ("        r.resume = kept.resume(ids);", r'''        if (const char* path = std::getenv("HERD_WIKI_APPLY_CHANGED_ROWS")) {
            const auto [first, count] = wiki_probe_interval();
            const auto old_count = wiki_probe_rows("HERD_WIKI_PATCH_OLD_COUNT", count);
            const auto& old = kept.seq();
            const int64_t end = (int64_t) old.size(), delta = count - old_count;
            const int64_t new_end = end + delta, suffix = end - first - old_count;
            if (prefill_only || !pictures.at.empty() || engine.pos() != end || n <= new_end ||
                suffix < 0 || old_count > 128 || !engine.row_bytes() || engine.row_bytes() > (1u << 20) ||
                (delta && suffix < 64))
                throw std::runtime_error("wiki candidate does not fit the restored layout");
            if (!std::equal(old.begin(), old.begin() + first, ids.begin()) ||
                !std::equal(old.begin() + first + old_count, old.end(), ids.begin() + first + count))
                throw std::runtime_error("wiki candidate changed outside the donor interval");
            if (!delta && std::equal(old.begin() + first, old.begin() + first + old_count, ids.begin() + first))
                throw std::runtime_error("wiki candidate has no edited tokens");
            if (delta) {
                const auto shifted = wiki_probe_read(std::getenv("HERD_WIKI_SHIFTED_SUFFIX"),
                                                     (size_t) suffix * engine.row_bytes());
                std::vector<uint8_t> state(engine.state_bytes());
                engine.save_state(state.data());
                // Only an aligned long suffix is admitted. Relative raw ring
                // positions are restored by load_state; the values themselves
                // and GDN/PLE/conv remain approximate older projections.
                engine.load_rows(shifted.data(), first + count, suffix, first + count, suffix);
                engine.load_state(state.data(), new_end);
            }
            if (count) {
                const auto rows = wiki_probe_read(path, (size_t) count * engine.row_bytes());
                engine.load_rows(rows.data(), first, count, first, count);
            }
            if (const char* oracle = std::getenv("HERD_WIKI_ORACLE_STATE")) {
                const auto state = wiki_probe_read(oracle, engine.state_bytes());
                engine.load_state(state.data(), new_end);
                std::fprintf(stderr, "strata-poly: wiki oracle state ablation (not local)\n");
            }
            // Branch only. The derived recurrent/causal suffix is still
            // approximate; never publish this as a canonical Wiki archive.
            kept.adopt(std::vector<int32_t>(ids.begin(), ids.begin() + new_end));
            std::fprintf(stderr, "strata-poly: wiki experimental rows first=%lld count=%lld shift=%lld residual_state=old\n",
                         (long long) first, (long long) count, (long long) delta);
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
