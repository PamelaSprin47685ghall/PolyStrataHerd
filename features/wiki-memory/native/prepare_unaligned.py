"""Opt-in verified-source code generation for the unaligned edit probe."""
from prepare_driver import prepare_state_probe
from prepare_qsa_probe import prepare_qsa_raw_tape

BRIDGE = '#include "diagnostic_splice.hpp"\n'
TAIL_ANCHOR = "    bool copied = false;\n    for (int il"
TAIL_START = r'''    const auto* wiki_raw_tail = herd_wiki_diagnostic::tail;
    size_t wiki_tail_offset = 0;
    bool copied = false;
    for (int il'''
TAIL_LINE = '        const uint8_t* esrc = src + B.extra_off;'
TAIL_DATA = r'''        const uint8_t* esrc = src + B.extra_off;
        if (wiki_raw_tail) {
            const size_t bytes = (size_t) (pos % B.idx_block) * idx_dim_ * sizeof(float);
            if (bytes > wiki_raw_tail->size() - wiki_tail_offset)
                throw std::runtime_error("short Wiki QSA raw tail");
            if (bytes) esrc = wiki_raw_tail->data() + wiki_tail_offset;
            wiki_tail_offset += bytes;
        }'''
TAIL_END = '    if (copied) ck(cudaStreamSynchronize(cs(st_)), "load extra");'
TAIL_CHECK = TAIL_END + r'''
    if (wiki_raw_tail && wiki_tail_offset != wiki_raw_tail->size())
        throw std::runtime_error("extra bytes in Wiki QSA raw tail");
    if (wiki_raw_tail) herd_wiki_diagnostic::tail_was_used = true;'''

MAIN_ANCHOR = '        r.resume = kept.resume(ids);'
MAIN_EDIT = r'''        if (const char* path = std::getenv("HERD_WIKI_SPLICE_ROWS")) {
            const auto number = [](const char* key, int64_t max = 8192) -> int64_t {
                const char* text = std::getenv(key);
                if (!text || !*text) throw std::runtime_error("missing Wiki splice boundary");
                char* end = nullptr;
                const auto x = std::strtoll(text, &end, 10);
                if (*end || x < 0 || x > max) throw std::runtime_error("invalid Wiki splice boundary");
                return (int64_t) x;
            };
            const auto first = number("HERD_WIKI_SPLICE_FIRST");
            const auto old_last = number("HERD_WIKI_SPLICE_OLD_LAST");
            const auto new_last = number("HERD_WIKI_SPLICE_NEW_LAST");
            const auto& old = kept.seq();
            const auto end = (int64_t) old.size();
            const auto revised = end - old_last + new_last;
            const size_t stride = engine.row_bytes();
            if (prefill_only || !pictures.at.empty() || engine.kv_format() != (int) KvFmt::kQ8_0 ||
                engine.pos() != end || first > old_last || first > new_last ||
                old_last > end || revised <= first || revised >= n || !stride ||
                stride > (1u << 20) || !engine.state_bytes() || engine.state_bytes() > (256u << 20) ||
                std::getenv("HERD_WIKI_APPLY_CHANGED_ROWS") ||
                !std::equal(old.begin(), old.begin() + first, ids.begin()) ||
                !std::equal(old.begin() + old_last, old.end(), ids.begin() + new_last))
                throw std::runtime_error("invalid checked Wiki splice");
            const auto data = wiki_probe_read(path, (size_t) revised * stride);
            const auto bytes = number("HERD_WIKI_SPLICE_TAIL_BYTES", 1 << 20);
            auto tail = bytes ? wiki_probe_read(std::getenv("HERD_WIKI_SPLICE_TAIL"), bytes)
                              : std::vector<uint8_t>{};
            const char* evolution = std::getenv("HERD_WIKI_SPLICE_EVOLUTION");
            auto state = evolution ? wiki_probe_read(evolution, engine.state_bytes())
                                   : std::vector<uint8_t>(engine.state_bytes());
            if (!evolution) engine.save_state(state.data());
            engine.load_rows(data.data(), 0, revised, first, revised - first);
            {
                const herd_wiki_diagnostic::TailScope install(tail);
                engine.load_state(state.data(), revised);
                install.require_used();
            }
            kept.adopt(std::vector<int32_t>(ids.begin(), ids.begin() + revised));
            std::fprintf(stderr, "strata-poly: wiki unaligned splice first=%lld old=%lld new=%lld tail_bytes=%zu residual_state=%s\n",
                         (long long) first, (long long) end, (long long) revised, tail.size(),
                         evolution ? "maintenance" : "old");
        }
''' + MAIN_ANCHOR


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"ambiguous native unaligned diagnostic anchor: {old!r}")
    return text.replace(old, new, 1)


def prepare_unaligned_qwen4(raw):
    text = prepare_qsa_raw_tape(raw)
    for old, new in ((TAIL_ANCHOR, TAIL_START), (TAIL_LINE, TAIL_DATA), (TAIL_END, TAIL_CHECK)):
        text = replace(text, old, new)
    return BRIDGE + text


def prepare_unaligned_driver(raw):
    text = prepare_state_probe(raw)
    text = replace(text, MAIN_ANCHOR, MAIN_EDIT)
    text = replace(text, IMPORT_ANCHOR, IMPORT)
    old = 'if (std::getenv("HERD_WIKI_APPLY_CHANGED_ROWS"))'
    text = replace(text, old,
                   'if (std::getenv("HERD_WIKI_SPLICE_ROWS") || std::getenv("HERD_WIKI_APPLY_CHANGED_ROWS"))')
    return BRIDGE + text


# Import after a fresh process start from the host's independently verified
# namespace/model/revision manifest. This is diagnostic plumbing, not an
# environment-variable setter in the normal serving executable.
IMPORT_ANCHOR = '        if (line == "WIKI_EXPORT_STATE 1") {'
IMPORT = r'''        if (line.rfind("WIKI_IMPORT_IMAGE ", 0) == 0) {
            try {
                std::vector<int32_t> ids;
                const char* kv_path = std::getenv("HERD_WIKI_IMPORT_ROWS");
                const char* state_path = std::getenv("HERD_WIKI_IMPORT_STATE");
                if (!kv_path || !state_path || !slots.empty() || engine.pos() != 0 ||
                    !ss.kept.seq().empty() || engine.kv_format() != (int) KvFmt::kQ8_0 ||
                    !parse_ids(line.c_str() + 18, ids) || ids.empty() ||
                    ids.size() >= (size_t) engine.max_context() ||
                    ids.size() > 8192 || !engine.row_bytes() || engine.row_bytes() > (1u << 20) ||
                    !engine.state_bytes() || engine.state_bytes() > (256u << 20) ||
                    std::any_of(ids.begin(), ids.end(), [&](int32_t t) { return t < 0 || t >= engine.n_vocab(); }))
                    throw std::runtime_error("invalid fresh Wiki image import");
                const auto rows = wiki_probe_read(kv_path, ids.size()*engine.row_bytes());
                const auto state = wiki_probe_read(state_path, engine.state_bytes());
                std::vector<uint8_t> tail;
                if (const char* path = std::getenv("HERD_WIKI_IMPORT_TAIL")) {
                    std::ifstream f(path, std::ios::binary | std::ios::ate);
                    const auto bytes = f.tellg();
                    if (bytes < 0 || bytes > (1 << 20))
                        throw std::runtime_error("invalid Wiki image raw-tail size");
                    if (bytes) tail = wiki_probe_read(path, (size_t) bytes);
                }
                const auto n = (int64_t) ids.size();
                engine.load_rows(rows.data(), 0, n, 0, n);
                {
                    const herd_wiki_diagnostic::TailScope install(tail);
                    engine.load_state(state.data(), n);
                    install.require_used();
                }
                ss.kept.adopt(std::move(ids));
                std::printf("WIKI_IMAGE_IMPORTED %lld %zu\n", (long long) n, rows.size() + state.size()+tail.size());
            } catch (const std::exception& e) {
                ss.kept.drop();
                engine.reset();
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
''' + IMPORT_ANCHOR
