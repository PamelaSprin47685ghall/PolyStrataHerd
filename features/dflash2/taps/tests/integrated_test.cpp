// Isolated, single-sequence greedy diagnostic. Requires a free GPU.
// Keeps only the 2047-row suffix visible to this draft, even for long prompts.
// It does not exercise production scheduling or establish numerical parity.
#include <dflash2/engine_capture.hpp>
#include <dflash2/engine_window.hpp>
#include <dflash2/gguf_provider.hpp>
#include <dflash2/gguf_weights.hpp>
#include <dflash2/loader.hpp>
#include <dflash2/proposal.hpp>
#include <dflash2/draft_output.hpp>
#include <dflash2/selector.hpp>
#include <herd/patch.hpp>
#include <engine.hpp>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <stdexcept>
#include <vector>

extern "C" int DobbyHook(void*, void*, void**);
namespace {
void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(hipMalloc(&p, n * sizeof(T))); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
int32_t greedy(const float* logits, int n) {
    if (!logits || n <= 0) throw std::runtime_error("invalid target logits");
    for (int i = 0; i < n; ++i)
        if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite target logits");
    return int32_t(std::max_element(logits, logits + n) - logits);
}
}
int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s SAGE.gguf DRAFT.gguf [TOKEN ...]\n", argv[0]); return 2; }
    try {
        std::vector<int32_t> prefix;
        for (int i = 3; i < argc; ++i) {
            char* end = nullptr;
            errno = 0;
            long token = std::strtol(argv[i], &end, 10);
            if (errno || end == argv[i] || *end || token < 0 || token >= 248320)
                throw std::invalid_argument("invalid prefix token");
            prefix.push_back(static_cast<int32_t>(token));
        }
        if (prefix.empty()) prefix.push_back(248044);
        if (prefix.size() > 262112) throw std::invalid_argument("prefix exceeds diagnostic context");
        constexpr const char* symbol = "_ZN6strata4poly6Qwen3510layer_tailERNS0_5LayerEii";
        void* target = herd::resolve(symbol);
        if (!target || DobbyHook(target, herd::dflash2::tail_replacement(), herd::dflash2::original_slot()) != 0 ||
            !*herd::dflash2::original_slot()) throw std::runtime_error("cannot install Qwen35 layer_tail hook");
        strata::poly::Options opt;
        opt.model = argv[1]; opt.graphs = false; opt.batch = 1; opt.window = 8;
        opt.draft = false; opt.max_context = static_cast<int>(prefix.size()) + 32; opt.kv_format = strata::poly::KvFmt::kQ8_0;
        opt.vram_reserve_mib = 1024;
        auto engine = strata::poly::Engine::open(opt);
        if (engine->pos() != 0 || engine->max_window() < 8 || engine->n_vocab() != 248320)
            throw std::runtime_error("unexpected target initial state or window size");
        constexpr int width = herd::dflash2::kTapWidth, layers = herd::dflash2::kTapLayers;
        constexpr uint64_t epoch = 73;
        constexpr int capacity = 2047; // All older rows are outside the draft's 2048-token window.
        const int prompt_rows = static_cast<int>(prefix.size());
        Device<float> storage(size_t(capacity) * layers * width);
        Device<herd::dflash2::TapTag> tags(size_t(capacity) * layers);
        Device<uint32_t> status(1);
        check(hipMemset(tags.p, 0, size_t(capacity) * layers * sizeof(herd::dflash2::TapTag)));
        // Read prompt rows in eval-sized chunks, like the ordinary prefill
        // path. The final row runs separately to obtain the next-token logits.
        // The ring keeps only the suffix visible to the draft's first query.
        // No session resume, cancellation or Engine::read is supported here.
        int at = 0;
        while (at + 1 < prompt_rows) {
            const int count = std::min({prompt_rows - 1 - at, engine->max_rows(), capacity});
            herd::dflash2::capture_eval_rows(*engine, prefix.data() + at, count, false,
                                            storage.p, tags.p, capacity, epoch, status.p);
            at += count;
        }
        herd::dflash2::capture_eval_rows(*engine, prefix.data() + at, 1, true,
                                        storage.p, tags.p, capacity, epoch, status.p);
        int32_t anchor = greedy(engine->logits(), engine->n_vocab());
        std::vector<float> ring_values(size_t(capacity) * layers * width);
        std::vector<herd::dflash2::TapTag> host_tags(size_t(capacity) * layers);
        check(hipMemcpy(ring_values.data(), storage.p, ring_values.size() * sizeof(float), hipMemcpyDeviceToHost));
        check(hipMemcpy(host_tags.data(), tags.p, host_tags.size() * sizeof(host_tags[0]), hipMemcpyDeviceToHost));
        std::vector<float> values;
        std::vector<int64_t> prefix_positions;
        const int first_visible = std::max(0, prompt_rows - capacity);
        for (int row = first_visible; row < prompt_rows; ++row) {
          const size_t base = size_t(row % capacity) * layers;
          for (int layer = 0; layer < layers; ++layer) {
            const size_t slot = base + layer;
            if (host_tags[slot].position != row || host_tags[slot].epoch != epoch)
                throw std::runtime_error("missing target layer capture");
            double energy = 0;
            for (int d = 0; d < width; ++d) {
                float x = ring_values[slot * width + d];
                if (!std::isfinite(x)) throw std::runtime_error("nonfinite target layer capture");
                energy += double(x) * x;
            }
            if (!(energy > 0)) throw std::runtime_error("empty target layer capture");
          }
          const float* begin = ring_values.data() + base * width;
          values.insert(values.end(), begin, begin + size_t(layers) * width);
          prefix_positions.push_back(row);
        }
        if (engine->pos() != prompt_rows) throw std::runtime_error("unexpected committed prefix position");
        // The anchor is already sampled from the target. Like ordinary
        // generation, stop before drafting if that first token ends the sequence.
        if (anchor == 248046) {
            std::printf("prefix=%d anchor=%d eos=1; no draft window\n", prompt_rows, anchor);
            return 0;
        }
        herd::dflash2::Loader loader(argv[2]);
        auto weights = herd::dflash2::assemble_model_weights(loader);
        herd::dflash2::GgufMatrixProvider matrices(loader);
        herd::dflash2::Selector selector(loader.tensor("selector_hidden.weight"),
            loader.tensor("selector_predecessor.weight"), loader.tensor("selector_successor.weight"), 16);
        herd::dflash2::TargetTokenIO io(*engine);
        // Each verification writes to scratch, never into the committed prefix.
        // Only the anchor and accepted guesses become context for the next draft.
        constexpr int scratch_capacity = 8;
        Device<float> scratch(size_t(scratch_capacity) * layers * width);
        Device<herd::dflash2::TapTag> scratch_tags(size_t(scratch_capacity) * layers);
        check(hipMemset(scratch_tags.p, 0, size_t(scratch_capacity) * layers * sizeof(herd::dflash2::TapTag)));
        std::vector<float> scratch_values(size_t(scratch_capacity) * layers * width);
        std::vector<herd::dflash2::TapTag> scratch_host_tags(size_t(scratch_capacity) * layers);
        herd::dflash2::EngineWindow target_window(*engine, greedy, [](int32_t) { return true; },
            [](int32_t token) { return token == 248046; },
            [&](const int32_t* tokens, int count) {
                herd::dflash2::capture_window_rows(*engine, tokens, count, scratch.p, scratch_tags.p,
                                                   scratch_capacity, epoch, status.p);
            });
        herd::dflash2::WindowDriver driver(target_window);
        for (int round = 0; round < 4 && anchor != 248046; ++round) {
            const int64_t first = engine->pos();
            const int rows = std::min<int64_t>(8, engine->max_context() - first);
            if (rows < 2) break;
            auto proposed = herd::dflash2::propose_diagnostic(io, weights, matrices, selector,
                values.data(), int(prefix_positions.size()), prefix_positions.data(), anchor,
                first, rows, 0.0f);
            std::vector<int32_t> tokens;
            for (const auto& step : proposed) tokens.push_back(step.token);
            if (int(tokens.size()) != rows - 1) throw std::runtime_error("wrong proposal count");
            const auto result = driver.verify(anchor, tokens);
            const int kept = 1 + result.accepted;
            if (engine->pos() != first + kept) throw std::runtime_error("wrong committed position");
            check(hipMemcpy(scratch_values.data(), scratch.p, scratch_values.size() * sizeof(float), hipMemcpyDeviceToHost));
            check(hipMemcpy(scratch_host_tags.data(), scratch_tags.p,
                            scratch_host_tags.size() * sizeof(scratch_host_tags[0]), hipMemcpyDeviceToHost));
            const size_t discard = prefix_positions.size() + size_t(kept) > size_t(capacity)
                ? prefix_positions.size() + size_t(kept) - size_t(capacity) : 0;
            if (discard) {
                prefix_positions.erase(prefix_positions.begin(), prefix_positions.begin() + discard);
                values.erase(values.begin(), values.begin() + discard * layers * width);
            }
            for (int row = 0; row < kept; ++row) {
                const int64_t position = first + row;
                const size_t slot = size_t(position % scratch_capacity);
                for (int layer = 0; layer < layers; ++layer) {
                    const auto& tag = scratch_host_tags[slot * layers + layer];
                    if (tag.position != position || tag.epoch != epoch)
                        throw std::runtime_error("missing committed window capture");
                }
                const float* begin = scratch_values.data() + slot * layers * width;
                for (size_t i = 0; i < size_t(layers) * width; ++i)
                    if (!std::isfinite(begin[i])) throw std::runtime_error("nonfinite committed window capture");
                values.insert(values.end(), begin, begin + size_t(layers) * width);
                prefix_positions.push_back(position);
            }
            std::printf("round=%d prefix=%lld anchor=%d proposals=%zu accepted=%d next=%d eos=%d target_pos=%lld\n",
                round, (long long)first, anchor, tokens.size(), result.accepted,
                result.next_token, int(result.finished), (long long)engine->pos());
            if (result.finished) break;
            anchor = result.next_token;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "DFlash2 integrated diagnostic: %s\n", e.what());
        return 1;
    }
}
