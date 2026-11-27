// Explicit, model-dependent diagnostic. Never registered as a production feature.
#include <dflash2/engine_capture.hpp>
#include <herd/patch.hpp>
#include <engine.hpp>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" int DobbyHook(void*, void*, void**);
namespace {
void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t count) { check(hipMalloc(&p, count * sizeof(T))); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
}
int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]); return 2; }
    try {
        constexpr const char* symbol = "_ZN6strata4poly6Qwen3510layer_tailERNS0_5LayerEii";
        void* target = herd::resolve(symbol);
        if (!target) throw std::runtime_error("Qwen35 layer_tail symbol not found");
        if (DobbyHook(target, herd::dflash2::tail_replacement(), herd::dflash2::original_slot()) != 0 ||
            !*herd::dflash2::original_slot())
            throw std::runtime_error("Qwen35 layer_tail hook installation failed");
        strata::poly::Options opt;
        opt.model = argv[1]; opt.graphs = false; opt.batch = 0;
        opt.window = 4; opt.draft = false; opt.max_context = 256;
        opt.kv_format = strata::poly::KvFmt::kQ8_0;
        opt.vram_reserve_mib = 1024;
        auto engine = strata::poly::Engine::open(opt);
        constexpr int width = herd::dflash2::kTapWidth, layers = herd::dflash2::kTapLayers;
        constexpr uint64_t epoch = 73;
        constexpr int capacity = 4;
        Device<float> storage(capacity * layers * width);
        Device<herd::dflash2::TapTag> tags(capacity * layers);
        Device<uint32_t> status(1);
        check(hipMemset(tags.p, 0, capacity * layers * sizeof(herd::dflash2::TapTag)));
        const int64_t position = engine->pos();
        const int32_t tokens[capacity] = {248044, 248044, 248044, 248044};
        herd::dflash2::capture_window_rows(*engine, tokens, capacity, storage.p, tags.p, capacity, epoch, status.p);
        std::vector<float> values(capacity * layers * width);
        std::vector<herd::dflash2::TapTag> host_tags(capacity * layers);
        check(hipMemcpy(values.data(), storage.p, values.size() * sizeof(float), hipMemcpyDeviceToHost));
        check(hipMemcpy(host_tags.data(), tags.p, host_tags.size() * sizeof(host_tags[0]), hipMemcpyDeviceToHost));
        for (int row = 0; row < capacity; ++row) for (int layer = 0; layer < layers; ++layer) {
            const size_t slot = size_t((position + row) % capacity) * layers + layer;
            if (host_tags[slot].position != position + row || host_tags[slot].epoch != epoch)
                throw std::runtime_error("missing or stale target layer capture");
            double energy = 0;
            for (int i = 0; i < width; ++i) {
                float x = values[slot * width + i];
                if (!std::isfinite(x)) throw std::runtime_error("nonfinite target layer capture");
                energy += double(x) * x;
            }
            if (!(energy > 0)) throw std::runtime_error("empty target layer capture");
        }
        engine->keep(2);
        if (engine->pos() != position + 2) throw std::runtime_error("capture window did not commit prefix");
        herd::dflash2::capture_window(*engine, tokens[2], storage.p, tags.p, capacity, epoch + 1, status.p);
        engine->keep(1);
        check(hipMemcpy(host_tags.data(), tags.p, host_tags.size() * sizeof(host_tags[0]), hipMemcpyDeviceToHost));
        for (int layer = 0; layer < layers; ++layer) {
            const size_t slot = size_t((position + 2) % capacity) * layers + layer;
            if (host_tags[slot].position != position + 2 || host_tags[slot].epoch != epoch + 1)
                throw std::runtime_error("new capture did not replace rejected row");
        }
        const int64_t eval_position = engine->pos();
        herd::dflash2::capture_eval_rows(*engine, tokens, 2, true, storage.p, tags.p,
                                        capacity, epoch + 2, status.p);
        if (engine->pos() != eval_position + 2 || !engine->logits())
            throw std::runtime_error("prompt capture did not advance or produce logits");
        check(hipMemcpy(host_tags.data(), tags.p, host_tags.size() * sizeof(host_tags[0]), hipMemcpyDeviceToHost));
        for (int row = 0; row < 2; ++row) for (int layer = 0; layer < layers; ++layer) {
            const size_t slot = size_t((eval_position + row) % capacity) * layers + layer;
            if (host_tags[slot].position != eval_position + row || host_tags[slot].epoch != epoch + 2)
                throw std::runtime_error("missing prompt capture");
        }
        // The serving adapter arms around calls it does not own. Verify the
        // externally driven path against the real engine, including a rejected
        // speculative row that is replaced by the next committed evaluation.
        std::string why;
        const int64_t armed_pos = engine->pos();
        if (herd::dflash2::arm_rows(*engine, {2, false, 0}, storage.p, tags.p,
                                    capacity, status.p, &why))
            throw std::runtime_error("zero capture epoch accepted");
        if (!herd::dflash2::arm_rows(*engine, {2, true, epoch + 3}, storage.p, tags.p,
                                     capacity, status.p, &why))
            throw std::runtime_error("window arm: " + why);
        if (herd::dflash2::arm_rows(*engine, {1, true, epoch + 4}, storage.p, tags.p,
                                    capacity, status.p, &why))
            throw std::runtime_error("nested capture accepted");
        engine->window(tokens, 2);
        if (!herd::dflash2::disarm_rows(status.p, &why))
            throw std::runtime_error("window disarm: " + why);
        engine->keep(1);
        check(hipMemcpy(host_tags.data(), tags.p, host_tags.size() * sizeof(host_tags[0]), hipMemcpyDeviceToHost));
        for (int row = 0; row < 2; ++row) for (int layer = 0; layer < layers; ++layer) {
            const size_t slot = size_t((armed_pos + row) % capacity) * layers + layer;
            if (host_tags[slot].position != armed_pos + row || host_tags[slot].epoch != epoch + 3)
                throw std::runtime_error("armed window missing tap");
        }
        if (!herd::dflash2::arm_rows(*engine, {1, false, epoch + 4}, storage.p, tags.p,
                                     capacity, status.p, &why))
            throw std::runtime_error("eval arm: " + why);
        engine->eval(tokens + 1, 1, true);
        if (!herd::dflash2::disarm_rows(status.p, &why))
            throw std::runtime_error("eval disarm: " + why);
        check(hipMemcpy(host_tags.data(), tags.p, host_tags.size() * sizeof(host_tags[0]), hipMemcpyDeviceToHost));
        for (int layer = 0; layer < layers; ++layer) {
            const size_t slot = size_t((armed_pos + 1) % capacity) * layers + layer;
            if (host_tags[slot].position != armed_pos + 1 || host_tags[slot].epoch != epoch + 4)
                throw std::runtime_error("armed eval did not replace rejected row");
        }
        // Sequential eval is a bounded alternative when read() rearranges packs.
        constexpr int prefill_rows = 64;
        constexpr uint64_t prefill_epoch = epoch + 5;
        Device<float> prefill(prefill_rows * layers * width);
        Device<herd::dflash2::TapTag> prefill_tags(prefill_rows * layers);
        check(hipMemset(prefill_tags.p, 0, prefill_rows * layers * sizeof(herd::dflash2::TapTag)));
        std::vector<int32_t> prompt(prefill_rows);
        for (int i = 0; i < prefill_rows; ++i) prompt[i] = 100 + i;
        const int64_t start = engine->pos();
        herd::dflash2::capture_prefill_eval(*engine, prompt.data(), prefill_rows, 1,
            prefill.p, prefill_tags.p, prefill_rows, prefill_epoch, status.p);
        if (engine->pos() != start + prefill_rows) throw std::runtime_error("prefill position");
        std::vector<float> captured(prefill_rows * layers * width);
        std::vector<herd::dflash2::TapTag> captured_tags(prefill_rows * layers);
        check(hipMemcpy(captured.data(), prefill.p, captured.size() * sizeof(float), hipMemcpyDeviceToHost));
        check(hipMemcpy(captured_tags.data(), prefill_tags.p, captured_tags.size() * sizeof(captured_tags[0]), hipMemcpyDeviceToHost));
        for (int row = 0; row < prefill_rows; ++row) for (int layer = 0; layer < layers; ++layer) {
            const size_t slot = size_t((start + row) % prefill_rows) * layers + layer;
            if (captured_tags[slot].position != start + row || captured_tags[slot].epoch != prefill_epoch)
                throw std::runtime_error("prefill tag mismatch");
            bool differs = row == 0;
            const size_t prev = size_t((start + row - 1) % prefill_rows) * layers + layer;
            for (int i = 0; i < width; ++i) {
                float x = captured[slot * width + i];
                if (!std::isfinite(x)) throw std::runtime_error("nonfinite prefill tap");
                if (row > 0 && x != captured[prev * width + i]) differs = true;
            }
            if (!differs) throw std::runtime_error("adjacent prefill taps identical");
        }
        std::puts("window and prompt rows captured; rejected row replaced; armed calls passed");
        std::puts("64 prefill positions x 8 layers: tags and finite distinct vectors passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "DFlash2 capture harness: %s\n", e.what());
        return 1;
    }
}
