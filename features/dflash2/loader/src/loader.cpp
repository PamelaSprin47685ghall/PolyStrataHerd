#include <dflash2/loader.hpp>
#include <strata/artifact/gguf_reader.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace herd::dflash2 {
namespace {

[[noreturn]] void refuse(const std::string& reason) {
    throw std::runtime_error("DFlash2 GGUF: " + reason);
}

void require_integer(const strata::GgufFile& file, const char* key, uint64_t expected) {
    const auto* value = file.get(key);
    if (!value || !strata::meta_is_int_type(value->type) || value->u != expected)
        refuse(std::string(key) + " must be " + std::to_string(expected));
}

struct Spec {
    const char* suffix;
    std::vector<uint64_t> shape;
    bool quantized;
};

const Spec layer_specs[] = {
    {"attn_conv_base", {2048, 2, 2}, false},
    {"attn_conv_proj.weight", {2048, 512}, true},
    {"attn_k.weight", {2048, 1024}, true},
    {"attn_k_norm.weight", {128}, false},
    {"attn_norm.weight", {2048}, false},
    {"attn_output.weight", {4096, 2048}, true},
    {"attn_q.weight", {2048, 4096}, true},
    {"attn_q_norm.weight", {128}, false},
    {"attn_v.weight", {2048, 1024}, true},
    {"ffn_conv_base", {2048, 2, 2}, false},
    {"ffn_conv_proj.weight", {2048, 512}, true},
    {"ffn_down.weight", {6144, 2048}, true},
    {"ffn_gate.weight", {2048, 6144}, true},
    {"ffn_norm.weight", {2048}, false},
    {"ffn_up.weight", {2048, 6144}, true},
};
const Spec global_specs[] = {
    {"enc.output_norm.weight", {2048}, false},
    {"fc.weight", {16384, 2048}, true},
    {"output_norm.weight", {2048}, false},
    {"selector_hidden.weight", {2048, 256}, true},
    {"selector_predecessor.weight", {256, 248320}, true},
    {"selector_successor.weight", {256, 248320}, true},
};

} // namespace

struct Loader::Impl {
    explicit Impl(const std::string& path) : file(path) {
        const auto* arch = file.get("general.architecture");
        if (!arch || arch->type != strata::MetaType::STRING || arch->s != "dflash")
            refuse("general.architecture must be dflash");
        const std::pair<const char*, uint64_t> geometry[] = {
            {"dflash.block_count", 6}, {"dflash.context_length", 262144},
            {"dflash.embedding_length", 2048}, {"dflash.feed_forward_length", 6144},
            {"dflash.attention.head_count", 32}, {"dflash.attention.head_count_kv", 8},
            {"dflash.attention.key_length", 128}, {"dflash.attention.value_length", 128},
            {"dflash.block_size", 8}, {"dflash.conv_kernel_size", 2},
            {"dflash.conv_group_size", 16}, {"dflash.selector_rank", 256},
            {"dflash.selector_top_k", 16}, {"dflash.attention.sliding_window", 2048},
        };
        for (const auto& [key, value] : geometry) require_integer(file, key, value);
        // Proposal rows use this checkpoint's mask embedding, not an arbitrary
        // target vocabulary id. Refuse a different or undeclared mask.
        require_integer(file, "tokenizer.ggml.mask_token_id", 248077);
        const auto* rope = file.get("dflash.rope.freq_base");
        const auto* eps = file.get("dflash.attention.layer_norm_rms_epsilon");
        const auto* causal = file.get("dflash.attention.causal");
        if (!rope || rope->type != strata::MetaType::F32 || rope->f != 10000000.0 ||
            !eps || eps->type != strata::MetaType::F32 || !(eps->f > 9.99e-7 && eps->f < 1.001e-6) ||
            !causal || causal->type != strata::MetaType::BOOL || causal->u != 0)
            refuse("unsupported rotary, norm or causal metadata");
        // The converter writes the config's output_multiplier and
        // input_embedding_scale as logit_scale and embedding_scale in GGUF.
        // Also reject conflicting legacy spellings if an artifact carries them.
        for (const char* key : {"dflash.logit_scale", "dflash.embedding_scale",
                                "dflash.output_multiplier", "dflash.input_embedding_scale"}) {
            if (const auto* v = file.get(key);
                v && (v->type != strata::MetaType::F32 || v->f != 1.0f))
                refuse(std::string(key) + " must be absent or 1.0");
        }
        if (const auto* v = file.get("dflash.final_logit_softcapping");
            v && (v->type != strata::MetaType::F32 || !std::isfinite(v->f) || v->f > 0.0f))
            refuse("dflash.final_logit_softcapping is not implemented");
        const auto* targets = file.get("dflash.target_layers");
        if (!targets || targets->type != strata::MetaType::ARRAY ||
            !strata::meta_is_int_type(targets->elem) || targets->count != layers.size() ||
            targets->items.size() != layers.size())
            refuse("dflash.target_layers must contain eight integer layer indices");
        const std::array<int, 8> expected{2, 7, 12, 17, 23, 28, 33, 38};
        for (size_t i = 0; i < layers.size(); ++i) {
            if (targets->items[i].u != static_cast<uint64_t>(expected[i]))
                refuse("dflash.target_layers does not match the Qwen3.6 DFlash2 checkpoint");
            layers[i] = expected[i];
        }
        // FORWARD-SEMANTICS.md section 3: the local attention kernel applies the sliding window to
        // both directions on every layer, so the checkpoint must declare every layer as sliding
        // attention. A full-attention layer needs its own mask and cannot be served by that kernel.
        const auto* pattern = file.get("dflash.attention.sliding_window_pattern");
        if (!pattern || pattern->type != strata::MetaType::ARRAY ||
            pattern->elem != strata::MetaType::BOOL || pattern->count != 6 || pattern->items.size() != 6)
            refuse("dflash.attention.sliding_window_pattern must list six booleans");
        for (uint64_t i = 0; i < 6; ++i)
            if (!pattern->items[i].u)
                refuse("dflash.attention.sliding_window_pattern marks a layer that is not sliding attention");
        // The rotary kernel rotates all `attention.key_length` dimensions. `rope.dimension_count`
        // declares that width directly; `rope.dimension_sections` declares it as an mrope split,
        // whose sum is half the rotated width. A partial rotation is refused either way.
        if (const auto* n_rot = file.get("dflash.rope.dimension_count");
            n_rot && (!strata::meta_is_int_type(n_rot->type) || n_rot->u != 128))
            refuse("dflash.rope.dimension_count must be absent or 128 (attention.key_length)");
        if (const auto* sections = file.get("dflash.rope.dimension_sections")) {
            if (sections->type != strata::MetaType::ARRAY || !strata::meta_is_int_type(sections->elem) ||
                sections->count != 4 || sections->items.size() != 4)
                refuse("dflash.rope.dimension_sections must be four integers");
            uint64_t sum = 0;
            for (uint64_t i = 0; i < 4; ++i) sum += sections->items[i].u;
            if (sum != 64)
                refuse("dflash.rope.dimension_sections must sum to half of attention.key_length");
            if (sections->items[1].u || sections->items[2].u || sections->items[3].u)
                refuse("dflash.rope.dimension_sections declares a multimodal rope split");
        }
        for (const auto& spec : global_specs) add(spec.suffix, spec);
        for (int layer = 0; layer < 6; ++layer)
            for (const auto& spec : layer_specs)
                add("blk." + std::to_string(layer) + "." + spec.suffix, spec);
        std::sort(extents.begin(), extents.end());
        for (size_t i = 1; i < extents.size(); ++i)
            if (extents[i].first < extents[i - 1].second)
                refuse("tensor payloads overlap");
    }

    void add(const std::string& name, const Spec& spec) {
        const auto* t = file.find(name);
        if (!t) refuse("missing tensor " + name);
        if (t->shape != spec.shape) refuse("unexpected shape for " + name);
        if (spec.quantized ? (t->type != 12 && t->type != 14) : t->type != 0)
            refuse("unsupported tensor type for " + name);
        const uint64_t bytes = strata::tensor_payload_bytes(*t);
        const uint64_t payload = file.file_size() - file.data_start();
        if (!bytes || t->offset > payload || bytes > payload - t->offset)
            refuse("invalid or truncated payload for " + name);
        extents.emplace_back(t->offset, t->offset + bytes);
        views.emplace(name, TensorView{name, file.tensor_data(*t), bytes, t->type, t->shape});
    }

    strata::GgufFile file;
    std::array<int, 8> layers{};
    std::map<std::string, TensorView> views;
    std::vector<std::pair<uint64_t, uint64_t>> extents;
};

Loader::Loader(const std::string& path) : impl_(std::make_unique<Impl>(path)) {}
Loader::~Loader() = default;
Loader::Loader(Loader&&) noexcept = default;
Loader& Loader::operator=(Loader&&) noexcept = default;

const TensorView& Loader::tensor(const std::string& name) const {
    if (!impl_) throw std::logic_error("DFlash2 loader was moved from");
    const auto it = impl_->views.find(name);
    if (it == impl_->views.end()) throw std::out_of_range("DFlash2 tensor not found: " + name);
    return it->second;
}

const std::array<int, 8>& Loader::target_layers() const {
    if (!impl_) throw std::logic_error("DFlash2 loader was moved from");
    return impl_->layers;
}

} // namespace herd::dflash2
