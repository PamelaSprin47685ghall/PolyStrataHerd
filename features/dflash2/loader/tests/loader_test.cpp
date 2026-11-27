// Synthetic-fixture tests for herd::dflash2::Loader. No Sage model or real
// draft artifact is needed: each fixture is a complete GGUF v3 file.
#include "../include/dflash2/loader.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using Bytes = std::vector<uint8_t>;

void put_u32(Bytes& b, uint32_t v) { b.insert(b.end(), reinterpret_cast<uint8_t*>(&v), reinterpret_cast<uint8_t*>(&v) + 4); }
void put_u64(Bytes& b, uint64_t v) { b.insert(b.end(), reinterpret_cast<uint8_t*>(&v), reinterpret_cast<uint8_t*>(&v) + 8); }
void put_f32(Bytes& b, float v) { b.insert(b.end(), reinterpret_cast<uint8_t*>(&v), reinterpret_cast<uint8_t*>(&v) + 4); }
void put_str(Bytes& b, const std::string& s) { put_u64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }

enum : uint32_t { U32 = 4, I32 = 5, F32 = 6, BOOL = 7, STRING = 8, ARRAY = 9 };

void key(Bytes& b, const char* k, uint32_t type) { put_str(b, k); put_u32(b, type); }
void meta_u32(Bytes& b, const char* k, uint32_t v) { key(b, k, U32); put_u32(b, v); }
void meta_i32(Bytes& b, const char* k, int32_t v) { key(b, k, I32); put_u32(b, static_cast<uint32_t>(v)); }
void meta_f32(Bytes& b, const char* k, float v) { key(b, k, F32); put_f32(b, v); }
void meta_bool(Bytes& b, const char* k, bool v) { key(b, k, BOOL); b.push_back(v ? 1 : 0); }
void meta_str(Bytes& b, const char* k, const char* v) { key(b, k, STRING); put_str(b, v); }
void meta_u32_array(Bytes& b, const char* k, const std::vector<uint32_t>& v) {
    key(b, k, ARRAY); put_u32(b, U32); put_u64(b, v.size());
    for (uint32_t x : v) put_u32(b, x);
}
void meta_bool_array(Bytes& b, const char* k, const std::vector<bool>& v) {
    key(b, k, ARRAY); put_u32(b, BOOL); put_u64(b, v.size());
    for (bool x : v) b.push_back(x ? 1 : 0);
}
void meta_int_array(Bytes& b, const char* k, const std::vector<uint32_t>& v) { meta_u32_array(b, k, v); }

uint64_t block_bytes(uint32_t type, uint64_t elements) {
    switch (type) {
    case 0: return elements * 4;          // F32
    case 12: return elements / 256 * 144; // Q4_K
    case 14: return elements / 256 * 210; // Q6_K
    default: return 0;
    }
}

struct Tensor {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type;
};

std::vector<Tensor> schema() {
    std::vector<Tensor> t;
    for (int il = 0; il < 6; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t vtype = (il == 2 || il == 5) ? 14u : 12u;
        const uint32_t dtype = vtype;
        t.push_back({p + "attn_conv_base", {2048, 2, 2}, 0});
        t.push_back({p + "attn_conv_proj.weight", {2048, 512}, 12});
        t.push_back({p + "attn_k.weight", {2048, 1024}, 12});
        t.push_back({p + "attn_k_norm.weight", {128}, 0});
        t.push_back({p + "attn_norm.weight", {2048}, 0});
        t.push_back({p + "attn_output.weight", {4096, 2048}, 12});
        t.push_back({p + "attn_q.weight", {2048, 4096}, 12});
        t.push_back({p + "attn_q_norm.weight", {128}, 0});
        t.push_back({p + "attn_v.weight", {2048, 1024}, vtype});
        t.push_back({p + "ffn_conv_base", {2048, 2, 2}, 0});
        t.push_back({p + "ffn_conv_proj.weight", {2048, 512}, 12});
        t.push_back({p + "ffn_down.weight", {6144, 2048}, dtype});
        t.push_back({p + "ffn_gate.weight", {2048, 6144}, 12});
        t.push_back({p + "ffn_norm.weight", {2048}, 0});
        t.push_back({p + "ffn_up.weight", {2048, 6144}, 12});
    }
    t.push_back({"enc.output_norm.weight", {2048}, 0});
    t.push_back({"fc.weight", {16384, 2048}, 12});
    t.push_back({"output_norm.weight", {2048}, 0});
    t.push_back({"selector_hidden.weight", {2048, 256}, 12});
    t.push_back({"selector_predecessor.weight", {256, 248320}, 12});
    t.push_back({"selector_successor.weight", {256, 248320}, 12});
    return t;
}

// A complete fixture; `tweak` may damage one field after building the schema.
struct Tweak {
    enum Kind { None, WrongArch, WrongShape, WrongType, MissingMetadata, MissingTensor, ShortPayload, BadMagic, ShortHeader, DuplicateTensor } kind = None;
    int tensor_index = -1;
    std::string key_name;
    // Metadata the fixture declares; a test overrides one of them to contradict a kernel.
    std::vector<uint32_t> rope_sections{64, 0, 0, 0};
    std::vector<bool> sliding_pattern{true, true, true, true, true, true};
    uint32_t mask_token = 248077;
    std::string float_key;
    float float_value = 1.0f;
};

std::string write_fixture(const std::filesystem::path& dir, const std::string& name,
                          const Tweak& tweak = {}, const std::vector<Tensor>& override_schema = {}) {
    const std::vector<Tensor> tensors = override_schema.empty() ? schema() : override_schema;
    Bytes metadata;
    meta_str(metadata, "general.architecture", tweak.kind == Tweak::WrongArch ? "qwen35moe" : "dflash");
    uint32_t n_meta = 22;
    meta_u32(metadata, "tokenizer.ggml.mask_token_id", tweak.mask_token);
    if (!tweak.float_key.empty()) {
        meta_f32(metadata, tweak.float_key.c_str(), tweak.float_value);
        ++n_meta;
    }
    meta_u32(metadata, "dflash.block_count", 6);
    meta_u32(metadata, "dflash.context_length", 262144);
    meta_u32(metadata, "dflash.embedding_length", 2048);
    meta_u32(metadata, "dflash.feed_forward_length", 6144);
    meta_u32(metadata, "dflash.attention.head_count", 32);
    meta_u32(metadata, "dflash.attention.head_count_kv", 8);
    meta_bool(metadata, "dflash.attention.causal", false);
    meta_f32(metadata, "dflash.rope.freq_base", 10000000.0f);
    meta_f32(metadata, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    meta_u32(metadata, "dflash.attention.key_length", 128);
    meta_u32(metadata, "dflash.attention.value_length", 128);
    meta_u32(metadata, "dflash.block_size", 8);
    meta_u32(metadata, "dflash.conv_kernel_size", 2);
    meta_u32(metadata, "dflash.conv_group_size", 16);
    meta_u32(metadata, "dflash.selector_rank", 256);
    meta_u32(metadata, "dflash.selector_top_k", 16);
    meta_u32_array(metadata, "dflash.target_layers", {2, 7, 12, 17, 23, 28, 33, 38});
    meta_u32(metadata, "dflash.attention.sliding_window", 2048);
    meta_bool_array(metadata, "dflash.attention.sliding_window_pattern", tweak.sliding_pattern);
    meta_int_array(metadata, "dflash.rope.dimension_sections", tweak.rope_sections);

    // Remove one chosen metadata key from the serialized byte stream by rebuilding.
    if (tweak.kind == Tweak::MissingMetadata) {
        Bytes clean;
        meta_str(clean, "general.architecture", "dflash");
        if (tweak.key_name != "tokenizer.ggml.mask_token_id")
            meta_u32(clean, "tokenizer.ggml.mask_token_id", tweak.mask_token);
        const char* keys[] = {
            "dflash.block_count", "dflash.context_length", "dflash.embedding_length", "dflash.feed_forward_length",
            "dflash.attention.head_count", "dflash.attention.head_count_kv", "dflash.attention.causal",
            "dflash.rope.freq_base", "dflash.attention.layer_norm_rms_epsilon", "dflash.attention.key_length",
            "dflash.attention.value_length", "dflash.block_size", "dflash.conv_kernel_size",
            "dflash.conv_group_size", "dflash.selector_rank", "dflash.selector_top_k", "dflash.target_layers",
            "dflash.attention.sliding_window", "dflash.attention.sliding_window_pattern",
            "dflash.rope.dimension_sections"};
        const struct { const char* name; uint32_t value; } integers[] = {
            {"dflash.block_count", 6}, {"dflash.context_length", 262144},
            {"dflash.embedding_length", 2048}, {"dflash.feed_forward_length", 6144},
            {"dflash.attention.head_count", 32}, {"dflash.attention.head_count_kv", 8},
            {"dflash.attention.key_length", 128}, {"dflash.attention.value_length", 128},
            {"dflash.block_size", 8}, {"dflash.conv_kernel_size", 2},
            {"dflash.conv_group_size", 16}, {"dflash.selector_rank", 256},
            {"dflash.selector_top_k", 16}, {"dflash.attention.sliding_window", 2048}};
        uint64_t rebuilt = 0;
        for (const char* k : keys) {
            if (tweak.key_name == k) continue;
            Bytes one;
            if (!std::strcmp(k, "dflash.attention.causal")) meta_bool(one, k, false);
            else if (!std::strcmp(k, "dflash.rope.freq_base")) meta_f32(one, k, 10000000.0f);
            else if (!std::strcmp(k, "dflash.attention.layer_norm_rms_epsilon")) meta_f32(one, k, 1e-6f);
            else if (!std::strcmp(k, "dflash.target_layers")) meta_u32_array(one, k, {2,7,12,17,23,28,33,38});
            else if (!std::strcmp(k, "dflash.attention.sliding_window_pattern"))
                meta_bool_array(one, k, {true, true, true, true, true, true});
            else if (!std::strcmp(k, "dflash.rope.dimension_sections")) meta_int_array(one, k, {64, 0, 0, 0});
            else {
                uint32_t val = 0;
                for (const auto& kv : integers)
                    if (!std::strcmp(k, kv.name)) val = kv.value;
                meta_u32(one, k, val);
            }
            clean.insert(clean.end(), one.begin(), one.end());
            ++rebuilt;
        }
        metadata = std::move(clean);
        n_meta = static_cast<uint32_t>(rebuilt + 1 +
            (tweak.key_name != "tokenizer.ggml.mask_token_id"));
    }

    // Build the tensor directory with offsets into the payload.
    Bytes directory;
    uint64_t offset = 0;
    std::vector<uint64_t> payload_sizes;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (tweak.kind == Tweak::MissingTensor && static_cast<int>(i) == tweak.tensor_index) continue;
        Tensor t = tensors[i];
        if (tweak.kind == Tweak::WrongShape && static_cast<int>(i) == tweak.tensor_index) t.shape[0] += 256;
        if (tweak.kind == Tweak::WrongType && static_cast<int>(i) == tweak.tensor_index) t.type = 0;
        put_str(directory, t.name);
        put_u32(directory, static_cast<uint32_t>(t.shape.size()));
        for (uint64_t d : t.shape) put_u64(directory, d);
        put_u32(directory, t.type);
        put_u64(directory, offset);
        uint64_t elements = 1;
        for (uint64_t d : t.shape) elements *= d;
        const uint64_t bytes = block_bytes(t.type, elements);
        payload_sizes.push_back(bytes);
        offset += bytes;
    }
    if (tweak.kind == Tweak::DuplicateTensor) {
        // A duplicate no longer fits the original count; this helper only reports it.
        throw std::logic_error("duplicate fixture must be built separately");
    }

    uint64_t data_start = 24 + metadata.size() + directory.size();
    data_start = (data_start + 31) / 32 * 32;
    uint64_t payload_total = 0;
    for (uint64_t n : payload_sizes) payload_total += n;
    if (tweak.kind == Tweak::ShortPayload) payload_total -= 1;

    Bytes out;
    put_u32(out, tweak.kind == Tweak::BadMagic ? 0xdeadbeefu : 0x46554747u);
    put_u32(out, 3);
    put_u64(out, tweak.kind == Tweak::MissingTensor ? tensors.size() - 1 : tensors.size());
    put_u64(out, n_meta);
    out.insert(out.end(), metadata.begin(), metadata.end());
    out.insert(out.end(), directory.begin(), directory.end());
    out.resize(data_start, 0);
    const std::string path = (dir / name).string();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (tweak.kind == Tweak::ShortHeader) out.resize(10);
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (tweak.kind != Tweak::ShortHeader && payload_total) {
        uint64_t at = 0;
        for (size_t i = 0; i < payload_sizes.size(); ++i) {
            if (at < payload_total) {
                f.seekp(static_cast<std::streamoff>(data_start + at));
                f.put(static_cast<char>(i + 1));
            }
            at += payload_sizes[i];
            if (at <= payload_total && payload_sizes[i]) {
                f.seekp(static_cast<std::streamoff>(data_start + at - 1));
                f.put(static_cast<char>(i + 1));
            }
        }
        f.seekp(static_cast<std::streamoff>(data_start + payload_total - 1));
        f.put(1);
    }
    if (!f) throw std::runtime_error("cannot write fixture " + path);
    return path;
}

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("FAIL: ") + what);
}

template <class F>
void require_throws(F&& f, const char* what) {
    try {
        f();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(std::string("FAIL: accepted ") + what);
}

void valid_fixture(const std::filesystem::path& dir) {
    const std::string path = write_fixture(dir, "valid.gguf");
    herd::dflash2::Loader loader(path);
    const std::array<int, 8> expected = {2, 7, 12, 17, 23, 28, 33, 38};
    require(loader.target_layers() == expected, "target layer list");
    const auto& fc = loader.tensor("fc.weight");
    require(fc.type == 12 && fc.shape == std::vector<uint64_t>({16384, 2048}),
            "fc.weight metadata");
    require(fc.bytes == block_bytes(12, 16384ull * 2048ull), "fc.weight byte count");
    require(fc.data != nullptr && fc.data[0] != 0 && fc.data[fc.bytes - 1] != 0,
            "mapped payload is readable");
    const auto& v = loader.tensor("blk.2.attn_v.weight");
    require(v.type == 14 && v.bytes == block_bytes(14, 2048ull * 1024ull), "Q6_K attn_v");
    const auto& k = loader.tensor("blk.0.attn_k.weight");
    require(k.type == 12 && k.bytes == block_bytes(12, 2048ull * 1024ull), "Q4_K attn_k");
    // A lifetime check: the view remains valid while the Loader lives.
    const auto& again = loader.tensor("fc.weight");
    require(again.data == fc.data && again.bytes == fc.bytes, "stable tensor view");
    // Moving the owner must preserve the mapping and its views.
    herd::dflash2::Loader moved(std::move(loader));
    require(moved.target_layers() == expected, "target layer list after move");
    require(moved.tensor("fc.weight").data == fc.data, "mapped payload survives move");
    require_throws([&] { std::ignore = loader.tensor("fc.weight"); }, "access through moved-from loader");
    require_throws([&] { std::ignore = loader.target_layers(); }, "layers through moved-from loader");
}

void invalid_fixtures(const std::filesystem::path& dir) {
    require_throws([&] { herd::dflash2::Loader(write_fixture(dir, "bad-magic.gguf", {Tweak::BadMagic})); }, "bad magic");
    require_throws([&] { herd::dflash2::Loader(write_fixture(dir, "short-header.gguf", {Tweak::ShortHeader})); }, "truncated header");
    require_throws([&] { herd::dflash2::Loader(write_fixture(dir, "wrong-arch.gguf", {Tweak::WrongArch})); }, "wrong architecture");
    require_throws([&] { herd::dflash2::Loader(write_fixture(dir, "short-payload.gguf", {Tweak::ShortPayload})); }, "short payload");

    Tweak missing_meta; missing_meta.kind = Tweak::MissingMetadata; missing_meta.key_name = "dflash.block_count";
    require_throws([&] { herd::dflash2::Loader(write_fixture(dir, "missing-meta.gguf", missing_meta)); }, "missing metadata");

    Tweak missing_tensor; missing_tensor.kind = Tweak::MissingTensor; missing_tensor.tensor_index = 20;
    require_throws([&] { herd::dflash2::Loader(write_fixture(dir, "missing-tensor.gguf", missing_tensor)); }, "missing tensor");

    Tweak wrong_shape; wrong_shape.kind = Tweak::WrongShape; wrong_shape.tensor_index = 20;
    require_throws([&] { herd::dflash2::Loader(write_fixture(dir, "wrong-shape.gguf", wrong_shape)); }, "wrong shape");

    Tweak wrong_type; wrong_type.kind = Tweak::WrongType; wrong_type.tensor_index = 20;
    require_throws([&] { herd::dflash2::Loader(write_fixture(dir, "wrong-type.gguf", wrong_type)); }, "wrong tensor type");

    // A tensor that the schema requires but the file does not declare at all.
    std::vector<Tensor> without_fc = schema();
    without_fc.erase(without_fc.begin() + 91);   // fc.weight follows enc.output_norm.weight
    require_throws([&] { herd::dflash2::Loader(write_fixture(dir, "no-fc.gguf", {}, without_fc)); }, "absent required tensor");

    // FORWARD-SEMANTICS.md section 3: the local kernel windows every layer and rotates every key
    // dimension. A checkpoint that declares otherwise must be refused, not silently mis-run.
    auto expect_refusal = [&](const char* file, Tweak t, const char* needle) {
        try {
            herd::dflash2::Loader(write_fixture(dir, file, t));
        } catch (const std::exception& e) {
            if (std::strstr(e.what(), needle)) return;
            throw std::runtime_error(std::string("FAIL: ") + file + " refused with \"" + e.what() +
                                     "\", expected \"" + needle + "\"");
        }
        throw std::runtime_error(std::string("FAIL: accepted ") + file);
    };
    Tweak full_attention; full_attention.sliding_pattern = {true, false, true, true, true, true};
    expect_refusal("full-attention-layer.gguf", full_attention, "sliding_window_pattern");
    Tweak mrope; mrope.rope_sections = {32, 32, 0, 0};
    expect_refusal("mrope-sections.gguf", mrope, "multimodal");
    Tweak partial_rope; partial_rope.rope_sections = {32, 0, 0, 0};
    expect_refusal("partial-rope.gguf", partial_rope, "half of attention.key_length");
    Tweak bad_mask; bad_mask.mask_token = 1;
    expect_refusal("wrong-mask.gguf", bad_mask, "mask_token_id");
    Tweak missing_mask; missing_mask.kind = Tweak::MissingMetadata;
    missing_mask.key_name = "tokenizer.ggml.mask_token_id";
    expect_refusal("missing-mask.gguf", missing_mask, "mask_token_id");
    for (const char* name : {"dflash.logit_scale", "dflash.embedding_scale"}) {
        Tweak changed; changed.float_key = name; changed.float_value = 2.0f;
        expect_refusal("wrong-scale.gguf", changed, name);
    }
    Tweak softcap; softcap.float_key = "dflash.final_logit_softcapping"; softcap.float_value = 1.0f;
    expect_refusal("positive-softcap.gguf", softcap, "final_logit_softcapping");
    softcap.float_value = std::numeric_limits<float>::quiet_NaN();
    expect_refusal("nan-softcap.gguf", softcap, "final_logit_softcapping");
}

}  // namespace

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "herd-dflash2-loader-test";
    std::filesystem::create_directories(dir);
    valid_fixture(dir);
    invalid_fixtures(dir);
    std::puts("dflash2 loader tests passed");
    return 0;
}
