#include "marlin_index.h"
#include <json-c/json.h>
#include <openssl/evp.h>
#include <cstdio>
#include <fstream>
#include <memory>

namespace {
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;
json_object* field(json_object* j, const char* key, json_type type) {
    json_object* v = nullptr;
    return json_object_object_get_ex(j, key, &v) && json_object_get_type(v) == type ? v : nullptr;
}
std::string str(json_object* j, const char* key) {
    auto* v = field(j, key, json_type_string);
    return v ? json_object_get_string(v) : "";
}
int64_t number(json_object* j, const char* key) {
    auto* v = field(j, key, json_type_int);
    return v ? json_object_get_int64(v) : -1;
}
std::string sha256(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    auto ctx = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) return {};
    char buf[1 << 20];
    while (in.read(buf, sizeof buf) || in.gcount())
        if (EVP_DigestUpdate(ctx.get(), buf, size_t(in.gcount())) != 1) return {};
    if (!in.eof()) return {};
    unsigned char hash[EVP_MAX_MD_SIZE]; unsigned int len = 0;
    if (EVP_DigestFinal_ex(ctx.get(), hash, &len) != 1 || len != 32) return {};
    char hex[65];
    for (unsigned i = 0; i < len; ++i) std::snprintf(hex + 2*i, 3, "%02x", hash[i]);
    return hex;
}
}

bool MarlinIndex::open(const std::string& dir, const std::string& source, std::string& error) {
    Json root(json_object_from_file((dir + "/manifest.json").c_str()), json_object_put);
    auto fail = [&](const char* msg) { error = std::string("Marlin sidecar: ") + msg; return false; };
    if (!root || str(root.get(), "format") != "herd-marlin-int4-group128-v1") return fail("invalid manifest");
    auto* sources = field(root.get(), "sources", json_type_array);
    auto* entries = field(root.get(), "matrices", json_type_array);
    // The vision loader accepts one GGUF, not split model shards.
    if (!sources || json_object_array_length(sources) != 1 || !entries) return fail("expected one source GGUF and matrix inventory");
    auto* src = json_object_array_get_idx(sources, 0);
    auto source_hash = sha256(source);
    if (source_hash.empty() || source_hash != str(src, "sha256")) return fail("source SHA256 mismatch");
    payload = dir + "/weights.bin";
    auto payload_hash = sha256(payload);
    if (payload_hash.empty() || payload_hash != str(root.get(), "weights_sha256")) return fail("payload SHA256 mismatch");
    std::ifstream sizefile(payload, std::ios::binary | std::ios::ate);
    if (!sizefile) return fail("cannot open weights");
    uint64_t length = uint64_t(sizefile.tellg()), cursor = 0;
    for (size_t i = 0; i < json_object_array_length(entries); ++i) {
        auto* e = json_object_array_get_idx(entries, i);
        auto name = str(e, "name");
        int64_t k = number(e, "k"), n = number(e, "n"), kp = number(e, "padded_k"), np = number(e, "padded_n");
        int64_t w = number(e, "packed_offset"), wb = number(e, "packed_bytes"), s = number(e, "scale_offset"), sb = number(e, "scale_bytes");
        if (name.empty() || k <= 0 || n <= 0 || k > 100000 || n > 100000 || kp != (k+127)/128*128 || np != (n+127)/128*128 ||
            w < 0 || uint64_t(w) != cursor || wb != kp*np/2 || s != w+wb || sb != kp/128*np*2 || uint64_t(s+sb) > length)
            return fail("invalid matrix extent");
        if (!matrices.emplace(name, MarlinEntry{int(k), int(n), int(kp), int(np), uint64_t(w), uint64_t(wb), uint64_t(s), uint64_t(sb)}).second)
            return fail("duplicate matrix");
        cursor = uint64_t(s+sb);
    }
    if (cursor != length || matrices.empty()) return fail("invalid payload length");
    json_object* retained_array = nullptr;
    if (json_object_object_get_ex(root.get(), "retained", &retained_array)) {
        if (json_object_get_type(retained_array) != json_type_array) return fail("invalid retained inventory");
        for (size_t i = 0; i < json_object_array_length(retained_array); ++i) {
            auto* item = json_object_array_get_idx(retained_array, i);
            if (json_object_get_type(item) != json_type_string) return fail("invalid retained name");
            std::string name = json_object_get_string(item);
            if (name.empty() || matrices.count(name) || !retained.insert(name).second) return fail("duplicate retained name");
        }
    }
    return true;
}
bool MarlinIndex::read(uint64_t offset, uint64_t size, std::vector<unsigned char>& output, std::string& error) const {
    std::ifstream in(payload, std::ios::binary);
    output.resize(size);
    if (!in.seekg(offset) || !in.read(reinterpret_cast<char*>(output.data()), size)) {
        error = "Marlin sidecar: short weight read"; return false;
    }
    return true;
}
