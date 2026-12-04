// Offline DSpark GGUF converter. Link against the pinned ggml-base library.
// Usage: quantize_q4km_gguf INPUT.gguf OUTPUT.gguf
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace {
struct Mapping {
    int fd = -1;
    size_t size = 0;
    const uint8_t* data = nullptr;
    explicit Mapping(const char* path) {
        fd = open(path, O_RDONLY);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) || st.st_size <= 0) throw std::runtime_error("cannot open input");
        size = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("cannot map input");
        data = static_cast<const uint8_t*>(p);
    }
    ~Mapping() { if (data) munmap(const_cast<uint8_t*>(data), size); if (fd >= 0) close(fd); }
};
void write_all(FILE* f, const void* p, size_t n) {
    if (fwrite(p, 1, n, f) != n) throw std::runtime_error("output write failed");
}
void zeros(FILE* f, size_t n) {
    const uint8_t z[4096]{};
    while (n) { const size_t k = std::min(n, sizeof(z)); write_all(f, z, k); n -= k; }
}
bool special(const std::string& n) {
    return n == "dspark_fuse.weight";
}
bool markov_q4 = false;
ggml_type choose(const ggml_tensor* t) {
    const std::string n = t->name;
    if (ggml_n_dims(t) != 2 || special(n) || n.find("norm") != std::string::npos || t->ne[0] % 256) return t->type;
    // Preserve precision for vocabulary, output and value projections.
    if (n == "markov_w1.weight" && markov_q4) return GGML_TYPE_Q4_K;
    if (n == "markov_w1.weight" || n == "dspark_hidden_out.weight" ||
        n.find("attn_v.weight") != std::string::npos)
        return GGML_TYPE_Q6_K;
    return GGML_TYPE_Q4_K;
}
void decode(ggml_type type, const uint8_t* src, float* dst, int64_t n) {
    switch (type) {
    case GGML_TYPE_F32: std::memcpy(dst, src, size_t(n) * sizeof(float)); break;
    case GGML_TYPE_F16: ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(src), dst, n); break;
    case GGML_TYPE_BF16: ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(src), dst, n); break;
    case GGML_TYPE_Q8_0: ggml_get_type_traits(type)->to_float(src, dst, n); break;
    default: throw std::runtime_error("unsupported input tensor type");
    }
    for (int64_t i = 0; i < n; ++i) if (!std::isfinite(dst[i])) throw std::runtime_error("non-finite input weight");
}
}
int main(int argc, char** argv) {
    if (argc != 3 && !(argc == 4 && std::strcmp(argv[3], "--markov-q4") == 0)) {
        std::fprintf(stderr, "usage: %s INPUT.gguf OUTPUT.gguf [--markov-q4]\n", argv[0]); return 2;
    }
    markov_q4 = argc == 4;
    try {
        Mapping input(argv[1]);
        struct stat a{}, b{};
        if (!stat(argv[1], &a) && !stat(argv[2], &b) && a.st_dev == b.st_dev && a.st_ino == b.st_ino)
            throw std::runtime_error("input and output are the same file");
        ggml_context* tensors_raw = nullptr;
        gguf_init_params params{true, &tensors_raw};
        std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(gguf_init_from_file(argv[1], params), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(tensors_raw, ggml_free);
        if (!meta || !tensors || gguf_get_version(meta.get()) != 3) throw std::runtime_error("input is not GGUF v3");
        const size_t input_base = gguf_get_data_offset(meta.get());
        struct Item { ggml_tensor* tensor; ggml_type from, to; size_t offset, bytes; };
        std::vector<Item> items;
        for (int64_t i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
            auto* t = ggml_get_tensor(tensors.get(), gguf_get_tensor_name(meta.get(), i));
            if (!t) throw std::runtime_error("missing tensor descriptor");
            const size_t off = gguf_get_tensor_offset(meta.get(), i), bytes = gguf_get_tensor_size(meta.get(), i);
            if (input_base > input.size || off > input.size - input_base || bytes > input.size - input_base - off)
                throw std::runtime_error("tensor outside input file");
            auto to = choose(t);
            if (to != t->type && t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 &&
                t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_Q8_0)
                throw std::runtime_error(std::string("unsupported source type: ") + t->name);
            items.push_back({t, t->type, to, off, bytes});
        }
        for (const auto& x : items) gguf_set_tensor_type(meta.get(), x.tensor->name, x.to);
        const size_t alignment = gguf_get_alignment(meta.get());
        std::unique_ptr<FILE, decltype(&fclose)> out(std::fopen(argv[2], "wb"), fclose);
        if (!out) throw std::runtime_error("cannot open output");
        if (!gguf_write_to_file_ptr(meta.get(), out.get(), true)) throw std::runtime_error("cannot write header");
        size_t written = 0;
        std::puts("tensor\tinput type\tinput bytes\toutput type\toutput bytes");
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& x = items[i];
            const size_t off = gguf_get_tensor_offset(meta.get(), i);
            if (off < written) throw std::runtime_error("overlapping output tensor offsets");
            zeros(out.get(), off - written);
            const uint8_t* src = input.data + input_base + x.offset;
            const size_t output_bytes = gguf_get_tensor_size(meta.get(), i);
            if (x.from == x.to) write_all(out.get(), src, x.bytes);
            else {
                const int64_t width = x.tensor->ne[0], rows = x.tensor->ne[1];
                const size_t in_row = ggml_row_size(x.from, width), out_row = ggml_row_size(x.to, width);
                std::vector<float> row(static_cast<size_t>(width));
                std::vector<uint8_t> packed(out_row);
                for (int64_t r = 0; r < rows; ++r) {
                    decode(x.from, src + r * in_row, row.data(), width);
                    if (ggml_quantize_chunk(x.to, row.data(), packed.data(), 0, 1, width, nullptr) != out_row)
                        throw std::runtime_error("quantizer returned wrong size");
                    write_all(out.get(), packed.data(), out_row);
                }
            }
            std::printf("%s\t%s\t%zu\t%s\t%zu\n", x.tensor->name, ggml_type_name(x.from), x.bytes,
                        ggml_type_name(x.to), output_bytes);
            written = off + output_bytes;
        }
        zeros(out.get(), (alignment - written % alignment) % alignment);
        if (std::fflush(out.get()) || std::ferror(out.get())) throw std::runtime_error("output flush failed");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "quantize: %s\n", e.what()); return 1; }
}
