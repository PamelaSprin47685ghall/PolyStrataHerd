#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace herd::dflash2 {

// Views refer to a read-only mapping owned by Loader. They become invalid when
// the Loader is destroyed. Shape uses GGUF order (dimension zero contiguous).
struct TensorView {
    std::string name;
    const uint8_t* data = nullptr;
    uint64_t bytes = 0;
    uint32_t type = 0;
    std::vector<uint64_t> shape;
};

class Loader {
public:
    explicit Loader(const std::string& path);
    ~Loader();
    Loader(const Loader&) = delete;
    Loader& operator=(const Loader&) = delete;
    Loader(Loader&&) noexcept;
    Loader& operator=(Loader&&) noexcept;

    const TensorView& tensor(const std::string& name) const;
    const std::array<int, 8>& target_layers() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace herd::dflash2
