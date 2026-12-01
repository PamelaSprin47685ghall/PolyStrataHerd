#pragma once

#include "herd_kv/contract.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace herd::kv {

// DenseRows-only wire-header fixture for P1 research. It is not an upstream
// Saved payload, an authenticated archive, or an instruction to load rows.
// A successful parse validates metadata and boundaries only. Inspect and
// authenticate the payload and identity provenance before any real mutation.
struct DenseArchiveHeader {
    ArchiveIdentity identity;
    std::uint32_t row_bytes;
    std::uint64_t committed_epoch;
    Digest dense_rows_checksum;
};

enum class ArchiveHeaderStatus {
    ok, truncated, invalid, unsupported_version, incompatible_identity, wrong_row_width, bounds
};

inline constexpr std::size_t dense_archive_header_bytes = 392;
inline constexpr std::uint64_t dense_archive_fixture_max_bytes = std::uint64_t{64} << 20;
inline constexpr std::uint32_t dense_archive_fixture_max_row_bytes = std::uint32_t{64} << 10;
inline constexpr std::uint64_t dense_archive_fixture_max_rows = std::uint64_t{512} << 10;
using DenseArchiveHeaderBytes = std::array<std::uint8_t, dense_archive_header_bytes>;

namespace archive_detail {
inline constexpr std::array<std::uint8_t, 8> magic{{'H', 'E', 'R', 'D', 'K', 'V', '1', 0}};
inline constexpr std::uint16_t major = 1;
inline constexpr std::uint16_t minor = 0;
inline constexpr std::uint16_t dense_rows_tag = 2;
inline constexpr std::uint16_t required_flag = 1;
inline constexpr Digest ArchiveIdentity::* digests[] = {
    &ArchiveIdentity::upstream, &ArchiveIdentity::model, &ArchiveIdentity::tokenizer,
    &ArchiveIdentity::geometry, &ArchiveIdentity::layout, &ArchiveIdentity::rope,
    &ArchiveIdentity::routing, &ArchiveIdentity::policy, &ArchiveIdentity::prefix
};
// Fixed fields before identities (48) + digests + one section entry (56).
static_assert(48 + (sizeof(digests) / sizeof(digests[0])) * Digest{}.size() + 56 ==
              dense_archive_header_bytes);

template<class UInt>
void write_le(std::uint8_t* bytes, std::size_t& at, UInt n) noexcept {
    static_assert(std::numeric_limits<UInt>::is_integer && !std::numeric_limits<UInt>::is_signed);
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        bytes[at++] = static_cast<std::uint8_t>(n & 0xff);
        n = static_cast<UInt>(n >> 8);
    }
}

template<class UInt>
UInt read_le(const std::uint8_t* bytes, std::size_t& at) noexcept {
    static_assert(std::numeric_limits<UInt>::is_integer && !std::numeric_limits<UInt>::is_signed);
    UInt n = 0;
    for (std::size_t i = 0; i < sizeof(UInt); ++i)
        n = static_cast<UInt>(n | (static_cast<UInt>(bytes[at++]) << (8 * i)));
    return n;
}

template<std::size_t N>
void write_array(std::uint8_t* bytes, std::size_t& at, const std::array<std::uint8_t, N>& input) noexcept {
    for (const auto byte : input) bytes[at++] = byte;
}

template<std::size_t N>
void read_array(const std::uint8_t* bytes, std::size_t& at, std::array<std::uint8_t, N>& out) noexcept {
    for (auto& byte : out) byte = bytes[at++];
}

inline bool nonzero(const Digest& digest) noexcept {
    for (const auto byte : digest) if (byte != 0) return true;
    return false;
}

inline bool measure(std::uint64_t rows, std::uint32_t row_bytes, std::uint64_t& payload,
                    std::uint64_t& total) noexcept {
    return row_bytes != 0 && row_bytes <= dense_archive_fixture_max_row_bytes &&
           rows <= dense_archive_fixture_max_rows &&
           checked_mul(rows, static_cast<std::uint64_t>(row_bytes), payload) &&
           checked_add(payload, static_cast<std::uint64_t>(dense_archive_header_bytes), total) &&
           total <= dense_archive_fixture_max_bytes;
}
} // namespace archive_detail

// Encodes a fixed 392-byte V1.0 header, independent of sizeof(C++ struct) and host
// endianness. Transactional output. Checksum is supplied by the caller; this
// routine neither computes it nor examines the payload.
inline ArchiveHeaderStatus encode_dense_archive_header(const DenseArchiveHeader& h,
                                                       DenseArchiveHeaderBytes& out) noexcept {
    using namespace archive_detail;
    if (h.identity.schema != major) return ArchiveHeaderStatus::unsupported_version;
    if (!compatible(h.identity, h.identity) || !nonzero(h.dense_rows_checksum))
        return ArchiveHeaderStatus::invalid;
    std::uint64_t payload, total;
    if (!measure(h.identity.prefix_tokens, h.row_bytes, payload, total)) return ArchiveHeaderStatus::bounds;
    DenseArchiveHeaderBytes encoded{};
    auto* bytes = encoded.data();
    std::size_t at = 0;
    write_array(bytes, at, magic);
    write_le(bytes, at, major);
    write_le(bytes, at, minor);
    write_le(bytes, at, static_cast<std::uint32_t>(dense_archive_header_bytes));
    write_le(bytes, at, total);
    write_le(bytes, at, std::uint32_t{1}); // section count, fixed for this fixture
    write_le(bytes, at, h.row_bytes);
    write_le(bytes, at, h.identity.prefix_tokens);
    write_le(bytes, at, h.committed_epoch);
    for (const auto field : digests) write_array(bytes, at, h.identity.*field);

    write_le(bytes, at, dense_rows_tag);
    write_le(bytes, at, required_flag);
    write_le(bytes, at, std::uint32_t{0});
    write_le(bytes, at, static_cast<std::uint64_t>(dense_archive_header_bytes));
    write_le(bytes, at, payload);
    write_array(bytes, at, h.dense_rows_checksum);
    if (at != encoded.size()) return ArchiveHeaderStatus::invalid;
    out = encoded;
    return ArchiveHeaderStatus::ok;
}

// 'available' is the number of readable header bytes; actual_total_len must
// come independently from the bounded stream/file. No payload is read. A
// different layout/identity, even with equal row width, does not touch out.
inline ArchiveHeaderStatus decode_dense_archive_header(
    const std::uint8_t* bytes, std::size_t available, std::uint64_t actual_total_len,
    const ArchiveIdentity& expected, std::uint32_t expected_row_bytes,
    DenseArchiveHeader& out) noexcept {
    using namespace archive_detail;
    if (!bytes || available < dense_archive_header_bytes || actual_total_len < dense_archive_header_bytes)
        return ArchiveHeaderStatus::truncated;
    if (actual_total_len > dense_archive_fixture_max_bytes) return ArchiveHeaderStatus::bounds;
    std::size_t at = 0;
    std::array<std::uint8_t, 8> signature{};
    read_array(bytes, at, signature);
    if (signature != magic) return ArchiveHeaderStatus::invalid;
    const auto found_major = read_le<std::uint16_t>(bytes, at);
    const auto found_minor = read_le<std::uint16_t>(bytes, at);
    if (found_major != major || found_minor != minor) return ArchiveHeaderStatus::unsupported_version;
    const auto header_len = read_le<std::uint32_t>(bytes, at);
    const auto total = read_le<std::uint64_t>(bytes, at);
    const auto section_count = read_le<std::uint32_t>(bytes, at);
    if (header_len != dense_archive_header_bytes || section_count != 1) return ArchiveHeaderStatus::invalid;
    if (total != actual_total_len) return ArchiveHeaderStatus::bounds;

    DenseArchiveHeader candidate{};
    candidate.row_bytes = read_le<std::uint32_t>(bytes, at);
    candidate.identity.schema = found_major;
    candidate.identity.prefix_tokens = read_le<std::uint64_t>(bytes, at);
    candidate.committed_epoch = read_le<std::uint64_t>(bytes, at);
    for (const auto field : digests) read_array(bytes, at, candidate.identity.*field);
    if (!compatible(candidate.identity, expected)) return ArchiveHeaderStatus::incompatible_identity;
    if (candidate.row_bytes != expected_row_bytes) return ArchiveHeaderStatus::wrong_row_width;

    std::uint64_t expected_payload, measured_total;
    if (!measure(candidate.identity.prefix_tokens, candidate.row_bytes, expected_payload, measured_total) ||
        total != measured_total)
        return ArchiveHeaderStatus::bounds;

    const auto type = read_le<std::uint16_t>(bytes, at);
    const auto flags = read_le<std::uint16_t>(bytes, at);
    const auto reserved = read_le<std::uint32_t>(bytes, at);
    if (type != dense_rows_tag || flags != required_flag || reserved != 0) return ArchiveHeaderStatus::invalid;
    const auto offset = read_le<std::uint64_t>(bytes, at);
    const auto length = read_le<std::uint64_t>(bytes, at);
    if (offset != dense_archive_header_bytes || length != expected_payload)
        return ArchiveHeaderStatus::bounds;
    read_array(bytes, at, candidate.dense_rows_checksum);
    if (at != dense_archive_header_bytes || !nonzero(candidate.dense_rows_checksum))
        return ArchiveHeaderStatus::invalid;
    out = candidate;
    return ArchiveHeaderStatus::ok;
}

} // namespace herd::kv
