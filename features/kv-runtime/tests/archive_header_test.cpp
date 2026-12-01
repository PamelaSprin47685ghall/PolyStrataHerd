#include "herd_kv/archive_header.hpp"

#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <spawn.h>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace {
using namespace herd::kv;
using S = ArchiveHeaderStatus;
#define CHECK(expr) do { if (!(expr)) { std::cerr << __LINE__ << ": " #expr "\n"; return false; } } while (false)

constexpr std::uint32_t row_width = 5200; // 10 full-attention layers, 520 B each
constexpr std::uint64_t prefix_tokens = 3;
constexpr std::uint64_t section_bytes = row_width * prefix_tokens;
constexpr std::uint64_t total_bytes = dense_archive_header_bytes + section_bytes;
constexpr Digest checksum{{
    0x50,0x7e,0x25,0xcb,0xac,0x93,0x07,0xe5,0x40,0x7f,0xcb,0x25,0x96,0x1d,0x11,0x33,
    0x2a,0xa8,0x5a,0xb1,0x9c,0xf0,0x34,0x6a,0x01,0x17,0x25,0xc4,0xb8,0x23,0xdf,0xa6
}};
constexpr std::uint8_t pattern(std::uint64_t i) {
    return static_cast<std::uint8_t>((i * 131 + i / 7) & 255);
}

ArchiveIdentity identities(bool alternate_codec = false) {
    // Synthetic digests distinguish code layout/product policy, not artifacts.
    Digest upstream{}, model{}, tokenizer{}, geometry{}, layout{}, rope{}, routing{}, policy{}, prefix{};
    upstream[0] = 1;
    model[0] = 2;
    tokenizer[0] = 3;
    geometry[0] = 4;
    layout[0] = alternate_codec ? 13 : 5; // same width, different rotation/quantization codec
    rope[0] = 6;
    routing[0] = 7;
    policy[0] = 8;
    prefix[0] = 9;
    return {1, prefix_tokens, upstream, model, tokenizer, geometry, layout, rope, routing, policy, prefix};
}

DenseArchiveHeader fixture() {
    return {identities(), row_width, 0x1122334455667788ULL, checksum};
}

bool header_cases() {
    const auto expected = fixture();
    DenseArchiveHeaderBytes encoded{};
    CHECK(encode_dense_archive_header(expected, encoded) == S::ok);
    CHECK(encoded[0] == 'H' && encoded[6] == '1' && encoded[7] == 0);
    CHECK(encoded[8] == 1 && encoded[9] == 0 && encoded[10] == 0 && encoded[11] == 0);
    CHECK(encoded[12] == 0x88 && encoded[13] == 0x01);
    CHECK(encoded[28] == 0x50 && encoded[29] == 0x14);
    CHECK(encoded[32] == 3 && encoded[33] == 0);
    CHECK(encoded[40] == 0x88 && encoded[47] == 0x11);
    CHECK(encoded[336] == 2 && encoded[338] == 1 && encoded[344] == 0x88 && encoded[345] == 0x01);

    DenseArchiveHeader out{};
    CHECK(decode_dense_archive_header(encoded.data(), encoded.size(), total_bytes,
          expected.identity, row_width, out) == S::ok);
    CHECK(out.committed_epoch == expected.committed_epoch && out.dense_rows_checksum == checksum);
    CHECK(compatible(out.identity, expected.identity) && out.row_bytes == expected.row_bytes);
    const auto refusal = [&](const DenseArchiveHeaderBytes& bytes, S state,
                             const ArchiveIdentity& identity, std::uint32_t row = row_width,
                             std::uint64_t size = total_bytes) {
        out = expected;
        out.committed_epoch = 99;
        out.row_bytes = 17;
        CHECK(decode_dense_archive_header(bytes.data(), bytes.size(), size, identity, row, out) == state);
        CHECK(out.committed_epoch == 99 && out.row_bytes == 17 && compatible(out.identity, expected.identity));
        return true;
    };
    CHECK(refusal(encoded, S::incompatible_identity, identities(true)));
    CHECK(refusal(encoded, S::wrong_row_width, expected.identity, row_width + 2));
    CHECK(refusal(encoded, S::bounds, expected.identity, row_width, total_bytes - 1));
    CHECK(refusal(encoded, S::bounds, expected.identity, row_width, total_bytes + 1));
    CHECK(refusal(encoded, S::bounds, expected.identity, row_width, dense_archive_fixture_max_bytes + 1));

    constexpr Digest ArchiveIdentity::* fields[] = {
        &ArchiveIdentity::upstream, &ArchiveIdentity::model, &ArchiveIdentity::tokenizer,
        &ArchiveIdentity::geometry, &ArchiveIdentity::layout, &ArchiveIdentity::rope,
        &ArchiveIdentity::routing, &ArchiveIdentity::policy, &ArchiveIdentity::prefix
    };
    for (const auto field : fields) {
        auto different = expected.identity;
        (different.*field)[31] ^= 0xff;
        CHECK(refusal(encoded, S::incompatible_identity, different));
    }
    struct WireCase { std::size_t offset; S failure; };
    for (const auto& c : {WireCase{0,S::invalid}, {8,S::unsupported_version}, {10,S::unsupported_version},
                         {12,S::invalid}, {16,S::bounds}, {23,S::bounds}, {24,S::invalid},
                         {28,S::wrong_row_width}, {32,S::incompatible_identity},
                         {336,S::invalid}, {338,S::invalid}, {340,S::invalid},
                         {344,S::bounds}, {351,S::bounds}, {352,S::bounds}, {359,S::bounds}}) {
        auto bad = encoded;
        bad[c.offset] ^= 0xff;
        CHECK(refusal(bad, c.failure, expected.identity));
    }
    auto no_checksum = encoded;
    for (std::size_t i = 360; i < no_checksum.size(); ++i) no_checksum[i] = 0;
    CHECK(refusal(no_checksum, S::invalid, expected.identity));
    for (std::size_t available = 0; available < encoded.size(); ++available)
        CHECK(decode_dense_archive_header(encoded.data(), available, total_bytes,
              expected.identity, row_width, out) == S::truncated);
    CHECK(decode_dense_archive_header(nullptr, 0, 0, expected.identity, row_width, out) == S::truncated);
    auto write_bad = expected;
    auto unchanged = encoded;
    write_bad.identity.schema = 2;
    CHECK(encode_dense_archive_header(write_bad, unchanged) == S::unsupported_version && unchanged == encoded);
    write_bad = expected;
    write_bad.identity.prefix_tokens = UINT64_MAX;
    CHECK(encode_dense_archive_header(write_bad, unchanged) == S::bounds && unchanged == encoded);
    write_bad.row_bytes = 0;
    CHECK(encode_dense_archive_header(write_bad, unchanged) == S::bounds && unchanged == encoded);
    write_bad = expected;
    write_bad.row_bytes = dense_archive_fixture_max_row_bytes;
    write_bad.identity.prefix_tokens = dense_archive_fixture_max_rows;
    CHECK(encode_dense_archive_header(write_bad, unchanged) == S::bounds && unchanged == encoded);
    auto empty = expected;
    empty.identity.prefix_tokens = 0;
    empty.committed_epoch = 0;
    // Canonical nonzero identity/checksum are still required for an empty section.
    DenseArchiveHeaderBytes empty_bytes{};
    CHECK(encode_dense_archive_header(empty, empty_bytes) == S::ok);
    CHECK(decode_dense_archive_header(empty_bytes.data(), empty_bytes.size(), dense_archive_header_bytes,
          empty.identity, row_width, out) == S::ok && out.identity.prefix_tokens == 0);
    write_bad = expected;
    write_bad.identity.layout = {};
    CHECK(encode_dense_archive_header(write_bad, unchanged) == S::invalid && unchanged == encoded);
    return true;
}

bool write_fixture(const std::string& filename) {
    DenseArchiveHeaderBytes header{};
    CHECK(encode_dense_archive_header(fixture(), header) == S::ok);
    std::ofstream stream(filename, std::ios::binary | std::ios::trunc);
    CHECK(stream);
    stream.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    for (std::uint64_t i = 0; i < section_bytes; ++i) stream.put(static_cast<char>(pattern(i)));
    stream.close();
    CHECK(stream);
    return true;
}

bool read_fixture(const std::string& filename, bool wrong_codec) {
    std::ifstream stream(filename, std::ios::binary | std::ios::ate);
    CHECK(stream);
    const auto size = stream.tellg();
    CHECK(size == static_cast<std::streamoff>(total_bytes));
    stream.seekg(0, std::ios::beg);
    DenseArchiveHeaderBytes header{};
    stream.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()));
    CHECK(stream);
    auto parsed = DenseArchiveHeader{};
    parsed.committed_epoch = 99; // sentinel: no output state mutation on a miss
    const auto state = decode_dense_archive_header(
        header.data(), header.size(), static_cast<std::uint64_t>(size), identities(wrong_codec), row_width, parsed);
    if (wrong_codec) {
        CHECK(state == S::incompatible_identity && parsed.committed_epoch == 99);
        return true;
    }
    CHECK(state == S::ok && parsed.committed_epoch == fixture().committed_epoch && parsed.dense_rows_checksum == checksum);
    // Independently known complete synthetic payload, no reuse of writer's memory.
    // This equality assertion is fixture-specific, not a production checksum verifier.
    for (std::uint64_t i = 0; i < section_bytes; ++i) CHECK(stream.get() == pattern(i));
    CHECK(stream.get() == std::char_traits<char>::eof() && stream.eof() && !stream.bad());
    return true;
}

bool child(const char* program, const char* mode, const std::string& filename) {
    std::string exe(program), operation(mode), file(filename);
    char* args[] = {exe.data(), operation.data(), file.data(), nullptr};
    pid_t pid = 0;
    CHECK(posix_spawnp(&pid, exe.c_str(), nullptr, nullptr, args, environ) == 0);
    int status = 0;
    pid_t done;
    do { done = waitpid(pid, &status, 0); } while (done < 0 && errno == EINTR);
    CHECK(done == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    return true;
}

bool verify_process_boundary(const char* executable) {
    char temporary[] = "/tmp/herd-dense-header.XXXXXX";
    CHECK(mkdtemp(temporary) != nullptr);
    const auto filename = std::string(temporary) + "/fixture";
    const bool passed = child(executable, "--write", filename) && child(executable, "--read", filename) &&
                        child(executable, "--reject-codec", filename);
    const int removed_file = unlink(filename.c_str());
    const int removed_dir = rmdir(temporary);
    CHECK(passed && removed_file == 0 && removed_dir == 0);
    return true;
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 1) return header_cases() && verify_process_boundary(argv[0]) ? 0 : 1;
    if (argc != 3) return 2;
    const std::string_view mode = argv[1];
    if (mode == "--write") return write_fixture(argv[2]) ? 0 : 1;
    if (mode == "--read" || mode == "--reject-codec") return read_fixture(argv[2], mode == "--reject-codec") ? 0 : 1;
    return 2;
}
