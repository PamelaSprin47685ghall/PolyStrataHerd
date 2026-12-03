#include "vmm_kv_plane.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void check_hip(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "HIP FAIL (%s): %s\n", what, hipGetErrorString(err));
        std::exit(1);
    }
}

std::size_t query_free_vram() {
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    check_hip(hipMemGetInfo(&free_b, &total_b), "hipMemGetInfo");
    return free_b;
}

std::uint8_t row_byte_pattern(std::size_t row, std::size_t col, std::uint32_t salt) {
    const std::uint32_t x = static_cast<std::uint32_t>(row * 1315423911u + col * 2654435761u + salt);
    return static_cast<std::uint8_t>((x ^ (x >> 13)) & 0xFFu);
}

void fill_host_rows(std::vector<std::uint8_t>& buf, std::size_t first_row, std::size_t count,
                    std::size_t row_bytes, std::uint32_t salt) {
    buf.resize(count * row_bytes);
    for (std::size_t r = 0; r < count; ++r) {
        for (std::size_t c = 0; c < row_bytes; ++c) {
            buf[r * row_bytes + c] = row_byte_pattern(first_row + r, c, salt);
        }
    }
}

// Verify a row range by D2D blit into a separate staging buffer (exercises the
// compute engine's page tables, not just SDMA host copies) then D2H compare.
void verify_gpu_rows(const herd::vmm::VmmKvPlane& plane, std::size_t first_row, std::size_t count,
                     std::uint32_t salt, void* d_stage, hipStream_t stream, const char* tag) {
    const std::size_t bytes = count * plane.row_bytes();
    const void* src = static_cast<const std::uint8_t*>(plane.data()) + first_row * plane.row_bytes();
    check_hip(hipMemcpyAsync(d_stage, src, bytes, hipMemcpyDeviceToDevice, stream), tag);
    std::vector<std::uint8_t> got(bytes);
    check_hip(hipMemcpyAsync(got.data(), d_stage, bytes, hipMemcpyDeviceToHost, stream), tag);
    check_hip(hipStreamSynchronize(stream), tag);

    for (std::size_t r = 0; r < count; ++r) {
        for (std::size_t c = 0; c < plane.row_bytes(); ++c) {
            const std::uint8_t want = row_byte_pattern(first_row + r, c, salt);
            if (got[r * plane.row_bytes() + c] != want) {
                std::fprintf(stderr, "FAIL (%s): mismatch at row=%zu col=%zu got=0x%02x want=0x%02x\n",
                             tag, first_row + r, c, got[r * plane.row_bytes() + c], want);
                std::exit(1);
            }
        }
    }
}

void verify_gpu_rows_zero(const herd::vmm::VmmKvPlane& plane, std::size_t first_row, std::size_t count,
                          void* d_stage, hipStream_t stream, const char* tag) {
    const std::size_t bytes = count * plane.row_bytes();
    const void* src = static_cast<const std::uint8_t*>(plane.data()) + first_row * plane.row_bytes();
    check_hip(hipMemcpyAsync(d_stage, src, bytes, hipMemcpyDeviceToDevice, stream), tag);
    std::vector<std::uint8_t> got(bytes);
    check_hip(hipMemcpyAsync(got.data(), d_stage, bytes, hipMemcpyDeviceToHost, stream), tag);
    check_hip(hipStreamSynchronize(stream), tag);
    for (std::size_t i = 0; i < bytes; ++i) {
        if (got[i] != 0) {
            std::fprintf(stderr, "FAIL (%s): expected zero at byte %zu got 0x%02x\n", tag, i, got[i]);
            std::exit(1);
        }
    }
}

void test_codec_planes(std::size_t chunk, void* stage, hipStream_t stream) {
    // Code planes and separate scale planes at the engine's two-KV-head width.
    const struct { const char* name; std::size_t strides[4]; } codecs[] = {
        {"SAW4", {256, 8, 256, 8}},
        {"Turbo4K3V", {264, 0, 200, 0}},
        {"Turbo3V", {512, 32, 200, 0}},
    };
    constexpr std::uint32_t salt = 0x7d36be21u;
    const auto close_vram = [](std::size_t a, std::size_t b) {
        return (a < b ? b - a : a - b) <= (256u << 10);
    };
    for (const auto& codec : codecs) {
        for (const std::size_t n : {16384u, 65536u, 262144u}) {
            std::size_t interior = 0, full = 0;
            for (const auto stride : codec.strides) {
                if (!stride) continue;
                const auto before = query_free_vram();
                herd::vmm::VmmKvPlane plane;
                require(plane.reserve(n, stride), "reserve codec plane");
                require(plane.ensure_mapped(0, n, stream), "map codec plane");
                std::vector<std::uint8_t> survivor, boundary;
                fill_host_rows(survivor, 0, 1, stride, salt);
                check_hip(hipMemcpyAsync(plane.data(), survivor.data(), stride,
                                         hipMemcpyHostToDevice, stream), "write survivor");
                const std::size_t first_row = 1, end_row = n - 1;
                const std::size_t first_byte = chunk;
                const std::size_t end_byte = ((end_row * stride) / chunk) * chunk;
                const std::size_t expected = end_byte > first_byte ? end_byte - first_byte : 0;
                auto* data = static_cast<std::uint8_t*>(plane.data());
                if (expected) {
                    check_hip(hipMemsetAsync(data + first_byte, 0x5a, expected, stream), "dirty hole");
                    const auto crossing = first_byte / stride;
                    fill_host_rows(boundary, crossing, 1, stride, salt);
                    check_hip(hipMemcpyAsync(data + crossing * stride, boundary.data(), stride,
                                             hipMemcpyHostToDevice, stream), "write straddling row");
                }
                check_hip(hipStreamSynchronize(stream), "retire codec writes");
                const auto before_punch = query_free_vram();
                require(plane.punch_hole(first_row, end_row, stream) == expected, "exact interior bytes");
                require(plane.mapped_bytes() == plane.reserved_bytes() - expected,
                        "only complete interior chunks became unmapped");
                require(close_vram(query_free_vram(), before_punch + expected), "physical interior bytes");
                interior += expected;
                if (expected) {
                    const auto crossing = first_byte / stride;
                    require(plane.mapped_end_row_from(0) == crossing, "byte-exact frontier");
                    require(!plane.is_range_mapped(crossing, crossing + 1), "partially mapped row not live");
                    require(plane.ensure_mapped(crossing, crossing + 1, stream), "remap straddling row");
                    std::vector<std::uint8_t> got(stride);
                    check_hip(hipMemcpyAsync(got.data(), data + crossing * stride, stride,
                                             hipMemcpyDeviceToHost, stream), "read straddling row");
                    check_hip(hipStreamSynchronize(stream), "sync remapped byte check");
                    for (std::size_t i = 0; i < stride; ++i)
                        require(got[i] == (crossing * stride + i < first_byte ? boundary[i] : 0),
                                "live side retained, newly mapped side cleared");
                }
                verify_gpu_rows(plane, 0, 1, salt, stage, stream, "codec sink survives");
                require(plane.ensure_mapped(0, n, stream), "restore whole plane");
                const auto rounded = plane.reserved_bytes();
                const auto before_full = query_free_vram();
                require(plane.punch_hole(0, n, stream) == rounded, "full punch includes dead padding");
                require(plane.mapped_bytes() == 0, "full punch leaves no live chunk");
                require(close_vram(query_free_vram(), before_full + rounded), "physical full punch bytes");
                full += rounded;
                require(plane.ensure_mapped(n - 1, n, stream), "remap terminal row");
                const auto terminal_chunks = (n * stride - 1) / chunk - ((n - 1) * stride) / chunk + 1;
                require(plane.mapped_bytes() == terminal_chunks * chunk,
                        "terminal remap restores only chunks intersecting the terminal row");
                verify_gpu_rows_zero(plane, n - 1, 1, stage, stream, "terminal row cleared");
                plane.release();
                require(close_vram(query_free_vram(), before), "codec remap must not leak");
            }
            std::printf("%s N=%zu: interior=%zu B full=%zu B\n", codec.name, n, interior, full);
        }
    }
}

}  // namespace

int main() {
    std::size_t gran_min = 0;
    require(herd::vmm::query_vmm_support(0, &gran_min), "HIP VMM must be supported on device 0");
    std::printf("INFO: VMM supported, gran_min=%zu B\n", gran_min);

    hipStream_t stream = nullptr;
    check_hip(hipStreamCreate(&stream), "hipStreamCreate");

    // Warm up ROCm runtime pools (including a 4 MiB alloc+free matching vmm_settle)
    // and allocate a small 1 MiB verification staging buffer so hipMemGetInfo deltas
    // reflect VMM physical chunks cleanly without first-alloc pool warmup noise.
    // On RX 6800 ROCm 7.17, hipMemCreate allocates physical BOs at gran_recommended (2 MiB),
    // so 65536 rows x 256 B = 16 MiB = 8 exact 2 MiB physical chunks.
    constexpr std::size_t kMaxRows = 65536;
    constexpr std::size_t kRowBytes = 256;
    constexpr std::size_t kTotalBytes = kMaxRows * kRowBytes;  // 16 MiB
    constexpr std::size_t kStageBytes = 1u << 20;              // 1 MiB
    void* d_warmup = nullptr;
    check_hip(hipMalloc(&d_warmup, std::size_t(4) << 20), "warmup 4 MiB");
    check_hip(hipFree(d_warmup), "warmup free 4 MiB");
    void* d_stage = nullptr;
    check_hip(hipMalloc(&d_stage, kStageBytes), "hipMalloc d_stage");
    check_hip(hipMemset(d_stage, 0, kStageBytes), "warmup memset");
    check_hip(hipDeviceSynchronize(), "warmup sync");

    const std::size_t free_before_reserve = query_free_vram();

    // 1. Reserve 65536 rows x 256 B = 16 MiB VA, map all 8 x 2 MiB chunks, fill GPU pattern.
    herd::vmm::VmmKvPlane plane;
    require(plane.reserve(kMaxRows, kRowBytes, 0), "reserve 16 MiB VA");
    require(plane.valid(), "plane valid after reserve");
    require(plane.reserved_bytes() == kTotalBytes, "reserved_bytes == 16 MiB");
    require(plane.mapped_bytes() == 0, "mapped_bytes == 0 after reserve");
    require(!plane.is_range_mapped(0, 1), "unmapped before ensure_mapped");
    require(plane.is_range_mapped(10, 10), "empty range trivially mapped");

    require(plane.ensure_mapped(0, kMaxRows, stream), "ensure_mapped all 65536 rows");
    require(plane.mapped_bytes() == kTotalBytes, "mapped_bytes == 16 MiB after full map");
    require(plane.is_range_mapped(0, kMaxRows), "full range mapped");

    std::vector<std::uint8_t> host_all;
    constexpr std::uint32_t kSalt1 = 0x12345678u;
    fill_host_rows(host_all, 0, kMaxRows, kRowBytes, kSalt1);
    check_hip(hipMemcpyAsync(plane.data(), host_all.data(), kTotalBytes, hipMemcpyHostToDevice, stream),
              "H2D full pattern");
    check_hip(hipStreamSynchronize(stream), "sync after full H2D");

    const std::size_t free_after_map = query_free_vram();
    const std::ptrdiff_t map_drop = static_cast<std::ptrdiff_t>(free_before_reserve) -
                                    static_cast<std::ptrdiff_t>(free_after_map);
    std::printf("INFO: full map 16 MiB: chunk_bytes=%zu free_drop=%td B\n", plane.chunk_bytes(), map_drop);
    const std::ptrdiff_t map_err =
        (map_drop >= static_cast<std::ptrdiff_t>(kTotalBytes))
            ? (map_drop - static_cast<std::ptrdiff_t>(kTotalBytes))
            : (static_cast<std::ptrdiff_t>(kTotalBytes) - map_drop);
    require(map_err <= static_cast<std::ptrdiff_t>(256u << 10),
            "hipMemGetInfo must drop by exact ~16 MiB after full map (zero BO bloat!)");

    // Verify endpoints before hole-punch.
    verify_gpu_rows(plane, 0, 64, kSalt1, d_stage, stream, "pre_punch_sink");
    verify_gpu_rows(plane, 65408, 128, kSalt1, d_stage, stream, "pre_punch_tail");

    // End-of-prefix admission must change at exactly the BO boundary, while
    // a one-row tail can require a new BO on the other side of that boundary.
    const auto boundary = 2 * plane.chunk_bytes() / kRowBytes;
    require(plane.punchable_bytes(0, boundary - 1) == plane.chunk_bytes() &&
            plane.punchable_bytes(0, boundary) == 2 * plane.chunk_bytes() &&
            plane.punchable_bytes(0, boundary + 1) == 2 * plane.chunk_bytes(),
            "punch estimate counts only wholly covered live BOs at ±1 row");
    require(plane.missing_bytes(boundary - 1, boundary + 1) == 0,
            "already resident tail has no mapping cost");

    // A published decode graph keeps the same tail VA across the recycle.
    hipGraph_t tail_graph = nullptr;
    hipGraphExec_t tail_exec = nullptr;
    const auto* tail = static_cast<const std::uint8_t*>(plane.data()) + 65408 * kRowBytes;
    check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture tail reader");
    check_hip(hipMemcpyAsync(d_stage, tail, 128 * kRowBytes, hipMemcpyDeviceToDevice, stream), "capture tail copy");
    check_hip(hipStreamEndCapture(stream, &tail_graph), "finish tail capture");
    check_hip(hipGraphInstantiateWithFlags(&tail_exec, tail_graph, 0), "instantiate tail reader");
    check_hip(hipGraphDestroy(tail_graph), "destroy tail graph");

    // 2. Punch interior hole [64, 65408) -> frees chunks 1..6 = 6 x 2 MiB = 12 MiB!
    const std::size_t free_before_punch = query_free_vram();
    const std::size_t freed = plane.punch_hole(64, 65408, stream);
    const std::size_t free_after_punch = query_free_vram();
    const std::ptrdiff_t punch_gain = static_cast<std::ptrdiff_t>(free_after_punch) -
                                      static_cast<std::ptrdiff_t>(free_before_punch);

    std::printf("INFO: punch_hole(64, 65408): freed=%zu B, hipMemGetInfo_gain=%td B, mapped_now=%zu B\n",
                freed, punch_gain, plane.mapped_bytes());

    const std::size_t expected_chunks_freed =
        (65408 * kRowBytes) / plane.chunk_bytes() -
        ((64 * kRowBytes + plane.chunk_bytes() - 1) / plane.chunk_bytes());
    const std::size_t expected_freed = expected_chunks_freed * plane.chunk_bytes();
    require(freed == expected_freed && freed == (12u << 20), "freed bytes must equal exact 12 MiB");
    require(plane.total_punched_bytes() == freed, "total_punched_bytes tracks freed");
    require(plane.mapped_bytes() == kTotalBytes - freed, "mapped_bytes reduced by exact freed");

    const std::ptrdiff_t delta_err =
        (punch_gain >= static_cast<std::ptrdiff_t>(freed))
            ? (punch_gain - static_cast<std::ptrdiff_t>(freed))
            : (static_cast<std::ptrdiff_t>(freed) - punch_gain);
    require(delta_err <= static_cast<std::ptrdiff_t>(256u << 10),
            "hipMemGetInfo free must increase by freed_bytes within 256 KiB tolerance");

    require(plane.is_range_mapped(0, 64), "sink [0, 64) must remain mapped");
    require(plane.is_range_mapped(65408, 65536), "tail [65408, 65536) must remain mapped");
    require(!plane.is_range_mapped(8192, 16384), "interior chunk 1 [8192, 16384) must be unmapped");
    require(!plane.is_range_mapped(0, 65536), "whole range must report unmapped");

    // Surviving sink and tail must remain bit-exact on GPU compute access!
    verify_gpu_rows(plane, 0, 64, kSalt1, d_stage, stream, "post_punch_sink");
    const auto tail_bytes = 128 * kRowBytes;
    check_hip(hipMemsetAsync(d_stage, 0, tail_bytes, stream), "clear graph output");
    check_hip(hipGraphLaunch(tail_exec, stream), "replay original tail reader after punch");
    std::vector<std::uint8_t> graph_tail(tail_bytes);
    check_hip(hipMemcpyAsync(graph_tail.data(), d_stage, tail_bytes, hipMemcpyDeviceToHost, stream), "read graph tail");
    check_hip(hipStreamSynchronize(stream), "retire tail graph");
    require(std::equal(graph_tail.begin(), graph_tail.end(), host_all.begin() + 65408 * kRowBytes),
            "captured reader sees unchanged tail bytes after physical reclaim");
    check_hip(hipGraphExecDestroy(tail_exec), "destroy tail executable graph");

    require(plane.punchable_bytes(64, 65408) == 0, "already punched BOs give no admission credit");
    require(plane.missing_bytes(boundary - 1, boundary + 1) == 2 * plane.chunk_bytes(),
            "tail crossing a hole boundary must budget both absent BOs");
    // Idempotent second punch returns 0.
    require(plane.punch_hole(64, 65408, stream) == 0, "second identical punch frees 0");

    // 3. copy_mapped_from across a hole-punched source.
    herd::vmm::VmmKvPlane dst;
    require(dst.reserve(kMaxRows, kRowBytes, 0), "reserve dst VA");
    // Pre-map an interior chunk in dst to verify copy_mapped_from punches it out!
    require(dst.ensure_mapped(8192, 16384, stream), "pre-map dst interior");
    require(dst.is_range_mapped(8192, 16384), "dst interior mapped before copy");

    require(dst.copy_mapped_from(plane, kMaxRows, stream), "copy_mapped_from punched src");
    check_hip(hipStreamSynchronize(stream), "sync after copy_mapped_from");
    require(dst.mapped_bytes() == plane.mapped_bytes(), "dst mapped_bytes matches src");
    require(dst.is_range_mapped(0, 64), "dst sink mapped");
    require(dst.is_range_mapped(65408, 65536), "dst tail mapped");
    require(!dst.is_range_mapped(8192, 16384), "dst interior punched to match src");
    verify_gpu_rows(dst, 0, 64, kSalt1, d_stage, stream, "copy_dst_sink");
    verify_gpu_rows(dst, 65408, 128, kSalt1, d_stage, stream, "copy_dst_tail");

    // Copy an accepted tail but not the following rejected speculative row.
    // A fresh destination gets defined zeros after the committed frontier.
    herd::vmm::VmmKvPlane accepted;
    require(accepted.reserve(kMaxRows, kRowBytes), "reserve accepted-history VA");
    require(accepted.copy_mapped_from(plane, 65409, stream), "copy one committed tail row");
    require(!accepted.is_range_mapped(8192, 16384), "copy keeps compact-history hole");
    verify_gpu_rows(accepted, 65408, 1, kSalt1, d_stage, stream, "copy_accepted_tail");
    verify_gpu_rows_zero(accepted, 65409, 1, d_stage, stream, "copy_skips_rejected_draft");
    accepted.release();

    // 4. Remap previously punched interior [8192, 8704), confirm zero-init, write & verify bit-exact.
    herd::vmm::VmmKvPlane* remap[] = {&plane, &dst};
    require(herd::vmm::VmmKvPlane::ensure_mapped(remap, 2, 8192, 8704, stream),
            "remap [8192, 8704) in both planes");
    verify_gpu_rows_zero(dst, 8192, 512, d_stage, stream, "batched destination remap is zero");
    verify_gpu_rows(dst, 0, 64, kSalt1, d_stage, stream, "batched remap preserves destination sink");
    require(plane.is_range_mapped(8192, 8704), "remapped range reports mapped");
    verify_gpu_rows_zero(plane, 8192, 512, d_stage, stream, "remapped_zero_init");

    std::vector<std::uint8_t> host_mid;
    constexpr std::uint32_t kSalt2 = 0xCAFEBABEu;
    fill_host_rows(host_mid, 8192, 512, kRowBytes, kSalt2);
    check_hip(hipMemcpyAsync(static_cast<std::uint8_t*>(plane.data()) + 8192 * kRowBytes,
                             host_mid.data(), host_mid.size(), hipMemcpyHostToDevice, stream),
              "H2D remapped mid");
    check_hip(hipStreamSynchronize(stream), "sync after remapped H2D");
    verify_gpu_rows(plane, 8192, 512, kSalt2, d_stage, stream, "remapped_mid_verify");
    verify_gpu_rows(plane, 0, 64, kSalt1, d_stage, stream, "post_remap_sink");
    verify_gpu_rows(plane, 65408, 128, kSalt1, d_stage, stream, "post_remap_tail");

    // 4b. Frontier / hole query helpers over the real chunk topology.
    const std::size_t rows_per_chunk = plane.chunk_bytes() / plane.row_bytes();
    require(rows_per_chunk * plane.row_bytes() == plane.chunk_bytes(),
            "test assumes row_bytes divides chunk_bytes");
    std::printf("INFO: rows_per_chunk=%zu chunk_bytes=%zu\n", rows_per_chunk, plane.chunk_bytes());

    // Topology after 4: chunk0 [0, R) and chunk1 [R, 2R) mapped (chunk1 remapped in 4),
    // hole over chunks 2..6, last chunk [7R, 8R) mapped.
    require(plane.mapped_end_row_from(0) == 2 * rows_per_chunk, "frontier from 0 stops at first hole");
    require(plane.mapped_end_row_from(2 * rows_per_chunk) == 2 * rows_per_chunk,
            "frontier at hole start is the hole itself");
    require(plane.mapped_end_row_from(7 * rows_per_chunk) == kMaxRows, "frontier from tail chunk reaches max_rows");
    require(plane.mapped_end_row_from(kMaxRows) == kMaxRows, "frontier at max_rows is max_rows");
    require(!plane.has_hole_before(2 * rows_per_chunk), "no hole in mapped prefix [0, 2R)");
    require(plane.has_hole_before(2 * rows_per_chunk + 1), "hole detected one row past 2R");
    require(plane.has_hole_before(kMaxRows), "whole range reports holes");
    require(!plane.has_hole_before(0), "empty prefix reports no hole");
    require(plane.is_range_mapped(rows_per_chunk, 2 * rows_per_chunk), "remapped chunk1 range mapped");

    // 4c. already_synced punch path: caller-quiesced stream, exactly one chunk freed.
    check_hip(hipStreamSynchronize(stream), "pre already_synced punch sync");
    const std::size_t free_before_p2 = query_free_vram();
    const std::size_t freed2 =
        plane.punch_hole(rows_per_chunk, 2 * rows_per_chunk, stream, /*already_synced=*/true);
    const std::ptrdiff_t gain2 = static_cast<std::ptrdiff_t>(query_free_vram()) -
                                 static_cast<std::ptrdiff_t>(free_before_p2);
    const std::ptrdiff_t gain2_err = (gain2 >= static_cast<std::ptrdiff_t>(plane.chunk_bytes()))
                                         ? (gain2 - static_cast<std::ptrdiff_t>(plane.chunk_bytes()))
                                         : (static_cast<std::ptrdiff_t>(plane.chunk_bytes()) - gain2);
    std::printf("INFO: already_synced punch freed=%zu B, hipMemGetInfo_gain=%td B\n", freed2, gain2);
    require(freed2 == plane.chunk_bytes(), "already_synced punch frees exactly one chunk");
    require(gain2_err <= static_cast<std::ptrdiff_t>(256u << 10),
            "already_synced punch returns the physical chunk to the driver");
    require(!plane.is_range_mapped(rows_per_chunk, 2 * rows_per_chunk), "punched chunk reports unmapped");
    require(plane.mapped_end_row_from(0) == rows_per_chunk, "frontier collapses to chunk0 after punch");
    require(plane.has_hole_before(2 * rows_per_chunk), "hole now covers rows past R");

    // 4d. Full-prefix punch of [0, seal_end) then remap + rewrite: byte-exact readback.
    const std::size_t freed_all = plane.punch_hole(0, kMaxRows, stream);
    require(freed_all == 2 * plane.chunk_bytes(), "full punch frees both surviving chunks");
    require(plane.mapped_bytes() == 0, "plane fully unmapped after full punch");
    require(plane.has_hole_before(kMaxRows), "fully punched plane reports holes");
    require(plane.mapped_end_row_from(0) == 0, "no mapped frontier on fully punched plane");

    require(plane.ensure_mapped(0, kMaxRows, stream), "remap whole plane after full punch");
    require(plane.is_range_mapped(0, kMaxRows), "whole plane mapped after remap");
    require(plane.mapped_bytes() == kTotalBytes, "mapped_bytes restored to 16 MiB");
    require(!plane.has_hole_before(kMaxRows), "remapped plane reports no hole");
    require(plane.mapped_end_row_from(0) == kMaxRows, "frontier reaches max_rows after remap");
    verify_gpu_rows_zero(plane, 0, 64, d_stage, stream, "full_remap_zero_head");
    verify_gpu_rows_zero(plane, kMaxRows - 64, 64, d_stage, stream, "full_remap_zero_tail");

    std::vector<std::uint8_t> host_all2;
    constexpr std::uint32_t kSalt3 = 0x0BADF00Du;
    fill_host_rows(host_all2, 0, kMaxRows, kRowBytes, kSalt3);
    check_hip(hipMemcpyAsync(plane.data(), host_all2.data(), kTotalBytes, hipMemcpyHostToDevice, stream),
              "H2D after full remap");
    check_hip(hipStreamSynchronize(stream), "sync after full remap H2D");
    verify_gpu_rows(plane, 0, 128, kSalt3, d_stage, stream, "full_remap_verify_head");
    verify_gpu_rows(plane, kMaxRows - 256, 256, kSalt3, d_stage, stream, "full_remap_verify_tail");

    // 5. Move semantics + idempotent release() + zero VRAM leak check.
    herd::vmm::VmmKvPlane moved(std::move(plane));
    require(!plane.valid() && plane.mapped_bytes() == 0, "moved-from plane is empty");
    require(moved.valid() && moved.is_range_mapped(0, kMaxRows), "moved-to plane holds full mappings");
    verify_gpu_rows(moved, 8192, 512, kSalt3, d_stage, stream, "moved_mid_verify");

    dst.release();
    moved.release();
    moved.release();  // idempotent
    require(!dst.valid() && dst.mapped_bytes() == 0, "dst released");
    require(!moved.valid() && moved.mapped_bytes() == 0, "moved released");

    check_hip(hipDeviceSynchronize(), "final sync");
    const std::size_t free_after_release = query_free_vram();
    const std::ptrdiff_t leak = static_cast<std::ptrdiff_t>(free_before_reserve) -
                                static_cast<std::ptrdiff_t>(free_after_release);
    std::printf("INFO: post-release free delta vs baseline=%td B\n", leak);
    require(leak <= static_cast<std::ptrdiff_t>(256u << 10), "release must return all physical VRAM (zero leak)");
    test_codec_planes(gran_min, d_stage, stream);

    check_hip(hipFree(d_stage), "hipFree d_stage");
    check_hip(hipStreamDestroy(stream), "hipStreamDestroy");
    std::printf("PASS: ALL VMM KV PLANE TESTS PASSED\n");
    return 0;
}
