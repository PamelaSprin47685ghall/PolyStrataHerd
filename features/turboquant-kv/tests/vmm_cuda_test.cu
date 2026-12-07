#include "vmm_kv_plane.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}
static void check(cudaError_t status, const char* message) {
    if (status != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", message, cudaGetErrorString(status)); std::exit(1); }
}
int main() {
    check(cudaFree(nullptr), "initialize runtime");
    std::size_t gran = 0;
    require(herd::vmm::query_vmm_support(0, &gran), "VMM support");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const std::size_t rows = gran * 4 > 65536 * 4 ? gran * 4 : 65536 * 4;
    herd::vmm::VmmKvPlane plane;
    require(plane.reserve(rows, 1), "reserve");
    const auto chunk = plane.chunk_bytes();
    require(!plane.ensure_mapped(rows, rows + 1, stream), "out-of-bounds mapping rejected");
    require(plane.mapped_bytes() == 0, "rejected mapping leaves the plane unmapped");
    require(plane.ensure_mapped(0, rows, stream), "map");
    std::vector<unsigned char> data(rows, 0x57), result(rows);
    check(cudaMemcpyAsync(plane.data(), data.data(), rows, cudaMemcpyHostToDevice, stream), "write");
    check(cudaStreamSynchronize(stream), "sync write");
    require(plane.punch_hole(chunk, chunk * 2, stream) == chunk, "punch");
    require(!plane.is_range_mapped(chunk, chunk * 2), "hole");
    require(plane.ensure_mapped(chunk, chunk * 2, stream), "remap");
    check(cudaMemcpyAsync(result.data(), plane.data(), rows, cudaMemcpyDeviceToHost, stream), "read");
    check(cudaStreamSynchronize(stream), "sync read");
    for (std::size_t i = 0; i < rows; ++i)
        require(result[i] == ((i >= chunk && i < chunk * 2) ? 0 : 0x57), "survivors and zero-filled remap");
    require(plane.punch_hole(chunk, chunk * 2, stream) == chunk, "prepare unmapped chunk");
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    require(plane.punch_hole(0, chunk, stream, true) == 0, "punch denied in capture");
    require(!plane.ensure_mapped(chunk, chunk * 2, stream), "map denied in capture");
    require(!plane.ensure_mapped(0, chunk, stream), "already mapped range denied in capture");
    require(!plane.ensure_mapped(0, 0, stream), "empty range denied in capture");
    herd::vmm::VmmKvPlane other;
    require(!other.reserve(rows, 1, 0, stream), "reserve denied in capture");
    cudaGraph_t graph;
    check(cudaStreamEndCapture(stream, &graph), "end capture");
    check(cudaGraphDestroy(graph), "destroy graph");
    require(plane.is_range_mapped(0, chunk) && !plane.is_range_mapped(chunk, chunk * 2),
            "capture preserves topology");
    require(other.reserve(rows, 1, 0, stream), "reserve second plane");
    herd::vmm::VmmKvPlane::Range invalid[]{{&plane, chunk, chunk * 2}, {&other, 0, rows + 1}};
    require(!herd::vmm::VmmKvPlane::ensure_ranges(invalid, 2, stream), "reject invalid multi-plane transaction");
    require(!plane.is_range_mapped(chunk, chunk * 2) && other.mapped_bytes() == 0,
            "rejected transaction leaves both planes unchanged");
    herd::vmm::VmmKvPlane::Range ranges[]{{&plane, chunk, chunk * 2}, {&other, 0, chunk}};
    require(herd::vmm::VmmKvPlane::ensure_ranges(ranges, 2, stream), "map multi-plane transaction");
    check(cudaMemcpyAsync(result.data(), plane.data(), rows, cudaMemcpyDeviceToHost, stream), "read transaction survivors");
    check(cudaStreamSynchronize(stream), "sync transaction");
    for (std::size_t i = 0; i < rows; ++i)
        require(result[i] == ((i >= chunk && i < chunk * 2) ? 0 : 0x57), "transaction preserves live rows");
    plane.release();
    require(!plane.valid() && plane.mapped_bytes() == 0, "release");
    check(cudaStreamDestroy(stream), "destroy stream");
    std::printf("PASS: CUDA VMM granularity=%zu chunk=%zu, map/read/punch/remap/release and capture guard\n", gran, chunk);
}
