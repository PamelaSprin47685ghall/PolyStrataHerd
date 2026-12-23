// Build: see musa_x101_quant_r2_graph.py. This times only the quantization nodes.
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <cstdint>
#define GGML_COMMON_DECL_CUDA
#include <strata/quant/strata-quant-common.h>
#include "x101_quant_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
void check(musaError_t status, int line) {
    if (status != musaSuccess) {
        std::fprintf(stderr, "MUSA error at line %d: %s\n", line, musaGetErrorString(status));
        std::exit(2);
    }
}
#define CHECK(call) check((call), __LINE__)

// One record per node. Preserve CompactX's 16-byte alignment and padding.
constexpr int kMax = 4096;
constexpr int kStride = 2 * kMax + 64;
using Bytes = std::vector<unsigned char>;

void fill(float* x, int n, int index, int epoch) {
    // Distinct row amplitudes and alternating sign/position of each unique maximum.
    constexpr int edges[] = {0, 3, 4, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512, 1023, 1024, 2047};
    for (int r = 0; r < 2; ++r) {
        float* p = x + r * n;
        const float amplitude = (r ^ epoch) ? 0.0007f : 1.25f;
        for (int j = 0; j < n; ++j) p[j] = amplitude * (((j * 73 + index * 71 + epoch) % 521) - 260);
        switch (index) {
        case 0: std::fill_n(p, n, -0.0f); break;
        case 1: case 2: if (index == r + 1) std::fill_n(p, n, 0.0f); break;
        case 3:
            for (int j = 0; j < n; ++j) p[j] = (j % 252) - 125.5f;
            p[n - 1] = r ? -127.0f : 127.0f;
            break;
        case 4: p[n - 1] = r ? -INFINITY : INFINITY; break;
        case 5: p[n / 2] = NAN; break;
        case 6: std::fill_n(p, n, NAN); break;
        case 7: std::fill_n(p, n, r ? -0x1p-140f : 0x1p-140f); break;
        case 8: p[0] = r ? -0x1.fffffep127f : 0x1.fffffep127f; break;
        default:
            int offset = edges[(index - 9) % 16];
            if ((index >= 25) ^ bool(r)) offset = n - 1 - offset;
            p[offset] = (r ^ (index & 1)) ? 900.f * amplitude : -900.f * amplitude;
        }
    }
}

// Capture on one stream: every launch follows the previous node, no concurrent arms.
musaGraphExec_t capture(musaStream_t stream, const std::vector<int>& widths,
                        float* input, unsigned char* output, bool candidate) {
    musaGraph_t graph;
    musaGraphExec_t exec;
    CHECK(musaStreamBeginCapture(stream, musaStreamCaptureModeGlobal));
    for (int n : widths) {
        auto* codes = reinterpret_cast<uint32_t*>(output + 16);
        auto* scales = reinterpret_cast<float*>(output + 16 + 2 * n);
        auto* sums = reinterpret_cast<uint32_t*>(output + 32 + 2 * n);
        if (!candidate) {
            fast_quant_compact_u8_kernel<false><<<2, 256, 0, stream>>>(
                input, nullptr, 0, codes, scales, sums, n, nullptr);
        } else if (n == 2048) {
            fast_quant_r2_u32_kernel<2048><<<2, 512, 0, stream>>>(input, codes, scales, sums);
        } else {
            fast_quant_r2_u32_kernel<4096><<<2, 512, 0, stream>>>(input, codes, scales, sums);
        }
        input += 2 * kMax;
        output += kStride;
    }
    CHECK(musaStreamEndCapture(stream, &graph));
    size_t count = 0;
    CHECK(musaGraphGetNodes(graph, nullptr, &count));
    if (count != widths.size()) {
        std::fprintf(stderr, "Captured %zu of %zu quantization nodes\n", count, widths.size());
        std::exit(2);
    }
    CHECK(musaGraphInstantiate(&exec, graph, 0));
    CHECK(musaGraphDestroy(graph));
    return exec;
}

void verify(const Bytes& data, const std::vector<int>& widths, unsigned char poison) {
    for (size_t j = 0; j < widths.size(); ++j) {
        const auto* p = data.data() + kStride * j;
        const int n = widths[j];
        for (int i = 0; i < kStride; ++i) {
            const int off = i - (16 + 2 * n);
            if (i >= 16 && (off < 8 || (off >= 16 && off < 24))) continue;
            if (p[i] != poison) {
                std::fprintf(stderr, "Guard overwritten: node=%zu byte=%d\n", j, i);
                std::exit(3);
            }
        }
        for (int r = 0; r < 2; ++r) {
            uint32_t reported;
            std::memcpy(&reported, p + 32 + 2 * n + 4 * r, sizeof(reported));
            const auto* row = p + 16 + r * n;
            if (std::accumulate(row, row + n, 0u) != reported) {
                std::fprintf(stderr, "Wrong code sum: node=%zu row=%d\n", j, r);
                std::exit(3);
            }
        }
    }
}

void run(int gpu, int width, int nodes, int wide) {
    std::vector<int> widths;
    for (int i = 0; i < nodes; ++i) {
        const bool large = (i + 1) * wide / nodes != i * wide / nodes;
        widths.push_back(width ? width : (large ? 4096 : 2048));
    }
    std::vector<float> x(nodes * 2 * kMax);
    Bytes outputs[2] = {Bytes(nodes * kStride), Bytes(nodes * kStride)};
    const size_t num_bytes = x.size() * sizeof(float);
    float* input;
    unsigned char* output;
    musaStream_t stream;
    CHECK(musaStreamCreate(&stream));
    CHECK(musaMalloc(&input, num_bytes));
    CHECK(musaMalloc(&output, outputs[0].size()));
    musaGraphExec_t graphs[2];
    for (int arm : {0, 1}) graphs[arm] = capture(stream, widths, input, output, arm != 0);
    for (int epoch : {0, 1, 2}) {
        for (int j = 0; j < nodes; ++j) {
            auto* p = x.data() + j * 2 * kMax;
            if (epoch < 2) fill(p, widths[j], j, epoch);
            else for (int i = 0; i < 2 * widths[j]; ++i) p[i] = ((i * 73 + 25 + j) % 4597 - 2298) * 0.00431f;
        }
        CHECK(musaMemcpy(input, x.data(), num_bytes, musaMemcpyHostToDevice));
        for (int arm : {0, 1}) {
            auto& data = outputs[arm];
            const unsigned char poison = arm ? 0xA5 : 0x5A;
            CHECK(musaMemsetAsync(output, poison, data.size(), stream));
            CHECK(musaGraphLaunch(graphs[arm], stream));
            CHECK(musaStreamSynchronize(stream));
            CHECK(musaMemcpy(data.data(), output, data.size(), musaMemcpyDeviceToHost));
            verify(data, widths, poison);
        }
        for (int j = 0; j < nodes; ++j) {
            const int n = widths[j];
            const auto* a = outputs[0].data() + j * kStride + 16;
            const auto* b = outputs[1].data() + j * kStride + 16;
            if (std::memcmp(a, b, 2 * n + 8) || std::memcmp(a + 2 * n + 16, b + 2 * n + 16, 8)) {
                std::fprintf(stderr, "Parity failed: gpu=%d epoch=%d n=%d node=%d\n", gpu, epoch, n, j);
                std::exit(3);
            }
        }
    }
    std::printf("gpu=%d width=%d nodes=%d parity=ok epochs=3\n", gpu, width, nodes);
    musaEvent_t begin, end;
    CHECK(musaEventCreate(&begin));
    CHECK(musaEventCreate(&end));
    constexpr int repeats = 50;
    double us[2] = {};
    for (int round : {0, 1}) {
        for (int arm : {0, 1, 1, 0}) {
            CHECK(musaEventRecord(begin, stream));
            for (int i = 0; i < repeats; ++i) CHECK(musaGraphLaunch(graphs[arm], stream));
            CHECK(musaEventRecord(end, stream));
            CHECK(musaEventSynchronize(end));
            float ms;
            CHECK(musaEventElapsedTime(&ms, begin, end));
            double graph_us = 1000.0 * ms / repeats;
            us[arm] += graph_us / 4;
            std::printf("round=%d arm=%c graph_us=%.3f\n", round, 'A' + arm, graph_us);
        }
    }
    std::printf("gpu=%d width=%d nodes=%d base_us=%.3f candidate_us=%.3f saved_us=%.3f\n",
                gpu, width, nodes, us[0], us[1], us[0] - us[1]);
    CHECK(musaEventDestroy(end));
    CHECK(musaEventDestroy(begin));
    for (auto graph : graphs) CHECK(musaGraphExecDestroy(graph));
    CHECK(musaFree(output));
    CHECK(musaFree(input));
    CHECK(musaStreamDestroy(stream));
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "0") && std::strcmp(argv[1], "1"))) {
        std::fprintf(stderr, "usage: quant 0|1 (width=0 is the mixed quant-only graph)\n");
        return 2;
    }
    const int gpu = argv[1][0] - '0';
    CHECK(musaSetDevice(gpu));
    for (int width : {2048, 4096, 0}) run(gpu, width, gpu ? 49 : 61, gpu ? 13 : 17);
}
