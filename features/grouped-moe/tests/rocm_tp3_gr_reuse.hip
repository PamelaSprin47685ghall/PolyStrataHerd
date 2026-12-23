// f=features/grouped-moe; o=build/rocm-gfx1030/$f/CMakeFiles/herd_feature_grouped-moe.dir/src
// hipcc --offload-arch=gfx1030 -std=c++20 -DSTRATA_USE_HIP=1 -O3 -Wall -Wextra -Werror -I$f/src -c $f/tests/rocm_tp3_gr_reuse.hip -o /tmp/reuse.o
// hipcc --offload-arch=gfx1030 /tmp/reuse.o "$o/imma_repack.hip.o" -o /tmp/gr_reuse
// env -i LD_LIBRARY_PATH=/opt/rocm/lib /tmp/gr_reuse 0
// Address reuse control, not a cache hit counter or an AR benchmark. Use
// stateless prep throughout so repeated full graphs cannot accumulate residuals.
#include "imma_repack.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>
namespace gm = herd::grouped_moe;
constexpr int groups = 78, width = 8192, x = 4 * width, low = 4 * 256, inj = 16, mixed = 4 * 2048;
constexpr int stride = low + inj + mixed, partial = 4 * 4 * 320, work = partial + 4 * 8 * (512 + 2);
using Values = std::vector<float>;
void check(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
#define HIP(call)                                                                                            \
    do {                                                                                                     \
        auto rc = (call);                                                                                    \
        if (rc != hipSuccess)                                                                                \
            throw std::runtime_error(std::string(#call) + ": " + hipGetErrorString(rc));                     \
    } while (0)

struct Matrix {
    int k, n, pad;
    size_t bytes = gm::imma_u8_bytes(k, pad);
    uint8_t *data = nullptr;
    gm::ImmaGrMatDesc at(int i) const {
        return {data + i * bytes,
                gm::imma_u8_scales_off(k, pad),
                gm::imma_u8_wsums_off(k, pad),
                k,
                n,
                pad,
                false,
                0.875f};
    }
    void fill(int index, unsigned seed) {
        std::mt19937 rng(seed);
        Values src(k * n);
        for (auto &v : src)
            v = (int(rng() % 2049) - 1024) * 0.00005f;
        std::vector<uint8_t> packed(bytes);
        gm::imma_pack_u8_rows(src.data(), packed.data(), k, pad, 0, n);
        HIP(hipMemcpy(data + index * bytes, packed.data(), bytes, hipMemcpyHostToDevice));
    }
    void restore(int i) { HIP(hipMemcpy(data + i * bytes, data, bytes, hipMemcpyDeviceToDevice)); }
    void init() {
        HIP(hipMalloc(&data, groups * bytes));
        fill(0, k);
        for (int i = 1; i < groups; ++i)
            restore(i);
    }
};
struct Chain {
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    void close() {
        HIP(hipGraphExecDestroy(exec));
        HIP(hipGraphDestroy(graph));
    }
};
struct Layout {
    Chain full, pair;
};
void build_pair(Layout &l, void **functions) {
    HIP(hipGraphCreate(&l.pair.graph, 0));
    size_t count = 0;
    HIP(hipGraphGetNodes(l.full.graph, nullptr, &count));
    check(count == 3 * groups, "expected 78 triples");
    hipGraphNode_t node{}, tail{};
    size_t roots = 0;
    HIP(hipGraphGetRootNodes(l.full.graph, nullptr, &roots));
    check(roots == 1, "multiple roots");
    HIP(hipGraphGetRootNodes(l.full.graph, &node, &roots));
    constexpr int gx[] = {4, 17, 128}, gy[] = {4, 4, 1};
    for (size_t i = 0; i < count; ++i) {
        const int j = i % 3;
        hipKernelNodeParams p{};
        HIP(hipGraphKernelNodeGetParams(node, &p));
        if (!functions[j])
            functions[j] = p.func;
        check(p.func && p.func == functions[j] && int(p.gridDim.x) == gx[j] && int(p.gridDim.y) == gy[j] &&
                  p.gridDim.z == 1 && p.blockDim.x == 256 && p.blockDim.y == 1 && p.blockDim.z == 1,
              "unexpected GR kernel or geometry");
        if (j) {
            hipGraphNode_t copy{};
            HIP(hipGraphAddKernelNode(&copy, l.pair.graph, tail ? &tail : nullptr, tail ? 1 : 0, &p));
            tail = copy;
        }
        size_t successors = 0;
        HIP(hipGraphNodeGetDependentNodes(node, nullptr, &successors));
        check(successors == size_t(i + 1 < count), "not a serial chain");
        if (successors) {
            hipGraphNode_t next{};
            HIP(hipGraphNodeGetDependentNodes(node, &next, &successors));
            node = next;
        }
    }
    for (auto g : {&l.full, &l.pair}) {
        HIP(hipGraphInstantiate(&g->exec, g->graph, nullptr, nullptr, 0));
    }
}

double median(std::vector<double> a) {
    std::sort(a.begin(), a.end());
    return a[a.size() / 2];
}
void measure(const char *label, hipStream_t stream, Chain cold, Chain hot) {
    hipEvent_t start, end;
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&end));
    auto sample = [&](Chain g) {
        constexpr int repeats = 12;
        for (int i = 0; i < 4; ++i)
            HIP(hipGraphLaunch(g.exec, stream));
        HIP(hipEventRecord(start, stream));
        for (int i = 0; i < repeats; ++i)
            HIP(hipGraphLaunch(g.exec, stream));
        HIP(hipEventRecord(end, stream));
        HIP(hipEventSynchronize(end));
        float ms = 0;
        HIP(hipEventElapsedTime(&ms, start, end));
        check(std::isfinite(ms) && ms > 0, "invalid timer");
        return double(ms) / repeats;
    };
    std::vector<double> c, h, d;
    for (int round = 0; round < 9; ++round) {
        double a = sample(cold), b = sample(hot), bb = sample(hot), aa = sample(cold);
        c.push_back((a + aa) / 2);
        h.push_back((b + bb) / 2);
        d.push_back(c.back() - h.back());
        printf("%s round=%d CHHC_ms=%.6f,%.6f,%.6f,%.6f delta_ms=%.6f\n", label, round, a, b, bb, aa,
               d.back());
    }
    const double delta = median(d);
    for (auto &v : d)
        v = std::abs(v - delta);
    printf("%s cold_ms=%.6f hot_ms=%.6f paired_ms=%.6f mad_ms=%.6f us_per_group=%.6f median_ge_500us=%d\n",
           label, median(c), median(h), delta, median(d), 1000 * delta / groups, delta >= 0.5);
    HIP(hipEventDestroy(end));
    HIP(hipEventDestroy(start));
}

int main(int argc, char **argv) try {
    check(argc == 2 && strlen(argv[1]) == 1 && argv[1][0] >= '0' && argv[1][0] <= '2',
          "usage: gr_reuse 0|1|2");
    for (char **e = environ; *e; ++e)
        check(strncmp(*e, "HERD_", 5) != 0, "clear inherited HERD_* first");
    for (auto name :
         {"DOWN_FULLSMEM", "DOWN_SPLITSM", "DOWN_EPI64", "FINISH_P1_PAR4", "FINISH_UP_SPLITBUF",
          "FINISH_P2_PF_META", "DOWN_U2", "DOWN_PF_META", "FINISH_DROP_B2", "FINISH_P1_PF_SPLIT"}) {
        std::string key = std::string("HERD_ROCM_GR_") + name;
        std::string s = name;
        const char *value = s == "FINISH_P1_PF_SPLIT"                                          ? "2"
                            : (s == "DOWN_U2" || s == "DOWN_PF_META" || s == "FINISH_DROP_B2") ? "0"
                                                                                               : "1";
        check(!setenv(key.c_str(), value, 1), "setenv");
    }
    const int device = argv[1][0] - '0';
    HIP(hipSetDevice(device));
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop, device));
    check(!strncmp(prop.gcnArchName, "gfx1030", 7), "requires gfx1030");
    hipStream_t stream;
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    Matrix down{8192, 260, 320}, up{256, 8192, 8192};
    down.init();
    up.init();
    constexpr int floats = width + groups * (2 * x + stride + work);
    printf("device=%d arch=%s allocated_bytes=%zu weight_stride=%zu,%zu\n", device, prop.gcnArchName,
           groups * (down.bytes + up.bytes) + 4 * floats, down.bytes, up.bytes);
    float *norm = nullptr;
    HIP(hipMalloc(&norm, 4 * floats));
    float *r = norm + width, *xn = r + groups * x, *out = xn + groups * x, *scratch = out + groups * stride;
    Values input(width + groups * x);
    std::mt19937 rng(71);
    for (int i = 0; i < int(input.size()); ++i)
        input[i] = (i < width ? 1.f : 0.f) + (int(rng() % 2049) - 1024) * 0.0004f;
    HIP(hipMemcpy(norm, input.data(), input.size() * 4, hipMemcpyHostToDevice));
    Layout cold, hot;
    void *functions[3] = {};
    for (auto layout : {&cold, &hot}) {
        HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        for (int i = 0; i < groups; ++i) {
            int j = layout == &cold ? i : 0;
            float *y = out + i * stride;
            check(gm::imma_gr_fused_norm_down_and_up_gate_mean(
                      down.at(j), up.at(j), r + i * x, nullptr, nullptr, norm, xn + i * x, y, y + low,
                      y + low + inj, 256, 2048, 4, 4, 1.e-6f, false, true, nullptr, scratch + i * work,
                      4 * work, stream),
                  "launcher rejected");
        }
        HIP(hipStreamEndCapture(stream, &layout->full.graph));
        build_pair(*layout, functions);
    }
    auto run = [&](Chain g, bool prep) {
        HIP(hipMemsetAsync(out, 255, 4 * groups * stride, stream));
        if (prep) {
            HIP(hipMemsetAsync(xn, 255, 4 * groups * x, stream));
            HIP(hipMemsetAsync(scratch, 255, 4 * groups * work, stream));
        } else
            for (int i = 0; i < groups; ++i)
                HIP(hipMemsetAsync(scratch + i * work, 255, 4 * partial, stream));
        HIP(hipGraphLaunch(g.exec, stream));
        HIP(hipStreamSynchronize(stream));
        Values v(groups * stride);
        HIP(hipMemcpy(v.data(), out, v.size() * 4, hipMemcpyDeviceToHost));
        for (int i = 0; i < groups; ++i) {
            int pos = i * stride;
            for (int len : {low, inj, mixed}) {
                auto first = v.begin() + pos;
                check(std::all_of(first, first + len, [](float a) { return std::isfinite(a); }),
                      "missing/nonfinite output");
                check(std::any_of(first, first + len, [&](float a) { return a != *first; }),
                      "constant output");
                pos += len;
            }
        }
        return v;
    };
    auto ref = run(cold.full, true);
    auto compare = [&](const Values &v, int changed = -1, bool up_only = false) {
        for (int i = 0; i < groups; ++i) {
            int pos = i * stride;
            for (int len : {low, inj, mixed}) {
                bool diff = memcmp(ref.data() + pos, v.data() + pos, len * 4) != 0;
                check(diff == (i == changed && (!up_only || len == mixed)), "unexpected output difference");
                pos += len;
            }
        }
    };
    for (Matrix *m : {&down, &up}) {
        m->fill(groups - 1, 74);
        compare(run(cold.pair, false), groups - 1, m == &up);
        compare(run(hot.full, true));
        m->restore(groups - 1);
    }
    HIP(hipMemcpy(r + (groups - 1) * x, r, 4 * x, hipMemcpyDeviceToDevice));
    compare(run(cold.full, true), groups - 1);
    compare(run(hot.pair, false), groups - 1);
    HIP(hipMemcpy(r + (groups - 1) * x, input.data() + width + (groups - 1) * x, 4 * x,
                  hipMemcpyHostToDevice));
    for (auto l : {&cold, &hot}) {
        compare(run(l->full, true));
        compare(run(l->pair, false));
    }
    puts("PASS 78 groups: full/pair bitwise, down/up/input perturbations");
    measure("pair", stream, cold.pair, hot.pair);
    measure("stateless_full", stream, cold.full, hot.full);
    for (auto l : {&cold, &hot}) {
        l->pair.close();
        l->full.close();
    }
    HIP(hipFree(norm));
    HIP(hipFree(up.data));
    HIP(hipFree(down.data));
    HIP(hipStreamDestroy(stream));
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
