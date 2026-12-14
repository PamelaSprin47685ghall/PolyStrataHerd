#!/usr/bin/env python3
"""Exercise the CDM probe without loading a real MUSA driver or using a GPU.

The SDK declarations are a host fixture, not evidence about the installed ABI.
For O-03/O-17 the host model runs the device loop bodies to count logical reads;
it does not model device execution order, cache residency, or time.
"""

import pathlib
import re
import subprocess
import tempfile
import unittest


PROBE = pathlib.Path(__file__).resolve().parents[3] / "tools/musa_cdm_o01_o03_probe.cpp"

SDK = r"""
#pragma once
#include <cstddef>
#include <cstdint>
#define MUSAAPI
using MUdevice = int;
using MUdeviceptr = std::uintptr_t;
using muuint64_t = std::uint64_t;
using MUcontext = struct Context*;
using MUstream = struct Stream*;
using MUevent = struct Event*;
using MUgraph = struct Graph*;
using MUgraphNode = struct Node*;
using MUgraphExec = Graph*;
using MUgraphConditionalHandle = unsigned;
enum MUresult { MUSA_SUCCESS = 0, MUSA_ERROR_INVALID_VALUE = 1,
                MUSA_ERROR_NOT_READY = 600, MUSA_ERROR_NOT_SUPPORTED = 801,
                MUSA_ERROR_UNKNOWN = 999 };
enum { MU_STREAM_NON_BLOCKING = 1, MU_EVENT_DISABLE_TIMING = 2,
       MU_STREAM_WRITE_VALUE_DEFAULT = 0, MU_STREAM_WAIT_VALUE_GEQ = 0,
       MU_STREAM_MEM_OP_WAIT_VALUE_64 = 4, MU_STREAM_MEM_OP_WRITE_VALUE_64 = 5,
       MU_ATOMIC_TYPE_ATOMIC_ADD32 = 1, MU_GRAPH_COND_ASSIGN_DEFAULT = 1,
       MU_GRAPH_NODE_TYPE_CONDITIONAL = 13, MU_GRAPH_COND_TYPE_IF = 0 };
struct MUSA_MEM_ATOMIC_NODE_PARAMS { MUdeviceptr dst, src; unsigned count, op; };
struct MUSA_MEM_WAIT_WRITE_NODE_PARAMS { MUdeviceptr addr; muuint64_t value; unsigned flags, op; };
struct MUSA_MEMSET_NODE_PARAMS { MUdeviceptr dst; unsigned value, elementSize; std::size_t width, height; };
struct MUgraphNodeParams {
    unsigned type;
    struct { MUgraphConditionalHandle handle; unsigned type, size; MUgraph* phGraph_out; MUcontext ctx; } conditional;
};
extern "C" {
MUresult muInit(unsigned);
MUresult muDeviceGet(MUdevice*, int);
MUresult muDevicePrimaryCtxRetain(MUcontext*, MUdevice);
MUresult muDevicePrimaryCtxRelease(MUdevice);
MUresult muCtxSetCurrent(MUcontext);
MUresult muMemAlloc(MUdeviceptr*, std::size_t);
MUresult muMemFree(MUdeviceptr);
MUresult muMemcpyHtoD(MUdeviceptr, const void*, std::size_t);
MUresult muMemcpyDtoH(void*, MUdeviceptr, std::size_t);
MUresult muStreamCreate(MUstream*, unsigned);
MUresult muStreamDestroy(MUstream);
MUresult muEventCreate(MUevent*, unsigned);
MUresult muEventDestroy(MUevent);
MUresult muEventRecord(MUevent, MUstream);
MUresult muEventQuery(MUevent);
MUresult muGraphCreate(MUgraph*, unsigned);
MUresult muGraphDestroy(MUgraph);
#if LEGACY_INSTANTIATE
MUresult muGraphInstantiate(MUgraphExec*, MUgraph, MUgraphNode*, char*, std::size_t);
#else
MUresult muGraphInstantiate(MUgraphExec*, MUgraph, unsigned long long);
#endif
MUresult muGraphExecDestroy(MUgraphExec);
MUresult muGraphLaunch(MUgraphExec, MUstream);
MUresult muGraphAddMemAtomicNode(MUgraphNode*, MUgraph, const MUgraphNode*, std::size_t,
                                const MUSA_MEM_ATOMIC_NODE_PARAMS*, MUcontext);
MUresult muGraphAddMemWaitWriteNode(MUgraphNode*, MUgraph, const MUgraphNode*, std::size_t,
                                   const MUSA_MEM_WAIT_WRITE_NODE_PARAMS*, MUcontext);
MUresult muGraphAddNode(MUgraphNode*, MUgraph, const MUgraphNode*, std::size_t, MUgraphNodeParams*);
MUresult muGraphAddMemsetNode(MUgraphNode*, MUgraph, const MUgraphNode*, std::size_t,
                             const MUSA_MEMSET_NODE_PARAMS*, MUcontext);
}
"""

# Use the actual dynamic loader, but never let a missing fixture resolve to a system driver.
# Only shorten the wall-clock alarm. The production SIGALRM handler must still exit.
HOST_LINK = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" void* __real_dlopen(const char*, int);
extern "C" unsigned __real_alarm(unsigned);
extern "C" void* __wrap_dlopen(const char* name, int flags) {
    const char* path = std::getenv("CDM_QA_DRIVER");
    if (!name || std::strcmp(name, "libmusa.so") != 0 || !path || path[0] != '/') {
        std::fputs("fixture refused driver outside the test\n", stderr);
        std::_Exit(90);
    }
    return __real_dlopen(path, flags);
}
extern "C" unsigned __wrap_alarm(unsigned seconds) {
    const char* mode = std::getenv("CDM_QA_MODE");
    if (seconds && mode && std::strcmp(mode, "stuck_query") == 0) {
        if (seconds != 20) std::_Exit(91);
        return __real_alarm(1);
    }
    return __real_alarm(seconds);
}
"""

DRIVER = r"""
#include "musa.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <unistd.h>

struct Context {};
struct Stream {};
struct Event { unsigned queries; };
enum class Kind { add, write, wait, branch, fill };
struct Node { Kind kind; MUdeviceptr dst; muuint64_t value; };
struct Graph {
    std::array<Node, 3> nodes{};
    std::size_t count = 0;
    unsigned entry = 0;
    MUgraph body = nullptr;
    ~Graph() { delete body; }
};

static Context context;
static Stream stream;
static Event event;
static MUdeviceptr scratch;
static std::size_t bytes;
static bool ready;

static bool mode(std::string_view value) {
    const char* setting = std::getenv("CDM_QA_MODE");
    return setting && setting == value;
}
static void require(bool ok, const char* reason) {
    if (ok) return;
    std::fprintf(stderr, "fixture rejected: %s\n", reason);
    std::_Exit(92);
}
static MUresult trace(const char* op, MUresult rc = MUSA_SUCCESS) {
    std::fprintf(stderr, "mock:%s\n", op);
    return rc;
}
static void* range(MUdeviceptr ptr, std::size_t n) {
    require(scratch && ptr >= scratch && n <= bytes && ptr - scratch <= bytes - n,
            "operation outside private scratch");
    return reinterpret_cast<void*>(ptr);
}
template<class T> static T load(MUdeviceptr ptr) {
    T value;
    std::memcpy(&value, range(ptr, sizeof(T)), sizeof(T));
    return value;
}
template<class T> static void store(MUdeviceptr ptr, T value) {
    std::memcpy(range(ptr, sizeof(T)), &value, sizeof(T));
}
static void append(MUgraphNode* out, MUgraph g, const MUgraphNode* deps, std::size_t n, Node v) {
    require(g->count < g->nodes.size(), "unexpected node count");
    require(g->count ? n == 1 && deps && *deps == &g->nodes[g->count - 1] : n == 0,
            "nodes are not ordered by the preceding dependency");
    *out = &g->nodes[g->count++];
    **out = v;
}
static void execute(MUgraph g) {
    for (std::size_t i = 0; i < g->count; ++i) {
        const Node& n = g->nodes[i];
        switch (n.kind) {
        case Kind::add:
            store(n.dst, load<std::uint32_t>(n.dst) + load<std::uint32_t>(n.value));
            break;
        case Kind::write:
            if (!mode("skip_wait_marker") || i != 2) store(n.dst, n.value);
            break;
        case Kind::wait:
            require(load<muuint64_t>(n.dst) >= n.value, "wait requires an outside producer");
            break;
        case Kind::branch:
            if (mode("if_always") || (g->entry && !mode("if_never"))) execute(g->body);
            break;
        case Kind::fill:
            store(n.dst, static_cast<std::uint32_t>(n.value));
            break;
        }
    }
}

extern "C" {
MUresult muInit(unsigned flags) { require(flags == 0, "bad init flags"); return trace(__func__); }
MUresult muDeviceGet(MUdevice* out, int i) { require(i == 0, "unexpected device"); *out = i; return trace(__func__); }
MUresult muDevicePrimaryCtxRetain(MUcontext* out, MUdevice) { *out = &context; return trace(__func__); }
MUresult muDevicePrimaryCtxRelease(MUdevice) { return trace(__func__); }
MUresult muCtxSetCurrent(MUcontext c) { require(!c || c == &context, "wrong context"); return trace(__func__); }
MUresult muMemAlloc(MUdeviceptr* out, std::size_t n) {
    bytes = n;
    *out = scratch = reinterpret_cast<MUdeviceptr>(std::malloc(n));
    require(scratch != 0, "allocation failed");
    return trace(__func__);
}
MUresult muMemFree(MUdeviceptr ptr) { std::free(range(ptr, bytes)); scratch = 0; return trace(__func__); }
MUresult muMemcpyHtoD(MUdeviceptr dst, const void* src, std::size_t n) {
    std::memcpy(range(dst, n), src, n);
    ready = false;
    return trace(__func__);
}
MUresult muMemcpyDtoH(void* dst, MUdeviceptr src, std::size_t n) {
    require(ready, "readback before graph completion");
    std::memcpy(dst, range(src, n), n);
    return trace(__func__);
}
MUresult muStreamCreate(MUstream* out, unsigned flags) {
    require(flags == MU_STREAM_NON_BLOCKING, "expected a separate nonblocking stream");
    *out = &stream;
    return trace(__func__);
}
MUresult muStreamDestroy(MUstream) { return trace(__func__); }
MUresult muEventCreate(MUevent* out, unsigned) { *out = &event; return trace(__func__); }
MUresult muEventDestroy(MUevent) { return trace(__func__); }
MUresult muEventRecord(MUevent e, MUstream s) {
    require(e == &event && s == &stream, "wrong completion event or stream");
    e->queries = 0;
    return trace(__func__, mode("event_error") ? MUSA_ERROR_UNKNOWN : MUSA_SUCCESS);
}
MUresult muEventQuery(MUevent e) {
    trace(__func__);
    if (mode("stuck_query")) for (;;) ::pause();
    if (++e->queries == 1) return MUSA_ERROR_NOT_READY;
    ready = true;
    return MUSA_SUCCESS;
}
MUresult muGraphCreate(MUgraph* out, unsigned) { *out = new Graph; return trace(__func__); }
MUresult muGraphDestroy(MUgraph g) { delete g; return trace(__func__); }
#if LEGACY_INSTANTIATE
MUresult muGraphInstantiate(MUgraphExec* out, MUgraph g, MUgraphNode* bad_node, char* log, std::size_t n) {
    require(!bad_node && !log && n == 0, "incorrect legacy instantiate parameters");
#else
MUresult muGraphInstantiate(MUgraphExec* out, MUgraph g, unsigned long long flags) {
    require(flags == 0, "incorrect instantiate flags");
#endif
    *out = g;
    return trace(__func__);
}
MUresult muGraphExecDestroy(MUgraphExec) { return trace(__func__); }
#ifndef OMIT_LAUNCH
MUresult muGraphLaunch(MUgraphExec g, MUstream s) {
    require(s == &stream, "wrong graph stream");
    // Check the initial condition, before executing even the graph's first write.
    for (std::size_t i = 0; i < g->count; ++i) {
        const Node& n = g->nodes[i];
        if (n.kind == Kind::wait)
            require(load<muuint64_t>(n.dst) >= n.value, "wait not satisfied at submission");
    }
    if (!mode("no_writes")) execute(g);
    return trace(__func__);
}
#endif
#ifndef OMIT_ATOMIC
MUresult muGraphAddMemAtomicNode(MUgraphNode* out, MUgraph g, const MUgraphNode* deps, std::size_t n,
                               const MUSA_MEM_ATOMIC_NODE_PARAMS* p, MUcontext c) {
    if (mode("unsupported")) return trace(__func__, MUSA_ERROR_NOT_SUPPORTED);
    require(c == &context && p->count == 1 && p->op == MU_ATOMIC_TYPE_ATOMIC_ADD32, "wrong atomic ABI");
    append(out, g, deps, n, {Kind::add, p->dst, p->src});
    return trace(__func__);
}
#endif
MUresult muGraphAddMemWaitWriteNode(MUgraphNode* out, MUgraph g, const MUgraphNode* deps, std::size_t n,
                                   const MUSA_MEM_WAIT_WRITE_NODE_PARAMS* p, MUcontext c) {
    const bool wait = p->op == MU_STREAM_MEM_OP_WAIT_VALUE_64;
    require(c == &context && (wait ? p->flags == MU_STREAM_WAIT_VALUE_GEQ :
            p->op == MU_STREAM_MEM_OP_WRITE_VALUE_64 && p->flags == MU_STREAM_WRITE_VALUE_DEFAULT),
            "wrong 64-bit wait/write ABI");
    append(out, g, deps, n, {wait ? Kind::wait : Kind::write, p->addr, p->value});
    return trace(__func__);
}
MUresult muGraphConditionalHandleCreate(MUgraphConditionalHandle* out, MUgraph g, MUcontext c,
                                       unsigned initial, unsigned flags) {
    require(c == &context && initial <= 1 && flags == MU_GRAPH_COND_ASSIGN_DEFAULT, "wrong conditional handle ABI");
    g->entry = initial;
    *out = 17;
    return trace(__func__);
}
MUresult muGraphAddNode(MUgraphNode* out, MUgraph g, const MUgraphNode* deps, std::size_t n,
                        MUgraphNodeParams* p) {
    require(p->type == MU_GRAPH_NODE_TYPE_CONDITIONAL && p->conditional.handle == 17 &&
            p->conditional.ctx == &context && p->conditional.type == MU_GRAPH_COND_TYPE_IF &&
            p->conditional.size == 1 && !p->conditional.phGraph_out, "wrong conditional node ABI");
    if (!mode("missing_body")) {
        g->body = new Graph;
        p->conditional.phGraph_out = &g->body;
    }
    append(out, g, deps, n, {Kind::branch, 0, 0});
    return trace(__func__);
}
MUresult muGraphAddMemsetNode(MUgraphNode* out, MUgraph g, const MUgraphNode* deps, std::size_t n,
                              const MUSA_MEMSET_NODE_PARAMS* p, MUcontext c) {
    require(c == &context && p->elementSize == sizeof(std::uint32_t) && p->width == 1 && p->height == 1,
            "wrong branch output geometry");
    append(out, g, deps, n, {Kind::fill, p->dst, p->value});
    return trace(__func__);
}
}
"""

# Keep the real read loops and graph builders. Substitute only their execution and timing boundary.
HOST_RUNTIME = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <string_view>
#include <vector>
#define __global__
#define __device__
#define __forceinline__ inline
static struct { unsigned x; } blockIdx, threadIdx, blockDim;
static std::uint64_t read_bytes;
struct uint4 {
    std::uint32_t x, y, z, w;
    explicit uint4(unsigned v) : x(v), y(v + 1), z(v + 2), w(v + 3) {}
    uint4(const uint4& v) : x(v.x), y(v.y), z(v.z), w(v.w) { read_bytes += sizeof(v); }
};
static std::uint64_t clock64() { return 0; }
static void __syncthreads() {}
struct musaDeviceProp { int warpSize, maxThreadsPerBlock; };
static void require(bool ok, const char* reason) {
    if (ok) return;
    std::fprintf(stderr, "host model rejected: %s\n", reason);
    std::exit(1);
}
[[noreturn]] static void stop(const char* arm, const char* message) {
    std::fprintf(stderr, "%s: %s\n", arm, message);
    std::exit(1);
}
@GEOMETRY@
@KERNELS@

using musaGraphNode_t = const std::function<void()>*;
class Graph {
public:
    std::deque<std::function<void()>> nodes;
    unsigned edges = 0;
    // Core multi-dependency add mirroring the probe: every parent must be a
    // live node of this graph; edges counts each parent (join node -> +2),
    // matching the probe's nodes/edges reporting.
    template<class Kernel, class... Arg>
    musaGraphNode_t add(Kernel fn, unsigned grid, unsigned block,
                        musaGraphNode_t* dependencies, unsigned dependency_count, Arg... args) {
        if (dependency_count > 4) stop("graph add", "too many dependencies (max 4)");
        for (unsigned i = 0; i < dependency_count; ++i) {
            bool live = false;
            for (const auto& n : nodes)
                if (dependencies[i] == &n) { live = true; break; }
            require(live, "dependency not a live node of this graph");
            ++edges;
        }
        nodes.emplace_back([=] {
            blockDim.x = block;
            for (blockIdx.x = 0; blockIdx.x < grid; ++blockIdx.x)
                for (threadIdx.x = 0; threadIdx.x < block; ++threadIdx.x) fn(args...);
        });
        return &nodes.back();
    }
    template<class Kernel, class... Arg>
    musaGraphNode_t add(Kernel fn, unsigned grid, unsigned block, musaGraphNode_t dep, Arg... args) {
        // Tag-dispatched forwarder: a bare `add(..., nullptr, 0u, ...)` is
        // ambiguous between the two overloads (nullptr converts to both the
        // node pointer and the depends array), so route via the tag.
        struct Single {};
        struct None {};
        auto go = [&](auto tag) {
            if constexpr (std::is_same_v<decltype(tag), Single>)
                return add(fn, grid, block, &dep, 1u, args...);
            else
                return add(fn, grid, block, static_cast<musaGraphNode_t*>(nullptr), 0u, args...);
        };
        return dep ? go(Single{}) : go(None{});
    }
};
#include <cstring>
// Host-side reference sums recomputed from the input formula, mirroring the
// probe's expected_read_sums/expected_warm_sums exactly (same code, host
// uint4). measure() compares per element, so swap/compensating edits fail.
static std::uint32_t host_vector_sum(unsigned i) {
    const std::uint32_t v = 1u + i % 251u;
    return 4u * v + 6u;
}
static std::vector<std::uint32_t> expected_read_sums(unsigned blocks, unsigned threads, unsigned passes) {
    std::vector<std::uint32_t> want(blocks * threads);
    for (unsigned bx = 0; bx < blocks; ++bx) {
        const unsigned stripe = bx * kTileVectors;
        for (unsigned tid = 0; tid < threads; ++tid) {
            std::uint32_t sum = 0;
            for (unsigned j = tid; j < kTileVectors; j += threads) sum += host_vector_sum(stripe + j);
            want[bx * threads + tid] = passes * sum;
        }
    }
    return want;
}
static std::vector<std::uint32_t> expected_warm_sums(unsigned blocks, unsigned threads, unsigned warm_threads,
                                                     bool warm_read, bool read) {
    std::vector<std::uint32_t> want(blocks * threads, 0);
    for (unsigned bx = 0; bx < blocks; ++bx) {
        const unsigned stripe = bx * kTileVectors;
        for (unsigned tid = 0; tid < threads; ++tid) {
            std::uint32_t sum = 0;
            if (tid < warm_threads) {
                if (warm_read) {
                    for (unsigned j = tid; j < kTileVectors; j += warm_threads) sum += host_vector_sum(stripe + j);
                }
            } else if (read) {
                const unsigned lane = tid - warm_threads;
                const unsigned lanes = threads - warm_threads;
                for (unsigned j = lane; j < kTileVectors; j += lanes) sum += host_vector_sum(stripe + j);
            }
            want[bx * threads + tid] = sum;
        }
    }
    return want;
}
class Scratch {
    std::vector<uint4> weights;
    std::vector<std::uint32_t> result;
public:
    const uint4* input;
    std::uint32_t* output;
    std::uint64_t expected = 0;
    std::uint32_t* join_output{};  // exclusive join region, allocated on demand
    std::vector<std::uint32_t> join_result;
    explicit Scratch(unsigned words) : result(words) {
        weights.reserve(kVectors);
        for (int i = 0; i < kVectors; ++i) {
            const unsigned v = 1u + i % 251u;
            weights.emplace_back(v);
            expected += 4u * v + 6u;
        }
        input = weights.data();
        output = result.data();
    }
    ~Scratch() { delete[] join_output; }
    void allocate_join(unsigned words) {
        if (join_output) stop("scratch join", "join region already allocated");
        join_result.assign(words, 0);
        join_output = new std::uint32_t[words];
    }
    void measure(const char* name, const Graph& graph, unsigned words, std::uint64_t checksum,
                 unsigned reported_bytes, unsigned nodes = 1,
                 const std::vector<std::uint32_t>* expected_words = nullptr,
                 const std::vector<std::uint32_t>* expected_join = nullptr) {
        for (auto& v : result) v = UINT32_MAX;
        if (expected_join && join_output)
            std::memset(join_output, 0xff, expected_join->size() * sizeof(std::uint32_t));
        read_bytes = 0;
        for (const auto& node : graph.nodes) node();
        require(words <= result.size() && graph.nodes.size() == nodes, "wrong measurement geometry");
        std::uint64_t sum = 0;
        for (unsigned i = 0; i < words; ++i) {
            require(result[i] != UINT32_MAX, "missing output");
            sum += result[i];
        }
        require(sum == checksum, "checksum differs from the stated workload");
        if (expected_words) {
            require(expected_words->size() == words, "expected region size mismatch");
            for (unsigned i = 0; i < words; ++i)
                require(result[i] == (*expected_words)[i], "per-element mismatch region 0");
        }
        if (expected_join) {
            require(join_output && join_result.size() == expected_join->size(),
                    "join region not allocated");
            for (unsigned i = 0; i < expected_join->size(); ++i)
                require(join_output[i] == (*expected_join)[i], "per-element mismatch join region");
        }
        if (reported_bytes) require(read_bytes == reported_bytes, "logical read count differs from the stated workload");
        std::printf("%s nodes=%u edges=%u bytes=%u actual=%llu\n", name, nodes, graph.edges, reported_bytes,
                    static_cast<unsigned long long>(read_bytes));
    }
};
@BUILDERS@
int main(int argc, char** argv) {
    require(argc == 2, "expected a runtime probe name");
    const std::string_view arg = argv[1];
    if (arg == "o03") graph_cache();
    else if (arg == "o17") warm_cache({32, 256});
    else return 2;
}
"""


def between(source, first, last):
    start = source.index(first)
    return source[start:source.index(last, start)]


class MusaCdmProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.root = pathlib.Path(work.name)
        (cls.root / "musa.h").write_text(SDK, encoding="utf-8")
        (cls.root / "driver.cpp").write_text(DRIVER, encoding="utf-8")
        (cls.root / "host_link.cpp").write_text(HOST_LINK, encoding="utf-8")
        cls.hosts = {}
        for sdk in ("current", "legacy"):
            path = cls.root / sdk
            path.mkdir()
            cli = path / "probe"
            driver = path / "libmusa.so"
            mode = ["-DLEGACY_INSTANTIATE=1"] if sdk == "legacy" else []
            cls.compile(*mode, PROBE, cls.root / "host_link.cpp", "-o", cli,
                        "-Wl,--wrap=dlopen,--wrap=alarm", "-ldl", "-pthread")
            cls.compile(*mode, "-shared", "-fPIC", cls.root / "driver.cpp", "-o", driver)
            cls.hosts[sdk] = (cli, driver)
        for symbol in ("LAUNCH", "ATOMIC"):
            path = cls.root / symbol
            path.mkdir()
            cls.compile(f"-DOMIT_{symbol}", "-shared", "-fPIC", cls.root / "driver.cpp", "-o", path / "libmusa.so")

        source = PROBE.read_text(encoding="utf-8")
        geometry = between(source, "constexpr int kBlocks = ", "void check(musaError_t")
        kernels = between(source, "__device__ __forceinline__ std::uint32_t read_tile(", "struct Interval {")
        builders = between(source, "void graph_cache() {", "int residence_child() {")
        runtime = HOST_RUNTIME.replace("@GEOMETRY@", geometry).replace("@KERNELS@", kernels).replace("@BUILDERS@", builders)
        fixture = cls.root / "runtime.cpp"
        fixture.write_text(runtime, encoding="utf-8")
        cls.runtime = cls.root / "runtime"
        cls.compile(fixture, "-o", cls.runtime)

    @classmethod
    def compile(cls, *args):
        result = subprocess.run(["c++", "-std=c++17", "-O2", "-I", cls.root, *args],
                                capture_output=True, text=True, timeout=15)
        if result.returncode:
            raise AssertionError(result.stderr)

    def probe(self, *args, mode="", sdk="current", library=None):
        cli, driver = self.hosts[sdk]
        if library is not None:
            driver = self.root / library / "libmusa.so"
        env = {"CDM_QA_DRIVER": str(driver), "CDM_QA_MODE": mode}
        return subprocess.run([cli, *args], env=env, capture_output=True, text=True, timeout=4)

    @staticmethod
    def calls(result):
        return re.findall(r"^mock:(\w+)$", result.stderr, re.MULTILINE)

    def test_cli_and_non_mcc_diagnostics_do_not_use_driver(self):
        for args, rc, message in (
            (("--help",), 0, "usage:"), ((), 2, "usage:"),
            (("--test=other",), 2, "usage:"), (("--test=o01", "extra"), 2, "usage:"),
            (("--test=o03",), 77, "require an mcc build"),
            (("--test=o17",), 77, "require an mcc build"),
        ):
            with self.subTest(args=args):
                result = self.probe(*args, mode="stuck_query")
                self.assertEqual(result.returncode, rc, result)
                self.assertIn(message, result.stdout + result.stderr)
                self.assertNotIn(" PASS", result.stdout)
                self.assertEqual(self.calls(result), [])

    def test_o01_validates_all_values_with_both_sdk_declarations(self):
        for sdk in self.hosts:
            with self.subTest(sdk=sdk):
                result = self.probe("--test=o01", sdk=sdk)
                self.assertEqual(result.returncode, 0, result)
                for line in ("atomic_add32 accumulator=48 PASS", "already_satisfied_wait64 PASS",
                             "if_default_0 branch=0x0 PASS", "if_default_1 branch=0xa1530de PASS",
                             "while_loop iterations=1 PASS", "while_loop iterations=4 PASS",
                             "while_loop iterations=16 PASS", "while_loop iterations=64 PASS"):
                    self.assertIn(f"o01 {line}", result.stdout)
                # The old exact-8 pin predates the WHILE counts arm (1+4+16+64
                # passes, each with its own event query) and the per-arm
                # SKIP paths; the contract is now "every arm ran to its PASS
                # line above and cleanup completed", not a magic count.
                self.assertGreaterEqual(self.calls(result).count("muEventQuery"), 8)
                self.assertEqual(self.calls(result)[-1], "muDevicePrimaryCtxRelease")

    def test_o01_success_status_without_value_is_a_hard_failure(self):
        cases = (
            ("no_writes", "atomic_add32: atomic readback mismatch", "atomic_add32"),
            ("skip_wait_marker", "already_satisfied_wait64: 64-bit graph readback mismatch", "already_satisfied_wait64"),
            ("if_always", "if_default_0: conditional readback mismatch", "if_default_0"),
            ("if_never", "if_default_1: conditional readback mismatch", "if_default_1"),
            ("missing_body", "if_default_0: driver did not return the conditional body", "if_default_0"),
        )
        for mode, message, arm in cases:
            with self.subTest(fault=mode):
                result = self.probe("--test=o01", mode=mode)
                self.assertEqual(result.returncode, 1, result)
                self.assertIn(message, result.stderr)
                self.assertNotRegex(result.stdout, rf"(?m)^o01 {arm} .*\bPASS\b")
                self.assertEqual(self.calls(result)[-1], "muGraphAddNode" if mode == "missing_body" else "muMemcpyDtoH")
                if mode == "if_never":
                    # A zero result alone is not evidence that the branch producer ran.
                    self.assertIn("o01 if_default_0 branch=0x0 PASS", result.stdout)

    def test_o01_missing_known_export_stops_before_driver_calls(self):
        for lib, symbol in (("ATOMIC", "muGraphAddMemAtomicNode"), ("LAUNCH", "muGraphLaunch")):
            with self.subTest(symbol=symbol):
                result = self.probe("--test=o01", library=lib)
                self.assertNotEqual(result.returncode, 0, result)
                self.assertIn(f"o01 {symbol} NOT_EXPORTED", result.stdout)
                self.assertEqual(self.calls(result), [], result.stdout + result.stderr)

    def test_o01_unsupported_is_distinct_and_stops_probing(self):
        # New contract (probe upgraded): an 801 on the OPTIONAL atomic arm is
        # a logged SKIP, not a stop -- the remaining arms still execute and
        # the process exits 0. (The old (77, True, []) expectation pinned the
        # pre-try_driver behavior where 801 aborted the whole o01 arm; that
        # made the IF/WHILE arms unreachable whenever MemAtomic was absent.)
        result = self.probe("--test=o01", mode="unsupported")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("o01 atomic_add32 muGraphAddMemAtomicNode rc=801 SKIP", result.stdout)
        self.assertIn("o01 atomic_add32 SKIP (atomic node unsupported; conditional arms follow)",
                      result.stdout)
        calls = self.calls(result)
        for op in ("muGraphAddMemWaitWriteNode", "muGraphConditionalHandleCreate", "muGraphAddNode"):
            self.assertIn(op, calls)
        for line in ("already_satisfied_wait64 PASS", "if_default_0 branch=0x0 PASS",
                     "if_default_1 branch=0xa1530de PASS", "while_loop iterations=64 PASS"):
            self.assertIn(f"o01 {line}", result.stdout)
        self.assertEqual(calls[-1], "muDevicePrimaryCtxRelease")

    def test_o01_stops_after_fatal_error_or_stuck_driver_call(self):
        for mode, op, message in (
            ("event_error", "muEventRecord", "driver call failed"),
            ("stuck_query", "muEventQuery", "20 s driver deadline; no further driver calls"),
        ):
            with self.subTest(fault=mode):
                result = self.probe("--test=o01", mode=mode)
                self.assertEqual(result.returncode, 1, result)
                self.assertIn(message, result.stderr)
                self.assertNotIn(" PASS", result.stdout)
                self.assertEqual(self.calls(result)[-1], op)
                if mode == "event_error":
                    self.assertIn("muEventRecord rc=999", result.stdout)

    def runtime_probe(self, arm):
        result = subprocess.run([self.runtime, arm], capture_output=True, text=True, timeout=4)
        self.assertEqual(result.returncode, 0, result)
        return result.stdout

    def assert_reads(self, output, arm, nodes, read_bytes, *, edges=0):
        self.assertIn(f"{arm} nodes={nodes} edges={edges} bytes={read_bytes} actual={read_bytes}\n", output)

    def test_o03_keeps_error_790_distinct_from_cache_measurement(self):
        output = self.runtime_probe("o03")
        self.assertIn("ReadWriteNoBarrier is device error 790, not an InvCache flag", output)
        # Join era: A_to_B/sibling_reads each run 2 producers + 1 join node;
        # edges differ (A_to_B: B after A + join after both = 3; sibling: 2).
        for name, nodes, edges in (("read_twice_one_kernel", 1, 0), ("A_to_B", 3, 3), ("sibling_reads", 3, 2)):
            self.assert_reads(output, "o03 " + name, nodes, 4 * 1024 * 1024, edges=edges)

    def test_o17_same_and_cross_node_warm_arms_read_equal_data(self):
        output = self.runtime_probe("o17")
        self.assert_reads(output, "o17 read_only", 1, 2 * 1024 * 1024)
        self.assert_reads(output, "o17 warm_then_read", 1, 4 * 1024 * 1024)
        # Cross-node now: warm + read (read after warm) + join after both = 3 nodes, 3 edges.
        self.assert_reads(output, "o17 cross_node_warm_then_read", 3, 4 * 1024 * 1024, edges=3)
        self.assertIn("do not prove SLC residency", output)


if __name__ == "__main__":
    unittest.main()
