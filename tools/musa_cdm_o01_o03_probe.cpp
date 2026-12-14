// Single-device MUSA graph and cache probes. Run on an idle, watchdog-admitted test machine.
// Build: mcc -O3 -std=c++17 --offload-arch=mp_21 -D__MUSA_BUILD__ -x musa tools/musa_cdm_o01_o03_probe.cpp -o /tmp/herd-cdm-probe -lmusart -ldl -pthread
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string_view>
#include <type_traits>
#include <utility>

#if __has_include(<musa.h>)
#include <musa.h>
#define HERD_CDM_HAS_DRIVER_HEADER 1
#else
#define HERD_CDM_HAS_DRIVER_HEADER 0
#endif

// A declaration check only. No driver node ABI is inferred from an export or called.
struct MissingMusaDeclaration {};
struct MusaDeclarationArgument {
    template<class T> operator T() const;
};

namespace sdk_declarations {

// Keep fallback overloads out of the SDK namespace. ADL finds the header declarations.
#define HERD_CHECK_MUSA_DECLARATION(name)                                                       \
    MissingMusaDeclaration name(...);                                                           \
    template<class Seq, class = void> struct has_##name : std::false_type {};                    \
    template<std::size_t... I>                                                                  \
    struct has_##name<std::index_sequence<I...>,                                                 \
        std::void_t<decltype(name((static_cast<void>(I), MusaDeclarationArgument{})...))>>        \
        : std::bool_constant<!std::is_same_v<MissingMusaDeclaration,                              \
              decltype(name((static_cast<void>(I), MusaDeclarationArgument{})...))>> {};         \
    template<std::size_t... N> constexpr bool declared_##name(std::index_sequence<N...>) {       \
        return (has_##name<std::make_index_sequence<N>>::value || ...);                            \
    }

HERD_CHECK_MUSA_DECLARATION(muGraphAddMemWaitWriteNode)
HERD_CHECK_MUSA_DECLARATION(muGraphAddMemAtomicNode)
HERD_CHECK_MUSA_DECLARATION(muGraphAddConditionalNode)
HERD_CHECK_MUSA_DECLARATION(muGraphAddNode)
HERD_CHECK_MUSA_DECLARATION(muGraphConditionalHandleCreate)
HERD_CHECK_MUSA_DECLARATION(muGraphInstantiate)
HERD_CHECK_MUSA_DECLARATION(muGraphLaunch)
#undef HERD_CHECK_MUSA_DECLARATION

} // namespace sdk_declarations

#if HERD_CDM_HAS_DRIVER_HEADER || defined(__MUSA_BUILD__)
#include <chrono>
#include <thread>
#endif
#if HERD_CDM_HAS_DRIVER_HEADER
#include <csignal>
#include <unistd.h>
#endif
#if defined(__MUSA_BUILD__)
#include <algorithm>
#include <cerrno>
#include <musa_runtime.h>
#include <spawn.h>
#include <sys/wait.h>
#include <vector>
extern char** environ;
#endif

namespace {

constexpr int kUnavailable = 77;

void report_driver_symbols(void* driver) {
    struct Symbol { const char* name; bool declared; };
    using namespace sdk_declarations;
    constexpr auto arities = std::make_index_sequence<17>{};
    const Symbol symbols[] = {
        {"muGraphAddMemWaitWriteNode", declared_muGraphAddMemWaitWriteNode(arities)},
        {"muGraphAddMemAtomicNode", declared_muGraphAddMemAtomicNode(arities)},
        {"muGraphAddConditionalNode", declared_muGraphAddConditionalNode(arities)},
        {"muGraphAddNode", declared_muGraphAddNode(arities)},
        {"muGraphConditionalHandleCreate", declared_muGraphConditionalHandleCreate(arities)},
        {"muGraphInstantiate", declared_muGraphInstantiate(arities)},
        {"muGraphLaunch", declared_muGraphLaunch(arities)},
    };
    std::printf("o01 musa.h=%s\n", HERD_CDM_HAS_DRIVER_HEADER ? "included" : "unavailable");
    for (const Symbol& symbol : symbols) {
        const bool exported = dlsym(driver, symbol.name) != nullptr;
        const char* result = !exported ? "NOT_EXPORTED" :
            symbol.declared ? "EXPORTED_DECLARED" : "EXPORTED_NO_HEADER";
        std::printf("o01 %s %s\n", symbol.name, result);
    }
}

#if HERD_CDM_HAS_DRIVER_HEADER || defined(__MUSA_BUILD__)
[[noreturn]] void stop(const char* operation, const char* reason, int status = EXIT_FAILURE) {
    std::fprintf(stderr, "%s: %s\n", operation, reason);
    std::fflush(stdout);
    // Do not call more driver APIs if the device has stopped responding.
    std::_Exit(status);
}

template<class Ready>
void wait_ready(const char* operation, Ready ready) {
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!ready()) {
        if (std::chrono::steady_clock::now() >= limit) stop(operation, "5 s completion deadline");
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}
#endif

#if HERD_CDM_HAS_DRIVER_HEADER

// Own the process alarm during this standalone probe, including synchronous API calls.
class NodeDeadline {
    using Handler = void (*)(int);
    Handler previous_;

    static void expired(int) {
        constexpr char msg[] = "o01: 20 s driver deadline; no further driver calls\n";
        (void)::write(STDERR_FILENO, msg, sizeof(msg) - 1);
        ::_exit(EXIT_FAILURE);
    }

public:
    NodeDeadline() : previous_(std::signal(SIGALRM, expired)) {
        if (previous_ == SIG_ERR) stop("o01", "cannot install deadline");
        ::alarm(20);
    }
    ~NodeDeadline() { ::alarm(0); std::signal(SIGALRM, previous_); }
    NodeDeadline(const NodeDeadline&) = delete;
    NodeDeadline& operator=(const NodeDeadline&) = delete;
};

MUresult driver_result(const char* arm, const char* op, MUresult result) {
    std::printf("o01 %s %s rc=%d\n", arm, op, int(result));
    std::fflush(stdout);
    return result;
}

void require_driver(MUresult result) {
    if (result == MUSA_ERROR_NOT_SUPPORTED) {
        stop("o01", "UNSUPPORTED for this operation; see last result", kUnavailable);
    }
    if (result != MUSA_SUCCESS) stop("o01", "driver call failed; see last result");
}

// 801 is a generic NOT_SUPPORTED sentinel on this driver: it proves nothing
// about conditional nodes. try_driver lets one optional arm (MemAtomic)
// skip on 801 while every other arm keeps the strict require_driver path,
// so IF/WHILE arms still run after an unsupported atomic probe.
bool try_driver(MUresult result, const char* arm, const char* op) {
    if (result == MUSA_SUCCESS) return true;
    if (result == MUSA_ERROR_NOT_SUPPORTED) {
        std::printf("o01 %s %s rc=%d SKIP (NOT_SUPPORTED sentinel; continuing)\n",
                    arm, op, int(result));
        std::fflush(stdout);
        return false;
    }
    std::fprintf(stderr, "o01 %s %s rc=%d failed\n", arm, op, int(result));
    stop("o01", "driver call failed; see last result");
}

template<class Fn>
struct DriverProc {
    const char* name;
    const Fn fn;

    DriverProc(void* driver, const char* symbol) : name(symbol), fn(reinterpret_cast<Fn>(dlsym(driver, symbol))) {
        if (!fn) stop(name, "NOT_EXPORTED (required by o01)", kUnavailable);
    }

    template<class... Args>
    MUresult operator()(const char* arm, Args&&... args) const {
        return driver_result(arm, name, fn(std::forward<Args>(args)...));
    }
};

#define HERD_CDM_STRING_IMPL(name) #name
#define HERD_CDM_STRING(name) HERD_CDM_STRING_IMPL(name)
#define HERD_CDM_DRIVER_PROC(member, name) DriverProc<decltype(&name)> member{library, HERD_CDM_STRING(name)}

struct DriverOps {
    void* library;
    HERD_CDM_DRIVER_PROC(init, muInit);
    HERD_CDM_DRIVER_PROC(device_get, muDeviceGet);
    HERD_CDM_DRIVER_PROC(retain, muDevicePrimaryCtxRetain);
    HERD_CDM_DRIVER_PROC(release, muDevicePrimaryCtxRelease);
    HERD_CDM_DRIVER_PROC(set_context, muCtxSetCurrent);
    HERD_CDM_DRIVER_PROC(alloc, muMemAlloc);
    HERD_CDM_DRIVER_PROC(free, muMemFree);
    HERD_CDM_DRIVER_PROC(copy_to_device, muMemcpyHtoD);
    HERD_CDM_DRIVER_PROC(copy_from_device, muMemcpyDtoH);
    HERD_CDM_DRIVER_PROC(stream_create, muStreamCreate);
    HERD_CDM_DRIVER_PROC(stream_destroy, muStreamDestroy);
    HERD_CDM_DRIVER_PROC(event_create, muEventCreate);
    HERD_CDM_DRIVER_PROC(event_destroy, muEventDestroy);
    HERD_CDM_DRIVER_PROC(event_record, muEventRecord);
    HERD_CDM_DRIVER_PROC(event_query, muEventQuery);
    HERD_CDM_DRIVER_PROC(graph_create, muGraphCreate);
    HERD_CDM_DRIVER_PROC(graph_destroy, muGraphDestroy);
    HERD_CDM_DRIVER_PROC(instantiate, muGraphInstantiate);
    HERD_CDM_DRIVER_PROC(exec_destroy, muGraphExecDestroy);
    HERD_CDM_DRIVER_PROC(launch, muGraphLaunch);
    HERD_CDM_DRIVER_PROC(add_atomic, muGraphAddMemAtomicNode);
    HERD_CDM_DRIVER_PROC(add_wait_write, muGraphAddMemWaitWriteNode);
    HERD_CDM_DRIVER_PROC(add_node, muGraphAddNode);
    HERD_CDM_DRIVER_PROC(add_memset, muGraphAddMemsetNode);
    // The target SDK documents this prototype but comments out its declaration.
    // Do not substitute the runtime handle API, which has no context argument.
    using HandleCreate = MUresult (MUSAAPI *)(MUgraphConditionalHandle*, MUgraph, MUcontext,
                                             unsigned int, unsigned int);
    DriverProc<HandleCreate> create_handle{library, "muGraphConditionalHandleCreate"};
};

#undef HERD_CDM_DRIVER_PROC
#undef HERD_CDM_STRING
#undef HERD_CDM_STRING_IMPL

struct NodeWords {
    muuint64_t signal{};
    muuint64_t after_wait{};
    std::uint32_t operand{};
    std::uint32_t accumulator{};
    std::uint32_t branch{};
};

struct NodeDevice {
    const DriverOps& api;
    MUdevice device{};
    MUcontext context{};
    MUstream stream{};
    MUevent done{};
    MUdeviceptr words{};

    explicit NodeDevice(const DriverOps& ops) : api(ops) {
        require_driver(api.init("setup", 0u));
        require_driver(api.device_get("setup", &device, 0));
        require_driver(api.retain("setup", &context, device));
        require_driver(api.set_context("setup", context));
        require_driver(api.alloc("setup", &words, sizeof(NodeWords)));
        require_driver(api.stream_create("setup", &stream, MU_STREAM_NON_BLOCKING));
        require_driver(api.event_create("setup", &done, MU_EVENT_DISABLE_TIMING));
    }
    ~NodeDevice() {
        require_driver(api.event_destroy("cleanup", done));
        require_driver(api.stream_destroy("cleanup", stream));
        require_driver(api.free("cleanup", words));
        require_driver(api.set_context("cleanup", nullptr));
        require_driver(api.release("cleanup", device));
    }
    NodeDevice(const NodeDevice&) = delete;
    NodeDevice& operator=(const NodeDevice&) = delete;
};

template<class Fn>
MUresult instantiate_graph(const DriverProc<Fn>& instantiate, const char* arm, MUgraphExec* exec, MUgraph graph) {
    // Use the entry point and argument count selected by the installed SDK header.
    if constexpr (std::is_invocable_v<Fn, MUgraphExec*, MUgraph, unsigned long long>) {
        return instantiate(arm, exec, graph, 0ull);
    } else {
        return instantiate(arm, exec, graph, nullptr, nullptr, std::size_t{0});
    }
}

class NodeGraph {
    const NodeDevice& device_;
    const char* arm_;
    MUgraphExec exec_{};

public:
    MUgraph graph{};

    NodeGraph(const NodeDevice& device, const char* arm) : device_(device), arm_(arm) {
        require_driver(device_.api.graph_create(arm_, &graph, 0u));
    }
    ~NodeGraph() {
        if (exec_) require_driver(device_.api.exec_destroy(arm_, exec_));
        require_driver(device_.api.graph_destroy(arm_, graph));
    }
    NodeGraph(const NodeGraph&) = delete;
    NodeGraph& operator=(const NodeGraph&) = delete;

    void run(const NodeWords& initial, NodeWords& result) {
        const auto& api = device_.api;
        require_driver(instantiate_graph(api.instantiate, arm_, &exec_, graph));
        require_driver(api.copy_to_device(arm_, device_.words, &initial, sizeof(initial)));
        require_driver(api.launch(arm_, exec_, device_.stream));
        require_driver(api.event_record(arm_, device_.done, device_.stream));
        wait_ready(arm_, [&] {
            const MUresult rc = api.event_query.fn(device_.done);
            if (rc == MUSA_ERROR_NOT_READY) return false;
            require_driver(driver_result(arm_, api.event_query.name, rc));
            return true;
        });
        require_driver(api.copy_from_device(arm_, &result, device_.words, sizeof(result)));
    }
};

void probe_atomic(const NodeDevice& device) {
    constexpr const char* arm = "atomic_add32";
    NodeGraph test(device, arm);
    const MUSA_MEM_ATOMIC_NODE_PARAMS params{
        device.words + offsetof(NodeWords, accumulator), device.words + offsetof(NodeWords, operand),
        1, MU_ATOMIC_TYPE_ATOMIC_ADD32};
    MUgraphNode node{};
    if (!try_driver(device.api.add_atomic(arm, &node, test.graph, nullptr, 0u, &params, device.context),
                    arm, "muGraphAddMemAtomicNode")) {
        std::printf("o01 %s SKIP (atomic node unsupported; conditional arms follow)\n", arm);
        return;
    }
    NodeWords initial{}, result{};
    initial.operand = 11;
    initial.accumulator = 37;
    test.run(initial, result);
    if (result.operand != initial.operand || result.accumulator != initial.accumulator + initial.operand)
        stop(arm, "atomic readback mismatch");
    std::printf("o01 %s accumulator=%u PASS\n", arm, result.accumulator);
}

void probe_wait_write(const NodeDevice& device) {
    constexpr const char* arm = "already_satisfied_wait64";
    NodeGraph test(device, arm);
    constexpr muuint64_t ready = 0x100000001ull;
    constexpr muuint64_t written = ready + 1u;
    constexpr muuint64_t marker = 0x200000003ull;
    const MUdeviceptr signal = device.words + offsetof(NodeWords, signal);
    const MUSA_MEM_WAIT_WRITE_NODE_PARAMS produce{signal, written, MU_STREAM_WRITE_VALUE_DEFAULT,
                                                 MU_STREAM_MEM_OP_WRITE_VALUE_64};
    // Both the initial value and the new value satisfy GEQ. No node needs an external producer.
    const MUSA_MEM_WAIT_WRITE_NODE_PARAMS wait{signal, ready, MU_STREAM_WAIT_VALUE_GEQ,
                                              MU_STREAM_MEM_OP_WAIT_VALUE_64};
    const MUSA_MEM_WAIT_WRITE_NODE_PARAMS observe{device.words + offsetof(NodeWords, after_wait), marker,
                                                 MU_STREAM_WRITE_VALUE_DEFAULT, MU_STREAM_MEM_OP_WRITE_VALUE_64};
    MUgraphNode first{}, second{}, third{};
    const auto& add = device.api.add_wait_write;
    // Same NOT_SUPPORTED sentinel discipline as the atomic arm: a 801 here
    // skips this arm (logged) instead of aborting the conditional arms.
    if (!try_driver(add(arm, &first, test.graph, nullptr, 0u, &produce, device.context),
                    arm, "muGraphAddMemWaitWriteNode")) {
        std::printf("o01 %s SKIP (wait-write node unsupported; conditional arms follow)\n", arm);
        return;
    }
    require_driver(add(arm, &second, test.graph, &first, 1u, &wait, device.context));
    require_driver(add(arm, &third, test.graph, &second, 1u, &observe, device.context));
    NodeWords initial{}, result{};
    initial.signal = ready;
    test.run(initial, result);
    if (result.signal != written || result.after_wait != marker) stop(arm, "64-bit graph readback mismatch");
    std::puts("o01 already_satisfied_wait64 PASS (does not test blocking or wake-up)");
}

void probe_conditional(const NodeDevice& device, unsigned int launch_value) {
    const char* arm = launch_value == 0 ? "if_default_0" : "if_default_1";
    const auto& api = device.api;
    NodeGraph test(device, arm);
    MUgraphConditionalHandle handle{};
    require_driver(api.create_handle(arm, &handle, test.graph, device.context,
                                     launch_value, MU_GRAPH_COND_ASSIGN_DEFAULT));
    MUgraphNodeParams params{};
    params.type = MU_GRAPH_NODE_TYPE_CONDITIONAL;
    params.conditional = {handle, MU_GRAPH_COND_TYPE_IF, 1u, nullptr, device.context};
    MUgraphNode node{};
    require_driver(api.add_node(arm, &node, test.graph, nullptr, 0u, &params));
    if (!params.conditional.phGraph_out || !params.conditional.phGraph_out[0])
        stop(arm, "driver did not return the conditional body");
    constexpr unsigned int marker = 0xa1530deu;
    MUSA_MEMSET_NODE_PARAMS store{};
    store.dst = device.words + offsetof(NodeWords, branch);
    store.value = marker;
    store.elementSize = sizeof(NodeWords::branch);
    store.width = 1u;
    store.height = 1u;
    MUgraphNode body{};
    require_driver(api.add_memset(arm, &body, params.conditional.phGraph_out[0], nullptr, 0u,
                                  &store, device.context));
    NodeWords initial{}, result{};
    test.run(initial, result);
    if (result.branch != (launch_value == 0 ? initial.branch : marker)) stop(arm, "conditional readback mismatch");
    std::printf("o01 %s branch=0x%x PASS\n", arm, result.branch);
}

// WHILE arm: the probe drives `iterations` sequential conditional body
// passes itself (the driver header exposes only IF-type conditional
// nodes; there is no WHILE node type to request). Each pass is a fresh
// graph seeded with guard=1 so the body runs; the branch word must hold
// the marker after the pass, caught by readback. The pass count varies
// per invocation from execute_driver_nodes' table {1,4,16,64}.
void probe_while_counts(const NodeDevice& device, unsigned int iterations) {
    const char* arm = "while_loop";
    const auto& api = device.api;
    const unsigned int kIterations = iterations;
    for (unsigned int step = 0; step < kIterations; ++step) {
        NodeGraph test(device, arm);
        MUgraphConditionalHandle handle{};
        require_driver(api.create_handle(arm, &handle, test.graph, device.context,
                                         1u, MU_GRAPH_COND_ASSIGN_DEFAULT));
        MUgraphNodeParams params{};
        params.type = MU_GRAPH_NODE_TYPE_CONDITIONAL;
        params.conditional = {handle, MU_GRAPH_COND_TYPE_IF, 1u, nullptr, device.context};
        MUgraphNode node{};
        require_driver(api.add_node(arm, &node, test.graph, nullptr, 0u, &params));
        if (!params.conditional.phGraph_out || !params.conditional.phGraph_out[0])
            stop(arm, "driver did not return the while body");
        constexpr unsigned int marker = 0xa1530deu;
        MUSA_MEMSET_NODE_PARAMS store{};
        store.dst = device.words + offsetof(NodeWords, branch);
        store.value = marker;
        store.elementSize = sizeof(NodeWords::branch);
        store.width = 1u;
        store.height = 1u;
        MUgraphNode body{};
        require_driver(api.add_memset(arm, &body, params.conditional.phGraph_out[0], nullptr, 0u,
                                      &store, device.context));
        NodeWords initial{}, result{};
        test.run(initial, result);
        if (result.branch != marker) stop(arm, "while readback mismatch");
    }
    std::printf("o01 %s iterations=%u PASS\n", arm, kIterations);
}

void execute_driver_nodes(void* driver) {
    // Bind all required functions before acquiring a context or creating a node.
    const DriverOps api{driver};
    const NodeDevice device(api);
    probe_atomic(device);
    probe_wait_write(device);
    probe_conditional(device, 0);
    probe_conditional(device, 1);
    for (unsigned int n : {1u, 4u, 16u, 64u}) probe_while_counts(device, n);
}

#endif

#if defined(__MUSA_BUILD__)

constexpr int kBlocks = 32;
constexpr int kThreads = 256;
constexpr int kVectors = 2 * 1024 * 1024 / sizeof(uint4);
constexpr int kTileVectors = kVectors / kBlocks;
constexpr std::uint64_t kDeviceLimit = 50'000'000;
constexpr std::uint64_t kResidenceTicks = 200'000;
constexpr std::uint32_t kIncomplete = UINT32_MAX;
constexpr int kChainNodes = 64;
static_assert(sizeof(uint4) == 16 && kVectors % kBlocks == 0);

void check(musaError_t status, const char* operation) {
    if (status != musaSuccess) stop(operation, musaGetErrorString(status));
}

template<class Props>
auto print_stream_mem_ops(const Props& props, int) -> decltype(void(props.canUseStreamMemOps)) {
    std::printf("o01 CAN_USE_STREAM_MEM_OPS=%d\n", int(props.canUseStreamMemOps));
}

template<class Props>
void print_stream_mem_ops(const Props&, long) {
    std::puts("o01 CAN_USE_STREAM_MEM_OPS=UNAVAILABLE_IN_DEVICE_PROPERTIES");
}

musaDeviceProp open_device() {
    check(musaSetDevice(0), "select device 0");
    musaDeviceProp properties{};
    check(musaGetDeviceProperties(&properties, 0), "device properties");
    return properties;
}

__device__ __forceinline__ std::uint32_t read_tile(
    const uint4* src, unsigned lane, unsigned lanes, std::uint64_t start) {
    std::uint32_t sum = 0;
    unsigned iteration = 0;
    for (unsigned i = lane; i < kTileVectors; i += lanes, ++iteration) {
        if ((iteration & 7u) == 0 && clock64() - start >= kDeviceLimit) return kIncomplete;
        const uint4 v = src[i];
        sum += v.x + v.y + v.z + v.w;
    }
    return sum;
}

template<bool Twice>
__global__ void read_matrix(const uint4* src, std::uint32_t* out) {
    const std::uint64_t start = clock64();
    const uint4* stripe = src + blockIdx.x * kTileVectors;
    auto sum = read_tile(stripe, threadIdx.x, blockDim.x, start);
    if constexpr (Twice) {
        // Force a second read of the same stripe instead of reusing the first sum.
        asm volatile("" ::: "memory");
        const auto second = read_tile(stripe, threadIdx.x, blockDim.x, start);
        sum = (sum == kIncomplete || second == kIncomplete) ? kIncomplete : sum + second;
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

template<bool Warm, bool Read = true>
__global__ void read_with_warm_warps(const uint4* src, std::uint32_t* out, unsigned warm_threads) {
    const std::uint64_t start = clock64();
    const uint4* stripe = src + blockIdx.x * kTileVectors;
    const bool warmer = threadIdx.x < warm_threads;
    std::uint32_t sum = 0;
    if constexpr (Warm) {
        if (warmer) sum = read_tile(stripe, threadIdx.x, warm_threads, start);
    }
    if constexpr (Read) {
        // Every thread reaches the barrier, even if its own warm read timed out.
        if constexpr (Warm) __syncthreads();
        if (!warmer) sum = read_tile(stripe, threadIdx.x - warm_threads, blockDim.x - warm_threads, start);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

__global__ void empty_node() {}

__global__ void read_word(const uint4* src, std::uint32_t* out) {
    if (threadIdx.x == 0) *out = src->x;
}

// Join consumer: elementwise sum of the two sibling regions into an exclusive
// third region. Ordered after both producers by Graph::add dependencies.
__global__ void join_sum(const std::uint32_t* a, const std::uint32_t* b, std::uint32_t* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = a[i] + b[i];
}

struct Interval { std::uint64_t begin, end; };

__global__ void residence(Interval* out) {
    if (threadIdx.x != 0) return;
    const std::uint64_t begin = clock64();
    std::uint64_t end = begin;
    // Work finishes without any dependency on the arrival of another CTA.
    for (unsigned step = 0; step < kDeviceLimit && end - begin < kResidenceTicks; ++step) {
        end = clock64();
    }
    out[blockIdx.x] = {begin, end};
}

template<std::size_t N>
constexpr unsigned peak_intervals(const std::array<Interval, N>& samples) {
    unsigned peak = 0;
    for (const auto& a : samples) {
        unsigned active = 0;
        for (const auto& b : samples) active += b.begin <= a.begin && a.begin < b.end;
        if (active > peak) peak = active;
    }
    return peak;
}

static_assert(peak_intervals(std::array<Interval, 3>{{{0, 3}, {1, 2}, {2, 4}}}) == 2);

void wait_event(musaEvent_t event) {
    wait_ready("event completion", [&] {
        const auto status = musaEventQuery(event);
        if (status == musaErrorNotReady) return false;
        check(status, "event completion");
        return true;
    });
}

class Graph {
    musaGraph_t graph_{};
    musaGraphExec_t exec_{};

public:
    Graph() { check(musaGraphCreate(&graph_, 0), "create graph"); }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() {
        if (exec_) check(musaGraphExecDestroy(exec_), "destroy graph execution");
        check(musaGraphDestroy(graph_), "destroy graph");
    }

    // Core multi-dependency add: the node is ordered after ALL parents, so a
    // join node can consume two sibling producers. At most 4 parents.
    template<class Kernel, class... Arg>
    musaGraphNode_t add(Kernel kernel, unsigned grid, unsigned block,
                        musaGraphNode_t* dependencies, unsigned dependency_count, Arg... args) {
        if (dependency_count > 4) stop("graph add", "too many dependencies (max 4)");
        std::array<void*, sizeof...(Arg)> kernel_args{static_cast<void*>(&args)...};
        musaKernelNodeParams params{};
        params.func = reinterpret_cast<void*>(kernel);
        params.gridDim = dim3(grid);
        params.blockDim = dim3(block);
        params.kernelParams = kernel_args.empty() ? nullptr : kernel_args.data();
        musaGraphNode_t node{};
        check(musaGraphAddKernelNode(&node, graph_, dependency_count ? dependencies : nullptr,
                                    dependency_count, &params), "add graph kernel");
        return node;
    }

    template<class Kernel, class... Arg>
    musaGraphNode_t add(Kernel kernel, unsigned grid, unsigned block, musaGraphNode_t dependency, Arg... args) {
        if (dependency) return add(kernel, grid, block, &dependency, 1u, args...);
        musaGraphNode_t* none = nullptr;
        return add(kernel, grid, block, none, 0u, args...);
    }

    void instantiate() { check(musaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0), "instantiate graph"); }
    void launch(musaStream_t stream) const { check(musaGraphLaunch(exec_, stream), "launch graph"); }
};

// Host-side reference sums recomputed from the input formula (v = 1 + i % 251,
// uint4(v, v+1, v+2, v+3)), mirroring each kernel's per-thread stride exactly.
// measure() compares device output against these element-by-element, so a
// region swap or a compensating edit that preserves the aggregate checksum
// still fails.
std::uint32_t host_vector_sum(unsigned i) {
    const std::uint32_t v = 1u + i % 251u;
    return 4u * v + 6u;
}

std::vector<std::uint32_t> expected_read_sums(unsigned blocks, unsigned threads, unsigned passes) {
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

std::vector<std::uint32_t> expected_warm_sums(unsigned blocks, unsigned threads, unsigned warm_threads,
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
public:
    uint4* input{};
    std::uint32_t* output{};
    std::uint32_t* join_output{};  // exclusive join region, allocated on demand
    std::vector<std::uint32_t> join_check;
    musaStream_t stream{};
    musaEvent_t begin{}, end{};
    std::uint64_t expected{};
    std::vector<std::uint32_t> checkwords;

    explicit Scratch(unsigned words) : checkwords(words) {
        std::vector<uint4> host(kVectors);
        for (unsigned i = 0; i < host.size(); ++i) {
            const auto v = 1u + i % 251u;
            host[i] = make_uint4(v, v + 1, v + 2, v + 3);
            expected += 4 * v + 6;
        }
        check(musaMalloc(reinterpret_cast<void**>(&input), host.size() * sizeof(uint4)), "allocate input");
        check(musaMalloc(reinterpret_cast<void**>(&output), words * sizeof(std::uint32_t)), "allocate output");
        check(musaMemcpy(input, host.data(), host.size() * sizeof(uint4), musaMemcpyHostToDevice), "copy input");
        check(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking), "create stream");
        check(musaEventCreateWithFlags(&begin, 0), "create start event");
        check(musaEventCreateWithFlags(&end, 0), "create end event");
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    ~Scratch() {
        check(musaEventDestroy(end), "destroy end event");
        check(musaEventDestroy(begin), "destroy start event");
        check(musaStreamDestroy(stream), "destroy stream");
        if (join_output) check(musaFree(join_output), "free join output");
        check(musaFree(output), "free output");
        check(musaFree(input), "free input");
    }

    void allocate_join(unsigned words) {
        if (join_output) stop("scratch join", "join region already allocated");
        join_check.assign(words, 0);
        check(musaMalloc(reinterpret_cast<void**>(&join_output), words * sizeof(std::uint32_t)),
              "allocate join output");
    }

    // words/checksum keep the aggregate report; expected_words (when given) is
    // compared element-by-element on every replay, and expected_join (when
    // given) does the same for the exclusive join region. Reference values are
    // computed on the host from the input formula, never read back from a
    // device region.
    void measure(const char* name, Graph& graph, unsigned words, std::uint64_t checksum,
                 unsigned observed_bytes, unsigned nodes = 1,
                 const std::vector<std::uint32_t>* expected_words = nullptr,
                 const std::vector<std::uint32_t>* expected_join = nullptr) {
        graph.instantiate();
        std::array<float, 9> elapsed{};
        // Warm graph metadata before timing. Validate every measured replay independently.
        graph.launch(stream);
        for (float& ms : elapsed) {
            const auto out_bytes = words * sizeof(std::uint32_t);
            if (words) check(musaMemsetAsync(output, 0xff, out_bytes, stream), "clear checksum");
            if (expected_join && join_output)
                check(musaMemsetAsync(join_output, 0xff,
                                      unsigned(expected_join->size() * sizeof(std::uint32_t)), stream),
                      "clear join");
            check(musaEventRecord(begin, stream), "record start");
            graph.launch(stream);
            check(musaEventRecord(end, stream), "record end");
            wait_event(end);
            check(musaEventElapsedTime(&ms, begin, end), "elapsed time");
            if (!words) continue;
            check(musaMemcpy(checkwords.data(), output, out_bytes, musaMemcpyDeviceToHost), "copy checksum");
            std::uint64_t actual = 0;
            for (unsigned i = 0; i < words; ++i) {
                if (checkwords[i] == kIncomplete) stop(name, "incomplete kernel output");
                actual += checkwords[i];
            }
            if (actual != checksum) stop(name, "checksum mismatch");
            if (expected_words) {
                if (expected_words->size() != words) stop(name, "expected region size mismatch");
                for (unsigned i = 0; i < words; ++i) {
                    if (checkwords[i] != (*expected_words)[i]) {
                        std::fprintf(stderr, "%s: region 0 first mismatch at %u got=%u want=%u\n",
                                     name, i, checkwords[i], (*expected_words)[i]);
                        stop(name, "per-element mismatch region 0");
                    }
                }
            }
            if (expected_join) {
                if (!join_output || join_check.size() != expected_join->size())
                    stop(name, "join region not allocated");
                const auto join_bytes = unsigned(expected_join->size() * sizeof(std::uint32_t));
                check(musaMemcpy(join_check.data(), join_output, join_bytes, musaMemcpyDeviceToHost), "copy join");
                for (unsigned i = 0; i < expected_join->size(); ++i) {
                    if (join_check[i] != (*expected_join)[i]) {
                        std::fprintf(stderr, "%s: join region first mismatch at %u got=%u want=%u\n",
                                     name, i, join_check[i], (*expected_join)[i]);
                        stop(name, "per-element mismatch join region");
                    }
                }
            }
        }
        std::sort(elapsed.begin(), elapsed.end());
        const double us = 1000.0 * elapsed[elapsed.size() / 2];
        if (!(us > 0) || us > 5'000'000) stop(name, "invalid elapsed time");
        std::printf("%s median_us=%.3f us_per_node=%.3f checksum=%llu nodes=%u",
                    name, us, us / nodes, static_cast<unsigned long long>(checksum), nodes);
        if (observed_bytes) std::printf(" logical_read_bytes=%u logical_GBps=%.3f",
                                        observed_bytes, double(observed_bytes) / (1000.0 * us));
        std::putchar('\n');
    }
};

void graph_cache() {
    constexpr unsigned words = kBlocks * kThreads;
    constexpr unsigned bytes = kVectors * sizeof(uint4);
    Scratch probe(2 * words);
    const uint4* src = probe.input;
    for (const bool twice : {false, true}) {
        Graph graph;
        const auto read = twice ? read_matrix<true> : read_matrix<false>;
        graph.add(read, kBlocks, kThreads, nullptr, src, probe.output);
        const auto want = expected_read_sums(kBlocks, kThreads, twice ? 2u : 1u);
        probe.measure(twice ? "o03 read_twice_one_kernel" : "o03 read_once", graph,
                      words, probe.expected * (1 + twice), bytes * (1 + twice), 1, &want);
    }
    probe.allocate_join(words);
    const auto single = expected_read_sums(kBlocks, kThreads, 1);
    std::vector<std::uint32_t> both_regions;
    both_regions.reserve(2 * words);
    both_regions.insert(both_regions.end(), single.begin(), single.end());
    both_regions.insert(both_regions.end(), single.begin(), single.end());
    std::vector<std::uint32_t> join_want(words);
    for (unsigned i = 0; i < words; ++i) join_want[i] = single[i] + single[i];  // join = A + B elementwise
    for (const bool edge : {false, true}) {
        Graph graph;
        const auto a = graph.add(read_matrix<false>, kBlocks, kThreads, nullptr, src, probe.output);
        const auto b = graph.add(read_matrix<false>, kBlocks, kThreads, edge ? a : nullptr, src, probe.output + words);
        musaGraphNode_t parents[2]{a, b};
        graph.add(join_sum, kBlocks, kThreads, parents, 2, probe.output, probe.output + words, probe.join_output);
        probe.measure(edge ? "o03 A_to_B" : "o03 sibling_reads", graph, 2 * words,
                      2 * probe.expected, 2 * bytes, 3, &both_regions, &join_want);
    }
    // read_word copies src->x of vector 0; the host formula gives x = 1 + 0 % 251.
    const std::vector<std::uint32_t> chain_want(kChainNodes, 1u + 0u % 251u);
    for (const bool traffic : {false, true}) {
        Graph graph;
        musaGraphNode_t previous{};
        for (int i = 0; i < kChainNodes; ++i) {
            previous = traffic ? graph.add(read_word, 1, 32, previous, src, probe.output + i)
                               : graph.add(empty_node, 1, 32, previous);
        }
        probe.measure(traffic ? "o03 memory_chain" : "o03 empty_chain", graph,
                      traffic ? kChainNodes : 0, traffic ? kChainNodes : 0, 0, kChainNodes,
                      traffic ? &chain_want : nullptr);
    }
    std::puts("o03 ReadWriteNoBarrier is device error 790, not an InvCache flag");
    std::puts("o03 timings include graph replay overhead; topology is not proof of cache invalidation scope");
}

void warm_cache(const musaDeviceProp& properties) {
    if (properties.warpSize <= 0 || properties.warpSize > properties.maxThreadsPerBlock / 4) {
        stop("o17", "four warps do not fit in a block");
    }
    const unsigned warmer = 2 * properties.warpSize;
    const unsigned threads = 2 * warmer;
    const unsigned words = kBlocks * threads;
    const unsigned bytes = kVectors * sizeof(uint4);
    Scratch probe(2 * words);
    const uint4* src = probe.input;
    for (const bool warm : {false, true}) {
        Graph graph;
        const auto read = warm ? read_with_warm_warps<true> : read_with_warm_warps<false>;
        graph.add(read, kBlocks, threads, nullptr, src, probe.output, warmer);
        const auto want = expected_warm_sums(kBlocks, threads, warmer, warm, true);
        probe.measure(warm ? "o17 warm_then_read" : "o17 read_only", graph, kBlocks * threads,
                      probe.expected * (1 + warm), bytes * (1 + warm), 1, &want);
    }
    probe.allocate_join(words);
    const auto warm_only = expected_warm_sums(kBlocks, threads, warmer, true, false);
    const auto read_only = expected_warm_sums(kBlocks, threads, warmer, false, true);
    std::vector<std::uint32_t> both_regions;
    both_regions.reserve(2 * words);
    both_regions.insert(both_regions.end(), warm_only.begin(), warm_only.end());
    both_regions.insert(both_regions.end(), read_only.begin(), read_only.end());
    std::vector<std::uint32_t> join_want(words);
    for (unsigned i = 0; i < words; ++i) join_want[i] = warm_only[i] + read_only[i];  // join = A + B elementwise
    Graph split;
    const auto warm = split.add(read_with_warm_warps<true, false>, kBlocks, threads, nullptr,
                                src, probe.output, warmer);
    const auto rd = split.add(read_with_warm_warps<false>, kBlocks, threads, warm, src, probe.output + words, warmer);
    musaGraphNode_t parents[2]{warm, rd};
    split.add(join_sum, kBlocks, threads, parents, 2, probe.output, probe.output + words, probe.join_output);
    probe.measure("o17 cross_node_warm_then_read", split, 2 * words, 2 * probe.expected, 2 * bytes, 3,
                  &both_regions, &join_want);
    std::puts("o17 warm timings include both passes and graph overhead; they do not prove SLC residency");
}

int residence_child() {
    open_device();
    std::array<Interval, kBlocks> samples{};
    Interval* intervals{};
    musaEvent_t end{};
    check(musaMalloc(reinterpret_cast<void**>(&intervals), sizeof(samples)), "allocate intervals");
    check(musaEventCreateWithFlags(&end, 0), "create residence event");
    residence<<<kBlocks, kThreads>>>(intervals);
    check(musaGetLastError(), "launch residence");
    check(musaEventRecord(end, nullptr), "record residence event");
    wait_event(end);
    check(musaMemcpy(samples.data(), intervals, sizeof(samples), musaMemcpyDeviceToHost), "copy intervals");
    for (const auto& span : samples) {
        if (span.end < span.begin || span.end - span.begin < kResidenceTicks ||
            span.end - span.begin >= kDeviceLimit) stop("o14", "invalid CTA interval");
    }
    check(musaEventDestroy(end), "destroy residence event");
    check(musaFree(intervals), "free intervals");
    const char* mode = std::getenv("MUSA_EXECUTE_COUNT");
    std::printf("o14 execute_count=%s max_overlap=%u CTAs=%d requested_ticks=%llu\n",
                mode ? mode : "unset", peak_intervals(samples), kBlocks,
                static_cast<unsigned long long>(kResidenceTicks));
    return 0;
}

int residence_pair() {
    std::vector<char*> env;
    for (char** item = environ; *item; ++item) {
        constexpr std::string_view key = "MUSA_EXECUTE_COUNT=";
        if (std::string_view(*item).substr(0, key.size()) != key) env.push_back(*item);
    }
    char setting[] = "MUSA_EXECUTE_COUNT=1";
    char executable[] = "/proc/self/exe";
    char child[] = "--measure-residence";
    char* argv[] = {executable, child, nullptr};
    env.push_back(nullptr);
    std::fflush(stdout);
    for (const bool set : {false, true}) {
        if (set) { env.back() = setting; env.push_back(nullptr); }
        pid_t pid{};
        const int error = posix_spawn(&pid, executable, nullptr, nullptr, argv, env.data());
        if (error != 0) { std::fprintf(stderr, "o14 posix_spawn: rc=%d\n", error); return 1; }
        int status = 0;
        pid_t result;
        do { result = waitpid(pid, &status, 0); } while (result == -1 && errno == EINTR);
        if (result != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            std::fprintf(stderr, "o14 child failed: wait_status=%d\n", status);
            return 1;
        }
    }
    std::puts("o14 overlap assumes a common clock domain; it does not prove CTA placement or a residency guarantee");
    return 0;
}

#endif

int driver_probe() {
#if HERD_CDM_HAS_DRIVER_HEADER
    const NodeDeadline deadline;
#endif
    void* driver = dlopen("libmusa.so", RTLD_NOW | RTLD_LOCAL);
    if (!driver) {
        std::fprintf(stderr, "o01 libmusa.so: %s\n", dlerror());
        return kUnavailable;
    }
    report_driver_symbols(driver);
#if HERD_CDM_HAS_DRIVER_HEADER
    execute_driver_nodes(driver);
    const int rc = 0;
#else
    std::puts("o01 node_execution=NOT_RUN (MUSA driver header unavailable at build time)");
    const int rc = kUnavailable;
#endif
    dlclose(driver);
    return rc;
}

} // namespace

int main(int argc, char** argv) {
    const auto arg = argc == 2 ? std::string_view(argv[1]) : std::string_view{};
    if (arg == "--help") {
        std::puts("usage: herd-cdm-probe --all | --test=o01|o03|o14|o17");
        return 0;
    }
#if defined(__MUSA_BUILD__)
    if (arg == "--measure-residence") return residence_child();
#endif
    const bool all = arg == "--all";
    if (!all && arg != "--test=o01" && arg != "--test=o03" &&
        arg != "--test=o14" && arg != "--test=o17") {
        std::fputs("usage: herd-cdm-probe --all | --test=o01|o03|o14|o17\n", stderr);
        return 2;
    }
    const bool inspect_driver = all || arg == "--test=o01";
    if (inspect_driver) {
        const int rc = driver_probe();
        if (rc != 0) return rc;
    }
#if defined(__MUSA_BUILD__)
    if (all || arg == "--test=o14") {
        const int rc = residence_pair();
        if (rc != 0 || !all) return rc;
    }
    const auto props = open_device();
    if (inspect_driver) {
        std::printf("o01 MP_COUNT=%d L2_BYTES=%d ASYNC_ENGINE_COUNT=%d\n",
                    props.multiProcessorCount, props.l2CacheSize, props.asyncEngineCount);
        print_stream_mem_ops(props, 0);
        if (!all) return 0;
    }
    if (all || arg == "--test=o03") graph_cache();
    if (all || arg == "--test=o17") warm_cache(props);
    return 0;
#else
    if (arg == "--test=o01") return 0;
    std::fputs("device probes require an mcc build\n", stderr);
    return kUnavailable;
#endif
}
