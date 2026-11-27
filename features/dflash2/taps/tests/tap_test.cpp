// Functional tests for the DFlash2 target-hidden-state tap capture.
//
// The contract under test (dflash2/taps.hpp):
//   storage [position % capacity][8][2048] floats, tags [slot][8] TapTag.
//   positions == nullptr means position + row; otherwise positions[row*stride].
//   device_epoch, when non-null, is the epoch (the host argument is ignored).
//   A negative position sets kTapBadPosition; a non-increasing sequence sets
//   kTapBadOrder; an illegal row writes neither storage nor tag.
//   The status word is device memory that the caller zeroes first.
//
// The capture must be a plain kernel launch: these tests record it into a HIP
// graph, then replay that graph after changing the device positions and epoch.
// A tap that synchronizes, copies from the device on the host, or bakes the
// position into the recording fails here.
//
// These are the tests; the taps implementation is the library. Nothing here
// stands in for it.
#include <dflash2/taps.hpp>
#ifdef DFLASH2_GRAPH_WINDOW_TEST
#include <dflash2/graph_window_device.hpp>
#include <dflash2/ring_drain.hpp>
#endif

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using herd::dflash2::kTapBadOrder;
using herd::dflash2::kTapBadPosition;
using herd::dflash2::kTapLayers;
using herd::dflash2::kTapWidth;
using herd::dflash2::TapTag;

constexpr int W = kTapWidth;
constexpr int L = kTapLayers;
constexpr int kGuardF = 32;   // floats of guard before and after storage
constexpr int kGuardT = 4;    // TapTags of guard before and after tags
constexpr float kSentinelF = -999.0f;
constexpr int64_t kSentinelPos = -123;
constexpr uint64_t kSentinelEpoch = 0xDEADBEEFCAFEF00Dull;

int g_checks = 0;
int g_failures = 0;

void fail(const char* what, const std::string& detail) {
    ++g_failures;
    std::fprintf(stderr, "FAIL %s: %s\n", what, detail.c_str());
}

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) fail(what, "condition is false");
}

void check_eq(long long got, long long want, const char* what) {
    ++g_checks;
    if (got != want)
        fail(what, "got " + std::to_string(got) + ", want " + std::to_string(want));
}

void hip_ok(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "FATAL %s: %s\n", what, hipGetErrorString(status));
        std::exit(1);
    }
}

float row_value(int row, int c) { return float(row * 1000 + c) + 0.5f; }

// A fixture: capacity slots of 8 taps of 2048 floats, with guard bands on
// both sides of the storage and tag arrays.
struct Fixture {
    int capacity = 0;
    int max_rows = 0;
    std::vector<float> rows;
    std::vector<float> storage;
    std::vector<TapTag> tags;
    float* d_rows = nullptr;
    float* d_storage_base = nullptr;
    TapTag* d_tags_base = nullptr;
    int64_t* d_positions = nullptr;
    uint64_t* d_epoch = nullptr;
    uint32_t* d_status = nullptr;
    hipStream_t stream = nullptr;

    Fixture(int cap, int row_capacity, int position_capacity)
        : capacity(cap), max_rows(row_capacity),
          rows(size_t(row_capacity) * W),
          storage(size_t(kGuardF) + size_t(cap) * L * W + kGuardF, kSentinelF),
          tags(size_t(kGuardT) + size_t(cap) * L + kGuardT) {
        for (int r = 0; r < row_capacity; ++r)
            for (int c = 0; c < W; ++c) rows[size_t(r) * W + c] = row_value(r, c);
        for (auto& t : tags) { t.position = kSentinelPos; t.epoch = kSentinelEpoch; }
        hip_ok(hipMalloc(reinterpret_cast<void**>(&d_rows), rows.size() * sizeof(float)), "hipMalloc rows");
        hip_ok(hipMalloc(reinterpret_cast<void**>(&d_storage_base), storage.size() * sizeof(float)), "hipMalloc storage");
        hip_ok(hipMalloc(reinterpret_cast<void**>(&d_tags_base), tags.size() * sizeof(TapTag)), "hipMalloc tags");
        hip_ok(hipMalloc(reinterpret_cast<void**>(&d_positions),
                         size_t(position_capacity) * sizeof(int64_t)), "hipMalloc positions");
        hip_ok(hipMalloc(reinterpret_cast<void**>(&d_epoch), sizeof(uint64_t)), "hipMalloc epoch");
        hip_ok(hipMalloc(reinterpret_cast<void**>(&d_status), sizeof(uint32_t)), "hipMalloc status");
        hip_ok(hipStreamCreate(&stream), "hipStreamCreate");
        hip_ok(hipMemcpy(d_rows, rows.data(), rows.size() * sizeof(float), hipMemcpyHostToDevice), "upload rows");
        hip_ok(hipMemcpy(d_storage_base, storage.data(), storage.size() * sizeof(float), hipMemcpyHostToDevice),
               "upload storage");
        hip_ok(hipMemcpy(d_tags_base, tags.data(), tags.size() * sizeof(TapTag), hipMemcpyHostToDevice), "upload tags");
    }

    ~Fixture() {
        if (stream) (void) hipStreamDestroy(stream);
        if (d_rows) (void) hipFree(d_rows);
        if (d_storage_base) (void) hipFree(d_storage_base);
        if (d_tags_base) (void) hipFree(d_tags_base);
        if (d_positions) (void) hipFree(d_positions);
        if (d_epoch) (void) hipFree(d_epoch);
        if (d_status) (void) hipFree(d_status);
    }

    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;

    float* storage_base() { return storage.data() + kGuardF; }
    TapTag* tags_base() { return tags.data() + kGuardT; }
    float* d_storage() const { return d_storage_base + kGuardF; }
    TapTag* d_tags() const { return d_tags_base + kGuardT; }

    // Zero the device status, run capture_tap once and read everything back.
    uint32_t capture(int ordinal, int64_t position, const int64_t* device_positions, int stride,
                     int nrows, uint64_t epoch, const uint64_t* device_epoch) {
        check(nrows <= capacity, "nrows must not exceed capacity");
        hip_ok(hipMemsetAsync(d_status, 0, sizeof(uint32_t), stream), "zero status");
        herd::dflash2::capture_tap(d_rows, d_storage(), d_tags(), capacity, ordinal, position,
                                   device_positions, stride, nrows, epoch, device_epoch, d_status, stream);
        hip_ok(hipGetLastError(), "capture_tap launch");
        hip_ok(hipStreamSynchronize(stream), "capture tap");
        uint32_t status = 0;
        hip_ok(hipMemcpy(&status, d_status, sizeof(status), hipMemcpyDeviceToHost), "read status");
        sync_back();
        return status;
    }

    void sync_back() {
        hip_ok(hipMemcpy(storage.data(), d_storage_base, storage.size() * sizeof(float), hipMemcpyDeviceToHost),
               "download storage");
        hip_ok(hipMemcpy(tags.data(), d_tags_base, tags.size() * sizeof(TapTag), hipMemcpyDeviceToHost),
               "download tags");
    }

    void reset_device_arrays() {
        hip_ok(hipMemcpy(d_storage_base, storage.data(), storage.size() * sizeof(float), hipMemcpyHostToDevice),
               "reset storage");
        hip_ok(hipMemcpy(d_tags_base, tags.data(), tags.size() * sizeof(TapTag), hipMemcpyHostToDevice), "reset tags");
    }

    void upload_positions(const std::vector<int64_t>& values, int stride) {
        std::vector<int64_t> raw(values.size() * size_t(stride), 0);
        for (size_t i = 0; i < values.size(); ++i) raw[i * size_t(stride)] = values[i];
        hip_ok(hipMemcpy(d_positions, raw.data(), raw.size() * sizeof(int64_t), hipMemcpyHostToDevice),
               "upload positions");
    }

    void upload_epoch(uint64_t value) {
        hip_ok(hipMemcpy(d_epoch, &value, sizeof(value), hipMemcpyHostToDevice), "upload epoch");
    }

    void expect_slot_written(int slot, int tap_index, int row, int64_t pos, uint64_t epoch, const char* what) {
        const TapTag& tag = tags_base()[size_t(slot) * L + tap_index];
        check_eq(tag.position, pos, (std::string(what) + " tag position").c_str());
        ++g_checks;
        if (tag.epoch != epoch) fail(what, "tag epoch mismatch");
        const float* got = storage_base() + (size_t(slot) * L + tap_index) * W;
        bool same = true;
        for (int c = 0; c < W; ++c) same = same && got[c] == rows[size_t(row) * W + c];
        check(same, (std::string(what) + " storage payload").c_str());
    }

    void expect_slot_untouched(int slot, int tap_index, const char* what) {
        const TapTag& tag = tags_base()[size_t(slot) * L + tap_index];
        check_eq(tag.position, kSentinelPos, (std::string(what) + " tag must stay untouched").c_str());
        ++g_checks;
        if (tag.epoch != kSentinelEpoch) fail(what, "untouched tag epoch changed");
        const float* got = storage_base() + (size_t(slot) * L + tap_index) * W;
        bool same = true;
        for (int c = 0; c < W; ++c) same = same && got[c] == kSentinelF;
        check(same, (std::string(what) + " storage must stay untouched").c_str());
    }

    void expect_guards(const char* what) {
        bool ok = true;
        for (int i = 0; i < kGuardF; ++i)
            ok = ok && storage[size_t(i)] == kSentinelF &&
                 storage[storage.size() - 1 - size_t(i)] == kSentinelF;
        for (int i = 0; i < kGuardT; ++i)
            ok = ok && tags[size_t(i)].position == kSentinelPos &&
                 tags[tags.size() - 1 - size_t(i)].position == kSentinelPos;
        check(ok, (std::string(what) + " guard bands").c_str());
    }
};

void test_tap_index() {
    const int ordinals[8] = {2, 7, 12, 17, 23, 28, 33, 38};
    for (int i = 0; i < 8; ++i)
        check_eq(herd::dflash2::tap_index(ordinals[i]), i, "tap_index of a target layer");
    const int unknown[] = {-1, 0, 1, 3, 6, 8, 11, 13, 22, 39, 40, 1000,
                           std::numeric_limits<int>::min(), std::numeric_limits<int>::max()};
    for (int ordinal : unknown)
        check_eq(herd::dflash2::tap_index(ordinal), -1, "tap_index of an unknown layer");
}

void test_host_positions() {
    Fixture f(6, 3, 1);
    // Position 4 with three rows wraps the six slots: 4, 5, 0.
    const uint32_t status = f.capture(12, 4, nullptr, 1, 3, 11, nullptr);
    check_eq(status, 0, "host positions status");
    f.expect_slot_written(4, 2, 0, 4, 11, "slot 4");
    f.expect_slot_written(5, 2, 1, 5, 11, "slot 5");
    f.expect_slot_written(0, 2, 2, 6, 11, "slot 0 wraps");
    // Other taps of the written slots and every other slot stay untouched.
    for (int tap = 0; tap < L; ++tap)
        if (tap != 2) f.expect_slot_untouched(4, tap, "other tap in slot 4");
    for (int slot = 1; slot <= 3; ++slot)
        for (int tap = 0; tap < L; ++tap) f.expect_slot_untouched(slot, tap, "unaddressed slot");
    f.expect_guards("host positions");
}

void test_device_positions_and_stride() {
    Fixture f(5, 3, 6);
    f.upload_positions({1, 3, 4}, 2);   // stride 2: every odd element is junk
    const uint32_t status = f.capture(28, 0, f.d_positions, 2, 3, 22, nullptr);
    check_eq(status, 0, "device positions status");
    f.expect_slot_written(1, 5, 0, 1, 22, "slot 1");
    f.expect_slot_written(3, 5, 1, 3, 22, "slot 3");
    f.expect_slot_written(4, 5, 2, 4, 22, "slot 4");
    f.expect_slot_untouched(0, 5, "unaddressed slot 0");
    f.expect_guards("device positions");
}

void test_device_epoch_overrides_host() {
    Fixture f(4, 2, 1);
    f.upload_epoch(77);
    const uint32_t status = f.capture(2, 0, nullptr, 1, 2, 5, f.d_epoch);
    check_eq(status, 0, "device epoch status");
    f.expect_slot_written(0, 0, 0, 0, 77, "device epoch slot 0");
    f.expect_slot_written(1, 0, 1, 1, 77, "device epoch slot 1");
}

void test_negative_position_is_rejected() {
    Fixture f(4, 3, 3);
    f.upload_positions({5, 6, -1}, 1);
    const uint32_t status = f.capture(2, 0, f.d_positions, 1, 3, 3, nullptr);
    check((status & kTapBadPosition) != 0, "negative position sets kTapBadPosition");
    // The whole batch is refused: not even the rows before the bad one write.
    for (int slot = 0; slot < 4; ++slot)
        f.expect_slot_untouched(slot, 0, "negative position writes no slot");
    f.expect_guards("negative position");
}

void test_out_of_order_position_is_rejected() {
    Fixture f(4, 3, 3);
    f.upload_positions({5, 4, 6}, 1);
    const uint32_t status = f.capture(7, 0, f.d_positions, 1, 3, 9, nullptr);
    check((status & kTapBadOrder) != 0, "decreasing position sets kTapBadOrder");
    // The whole batch is refused, so the higher rows do not write either.
    for (int slot = 0; slot < 4; ++slot)
        f.expect_slot_untouched(slot, 1, "out-of-order position writes no slot");
    f.expect_guards("out of order");
}

// A batch must fit wholly inside the ring: positions [0, capacity] span
// capacity+1 slots, so a repeated slot could race across blocks.
void test_span_must_be_smaller_than_capacity() {
    Fixture f(4, 2, 2);
    f.upload_positions({0, 4}, 1);
    const uint32_t status = f.capture(12, 0, f.d_positions, 1, 2, 3, nullptr);
    check((status & kTapBadOrder) != 0, "positions [0, capacity] set kTapBadOrder");
    for (int slot = 0; slot < 4; ++slot)
        f.expect_slot_untouched(slot, 2, "an over-wide span writes no slot");
    f.expect_guards("over-wide span");
}

void test_host_span_within_capacity_is_accepted() {
    Fixture f(4, 3, 1);
    const uint32_t status = f.capture(12, 2, nullptr, 1, 3, 3, nullptr);
    check_eq(status, 0, "host span 2..4 under capacity 4 is accepted");
    f.expect_slot_written(2, 2, 0, 2, 3, "slot 2");
    f.expect_slot_written(3, 2, 1, 3, 3, "slot 3");
    f.expect_slot_written(0, 2, 2, 4, 3, "slot 0 wraps inside the span");
    for (int slot = 1; slot < 2; ++slot)
        f.expect_slot_untouched(slot, 2, "slot outside the span");
    f.expect_guards("host span accepted");
}

void test_host_position_overflow_is_rejected() {
    Fixture f(4, 2, 1);
    bool refused = false;
    try { f.capture(12, std::numeric_limits<int64_t>::max() - 1, nullptr, 1, 2, 3, nullptr); }
    catch (const std::invalid_argument&) { refused = true; }
    check(refused, "host position+rows overflow is refused");
    for (int slot = 0; slot < 4; ++slot)
        f.expect_slot_untouched(slot, 2, "an overflowing batch writes no slot");
    f.expect_guards("host position overflow");
}

void test_multiple_taps_share_a_slot() {
    Fixture f(2, 1, 1);
    const uint32_t first = f.capture(7, 3, nullptr, 1, 1, 5, nullptr);
    check_eq(first, 0, "first tap status");
    f.expect_slot_written(1, 1, 0, 3, 5, "tap of layer 7");
    f.expect_slot_untouched(1, 0, "tap of layer 2 stays untouched");
    const uint32_t second = f.capture(38, 3, nullptr, 1, 1, 6, nullptr);
    check_eq(second, 0, "second tap status");
    f.expect_slot_written(1, 7, 0, 3, 6, "tap of layer 38");
    // The earlier tap in the same slot survives the later one.
    f.expect_slot_written(1, 1, 0, 3, 5, "tap of layer 7 survives");
    for (int tap = 0; tap < L; ++tap)
        if (tap != 1 && tap != 7) f.expect_slot_untouched(1, tap, "unwritten tap in a shared slot");
    f.expect_guards("multiple taps");
}

void test_graph_capture_and_replay() {
    Fixture f(8, 2, 2);
    f.upload_positions({13, 14}, 1);
    f.upload_epoch(7);
    hip_ok(hipMemset(f.d_status, 0, sizeof(uint32_t)), "zero status");

    hip_ok(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal), "begin capture");
    herd::dflash2::capture_tap(f.d_rows, f.d_storage(), f.d_tags(), f.capacity, 17, 0,
                               f.d_positions, 1, 2, 0, f.d_epoch, f.d_status, f.stream);
    hipGraph_t graph = nullptr;
    hip_ok(hipStreamEndCapture(f.stream, &graph), "end capture");
    check(graph != nullptr, "captured graph is non-null");
    hipGraphExec_t exec = nullptr;
    hip_ok(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");

    const auto replay = [&](const std::vector<int64_t>& positions, uint64_t epoch) {
        f.upload_positions(positions, 1);
        f.upload_epoch(epoch);
        hip_ok(hipMemsetAsync(f.d_status, 0, sizeof(uint32_t), f.stream), "zero status before replay");
        hip_ok(hipGraphLaunch(exec, f.stream), "graph launch");
        hip_ok(hipStreamSynchronize(f.stream), "graph synchronize");
        uint32_t status = 0;
        hip_ok(hipMemcpy(&status, f.d_status, sizeof(status), hipMemcpyDeviceToHost), "replay status");
        f.sync_back();
        return status;
    };

    check_eq(replay({13, 14}, 7), 0, "first replay status");
    f.expect_slot_written(5, 3, 0, 13, 7, "replay 1 slot 5");
    f.expect_slot_written(6, 3, 1, 14, 7, "replay 1 slot 6");

    // The recorded graph must read the device position and epoch again.
    check_eq(replay({15, 16}, 9), 0, "second replay status");
    f.expect_slot_written(7, 3, 0, 15, 9, "replay 2 slot 7");
    f.expect_slot_written(0, 3, 1, 16, 9, "replay 2 slot 0 wraps");
    f.expect_slot_written(5, 3, 0, 13, 7, "replay 1 payload survives replay 2");

    // A third replay returns to the earlier positions with a newer epoch.
    check_eq(replay({13, 14}, 11), 0, "third replay status");
    f.expect_slot_written(5, 3, 0, 13, 11, "replay 3 rewrites slot 5");
    f.expect_slot_written(6, 3, 1, 14, 11, "replay 3 rewrites slot 6");
    f.expect_guards("graph replay");

    hip_ok(hipGraphExecDestroy(exec), "destroy graph exec");
    hip_ok(hipGraphDestroy(graph), "destroy graph");
}

#ifdef DFLASH2_GRAPH_WINDOW_TEST
void test_graph_window_round_trip() {
    using namespace herd::dflash2;
    Fixture f(8, 2, 4);
    GraphBinding binding{f.d_storage(), f.d_tags(), f.d_status, f.d_epoch, 8, 2};
    GraphWindowDevice device(binding);
    PassiveCapture ring({f.d_storage(), f.d_tags(), 8, kTapLayers, kTapWidth});
    RingView ring_view{f.d_storage(), f.d_tags(), 8, 0};
    CommittedRows store(8);
    WindowCapture window(ring, ring_view, store, &drain_ring, f.stream, 41, device.control());
    constexpr int ordinals[] = {2, 7, 12, 17, 23, 28, 33, 38};

    hip_ok(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal), "window begin graph");
    for (int ordinal : ordinals)
        capture_tap(f.d_rows, f.d_storage(), f.d_tags(), 8, ordinal, 0, f.d_positions,
                    2, 2, 0, f.d_epoch, f.d_status, f.stream);
    hipGraph_t graph = nullptr;
    hip_ok(hipStreamEndCapture(f.stream, &graph), "window end graph");
    hipGraphExec_t exec = nullptr;
    hip_ok(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "window instantiate graph");

    std::string why;
    const auto round = [&](int64_t first, uint64_t epoch, int kept) {
        f.upload_positions({first, first + 1}, 2);
        if (!window.arm(first, 2, epoch, &why)) {
            fail("window arm", why);
            return;
        }
        hip_ok(hipGraphLaunch(exec, f.stream), "window graph launch");
        if (!window.commit(kept, &why)) fail("window commit", why);
    };
    round(6, 7, 2);
    // A recorded graph replayed after commit must not touch ring data or status.
    f.upload_positions({3, 3}, 2); // invalid even if position validation runs
    hip_ok(hipGraphLaunch(exec, f.stream), "disarmed graph launch");
    hip_ok(hipStreamSynchronize(f.stream), "disarmed graph synchronize");
    f.sync_back();
    for (int tap = 0; tap < L; ++tap)
        f.expect_slot_untouched(3, tap, "disarmed graph cannot write");
    uint32_t disarmed_status = 1;
    hip_ok(hipMemcpy(&disarmed_status, f.d_status, sizeof(disarmed_status), hipMemcpyDeviceToHost),
           "read disarmed status");
    check_eq(disarmed_status, 0, "disarmed graph does not set status");
    // Explicit abandonment disables the same recorded graph.
    if (!window.arm(3, 2, 8, &why)) fail("abandoned window arm", why);
    window.disarm();
    f.upload_positions({3, 4}, 2);
    hip_ok(hipGraphLaunch(exec, f.stream), "abandoned graph launch");
    hip_ok(hipStreamSynchronize(f.stream), "abandoned graph synchronize");
    f.sync_back();
    for (int tap = 0; tap < L; ++tap)
        f.expect_slot_untouched(3, tap, "abandoned graph cannot write");
    round(8, 9, 1);
    check_eq(store.rows(), 3, "graph window stores only accepted rows");
    const PrefixContext view = store.view(9);
    check_eq(view.rows, 3, "graph window exposes contiguous accepted prefix");
    if (view.rows == 3) {
        for (int row = 0; row < 3; ++row) {
            check_eq(view.positions[row], 6 + row, "graph window position");
            for (int tap = 0; tap < kTapLayers; ++tap) {
                const float* actual = view.features + (size_t(row) * L + size_t(tap)) * W;
                for (int h : {0, 1, W - 1})
                    check(actual[h] == row_value(row == 1 ? 1 : 0, h), "graph window payload");
            }
        }
    }

    f.upload_positions({10, 10}, 2);
    if (!window.arm(10, 2, 10, &why)) fail("invalid window arm", why);
    hip_ok(hipGraphLaunch(exec, f.stream), "invalid graph launch");
    check(!window.commit(2, &why), "invalid device positions refuse commit");
    check(why.find("device capture status") != std::string::npos, "device status explains refusal");
    check_eq(store.rows(), 3, "invalid graph leaves accepted history unchanged");
    hip_ok(hipGraphExecDestroy(exec), "window destroy exec");
    hip_ok(hipGraphDestroy(graph), "window destroy graph");
}
#endif

}  // namespace

int main() {
    int devices = 0;
    const hipError_t probe = hipGetDeviceCount(&devices);
    if (probe != hipSuccess || devices <= 0) {
        std::fprintf(stderr, "no HIP device: skipping tap tests\n");
        return 77;
    }
    hip_ok(hipSetDevice(0), "hipSetDevice");

    test_tap_index();
    std::printf("tap_index: %s\n", g_failures ? "FAILED" : "ok");
    test_host_positions();
    test_device_positions_and_stride();
    test_device_epoch_overrides_host();
    test_negative_position_is_rejected();
    test_out_of_order_position_is_rejected();
    test_span_must_be_smaller_than_capacity();
    test_host_span_within_capacity_is_accepted();
    test_host_position_overflow_is_rejected();
    test_multiple_taps_share_a_slot();
    test_graph_capture_and_replay();
#ifdef DFLASH2_GRAPH_WINDOW_TEST
    test_graph_window_round_trip();
#endif

    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures) {
        std::fprintf(stderr, "dflash2 tap tests FAILED\n");
        return 1;
    }
    std::printf("dflash2 tap tests passed\n");
    return 0;
}
