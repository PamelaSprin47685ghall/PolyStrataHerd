// The binding rules are a pure function, so they are checked without a card.
// What matters here is the one failure this feature must not have: a binding
// that installs and then writes rows the consumer attributes to the wrong
// position. Each check below is a condition that would produce exactly that.
#include <dflash2/graph_capture.hpp>

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

}  // namespace

int main() {
    using namespace herd::dflash2;

    float* const storage = reinterpret_cast<float*>(uintptr_t(0x1000));
    TapTag* const tags = reinterpret_cast<TapTag*>(uintptr_t(0x2000));
    uint32_t* const status = reinterpret_cast<uint32_t*>(uintptr_t(0x3000));
    uint64_t* const epoch = reinterpret_cast<uint64_t*>(uintptr_t(0x4000));

    GraphBinding good;
    good.storage = storage;
    good.tags = tags;
    good.status = status;
    good.epoch = epoch;
    good.capacity = 64;

    // The ordinary binding and a call inside the ring.
    expect(check_binding(good, 1) == GraphBindingError::none, "one row serves a graph");
    expect(check_binding(good, 64) == GraphBindingError::none, "a full ring is legal");

    // Every null is refused: a graph node with a null destination is a fault the
    // driver reports long after the recording decided to say nothing.
    {
        GraphBinding b = good;
        b.storage = nullptr;
        expect(check_binding(b, 1) == GraphBindingError::no_storage, "no storage is refused");
        b = good;
        b.tags = nullptr;
        expect(check_binding(b, 1) == GraphBindingError::no_storage, "no tags is refused");
        b = good;
        b.status = nullptr;
        expect(check_binding(b, 1) == GraphBindingError::no_storage, "no status is refused");
        b = good;
        b.epoch = nullptr;
        expect(check_binding(b, 1) == GraphBindingError::no_storage, "no epoch is refused");
    }

    // Capacity is the ring the slot is taken modulo; zero would divide by zero on
    // the device, which is a crash the host check can prevent.
    {
        GraphBinding b = good;
        b.capacity = 0;
        expect(check_binding(b, 1) == GraphBindingError::bad_capacity, "a zero ring is refused");
        b.capacity = -8;
        expect(check_binding(b, 1) == GraphBindingError::bad_capacity, "a negative ring is refused");
    }

    // A recording is keyed by the row count it was made for, so a call with more
    // rows than the ring holds would write a slot the key did not describe.
    {
        expect(check_binding(good, 0) == GraphBindingError::bad_rows, "no rows is refused");
        expect(check_binding(good, 65) == GraphBindingError::bad_rows, "one row past the ring is refused");
        expect(check_binding(good, 1000000) == GraphBindingError::bad_rows, "a wide call is refused");
    }

    // at_ is {position, turn(position)} per row. Any other stride reads a turn
    // value as a position and scatters rows to slots that no consumer asks for.
    {
        GraphBinding b = good;
        b.position_stride = 1;
        expect(check_binding(b, 1) == GraphBindingError::bad_stride, "stride 1 is refused");
        b.position_stride = 3;
        expect(check_binding(b, 1) == GraphBindingError::bad_stride, "stride 3 is refused");
        b.position_stride = 2;
        expect(check_binding(b, 1) == GraphBindingError::none, "stride 2 is the engine's layout");
    }

    // at_ is updated for replay, not for direct prompt execution. A direct
    // call must use its live host position even if at_ still has an old value.
    expect(graph_position(false, 42, 8) == GraphPosition::host, "direct prompt uses host position");
    expect(graph_position(true, 42, 8) == GraphPosition::device, "recording uses device positions");
    expect(graph_position(false, -1, 1) == GraphPosition::invalid, "negative direct position refused");
    expect(graph_position(false, std::numeric_limits<int64_t>::max(), 1) == GraphPosition::invalid,
           "overflowing direct window refused");
    expect(graph_position(true, 0, 0) == GraphPosition::invalid, "empty recording refused");

    // Existing recordings cannot be retrofitted with the capture node. Nor may a
    // live binding be replaced while its recordings still name the old buffers.
    expect(graph_install_error(false, false) == nullptr, "fresh engine can bind");
    expect(graph_install_error(true, false) != nullptr, "live binding cannot be replaced");
    expect(graph_install_error(false, true) != nullptr, "old graphs require a fresh engine");
    expect(graph_install_error(true, true) != nullptr, "live binding with graphs cannot be replaced");

    // A refusal always carries text: a fail-closed path that prints nothing is
    // indistinguishable from a feature that was off.
    for (int i = 0; i <= int(GraphBindingError::bad_stride); ++i)
        expect(binding_error_text(GraphBindingError(i))[0] != '\0', "every refusal has text");

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("herd.dflash2_graph_binding: all checks passed\n");
    return 0;
}
