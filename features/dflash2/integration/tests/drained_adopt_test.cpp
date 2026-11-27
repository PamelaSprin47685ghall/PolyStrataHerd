// The drained-window adapter: the reduction of eight tap tags into the one
// position the store takes, and every refusal that must leave the store intact.
//
// Host-only. The rows are filled with a pattern so a transposed or shifted adopt
// shows up as a wrong float, not as a passing count.
#include <dflash2/drained_adopt.hpp>

#include <cstdio>
#include <cstring>
#include <vector>

using namespace herd::dflash2;

namespace {
int failures = 0;
void require(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
constexpr int kRows = 3;
constexpr int64_t kFirst = 1000;
// The arm's generation and the store's are different numbers on purpose: the arm
// needs a fresh one every round, the store needs the same one for as long as it
// keeps rows.
constexpr uint64_t kStore = 11;

// One float per (row, tap) at the row's first element, so a shifted row reads
// back differently even when the counts agree.
std::vector<float> make_rows() {
    std::vector<float> rows(std::size_t(kRows) * kTapLayers * kTapWidth, 0.0f);
    for (int row = 0; row < kRows; ++row)
        for (int tap = 0; tap < kTapLayers; ++tap)
            rows[(std::size_t(row) * kTapLayers + tap) * kTapWidth] =
                float(row * 100 + tap);
    return rows;
}

std::vector<TapTag> make_tags(uint64_t epoch) {
    std::vector<TapTag> tags(std::size_t(kRows) * kTapLayers);
    for (int row = 0; row < kRows; ++row)
        for (int tap = 0; tap < kTapLayers; ++tap)
            tags[std::size_t(row) * kTapLayers + tap] = TapTag{kFirst + row, epoch};
    return tags;
}
}  // namespace

int main() {
    const uint64_t epoch = 7;
    const std::vector<float> rows = make_rows();

    {
        CommittedRows store(16);
        std::vector<TapTag> tags = make_tags(epoch);
        std::string why;
        require(adopt_drained(store, rows.data(), tags.data(), kRows, epoch, kStore, &why),
                "a whole window is adopted");
        require(store.rows() == kRows, "the store holds every row");
        const PrefixContext view = store.view(kFirst + kRows);
        require(view.rows == kRows, "the view returns the whole window");
        require(view.features != nullptr, "the view has features");
        require(view.taps == kTapLayers && view.hidden == kTapWidth, "the view states its geometry");
        if (view.features != nullptr) {
            require(view.features[0] == 0.0f, "row 0 tap 0 is the first feature");
            require(view.features[std::size_t(kTapLayers) * kTapWidth] == 100.0f,
                    "row 1 tap 0 follows row 0 without a transpose");
        }
    }

    {
        CommittedRows store(16);
        std::vector<TapTag> tags = make_tags(epoch);
        tags[std::size_t(1) * kTapLayers + 3].position = kFirst + 5;
        std::string why;
        require(!adopt_drained(store, rows.data(), tags.data(), kRows, epoch, kStore, &why),
                "a row whose taps disagree is refused");
        require(!why.empty() && why.find("tap 3") != std::string::npos,
                "the refusal names the disagreeing tap");
        require(store.rows() == 0, "a refused window stores nothing");
    }

    {
        CommittedRows store(16);
        std::vector<TapTag> tags = make_tags(epoch + 1);
        std::string why;
        require(!adopt_drained(store, rows.data(), tags.data(), kRows, epoch, kStore, &why),
                "a foreign ring generation is refused");
        require(!why.empty() && why.find("reused") != std::string::npos,
                "the refusal says the slot was reused");
        require(store.rows() == 0, "a stale window stores nothing");
    }

    // One tap from another arm, position intact: the row would carry features of
    // two windows under one position, and the store only ever sees one tag, so
    // this refusal exists nowhere below this check.
    {
        CommittedRows store(16);
        std::vector<TapTag> tags = make_tags(epoch);
        tags[std::size_t(2) * kTapLayers + 5].epoch = epoch + 1;
        std::string why;
        require(!adopt_drained(store, rows.data(), tags.data(), kRows, epoch, kStore, &why),
                "a row whose taps disagree on generation is refused");
        require(!why.empty() && why.find("tap 5") != std::string::npos,
                "the refusal names the disagreeing tap's generation");
        require(store.rows() == 0, "a mixed-generation window stores nothing");
    }

    // The reason buffer is reused across rounds: a success must not leave the
    // previous refusal in it for a caller that logs it unconditionally.
    {
        CommittedRows store(16);
        std::vector<TapTag> tags = make_tags(epoch);
        tags[0].position = kFirst + 7;  // gapped window: refused
        std::string why;
        require(!adopt_drained(store, rows.data(), tags.data(), kRows, epoch, kStore, &why),
                "a gapped first row is refused");
        require(!why.empty(), "the refusal carries a reason");
        tags = make_tags(epoch);
        require(adopt_drained(store, rows.data(), tags.data(), kRows, epoch, kStore, &why),
                "a whole window after a refusal is adopted");
        require(why.empty(), "a success clears the previous round's reason");
    }

    {
        CommittedRows store(16);
        std::vector<TapTag> tags = make_tags(epoch);
        for (int tap = 0; tap < kTapLayers; ++tap)
            tags[std::size_t(2) * kTapLayers + tap].position = kFirst + 9;
        std::string why;
        require(!adopt_drained(store, rows.data(), tags.data(), kRows, epoch, kStore, &why),
                "a gapped window is refused");
        require(!why.empty() && why.find("gap") != std::string::npos,
                "the refusal names the gap");
        require(store.rows() == 0, "a gapped window stores nothing");
    }

    {
        CommittedRows store(16);
        std::string why;
        require(adopt_drained(store, nullptr, nullptr, 0, epoch, kStore, &why),
                "a keep of zero rows commits nothing and is not a failure");
        require(store.rows() == 0, "an empty window leaves the store empty");
        require(!adopt_drained(store, nullptr, nullptr, kRows, epoch, kStore, &why),
                "a positive count without buffers is refused");
        require(!adopt_drained(store, rows.data(), make_tags(epoch).data(), -1, epoch, kStore, &why),
                "a negative count is refused");
    }

    {
        CommittedRows store(16);
        std::vector<TapTag> tags = make_tags(epoch);
        std::string why;
        require(adopt_drained(store, rows.data(), tags.data(), kRows, epoch, kStore, &why),
                "the first window is adopted");
        require(!adopt_drained(store, rows.data(), tags.data(), kRows, epoch, kStore, &why),
                "a repeated position is refused by the store");
        require(store.rows() == kRows, "the refused repeat leaves the first window intact");
    }

    // Two rows do not fit a store of one row: the store's capacity refusal must
    // reach the caller as a false return, not as an exception.
    {
        CommittedRows store(1);
        std::vector<TapTag> tags = make_tags(epoch);
        std::string why;
        require(!adopt_drained(store, rows.data(), tags.data(), kRows, epoch, kStore, &why),
                "a window wider than the store is refused");
        require(!why.empty(), "the capacity refusal carries a reason");
        require(store.rows() == 0, "the capacity refusal stores nothing");
    }

    // Two rounds of one ring generation: each arm has its own generation, and the
    // store keeps the one it was born with. Handing the arm's generation to the
    // store would refuse the second round here - and silently, because a refused
    // commit only stops the prefix from growing.
    {
        CommittedRows store(16);
        std::vector<TapTag> tags = make_tags(epoch);
        std::string why;
        require(adopt_drained(store, rows.data(), tags.data(), kRows, epoch, kStore, &why),
                "the first round of a generation is adopted");
        for (int row = 0; row < kRows; ++row)
            for (int tap = 0; tap < kTapLayers; ++tap)
                tags[std::size_t(row) * kTapLayers + tap] =
                    TapTag{kFirst + kRows + row, epoch + 1};
        require(adopt_drained(store, rows.data(), tags.data(), kRows, epoch + 1, kStore, &why),
                "a later round under a fresh arm generation is adopted too");
        require(store.rows() == 2 * kRows, "both rounds are history");
        require(store.newest() == kFirst + 2 * kRows - 1, "the store continues the sequence");
        require(store.epoch() == kStore, "the store records its own generation, not the arm's");
    }

    if (failures != 0) {
        std::printf("drained_adopt: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("drained_adopt: tap reduction, gap, epoch and capacity refusals passed");
    return 0;
}
