// The round driver: arm, keep, commit - and every refusal that must leave the
// store as it was.
//
// Host-only. The drain here fills the buffers with the tags `drain_ring` would
// copy out of a device ring for the same plan, which is the whole contract this
// driver depends on; a device drain is exercised by the ring test on the card.
#include <dflash2/window_capture.hpp>

#include <cstdio>
#include <limits>
#include <string>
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
constexpr int kCapacity = 8;

// Fills rows and tags exactly as a successful drain would: row i carries
// `plan.seg[0].position + i` on every tap under the ring's generation.
bool fill_as_drain(const RingView& ring, const DrainPlan& plan, uint32_t armed_layers,
                   float* rows, TapTag* tags, void*, std::string* why) {
    if (plan.count < 1) {
        *why = "no segments";
        return false;
    }
    int written = 0;
    for (int s = 0; s < plan.count; ++s) {
        for (int r = 0; r < plan.seg[s].rows; ++r) {
            const int64_t position = plan.seg[s].position + r;
            for (int tap = 0; tap < kTapLayers; ++tap) {
                const std::size_t row = std::size_t(written);
                tags[row * kTapLayers + tap] = TapTag{position, ring.epoch};
                float* base = rows + (row * kTapLayers + tap) * kTapWidth;
                base[0] = float(position);
            }
            ++written;
        }
    }
    (void)armed_layers;
    if (written != plan.rows) {
        *why = "short fill";
        return false;
    }
    return true;
}

constexpr uint64_t kStoreEpoch = 11;

// The same drain, but every tag carries the next generation: the shape of a ring
// that was re-armed after this window was captured.
bool fill_with_foreign_epoch(const RingView& ring, const DrainPlan& plan, uint32_t armed_layers,
                             float* rows, TapTag* tags, void* stream, std::string* why) {
    if (!fill_as_drain(ring, plan, armed_layers, rows, tags, stream, why)) return false;
    for (int row = 0; row < plan.rows; ++row)
        for (int tap = 0; tap < kTapLayers; ++tap)
            tags[std::size_t(row) * kTapLayers + tap].epoch = ring.epoch + 1;
    return true;
}

struct Fixture {
    std::vector<float> storage;
    std::vector<TapTag> tags;
    PassiveCapture ring;
    RingView view;
    CommittedRows store;
    WindowCapture capture;

    explicit Fixture()
        : storage(std::size_t(kCapacity) * kTapLayers * kTapWidth, 0.0f),
          tags(std::size_t(kCapacity) * kTapLayers),
          ring(PassiveCapture::Layout{storage.data(), tags.data(), kCapacity, kTapLayers, kTapWidth}),
          view{RingView{storage.data(), tags.data(), kCapacity, 0}},
          store(kCapacity * 4),
          capture(WindowCapture(ring, view, store, &fill_as_drain, nullptr, kStoreEpoch)) {}
};
}  // namespace

int main() {
    {
        Fixture f;
        std::string why;
        require(!f.capture.armed(), "a fresh driver holds no arm");
        require(f.capture.arm(100, 3, 7, &why), "a window is armed");
        require(f.capture.armed(), "the driver reports the arm");
        require(f.capture.first() == 100 && f.capture.rows() == 3 && f.capture.end() == 103,
                "the window states its span");
        require(f.ring.armed(), "the ring was armed, not only the driver");
        require(!f.capture.arm(100, 3, 7, &why), "a second arm before commit is refused");
        require(why.find("uncommitted") != std::string::npos,
                "the refusal says a round is uncommitted");
        require(f.capture.first() == 100, "a refused arm keeps the first window");
        require(f.store.rows() == 0, "nothing is committed before commit");
    }

    {
        Fixture f;
        std::string why;
        require(f.capture.arm(100, 3, 7, &why), "a window is armed");
        require(f.capture.commit(2, &why), "a keep of 2 rows commits");
        require(f.store.rows() == 2, "only the kept rows are stored");
        require(f.store.newest() == 101, "the store ends at the last kept position");
        require(!f.capture.armed(), "commit leaves no arm behind");
        require(!f.ring.armed(), "commit disarms the ring");
        const PrefixContext view = f.store.view(102);
        require(view.rows == 2, "the drafter sees the kept prefix");
        require(view.features != nullptr && view.features[0] == 100.0f,
                "the stored rows carry their own positions");
        require(!f.capture.commit(2, &why), "a second commit without an arm is refused");
        require(f.store.rows() == 2, "the refused commit leaves the store intact");
    }

    {
        Fixture f;
        std::string why;
        require(f.capture.arm(100, 3, 7, &why), "a window is armed");
        require(!f.capture.commit(4, &why), "a keep wider than the window is refused");
        require(why.find("another round") != std::string::npos,
                "the refusal says the count describes another round");
        require(f.store.rows() == 0, "the refused commit stores nothing");
        require(!f.capture.armed(), "a refused commit still drops the arm");
    }

    {
        Fixture f;
        std::string why;
        require(f.capture.arm(100, 3, 7, &why), "a window is armed");
        require(f.capture.commit(0, &why), "a keep of zero is a legal round");
        require(f.store.rows() == 0, "a keep of zero stores nothing");
        require(!f.capture.armed(), "a keep of zero drops the arm");
        require(f.capture.stats().commits == 1, "a keep of zero still counts as committed");
    }

    {
        Fixture f;
        std::string why;
        require(!f.capture.arm(100, 0, 7, &why), "an empty window is refused");
        require(!f.capture.arm(-1, 2, 7, &why), "a negative start is refused");
        require(!f.capture.arm(100, kCapacity + 1, 7, &why), "a window wider than the ring is refused");
        require(!f.capture.arm(100, 3, 0, &why), "generation zero is refused: it means disarmed");
        require(!f.capture.armed(), "a refused arm arms nothing");
        require(f.capture.stats().arm_refusals == 4, "every refusal is counted");
    }

    {
        Fixture f;
        std::string why;
        require(f.capture.arm(100, kCapacity, 7, &why), "a window the width of the ring is armed");
        require(f.capture.commit(kCapacity, &why), "a full-ring window commits");
        require(f.store.rows() == kCapacity, "every row of the ring is stored");
        require(f.store.newest() == 100 + kCapacity - 1, "the store ends at the last row");
    }

    {
        // Two rounds of one sequence. The second arm has its own generation, as
        // the capture requires, and the store keeps the generation it started
        // with: conflating the two would refuse every round after the first, and
        // the only symptom would be a prefix that stops growing.
        Fixture f;
        std::string why;
        require(f.capture.arm(100, 2, 7, &why), "the first window is armed");
        require(f.capture.commit(2, &why), "the first window commits");
        require(f.capture.arm(102, 2, 8, &why), "the next window is armed under a fresh generation");
        require(f.capture.commit(2, &why), "a fresh arm generation is not a store refusal");
        require(f.store.rows() == 4, "both rounds are history");
        require(f.store.newest() == 103, "the store continues the sequence");
        require(f.store.epoch() == kStoreEpoch, "the store keeps its own generation");
        require(f.capture.stats().commit_refusals == 0, "no round was refused");
    }

    {
        // The store's generation may only change while it holds nothing: a new
        // number over existing rows would make the store refuse every later round
        // against rows that are still there.
        Fixture f;
        std::string why;
        require(!f.capture.set_store_epoch(0, &why), "generation zero is refused");
        require(f.capture.set_store_epoch(12, &why), "an empty store takes a new generation");
        require(f.capture.arm(100, 2, 7, &why), "the window is armed after the change");
        require(f.capture.commit(2, &why), "the round commits under the new generation");
        require(f.store.epoch() == 12, "the store records the new generation");
        require(!f.capture.set_store_epoch(13, &why), "a non-empty store refuses a new generation");
        require(why.find("empty it first") != std::string::npos,
                "the refusal says what the caller must do first");
    }

    {
        // A ring re-armed after the window was captured: every tag names another
        // generation, so the store must refuse rather than mix two windows.
        std::vector<float> storage(std::size_t(kCapacity) * kTapLayers * kTapWidth, 0.0f);
        std::vector<TapTag> tags(std::size_t(kCapacity) * kTapLayers);
        PassiveCapture ring(PassiveCapture::Layout{storage.data(), tags.data(), kCapacity,
                                                   kTapLayers, kTapWidth});
        const RingView view{storage.data(), tags.data(), kCapacity, 0};
        CommittedRows store(kCapacity * 4);
        WindowCapture capture(ring, view, store, &fill_with_foreign_epoch, nullptr, kStoreEpoch);
        std::string why;
        require(capture.arm(100, 2, 7, &why), "a window is armed for the stale ring");
        require(!capture.commit(2, &why), "a drained window of a foreign generation is refused");
        require(why.find("reused") != std::string::npos, "the refusal names the reused slot");
        require(store.rows() == 0, "a stale window stores nothing");
        require(capture.stats().commit_refusals == 1, "the refusal is counted");
    }

    {
        // A drain that refuses must not reach the store.
        std::vector<float> storage(std::size_t(kCapacity) * kTapLayers * kTapWidth, 0.0f);
        std::vector<TapTag> tags(std::size_t(kCapacity) * kTapLayers);
        PassiveCapture ring(PassiveCapture::Layout{storage.data(), tags.data(), kCapacity,
                                                   kTapLayers, kTapWidth});
        const RingView view{storage.data(), tags.data(), kCapacity, 0};
        CommittedRows store(kCapacity * 4);
        WindowCapture capture(ring, view, store,
                              [](const RingView&, const DrainPlan&, uint32_t, float*, TapTag*,
                                 void*, std::string* why) {
                                  *why = "device refused the copy";
                                  return false;
                              },
                              nullptr, kStoreEpoch);
        std::string why;
        require(capture.arm(100, 2, 7, &why), "a window is armed for the failing drain");
        require(!capture.commit(2, &why), "a refused drain refuses the commit");
        require(why.find("device refused") != std::string::npos, "the drain's reason reaches the caller");
        require(store.rows() == 0, "a refused drain stores nothing");
    }

    {
        // A layout mismatch is a construction refusal, not a later wrong read.
        std::vector<float> storage(std::size_t(kCapacity) * kTapLayers * kTapWidth, 0.0f);
        std::vector<TapTag> tags(std::size_t(kCapacity) * kTapLayers);
        PassiveCapture ring(PassiveCapture::Layout{storage.data(), tags.data(), kCapacity,
                                                   kTapLayers, kTapWidth});
        CommittedRows store(kCapacity * 4);
        bool threw = false;
        try {
            WindowCapture capture(ring, RingView{storage.data(), tags.data(), kCapacity - 1, 0},
                                  store, &fill_as_drain, nullptr, kStoreEpoch);
            (void)capture;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "a drain and ring that disagree on capacity are refused at construction");
        std::vector<float> other_storage(storage.size());
        std::vector<TapTag> other_tags(tags.size());
        threw = false;
        try {
            WindowCapture capture(ring, RingView{other_storage.data(), tags.data(), kCapacity, 0},
                                  store, &fill_as_drain, nullptr, kStoreEpoch);
        } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "a drain with another ring's rows is refused at construction");
        threw = false;
        try {
            WindowCapture capture(ring, RingView{storage.data(), other_tags.data(), kCapacity, 0},
                                  store, &fill_as_drain, nullptr, kStoreEpoch);
        } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "a drain with another ring's tags is refused at construction");
    }

    {
        Fixture f;
        std::string why;
        require(!f.capture.arm(std::numeric_limits<int64_t>::max(), 1, 7, &why),
                "a window whose end overflows is refused");
    }

    {
        // Graph failure must block even a zero-keep round; an epoch whose begin
        // partially failed must never be reused.
        Fixture f;
        struct Control { int begins = 0; int finishes = 0; bool fail_begin = true; bool fail_finish = false; } control;
        GraphWindowControl graph{
            &control,
            [](void* ctx, uint64_t, void*, std::string* why) {
                auto& c = *static_cast<Control*>(ctx);
                ++c.begins;
                if (!c.fail_begin) return true;
                *why = "begin failed";
                return false;
            },
            [](void* ctx, void*, std::string* why) {
                auto& c = *static_cast<Control*>(ctx);
                ++c.finishes;
                if (!c.fail_finish) return true;
                *why = "device status";
                return false;
            }};
        WindowCapture capture(f.ring, f.view, f.store, &fill_as_drain, nullptr, kStoreEpoch, graph);
        std::string why;
        require(!capture.arm(100, 2, 7, &why), "failed graph begin refuses arm");
        require(!f.ring.armed(), "failed graph begin disarms ring");
        control.fail_begin = false;
        require(!capture.arm(100, 2, 7, &why), "failed graph begin consumes generation");
        require(capture.arm(100, 2, 8, &why), "fresh graph generation can arm");
        control.fail_finish = true;
        require(!capture.commit(0, &why), "device error refuses even zero kept rows");
        require(f.store.empty(), "device error cannot adopt rows");
        require(capture.arm(100, 2, 9, &why), "next graph window arms");
        control.fail_finish = false;
        require(capture.commit(1, &why), "healthy graph commits accepted rows");
        require(f.store.rows() == 1 && f.store.newest() == 100, "rejected graph row is not committed");
        require(control.begins == 3 && control.finishes == 2, "each real arm and commit invokes graph control");
        require(capture.arm(101, 1, 10, &why), "graph window can be abandoned");
        capture.disarm();
        require(control.finishes == 3 && !capture.armed(), "abandon disables graph control");
    }

    {
        // A stream longer than its history capacity must continue drafting.
        std::vector<float> storage(std::size_t(kCapacity) * kTapLayers * kTapWidth, 0.0f);
        std::vector<TapTag> tags(std::size_t(kCapacity) * kTapLayers);
        PassiveCapture ring(PassiveCapture::Layout{storage.data(), tags.data(), kCapacity,
                                                   kTapLayers, kTapWidth});
        const RingView view{storage.data(), tags.data(), kCapacity, 0};
        CommittedRows store(4, 2);
        WindowCapture capture(ring, view, store, &fill_as_drain, nullptr, kStoreEpoch);
        std::string why;
        require(capture.arm(100, 2, 1, &why) && capture.commit(2, &why),
                "first history window commits");
        require(capture.arm(102, 2, 2, &why) && capture.commit(2, &why),
                "second history window commits");
        require(capture.arm(104, 2, 3, &why) && capture.commit(2, &why),
                "capture rolls when capacity is exceeded");
        const PrefixContext prefix = store.view(106);
        require(prefix.rows == 2 && prefix.positions[0] == 104 && prefix.positions[1] == 105,
                "capture retains newest accepted history");
    }

    {
        // The wrapper must arm before target execution and commit only after
        // the target advances by the accepted count.
        Fixture f;
        struct Target final : TargetWindow {
            PassiveCapture& ring;
            int64_t pos = 100;
            bool fail_window = false;
            bool fail_keep = false;
            explicit Target(PassiveCapture& r) : ring(r) {}
            int64_t position() const override { return pos; }
            int64_t max_context() const override { return 1000; }
            int max_window() const override { return 8; }
            void window(const int32_t*, int) override {
                if (!ring.armed()) throw std::runtime_error("window was not armed");
                if (fail_window) throw std::runtime_error("window failed");
            }
            int32_t pick(int row) override { return row; }
            void keep(int n) override {
                if (!ring.armed()) throw std::runtime_error("keep was not armed");
                if (fail_keep) throw std::runtime_error("keep failed");
                pos += n;
            }
            bool accepted(int32_t) override { return true; }
            bool is_end(int32_t) const override { return false; }
        } target(f.ring);
        uint64_t epoch = 0;
        CapturedTargetWindow captured(target, f.capture, epoch);
        const int32_t tokens[] = {1, 2, 3};
        captured.window(tokens, 3);
        require(captured.pick(1) == 1 && captured.accepted(2), "target sampler callbacks are forwarded");
        captured.keep(2);
        require(!captured.poisoned() && target.position() == 102 && f.store.rows() == 2 &&
                    f.store.newest() == 101 && epoch == 1,
                "only the target's kept rows become captured history");
        captured.window(tokens, 1);
        captured.keep(1);
        require(epoch == 2 && f.store.newest() == 102, "successive windows use fresh epochs");
        WindowDriver driver(captured);
        const Verification result = driver.verify(7, {0, 9});
        require(result.accepted == 1 && result.next_token == 1 && !result.finished &&
                    f.store.newest() == 104 && epoch == 3,
                "WindowDriver verifies, keeps and checks EOS after capture commits");
        target.fail_window = true;
        bool threw = false;
        try { captured.window(tokens, 1); } catch (const std::runtime_error&) { threw = true; }
        require(threw && captured.poisoned() && !f.ring.armed(),
                "failed target window disarms and poisons the binding");
        threw = false;
        try { captured.window(tokens, 1); } catch (const std::logic_error&) { threw = true; }
        require(threw && f.store.rows() == 5, "poisoned binding refuses reuse without changing history");
    }
    {
        Fixture f;
        struct FailingTarget final : TargetWindow {
            int64_t position() const override { return 100; }
            int64_t max_context() const override { return 1000; }
            int max_window() const override { return 8; }
            void window(const int32_t*, int) override {}
            int32_t pick(int) override { return 0; }
            void keep(int) override { throw std::runtime_error("keep failed"); }
            bool accepted(int32_t) override { return true; }
            bool is_end(int32_t) const override { return false; }
        } target;
        uint64_t epoch = 0;
        CapturedTargetWindow captured(target, f.capture, epoch);
        const int32_t token = 1;
        captured.window(&token, 1);
        bool threw = false;
        try { captured.keep(1); } catch (const std::runtime_error&) { threw = true; }
        require(threw && captured.poisoned() && !f.ring.armed() && f.store.empty(),
                "failed keep never adopts rows and disarms capture");
    }

    if (failures != 0) {
        std::printf("window_capture: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("window_capture: arm, commit, generation, drain and layout refusals passed");
    return 0;
}
