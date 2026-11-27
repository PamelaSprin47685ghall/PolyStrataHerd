// Host-only: the batch seam's per-slot decisions and its one stated gate.
//
// Nothing here needs a card, a checkpoint or the engine: the seam only decides
// what fills the guess array, and the rules that decide it are exactly the rules a
// wrong guess would corrupt a step with. A machine that cannot run the engine must
// still be able to check them.
//
// The order these tests drive is the order `main.cpp` drives, and that is the point
// of most of them: `steps_guesses()` first (no arguments, so it cannot see this
// round), then `draft_many()`, which plans the round itself.
#include <dflash2/batch_seam.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

using namespace herd::dflash2;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

// A source whose answer the test states, so each assertion names the one rule it
// exercises.
class ScriptedSource : public DraftSource {
public:
    explicit ScriptedSource(std::vector<int32_t> answer) : answer_(std::move(answer)) {}

    std::vector<int32_t> propose(int32_t anchor, int64_t position, int max_rows) override {
        ++calls;
        anchors.push_back(anchor);
        positions.push_back(position);
        std::vector<int32_t> out;
        for (size_t i = 0; i < answer_.size() && static_cast<int>(i) < max_rows; ++i) {
            out.push_back(answer_[i]);
        }
        return out;
    }

    int calls = 0;
    std::vector<int32_t> anchors;
    std::vector<int64_t> positions;

private:
    std::vector<int32_t> answer_;
};

constexpr int32_t kVocab = 1000;

}  // namespace

int main() {
    // --- install refuses what it cannot answer ---
    {
        BatchSeam seam;
        std::string why;
        check(!seam.install(nullptr, 2, kVocab, &why), "no source is refused");
        check(!why.empty(), "a null source states a reason");
        check(!seam.installed(), "a refused install leaves the seam uninstalled");
        check(!seam.steps_guesses(), "an uninstalled seam asks for no second row");
    }
    for (int slots : {0, -1, kBatchMaxSlots + 1}) {
        BatchSeam seam;
        std::string why;
        check(!seam.install(std::make_unique<ScriptedSource>(std::vector<int32_t>{1}), slots, kVocab, &why),
              "a slot count outside 1..kBatchMaxSlots is refused");
        check(why.find("slot count") != std::string::npos, "the refusal names the slot count");
    }
    for (int32_t vocab : {0, -5}) {
        BatchSeam seam;
        std::string why;
        check(!seam.install(std::make_unique<ScriptedSource>(std::vector<int32_t>{1}), 2, vocab, &why),
              "a vocabulary that cannot bound a token is refused");
        check(why.find("vocabulary") != std::string::npos, "the refusal names the vocabulary");
    }

    // --- the gate: installed is not enough, and a service has to say so ---
    {
        BatchSeam seam;
        std::string why;
        check(seam.install(std::make_unique<ScriptedSource>(std::vector<int32_t>{7}), 2, kVocab, &why),
              "a valid geometry installs");
        check(seam.installed(), "the seam reports itself installed");
        check(seam.slots() == 2, "the seam keeps the slot count it was given");
        // This is the property an A/B image checks first: at its default the
        // replacement answers exactly what the shipped engine answers.
        check(!seam.armed(), "an installed seam is not armed by default");
        check(!seam.steps_guesses(),
              "an installed but unarmed seam asks for no second row, so keep_step is never called");

        seam.arm(true);
        check(seam.armed(), "arming is reported");
        check(seam.steps_guesses(), "an armed seam asks for the second row");
        seam.arm(false);
        check(!seam.steps_guesses(), "disarming restores the one-row path");
    }
    {
        // Arming cannot stand in for installing: a seam with no source would answer
        // `true` and then produce no guess, which is every round paying a keep_step
        // for nothing.
        BatchSeam seam;
        seam.arm(true);
        check(!seam.armed(), "arming an uninstalled seam does not take");
        check(!seam.steps_guesses(), "an uninstalled seam still asks for no second row");
    }
    {
        // A refused install must also disarm: the previous source is gone, so a
        // surviving `armed` would answer true for a seam that cannot draft. Two
        // objects, not one reused: each names one state a service can be in.
        BatchSeam armed_seam;
        std::string why;
        armed_seam.install(std::make_unique<ScriptedSource>(std::vector<int32_t>{7}), 2, kVocab, &why);
        armed_seam.arm(true);
        check(armed_seam.steps_guesses(), "the armed seam asks first");
        check(!armed_seam.install(nullptr, 2, kVocab, &why), "a null source is refused on an armed seam");
        check(!armed_seam.armed(), "a refused install disarms");
        check(!armed_seam.steps_guesses(), "a disarmed seam asks for no second row");
    }

    // --- the happy path: one guess per slot, each at its own position ---
    {
        auto source = std::make_unique<ScriptedSource>(std::vector<int32_t>{11});
        ScriptedSource* raw = source.get();
        BatchSeam seam;
        std::string why;
        seam.install(std::move(source), 2, kVocab, &why);
        seam.arm(true);

        // The engine's order: it asks the gate before any guess exists, then hands
        // the anchors over. No separate planning call is made here, on purpose.
        check(seam.steps_guesses(), "an armed seam is asked first");
        const SlotInput in[2] = {{.anchor = 5, .position = 100}, {.anchor = 9, .position = 40}};
        int32_t guess[3] = {-2, -2, -99};  // the third word is a sentinel
        seam.draft_many(in, 2, guess, 1);

        check(guess[0] == 11 && guess[1] == 11, "every slot with an anchor receives the proposal");
        check(guess[2] == -99, "nothing is written past the slot count");
        check(raw->calls == 2, "the source is asked once per eligible slot");
        check(raw->anchors == std::vector<int32_t>({5, 9}), "each slot's own anchor is offered");
        check(raw->positions == std::vector<int64_t>({100, 40}), "each slot's own position is offered");
        check(seam.stats().slots_drafted == 2, "both slots count as drafted");
        check(seam.stats().rounds == 1, "the round is counted once");
    }

    // --- a declined proposal is the ordinary path, not a failure ---
    {
        auto source = std::make_unique<ScriptedSource>(std::vector<int32_t>{});
        ScriptedSource* raw = source.get();
        BatchSeam seam;
        std::string why;
        seam.install(std::move(source), 2, kVocab, &why);
        seam.arm(true);

        const SlotInput in[2] = {{.anchor = 5, .position = 1}, {.anchor = 6, .position = 2}};
        int32_t guess[2] = {0, 0};
        seam.draft_many(in, 2, guess, 1);

        check(guess[0] == -1 && guess[1] == -1, "a declined slot gets no guess");
        check(raw->calls == 2, "the source was asked for both");
        check(seam.stats().slots_no_draft == 2, "both slots count as declined");
        check(seam.stats().failure.empty(), "declining is not a failure");
        // The gate was already answered, so this round still spends one keep_step
        // with kept all ones. Saying otherwise would be the unreachable design.
        check(seam.steps_guesses(), "the gate does not reconsider after the round was declined");
    }

    // --- a slot with nothing to continue is not asked ---
    {
        auto source = std::make_unique<ScriptedSource>(std::vector<int32_t>{3});
        ScriptedSource* raw = source.get();
        BatchSeam seam;
        std::string why;
        seam.install(std::move(source), 2, kVocab, &why);
        seam.arm(true);

        const SlotInput in[2] = {{.anchor = -1, .position = 0}, {.anchor = 4, .position = 8}};
        int32_t guess[2] = {0, 0};
        seam.draft_many(in, 2, guess, 1);

        check(guess[0] == -1, "a slot with no anchor gets no guess");
        check(guess[1] == 3, "the other slot still drafts");
        check(raw->calls == 1, "the source is not asked for a slot that ended");
        check(seam.stats().slots_no_draft == 1, "the ended slot counts as declined");
    }

    // --- a proposal outside the vocabulary is refused, never fed as a row ---
    {
        auto source = std::make_unique<ScriptedSource>(std::vector<int32_t>{kVocab});
        BatchSeam seam;
        std::string why;
        seam.install(std::move(source), 1, kVocab, &why);
        seam.arm(true);

        const SlotInput in[1] = {{.anchor = 5, .position = 1}};
        int32_t guess[1] = {0};
        seam.draft_many(in, 1, guess, 1);

        check(guess[0] == -1, "a token past the vocabulary is not written");
        check(seam.stats().slots_bad_token == 1, "the bad token is counted");
        check(!seam.stats().failure.empty(), "the bad token states a reason");
    }
    {
        auto source = std::make_unique<ScriptedSource>(std::vector<int32_t>{-3});
        BatchSeam seam;
        std::string why;
        seam.install(std::move(source), 1, kVocab, &why);
        seam.arm(true);
        const SlotInput in[1] = {{.anchor = 5, .position = 1}};
        int32_t guess[1] = {0};
        seam.draft_many(in, 1, guess, 1);
        check(guess[0] == -1, "a negative token is not written");
    }

    // --- an anchor outside the vocabulary is refused before the source is asked ---
    {
        auto source = std::make_unique<ScriptedSource>(std::vector<int32_t>{3});
        ScriptedSource* raw = source.get();
        BatchSeam seam;
        std::string why;
        seam.install(std::move(source), 1, kVocab, &why);
        seam.arm(true);
        const SlotInput in[1] = {{.anchor = kVocab, .position = 1}};
        int32_t guess[1] = {0};
        seam.draft_many(in, 1, guess, 1);
        check(guess[0] == -1, "an anchor past the vocabulary drafts nothing");
        check(raw->calls == 0, "a bad anchor is refused before the call");
        check(seam.stats().slots_refused == 1, "the bad anchor is counted");
    }

    // --- a round wider than the install is refused whole ---
    {
        auto source = std::make_unique<ScriptedSource>(std::vector<int32_t>{3});
        ScriptedSource* raw = source.get();
        BatchSeam seam;
        std::string why;
        seam.install(std::move(source), 2, kVocab, &why);
        seam.arm(true);

        const SlotInput in[3] = {{.anchor = 1, .position = 1},
                                 {.anchor = 2, .position = 2},
                                 {.anchor = 3, .position = 3}};
        int32_t guess[3] = {0, 0, 0};
        seam.draft_many(in, 3, guess, 1);

        check(guess[0] == -1 && guess[1] == -1 && guess[2] == -1,
              "a too-wide round drafts nothing at all");
        check(raw->calls == 0, "a too-wide round does not ask the source");
        check(seam.stats().failure.find("3") != std::string::npos,
              "the refusal states the width it was given");
    }

    // --- a refused round does not replay the previous round's guesses ---
    {
        auto source = std::make_unique<ScriptedSource>(std::vector<int32_t>{9});
        BatchSeam seam;
        std::string why;
        seam.install(std::move(source), 2, kVocab, &why);
        seam.arm(true);

        const SlotInput in[2] = {{.anchor = 1, .position = 1}, {.anchor = 2, .position = 2}};
        int32_t first[2] = {0, 0};
        seam.draft_many(in, 2, first, 1);
        check(first[0] == 9 && first[1] == 9, "the round drafts");

        // The guess array is as long as the round states slots - that is the
        // engine's own contract (`guess.resize(seqs.size())` at main.cpp:1077), so
        // a three-slot round needs three words. Writing only two would leave the
        // comparison below reading a word the seam was told about but never owned.
        const SlotInput bad[3] = {{.anchor = 1, .position = 1},
                                  {.anchor = 2, .position = 2},
                                  {.anchor = 3, .position = 3}};
        int32_t second[3] = {0, 0, 0};
        seam.draft_many(bad, 3, second, 1);
        check(second[0] == -1 && second[1] == -1 && second[2] == -1,
              "a refused round writes -1 to every stated slot");
        check(second[0] != 9 && second[1] != 9,
              "a refused round does not replay the previous round's guesses");
    }

    // --- an uninstalled seam writes the ordinary path, not stale guesses ---
    {
        BatchSeam seam;
        const SlotInput in[2] = {{.anchor = 1, .position = 1}, {.anchor = 2, .position = 2}};
        int32_t guess[2] = {7, 8};
        seam.draft_many(in, 2, guess, 1);
        check(guess[0] == -1 && guess[1] == -1, "an uninstalled seam writes no guess");
        check(!seam.stats().failure.empty(), "an uninstalled seam states why");
    }

    // --- a round that offers no row keeps none ---
    {
        auto source = std::make_unique<ScriptedSource>(std::vector<int32_t>{3});
        ScriptedSource* raw = source.get();
        BatchSeam seam;
        std::string why;
        seam.install(std::move(source), 1, kVocab, &why);
        seam.arm(true);
        const SlotInput in[1] = {{.anchor = 1, .position = 1}};

        int32_t guess[1] = {0};
        seam.draft_many(in, 1, guess, 0);
        check(guess[0] == -1, "a round with no row drafts nothing");
        check(raw->calls == 0, "a round with no row does not ask the source");

        seam.draft_many(in, 1, guess, 1);
        check(guess[0] == 3, "one offered row carries the proposal");
    }

    // --- a null guess array is a no-op, not a crash ---
    {
        auto source = std::make_unique<ScriptedSource>(std::vector<int32_t>{3});
        BatchSeam seam;
        std::string why;
        seam.install(std::move(source), 1, kVocab, &why);
        seam.arm(true);
        const SlotInput in[1] = {{.anchor = 1, .position = 1}};
        seam.draft_many(in, 1, nullptr, 1);
        check(seam.stats().rounds == 1, "the round was still planned");
    }

    if (failures != 0) {
        std::fprintf(stderr, "herd.dflash2_batch_seam: %d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("herd.dflash2_batch_seam: all checks passed\n");
    return EXIT_SUCCESS;
}
