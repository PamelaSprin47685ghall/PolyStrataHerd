// Host-only: the translation from an upstream round into per-slot inputs.
//
// The engine states a round as `(tokens, n)` plus `opt_.batch + 1`, the
// position of each bound sequence, and `opt_.max_context`. The seam decides per slot from `anchor` and `position`. The
// rules that join the two are the ones a wrong translation corrupts a step with,
// and two of them end the service rather than the guess:
//
//   * a guess on a slot whose second row starts past the context makes `step()`
//     throw `the context is full` out of the slot loop;
//   * a guess on a slot whose anchor is not a real token embeds a row the model
//     has no embedding for.
//
// Nothing here needs a card, a checkpoint or the engine.
#include <dflash2/batch_seam.hpp>

#include <cstdint>
#include <cstdio>
#include <limits>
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

// States its answer so each assertion names one rule. `echo_anchor` answers with
// the anchor it was handed, which is how a test proves each slot is asked after
// its own token rather than after one shared number.
class ScriptedSource : public DraftSource {
public:
    explicit ScriptedSource(std::vector<int32_t> answer, bool echo_anchor = false)
        : answer_(std::move(answer)), echo_(echo_anchor) {}

    std::vector<int32_t> propose(int32_t anchor, int64_t position, int max_rows) override {
        ++calls;
        anchors.push_back(anchor);
        positions.push_back(position);
        std::vector<int32_t> out;
        if (max_rows < 1) return out;
        if (echo_) {
            out.push_back(anchor);
            return out;
        }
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
    bool echo_;
};

constexpr int32_t kVocab = 1000;
constexpr int64_t kLimit = 4096;

// A seam installed for `slots` with a source that answers `answer`.
struct Installed {
    BatchSeam seam;
    ScriptedSource* source = nullptr;

    explicit Installed(std::vector<int32_t> answer, int slots = 3, bool echo_anchor = false)
        : source(new ScriptedSource(std::move(answer), echo_anchor)) {
        std::string why;
        if (!seam.install(std::unique_ptr<DraftSource>(source), slots, kVocab, &why)) {
            std::fprintf(stderr, "FAIL install refused: %s\n", why.c_str());
            ++failures;
        }
        seam.arm(true);
    }
};

EngineRound round_of(int slots, const int64_t* positions, int64_t limit = kLimit) {
    EngineRound round;
    round.slots = slots;
    round.positions = positions;
    round.context_limit = limit;
    return round;
}

EngineRound round_of(int slots, int64_t position, int64_t limit = kLimit) {
    static int64_t positions[kBatchMaxSlots];
    for (int i = 0; i < kBatchMaxSlots; ++i) positions[i] = position;
    return round_of(slots, positions, limit);
}

}  // namespace

int main() {
    // --- a round stated for an uninstalled seam drafts nothing ---
    {
        BatchSeam seam;
        const int32_t tokens[2] = {5, 6};
        int32_t guess[2] = {7, 8};
        seam.draft_many_engine(tokens, 2, round_of(2, 10), guess);
        check(guess[0] == -1 && guess[1] == -1, "an uninstalled seam writes the ordinary path");
        check(seam.stats().failure == "the batch seam is not installed",
              "an uninstalled seam names its refusal");
        check(!seam.steps_guesses(), "an uninstalled seam asks for no second row");
    }

    // --- the stated slot space must be the one the seam was installed for ---
    {
        Installed it({11, 12, 13}, /*slots=*/3);
        const int32_t tokens[3] = {1, 2, 3};
        int32_t guess[3] = {0, 0, 0};
        it.seam.draft_many_engine(tokens, 3, round_of(/*slots=*/2, 10), guess);
        check(guess[0] == -1 && guess[1] == -1 && guess[2] == -1,
              "a slot space the seam was not installed for drafts nothing");
        check(it.source->calls == 0, "a mismatched slot space never asks the source");
        check(it.seam.stats().failure.find("installed for") != std::string::npos,
              "the refusal names the installed slot space");
    }

    // --- a round of no slots, or more than the seam holds, is refused whole ---
    {
        Installed it({11}, /*slots=*/2);
        const int32_t tokens[2] = {1, 2};
        // A round of no slots is not a round the engine makes (`draft_many()`
        // rejects `n < 1`), and the seam writes nothing: there is no word array of
        // a stated size to write.
        for (int n : {0, -1}) {
            int32_t guess[2] = {0xA5, 0xA5};
            it.seam.draft_many_engine(tokens, n, round_of(2, 10), guess);
            check(guess[0] == 0xA5 && guess[1] == 0xA5, "a round of no slots writes no word");
        }
        // More slots than the seam holds is a round it cannot describe; every word
        // it was handed then says "no guess", because a stale row is what the step
        // would commit.
        int32_t wide[3] = {0xA5, 0xA5, 0xA5};
        it.seam.draft_many_engine(tokens, 3, round_of(3, 10), wide);
        check(wide[0] == -1 && wide[1] == -1 && wide[2] == -1,
              "a round wider than the seam drafts nothing in every slot");
        check(it.source->calls == 0, "a round outside 1..slots never asks the source");
    }

    // --- a guess is declined when its second row would start past the limit ---
    {
        // The last position that still holds a two-row step is `limit - 2`:
        // rows land at `limit - 2` and `limit - 1`.
        Installed it({11}, /*slots=*/2);
        const int32_t tokens[1] = {7};
        int32_t guess[1] = {0};
        it.seam.draft_many_engine(tokens, 1, round_of(2, kLimit - 2), guess);
        check(guess[0] == 11, "a two-row step is drafted up to the last position that fits");
        check(it.source->calls == 1, "the fitting slot asks the source");
        check(it.source->positions[0] == kLimit - 2, "the slot is told its own position");

        int32_t at_limit[1] = {0};
        it.seam.draft_many_engine(tokens, 1, round_of(2, kLimit - 1), at_limit);
        check(at_limit[0] == -1, "a guess past the context is declined");
        check(it.seam.stats().slots_context_full == 1, "the full-context slot is counted");
        check(it.source->calls == 1, "the full-context slot never asks the source");

        // `limit` is exclusive: `pos + 2 > limit` is the rule, so `pos + 2 == limit`
        // fits, which is what the first case above states.
        int32_t past[1] = {0};
        it.seam.draft_many_engine(tokens, 1, round_of(2, kLimit), past);
        check(past[0] == -1 && it.seam.stats().slots_context_full == 2,
              "a position at the limit itself has no room for a second row");
    }

    // --- a token outside the vocabulary is refused before the source is asked ---
    {
        Installed it({11}, /*slots=*/3);
        const int32_t tokens[1] = {kVocab};
        int32_t guess[1] = {0};
        it.seam.draft_many_engine(tokens, 1, round_of(3, 10), guess);
        check(guess[0] == -1, "an out-of-vocabulary anchor drafts nothing");
        check(it.source->calls == 0, "an out-of-vocabulary anchor never asks the source");
        check(it.seam.stats().slots_bad_token == 1, "the bad anchor is counted");
    }

    // Distinct positions must not share a source or prefix history.
    {
        Installed it({}, /*slots=*/3, /*echo_anchor=*/true);
        const int32_t tokens[2] = {100, 101};
        const int64_t positions[2] = {100, kLimit - 1};
        int32_t guess[2] = {0, 0};
        it.seam.draft_many_engine(tokens, 2, round_of(3, positions), guess);
        check(guess[0] == -1 && guess[1] == -1, "multi-sequence round is refused");
        check(it.source->calls == 0, "distinct sequences never share one source");
        check(it.seam.stats().failure.find("independent") != std::string::npos,
              "the refusal names the missing sequence isolation");
    }

    // --- a source that declines leaves the slot on the ordinary path ---
    {
        Installed it({}, /*slots=*/2);
        const int32_t tokens[1] = {5};
        int32_t guess[1] = {0};
        it.seam.draft_many_engine(tokens, 1, round_of(2, 10), guess);
        check(guess[0] == -1, "a declining source drafts nothing");
        check(it.seam.stats().slots_no_draft == 1, "declined slots are counted apart");
        check(it.source->calls == 1, "a declining source is still asked");
    }

    // --- a refusal after a good round cannot leave the good rows readable ---
    {
        Installed it({}, /*slots=*/2, /*echo_anchor=*/true);
        const int32_t tokens[1] = {5};
        int32_t good[1] = {0};
        it.seam.draft_many_engine(tokens, 1, round_of(2, 10), good);
        check(good[0] == 5, "the first round drafts its rows");

        int32_t after[1] = {0};
        it.seam.draft_many_engine(tokens, 1, round_of(/*slots=*/9, 10), after);
        check(after[0] == -1,
              "a refused round cannot read the round before it");
    }

    // --- the seam writes exactly the words it was handed ---
    {
        Installed it({41, 42, 43}, /*slots=*/3);
        const int32_t tokens[1] = {9};
        int32_t words[3] = {0, 0xA5A5, 0xA5A5};
        it.seam.draft_many_engine(tokens, 1, round_of(3, 10), words);
        check(words[0] == 41, "the stated slot receives its guess");
        check(words[1] == 0xA5A5 && words[2] == 0xA5A5,
              "a word past the stated count is not written");
    }

    // Guard arithmetic at the maximum representable position.
    {
        Installed it({11}, 2);
        const int32_t token = 7;
        const int64_t maximum = std::numeric_limits<int64_t>::max();
        int32_t guess = 0;
        it.seam.draft_many_engine(&token, 1, round_of(2, maximum, maximum), &guess);
        check(guess == -1 && it.source->calls == 0, "overflowing position is refused");
        it.seam.draft_many_engine(&token, 1, round_of(2, maximum - 2, maximum), &guess);
        check(guess == 11, "last representable valid window is allowed");
        it.seam.draft_many_engine(&token, 1, round_of(2, nullptr), &guess);
        check(guess == -1, "missing positions are refused");
    }

    // Sequence IDs, not the current batch order or position, select the source.
    {
        BatchSeam seam;
        std::vector<std::unique_ptr<DraftSource>> sources;
        std::vector<ScriptedSource*> refs;
        for (int id = 0; id < 3; ++id) {
            auto source = std::make_unique<ScriptedSource>(std::vector<int32_t>{100 + id});
            refs.push_back(source.get());
            sources.push_back(std::move(source));
        }
        std::string why;
        check(seam.install_sequences(std::move(sources), kVocab, &why), "independent sources install");
        seam.arm(true);
        const int32_t tokens[2] = {5, 6};
        const int64_t positions[2] = {10, 10};
        int ids[2] = {2, 1};
        EngineRound round = round_of(3, positions);
        round.sequences = ids;
        int32_t guesses[2] = {-1, -1};
        seam.draft_many_engine(tokens, 2, round, guesses);
        check(guesses[0] == 102 && guesses[1] == 101, "sources follow sequence IDs, not batch order");
        ids[0] = 1; ids[1] = 2;
        seam.draft_many_engine(tokens, 2, round, guesses);
        check(guesses[0] == 101 && guesses[1] == 102, "reordered sequences retain their sources");
        check(refs[0]->calls == 0 && refs[1]->calls == 2 && refs[2]->calls == 2,
              "only the matching sources are asked");
        ids[1] = 1;
        seam.draft_many_engine(tokens, 2, round, guesses);
        check(guesses[0] == -1 && guesses[1] == -1 && refs[1]->calls == 2,
              "duplicate sequence IDs refuse the whole round before asking sources");
        ids[1] = 3;
        seam.draft_many_engine(tokens, 2, round, guesses);
        check(guesses[0] == -1 && guesses[1] == -1 && refs[1]->calls == 2,
              "out-of-range ID refuses the whole round");
        // Upstream numbers sequences `slot + 1`, so 0 is not one. A round that
        // carries it is refused before any source is asked, not drafted for row 0.
        ids[1] = 0;
        seam.draft_many_engine(tokens, 2, round, guesses);
        check(guesses[0] == -1 && guesses[1] == -1 && refs[0]->calls == 0 && refs[1]->calls == 2,
              "the reserved sequence ID 0 refuses the whole round");
        round.sequences = nullptr;
        seam.draft_many_engine(tokens, 2, round, guesses);
        check(guesses[0] == -1 && guesses[1] == -1, "missing sequence IDs refuse the round");
        std::vector<std::unique_ptr<DraftSource>> invalid;
        invalid.push_back(nullptr);
        check(!seam.install_sequences(std::move(invalid), kVocab, &why) && !seam.steps_guesses(),
              "invalid replacement removes and disarms previous sources");
    }

    // Recycling one slot must not replace the other slot's live source or disarm
    // its batch. An invalid replacement leaves both sources untouched.
    {
        BatchSeam seam;
        std::vector<std::unique_ptr<DraftSource>> sources;
        sources.push_back(nullptr);
        sources.push_back(std::make_unique<ScriptedSource>(std::vector<int32_t>{101}));
        sources.push_back(std::make_unique<ScriptedSource>(std::vector<int32_t>{102}));
        std::string why;
        check(seam.install_sequences(std::move(sources), kVocab, &why), "slot sources install");
        seam.arm(true);
        check(!seam.replace_sequence(0, std::make_unique<ScriptedSource>(std::vector<int32_t>{9}), &why),
              "reserved sequence cannot be replaced");
        check(!seam.replace_sequence(1, nullptr, &why), "empty replacement is refused");
        check(seam.replace_sequence(1, std::make_unique<ScriptedSource>(std::vector<int32_t>{201}), &why),
              "a recycled sequence receives a fresh source");
        check(seam.steps_guesses(), "recycling one slot preserves the gate");
        const int32_t tokens[2] = {5, 6};
        const int64_t positions[2] = {10, 10};
        const int ids[2] = {1, 2};
        EngineRound round = round_of(3, positions);
        round.sequences = ids;
        int32_t guesses[2] = {-1, -1};
        seam.draft_many_engine(tokens, 2, round, guesses);
        check(guesses[0] == 201 && guesses[1] == 102,
              "recycling one sequence preserves the other source");
    }

    // A two-entry space is what `--batch 1` has: index 0 is the reserved sequence
    // number and may be empty, index 1 is the only live sequence.
    {
        BatchSeam seam;
        std::vector<std::unique_ptr<DraftSource>> sources;
        sources.push_back(nullptr);
        sources.push_back(std::make_unique<ScriptedSource>(std::vector<int32_t>{7}));
        std::string why;
        check(seam.install_sequences(std::move(sources), kVocab, &why),
              "the reserved sequence index may hold nothing");
        seam.arm(true);
        const int32_t tokens[1] = {5};
        const int64_t positions[1] = {10};
        int id = 1;
        EngineRound round = round_of(2, positions);
        round.sequences = &id;
        int32_t guesses[1] = {-1};
        seam.draft_many_engine(tokens, 1, round, guesses);
        check(guesses[0] == 7, "the live sequence drafts from its own source");
        int beyond = 2;
        round.sequences = &beyond;
        seam.draft_many_engine(tokens, 1, round, guesses);
        check(guesses[0] == -1, "a sequence outside the installed space refuses the round");
    }

    if (failures == 0) std::printf("herd.dflash2_batch_round: ok\n");
    return failures == 0 ? 0 : 1;
}
