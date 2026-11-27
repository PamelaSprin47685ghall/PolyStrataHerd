#include <dflash2/prefix_context.hpp>
#include <stdexcept>

namespace herd::dflash2 {
namespace {
bool refuse(std::string* why, const char* what) {
    if (why) *why = what;
    return false;
}
}

bool usable_prefix(const PrefixContext& prefix, const int64_t position, const int taps,
                   const int hidden, std::string* why) {
    // An accepted view leaves no stale reason behind: the caller reports `why`
    // only after a refusal, and a previous refusal must not leak into it.
    if (why) why->clear();
    if (taps < 1 || hidden < 1) return refuse(why, "feature width is not positive");
    if (position < 1) return refuse(why, "no position precedes the block");
    if (prefix.rows < 0) return refuse(why, "negative prefix row count");
    // No captured rows means that no predecessor features are available. The
    // drafter must not mistake that for a usable context and run a block.
    if (prefix.rows == 0) return refuse(why, "no captured prefix rows");
    if (!prefix.features || !prefix.positions) return refuse(why, "missing prefix storage");
    // The reader strides by the model's geometry, so a provider that laid the
    // rows out differently would be read as another prefix, or past its end.
    if (prefix.taps != taps || prefix.hidden != hidden)
        return refuse(why, "prefix layout does not match the model");
    // The last row must be the block's immediate predecessor. Testing it first
    // gives the clearest refusal when a provider hands over a stale prefix.
    if (prefix.positions[prefix.rows - 1] != position - 1)
        return refuse(why, "prefix does not end at the block's predecessor");
    for (int i = 0; i < prefix.rows; ++i) {
        if (prefix.positions[i] < 0) return refuse(why, "negative prefix position");
        // Strictly increasing by exactly one: rows must be a contiguous run.
        if (i > 0 && (prefix.positions[i] == 0 ||
                      prefix.positions[i] - 1 != prefix.positions[i - 1]))
            return refuse(why, "prefix positions are not contiguous");
    }
    return true;
}

int block_rows_for_guesses(const int max_rows) {
    if (max_rows < 1 || max_rows > 7)
        throw std::invalid_argument("DFlash2 draft source: guess count must be 1..7");
    return max_rows + 1;
}
}
