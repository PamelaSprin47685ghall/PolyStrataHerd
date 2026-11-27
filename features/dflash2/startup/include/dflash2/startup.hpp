#pragma once
#include <cstdint>
#include <string>

#include <dflash2/lookup_mapping.hpp>
#include <dflash2/lookup_seam.hpp>

namespace herd::dflash2 {

// What an operator states before the engine starts. There is no constructor in
// this tree that can be added to strata-poly's main(), so the decision to carry a
// drafter has to be readable from the environment, and everything about that
// decision has to be visible before the first token is generated: an installed
// seam that never fires looks exactly like a drafter with a bad acceptance rate.
//
// `checkpoint` is the DFlash2 Q4_K_M GGUF. It is the one value with no safe
// default: guessing a path would either fail inside the loader after the target
// is already resident or, worse, load a different checkpoint and draft from it.
struct StartupEnv {
    std::string checkpoint;   // HERD_DFLASH2_CHECKPOINT
    int max_rows = kLookupMaxRows;  // HERD_DFLASH2_MAX_ROWS, 1..7
};

// Why this process carries no drafter, or `none` when it may install one. Each
// value names the condition an operator can act on; a refusal never degrades
// into "no guesses" without saying which check failed.
enum class StartupRefusal : uint8_t {
    none = 0,             // install the seam
    disabled,             // HERD_DFLASH2_CHECKPOINT is unset or empty
    bad_max_rows,         // HERD_DFLASH2_MAX_ROWS is not an integer in 1..7
    entry_not_patchable,  // this build did not pad the hooked translation unit
};

const char* refusal_text(StartupRefusal refusal) noexcept;

// The environment read plus the decision, kept together so the caller cannot
// apply one without the other.
struct StartupPlan {
    StartupEnv env;
    StartupRefusal refusal = StartupRefusal::disabled;
    bool should_install() const noexcept { return refusal == StartupRefusal::none; }
};

// Reads the two variables through `get` (std::getenv at runtime, a table in a
// test). A malformed value is a refusal, not a silent default: an operator who
// mistypes a row count must learn it before generation, not by measuring a
// slower decode.
using GetenvFn = const char* (*)(const char*);
StartupPlan plan_startup(GetenvFn get) noexcept;

// The same decision over a stated environment. Separated from the environment
// read so a test can cover every refusal without owning a process environment.
StartupPlan plan_startup(const StartupEnv& env) noexcept;

// Installs the seam when the plan allows it. Returns false and writes `why`
// otherwise; on refusal the upstream suffix drafter keeps running untouched, so
// a refused plan leaves generation exactly as it would be without this feature.
bool install_planned(DraftSource& source, const StartupPlan& plan, std::string* why);

// The one line an operator reads at startup and again when the service is
// stopped. `live` says whether the entry is patched, and the counters say
// whether any round asked for a proposal at all - the difference between a seam
// that is installed and one that the command line never reaches.
std::string describe(const StartupPlan& plan, bool live, const LookupSeamStats& stats);

}  // namespace herd::dflash2
