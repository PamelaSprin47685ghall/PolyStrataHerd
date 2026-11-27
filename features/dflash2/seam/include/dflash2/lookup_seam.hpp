#pragma once
#include <cstdint>
#include <string>

namespace herd::dflash2 {

class DraftSource;

// Counters for an operator and for a test. `calls` counts every round that asked
// for guesses, `drafted` the rounds the drafter filled, `fell_back` the rounds
// where the upstream suffix drafter ran instead.
struct LookupSeamStats {
    unsigned long calls = 0;
    unsigned long drafted = 0;
    unsigned long fell_back = 0;
};

inline constexpr char kLookupSeamName[] = "dflash2.lookup";

// Replaces strata::spec::SuffixDrafter::propose so this engine's lookup rounds
// verify rows from `source` in place of repeated history. The seam reads the
// token history that drafter object already holds and passes the anchor and the
// position of the round to the source; it copies no control flow out of the
// engine, and a binary that does not install it runs the upstream function.
//
// Call once, before the first request: installation patches the entry, so the
// caller must not install while a generation is running. `max_rows` is the
// block capacity, 1..kLookupMaxRows. Returns false and writes `why` instead of
// leaving a half-installed seam: a seam that fails to install must not claim to
// be patched. `source` must outlive the seam.
//
// The engine asks for a proposal only when the command line carries `--lookup`
// (`look = lookup > 0 && most > 1` in main.cpp). Without it the round never
// calls this entry, so an installed seam is inert rather than wrong: the
// counters stay at zero, which is how an operator tells the two apart.
//
// The round that calls it belongs to the single-sequence generate loop
// (Session::run). `--batch N` decodes through the slot loop instead (main.cpp
// builds its slots from engine.sequences()), and that loop has no repeats at
// all: a lookup seam is installed and never entered. The single-sequence
// Session path requires `--batch 0`; `--batch 1` still uses the slot loop.
bool install_lookup_seam(DraftSource& source, int max_rows, std::string* why);
// Restores the upstream function. Idempotent; generation continues one token at
// a time afterwards, which is the same path `--lookup 0` takes.
void uninstall_lookup_seam();
bool lookup_seam_live() noexcept;
LookupSeamStats lookup_seam_stats() noexcept;

} // namespace herd::dflash2
