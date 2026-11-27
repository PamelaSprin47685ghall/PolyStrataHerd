# DFlash2 seam contract — what the pinned engine actually allows

Read from the pinned upstream at `d62dfacbe185dfbb447e79c5fb1091ae189afc64`.
Every line below names the source line that decides it. Nothing here is a
proposal; a row that has not been run on a device says so.

## The gate: why a seam on `Engine::draft` alone is dead code

`main.cpp:394` fixes the round's window from `engine.drafts()`:

```cpp
most(lookup > 0 || e.drafts() ? std::min<int>(e.max_window(), DraftPolicy::kMaxT) : 1)
```

and `main.cpp:586` takes every guess from one place only:

```cpp
d[n_d] = engine.draft(from, n_d, &p);
```

`drafts()` is defined inside the class (`engine.hpp:380`), so it is inline, it
has no out-of-line symbol, and Dobby cannot replace it:

```cpp
bool drafts() const { return next_ ? next_->drafts() : draft_ || (block_guess_ && all_cached()); }
```

For Sage A1.5 (`qwen35moe`, MTP tensors stripped at conversion) `draft_` is
false, because `engine.cpp:1925` requires a block taken from a `nextn` tensor the
file does not have:

```cpp
draft_ = block_ && !tensor(n_layer_, "nextn.embed_tokens.weight") && ...
```

`block_guess_` (`engine.cpp:3504`) needs `STRATA_BLOCK_GUESS=1` and
`block_mask() >= 0`, both off by default. So `drafts()` is false, the window is
1, and `Engine::draft` is never called. A trampoline installed on it would never
run, and the numbers would look like a poor acceptance rate rather than a
missing call.

## Symbols, as measured

Out-of-line in `engine.cpp`, so replaceable by Dobby:

| symbol | line |
|---|---|
| `Engine::draft` | 8995 |
| `Engine::draft_step` | 8945 |
| `Engine::draft_many` | 8065 |
| `Engine::load_drafter` | 3798 |
| `Engine::window` | 8767 |
| `Engine::keep` | 8856 |
| `Engine::cover` | 1681 |
| `strata::spec::SuffixDrafter::propose` | `src/spec/suffix_drafter.cpp` (global `T 0x13b45e0`) |

Inside the class, so not replaceable: `drafts()` (hpp:380), `max_window()`
(hpp:352), `guesses_at_once()` (hpp:382), `draft_rows()` (hpp:260),
`check_draft_block()` (hpp:485, an empty virtual body).

## The seam that exists: the lookup proposal entry

Path A below (copy `Session::generate`) is not needed for a first delivery, and
this row is why. Generation already has a mechanism that verifies a window of
guessed rows without any MTP block: `--lookup`. `main.cpp:565` asks one object
for the guesses of that window, and that object is a library class whose entry
is out-of-line:

```cpp
const int offered = look && room ? repeats.propose(most - 1, w + 1) : 0;   // main.cpp:565
const int match   = repeats.last_match();                                  // main.cpp:566
```

`repeats` is `strata::spec::SuffixDrafter` (`suffix_drafter.hpp:19`), and
`propose(int, int32_t*)` is defined in `src/spec/suffix_drafter.cpp`, compiled
into `strata_spec` by `cmake/backends/*.cmake`, and present in the pinned
`strata-poly` as a global text symbol. Replacing it is enough to make the engine
verify DFlash2's rows: the window width, the acceptance test, `Engine::keep`,
and `DraftPolicy` all stay upstream. `features/dflash2/seam/` is that seam.

Three facts a delivery must respect, all read from the pinned source:

- **The round must be asked for a window.** `look` is `lookup > 0 && most > 1`
  (`main.cpp:395`), and `most` is `min(max_window(), kMaxT)` where `kMaxT` is 16
  (`include/strata/spec/draft_policy.hpp:49`). `lookup` defaults to **3**
  (`main.cpp:2118`, `int top_probs = 0, lookup = 3, image_pad = -1, check = 0;`),
  so the round is already asked for a window on a command line that omits
  `--lookup`; the flag exists to widen or narrow it, and `--lookup 0` is the
  off-switch. The condition that actually keeps the seam idle is the path, not
  the flag: `--batch N` never enters this round at all (see below).
  `max_window()` is `opt_.window`, and that is **not** a checkpoint constant:
  `engine.cpp:3497` makes it 8 when the model has no recurrent layers or its
  snaps spread, and 4 otherwise, then `engine.cpp:3498` narrows it to
  `min({window, prompt_batch, max_context})`. A 30-layer GDN model with spread
  snapshots therefore runs an 8-row window (`qwen35.hpp:29` overrides
  `snaps_spread()` to true), and `--prompt-batch 1` would narrow it
  again. The install may pass `kLookupMaxRows` (7): that is `min(window, kMaxT) - 1`
  for this model read from the source, not a guess from the ceiling, and a
  deployment that changes `--prompt-batch` must read `window=` from the engine's
  startup line instead. An overstated cap is harmless (`place_rows` cuts to the
  slots the caller offers) and an understated one only costs rows.
- **The single-sequence loop is the only caller.** The round that calls
  `propose` lives in `Session::run`. `--batch N` decodes through the slot loop
  (`main.cpp` builds `slots` from `engine.sequences()`), which keeps no
  `SuffixDrafter` and never asks for a proposal: with `--batch 2` the seam
  installs and is never entered, and its counters stay at zero. `--batch 1` is
  the configuration this seam serves, and the counters - not the flag - are the
  evidence it ran.
- **The policy must be able to choose a lookup window.** `DraftPolicy::choose`
  (`draft_policy.cpp`) prices a lookup window from `lookup_rate(match)`, and
  `match` is `repeats.last_match()`, i.e. that object's private `last_match_`.
  With it left at zero, `q` is the bucket-0 prior, `E` stays at 1, and the
  one-row round always wins: the drafter would run and never be verified. A
  replacement therefore states the span its proposal stands on. `match` never
  reaches a token, so this affects speed only, never the output.
- **The entry must be patchable.** `strata_spec` is expanded from
  `cmake/backends/*.cmake`, which `include()` into the **engine root**: the
  owning directory is `third_party/upstream/engine`, not `src/spec`, and not
  what `herd_apply_upstream_hook_flags` computes for a source outside `src/poly`.
  `features/dflash2/CMakeLists.txt` reads `strata_spec`'s own source list and
  pads the file there, or warns and tells the operator not to install.
- **The round is the single-sequence round, not the batch slot loop.**
  `repeats` is one `SuffixDrafter` declared at `main.cpp:383`, and every use of
  it (`reset` 535, `append` 536 and 548, `propose` 567, `last_match` 568) sits
  in that one round function. The batch path is a different loop: `main.cpp:1017`
  builds `std::vector<Slot> slots((size_t) engine.sequences() - 1)` and its
  per-slot step at 1060-1139 never reads `repeats`, so a `--batch 2` service
  calls this entry zero times. The seam is therefore live only on the
  single-sequence path; a deployment that serves with slots must be measured
  through that path or it will show an installed-but-idle seam, which is why
  `describe()` prints the counter and the `--lookup` hint together.
- **The window is whatever `max_window()` resolves, not 8 by declaration.**
  `most` is `min(max_window(), DraftPolicy::kMaxT)` (`main.cpp:392-394`), and
  `max_window()` is further cut to `min(opt_.window, opt_.prompt_batch,
  opt_.max_context)` (`engine.cpp`), then to 1 when `min(prompt_batch,
  max_context) == 1` (`engine.cpp:3324`). Eight is this checkpoint's resolution
  on a default command line, not a constant: a deployment with a small
  `--prompt-batch` gets a narrower window, and `startup.hpp` therefore carries
  the row count as configuration rather than deriving it.

## Why `draft_ = true` is withdrawn as a move

An earlier revision of this file named "set `draft_` at build time" as the way
past the inline gate. That is withdrawn. `draft_` does not mean "use a
drafter": it is the layout switch for handing the target's hidden state to the
MTP block, and every read of it changes an allocation, a buffer width, or a
graph's turn count.

| line | what `draft_` decides |
|---|---|
| `engine.cpp:1614` | `if (draft_) hn_ = state_ + rec_n_;` — hidden rows alias the recurrent-state pool |
| `engine.cpp:3484` | `if (draft_) load_drafter();` — loads `nextn.*`, which this checkpoint does not carry |
| `engine.cpp:3817` | `r_ = fbuf(std::max(streams(), draft_ ? 3 : 1) * ...)` — scratch width |
| `engine.cpp:3848` | `state_n_ = rec_n_ + (draft_ ? n_embd_ : 0)` |
| `engine.cpp:3849` | `state_floats = state_n_ + (draft_ ? rows_ * n_embd_ : 0)` |
| `engine.cpp:3851` | `if (draft_) { hn_ = state_ + rec_n_; h_guess_ = hmalloc(...); }` |
| `engine.cpp:3861` | `if (opt_.batch_mtp && opt_.batch > 0 && draft_)` — `step_h_`, `h_guesses_` |
| `engine.cpp:8500` | `turns = hi_ - lo_ + (draft_ ? 1 : 0)` — one more turn per layer, i.e. another graph |
| `engine.cpp:3504` | `block_guess_` requires `!draft_` |

The switch does not open the gate; it rebuilds the engine around a drafter
loaded from tensors the file lacks. A flip is therefore not an additive seam,
and an off-switch cannot promise a bit-identical image, because the flip
resizes the state pool every later allocation is laid out in.

## Batch decision layer: sequence-local sources

`BatchSeam::install_sequences` owns one draft source per upstream sequence ID.
Upstream numbers sequences `slot + 1` (`main.cpp:1062`), so the IDs a round
carries are `1..opt_.batch`; the installer states one entry per engine slot space
(`opt_.batch + 1`), index 0 is the reserved number and may be empty, and every
entry from 1 up must own a source.
`EngineRound::sequences` selects these sources even if the engine changes batch
order; missing, repeated, reserved (0), or out-of-range IDs refuse the entire
round before any source is called. Source
objects alone do not guarantee independent histories: the future engine adapter
must construct separate prefix stores and replace them on sequence reuse. The
single-source engine path still refuses multi-sequence rounds. This is a tested
host-side component, not an installed production hook; graph capture, rollback,
source construction and sequence lifecycle remain unwired.

## The batch path is closed by `draft_`, and that is structural

Production serves with `--batch 2`, which decodes through the slot loop
(`main.cpp:1013` builds `std::vector<Slot> slots(engine.sequences() - 1)`), and
that loop never reads `repeats`. It does carry a speculative shape already:
`main.cpp:1066-1084` asks `steps_guesses()`, calls `draft_many()` to materialise
one hidden row per sequence, calls `step(..., guesses)` with two rows per slot,
accepts per slot at `main.cpp:1126-1135`, and commits with
`engine.keep_step(kept.data())`. Per-sequence state isolation and per-row target
hidden are therefore existing capabilities, not something a feature has to
invent.

What closes it is `Engine::steps_guesses()` (`engine.cpp:7550`): its first
conjunct is `draft_`, and `draft_` (`engine.cpp:1925`) is true only when the
target carries an MTP block (`nextn.eh_proj.weight`) - which this checkpoint
stripped at conversion. So a 301 MB eight-layer DFlash2 draft model cannot ride
`--draft-model` either: that flag needs a block of the target's own shape.
Forcing `steps_guesses()` true is unsafe even if `draft_many()` is replaced.
With `--batch-mtp`, `Engine::alloc()` allocates `step_snap_` independently of
`draft_` when recurrent state exists; `step_h_` is allocated only for native
MTP (`engine.cpp:3860-3864`). More importantly, `Engine::step()`
(`engine.cpp:7675-7680`) unconditionally writes each guessed row through
`seq_state(sequence, hn_)`. On Sage, `draft_` is false and `hn_` is null;
`seq_state` subtracts it from `state_` (`engine.cpp:2848-2851`), which is
undefined behavior and produces an invalid destination. `draft_rows_of` also
reads `layers_[n_layer_]` and is specific to the target MTP block. A safe batch
integration must address these native assumptions before opening the gate.

Even if that gate were opened, the ceiling on this path is **one** speculative
token per slot per step (`row += ... ? 2 : 1`, `kept[i] = 2`), against seven in
the single-sequence round. That is why the delivery order is: single-sequence
lookup first, batched speculation only if an engine-internal change is wanted
later, and never as a claim about the current binary.

### What the batch seam decides, and the one ordering rule

`seam/src/batch_seam.cpp` is the part of an opened gate that is host-only: it owns
the `guess` array and nothing else, so the acceptance check (`main.cpp:1126-1135`)
and `keep_step()` stay upstream and this layer cannot disagree with the engine about
what an accepted row is. Its rules, each asserted in `seam/tests/batch_seam_test.cpp`:

- a slot with a negative anchor (prefill, or a finished sequence) is not offered to
  the source at all;
- an anchor outside the vocabulary is refused *before* the source is asked;
- a proposal outside the vocabulary is refused, never written: the step reads a
  guess as a token and would commit a row the model has no embedding for;
- a declined proposal is the ordinary one-token path and is not a failure;
- a round wider than the installed slot count is refused whole, never drafted in
  part, because a partial guess array reads downstream as a drafter that declines.

Ordering was written down wrongly here, and the wrongness was expensive: an earlier
revision had `steps_guesses()` report a separate `plan_round()` step, "false when
nothing was planned, false when every slot declined". That reads well and can never
run. `main.cpp:1067` asks `steps_guesses()` *with no arguments and before* the
anchors exist, `main.cpp:1078` calls `draft_many()` only if the answer was true, and
`main.cpp` carries no `-fno-inline -fpatchable-function-entry=16` (see below), so no
entry can add a `plan_round()` call in front of it. With `plan_round()` reachable
only from `seam/tests/batch_seam_test.cpp`, the gate answered false forever and
`draft_many()` was never entered: an abstraction no installed entry can reach.

The gate is now stated instead of inferred:

- `arm(true)` records that a service accepts what this path costs; `arm(false)` and
  a refused `install()` both clear it. `steps_guesses()` is `installed() && armed()`,
  false at every default, which makes the replacement byte-identical to the shipped
  engine until someone says otherwise.
- `draft_many(in, n, guess, rows)` plans the round itself from the anchors it is
  handed, so the rows exist in the call the engine actually makes.

What arming buys and costs, precisely: `main.cpp:1172` calls `keep_step()` whenever
`guessing` was true, so a round in which every slot declined still spends one
`keep_step()` with `kept` all ones. With `draft_` false on Sage, `engine.cpp:7977`
skips the draft-block pass but `engine.cpp:7989-8002` is *not* guarded by `draft_`:
it rewinds `state_` from `step_snap_` when a guess was wrong, advances `pos_` by `k`
per slot, counts `stats_.tokens`, and clears `ahead_pos_`. That code has never run on
this target model, because no Sage configuration ever made `steps_guesses()` true.
Arming is the act of making it run, and the first check after arming is whether an
all-declined round leaves `pos_` where the one-row path left it.

Two things are still missing before a service drafts, and neither is installed: the
`PortsProvider` that turns an `Engine&` into `TargetPorts` (engine-private headers, a
`-fno-access-control` translation unit, and `taps/src/engine_capture.cpp:76,83` still
refusing the graph path on purpose), and the two Dobby entries that replace
`steps_guesses()`/`draft_many()` - `engine.cpp` carries
`-fno-inline -fpatchable-function-entry=16` in a `build-turbo`-style image because
`turboquant-kv` lists it in `HOOK_UPSTREAM_TUS`, while `main.cpp` carries neither and
must not be patched. The entry is one symbol: `steps_guesses()` returns the gate and
`draft_many()` plans, so nothing has to be called before the engine's own order.

The slot accounting the seam relies on is read, not assumed (`main.cpp:1110-1133`):
`kept.assign(which.size(), 1)` starts every slot at 1, `picked[2*i+1] = -1` is set
before any decision, and `kept[i] = 2` happens only when that lane became a real
token (`!guessing || guess[i] != t || ends(...)` returns early). So a slot the seam
leaves at `-1` is never rolled back, and `row_of` advances by one for it: a declined
slot costs the source call, and a declined *round* costs one `keep_step()` with
`kept` all ones, which advances `pos_` by one per slot and counts one token - what
the one-row step already did. Nothing in that accounting is a claim about accuracy:
no line of this feature has yet produced a draft token on the target model.

## Every gate is inline

`guesses.hpp` defines `Guesses::begin/wants/takes/end` and `Gate::ask/saw` in
the class body. `engine.hpp` does the same for `drafts()` (380), `max_window()`
(352), `guesses_at_once()` (382), `draft_rows()` (260), and
`check_draft_block()` (485, an empty body). `main.cpp` defines all of `Session`
in one translation unit, round control flow included. No out-of-line symbol
exists to hang a trampoline on, so `Engine::draft` cannot be the entry point:
`main.cpp` calls it only after `Guesses::ask` is already true, which it can
never be.

## The paths, and what each one costs

**A. Replace `Session::generate`.** The hook mechanism already compiles the
owning translation unit with `-fno-inline`
(`herd_apply_upstream_hook_flags` on `src/poly/main.cpp`), so the function gets
a real symbol and Dobby can replace it whole. This is the only route that runs
without touching upstream. The cost is real and must be stated: roughly two
hundred lines of round control flow (`kept.read`, `policy.observe`,
`guesses.*`, `show`/`pick`, `card_picks`) get copied into the feature, against
a private `Session` layout, and an upstream bump invalidates the copy.

**B. Drive the `strata` engine instead of `poly`.** `src/program/generate.cpp`
already accepts `--draft dflash2`, but `src/core/dflash2.cpp::load()` asserts
the checkpoint's shape (`N_ != 2560`, `L_ > 8`, `window_ + 16 > kRing` →
"not the Flash-Next drafter"). Our taps are hidden 2048, six layers, eight
taps. No repack avoids the check.

**C. Register a `DraftSource`.** `spec/draft_source.hpp` defines
`DraftSource` and `extra_draft_sources()`, with the comment "register with
extra_draft_sources() before the first request". `src/poly/` includes
`draft_policy.hpp` and `suffix_drafter.hpp` only; it never includes
`draft_source.hpp` and never calls `propose_from_sources`. A registration is
dead code on `poly` unless path A calls it.

**The prefix.** Whichever path runs, the capture must read the eight target
hidden states the checkpoint names — GGUF `dflash.target_layers =
{2,7,12,17,23,28,33,38}`, hidden-state ordinals, so zero-based layers
`{1,6,11,16,22,27,32,37}`; `taps/src/engine_capture.cpp` matches `il + 1`
against that list. The ring is valid when `draft()` runs, because the target
has just finished its own forward.

## The target side needs no change

`Engine::window` (8767) and `Engine::keep` (8856) never read `draft_`. The
window width needs no option. `engine.cpp:3497` resolves the default `0` to
`recurrent_floats() == 0 || snaps_spread() ? 8 : 4`, and `qwen35.hpp:29` returns
`true` from `snaps_spread()`, so the number is **8**: GDN recurrent state alone
would give 4, and the `||` overrides it. The next line cuts it down:

```cpp
opt_.window = std::min({opt_.window, opt_.prompt_batch, opt_.max_context});
```

`prompt_batch` (`engine.hpp:77`, default `1024`, set by `--prompt-batch` at
`main.cpp:2201`) is a different option from `--batch`, and `--batch` does not
appear in this expression. So on a default command line `max_window()` is 8;
`engine.cpp:3324` drops it to 1 when `min(prompt_batch, max_context) == 1`. What
the serving wrapper passes for `--prompt-batch` has not been read here. `EngineWindow`
(`driver/include/dflash2/engine_window.hpp`) already speaks that interface; its
one precondition is that `eval_picks()` is not used, because that mode leaves
logits on the device.

## Path A measured: the symbol exists and cannot be hooked by name

`nm -C --defined-only build/upstream/strata-poly` on the pinned build shows
`Session::generate` is **not one function**. It is a template over the two
callbacks its caller passes, instantiated once for `once()` and once for
`serve()`, in an anonymous namespace, and GCC cloned each at `-O`:

| address | symbol (abbreviated) |
|---|---|
| `0x110d070` | `generate<serve(...)::{lambda(int)#2}, serve(...)::{lambda(long,long,double,bool)#1}>(...) [clone .constprop.0]` |
| `0x1118cf2` | the same, `[clone .constprop.0] [clone .cold]` |
| `0x110a4b0` | `generate<once(...)::{lambda(int)#1}, once(...)::{lambda(long,long,double,bool)#1}>(...) [clone .constprop.0]` |
| `0x110a160`, `0x10fef40`, `0x10f82a0`, `0x111754a`, `0x1118b70` | further `once` copies; the capture truncated their suffixes |

Which copy the server runs is not a guess. `serve` is out of line at
`0x1110780`, and `objdump -d` shows exactly one call from inside it, at
`0x11137f7`:

```
11137f7:  call  110d070 <...Session8generateIZNS_L5serveERS0_EUliE0_...Eb.constprop.0>
```

So Path A means hooking `0x110d070` under a mangled name that embeds both lambda
signatures, after checking at that call site that it is still the copy `serve`
reaches. The name is not a contract: an upstream bump, a flag change, or a
different inlining decision renames the instantiation or removes the clone, and a
missed resolve is a fail-closed abort at install. The hook must also supply the
body, so Path A is upstream code copied into the feature and kept in step by
hand, not a seam with a stable address.

## `Engine::draft` throws on this checkpoint, so a late hook cannot help

`engine.cpp:8997`:

```cpp
if (!draft_ && !block_guess_) throw std::logic_error("draft: this model has no block that guesses ahead");
```

`next_` is null on one card and `draft_`/`block_guess_` are false for Sage, so any
call that reaches this body terminates the request. A seam that enabled a window
of more than one row without also supplying the rows would turn a missing draft
into a thrown exception, which is worse than the number it offers.

## `--lookup` is safe, and it is the only speculation Sage can run today

`guesses.hpp:67` returns `blocks && gate.ask()`, and `main.cpp:577` passes
`blocks = engine.drafts() && room && ...`. With `drafts()` false the call
short-circuits, `ask` is false, `Engine::draft` is never entered, and the round
falls through to `policy.choose(1, k, match)` — the repeat path
(`SuffixDrafter`), which needs no MTP tensor and no external checkpoint. So
`--lookup N` is the one switch that widens the round: `main.cpp:392` gives
`lookup > 0 || e.drafts()` the value
`std::min(e.max_window(), strata::spec::DraftPolicy::kMaxT)`, which is
`min(8, kMaxT)` on a default command line and `1` when neither holds. That is a
window of more than one row on a target with no drafter. `kMaxT` is 16
(`include/strata/spec/draft_policy.hpp:49`), so the width is `min(8, 16) = 8`
on a default command line, and nothing in that path can reach the throwing body
above.

That is a distinct lever from DFlash2 and must be measured as its own delivery:
its off-switch is the existing `--lookup 0`, and it has no dependence on the
taps or the checkpoint this feature loads. It does **not** change the engine's
layout - no `draft_` branch, no resized state pool - but "changes no allocation"
would be wrong: a speculative row calls `cover()` past `pos_`, which pushes the
KV mapping out and, under `exp_ && pool_on_`, hands the pool whatever the rows
need beyond `vpool_bytes()` by calling `shrink_cache()` (`engine.cpp:1706-1710`).
That is the expert cache giving up pieces, so a lookup window can cost resident
experts even though it costs the target no extra layout.

## What has been run

Measured on the pinned tree, host-only targets, no device and no service:

| check | result |
|---|---|
| `ninja -C build` host dflash2 targets (tap-prefix, draft-session, prefix, passive-capture, attention-rounding) | links, 4.73 s |
| `ctest --test-dir build -R dflash2` | 5/5 PASS, 0.22 s |
| `herd_dflash2_lookup_seam` compiles (GCC 15, `build-dflash2`) | one TU, no warnings |
| the hooked TU's compile line | `-fno-inline -fpatchable-function-entry=16 -fcf-protection=none` present for `src/spec/suffix_drafter.cpp` |
| `herd.dflash2_lookup_mapping` | PASS: empty proposal, seven rows, truncation, match span |
| `herd.dflash2_drained_adopt` | PASS: tap reduction, gap, foreign epoch, capacity and repeat refusals; a refused window stores nothing (`build-dflash2`, host) |
| `herd_dflash2_startup_install` links | resolves `strata::spec::SuffixDrafter::propose` from `strata_spec`, so a missing entry fails the link instead of installing nothing |
| `ctest --test-dir build-dflash2 -R dflash2` (an earlier tree, superseded) | 12/12 PASS, 0.25 s - adds `tap_provider`, `graph_binding`, `live_source`, `recurrent_rollback` |
| `g++ -fsyntax-only -Wall -Wextra -Werror` on `taps/src/graph_binding.cpp` and `tests/graph_binding_test.cpp` | clean |
| `hipcc --offload-arch=gfx1030 -fsyntax-only` on `taps/src/graph_capture.hip` | exit 0; one unused `--hip-link` warning from the driver, no diagnostic in the source |
| `ctest --test-dir build-dflash2 -R dflash2` (latest, after the two withdrawals) | 11/11 PASS, 0.24 s - `graph_ring` and the `Engine::open` hook were both withdrawn in review |

A whole-tree `cmake --build build-dflash2` was started and killed by its 1,500 s
deadline while HIP kernels were still compiling; it reported no diagnostic. The
dflash2 host targets were then built on their own. The current tree has eleven,
and all eleven pass; the twelve and the five in the table above are earlier tree
states, retitled there rather than deleted, because each names a test that still
exists today. So "the dflash2 tree compiles" is true for those targets, and the
engine-side HIP pieces the default build also carries are not covered by that
statement.

## The install call site: still missing

A seam is only mountable if something calls `install_lookup_seam`, and
`strata-poly` never asks a feature whether it wants a drafter: `main()` opens the
engine once (`main.cpp:2287`) and enters its command loop. `Engine::open` is a
**static, out-of-line** member (`engine.cpp:2051`) returning
`std::unique_ptr<Engine>`, so it looks like a library-level entry, and it is the
last moment before the first token at which a resident `Engine&` exists. A Dobby
replacement for it was written and withdrawn; two reasons, both structural:

- **The entry lives in a TU the fence forbids patching.** `Engine::open` is in
  `engine.cpp`, which is built without `-fno-inline
  -fpatchable-function-entry=16`; only `spec/suffix_drafter.cpp` carries that line.
  Applying the hook flags to the engine TU is not a local decision: `-fno-inline`
  across 8,500 lines would slow every engine path, which is the cost the seam was
  meant to avoid, so the entry is not patchable under this repo's rules.
- **Nothing can be mounted through it yet.** The checkpoint path is operator
  state, so a replacement would have to be handed a unit that turns a path into a
  `DraftSource` — device code that does not exist. A hook linked without it can
  only print a refusal, and a hook that cannot succeed is not a delivery.

So the honest state is: the target function is identified, the ABI obstacle is
understood (`std::unique_ptr` returns through a hidden pointer, so a replacement
is `void(std::unique_ptr<Engine>*, const Options&)`), and no code for it is in the
tree. When the device factory exists, whichever seam this repo grows must also
solve the compile-flag problem above or approach the call site from a TU it is
allowed to build with those flags.

Nothing has been installed into a running image, so nothing here shows that
Dobby rewrites any entry, that the policy chooses the window, or that any drafter
row is accepted. Those are the three device facts a delivery must measure.

That covers the loader, selector, state, proposal, prefix, session and capture
*logic*. It proves nothing about a device: no drafter row has been produced by
this tree. The fail-closed home for the graph path is
`taps/src/engine_capture.cpp:76` (`opt_.graphs`, `split_`, `in_step_`) and
`:83` (`halves_`, device, settled window); `herd.dflash2_passive_capture` is the
test that holds it. A future capture that accepts the graph path must move those
guards, not delete them.

## The build gate that hid all of it

`features/dflash2/CMakeLists.txt:6` is `option(HERD_BUILD_DFLASH2 "..." OFF)`, and
`features/CMakeLists.txt:5` calls `add_subdirectory(dflash2)` unconditionally, so a
default configure enters this directory, prints `herd: dflash2 disabled
(HERD_BUILD_DFLASH2=OFF)`, and generates **no `herd-dflash2-*` target at all**. Every
test and library in this contract exists only in a tree configured with
`-DHERD_BUILD_DFLASH2=ON`.

That is not a defect - a host-only diagnostic layer should not cost a default build
anything - but it has one consequence worth stating: `ctest -R dflash2` in a default
build tree passes by finding nothing to run, and reads exactly like success. The
verification commands in this document therefore start by naming the option, and any
claim that these tests pass must say which build directory it refers to.

## What is built, and what has no caller

Every component the drafter needs now compiles, most of them are host-tested, and
the parts that connect them exist as objects - but **no translation unit in this
tree assembles them into a running service**. Read the links below as parts, not as
a chain that executes:

```
plan_startup(getenv)        startup/src/startup.cpp        exists, tested
  -> StartupPlan            checkpoint + max_rows + refusal; decides INSTALL

plan_from_env(env)          integration/src/source_plan.cpp   exists, tested
  -> SourcePlan             checkpoint + DraftConfig; decides HOW to draft

PortsAssembly(engine)       integration/src/ports_assembly.cpp  exists, compiles
  -> assembly_provider      AssemblyProvider: shared_ptr<PortsAssembly>

make_source_factory(plan, provider)
                            integration/src/source_factory.cpp  exists, NOT exercised
  -> OwnedDraftSource       unique_ptr<DraftSource>(Engine&), co-owns the target

LiveSource(factory)         integration/src/live_source.cpp    exists, tested
  -> GgufDraftSource        driver/src/gguf_draft_source.cpp   exists, never run on Sage

BatchSeam(source, slots)    seam/src/batch_seam.cpp            exists, tested, unarmed
ring_drain(ring, plan)      taps/src/ring_drain.hip             exists, device-verified, no caller
adopt_drained(store, ...)   integration/src/drained_adopt.cpp   exists, tested, no caller
WindowCapture(ring, store)  integration/src/window_capture.cpp  exists, tested
CapturedTargetWindow        integration/src/window_capture.cpp  tested, no production caller

install_planned(source, plan)
                            startup/src/startup_install.cpp     exists, NOT tested here
  -> install_lookup_seam    patches the upstream propose
```

"NOT tested here" is exact: `startup/tests/startup_test.cpp:7` states that it
deliberately does not call `install_planned()`, because that translation unit
names `strata::spec::SuffixDrafter::propose` and linking it pulls in the pinned
engine's object file. `install_planned` compiles and links into the feature; no
test in this tree has ever called it.

`CapturedTargetWindow` composes `WindowCapture` with a `TargetWindow`: it arms
before the target evaluates, then after `keep` checks the advanced position and
commits only the kept rows. A failed target or commit poisons the binding. A
host test combines it with `WindowDriver`; no production path constructs it,
and it does not itself install a tail hook or capture prompt rows. The lookup
seam instead runs inside the upstream `Session` and does not use this adapter.
The following capture contracts remain important:

- **two generations, not one**. `PassiveCapture` needs a fresh `epoch` per arm;
  `CommittedRows::adopt` refuses a copy whose generation differs from the stored
  one. Passing the arm's generation to the store - which `adopt_drained` did -
  refuses every round after the first, and the only symptom is a prefix that
  stops growing. `adopt_drained` now takes `tag_epoch` and `store_epoch`
  separately, and `WindowCapture` keeps the store's for as long as rows live
  (`set_store_epoch` only while the store is empty);
- **the window is the ring's whole width, all taps**. `PassiveCapture::arm`
  quietly masks `layers` by `taps`, so a ring narrower than eight taps would arm
  "every layer" and leave the rest stale; the driver refuses such a ring at
  construction rather than on every round;
- every refusal disarms and leaves the store byte-identical, and `commit(kept)`
  takes `kept` from the caller because only the caller saw `keep(n)` - the ring
  also holds the rows the target rejected.

Two links are absent, and they are different faults:

1. **The ports exist, and nobody builds them.** `PortsAssembly` owns a
   `TargetTokenIO` over the engine's own token table and output matrix plus a
   `CommittedRows`, and `assembly_provider` hands that owner out. What is missing
   is the call: `strata-poly`'s `main()` has no constructor to add, and the one
   translation unit that could read the engine's private state -
   `taps/src/engine_capture.cpp` - refuses the graph path and the settled-window
   case on purpose (`:76`, `:83`). `make_ports_assembly` has no caller outside its
   own file either.
2. **Nothing calls the assembly.** No translation unit in this tree - upstream
   included - invokes `plan_startup`, `plan_from_env`, `make_source_factory`,
   `LiveSource`, or `install_planned`; the only callers of the new API are the
   tests. `source_factory.cpp` is compiled and linked into the feature (its three
   static assertions hold at build time) and has never been entered. There is no
   constructor in `strata-poly`'s `main()` to add, so the caller is the same
   missing hook the startup section names.

Consequence for anyone reading a service log: **no `LiveSource` is ever
constructed**, so no line reports a factory failure either. The seam prints
`calls`/`drafted`/`fell_back`, and with no caller those counters stay at zero
whatever the environment says.

### The environment these parsers read

Two parsers read one variable, and `HERD_DFLASH2_CHECKPOINT` is read by both:

| variable | read by | rule |
| --- | --- | --- |
| `HERD_DFLASH2_CHECKPOINT` | `plan_startup`, `plan_from_env` | required in both; a non-empty string decides install, and `plan_from_env` additionally refuses unless the path exists |
| `HERD_DFLASH2_MAX_ROWS` | `plan_startup` | integer `1..7`, default `kLookupMaxRows` |
| `HERD_DFLASH2_TEMPERATURE` | `plan_from_env` | finite float `0..100`; default `0`, i.e. greedy, matching a greedy target |
| `HERD_DFLASH2_TOP_K` | `plan_from_env` | integer `1..256`; default `16`, pinned at compile time to `GgufDraftSource::Config`'s own default (the code does not read the checkpoint's header) |
| `HERD_DFLASH2_SEED` | `plan_from_env` | exact unsigned decimal; default `0x5dece1fe5eed` |

Every field is parsed to its end and refused by name otherwise: `nan`, `inf`, a
negative temperature, a trailing character, and a seed past 2^64-1 are refusals,
not clamped values. `source_factory.cpp` static-asserts that this plan's three
defaults equal `GgufDraftSource::Config`'s, so the two cannot drift apart while
both compile.

**The double read of `HERD_DFLASH2_CHECKPOINT` is a live hazard, not a style
choice.** The two readers check different things: `plan_startup` accepts any
non-empty string and returns `should_install() == true`, while `plan_from_env`
refuses a path that does not exist. A caller that runs only `plan_startup`
therefore installs the seam for a path that will never load, and the counters
grow exactly as they would for a healthy drafter that always declines - the
failure mode this whole contract exists to prevent. Whatever caller is finally
written must run `plan_from_env` first and refuse to install on its refusal; the
two parsers are not yet merged, and merging them is the durable fix.

## What the ports layer now is, and the two hops it does not make

`integration/src/ports_assembly.cpp` owns the two halves of a live target, and it
is the first thing in this feature that hands the drafter one:

```
PortsAssembly(engine)           TargetTokenIO(engine)   the target's own token
                                CommittedRows           table, output matrix,
                                                        and committed rows
  -> ports()                    TargetPorts{io, prefix}  borrowed, both owned here
  -> assembly_provider(shared_ptr)                      hands out the owner
  -> make_source_factory(plan, provider)                real SourceFactory
  -> build_owned_source(plan, assembly)                 OwnedDraftSource: the
                                                        source co-owns the target
```

There is no `ports_provider` any more. It returned a `TargetPorts`, which is a pair
of raw references, and a factory that captured only its own `shared_ptr` gave the
source nothing to hold on to, so the most natural spelling of the call

```
auto src = make_source_factory(plan, ports_provider(make_ports_assembly(engine)))(engine);
```

was a use-after-free of the entire target: the factory temporary dies at the end of
that full-expression, the `shared_ptr` count reaches zero, and the first `propose()`
reads a destroyed `TargetTokenIO` and a prefix callback whose captured `this` is
gone. Nothing rejected it, and no counter in this feature could have shown it.

Two design facts are worth more than the code:

- **Ownership is a type, and it lives in the source, not in the factory.**
  `TargetPorts` holds a raw `TargetTokenIO*`, and its prefix callback captures the
  assembly's `this`, so whoever builds the ports must outlive the source built from
  them. `PortsAssembly` owns both halves, and `build_owned_source` wraps the drafter
  in `OwnedDraftSource`, which holds the `shared_ptr<PortsAssembly>` **and** the
  inner source, assembly declared first so the target is destroyed last. A caller
  may therefore destroy the factory the moment it holds the source - which is what
  `LiveSource` does - and the target still outlives every `propose()`. Making the
  factory carry the `shared_ptr` instead was the earlier design and it was not
  enough; the difference only showed up in the call shape above.
- **`TargetTokenIO` was already implemented** (`forward/model/src/draft_output.cpp`,
  target `herd_dflash2_target_io`, `-fno-access-control`) and needed no work; it
  is the piece that validates the target - single stream, unscaled embeddings,
  output matrix present - and throws otherwise. What was missing was the owner
  and the second half, not the IO.

`CommittedRows` is the second half, and it exists because the capture ring is
**not** history: `capture_window_rows` overwrites it with rejected candidates and
wraps. Only rows the caller saw `keep(n)` for are history, so the durable copy has
to be explicit. The store holds `[capacity][kTapLayers][kTapWidth]` - the ring's
own order, which is also `PrefixContext`'s declared `[rows, taps*hidden]`, so a
view is a copy and never a transpose - and answers `view(position)` with the
longest contiguous run ending at `position - 1`, with `taps`/`hidden` always
declared. Capacity and view limit are separate numbers: capacity is memory, the
limit is what a block can still attend to, and folding them into one would make
the limit unobservable and untestable.

Four invariants make that contract hold, and each one existed as a latent defect
before it was written down - all four are asserted in `herd.dflash2_committed_rows`:

- **the capacity bounds the store, not one copy.** `adopt` checks
  `rows() + count <= capacity()`, so two half-full copies cannot hold twice the
  declared memory while `capacity()` still reports the old number;
- **a copy must follow the stored history.** Its first position must exceed
  `newest()`. Sorted-within-the-copy is not enough: `newest()`, `view()`,
  `truncate_from()` and `forget_before()` all walk the tags oldest-first, and an
  out-of-order append leaves that walk reading a row that is not the newest while
  `rows()` still looks right;
- **one ring generation at a time.** A copy whose `epoch` differs from the stored
  rows' is refused, because those features belong to a buffer that has since been
  reused. Dropping the stale rows first (`truncate_from(0)`, after which `epoch()`
  reports 0) is the documented way to start a new generation;
- **the constructor refuses what it cannot answer** instead of coercing: a
  capacity below one row, a negative view limit, or a limit above the capacity is
  a caller's mistake, and a store that substituted its own number would report a
  bound nobody asked for.

`assembly_provider` also refuses an `Engine&` that is not the one the assembly was
built from (`PortsAssembly::borrowed_from`). An earlier comment claimed construction
enforced this; nothing did, and a round against a second engine would have been read
against the first engine's embeddings - fluent tokens for the wrong model, with every
counter in this feature healthy. That guard is compile-verified only: building a
`PortsAssembly` needs a real `strata::poly::Engine`, which no host test can supply,
so the check has never executed.

**Two hops are still missing, and they are different faults.**

1. *The copy exists, and nothing drives it.* `taps/src/ring_drain.hip` reads a span
   of committed ring rows back to the host: `plan_drain` resolves the slot arithmetic
   (at most two segments across the wrap) on the host with no device, and `drain_ring`
   copies per segment, synchronizes, then proves every copied tag carries the planned
   position under the ring's own epoch - a slot a later arm reused is refused, because
   its features are another window's under the right position. It refuses a partially
   armed window and a plan built for a different ring, whose span can overrun this one
   even when the first slot agrees. `herd.dflash2_ring_drain` does a real `hipMemcpy`
   round trip on the RX 6800 and returns 77 (skipped) with no card. But `grep drain_ring`
   finds no caller outside its own files: something has to invoke it after `keep(n)`,
   and that something is an engine hook, not this layer.
2. *Nothing calls the conversion between a drained window and the store.*
   `integration/src/drained_adopt.cpp` is that adapter now: `adopt_drained` reduces
   one tag per tap into the one position `CommittedRows::adopt` takes, refuses a row
   whose taps disagree, a row that does not follow its predecessor by one, a foreign
   ring generation, and any store refusal, without throwing. `herd.dflash2_drained_adopt`
   asserts each refusal and that a refused window leaves the store byte-identical.
   What it still has no caller for is the same engine hook hop 1 names: something must
   run `drain_ring` after `keep(n)` and hand its buffers to this function. The adapter
   is a link in the chain, not a running service, and no counter moves until the hook
   exists.

`capture_window_rows` cannot be that driver: it is a *driving* adapter that runs the
window itself (`e->window(...)`, then synchronizes), so it cannot be called from inside
a round the engine is already computing. The passive path (`taps/src/tail_seam.hip`,
`herd.dflash2_passive_capture`) is where a drain belongs - and it refuses the graph
path on purpose, which means the production `--batch 2` service, which runs captured
graphs, cannot arm at all. Until both hops exist, `view()` correctly returns zero rows,
the drafter proposes nothing, and the service reports the ordinary one-token path: an
honest absence, not a fake draft.

## What is not established

- **The one observation the operator still cannot make: why a bound source
  drafts nothing.** `LiveSource::Stats::failure` carries the factory's message
  (a missing checkpoint geometry, a device that would not allocate), and
  `herd.dflash2_live_source` asserts it is written for a throwing factory, for a
  factory that returns no source, and cleared on rebinding. But `describe()` in
  `startup/src/startup.cpp` prints `LookupSeamStats` only: `calls`, `drafted`,
  `fell_back`. So a service whose source failed to build shows `fell_back`
  growing to equal `calls` on every line, which is the same line a healthy
  drafter that always declines prints. `describe()` now names both causes when
  every asking round fell back, so the line no longer implies the drafter ran and
  lost; it still cannot say which one it was. Closing that needs one more field
  on `LookupSeamStats` (or a second accessor the seam fills from the source), and
  that is a change across `seam/`, `startup/` and their tests - not a one-line
  addition to `describe()`.

- `cover(pos_ + i + 1)` inside `draft()` reserves KV for speculative rows
  (`engine.cpp:1498` says a window may extend beyond `pos_`); its behaviour at
  `--kv q8_0 --max-context 262144` is unmeasured.
- `keep(n)` restoring thirty layers of Gated-DeltaNet recurrent state is the
  mechanism the single-sequence round relies on once a lookup window is cut
  short. It is **not** running in the shipped service: the configuration at
  `runtime/sage-a1p5/strata-sage-a1p5.json` passes `"--batch", "2"`, which
  decodes through the slot loop and never enters `Session::run`, so that round -
  and with it `keep()`'s rollback - has run only in the host tests below and on
  a `--batch 1` command line. Its cost and exactness are read from the source
  and checked by `state/tests/recurrent_rollback_test.cpp` (ctest
  `herd.dflash2_recurrent_rollback`). What is established:
  - `state_` and `snap_` are one contiguous `rec_n_`-float buffer
    (`engine.cpp:3846`, `rec_n_ = recurrent_floats()`), and `keep()` copies it
    whole. Thirty layers of conv and ssm state therefore roll back in a single
    `cudaMemcpy`; a per-layer or per-tensor omission is not representable.
  - `keep()` is guarded by `if (n < win_)` (`engine.cpp:8856`). A fully accepted
    window copies nothing and replays nothing, because the last window token
    leaves `state_` as the state to commit.
  - A partly accepted window restores the last snapshot inside the kept prefix
    and replays the rows after it. On this model that is **at most two rows** -
    see the window and table below - which is what `runtime.hpp:61` states its
    own way: "keep() puts up to two right tokens through the layers again".
  - Every mask contains bit 0 (`snap_tokens`, `engine.cpp:8756`), so
    `popcount(left) - 1` can never be -1 and no restore indexes before `snap_`.
    That is the only fail-closed property the arithmetic needs, and the test
    asserts it for every window and every table.
- What stays open about it: a restore that does replay rows is exact only if
  `run()` reproduces a row bit-for-bit under the same kernels. That is upstream's
  determinism assumption, not something measured here, and on this model it
  covers at most two rows.
- The window on this model is **eight**, and the round carries seven guesses.
  `opt_.window` is `recurrent_floats() == 0 || snaps_spread() ? 8 : 4`
  (`engine.cpp:3497`); `qwen35.hpp:29` overrides `snaps_spread()` to true, so
  eight, then narrowed by `min({window, prompt_batch, max_context})`. The tables
  are the spread ones: `snap_places_ = min(window - 1, kSnapPlaces) = min(7, 3)`
  (`engine.cpp:3856`, `runtime.hpp:66`), so tokens 0, 2 and 4 of a window of
  eight leave state. `kLookupMaxRows = 7` is therefore exactly right for Sage and
  not merely a ceiling.
- The acceptance rate of this drafter on Sage is unknown: nothing here shows
  the checkpoint's taps and this target's hidden states share a distribution.
- **The host-hook capture does not survive graph replay; the device-side one is
  built to.** `taps/src/engine_capture.cpp` and `taps/src/tail_seam.hip` compute
  a destination from host state, and `step()` runs `layer_head()`/`layer_tail()`
  on the host around a recorded body (`engine.cpp:7299-7313`, `7773-7923`), so a
  recording bakes the record-time destination into the replay and every later
  launch writes the wrong slot. Refusing `recording_` there is correct.
  `taps/src/graph_capture.hip` removes host state from the launch instead: the
  position comes from the engine's device buffer `at_` for recorded or direct
  replay bodies, and from `pos_` for ordinary direct calls (which do not update
  `at_`). The epoch comes from a device word. Stable graph arguments make replay
  possible, but the lifecycle, device status, accepted-row commit and prompt
  capture still need integration and device verification. `graph_capture.hpp` states
  what the caller owes that binding - buffers alive past the engine's last
  replay, `rows <= capacity`, rows matching the recording's key - and
  `check_binding` refuses any binding that breaks those rules rather than
  writing rows a consumer would trust under a wrong tag.
- The graph capture target builds when `HERD_BUILD_DFLASH2=ON`; no production
  module installs it and nothing has verified it on a device. Its launch
  arguments being replay-stable is an argument from the source, not a measurement, and the ring
  a consumer must drain before `capacity` more positions pass is a contract on
  paper until a run drains one.
- Path A (copying the round's control flow out of a private `Session`) is no
  longer needed for the single-sequence round: the lookup seam replaces the one
  library-level entry that round calls. The batched path is a different problem
  and is not a seam at all - see "The batch path is closed by `draft_`".

- Until those are run, a delivery must not describe DFlash2 as working.

## The process-level wire: who calls install, and with whose `Engine&`

The library layer exists and part of it is host-tested: `GgufDraftSource`
implements `DraftSource` (never run on Sage), `plan_startup` decides (tested),
`LiveSource` resolves lazily (tested), `install_planned` patches (compiles, never
called by a test - see above), and `plan_from_env`/`make_source_factory` parse the
selection settings (the parser is tested; the factory is not). What is missing is
a caller inside the shipped process, and that caller needs two things the feature
cannot invent: the checkpoint path, and a live `Engine&` for `GgufDraftSource`'s
`TargetTokenIO`. The second is the whole difficulty.

`GgufDraftSource::propose` reads the target's own embeddings and output matrix,
so the object can only be built after the weights are loaded and before the
first round. Read from the pinned source, the candidate entry points are:

| entry | out-of-line | reachable on Sage | verdict |
|---|---|---|---|
| `Engine::load_drafter` (3798) | yes | **no** - `engine.cpp:3484` calls it only `if (draft_)`, and `draft_` is false for a checkpoint with no `nextn.*` | dead |
| `Engine::cover` (1681) | yes | yes, but also during loading and non-generation paths | candidate only; TU is not patchable, lifecycle unresolved |
| `Engine::window` (8767) | yes | only on a lookup or draft round (`main.cpp:603`), i.e. after the first round already ran | too late for first-round install, fine for a late one |
| `Engine::keep` (8856) | yes | only when a window is cut short | too late |

The experiment has several missing links, not one wire: `Engine::cover` itself
lives in the large `engine.cpp` TU and is not currently patchable under the
repository's hook rules; even a safe entry would not drive ring epochs, drain and
commit only accepted rows, reset sequences, or handle every prefill/eval path.
Those contracts must be designed and verified before installing the lookup seam.

Two facts a wiring delivery must respect, both measured here:

- **The production command line disables the seam.** `runtime/sage-a1p5/strata-sage-a1p5.json:6`
  passes `"--batch", "2"`, which decodes through the slot loop that holds no
  `SuffixDrafter`. The seam would install and stay at zero calls. A serving
  delivery must run `--batch 1 --lookup 7` instead. That is not expected to be a
  throughput downgrade, and the expectation is an inference rather than a
  measurement of this path: the recorded zero-patch baseline is 84.12 tok/s at
  `--batch 1` against 70.62 at `--batch 2` for one stream, with no `--lookup` and
  no drafter in either run. `--lookup` costs draft proposals the baseline did not
  pay for, so the numbers bound the slot-loop versus single-stream cost and say
  nothing about the cost of drafting. `--lookup` is required, not optional: `look = lookup > 0 && most > 1`.
- **The experimental graph capture is not production-ready.** It uses a
  device-side tap for replay, but the graph ring lifecycle and accepted-row
  commit are not connected. The host-only `engine_capture.cpp` correctly
  refuses `opt_.graphs`, `split_` and `in_step_`; do not remove those guards.

Nothing in this section has been built or run. It records where the wire goes,
so the next delivery starts from a symbol and a command line instead of from a
search.

