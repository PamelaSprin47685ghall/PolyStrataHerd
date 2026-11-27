# Feature Modules (PolyStrataHerd)

The standing constitution applies. This skill owns one decision: how a change in
this repository becomes a feature module that a build, a binary, and a test can
each answer for by name.

## Job

Keep `third_party/upstream` (PolyStrata) unmodified, and put every behavioural
change in `features/<name>/` as a Dobby seam, a pure library, or a product-side
driver. The build knows three things: which modules were compiled, which were
selected, and which seams are live.

## Goal, from the user's side

A person building this tree can say which features they want:

```
cmake -S . -B build -DHERD_FEATURES="none"
cmake -S . -B build -DHERD_FEATURES="all,-<name>"
```

and get a binary that contains exactly those features and can say which ones it
carries and which are live.

## Version 1: the empty set

Version 1 declares no feature on purpose. `HERD_FEATURES=default` resolves to the
empty set, which is a legal configuration, not a placeholder. The binary carries
both ELF sections with only their anchors, prints `0 seam(s) live` under
`HERD_SEAM_TRACE=1`, and is behaviourally identical to the official engine.

Do not "add something so the tree looks used". A declared feature that pads,
hooks, or observes anything is a behavioural change and belongs in its own
delivery with its own numeric gate.

## Architecture

- `features/core` — kernel: descriptor types, selector, loader, registry. No
  upstream header, no product library.
- `features/core/probes/herd_smoke_seams.cpp` — the only TU that names seam
  targets, and it names its own `noinline` functions. Compiled with
  `HERD_PROBE_MAIN` into `herd-probe` only.
- `features/probes` — diagnostic probes, never shipped.
- `cmake/HerdFeatureModule.cmake` — the build contract for all of the above.
- A product (an upstream executable) attaches features explicitly:
  `herd_attach_features(<executable>)`. Never a static or object library.

## Adding a feature (later deliveries)

1. Create `features/<name>/` with its own `CMakeLists.txt` and one
   `herd_declare_feature(...)` call: option, sources, hook TUs, tests, all in one
   place. That keeps the gate and the source list from drifting.
2. List hook TUs relative to the upstream engine tree so
   `herd_apply_upstream_hook_flags` can apply `-fno-inline
   -fpatchable-function-entry=16` in the owning directory.
3. A seam target must be an out-of-line symbol in the pinned archive. A missed
   resolve must fail closed: abort, or a named refusal. Never a silent no-op.
4. A replacement must be bit-identical when its switch is off, and pass the
   numeric gate when on.
5. Add the module to `features/CMakeLists.txt` in dependency order.

## Verification

```sh
ctest --test-dir build -R herd --output-on-failure
PYTHONDONTWRITEBYTECODE=1 python3 tools/verify_modules.py
```

`herd_module_loader_test.cpp` exercises selection, dependency closure, exclusion,
cycles, unknown names, whitespace and determinism as a pure function.
`herd_registry_test.cpp` covers concurrent registration, concurrent
`install_all()`, idempotence, one dispatch per install, and re-entrant counts.
`herd_orphan_seam_test.cpp` proves an unknown owner aborts in its own image.
The probe proves the descriptor walk, resolver, trampoline and installer.

## Fences

`OBJECT` not `STATIC`; `[1]` + `aligned(8)` + null anchor; one `constructor(102)`
installer and no `constructor(101)` registrar; atomic spinlock with no dynamic
initialization; directory-scoped hook flags; no linkable aggregate;
`herd_attach_features` refuses non-executable targets; required CMake arguments
tested for definedness, not truthiness. Each has a measured failure behind it.
