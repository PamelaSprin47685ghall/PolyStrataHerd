# Private detached p19 transplant witness

`native_frozen_gdn_transplant.cpp` is a separate diagnostic image. Build it
from this checkout without altering the retained stock driver or the pinned
upstream kernel object. From the repository root:

```sh
R=/opt/rocm/core-10.2
S=features/leapquant-v3/private/native_frozen_gdn_transplant.cpp
O=build-turbo/upstream/CMakeFiles/strata-poly.dir/src/poly/kernels.cu.o
printf '%s  %s\n' 9a850fd8d1321be14e0c232d3ef2299697e405982653bcc6cd77380ef2abf137 "$O" | sha256sum -c
"$R/bin/amdclang++" -std=c++20 -O2 -Wall -Wextra -Werror -D__HIP_PLATFORM_AMD__=1 \
  -Ithird_party/upstream/engine/include -isystem "$R/include" -c "$S" -o "$X/transplant.o"
"$R/bin/amdclang++" "$X/transplant.o" "$O" -L"$R/lib" -Wl,-rpath,"$R/lib" \
  -lhipblas -lamdhip64 -l:libcrypto.so.3 -o "$X/leap-stock-gdn-transplant"
```

`X` must be a fresh private build directory. Pin its executable and exact
source, and retain the matched-control and frozen-source qualification
outside this image. CPU-only command (all file and hash checks, no HIP call):

```sh
"$X/leap-stock-gdn-transplant" --preflight 358637bd "$SPLIT/frozen.bin" "$SPLIT/actual.bin"
```

Run only after separate device/idle/authority and executable pin checks:

```sh
env -i PATH=/usr/bin:/bin LC_ALL=C HIP_VISIBLE_DEVICES=0 \
  ROCM_PATH=/opt/rocm/core-10.2 LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib \
  "$X/leap-stock-gdn-transplant" --standalone-stock-gdn-transplant 358637bd \
  "$SPLIT/frozen.bin" "$SPLIT/actual.bin" "$FRESH_OUTPUT"
```

The image verifies the in-memory SHA of the exact p57 pack and the full
retained replay, both independently pinned p19 planes, and causal p19
`B.past`. It checks a single visible HIP device, PCI 0000:07:00.0. It
allocates fresh private device state, checks nonoverlapping device and
host ranges, and verifies both device-state planes actually read back a
different known poison before import. H2D source staging is not a D2H
destination. Three distinct one-shot events retire the poison readback,
both imported-start readbacks, and the terminal readbacks respectively.
No recurrence launches before both imported planes match the source under
the import event. Opposite host destination sentinels make a missing copy
observable. Unknown stream drain fails the process without freeing buffers
into still-unproven work. Any nonzero exit invalidates the artifact.

The fresh file contains exactly 1,253,376 little-endian f32 values
(5,013,504 bytes): imported start `B.past`, imported start `B.s`, p57
`B.past`, p57 `B.s`, and the [19,57) post-RMS/SiLU, pre-W_o readout.
Require actual exit zero and exactly one expected completion line:

```text
LEAP_STOCK_GDN_TRANSPLANT_DONE pci=0000:07:00.0 range=19:57 observable=post-rms-silu-gate-pre-wo poison=verified imported=readback-exact state=disjoint events=3 values=1253376
```

Use independently collected output and retained hashes with
`native_frozen_gdn_transplant.audit`. The marker is not an external trace or
proof of HIP driver behavior. The proof combines code and binary provenance,
actual exit and checks, and cross-run bytes. It is not live restore,
compression, state-bank publication, complete-model validation, or a
performance result.

## Private staged p19→p20 admission

`p19_restore_handoff.hpp` adds a host-only exact restore gate for the
first continuation row. It checks the current original authority, the
new draft generation and disjoint two-plane regions under the same
experiment, run, stream, device, and layer. The draft import and the
first continuation (position 19, accepted frontier 20) must carry
distinct completed recording identities. The continuation must have
consumed the matching import recording. Both imported planes and the
full 4,096-float pre-W_o readout must match independent exact controls
in nonaliased host readbacks. One stale generation or unresolved
completion blocks the whole receipt; the gate never writes original
storage or publishes a live handle.

`p19_restore_handoff_test.cpp` uses one CPU fixture to cross the two
completion states with stale/current original authority, then checks
wrong endpoints, event mismatch/reuse, overlapping state or readback,
and an altered byte in either plane or in the final readout. These are
logical observations, not actual HIP events. The private adapter must
next supply observed event/allocator identities and freshly read-back
bytes, and serialize final selection against unchanged original
authority. Any later codec arm must not reinterpret this exact byte
gate as an approximation tolerance or a production acceptance result.

The opt-in generator `stage_p19_first_row.py` stages a new source from
the exact digest of the existing detached full-precision driver; it does
not edit that driver or invalidate its old image or receipts. The new
driver executes exactly [19,20) through the pinned stock convolution and
GDN kernels. It retains and reads both original private authority planes
from distinct device storage after completion, checks causal p20
`B.past`, and supplies the actual retired import/terminal event handles
and separate readbacks to the host gate. Row 19 in the independently
pinned retained whole and split outputs must already agree and is the
shared exact control. The p20 matrix is finite and retained, but there
is no independent p20 matrix byte oracle in the retained data. Neither
arm changes live engine state.

Build the staged TU like the original with one additional include search
path, `-Ifeatures/leapquant-v3/private`, and link the same independently
pinned stock kernel object. Run `--preflight 358637bd FROZEN_PACK
RETAINED_OUTPUT` before any hardware trial; this branch exits before the
first HIP call. Verified with AMD clang, the pinned object and the
already qualified retained artifacts: exit 0, empty stderr, and
`LEAP_P19_FIRST_ROW_PREFLIGHT_OK input_pins=4 phase=host_before_hip`.
The separate `--standalone-p19-first-row` mode needs fresh guarded
admission. If successful, it writes exactly 1,101,824 little-endian
F32 values: both staged start planes, both p20 planes, and one 4,096-cell
post-RMS/SiLU pre-W_o row. A stock one-row/multirow arithmetic difference
would reject the exact route rather than widening the gate; investigate
and report it before any claim of exact equivalence.

One guarded device launch at 2026-11-30 23:51:19 UTC passed on
0000:07:00.0 (prelaunch VRAM in use: 101,986,304 B), with exit 0 and
empty stderr. Linked image SHA-256:
`f7534cf5f0026cb89c9732f6760e15ab2bec303a415c54861a99d4176516888c`.
Candidate SHA-256:
`cc4748fbe845bec90551efea2363633127b51a744919e1a3a0ff7dec2a2e2724`.
An independent offline raw check (`check_p19_first_row.py`) matched
both imported p19 planes to the retained bytes, p20 causal past to the
frozen input, and the entire post-gate row 19 to both whole and split
controls. Row SHA-256:
`60d5c43fc2ccff601a69c642ae04f84116a6507642de40554c27fbc1c6948126`.
The old private authority was also read back bit-for-bit by the driver;
the raw output does not duplicate that readback. The p20 matrix has no
independent byte oracle. This does not exercise an active engine handle
swap or rollback, or validate codec import through such an adapter.
The separate archived rank-2 continuation already supplies the detached
codec residual measurements; do not rerun it to claim this integration.
