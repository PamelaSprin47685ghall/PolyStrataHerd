# Smallest stock-compatible private codec activation

Static design only. The actual same-partition exact host handoff and
CPU codec prediction remain the controls; no model or device has been
run for this design.

## Do not replace the canonical slab

The contiguous `state_` address and each block's offsets are part of
the stock compatibility contract. `Qwen35::save_layer` subtracts
`B.past-state_` and copies both states as a unit. `Engine::seq_state`
rebases this offset onto the current sequence. The full-state load
and copy paths directly write the slab, while binding another
sequence can replace its base. A per-layer pointer swap exposes
inconsistent state to them and pointer subtraction can be invalid.
Replacing the complete slab would also require updating every
derived pointer and reader. A full 30-layer recurrent replica alone
would contain 65,863,680 B, before other model state or its snapshots.

The smallest actual activation experiment leaves every native pointer
unchanged. Add a **third, narrowly scoped GNU wrapper for stock
`strata::poly::gdn_step`**, under the existing private enclosing
`Qwen35::gdn` owner hook. Admit only uncaptured ordinary layer 0,
position 19, one row, exact device/stream and candidate generation;
refuse graph/MMA, speculative/snapshot, batch or sequence-change
branches. At this boundary the stock `lin_pair` and convolution have
already enqueued; the convolution alone advances canonical
`B.past` causally and does not touch `B.s`. The actual codec
changes only `B.s`, so that stock convolution must run just once.
Require the exact canonical matrix pointer and the real stock
`qkv_,alpha_,beta_,gated_` identities, dimensions, epsilon, and
null snapshot/zero flags. Check independently that the live p19
matrix belongs to the same-partition decoded capsule. A mere common
position is not sufficient.

## One legacy-compatible authority transition

1. Materialize the fixed decoded p19 `B.s` in one disjoint device
   matrix. Copy the queued stock convolution QKV and gate scalars
   to private writable scratch; the stock GDN kernel rewrites QKV,
   alpha and beta. Borrow only read-only z, dt, a and norm on the
   admitted stream. Use a separate gated output. The original
   GDN inputs, its output destination and canonical `B.s` remain
   untouched. A refusal **before the first candidate enqueue**
   can call the real `gdn_step` once, not repeat convolution or the
   enclosing GDN. Once a candidate enqueue is attempted, this
   private trial strictly chooses fail-stop over fallback.
2. Run the original GDN kernel against the private pair and scratch,
   qualify its own import and terminal events, and compare the
   result to the independently frozen controls using a predeclared
   diagnostic policy. If accepted in an **isolated fail-stop image**,
   queue the verified p20 matrix back into the existing `B.s` and
   verified gated output into the existing `gated_`. Retire the
   commit event on the owning stream before releasing the original
   call to stock W_o. No pointers were rebound and stock
   `B.past` is already the exact post-convolution value.
3. Do not promise rollback after any canonical write or unknown
   retirement. A private failure then exits and publishes no
   evidence/engine session. Ensure no external save/load/sequence
   reader enters while the exclusive trial owns the call. Only
   after stock eval actually accepts p20 and has drained, inspect
   canonical state (and optionally stock save/load) through existing
   addresses. A recoverable **live** commit would require a broader
   native transaction and protection of all subsequent layers' KV,
   state and readers; private process abort is not production rollback.

The single-row writable scratch is 8,192 QKV + 64 gate scalars +
4,096 gated values = 49,408 B. The private matrix adds 2,097,152 B,
so the minimum scratch/state footprint is about 2.05 MiB, excluding
optional evidence staging, initial independent control and allocator
overhead. The mechanism is not blocked by a whole-engine scratch
clone. It *does* retain the full native resident matrix and adds
one matrix import, one matrix/output writeback and event costs;
there is no evidence of a throughput or resident-memory reduction.
It can answer only whether a bounded codec restore can enter and
leave the stock state/readout layout at a declared boundary.

## Host finish gate and exact wrap qualification

`p19_canonical_finish.hpp` models ownership, stock-or-candidate once,
verified candidate admission, fresh canonical write retirement and
actual outer p20 completion. It gives no external reader access.
Distinct candidate import and terminal events, independently pinned
decoded payload, and verified output policy are all required before
the explicit write permit. Any uncertain I/O or transition failure
after the first attempt poisons the work and cannot use stock fallback.
The scoped C++20 UBSan fixture passed eight candidate-proof
combinations and three post-enqueue uncertainty phases.

`p19_gdn_step_link_witness.cpp` uses the exact stock signature and
forwards every call. Disassembly of the independently relinked input
objects proved both ordinary `gdn_step` callsites land on the wrapper,
the batched `gdn_step_seqs` call stays native, and forwarding uses
the exact original. The witness image
`c56585a196ed2d9e322dc425427ce125af31e3f15b403bf18cda55f4d84537c0`
was never executed and has no activation path.

Long-lived compression warrants a different design for native
save/load/sequence compatibility and adoption.

## Fixed opt-in image and one bounded execution

`p19_codec_activation.hpp/.cpp` implements the isolated one-row
activation. At the GDN hook it compares the live p19 pair to the
sealed same-partition control. At the exact wrapped step it requires
the actual Qwen hook operands, compares all eight live projected/gate
and static slices, and verifies that the untouched stock convolution
already produced the exact p20 `B.past`. It then stages the decoded
matrix and writable kernel inputs in disjoint workspace. It requires
exact decoded import and separate candidate terminal completion;
fixed internal diagnostics are `max |GPU row - CPU codec oracle| ≤ 2e-6`
and `max |candidate p20 matrix - native p20 matrix| ≤ 2.8e-4`.
Both were specified before any active run. They are not formal
model quality thresholds. Only then can a distinct commit event
retire canonical matrix/gated copies with exact readback before
stock returns to its own W_o. The outer result is inspectable only
after actual p20 and exact final canonical matrix/past checks.

`stage_p19_codec_activation.py` reuses the hash-pinned native-trial
startup template to produce an explicit six-argument-pair driver:
inherited model FD, anchored prefix path, inherited same-run native
FD, codec matrix FD, CPU prediction FD, and fresh private output.
The externally supervising caller must open, verify and retain
precisely the prior independent SHA/stamps for each inherited file
across child wait. The new driver does not perform an extra model
hash or permit arbitrary replay. Compiler/link/disassembly checks
verified 29 exact inputs and preserved stock convolution and batch
call sites. The final receipt-enabled active image SHA-256 is
`861ff6749abaa5383a5d81a3c68fd798c728ef2cdc73d420fd028329a8bdffe4`.

`p19_canonical_admission.py` checked the exact image, model and all
input/namespace descriptors without ever launching a HIP executable.
It preflights the two explicit ROCm SONAME mappings and matched
library bytes, and retains the model FD with its prior streamed
identity without re-reading the GGUF payload. A successful runtime
receipt will expose three distinct same-process event identifiers
and the complete canonical `B.past`, `B.s` read at the accepted
outer p20 endpoint plus actual gated readback before stock W_o
(2,211,840 bytes). The offline checker requires an independent
successful wait and expert FNV, validates both quantitative diagnostics
against retained exact controls, and confirms exact `B.past`.

One authorized guarded run at 2026-12-01 00:25:02 UTC (PCI
0000:07:00.0, 101,986,304 B VRAM in use immediately before launch)
recorded child exit 0 and distinct import, candidate terminal and
canonical commit events. The actual canonical gated readback was
verified before returning to stock W_o, and canonical state remained
valid through the accepted p20. Independent checker confirmed the
exact unchanged `B.past`, the 9,500-expert FNV
`ae5cad4c13c114c5`, and the full 2,211,840-byte result SHA-256
`ccff77293190e425c4a2acbb9300f1839d3a23304b2ea4277aef080f2dfe873c`.
The active matrix max/RMS error vs native was
2.69644777e-4 / 1.58524781e-5. The active pre-W_o row max/RMS error
vs the separate CPU codec oracle was 1.85609215e-8 / 5.19840176e-10;
vs the same-partition exact native row it was
1.89798186e-4 / 1.12608565e-5. Both predeclared diagnostic bounds
passed without tuning, repeat, or a new control.

This qualifies one isolated active boundary, not production
save/load/sequence, recoverable rollback, resident memory reduction,
or formal model speed or quality.
