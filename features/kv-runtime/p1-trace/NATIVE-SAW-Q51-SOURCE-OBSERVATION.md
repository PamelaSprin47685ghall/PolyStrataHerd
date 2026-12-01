# q51 source-row observation boundary

This is a static review of the pinned ordinary layer-39 store, the q51
bridge and the G64/Q8 producers; no new model or device measurements.
The verified typed geometry and 8+1 synthetic device witness answer
different questions. Neither is an observation of the real native
source-to-packed row mapping.

## One producer tap, two independent copies

1. The private observer already intercepts the return of the **original**
   ordinary `attn_store` while the owning stream and its K/V scratch are
   still live and before shadow encoding and native attention resume.
   Use that point, only at layer 39, with the independently admitted
   `SawReplayScope` phase and native position. The first span is [0,19),
   then 33 one-row spans ending at 52. Native scratch row `i` starts at
   `i*512+256` floats for physical head 1; destination row is absolute
   `native_first+i`. This source index must not come from a packed
   descriptor or encoder receipt. Do not queue a raw source pointer to
   read after the callback returns: the next layer may reuse that address.
2. Before any submission, bind both K/V spans to verified device
   allocations, check complete first/last byte extents and non-overlap
   with writable backing. Schedule two D2H pitch copies, height equal
   to the admitted span, row width 1,024 B, source pitch 2,048 B,
   destination pitch 1,024 B, into separate preallocated host planes.
   Poison the destination first. A successful fence on the owning
   uncaptured stream, success of **both** submissions, and finite
   complete host bytes are required. Where possible retire the new
   copies at the encoder's existing first stream fence: native scratch
   is still borrowed there, and stream order places the source copies
   before the encoder. That reuse requires passing D2H submission and
   retirement results explicitly; encoder success alone does not prove
   that both D2H copies were submitted. Unknown drain means fail closed,
   never unwind/free the destination while DMA may be using it.
3. Stage source coverage per span until the actual native endpoint
   commits with the same owner/sequence. Maintain exact absolute row
   coverage separately from float payloads so an all-zero but observed
   row is not conflated with an unobserved row. Require exactly
   [0,52), without overlap/holes, and retain one snapshot of Q15 from
   the existing producer tap. Inhibit a new authority-bearing receipt
   on any failed or mismatched span, even if a later packed read looks
   complete.
4. After the committed endpoint and before backing retirement,
   independently derive the four absolute packed plane addresses for
   layer 39/head 1, not from the merge's descriptor walk, and D2H
   extract them once with four pitch copies. Widths 128/8/256/16 B;
   source pitches 128/8/512/32 B; each destination pitch equals width.
   Verify arena, stream, generation and committed endpoint before
   scheduling and after completion. Exact bytes: 106,496 source K/V,
   21,216 packed K/V, plus 1,024 Q and 1,024 private output. Canonical
   use is LE F32 for source, Q and output; packed planes are stored
   separately in absolute row order. Do not serialize pointer values
   as cross-process identity. The supervisor's image/run/fixture pins
   bind sources and consumer result.

## What to compare, and why a single score would be insufficient

Verify packing **by independently observed absolute row** before comparing
the private output. For K, account for the four-stage FP32 Walsh transform
and stored FP16 scale followed by the corrected ties-to-even code choice;
the existing double diagnostic is a numerical reference, not an
automatic byte oracle for this transform. For native V the producer
computes FP32 `d=amax/127` and `id=1/d` before writing the FP16
representation of `d`; reconstructing codes using the decoded FP16
scale is **not** the producer algorithm. For example, take a group
whose maximum is about 127.05 and another element is about 0.5001.
Then `d ≈ 1.000394` stores as half 1, but the producer's normalized
element is about 0.499903 (code 0), while dividing by the stored half
produces 0.5001 (code 1). These strict inequalities have ample FP32
rounding margin. This is an analytic example, not a measured native
row mismatch. If arithmetic details differ,
label locally ambiguous scale/code boundaries instead of admitting a
blanket per-row tolerance or blaming row order. Reject wrong geometry,
incomplete coverage, nonfinite values or a different row identity
independently of numerical quantization. Identical packed rows can only
establish equality of content at their addresses, not distinguish
unobservable exchanges of equal bytes.

Finally compare the detached device output with an independent same-packed
CPU oracle. That comparison covers reduction and representation use;
if both consume the same incorrectly permuted data it does not prove
producer lineage. No current design step requires re-running the existing
q51 typed capture or the 8+1 device fixture. A later new observer image
can collect the missing evidence in one guarded 20+32 arm; it must not
publish the shadow result to the native engine route.

## Implemented host admission

`native_saw_q51_source_coverage.hpp` accepts only detached host views
of the exact scheduled source spans after both copy retirement and an
independently observed native/ledger commit. The receipt is withheld
until all 52 rows are present, and an early rejected span cannot be
replaced silently within this observer. The complete receipt is
read-only and can be obtained only at its original owner, sequence
and epoch. This is not the D2H adapter itself.

The standalone UBSan test covers the full 34-commit schedule, all four
combinations of copy and native completion, and seven late faults
(duplicate/gap, different stream, old revision, aliased planes, NaN,
and wrong extent), in one CPU run. It does not launch a device or
prove the provenance behind the host receipt.

## Opt-in bridge wiring (compiled, not run)

`NativeSawQ51Bridge(..., observe_lineage=true)` now also collects both
producer planes before shadow encode, batches the two copies behind one
explicit stream drain per captured layer-39 span, commits their host
receipt after the native endpoint and ledger commit, and extracts the
four packed planes in one batch at endpoint 52. Packed addresses use
independent constants, not the consumer descriptor walk. An unknown drain
terminates the private process before it can free a DMA destination.
This increment deliberately does not fuse the producer drain into an
encoder-success flag. Default off leaves normal capture behavior intact;
no existing archive is replaced. The bridge translation unit passes the
documented warnings-as-errors host syntax check against pinned HIP
headers. The separate private driver still needs integrated launch
qualification; no real-device q51 merge evidence has been collected.

## Same-packed contraction oracle

`native_saw_q51_packed_oracle.py` now independently reconstructs the
native F16 K and Q8 V for the two selected prefix lengths, 48 and 52,
from the exact detached four-plane byte layout. It computes the Walsh
inverse as a signed integer dot, not the device butterfly. Each group
shares a binary16 scale; even the largest 16-term integer sum needs
at most seven bits, so multiplying an 11-bit scale and dividing by four
remains exact in the valid FP32 range. There is one explicit F16 tie
round before the F64 score, matching the device decoder's materialization
boundary rather than an ideal unrounded rotated-domain dot. The
three-case CPU fixture checks the paired 47/48 swap, malformed late row,
and F16 rounding/overflow; the full result is invariant to the swap,
while the diagnostic crop must distinguish it. This checks contraction
from packed bytes, not whether those bytes came from native source
rows. Source-to-packed encoding remains a separate oracle.

`native_saw_q51_source_oracle.py` implements that separate check with
FP32 butterfly stages and native Q8's pre-half reciprocal. It lists
absolute row and plane discrepancies; it never treats a disagreement
as a provenance conclusion without distinguishing device rounding or
denormal handling. Three small CPU cases cover the pre-half rounding
example, a signed Walsh result, swapped absolute bytes and nonfinite
input. The combined lineage checker consumes the independently pinned
130,784-byte raw sidecar. It checks both outputs at 48/52 against the
same-packed oracle under a *diagnostic* elementwise bound
`max(2e-6, 2e-6*abs(reference))` fixed before model execution.
Its synthetic combined test distinguishes source evidence failure from
device-output failure. The checker does not attest capture identity
or original-logit parity; those are separate observer/runner receipts.
