# Private near-four dispatch feasibility gate

No normal module registration, graph-captured path, dual-sequence path, or
serving activation is included. The provider accepts a current exact
singleton layer-local self-read loan, plus a genuine canonical flat
min-size arena. All four per-head plane slices must match the independently
walked contiguous descriptor at every partition; sparse/paged layouts are
unsupported. Q and detached output are full F32 16×256 device rows.
Scratch is caller-owned and disjoint; the provider never allocates.

## Two kernels, not a performance conclusion

- Partition launch: 32 rows × one physical head per CTA, with eight Q
  heads sharing K/V. Each signed INT4 inverse is an exact signed integer
  Walsh sum of 16 codes, multiplied by the common binary16 scale and
  one quarter in F32, then rounded to binary16 like the pinned decoder.
  The integer sum ≤112 times a binary16 mantissa fits F32 exactly
  (including the quarter). Q8 V uses the pinned load helper. Per-head
  scores use explicit F64 reduction and online maxima, mass and weighted
  sums. A bad row cannot write a completed partition.
- Join launch: one block per Q head checks the exact partition frontiers
  and joins all F64 partials in canonical order. A nonfinite or
  nonrepresentable final value cannot write a success receipt. A failed
  physical group can leave only partly written detached scratch; the
  entire row is then ineligible for downstream use.
- Exactly 64 bytes of host completion evidence and an owner-stream drain
  are required. Every head must report P; the live lease is checked again.
  Unknown drain is fail-stop. Successful return is not native publication;
  a wrapper must check its separate D2D publish retirement before the
  untouched sigmoid/gate and projection consume it.

At 640 rows there are at most 20 partitions per physical head and 40 CTA
partial records. Reusable global scratch is 660,864 B (165,264 B at P=129),
plus a separate 16 KiB detached result. Per-CTA declared shared payload is
17,664 B before backend overhead. The two private kernel launches do not
remove per-row collectives, FP64, partial reads/writes, native gate and
projection, or producer and fallback storage. No timing or memory saving
claim follows from launch count or grouped K/V reuse.

## One model-free comparator

The fixed comparator links the actual optimized stock Q8 singleton
attend and original mul_sigmoid from the pinned stock object (9a850fd8…).
P=129 and P=640 use identical exactly representable authored K/V and Q
in independent layouts. Stock uses its real n=1/dim256/Q16/KV2/chunk128/
score capacity640 shape; candidate uses G64/Q8 plus its actual custody
contract. Both invoke the native sigmoid on the same-sized destination
and exact gate operand. Stock already writes the destination directly
(no fictitious stock copy); candidate times real status/receipt, D2D
publication and separate drain before the stock gate. Both time final
drain. Projection is common and excluded, as are capacity setup and
authored H2D data preparation. This is not an encode or model speed test.

Untimed, verify all 4096 gated values for each route/prefix against an
independent analytic F64 calculation under fixed source tolerances.
Warm each route twice, then six paired blocks (three in each order).
Report per-prefix medians, MAD and paired packed/stock ratios. An
unfavorable result ends this provider for speed purposes; favorable
attention-only timing merits a distinct append-plus-custody comparator,
not formal or dual acceptance. After timing, a late KV1 poison must
reject before publication and leave the native destination sentinel
entirely unchanged. One synthetic prepared singleton is reused read-only
for fair timing, not as repeated native transition admission.

The sole device mode --fixed-device-compare requires an explicit one-use
guard, source and image pins, sole real PCI/idle checks, shared lock and
actual wait receipt. Compilation and static linkage do not execute it.

## Observed one-use disposition: structurally valid, speed NO-GO

One model-free process was admitted through the scoped owner namespace,
on PCI 0000:07:00.0 at 2026-12-01 00:57:46.035514197 UTC with 101,986,304 B
prelaunch VRAM. All four 4,096-cell analytic arms and both late poison
non-publication sentinels passed. Direct child and supervisor exits were
zero; stderr empty. The 16-entry sealed manifest SHA-256 is
3d4ca0c60451b1c0cf431991e26df17f1e64f15deedbab748c4526169de3c0f0.
The one predeclared speed rule at P=640 required median paired
packed/stock ≤0.85 and packed faster in at least five of six blocks.

| Prefix | Stock median [MAD] µs | Near-four median [MAD] µs | Paired ratio | Packed wins |
|---|---:|---:|---:|---:|
| 129 (descriptive) | 41.4225 [0.2625] | 171.506 [0.5065] | 4.15164 | 0/6 |
| 640 (decision) | 46.319 [0.3765] | 218.0645 [0.9435] | 4.66779 | 0/6 |

Do not wire this provider as a faster replacement or repeat to salvage
it. The two launch count was an architectural hypothesis, not a speed
bound. Per-row synchronization, FP64, partial payload and explicit
host receipt/publish retirement remain real costs. This single fixed
fixture does not assign their relative causes and does not measure
append, model throughput, dual sequence or released GPU memory. A
different provider must change the work/custody boundary materially
before another measurement, while preserving each correctness gate.

Reopen only for a materially different device-resident provider that
keeps exact per-head frontiers and validated finite output while replacing
the current FP64/SIMT partition reductions and retiring the publication
before the stock gate without adding an unqualified host round-trip.
Under the observed 46.319 µs stock median the 0.85 decision multiplier
corresponds to about 39.37 µs for the *whole* candidate attention,
receipt/publication, gate and retirement, not 39.37 µs for each
component or a stock timing guarantee. The actual rule remains paired
and requires at least five of six wins. Do not tune reduction order,
encoding or quality gates to pass this already observed fixture.
