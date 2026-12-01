# P1 trace-only witness on jykj · 2026-11-29

A private native **Q8** trace observed Qwen35's real allocation, store,
and attention-entry paths. This is an adapter boundary check, not SAW
storage, nor live sparse, HachiWare or LeapQuant execution.

## Build and admission

The private CMake switch is HERD_BUILD_KV_P1_TRACE=ON and the explicit
build selection is HERD_FEATURES=kv-p1-trace. Leave both out of the
production configuration. The module descriptor itself also defaults off.

- Configure a new build directory with HIP, gfx1030, the pinned Dobby source,
  and both opt-in flags. The intentional private GNU ELF main wrapper checks
  the upstream argument allowlist before upstream parsing or GPU allocation.
- The Engine::open wrapper independently validates parsed options and the
  GGUF geometry before opening the model. The initial admitted mode is an
  offline text prompt, resident Q8, single sequence, --no-graphs --lookup 0
  --no-draft --window 1. Batch, service, imagery and cache management are
  not admitted; unexpected per-row batch, block-pass or speculative-window
  dispatch rejects instead of silently entering a different path.
- Only the exact runtime selection HERD_MODULES=kv-p1-trace activates this
  module. Mixed Turbo and implicit all selections were proved to fail before
  seam installation; the explicitly selected trace rejected --serve with
  exit 2 before model open.
- Configure generated the expected build selection, engine/qwen hook flags
  and main-wrap link argument. For this receipt the new trace object was
  compiled by that isolated CMake target, then relinked into a private
  executable with the pinned, already instrumentable build-turbo objects.
  This is **not** a from-scratch rebuild claim for that image.

## Actual model check

Same private binary SHA-256
5fa453a3b2a92d4b13110cd2fb5a2c52fc27b54db79fa41f600917a79b2d3042,
same verified Sage file and tokenizer as BASELINE-ASSETS.md, RX 6800.
The tokenizer encoded a 20-token Fenwick-tree prompt. With the trace
off and on, both processes exited 0 and all 32 output token IDs matched
exactly (stdout SHA-256
9e717a969fae08893a51e0d91654bcd07472b871a823f8dbd54117fcc45d066d).

| Observed trace event | Count |
| --- | ---: |
| Engine open | 1 |
| Qwen35 cache allocation entry | 1 |
| Attention store, multi-token calls | 10 |
| Attention entry, multi-token calls | 10 |
| Attention store, one-token calls | 320 |
| Attention entry, one-token calls | 320 |

Counts refer to host call boundaries, not kernel or device-memory events.
The first trace-disabled run emitted no counters. Nine CPU CTests including
the new admission fixture passed. The scope does not cover full logits,
archive, graph, multi-sequence, long-prefill capacity or numeric quality
with a different cache format. Existing solution and deployment unchanged.

To repeat the small check, pass the private executable, local model,
tokenizer and a fresh output directory to p1_trace_witness.py; it refuses a
busy or unobservable GPU before each model arm. Use the actual authorized
render user and do not stop anyone else's workload.

Next: capture native post-RoPE K and V at the verified store boundary into a
bounded read-only shadow on the same stream, compare SAW bytes/decoded rows
and attention against the CPU reference on real model rows, then introduce
one owner for both store and read under the same fail-closed profile.

## Real K/V shadow and archive fixture

The opt-in shadow witness now checks the codec with actual Sage post-RoPE K
and projected V. It queues copies and codec reads on the same producer stream
and synchronizes before returning to native code, so that stream cannot reuse
the aliased attention/recurrent scratch prematurely. Pinned host and device
scratch are private and bounded. Recorded/captured streams are refused. Only
row positions and comparison counts are logged; this is not timed as a
performance run.

Private image SHA-256
c7087451db93992ca39ff11eac45d3b29c172ae05fb1d8d9d7cd897bf283440a,
same isolated object build/relink approach as above. Set the witness's
--shadow flag; it keeps the native off-arm and requires two samples.
In the shadow arm a 20-token prompt gave:

| Phase | Logical positions (zero based) | Sampled K/V head pairs |
| --- | --- | ---: |
| Prefill | 0, 1 | 4 |
| First fed generation token | 20 | 2 |

An earlier probe mistook the separate single-row store of the last prompt
token at position 19 for decode. The corrected guard counts validated inline
prompt IDs and requires the generation sample at the true prompt boundary.
Across all six K/V head pairs, stored scales, packed bytes and decoded
channels matched the corresponding CPU reference exactly. Optional FP64
transform diagnostics on sampled K had zero differences as well. Both arms
again produced identical 32-token stdout and exited zero. Native Q8 still
owns all engine reads and writes. This check does not certify model quality
under SAW, a full attention-output comparison, or production performance.

The separate DenseRows archive research fixture validates the version,
format identity, widths and fixed section bounds before modifying outputs.
Its writer and readers execute in distinct processes: same-codec files pass;
same-width files with a different layout identity are refused. Ten CPU
CTests (including this fixture) passed. The header check is not payload
authentication or native persistence integration.

Next: compare complete shadow attention with the new provider in the
isolated profile, then wire one actual cache owner. Model quality,
archive integration and capacity remain separate gates.

## Full sampled causal-prefix attention witness

Run the private image through p1_trace_witness.py --attention for the
20-token fixture and again with --staged-prompt for the 58-token fixture.
Both include the previous selective codec check. In the latter fixture,
the actual native call had n=57, above the pinned 32-row threshold. Fused
and recorded alternatives were absent/explicitly refused; the ordinary
resident native branch was attend_batch rather than short-attend. The
candidate side still uses the reference SAW HIP kernel, not that native
backend or a tuned staged SAW kernel.

At layer index 3, a bounded same-stream capture checks each appended
position and keeps a complete causal prefix from logical zero, including
the current row. Actual post-RoPE Q for the final row of the observed call
is captured before scratch reuse. The witness checks all 16 Q heads (256
channels each, 8 per physical KV head) and compares weighted V before any
output gate/projection in three arms: raw FP64, independent FP64 using the
exact GPU-packed SAW representation, and actual SAW HIP attention. The
native pre-gate tensor itself is not compared. CPU fixture negatives
independently reject future-row leakage, omission of self, and interleaved
instead of grouped GQA.

Private image SHA-256
8590f221de2e8802659bb4b7eab4e96b9514e9d8463b75c4e25ec7f4f015e7a0
(private object build/relink as above). RX 6800, real Sage/local tokenizer:

| Fixture | Phase | Native call rows | Query position | Causal rows | Codec max / RMS error | HIP vs same packed FP64 max abs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 20-token | short prefill | 19 | 18 | 19 | 0.231849853 / 0.0545417503 | 6.56e-7 |
| 20-token | first decode | 1 | 20 | 21 | 0.303202351 / 0.0550045784 | 9.90e-7 |
| 58-token | staged prefill | 57 | 56 | 57 | 0.381613740 / 0.0488177677 | 8.61e-7 |
| 58-token | first decode | 1 | 58 | 59 | 0.287396016 / 0.0465641636 | 1.12e-6 |

No packed parity or GPU status mismatches; all 16,384 compared channels
met the diagnostic tolerance (2e-5 absolute + 1e-5 relative). In each
fixture, both runs exited zero and all 32 generated IDs matched with
the shadow off/on. This is a side-effect check: the native Q8 owner still
feeds the model. Measurable representation loss above is separate from
kernel error and not evidence that model quality meets the release gate.
No modified cache output, native archive, full logits or long-context
capacity check was performed. No performance claim from the synchronized
diagnostic. Next gate: a sole, isolated experimental store/read owner and
its teacher-forced full-vocabulary quality comparison.
