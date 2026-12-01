# Private P1 Sage SAW owner

The configure options below record the historical experiment. To build a
current private target, use the root wip-sage preset; see [HANDOFF.md](../../HANDOFF.md).

This diagnostic is deliberately not a deployment path. The dedicated
`herd-p1-sage-logits` entry admits one local Sage model, batch zero, text only,
128 total rows, resident, no graph, draft, alternate attention or window. Build
with HIP, seams attached, `HERD_BUILD_KV_P1_TRACE=ON` and
`HERD_FEATURES=kv-p1-trace`. Then explicitly build target
`herd-p1-sage-logits`; it is not in the default build. It requires the
single module selector `HERD_MODULES=kv-p1-trace`. The normal CLI refuses
the owner even in a trace-enabled build.

The Sage control uses the pinned native Q8 attention. The candidate bypasses
native cache writes **and** reads on each of the ten full-attention layers;
it reuses the native Q/K/V projection, normalization/RoPE, output gate and
projection. GDN is unchanged. Packed data lives on device on the same stream.
Each prompt query sees only its own causal prefix, including self. An error
or unexpected dispatch fails the run; there is no Q8 fallback. Native Q8
allocation is intentionally retained but unused by those candidate layers;
this proves owner dispatch only, not memory capacity, allocation accounting,
archive restoration, concurrent sequences, long context or throughput.

A correctness audit found that the old G64 diagnostic read published the
layer frontier before the selected native replacement read could fail.
The guarded implementation lends only a provisional view to that read.
Publication occurs after the selected read fences and the gate/projection
launch check; abandonment leaves the old frontier unchanged and
invalidates the affected store(s), forbidding retry or fallback. A fake-HIP
host fault-injection regression covers the failure and dual-store checks.
This is per-layer fail-closed behavior, not whole-engine rollback. The
direct private CLI still requires an explicit ambient-option audit;
automated witnesses strip undeclared `STRATA_*`/`HERD_*` overrides.

A new private GPU relink after the guard fix (SHA-256
`708c7208ae1defbff92401adf821840475387fccd79f8079bb4bf341a0fb7099`)
replayed the existing unsealed engineering cases A→B→A in G64 native-reader
mode at the same 9,500-expert set. All three 33-row full-vocabulary
outputs and ordered owner coverage matched the prior warm replay;
the three output blobs were each compared byte for byte. This verifies
the successful path for those inputs, not actual device fault injection,
the dense comparison route on GPU, or a new candidate quality pass.

A separately verified jykj replay then ran the full CMake build (SHA-256
`fdf088173b19f0db10f3fa5590d179eff4941964aac57417dcb7ae9c0adce176`)
under the same 9,500-expert placement fingerprint `ae5cad4c13c114c5`.
It passed all ordered owner receipts and each of the three full-vocabulary
blobs matched the guarded relink byte for byte. This is evidence for the
full CMake image on the exposed short replay only. It establishes neither
an independent quality sample nor a long-context result.

Run on a free jykj GPU with the validated Sage GGUF:

```sh
python3 research/attention-reference/p1_logits_witness.py \
  --exe /path/to/isolated/overlay/features/kv-runtime/p1-trace/herd-p1-sage-logits \
  --model /path/to/Sage.gguf \
  --ids research/attention-reference/fixtures/sage-p1-staged.json \
  --out /path/to/fresh/staged-result
```

Repeat with `sage-p1-short.json`. Prompts are respectively 58 and 20 IDs
from the earlier staged and short real trace witness's Sage tokenizer.
Each fixture locks 32 forced IDs from its previously recorded Q8 control,
before any candidate output. Final prompt token is a separate eval so the
prefill calls have 57 and 19 rows. Each arm must succeed with identical token
receipts and exactly 33 full-vocabulary float32 rows (248,320 values per row,
32,778,240 bytes total). Candidate markers must cover every row at all ten
full-attention layers without gaps or overlaps, and control must emit none.
Only then compare KL(Q8‖SAW) mean ≤0.01, max ≤0.1, and top-1 agreement ≥95%.
Row zero predicts the first forced token, subsequent rows follow consumption
of a forced token; the final row predicts an unfed continuation.

This is the initial technical gate on two fixtures, not statistical proof of
95% agreement. The design's larger quality gate needs diverse independently
frozen continuations, at least 100 tested positions per important context
class and 2,000 total. Do not infer performance from this synchronous
reference path or promote it to the live service.

## jykj first result, 2026-11-29 UTC

The immediate GPU probe used a private relink of the pinned, hook-padded
engine objects with the new driver and owner (SHA-256
`a3fe9dbda76813e038f7737f417344629e5188eaf820e6deb87d46e210754d60`).
The separate from-source CMake target is a distinct build check.
Both staged arms exited zero with exact frozen IDs and full output sizes.
The candidate logged 340 paired write/read spans, covering all 90 tokens
on every full-attention layer. The first span had 57 prefill rows.
The control had no SAW-owner marker. GPU memory used before each arm
was 105,910,272 bytes. Six witness tests and the host store seam test
passed, including input/row/marker rejection and store error checks.

| Frozen fixture | Prompt / forced | Mean KL | Max KL | Top-1 | Technical gate |
|---|---:|---:|---:|---:|---|
| Staged Fenwick | 58 / 32 | 0.00189508 | 0.02560204 | 33/33 | Pass |
| Short Fenwick | 20 / 32 | 0.01323571 | 0.16551723 | 31/33 | Fail (all three limits) |

Both are the K-only rotation profile. Short coverage still proved all 52
rows per attention layer, with 340 paired spans. Rows 14 and 16 changed
argmax; row 23 was the worst KL. Failing this deliberately small gate blocks
promotion, not merely performance benchmarking. The next separate ablation
rotates both K and V (`--rotate-v`); no threshold changes. The garden fixture
was frozen before any ablation results, with literal chat-formatted prompt
and human-written continuation in the adjacent `.txt`, encoded together to
verify the prompt/continuation boundary. It is independent of Q8 generation.

The v2 private relink (SHA-256
`d8c163b59330ad62ef089f975d9273e781137a61255cd3647e409352913c9a39`)
produced a byte-identical short Q8 control. Its K+V-rotated short run
improved mean KL to 0.00711215 and max KL to 0.05988910 but reduced top-1
to 29/33. This **fails** the unchanged 95% gate; it is not a replacement
profile. The separate same-math one-launch-per-span kernel passed the
scalar-vs-span gfx1030 differential but was not used in any Sage receipt.
The independent, chat-formatted garden holdout (29 prompt / 32 forced) also
failed the K+V-rotated profile: mean KL 0.03897386, max KL 0.24090960,
top-1 31/33, exact 33 rows and complete owner coverage. Neither layout
advances to production. Preserve Q8 as the reference, then run a
higher-precision V isolation without changing the test thresholds or
treating a mixed-precision diagnostic as the S4/v1 production format.

The independent from-source `herd-p1-sage-logits` CMake target linked
successfully on jykj. Its first SHA-256 was
`1f67aee4b1bb95b7b4c5e35352ecea5d77b39c9f4a2bc349b31a8126a60c7a14`;
the linked binary was checked for the wrapped driver and rejected a
serve invocation. Keep the above model receipts attributed to their
respective private relinks, not to this separate build.

### Serial resident reset preflight

`p1_resident_witness.py` tests a private, bounded `A1 → B → A2` mode:
one batch-zero engine, one unchanged expert profile, identical per-case
call sizes, complete logits for all cases, no traffic or service path.
Use previously disclosed engineering fixtures, not sealed panel data.
A must use short prefill and a longer B uses the staged prefill; neither
their prompts nor their teacher-forced continuations are shared.

```sh
python3 research/attention-reference/p1_resident_witness.py \
  --exe /path/to/current/private/logits-driver --model /path/to/Sage.gguf \
  --a research/attention-reference/fixtures/sage-p1-holdout-garden.json \
  --b research/attention-reference/fixtures/sage-p1-staged.json \
  --experts 9500 --out /path/to/fresh/resident-result
```

Both control and G64/native-read owner get an independent fresh process
for each A1, B, A2, plus a separate process for the resident sequence.
These are parity checks **within** each arm, not precision claims
between them. The environment is sanitized; the only admitted STRATA
override is the same nonzero fixed expert count, and the actual count
and FNV pin must agree across all eight processes. The count is explicit
because a fixed profile flag alone does not prove that both arms chose
the same experts. If the count cannot fit, fail rather than comparing
a different count silently. The private driver fences the compute and
device at boundaries, verifies positions, recreates each experimental
owner, calls the pinned reset, then requires position zero. Any error
invalidates the entire individual process and cannot skip to the next
case. The witness rechecks each finite full-vocabulary file size and SHA,
validates case boundaries and all candidate layer/span markers, and
rejects binary identity changes during a run. A preflight pass, if
obtained, covers this sequential profile only; it does not clear G64
quality, generalize to real serving, or cover the independent panel.

The gfx1030 reset preflight passed on the isolated resident relink
(SHA-256 `8479d46ee70bc915d0f3cae6890d7fc675d2ce002d0352d44a9148042575cd93`).
All eight processes attested 9,500 experts, set FNV `ae5cad4c13c114c5`.
The cases were Garden (29 prompt + 32 forced) and staged Fenwick
(58 + 32). Both warm sequences enclosed phases at positions 61, 90,
and 61, with two confirmed resets to zero. Each warm case matched its
own fresh counterpart byte for byte (33 × 248,320 float32 logits), and
fresh A also repeated identically in both arms. The warm G64 owner
proved 1,020 exact causal read/write/native-route spans across ten
layers. This preflight does not compare Q8 quality to G64 quality and
is not the complete reset matrix or an acceptance-panel result.

The refreshed CMake graph also linked the dedicated driver and the
separately registered conversion test. Its logits executable SHA-256
`b9bf2e711650d7bdf4f677e9866b04d1c0df08c8c89ce75f229d40db14c58a9a`
is a separate build-provenance check. Attribute the GPU reset receipts
above only to the isolated relink that was actually executed.

### Effective-profile image exposed replay

The receipt-enabled relink SHA-256
`3c786083cb7fd9891322bd82a75c67f688f15039fdfba1b6048188df30823568`
completed an exposed A pair on jykj, one fresh process per arm. The
strict post-load checker matched both roles and the 9,500-expert
fingerprint `ae5cad4c13c114c5`. Both 33-row blobs matched their own
prior arm byte for byte, and the candidate had 340 ordered native
reader spans. Loader init paths for HIP, hipBLAS and rocBLAS were
identical across the pair under ROCm core-10.2; no build IDs or runtime
API version were attested by that capture.

Against Q8 in this particular fixed-9,500-expert replay, G64 had mean
forward KL 0.0120309438245, max 0.0550654408107, and top-1 31/33.
Mean KL and top-1 fail their existing gates. This is an exposed
short-sample reproducibility check, not the formal panel or the
separate frozen adapter's execution path.
