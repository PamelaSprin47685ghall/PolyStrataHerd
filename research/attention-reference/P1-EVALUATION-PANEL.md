# P1 evaluation panel: frozen short-context quality gate

**Status: protocol only.** No panel is frozen or measured by this document. The
existing short/staged and previously exercised holdout cases are regression
checks, not blind evidence for this panel. Previously sealed fixtures are not
panel inputs. A pass here would only cover the private short-context SAW
configuration measured, not long context, concurrency, service parity, capacity,
performance, or the four-module stack.

## Panel and sampling

Cross four **consumed-prefix length** bands with five task families: prose and
question answering, code and variable tracing, structured instructions, retrieval
and multi-key reasoning, and multilingual tasks. Assign each episode to one cell
before running either arm; secondary labels do not add to quotas. Choose ten
independent episodes per cell and eleven nonadjacent positions per episode:
**200 episodes, 2,200 positions**, 110 per cell, 550 per context band, 440 per
task family. Use several languages and scripts in the multilingual cell of
each band; do not use translations of other panel episodes as new episodes.

| Consumed-prefix band (inclusive) | Eligible rendered prompt length |
| --- | ---: |
| 16–47 | 16–27 |
| 48–71 | 37–51 |
| 72–95 | 61–75 |
| 96–127 | 86–96 |

For each episode let `p` be the token count of the real rendered chat prompt.
Freeze exactly 32 teacher-forced IDs. The driver emits 33 logits rows: at row
`r`, it has consumed `p+r` tokens. For the panel select eleven rows from
`0..31` in the assigned length band, separated by at least two row indices.
This prevents adjacent positions from being counted as independent coverage.
Row 32 is mandatory for the episode regression gate and diagnostic, but has
no next-token label in this protocol. At row `r < 32`, the expected next ID
is `forced_ids[r]`, not the token just ingested. Total consumed length
`p+32` is at most 128. The row count is fixed, not a surrogate for the
number of independent episodes.

Make selection reproducible without running a model. The eligible row
interval is the intersection of `0..31` and the band shifted by `p`. For its
`m` rows, there are `C(m-10, 11)` possible eleven-row tuples with gap ≥2:
subtract the zero-based tuple index from each row to map them to ordinary
combinations. Interpret SHA-256 of the canonical JSON array
`["p1-panel-row-v1", seed, episode_id]` as an unsigned big-endian integer.
Its remainder modulo the tuple count is the zero-based rank among those
tuples in ascending lexicographic order. Use combination unranking instead
of hashing every tuple. Freeze the selected row list. Reject an episode
with insufficient eligible rows during panel construction, not after
measuring it. Never pad with repeated filler or cut the chat template to
satisfy a bucket.

## Sources and freeze

* Use fixed human-authored or reference-computed canonical continuations,
  actual offline Sage tokenization and the pinned chat template with recorded
  settings. Encode the rendered prompt and the same prompt followed by the
  canonical assistant continuation. Require that the latter begins with all
  the exact prompt IDs and has at least 32 continuation IDs. Use its first
  32 continuation IDs. Reject an unstable tokenization boundary or an
  early special/termination token; do not splice independently encoded ID
  sequences. Verify content and any known answer before freeze. Neither
  candidate output nor native generation supplies the panel continuations.
* Local material includes original prose and code from the pinned upstream
  tree under its MIT notice. Verify provenance per excerpt: the root license
  is not permission to republish imported material or community submissions.
  Record upstream revision, source path/span and license/notice. Mix such
  real excerpts with deterministic original fixtures: varied records,
  multi-key queries, structured tasks and authored multilingual answers.
  Record generator version, seed and fixture license. No production or
  private user transcripts. Any additional public source must be pinned to
  exact content and carry verifiable permissions for the planned use.
* The pinned upstream `terminal/bench/prompts/standard-v1` is already a
  synthetic benchmark frozen for another tokenizer/template profile. It
  can inform task structure, not serve as an unseen Sage corpus. The upstream
  needle benchmark can repeat filler; do not use that sampler as evidence for
  non-repetitive long quality.
* Deduplicate before selecting cases: Unicode NFC, normalize line endings and
  collapse whitespace for **dedup keys only**, never for the tokenized input.
  Reject exact normalized prompt/continuation duplicates and identical
  prompt-plus-forced ID arrays. For prose and code, use one episode per
  source-document/function family, with no overlapping text spans across
  episodes or splits. For synthetic material, reserve whole template/story
  families by split; swapping only a constant, identifier, or language does
  not create an independent episode. Record stable family IDs; review
  near-duplicates and known overlap with tuning/regression corpora before
  freeze. Use the existing split registry/denylist without expanding or
  inspecting separately sealed fixtures.
* Pin the unchanged candidate executable and experiment options before the
  evaluator freezes the panel. Freeze suite ID, selection seed/version,
  ordered episode IDs, domain and band, split/family/source/license,
  source-content hashes or licensed payload reference, template/kwargs and
  tokenizer file hashes, prompt IDs, forced IDs, selected row indices and
  settings for both process arms. Include executable hash, model hash,
  pinned upstream and overlay revision/content hash, and overall expected
  counts in the run manifest. Use UTF-8 canonical JSON (NFC text fields,
  sorted keys, no insignificant whitespace, no floats in the identity
  record, one trailing LF) and SHA-256. For row-selection digests use the
  same serialization without the trailing LF. Record a fixed episode order
  and prespecified native-repeat subset covering all 20 cells. Keep the
  panel selection and contents out of tuning until the candidate is fixed
  and the attempt is accepted or rejected. A post-reveal change is a new
  attempt; do not call the revealed panel blind for that change.

## Paired execution and gate

Use one model, executable and tokenizer with identical frozen inputs; vary
only the declared experiment owner state. Run the native Q8 control and the
authoritative SAW candidate, batch zero, graphs/draft/lookahead off, no other
KV owner, faithful private-driver admissions. Require successful process exit
for both arms, exact IDs and actual options receipts, owner write/read coverage
at all expected positions on each attention layer only on the candidate, no
fallback, and exact full-vocabulary file sizes. Each arm/episode has
`33 × 248320 × 4 = 32,778,240` bytes. A missing, failed, malformed, nonfinite,
or short receipt invalidates the panel; it is not an exclusion and cannot
be replaced after freeze.

1. **Per episode:** preserve the existing gate on all 33 rows, including
   those not chosen for aggregation: forward KL `D_KL(native || candidate)`
   mean ≤ 0.01, maximum ≤ 0.1, and top-1 match ≥ 0.95 (at least 32/33).
   Report any failed episode; no favorable aggregate can override it.
2. **Panel:** check exact identity and all quotas before computing results.
   Apply the same limits independently to the 2,200 prespecified positions
   pooled, to each context band and task family, and to each of the 20
   context×task cells. Use unrounded values and report actual integer top-1
   counts/denominators. Do not average away an invalid receipt or an exceeded
   maximum. The existing regression witnesses remain separate requirements.
3. **Auxiliary:** report p50/p95/p99/max, top-k overlap, and absolute expected
   token ranks/NLL or their paired deltas on selected rows using the frozen
   human/reference continuations. Define ties by lower token ID, stable
   logsumexp for NLL, and document quantile convention and top-k. Report
   deterministic stratified cluster bootstrap intervals by resampling whole
   episodes, with replacement within each cell, preserving the selected
   positions per episode. Freeze and report the analysis seed and resample
   count. Do not treat neighboring rows as IID, call a pass a population
   guarantee, or use auxiliary metrics or intervals to override these gates.

Logits need not be bitwise identical. Accept small, unintended numerical
differences within the gates fixed before evaluation. A declared quantizer
may introduce its expected approximation error; do not alter or select
outputs, silently lower precision, skip required work, or loosen a gate
after observing scores. This does not relax any receipt or identity check.

Run the preselected native-repeat subset first: compare native vs native at
the same full-vocab rows in fresh processes, recording bit equality and any
drift with configuration and numerical evidence. A bit difference alone is
not a quality failure. Investigate drift before interpreting SAW deltas;
never subtract it from the reported candidate delta or relax a gate.
A full panel run must record all 200 complete episode pairs and failures,
with an immutable manifest and receipt chain across shards.

## Resource plan and resident replay prerequisite

The current private driver handles exactly one prompt/continuation per
process. The short panel is 400 model opens before native repeats
(approximately 17 hours of cold-open time if each open takes 150 seconds,
not a measured panel runtime). Run exclusive GPU shards with idle checks before
every process and fixed timeout/order; predeclare an alternating arm order
across pairs where the driver supports it, otherwise log the actual fixed
order. Do not enable engine batch or concatenate prompts to save opens.
All raw short logits together cost 13,111,296,000 bytes (about 12.21 GiB);
the selected rows alone cost 4,370,432,000 bytes (about 4.07 GiB). Neither
estimate includes logs or repeat runs. Budget disk before launch, compare
full episode files before any compaction, and retain receipts, row results,
hashes, and failure evidence per the declared retention policy. Shards are
checkpoints, never standalone panel passes.

Only a separately validated serial resident replay path may amortize model
opens. The pinned native `Engine::reset()` clears `state_` and resets
`pos_`/`ahead_pos_`; this does not attest a reset of independent SAW state,
nor by itself prove the required lifecycle. The private owner currently
excludes reset. Require explicit replay state lifecycle and per-episode owner
receipts: one sequence, position reset, every layer's logical packed/native
cache ownership, GDN recurrence and convolution state, logits staging,
async work completion and stale-cache inaccessibility. Before panel use,
compare both resident arms to their own same-input fresh-process results:
A→B→A, short after long, shuffled order, changed content of equal length, and
errors or refused admission before the next episode. Verify bit-for-bit
full-vocab replay parity, marker/position parity and no owner fallback.
Treat any failure as a block on the resident path, not an excuse to weaken
the isolated-process gate.

## Separate long-context panel

See [P1-LONG-ADMISSION.md](P1-LONG-ADMISSION.md) for the CPU input preflight
and distinctions between the available native routes.

Do not extend the 128-row private profile or reuse its results as proof at
long lengths. Qualify admitted long owner/replay modes independently at
approximately 8K, 32K, 64K, 128K, 262K and 524K, with exact token counts and
room for the declared continuation. Freeze a separate panel before seeing
candidate results: at least ten disjoint prompts and eleven nonadjacent
positions per length class (110/class), with diverse non-repeated authentic
text, retrieval depths, multi-key/late-question tasks and prespecified
boundary-adjacent vs interior diagnostics. Match native RoPE within each
pair; an experimental 524K YaRN profile needs the corresponding same-YaRN
Q8 or accurately labeled, validated controlled reference. An unavailable
reference, admission refusal, or OOM is not a pass.

Prerequisites include length-aware admission, a bounded file/stream manifest
rather than one huge argv token string, per-position native/candidate replay
alignment and verified memory/lifecycle receipts. Capacity, true concurrent
streams, graph parity, archive restore, generation quality and throughput
remain separate tests. Report exactly which lengths and modes ran; do not
extrapolate from any short or smaller-class success.

### Offline manifest tooling

`p1_panel_manifest.py select SEED EPISODE BAND PROMPT_LENGTH` implements
the frozen row selector. Run
`p1_panel_manifest.py verify MANIFEST --expected-sha256 FROZEN_SHA` to
reject changes to the externally frozen canonical manifest and check
its identity, quotas, exact token/row schema, provenance declarations
and split deduplication. The validator does not independently render or
tokenize the source text, confirm licensing or split registry completeness,
or turn synthetic validator fixtures into a real panel. The initial reset
preflight uses `p1_resident_witness.py`; it preserves every all-33 row and
does not support sparse observation for the acceptance gate.

Manifest verification is not execution verification. The existing single-pair
witness accepts an episode file and is not bound to the panel manifest; it
must not be used to claim a frozen-panel pass. Before scoring the panel,
bind the model and executable digests, effective profile and actual expert
placement to the manifest, derive token IDs and row selection from the
frozen episode, and retain both full-blob digests and per-row KL/top-1
outcomes. Single-episode aggregates cannot establish the selected-row
gates: for example, each of 200 episodes can pass at 32/33 while one
top-1 miss per episode on a selected row yields only 2,000/2,200 overall.
The single-pair witness now enforces the actual ordered owner footprint
(`prompt_count - 1` first, then prompt-last and all forced IDs as singleton
evals); it rejects a merged prompt even if the total row count is right.


### Per-pair evidence and recovery requirements

A pair can be staged and committed independently of the other episodes,
but aggregation starts only after all expected pairs and native-repeat
receipts reconcile to an externally pinned manifest and run identity.
For each pair bind its manifest SHA-256 and episode ID to the ordered
prompt, forced IDs and selected row indices. Separately state the verified
model, executable and actual profile/expert placement. Keep an explicit
control/candidate role in the receipt; swapping roles changes forward KL.

The single-pair scorer now checks that the exact bytes consumed for each
role match that arm's previously recorded digest, alongside per-row KL
and top-1 booleans. This rejects a finite, same-size replacement of an
already attested output even if the substituted scores look reasonable.
It cannot by itself prevent a coherent receipt from the wrong frozen
episode. Reconcile expected episode and row identity independently of
the receipt path or name; at shard aggregation reject missing, duplicated,
unexpected, or contradictory receipts.

Treat a missing or malformed final receipt as an incomplete pair, even
if complete-sized blobs are present. For an interrupted run retain that
attempt as evidence; only a new directory can stage a retry. The future
shard reconciler must select a unique committed receipt for the same
frozen episode and admit only an explicitly recorded recovery policy;
silently overwriting attempts or replacing a difficult episode is not
recovery. These checks do not themselves admit a formal panel run.

Run the CPU-only plan admission for one manifest episode with:

```sh
python3 research/attention-reference/p1_frozen_pair.py \
  --manifest /path/to/frozen.json --expected-sha256 EXTERNAL_PIN \
  --episode EPISODE_ID --exe /path/to/private/driver --model /path/to/Sage.gguf
```

It emits a hashed `preflight-only` plan derived from the pinned manifest,
with actual executable/model digests and desired per-arm environment. It
does not launch the engine or attest effective options or expert
placement. The legacy pair witness strips `STRATA_*`, so running it
separately does not execute the frozen plan or earn a panel result.

For the single-pair witness, the final JSON is published only after a
separate same-directory temporary file is serialized and flushed. A
create-if-absent link publishes it atomically without replacing an
existing receipt. The output directory is synced; this is not a
power-loss guarantee for the parent entry or every raw model blob.
Downstream readers must ignore temporary files and verify the final
receipt against the underlying artifacts.

Emit actual options after the engine opens, not a copy of the requested
arguments. In the pinned upstream `Engine::load`, resident KV can be
cleared after copying the request, and the effective speculative window
can be forced by the runtime. A future frozen pair must independently
attest both arms' effective context, batch, graph and draft flags, window,
Q8 layout, resident/grow/ring state, authority, and expert count and
placement; a SHA-256 on the requested plan proves none of those facts.
The separate native-long witness already rejects ready receipts with
changed KV growth or residency even if the input request matches. That
regression is a model for the private owner receipt, not a substitute
for it.

For a complete declared receipt bundle, `p1_panel_reconcile.py` checks
the 200 frozen episode identities and row selections, then computes the
gates for each complete episode and every selected grouping. Its output
is explicitly `offline-reconciled` and `formal_pass: false`: it has not
itself checked raw outputs, derivation, actual runtime options, or the
native-repeat requirements. Treat the manifest and role digests in a
bundle as declarations until the execution adapter has verified them.
An engine FNV fingerprint can be compared between arms as an observation,
but cannot stand in for a declared SHA-256 of the full expert inventory.

Do not use uniqueness of raw-logits hashes as a stand-in for uniqueness of
attempts: correct arms or episodes can legitimately produce the same bytes.
The execution-to-bundle conversion must instead bind each attempt's
episode and role to the frozen plan and keep the retry history, including
failures. Select a committed attempt by policy fixed before looking at its
quality; a valid low-quality attempt is not eligible for replacement merely
because it failed a quality gate. Recompute the row metrics in order from
the role-bound blobs before emitting the bundle. Regression examples
include a relabeled attempt, a same-size control/candidate swap (forward KL
is directional), reordered row metrics, competing successful attempts,
or a temporary receipt with no committed final result.

The private `p1_frozen_execute.py` entry point connects the pinned plan,
one fresh output directory, consecutive isolated control/candidate
processes, post-load receipts and row-level scores. It admits a regular
single-file model and launches using Linux descriptors. The descriptor
path was exercised on actual Sage on jykj using an exposed short-test
derivative in an explicitly synthetic engineering manifest. This is
one complete pair, not an independent quality sample: tested G64 mean
KL 0.0141906887896 and top-1 31/33 both missed their gates.
A `pair-verified` result is a complete
paired receipt, not a quality pass, a native-repeat receipt, or a
formal result. Idle sensing is not global GPU exclusivity.

The separate offline `p1_attempt_ledger.py` checks a pinned ledger's
attempt identities, order and retry policy. Operational failures remain
in the ledger; no attempt is allowed after a verified pair just to
improve its quality score. The checker does not establish that all
dispatches were recorded or that the declared evidence exists.
