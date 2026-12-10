# Qwen4 Wiki memory

This is an opt-in OpenAI Chat Completions gateway. It leaves PolyStrata's
default server and pinned upstream tree unchanged. The Wiki database,
not the model checkpoint, is authoritative.

| Entry point | Scope |
| --- | --- |
| `wiki_memory.server` | HTTP proxy to a trusted native PolyStrata server; private Wiki CRUD, no owned disk cache |
| `wiki_memory.native_server` | Owns a single-slot Qwen4 engine; choose addressed images with `--objects`, or exact disk restore without it |
| `native/build_driver.py` | Builds the opt-in name mask and, with `--qsa-probe`, the addressed and cyclic bridges |
| `research/` | Native workers selected explicitly by the addressed launcher, plus separate reproducible controls and acceptance fixtures |

The reference proxy uses upstream Qwen4 chat-template rendering and tool
parsing unchanged. It does not need a second model. The same canonical Wiki
projection is used by the dedicated exact-cache launcher.

**What this reference proves:** a Bearer key selects a persistent Wiki; separate
keys with separate memory IDs cannot read each other's pages; requests fork a
snapshot; only successful Wiki CRUD can feed a write back; optimistic commits
reject stale writers; internal tool messages are not returned to the caller.
It preserves successful empty completions and emits a successful SSE terminal
event only after commit. SQLite is the source of truth; chat, thoughts, tool
arguments and transient answers are not stored by the gateway.

**Scope of the reference proxy:** it does not own the model's disk
snapshots or enforce a native token-name mask. The dedicated options
described below provide those capabilities. The proxy and exact checkpoint
mode do not perform local K/V updates or equilibrium initialization; addressed mode does. No mode guarantees
physical erasure of old caches, a production throughput result or
general model-quality parity. The Wiki snapshot is read
through actual internal read operations and rendered as native tool history;
canonical text is sent each turn. The stock backend may reuse token-prefix cache,
but the gateway does not assume any hit. On pinned `strata-poly`, the generic HTTP
`strata_prefix` hint emits a `GEN pin=N` option that the native parser ignores.
The gateway therefore does not offer that hint as an optimization.
Ordinary engine reuse is not a persistent Wiki checkpoint or an attestation of
physical deletion. If the backend reports
cached input for every engine turn, usage exposes the sum as
`prompt_tokens_details.cached_tokens`.

The proxy and exact mode provide correctness controls. Neither is used as a fallback
for an addressed image that fails validation.

## Run

Start the usual PolyStrata OpenAI server with Qwen4, with a matching tokenizer
and the native Qwen4 Jinja template. Set `HERD_WIKI_UPSTREAM_KEY` in the
gateway environment only if the underlying server requires it. Do not send the
Wiki to a third-party backend: it receives the caller's messages and Wiki contents.

Create a private state directory and a key map (never commit these files):

```sh
umask 077
mkdir -p ~/.local/state/herd-wiki
python3 - <<'PY'
import hashlib, json, pathlib, secrets
secret = secrets.token_urlsafe(32)
p = pathlib.Path.home() / ".local/state/herd-wiki/keys.json"
with p.open("x") as f:
    json.dump({hashlib.sha256(secret.encode()).hexdigest(): "local-wiki"}, f)
print(secret)
PY
PYTHONPATH=features/wiki-memory python3 -m wiki_memory.server \
  --db ~/.local/state/herd-wiki/wiki.db \
  --keys ~/.local/state/herd-wiki/keys.json \
  --upstream http://127.0.0.1:8080/v1 --model YOUR_SERVED_MODEL_ID
```

Use base URL `http://127.0.0.1:8488/v1` and the generated key. Ask it to
remember a fact, then ask for the fact in a **new request with no history**.
A cold start with the same DB recovers the canonical Wiki. Change a fact,
then check that the new request receives the replacement and not the old text.
Distinct key digests may intentionally map to the same memory ID to support
rotation, or to distinct IDs for isolation.

This reference supports one text completion, optional streaming and ordinary
function tools. Requests may stream visible text before maintenance; if the
model stops or attempts an external tool first, there is one bounded
maintenance-only repair through upstream `tool_choice: required`. Until a
successful maintenance call, no external tool is exposed. That is a server-side
boundary gate, **not** a same-sampling-pass constraint. The real target is to
replace repair with a native first-name allowlist at the function-name position,
leaving thinking and text untouched. Empty text and an ordinary `stop` are
valid when only maintenance occurred. The backend may not respect cancel
until the stream closes; text already sent cannot be retracted. On a conflict or
backend error an SSE response will not have a successful `[DONE]` marker.
Malformed native tool/control markup reported as visible text fails closed
rather than escaping to the public wire or committing an inconclusive request.
Literal native control tags are therefore not part of this reference's public
text surface.

Use local trusted clients only. The reference does not offer quotas,
backup/purge, or internet-facing auth hardening.

```sh
PYTHONPATH=features/wiki-memory python3 -m unittest discover -s features/wiki-memory/tests -v
```

For initial pages, the local administrator can import a JSON object of
`{"page title":"Markdown body"}` in one transaction. Duplicate titles are rejected;
there is no remote management endpoint.

```sh
PYTHONPATH=features/wiki-memory python3 -m wiki_memory.import_pages \
  --db ~/.local/state/herd-wiki/wiki.db --memory-id local-wiki pages.json
```

With the pinned upstream submodule and its Jinja dependency installed, verify
the actual HTTP frontend, native Qwen4 Jinja, streamed tool parsing and the
prompt received by the engine (not model quality):

```sh
PYTHONPATH=features/wiki-memory:third_party/upstream/terminal \
  python3 features/wiki-memory/native_smoke.py
```

## Addressed native mode

Use the isolated driver built with `native/build_driver.py --qsa-probe`.
Keep the model, tokenizer, and the pinned upstream matching the native build.
Create the private key map as above, and provide paths to the reader and solver
workers in this feature:

```sh
PYTHONPATH=features/wiki-memory:third_party/upstream/terminal \
  python3 -m wiki_memory.native_server \
  --db "$state/wiki.db" --keys "$state/keys.json" \
  --archives "$state/archive" --objects "$state/images" \
  --engine "$private_build/strata-poly" --weights "$weights" \
  --tokenizer "$tokenizer" --require-name-gate \
  --native-reader features/wiki-memory/research/addressed_qsa_daemon.py \
  --cyclic-gdn-worker features/wiki-memory/research/cyclic_gdn_worker.py \
  --cyclic-qsa-worker features/wiki-memory/research/cyclic_qsa_worker.py \
  --context 4096 --read-context 1024
```

The HTTP service binds loopback and authenticates before initializing a Wiki.
The first request solves the actual native page ring and stores a manifest tied
to the namespace, revision, model assets, numerical workers (including their
local dependencies), and canonical token prefix. Later
requests use the immutable physical rows through the private reader. Immutable
tool-protocol rows come from a short native causal prefill of the control
prefix only; the editable Wiki pages and shared recurrent state come from the
native cyclic solve. The cyclic solve sees the controls as conditioning.
Both sets of rows keep their exact logical positions. A QSA pool that spans
the control/page boundary is assembled from the corresponding raw rows, not
from independently pooled fragments. The live
request may use a much smaller resident window than the logical Wiki; token
usage reflects the resident engine, not the number of logical rows queried.
Changing request tool schemas and effort does not rewrite the persistent Wiki.
On hosts with tight pinned-memory capacity, use `--mapped-experts` to skip
the upstream optional pinned host mirror. This retains the same weights and
quantization, but may trade prefill throughput for lower pinned RAM. The chosen
mode is part of the native image identity; use the same setting when reopening.


Writes evolve recurrent state from the real maintenance receipts. A replacement
uses the actual receipt's attention rows when its tool result contains a unique
token-identical donor span. Otherwise a private staged read and bounded seam
projection supply compatible rows, without advancing the persistent recurrent
state past the real receipt. Writes patch
only the affected logical row map, keep the unaffected physical pages, and
reassemble the incomplete QSA block from raw rows. A canonical tail append can
project the new page directly at its actual Wiki boundary without encoding
old pages again. The gateway commits text and the verified image pointer
together; a stale writer never returns a successful finish or a public tool
call.

Deletion is **best effort**. The supported behavior is that after deleting a
fact and writing different or opposite content, the old fact must not
override the new fact. No physical erasure, forensic absence, or fixed answer
between deletion and a new write is promised.

The current implementation uses an explicitly bounded native bootstrap window
and a file-backed reader. It is not a GPU-resident index or an unlimited
bootstrap implementation. Report any quality or device checks separately from
the small deterministic unit tests; do not infer general model-quality parity
or throughput from a synthetic witness.

### Reproduce the sparse Wiki restart check

With a matching addressed native binary, model, and tokenizer, run:

```sh
PYTHONPATH=features/wiki-memory:third_party/upstream/terminal \
  python3 features/wiki-memory/research/live_cyclic_sparse_native.py \
  --engine "$engine" --weights "$weights" --tokenizer "$tokenizer" \
  --out "$private_new_dir" --read-context 256 --sparse
```

This seeds synthetic pages, builds a 2,345-token logical prefix with 30 cyclic
GDN and 10 sparse QSA layers, and checks exact recall before and after the
process restarts with a 256-token read window. No prebuilt replay is used.
The manifest and SQLite revision must be unchanged by the restart read.
Use `--mapped-experts` if needed for the test host. The same fixture with
`--lifecycle --read-context 1024` starts with an empty Wiki and checks create,
in-place variable-length replacement, delete followed by different content,
and restart reads against exact synthetic values. It also checks that the
public SSE stream terminates successfully with the expected public tool
arguments and no private tool frames.

## GDN equilibrium oracle

`research/equilibrium.py` is a separate NumPy correctness oracle, not
wired into serving. With fixed normalized keys, values and activated gates,
one token is an affine map on each head's K-by-V state. Compile page maps by
rank-one updates, average the cyclic maps in linear-in-pages compositions,
and solve `(I - mean(A)) S = mean(B)` directly. This proves an equilibrium for
the mean map, not a common fixed point for every rotation; it neither solves
cross-layer QSA/conv boundary semantics nor estimates end-to-end pass cost.
Singular or poorly conditioned systems fail instead of quietly inventing state.

```sh
python3 features/wiki-memory/research/test_equilibrium.py
```

### Reproduce the native archive gate

`checkpoint_smoke.py` runs the stock single-slot engine three ways: continue
in the process that saved the state, restore in a fresh process, and evaluate
the full input cold. Give it a JSON array of 2,052 native token IDs (or set
`--prefix` for a different boundary). For Qwen4 with QSA ratio 4/top-k 2048,
2,051 prefix IDs plus one appended ID exercise the first length at which
not all pooled blocks fit. Length alone is not a trace of a specific kernel.

```sh
python3 features/wiki-memory/checkpoint_smoke.py \
  --tokens ids.json --out /path/to/private-new-dir /path/to/strata-poly /path/to/model.gguf \
  --max-context 2112 --prompt-batch 64 --kv q8_0 --no-graphs
```

The harness records binary, model and input digests, raw engine receipts
and per-arm counters. It fails unless live and restored each reuse 2,051 and
read 1, cold reads all 2,052, and all eight greedy continuation IDs agree.
This checks native cross-process replay, not durable gateway cache integration,
full-vocabulary logit parity or an edited-Wiki fast path. Use synthetic input;
a native state archive may contain prompt IDs. Keep the output private.

Pass `--edit-controls` before the engine path to mutate a token just after the
archive boundary and another just before it. The former must preserve the
anchor; the latter may reuse an earlier recurrent mark, never the changed
anchor. Both must match their respective cold continuation.

A JYSZ run used Qwen4-35B-A3B UD-IQ2_M on RTX 3070 Ti, native single-slot
engine with all Herd features disabled, Q8 KV, and no graphs or drafts. The
2051-token archive occupied 231,346,180 bytes. Live, restored and cold arms
reused/read 2051/1, 2051/1 and 0/2052, with identical eight greedy IDs. In
separate edit controls, changing token 2051 (zero-based) reused 2051; changing
token 2049 reused the earlier mark at 2048. Both matched their own cold
outputs. These are native engine receipts, not a Wiki serving feature or a
formal performance result.

### Optional dedicated native checkpoint server

Use a **separate** Qwen4 single-slot engine, not a shared or batch-enabled
server. This launcher owns the engine and serves only the Wiki gateway on
loopback. Point it at the matching tokenizer directory exported from the GGUF.
Use a private archive directory with ample free space; native SAVE requires
at least 4 GiB free even for small files.

```sh
PYTHONPATH=features/wiki-memory:third_party/upstream/terminal \
  python3 -m wiki_memory.native_server \
  --db ~/.local/state/herd-wiki/wiki.db \
  --keys ~/.local/state/herd-wiki/keys.json \
  --archives ~/.local/state/herd-wiki/archives \
  --engine /path/to/strata-poly --weights /path/to/qwen4.gguf \
  --tokenizer /path/to/tokenizer --context 8192
```

The cache takes its boundary from the final native token stream before the
caller's messages. It archives the committed Wiki projection, not the
conversation or the model's answer. A tenant, exact token prefix, engine, weights, renderer or configuration
change cannot select the old archive. By default the archive also binds to
the committed Wiki revision. Ordinary cold serving remains the fallback if native RESTORE refuses
a file. Cache setup uses real prefill; that work is not reported as prior
cached input. Scope is text-only. Archives can contain Wiki plaintext in the
form of token IDs; treat them like the database. Obsolete files are not
physically erased by a Wiki update. Do not expose this reference on the
internet. A single launcher owns its archive directory. It caps published
archives at 4 GiB by default (`--archive-mib`), evicting older saves first; one
in-progress native save can temporarily use extra space.

For acceptance, pass `--engine-log` with a private new path for each run.
Check the native `session saved` and `session restored` receipts as well as
the first request's actual `reused + read` counters in the second process.
A warm process alone cannot verify disk restore.

### Optional native first-tool name gate

Build a separate product driver from an existing, complete Ninja
`strata-poly` build and its compile database. The source transform
recognizes only the pinned upstream main TU and does not change it or the
original binary. Reuse the same compiler, engine objects, and linked libraries.

```sh
python3 features/wiki-memory/native/build_driver.py \
  --build /path/to/complete/ninja-build --out /path/to/new/private/driver
```

With this separate `strata-poly`, add `--require-name-gate` to the dedicated
Wiki launcher. It refuses to enable the option on a regular engine. For the
first turn requiring maintenance, the driver masks illegal token continuations
of the **canonical Qwen4 XML function-name field** before the host sampler.
Text before the opener is unconstrained; arguments and later tool names
are not masked. Greedy GPU token selection and speculation cannot bypass the
gate in that single-slot driver. The existing gateway checks still apply to
malformed output and ensure that failure to execute maintenance cannot
complete successfully. This is not a general grammar for every recovery
dialect accepted by the HTTP parser, nor a formal throughput result.

### Narrow real-model receipts

- Dedicated Wiki HTTP restart: a fresh Qwen4 process restored 690 Wiki prefix
  tokens from a 136 MiB archive. Its first native prompt read 27 new tokens
  and recalled the exact synthetic fact. The subsequent turn used its
  already-resident cache (732 reused, 18 read); only one disk restore.
- Separate opt-in name-gate driver, built from the pinned CUDA recipe and
  exercised through the same HTTP entrance: the first native completion
  reported five masked sampling steps and completed Wiki maintenance. The
  next native completion had no name-mask receipt and returned the exact
  synthetic label. This checks path activation, not performance or all
  malformed tool syntaxes.
- `research/qsa_edit.py` compares text-only fixed-projection row transport
  against full repooling of the same rows. It reuses complete blocks with
  unchanged membership and repools after alignment breaks, keeping incomplete
  raw keys outside the pooled index. It does not supply freshly contextualized
  projections, reconstruct the DeltaNet state for an edit, or mutate the
  serving model's state. The production Wiki edit still generates or restores
  only an exact prefix for the committed revision.

For isolated research, build the separate driver with `--qsa-probe`.
On synthetic text-only runs, `HERD_WIKI_QSA_PROBE` records one layer's
raw index projections and native pooled keys; `HERD_WIKI_GDN_PROBE`
records one head's before/after state and the normalized inputs of one
ordinary recurrent kernel call. Use private new paths. Do not set these on
a server with user traffic. The GDN probe intentionally uses the ordinary
native recurrent kernel for the observed call rather than its optional
MMA fast path. Run the corresponding `research/check_*_probe.py` on
the files with a Python environment containing NumPy.

On the test Qwen4 model, 39 synthetic input rows produced nine native
QSA blocks; the float64 pool oracle differed by at most 1.73e-6.
An aligned replacement with the same frozen projections reused eight
of nine blocks; a one-row insertion reused none of the shifted blocks.
For one GDN head (38 observed rows, dimension 128), the compiled affine
map matched the final native state within 1.69e-8 absolute error. Solving
the averaged rotation map on those inputs left a 1.12e-16 residual.
Neither probe writes serving state or establishes a full-model result
for a changed prompt.

Two additional **isolated synthetic write tests** prove the GPU layout, not
an edited Wiki's quality. At 2,052 visible rows, replacing one projected
QSA block before native score/top-k changed its score from 8.84542 to
6.96858; the other 512 scores were unchanged within 1e-6. Both arms reused
2,051 prefix tokens and read one. No K/V rows were changed in that test.
Separately, writing a solved equilibrium into one GDN head's allocation
was observed exactly at float32 before the ordinary native recurrent
kernel; the resulting state matched the affine prediction within 2.31e-8.
Other heads, PLE/convolution data, and the rest of the model were not
transplanted.

The first test uses `HERD_WIKI_QSA_SCORE_PROBE` with and without
`HERD_WIKI_QSA_BLOCK0_REPLACEMENT`; the latter file can be generated with
`check_qsa_probe.py --replacement-out`. For the second, emit the vector
with `check_gdn_probe.py --state-out`, pass it as
`HERD_WIKI_GDN_HEAD0_REPLACEMENT`, and verify the resulting capture with
`check_gdn_probe.py --state-expected`. These variables are only for the
diagnostic build and must not be used by a gateway serving real requests.

A separate same-position K/V splice probe uses the stock native archive
row geometry. It captures four donor rows from an isolated four-token
input (`HERD_WIKI_KV_CAPTURE_PAGE0`), restores a different 2,051-token
archive, and replaces rows 0–3 immediately before reading one suffix
token (`HERD_WIKI_KV_APPLY_PAGE0`). Readback
(`HERD_WIKI_KV_READBACK`) verified all 64,000 changed bytes matched the
donor exactly, and rows 4–7 were identical to the unmodified control.
Both restore arms reported 2,051 reused and one read. This deliberately
does not replace the rest of the causal state, test changed-Wiki recall,
or persist the mixed snapshot. A normal name-gate driver does not
compile any of these write controls.

### Exact rollback across Wiki revisions

The optional `--page-anchors` switch saves a second, immutable native
prefix ending before the last page when there are at least two pages,
and makes complete Wiki prefixes content-addressed. A new revision may
restore either only if it recomputes the same exact token digest under the
same tenant and engine identity. New pages append in creation order, so
the previous full snapshot can become the earlier-page anchor for an
append and again the full prefix after deleting the last page. For
replacement, the rest of the new Wiki is evaluated normally. If an earlier page or template option changes
the anchor tokens, the path does not match and the gateway rebuilds.
A miss can incur an extra archive write; this is not a blanket speedup
for small Wikis.

In two real HTTP processes, the second answered with the new label,
not the old one; its new 752-token Wiki projection restored 681 matching
tokens and read 71. It then read the current request tail in the normal
way. A separate exact-serving control also passed replacement, retained
facts, key isolation, deletion and absent lookup. These are exact suffix
replays, not the experimental skip-suffix candidate.

### Equal-length edit research

`research/live_transplant_experiment.py` runs a separate, diagnostic
driver on a synthetic, native-rendered Wiki. It restores an exact anchor,
computes only the changed aligned interval for the K/V donor, and evaluates
the rest against a separate native replay and cold encode. The old archive
is a positive stale-value control. The approximate branch carries old
suffix K/V, convolution/PLE and recurrent state, and cannot be saved as
a durable session. The default Wiki gateway never selects this branch.

In the first case, the native projection had 775 input tokens. Exact
replay read 115 tokens. The splice computed eight new donor rows plus
32 query rows (40 total), returned the new label and retained second
label, and did not return the old label. The old archive alone did return
the old label. This is one equal-length quality case, not evidence that
later causal state is exact, or that insert/delete can skip a suffix.

Aligned insert/delete experiments use `research/live_shift_experiment.py`
and the diagnostic-only driver. The shifted Q8 slab re-rotates/requantizes
K, leaves V bytes alone, and rotates the QSA pooled keys only for complete
four-token blocks. The old recurrent/PLE/convolution state is explicitly
approximate and never published. On the first synthetic fixture, deleting
the page moved 160 retained rows and read 35 new rows versus 195 under
exact replay; the deleted value was absent. Inserting a page also moved
160 rows and read 111 versus 271 exact, but returned a different project's
label. The insertion is a **quality failure**, not a speedup.
Use the normal exact gateway for all Wiki edits.

The GDN projection probe also supports a single entire layer:
`check_gdn_probe.py --group-state-out` emits the grouped equilibrium for
the observed inputs. The diagnostic driver accepts it with
`HERD_WIKI_GDN_ALL_HEADS=1` and `HERD_WIKI_GDN_LAYER_REPLACEMENT`.
On 32 heads of dimension 128, the native starting state matched the
uploaded float32 values exactly; the next native update agreed with the
grouped affine map within 1.63e-7 absolute error. This validates physical
layout and fixed-projection math for that layer, not a recurrent state
synthesized for all layers of an edited Wiki.

To reproduce the append/delete-tail receipt through three fresh HTTP
gateway processes, use `live_append_restart.py --help` with the opt-in
name-gate binary and the native tokenizer directory. The script creates
only fictional pages in a new private directory.

Inserting a page through synthetic approximate grafting was diagnosed
separately. Either an **oracle exact** recurrent state or an **oracle
exact** retained suffix K/V repaired that one failing answer. Each oracle
required an 864-row clean Wiki encode, so neither counts as localized
insertion. This does not isolate a single faulty component. Production
creation appends and uses exact earlier-page reuse; arbitrary middle
mutations continue to use exact replay.

The three-process lifecycle smoke passed on real Qwen4. After the model
created a new page, the next process reused 684 of 755 Wiki tokens and
computed the 71-token append. After the model deleted that last page, a
third process restored the same 684-token Wiki; its first request read
only the 30-token query tail. The deleted page answered UNKNOWN and the
unrelated page still recalled its exact label.

### Raw QSA material for arbitrary token-boundary edits (diagnostic)

The isolated `--qsa-probe` driver can write a private all-layer raw indexer
tape using `HERD_WIKI_QSA_RAW_TAPE` on a fresh sequential text-only prefill.
The engine's ordinary checkpoint keeps only the unfinished group, which is
not enough to derive new cross-boundary pools after a non-aligned edit.
`research/splice_qsa_rows.py` combines existing rows and donor rows without
rerunning their forward pass: it preserves V bytes, rebases K, and pools
raw indexer projections in the new order including the unfinished tail.
The tool is not a serving feature or an alternative to native mutable KV.

On Qwen4-35B-A3B UD-IQ2_M Q8, a fixed 384-token native-rendered fixture
captured 96 complete blocks at each of its ten QSA layers. The unmoved
K/V planes matched byte-for-byte; the reconstructed QSA planes matched
native at combined absolute and relative tolerances of 3e-5 (maximum
absolute error 4.46e-5). This checks the serializer and source projections.
It does not establish edited answer quality, persistence, or GDN updates.

### Live maintenance-state replacement witness (diagnostic)

`research/live_maintenance_evolution.py` selects a fixed synthetic
variable-length replacement using representability alone. The donor is the
uniquely matched token span in the successful, native Jinja-rendered
`wiki__replace` result. It compiles the replacement and the evolved
recurrent state from the same existing snapshot. No edited-Wiki prefill runs
on that branch. The old-state and full-prefill controls are separate.

On the real Qwen4 UD-IQ2_M Q8 model, the native receipt forward reused
1,195 Wiki tokens and read 113 new tokens. The edited branch reused its
1,193 Wiki tokens and read the 27-token query, for 140 calculated prompt
tokens after the original snapshot, compared with 1,220 for the cold
edited prompt. Both the cold and the evolved branch answered exactly
`crimson-82, silver-harbor-89`. With the same edited K/V but the old
recurrent state, the first answer was incorrectly `copper-harbor-89`.
This witness uses the complete post-maintenance state (including
conversation-dependent buffers), not an isolated causal attribution to
DeltaNet alone. The diagnostic remains unable to publish an archive.

### Circular initialization diagnostics (not enabled in serving)

The private diagnostic driver can solve the common analytic state in every
native GDN layer in one layerwise forward, run the original convolution and
recurrence on each page, and retain the shared state. PLE wraps both discrete
N-gram history and continuous dilated-convolution history. Its short circular
attention worker replaces the readout using the real Q/K/V projections and
retains the native output gate/projection. This worker is intentionally
bounded and is not the long-context sparse retrieval path. Experimental
cyclic or spliced states cannot be published with the stock archive command.

On a true 39-token prompt, all 30 GDN layers ran the 38-row, three-page
initialization in both rotations. The GDN-only first-layer state differed
by at most 1.86e-9; periodic PLE also brought layers 1 and 2 below 4e-9.
The first joint QSA+PLE+GDN run executed all 40 native layers, but the
whole-model rotation gate was **red**: layers through 6 were close, a
projection difference appeared at layer 7, and 24 later GDN states exceeded
the combined absolute/relative tolerance. These are execution and diagnostic
results, not a fully verified equilibrium or a serving claim.

The follow-up kept the solver's matrix composition order identical for
cyclically equal layer inputs. It reran the same two rotated real-model arms
without canonicalizing their incoming token order. All 30 stored recurrent
states are now **bitwise equal**, and both arms executed all ten circular
attention readouts. This addresses the observed round-off amplification on the
short fixture; it is not evidence that sparse serving or durable publication
has passed.

The separate sparse replacement witness uses a 3,606-token query against a
restored base, a remote updated label and retained label, and a nearby
similarly named decoy. Layer 3 native QSA considered 901 complete blocks and
selected 2,050 rows; the trace includes all changed/retained label rows.
The evolved and cold arms returned the exact same two labels. The equal-K/V
old-state arm returned two wrong labels. The evolved arm read 113 maintenance
tokens plus 27 query tokens, but staged 57,279,360 host bytes for this slab
fixture. That movement is not model computation, sparse device cache
management, or a zero-copy claim. This check restores then edits the base;
it is not a restart of an already published edited image.

### Restart from a durably committed edited image (diagnostic)

The sparse replacement's edited Q8 slab, raw tail and evolved state were
written as hash-checked immutable objects. SQLite committed the image digest
with the Wiki texts in one revision. A separate process reopened both stores,
verified the model, namespace, revision and canonical token digest, then
started a fresh native Qwen4 process. Native import loaded 123,453,320 bytes
of model rows/recurrent state/raw tail, with no Wiki prefill. The response
reused 3,579 of 3,606 prompt tokens, read only the 27-token query, and returned
both exact labels. A compact index-only scan and physically addressed gather
are independently unit-tested; this particular restart imports a whole
contiguous slab and does not attest zero-copy or application API integration.

The follow-up addressed mode persisted physical source rows and a three-span
logical layout. On a fresh engine import it loaded **zero Wiki K/V bytes**
into the engine (the 66,189,320 imported bytes were recurrent state and raw
tail), then used real Qwen projections and a bounded CPU index scan to
memory-map and gather only the shortlisted physical K/V. The last query
row in layer 3 selected 2,050 rows from 901 complete blocks, including
replacement rows from physical source offsets 3680–3684 rather than old
logical offsets 590–594. The two labels and generated token IDs matched
the contiguous import. Read accounting remains 3,579 reused / 27 read.
This opt-in experiment does not claim fast GPU-native address selection:
the CPU process-per-call witness took about 10.5 seconds of query prefill
and 15.1 seconds to generate 14 tokens. It is not the public API default.

The same fixture also runs through an owned, persistent Unix-socket reader
(`--addressed --daemon`) rather than starting Python for every attention call.
In the measured runs the 14 generated IDs were identical. Query prefill was
14.44 s (versus 10.51 s process-per-call) and decode was 4.93 s (versus 15.12 s);
one pair is not a stable latency benchmark and this remains a diagnostic.

The same native sparse harness now accepts `--operation create` or
`--operation delete`. The real Create arm reused 3,515 old rows and
forwarded the 62-token new canonical Jinja page; the subsequent query
reused 3,577 rows and read 29 tokens. It returned both exact labels.
Deletion physically removed 64 rows from the logical sequence and only
forwarded the 70-token maintenance suffix plus the query. The first
deletion case did **not** pass semantic acceptance: the cold comparator
also supplied the near decoy instead of UNKNOWN, and the evolved branch
did not return the required labels. The fixture with an explicit
exact-title instruction is a separate follow-up, not a relabeling of
that result.

### Addressed Wiki larger than the engine's working window (diagnostic)

With --resident-context 256, the real addressed reader loaded only the
last 19 token IDs as native sequence history, while its immutable Wiki
layout exposed 3,579 logical rows on disk. Relative phase was mapped back
to the global positions for Q, K and index queries. Native accounted for
19 resident rows plus 27 new query rows. The final selector still ranked
901 complete blocks and read only its shortlist, and all 14 output IDs
matched the 4,096-window control. This proves separation of the native
working window from the Wiki extent on this fixture, not model quality
beyond its trained RoPE context or API readiness.

### Delete authority diagnostics

After a real delete, an authoritative check may be needed for semantic
absence. A durable absence projection (no original page body) made
the cold control answer UNKNOWN but the local edit still failed. Neither
substituting an exact recurrent state nor refreshing 128 neighboring rows
repaired it. The oracle cold-KV replacement did, making residual or
contextual K/V the leading issue for this fixture. A real, fresh Wiki
read of the exact absent title in the query branch produced UNKNOWN and
the retained label, using 111 new branch tokens and 3,580 reused rows.
That is an explicit factual tool read, not postprocessing or a claim that
unassisted deletion recall passed. These controls are not serving defaults.

### Deletion contract

Deletion is best-effort semantic supersession, not forensic erasure. The
deleted page is no longer reachable through the committed logical layout.
Historical model activations or obsolete on-disk objects can still contain
traces. The acceptance criterion is that after installing a different or
opposing current fact, those traces do not override the new fact. An isolated
delete is not required to yield UNKNOWN; the diagnostic UNKNOWN experiments
above remain fault-localization evidence, not a release gate. The acceptance
fixture executes delete and create as two real operations, keeps an
old-snapshot positive control, and compares local-edit output against the
same newly authored cold Wiki.
