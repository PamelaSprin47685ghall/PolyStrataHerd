# Full-head local attention diagnostic (private CPU only)

The diagnostic works on a caller-pinned immutable exact-copy snapshot of a
serialized CaptureBridge; it never creates or updates a bank. One physical
K/V head (D=256), one GQA query head, one V coordinate, and 1–8 retained rows
must match exactly. The query is the latest committed post-RoPE Q from that
same anchor layer, with GQA grouping checked. Both arms use the same
ordered support and positive explicit scale. No reordering, pruning,
future fitted rows, or previous snapshots are admitted.

This is the plain-text absolute-position branch of the pinned
`head_norm_rope_kernel<false>` only. The external model and rotary policy
identities must be independently qualified; nonzero digests are metadata,
not authentication. Before fitting, the diagnostic compares every native K
pair against the claimed plain-text RoPE at the absolute row position,
with split pairing j/j+n_rot/2, no axes/frequency/YaRN/recorded position.
It also checks the entire untouched tail byte-for-byte and insists on an
informative pair. It uses the existing relative pair diagnostic tolerance
(2e-6 times max(1, |pre0|, |pre1|)); it does not assert bit identity for
transcendentals or certify an externally supplied model. Positions are
restricted to this short (<128) diagnostic so host/device transcendental
differences are not assumed qualified at long context.

The two CPU fits read committed normalized pre-RoPE K and original V.
Only reconstructed K goes through the specified transform, once at the
absolute source position; native K and both V arms are not rotated. The
unscaled dot products and V coordinate then feed the existing bounded
local TV and coordinate helper. The result describes only these measured
pre-gate CPU logits and coordinate on identical support; it is not a bound
on device Q8 storage/scoring, a change of support, post-gate/whole-model
outputs, or an acceptance threshold.

The focused test uses fixed synthetic captured rows, a recorded fake event,
partial commit with rejected suffix, exact-copy snapshot, rank-one K and
both exact and truncated V. Negatives include wrong axis flag, theta,
split/tail, future position, stale snapshot, wrong GQA head, non-anchor
layer, pruned/invalid support, zero scale and unqualified policy.

## Event-backed accepted-prefix handoff (without any bank)

A completed ticket authorizes host visibility of the accepted lease; it
does not authorize a query to fit on the whole lease. If the accepted range
is [1,3) and the query is 1, training a rank-one basis on rows 1 and 2 can
erase row 1 even when attention itself only consumes row 1. For example,
V[1] = e255 while V[2] = 3e254: the two-row rank-one fit erases e255.
Removing future rows after the fit cannot repair this dependency.

`diagnose_accepted_prefix` requires the exact still-live accepted+completed
ticket and proves the fit/support is the contiguous portion of that lease
ending exactly at query: [ticket.base.committed, query+1). It reads same-layer
historical Q at that query using the ticket, not the newer last-anchor Q,
and computes both basis and scores from those exact rows. It does not pull
older rows from previous transactions. Such omission is intentional: this
is a lease-local support diagnostic, **not** the full attention support of
the model. The result carries the exact ticket and request (layer, physical
K/V head, expanded Q head, coordinate, rope policy, scale, ranks and IDs).
The receipt is past diagnostic evidence, not authority to replay or publish.

| Handoff requirement | Ready / next |
|---|---|
| Observer source and phase | Existing observer uses original native attention/store once, captures anchor post-RoPE Q, normalized pre-RoPE K via native RMS/weight, native post-RoPE K and original V. Explicit same-layer GQA group and typed host slab used by the CPU diagnostic. |
| Ordered acceptance | Existing real observer completes the recorded event, commits, then immediately revokes and retires. Future integration must invoke the private diagnostic synchronously **between successful commit and revoke**, under existing serialization. Retired receipts/logit artifacts alone cannot restore the ticket. No observer change made here. |
| Authorized vs causal | Exact ticket with lease/frontier/serial plus exact [base, query+1) proof before factorization. Tests reject accepted future rows, omitted kept rows, older unrelated rows, rejected suffix and consumed/forged ticket. |
| Bounded diagnostic | D=256, one layer/expanded Q head and corresponding physical K/V head, up to eight causal rows, one output coordinate, absolute position <128, verified plain text rotary metadata and explicit common scale. Existing 57-row prefill cannot be assessed at its final query by this bounded lease-prefix entry. A separate one-row decode capture can exercise the path, but cannot demonstrate multirow quality. |
| Not ready | No claim for unverified model/rotary identity, complete model support, device Q8/logits, multihead serving, factorized bank publish, or production acceptance. No GPU or actual observer attachment tested. |

## Separate opt-in native singleton source (not built into existing images)

The private replay/observer sources have a compile-only candidate behind
`HERD_HACHI_PRIVATE_SINGLETON_DIAG`. Define it consistently for **both**
`qwen35_capture_observer.cpp` and `hachi_capture_replay_main.cpp` in a
fresh private link. No CMake target or shipped executable enables it.
Then use the candidate-only prefix
`--singleton-model-sha QUALIFIED_SHA256` (in place of `--check-rope`)
with the existing four model/prompt/forced/new-output arguments. Check
that the SHA-256 of the unchanged model file actually loaded matches the
externally supplied identity; this flag does not hash or authenticate model
bytes. The fixture remains the exact replay's pinned exposed 58+32 CSV pair.
Both observer code paths preserve the original native outputs and normal
ticket detach/retirement. A witness throw is propagated after event cleanup;
it cannot yield a completed receipt. The old binaries/outputs need no edits.

The witness runs only at final forced position 89, after exact native
commit and completed event, while [89,90) still owns a live ticket.
It uses anchor layer 39, query head 9 / physical KV head 1, all 256 features,
V coordinate 255, and fixed rank 1 for both matrices. The policy fingerprint
uses pinned upstream revision, rotary layout/mode, and actual dimensions
and theta bits; the witness also checks native text turn, phase and absence
of images/recording. A fresh replay emits `HACHI_SINGLETON_DIAG` only after
all 33 finite logit rows were written and the output closed. Admission
failure, unavailable ticket, wrong phase/geometry or an uninformative
native rotation give no successful witness. Support is exactly the just-
accepted singleton; the earlier 89 model context rows remain part of the
original native model and are explicitly excluded from this diagnostic.
This is a causal full-width plumbing witness only. One row has TV zero
by definition and cannot show useful compression quality, any benefit,
or parity of full-context cached attention.

## First-lease multirow causal contract

The verified singleton leaves its preceding 89 rows outside the diagnostic.
For the separate private native candidate, request query 7 inside the existing
first accepted lease [0,57), with exact support [0,8), anchor layer 39, query
head 9 / physical K/V head 1, and predeclared coordinate and ranks. The
existing observer copies anchor Q for every row in the lease, not just its
last query. Invoke only after the same eval has committed and its event
completed, before revoke. No schedule change is necessary. The native
private singleton entry remains unchanged and still requires one row.

`diagnose_first_lease_prefix` refuses a later lease even when it has a valid
local prefix. In host regression, changing captured K/V/Q data after the
query, including an accepted future row, leaves the earlier fit and
diagnostic unchanged. The first lease removes the omitted-prior-row ambiguity
only for a separately confirmed native ordinary causal route. Even then,
this is a one-head, one-coordinate CPU comparison of the captured native
rows, not packed K/V attention parity, compression qualification, or a bank.

## Separate opt-in native first-lease source

Define `HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG` in a fresh private image in
both `qwen35_capture_observer.cpp` and `hachi_capture_replay_main.cpp`.
It is incompatible at compile time with the singleton feature; neither
affects the default shipped targets. Use
`--first-lease-model-sha QUALIFIED_SHA256` in place of `--check-rope` and
otherwise the same model/fixture/fresh-logits arguments. The caller must
independently pin the actual model bytes, loaded image and matched fixture.
The executable does not hash the model and does not authenticate process
manifests. Existing singleton and default CLI options and receipts are unchanged.

The witness requests the exact original first 57-row eval with logits
disabled; it can run only from zero native and capture frontiers. The
observer uses the unchanged native attention and store once, attributes
the same active layer, and establishes a completed event and exact commit
before the synchronous callback. The callback requires live ticket one
from revision zero to one, accepted [0,57), ordinary plain-text absolute
turns, no whole/speculative/streamed/graph route, and evaluates query 7
using native post-RoPE anchor Q, float-width captured K/V and the exact
ordered support [0,8) for *both* fits and attention. Ordinary-causal support
comes from the pinned `Qwen35::attn` route contract (with whole=false);
this is not an attestation of the actually executed device kernel or a
comparison of packed native attention results.

Layer 39, Q9/KV1, width 256, coordinate 255, and K/V rank pairs (1,1)
then (8,8) are fixed **before** seeing data. Rank 8 is the same-support
full-row control, not a guarantee of bit identity; each pair must obtain
the existing independent solver certificate. Invalid or ambiguous fits
fail closed, with no fallback rank or successful receipt. On callback
failure, the existing completed event is revoked and retired before the
throw propagates. A receipt never carries authority to reuse the ticket.

Only after all 34 captures and all 33 finite original logits rows complete
and the fresh logits file closes does the replay emit
`HACHI_FIRST_LEASE_DIAG_V1` followed by its existing completion receipt.
`check_first_lease.py` checks the original partition and expert receipt,
fixture digests, model identity, actual successful exit, pinned route and
live-ticket identifiers as reported, first native rotary evidence and
both rank metrics, and scans the untouched logits bytes. It deliberately
claims neither matched native output nor packed parity. A separate
matched native control is required for byte parity; this single
coordinate is not a compression acceptance test. No GPU witness has
yet been executed for this new image.
