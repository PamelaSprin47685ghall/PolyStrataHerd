# Native-shaped actual sparse shadow: compile-only protocol

Reuse **only** the already exposed native Stage1 8K replay's identical
8160 prompt + 32 forced ids, verified SHA receipts and profile (resident
Qwen35 Q8, native 8192 context, expert actual 9200/73f0fcdbcfa784f5).
Do not regenerate or discover another fixture. Existing 58+32 replay is
insufficient for B=128 and does not witness sparse coverage.

Match the old long prompt runner: 63×128 + 95 + 1, then 32 original
forced singletons. One layer-3 sample at q=400 in the fourth call
[384,512). The pinned original dense stage has one query chunk c=128,
score cells 11,184,810, fit 5461 aligned to 5456, Q8 workspace cap
2048 rows, hence one physical key block [0,512). Its q400 causal
interval is [0,401). Current block 3 is clipped to [384,401); only
strictly completed historical blocks 0,1,2 are eligible as Stage2 input.
Declared sink 1 and local alignment 128/windows 1 force blocks 0 and 3.
Quota ceil(ceil(401×3/4)/128)=3 draws exactly one of optional blocks 1,2
and omits the other (128 rows, no later key). Protected start 8096;
never arm on tail or forced. Winner is determined by Stage2 ranking,
not the observed attention residual.

A future separate private runner would independently guard pinned
backend, model/profile/provenance and exclusive targets and reuse the
fresh Stage1 in-flight lease after the original store:
* Copy Q(q400) from the original separate post-RoPE Q; fence that
  stream first. A native allocation can expose logical ready horizon
  512 with actual values copied only to 401, but the remaining host
  storage must be correctly allocated before passing declared ranges.
  Stage1 independently captures its normal post-RoPE K tile; Stage2
  consumes its strictly historical prefix. No default hip routing.
* Run the genuine original staged dense attention and let its original
  sigmoid gate be the sole writer as before. At gate entry, only in the
  matching active attention, copy exact pre-gate tensor, absolute Q
  and clipped Q8 prefix, before gate mutation. Validate byte-for-byte
  equality with the saved causal store Q/K/V. Unless source, lease,
  ranges, activity, actual native dispatch and fences can be attested,
  do not install/run the separate candidate; the CPU protocol cannot
  authenticate a label or prove GPU fit. No sparse output is handed
  to native, even on successful comparison. Estimator shares shadow
  Q8 operands; native staged rounding can still differ.
* Publish only after accepted enclosing eval. Keep all original 33
  finite logits rows, pair with unhooked same-lineage control and
  authenticate fixture/profile/outputs as in the existing replay.
  Report three distinct facts: exact structural/no-future coverage,
  native pre-gate vs CPU full (arithmetic), and CPU kept vs CPU full
  plus omitted mass (hypothetical sparsity). Neither comparison is a
  changed threshold, a replacement criterion, or a performance claim.

The isolated host coordinator implements scope/lease/byte comparison
and counterexample rejection, without native hook, device, model,
control readers, or shared CMake. Synthetic host tensors are not
actual-model evidence. Its strict C++17 UBSan witness covers successful
nonempty omission, unchanged simulated dense output, changed visible
packed bytes, ignored future poison, short-route mismatch and missing
native capture. Actual native wiring and execution remain pending.

## Focused native adapter syntax witness

The new private `qwen35_actual_sparse_capture.cpp` binds the real pinned
`Qwen35::Block`, exact absolute [384,512) / q400, study stream and shared
`pregate::native_call` guard. Its selected-store entry runs the original
store once through both existing transaction scopes. After the standard
Stage1 index capture, `Replay::store_with_frame` consumes the native
read-only frame synchronously before the inherited lease expires. The
Stage1 K tile is for index maintenance only; the lease still exposes
only historical blocks ending at or before 384. No Stage3 fit operand
is read beyond q400.

There is one selected attention capture scope with two observation
points: original-store Q plus exactly 401 packed rows, and actual
pre-gate Q, attention output plus exactly the same clipped packed
prefix for byte-identity corroboration. Each packed observation is
436,288 bytes (four contiguous code/scale copies); each Q/output is
16,384 bytes. Host store capacity to row 512 is zero-initialized,
not copied from device and never read by the scored diagnostic.
Each D2H is synchronous after a checked fence on the native stream;
graph mode rejects. The adapter never accesses a mutable device
destination except to forward the original gate callback. Exceptions
invalidate the private trial, not an alleged fallback. Only the later
acceptance of the outer eval can export the numeric receipt.

Verified real pinned headers under ROCm clang C++17 syntax-only, with
`-fno-access-control -DSTRATA_USE_HIP -D__HIP_PLATFORM_AMD__` and
`-Wall -Wextra -Werror`, plus the same host coordinator UBSan test.
This does not install targets, link an image, handle nonselected
dispatch, or certify actual runtime lineage, expert placement or parity.

## Focused matched executable candidate

`features/bfla-v2/private/stage3_q400_replay_main.cpp` is the new
standalone original-path experiment. The separate observer image
registers exclusively the original `Qwen35::attn` and
`Qwen35::attn_store` trampolines and links the exact sigmoid gate
wrapper used by the proven short replay; it never patches or replaces
the gate. The shared profile and staged preflight recheck actual Qwen
shape, modes, device, and expert placement. The control is newly linked
from the same long replay source, with identical reconstructed token
bytes/partition and native object and shared library hashes, with no
Dobby, wrapping, or product registrars. The old 58+32 output and old
long archived hash are neither usable as substitutes nor used here.

Local compile-only pair:
`build-bfla-q400/matched.xxLELQ/{bfla-q400-observer,bfla-q400-control}`.
This directory has exact link commands, native operand digests,
exposure digests, binary SHA256s, symbol evidence and failure records.
Fresh negatives in both arms reject serve, stray FP32 configuration
and wrong fixture before model open/output reservation. No model was
opened and no GPU run was queued or executed by this build work.

A separately authorized run must pin the verified model identity and
runtime/library identities independently, and require actual device
allocation limit/profile receipts. Verify SHA manifests; use only the
already exposed `~/.cache/polystrataherd/bfla-stage1-fixture-v1/{prompt,forced}.csv`
and fresh independent per-arm outputs/logs, exit receipts, no benchmarking
claim. Both arm CLI arguments take
`--model PINNED_MODEL --prompt EXPOSED8160.csv --forced FORCED32.csv --out FRESH`.
As with the earlier long replay, launch serially through the approved
GPU lane and non-root training user/device, a clean environment with
`STRATA_GPU_EXPERTS=9200`, `HIP_VISIBLE_DEVICES=0` and the pinned ROCm
loader location. No other STRATA_/HERD_ variable is admitted.
After both real exit receipts are available:
```sh
python3 features/bfla-v2/private/stage3_q400_validate.py \
  --observer-exit OBS_EXIT --control-exit CTRL_EXIT \
  --observer-log OBS_LOG --control-log CTRL_LOG \
  --observer-output OBS_OUTPUT --control-output CTRL_OUTPUT
```
The checker requires exact token/expert identity, accepted marker
counts, one observer-only scope with admissible mandatory/clipped
spans, positive finite omitted mass for each of 16 heads, finite
nonnegative measurements (not thresholds), and 33 bit-identical
finite full native logit rows. Syntax/link/CPU negatives and synthetic
checker exercise are not actual replay or GPU receipts.
