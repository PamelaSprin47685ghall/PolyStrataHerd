# Sparse eligibility dry-run: no replacement contract

The test-only host protocol under `features/bfla-v2/private/` answers
whether an **independently attested** pinned native staged call also has
structurally usable causal sparse support. It is not attached to the
native candidate or any default path. It does not run a dense fallback,
sparse attention, or GPU API, and cannot claim their output or correctness.

The proposed producer boundary is the existing pinned Qwen35 resident
Q8 `attn` dispatch, only for `32 <= n <= 128` and the original half
`attend_batch`. A trusted integration would have to derive the dispatch
tag from the actual pre-gate guards (one sequence; no alternate
attention, ring, split, graphs, FP32 prefill, etc.), not select it from
an option or install it as a standalone tag. This host-only fixture
models that prerequisite; it cannot authenticate the native state,
stream synchronization, actual allocation sizes or tensor bytes.

Original store arguments are independent from the candidate frame.
Stage1 owns eval/store order and executes the supplied original store
once. A candidate needs the live same engine, layer, block, query and
exact eval-span lease, immutable packed extents for the store horizon
and valid disjoint declared ranges. For absolute q the selector receives
only blocks complete strictly before q's block, so a staged suffix can
never become a ranking candidate. The canonical q-containing span ends
at q+1, not at the end of the staged tile. Protected straddlers and short
calls cannot propose sparse occupancy. Full buffer contents are not
evidence of admissibility; Q is read only after route/range validation
and packed Q8 is checked structurally without a payload dereference.

The Q tile, four packed planes, exact native-output tile, declared native
scratch range, and private scratch range must be pairwise disjoint.
Ranges are integer address intervals; they neither allocate nor prove
resident fit. The dry run writes only its own Stage1 simulation state
and receipts. It has no mutable pointer to those buffers and never
publishes an output tensor. In a future caller the original dense stage
would remain the sole native-output producer; this test makes no claim
that it called or validated a fallback. Only value-type occupancy
receipts escape an accepted eval, never a lease or buffer pointer.
Losing eval acceptance discards all staged proposals and rejection
increments, but cannot undo original stores already returned. Counters
therefore distinguish completed original-store invocations from
published eligible/rejected records of accepted evals. There is no
numerical gate, performance counter, or precision-tuning parameter.

The host sentinel test checks scratch/output preservation and refusal of
short, wrong dispatch, protected straddle, wrong engine/stream/block/layer,
wrong query/horizon and alias, and ensures eval rollback emits no evidence.
It also intentionally supplies poisoned Q8 bytes to prove these are not
read by the dry run. Strict C++17 UBSan test:
```sh
g++ -std=c++17 -Werror -Wall -Wextra -Wpedantic -fsanitize=undefined \
  -fno-sanitize-recover=all -Ifeatures/bfla-v2/include \
  features/bfla-v2/tests/stage3_sparse_dry_run_test.cpp -o /tmp/bfla-sparse-dry-run-test
/tmp/bfla-sparse-dry-run-test
```
