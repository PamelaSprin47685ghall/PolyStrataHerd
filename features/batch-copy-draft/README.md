# Batch copy drafting

For Inkling 2 with `--batch` and `--kv fp16` or `fp8`, text-only greedy BGEN uses the same suffix history and verifies each sequence with the engine's native window and rollback. This avoids treating consecutive guesses as independent sequence rows, which would corrupt the short-convolution state. `--window` must be greater than 1; `--draft-model` is not compatible. Inkling 2 itself disables batching with `--kv q8_0`; ordinary single-request `GEN` retains the upstream suffix drafter.

Select `batch-copy-draft` in `HERD_MODULES` when serving Sage-A1.5 with `--batch`. It does not need MTP weights. Each BGEN slot looks for repeated suffixes in its own prompt and committed output. `--lookup K` (default 3) sets both the copy limit and the upstream suffix match threshold (at least three tokens); `--window W` further caps each proposal at `W−1`. The engine verifies pairs of rows from multiple slots in one batch, then continues longer proposals only while they match.

Qwen4 UD-IQ2_M uses the engine’s native recurrent and PLE state verifier for text-only greedy BGEN. Use `--no-draft --batch 2 --window 4` to select suffix copy instead of embedded MTP. With MTP active, the module leaves the original engine path in control.

`--lookup 0` and `--window 1` disable batch copy drafting. On Sage, `--no-draft` also disables it. The whole decode step uses ordinary BGEN if any active slot samples with nonzero temperature or applies token penalties. Single-request `GEN` and models with native MTP are unchanged. To see the batch verifier's proposals, matches, and state rewinds, set `HERD_BATCH_COPY_TRACE=1`; the counts go to stderr, not to the BGEN protocol stream.

Exact greedy comparisons must hold the expert cache set fixed: if the verifier's recurrent snapshots reduce the available GPU expert slots, CPU and GPU reductions can round differently. Set the same `STRATA_GPU_EXPERTS` in both runs and leave enough VRAM for both to load. `--max-context` sets capacity; a short test at that setting does not exercise a full-length prompt.

The model-dependent CTests take `HERD_BATCH_COPY_TEST_MODEL` (Sage-A1.5), `HERD_BATCH_COPY_QWEN4_MODEL` (first UD-IQ2_M shard), and `HERD_BATCH_COPY_INK_MODEL` (Inkling IQ2_S). Each compares simultaneous requests against ordinary BGEN; the Qwen4 and Inkling checks require hits in both slots and at least one rewind. Tests skip when their requested model path is not set.
