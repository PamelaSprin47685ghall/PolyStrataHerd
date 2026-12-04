# Batch copy drafting

For Inkling 2 with `--batch` and `--kv fp16` or `fp8`, text-only greedy BGEN uses the same suffix history and verifies each sequence with the engine's native window and rollback. This avoids treating consecutive guesses as independent sequence rows, which would corrupt the short-convolution state. `--window` must be greater than 1; `--draft-model` is not compatible. Inkling 2 itself disables batching with `--kv q8_0`; ordinary single-request `GEN` retains the upstream suffix drafter.

Select `batch-copy-draft` in `HERD_MODULES` when serving Sage-A1.5 with `--batch`. It does not need MTP weights. Each BGEN slot looks for repeated suffixes in its own prompt and committed output. `--lookup K` (default 3) sets both the copy limit and the upstream suffix match threshold (at least three tokens); `--window W` further caps each proposal at `W−1`. The engine verifies pairs of rows from multiple slots in one batch, then continues longer proposals only while they match.

`--lookup 0`, `--no-draft`, and `--window 1` disable batch copy drafting. The whole decode step uses ordinary BGEN if any active slot samples with nonzero temperature or applies token penalties. Single-request `GEN` and models with native MTP are unchanged. To see the batch verifier's proposals, matches, and state rewinds, set `HERD_BATCH_COPY_TRACE=1`; the counts go to stderr, not to the BGEN protocol stream.

Exact greedy comparisons must hold the expert cache set fixed: if the verifier's recurrent snapshots reduce the available GPU expert slots, CPU and GPU reductions can round differently. Set the same `STRATA_GPU_EXPERTS` in both runs and leave enough VRAM for both to load. `--max-context` sets capacity; a short test at that setting does not exercise a full-length prompt.

To run the model-dependent CTest, set `HERD_BATCH_COPY_TEST_MODEL` to the Sage-A1.5 GGUF. The test compares four simultaneous requests against ordinary BGEN and checks that proposals were offered and accepted. It is skipped when the model path is not set.
