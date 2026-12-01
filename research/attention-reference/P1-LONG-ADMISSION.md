# Private long-context admission: input transport and reference route

**Status:** CPU input preflight and pinned-source audit only. No long model
run, capacity result, or control/candidate comparison follows from this
document. The private Sage owner remains hard-capped at 128 total rows;
do not increase that cap by changing a flag or constant. The short panel
and its sealed fixtures are unaffected.

## What is available at the pin

| Entry point | File-backed IDs | What it can and cannot witness |
| --- | --- | --- |
| Pinned `strata-poly`, single run | `--tokens @FILE`, `--follow @FILE` | Explicit `--kv q8_0` and a non-serving capacity/generation observation. Top-probability output is not full logits; EOS and the generation loop are not a receipt for the exact final teacher-forced eval. |
| Pinned `poly_logits_dump` | `--tokens @FILE` / `--tokens-file FILE`, `--decode @FILE` | Full-vocabulary floats when not capped by `--vocab`, but its pinned CLI supports only FP16/FP8. On HIP the default is FP16. It uses `read`/`end_read` for prefill, not the P1 chunked-`eval` schedule. Do not label this output the matched Q8 control. The source target is separate; building the P1 target does not build it. |
| Overlay `herd-p1-sage-logits` | Literal CSV only | Exact prompt-last/forced singleton evals and complete outputs, native Q8 and private owner spans, at 128 rows only. No long or serving mode. |

Source: pinned `engine/src/poly/main.cpp` (`--tokens`, `--follow`,
`once`); `engine/src/poly/logits_dump.cpp`; `engine/cmake/strata_poly.cmake`;
`engine/src/poly/engine.hpp` (HIP options) and the overlay
`features/kv-runtime/p1-trace/logits_main.cpp`.

jykj reports 4,096-byte pages. With Linux's 32-page per-argument limit,
literal CSV does not scale: even one-digit IDs need 524,287 characters
for a 262,144-ID comma-delimited list. File transport avoids argv size;
it does not create an engine admission or establish the GPU path.

## Account for real rows, not a configured ceiling

Preflight an exact rendered/tokenized prompt and a separate exact forced-ID
file with pinned digest, expected parsed count, vocabulary and combined
limit. Template and special IDs count as prompt IDs. The file format is
narrow canonical ASCII decimal CSV with exactly one final LF, not the
broader syntax in `poly_logits_dump`.

```sh
python3 research/attention-reference/p1_long_input.py \
  --prompt /path/to/prompt.csv --forced /path/to/forced.csv \
  --prompt-count 8160 --forced-count 32 --context-cap 8192 \
  --prompt-sha256 EXPECTED_PROMPT_SHA256 --forced-sha256 EXPECTED_FORCED_SHA256
```

The JSON receipt includes a raw SHA-256 over each file and a second
digest over the parsed unsigned little-endian 32-bit IDs. The CPU tests
feed 524,256 + 32 synthetic IDs, verify the parsed digest independently,
and reject 524,257 + 32 before opening files. They do not load a model.
This transport is used only for local isolated experiments. Prefer passing
the exact validated bytes or pinned immutable files to the eventual reader;
a later mutable path is not an input integrity guarantee.

| Combined context limit | Prompt IDs with 32 forced IDs |
| ---: | ---: |
| 8,192 | 8,160 |
| 32,768 | 32,736 |
| 65,536 | 65,504 |
| 131,072 | 131,040 |
| 262,144 | 262,112 |
| 524,288 | 524,256 |

At this exact boundary the quality witness must actually process each
forced token, including the last. It therefore emits 33 full-vocabulary
rows, beginning after the last prompt token and ending at the declared
total position. Pinned `Engine::run` refuses any eval with
`pos + rows > max_context`; upstream one-shot generation separately
checks prompt length plus `max_new`. Do not equate passing either check
with fully consuming the planned sequence. Check each observed step.

## Graduation for a first true long comparison

1. Add or validate a separate, default-off **native Q8 logits control**,
   with file-backed inputs and identical call schedule to the eventual
   candidate. Start by replaying known unsealed short cases against the
   current canonical driver with pinned and attested expert placement.
   Require exact input, position and execution receipts. Report bit equality
   for logits as a diagnostic; genuine numerical drift is permissible only
   after investigation and within predeclared bounds. Keep the no-server/
   no-graphs/no-draft, single text sequence, batch-zero restrictions. This is not
   an instruction to lift the candidate's fixed-size store.
2. Start at 8,192 combined rows, not 524,288. Deliberately choose and
   attest the same prompt chunk sizes, KV mode, backend/env overrides,
   positional parameters, stage/decode transitions and expert set in
   each arm. Record starting/peak/end memory, effective positions,
   actual owner markers and failure receipts. Running a native Q8
   capacity case alone would be baseline-only. Read loaded expert count
   and set fingerprint, not just the requested setting. Do not assume
   the short-run 9,500-expert pin can accommodate longer caches.
   A static whole-resident allocation (`kv_grow=false`, `kv_resident=0`)
   is a simple first capacity profile; the default growable native cache
   can map larger chunks and compete with expert memory. `window=1`
   disables speculative windows, not ordinary causal attention history.
3. Before admitting a candidate, prove checked large-row storage and
   non-overflowing addressing, transactional append visibility on the
   original compute stream, complete layer coverage and no fallback to
   native K/V for a candidate-owned attention read. Establish same
   allocation/growth and ring assumptions across matched arms, or
   document them as a separate ablation. The current G64 staging and
   reader scratch are deliberately small; replacing a row bound is
   not a design for bounded memory at long lengths.
4. At the first new class, fix the two arm profiles before evaluation;
   do not infer larger lengths, RoPE/YaRN equivalence, throughput,
   batch/concurrency or archived continuation quality from it.
   The [panel plan](P1-EVALUATION-PANEL.md) defines the separate quality
   and longer-context gates.

For budgeting only, a native Q8 layer uses
`2 × (512 code bytes + 16 × 2 scale bytes) = 1,088 B/token`.
Ten full-attention layers yield 85 MiB at 8,192 and 5,440 MiB at
524,288 before allocator granularity, recurrent/scratch, experts and
other model memory. The source's usual score chunk is bounded by its
16 Mi-float budget (64 MiB, e.g. at 8K with an actual chunk of 128); do not multiply by prompt batch
and assume the result is the actual allocation. Neither arithmetic
estimate is a measured peak or a capacity claim.

### Preserve the configured cap in a matched comparison

The pinned context value enters Qwen35 score sizing before evaluation.
With 16 Q heads and a sufficiently large engine `rows_`, binary
context limits 8K, 32K, 256K and 512K yield short-attention chunks
128, 32, 4 and 2, respectively, with 64 MiB score workspace in each of
those examples. This is the pinned formula, not a dispatch or
performance measurement at those larger caps. Real prefill call sizes
and single-token decode receipts are measured separately. Keep score
profiles at equal caps for matched comparisons, and keep a static
whole-resident result separate from any dynamic VMM growth test.

Record AMDGPU VRAM and GTT at idle, model ready, prefill complete and
decode complete, with any background device samples alongside. Sysfs
counters are whole-device and a periodic sampler can miss transients;
report an observed maximum, not a proven per-process peak. Payload
arithmetic above is not a substitute for either.

### Native-only offline driver

In the existing opt-in private HIP configuration, build only the explicit
`herd-p1-native-q8-logits` target. It is excluded from default builds
and has no Herd module attachment, Dobby main wrapper, server,
candidate owner, reset or generation branch. It accepts fixed
128-row compatibility and 8,192-row static profiles, not arbitrary caps.
The binary validates exact artifact digests on the bytes from which it
builds the consumed token vectors; it does not reopen them for the model.

```sh
cmake --build /path/to/private/build --target herd-p1-native-q8-logits
python3 research/attention-reference/p1_native_long_witness.py \
  --exe /path/to/private/build/features/kv-runtime/p1-trace/herd-p1-native-q8-logits \
  --model /path/to/Sage.gguf --context 8192 --experts 9200 \
  --prompt /path/to/prompt.csv --prompt-count 8160 --prompt-sha256 EXPECTED_PROMPT_SHA256 \
  --forced /path/to/forced.csv --forced-sha256 EXPECTED_FORCED_SHA256 \
  --gtt /sys/class/drm/card1/device/mem_info_gtt_used --sample-period 0.25 \
  --out /path/to/fresh/result
```

The witness launches two fresh processes. It checks exact raw and parsed
IDs, the actual common expert-set fingerprint, every planned eval and its
position, all 33 finite binary32 full-vocabulary rows, and byte equality
of the complete outputs. That specific witness tests strict bitwise
repeatability; a mismatch cannot pass as a bitwise repeat, but does not
by itself fail the separate tolerance-based quality assessment. The
device sampling is observational. Engine
phase receipts separately give free VRAM at model ready and after the
last prompt/forced eval. Do not reuse a failed output directory or use a
run that lacks exact process exit and receipt checks.

### Static 8K native baseline on jykj

On 2026-11-29 UTC, two fresh Sage processes under the private native-only
relink (SHA-256
`7bbbed9cf467efdfaf5d216553252dae92de85d1fa031430b1fc87b0d61a32b6`)
both finished at position 8,192: 8,160 prompt IDs plus 32 forced IDs.
The local engineering fixture was tokenizer-derived from pinned upstream
prose and a literal continuation, not a sealed or quality evaluation.
Both processes attested `max_rows=128`, `batch=0`, `kv_grow=false`,
`kv_resident=0` (whole resident), and 9,200 fixed experts with set
fingerprint `73f0fcdbcfa784f5`. Each completed 97 eval calls and
produced 33 finite 248,320-wide float32 rows (32,778,240 bytes).
An independent byte comparison passed; both outputs had SHA-256
`30d6bc73cd4ff7a91183926f24c364c828255f326b1584c6a71821ba358b7d4b`.

Engine free VRAM was 2,715 MiB at ready, then 2,694 MiB at both
prefill and decode completion. At 250 ms sampling, the whole-device
observed maxima were 14,337,921,024 bytes VRAM and 80,662,528 bytes
GTT (before: 105,910,272 / 61,689,856 bytes). These are not proven
peaks or per-process allocations. The separate cap-128 parity check
matched the prior native short sample byte for byte at the 9,500-expert
pin and position 61. The standalone CMake target linked separately
(SHA-256 `26348700369a949ac437473aa475ad57e415312c6e2ebf3176d7ecc57cedd180`);
the timings and phase observations above are for the native relink.
A later independent GPU cross-check ran the standalone CMake binary
in two more fresh processes under the same profile. Both passed the
same full-trajectory witness and the first CMake output also matched the
relink output byte for byte. This confirms the build path, not another
context length, owner, or quality fixture.

This is one static native Q8 capacity and repeatability baseline. It
does not qualify a compressed/SAW owner, dynamic KV growth, longer
contexts, retrieval quality, or the formal panel.
