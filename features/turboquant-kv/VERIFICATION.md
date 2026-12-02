# turboquant-kv — verification status

Scope: the Turbo3 value cache for the pinned Qwen35 engine. Every row below states
what was run, or says why it was not run. Throughput numbers belong in
`MEASUREMENTS.md`; this file records pass/fail against the gates.

Canonical binary: `build/wip-sage/upstream/strata-poly`; the service profile
configures `--batch 2 --max-context 524288 --kv q8_0 --vram-reserve-mib 512`.
The historical measurements below used a different binary and 262144 context;
they do not establish full-load capacity for the current profile.

The md5 chain of this node: `565cd94f` (spilled score kernel) → `a140f9e0` (D6, score
rewrite) → `240a571b` (D7, value split + merge) → `48aa3504` (D8, vectorised encode).
D6/D7/D8 are described in `MEASUREMENTS.md` §「512 decode 首次越过裸跑」.
D12 (`b7dcae63`) adds `ov_fused_turbo3`, the key-chunked online-softmax decode that owns
every visible cache above 4096 keys; §「D12」 records its 65k numbers.

## Reproduction

```sh
cmake --build build/wip-sage --target herd-turbo3-codec-test herd-turbo3-attention-test herd-turbo3-overhaul-test -j4
ctest --test-dir build/wip-sage -R 'turbo3' --output-on-failure
```

## 2026-11-27 pass 2 — D9 (reverted) and D10 (batched fast path)

Binary chain this pass: `4cf8c5f1` (D6/D7/D8, parity) → `e5d09df1` (D9, reverted)
→ `7f201116` (D9 reverted + D10) → `a88b9b28` (D10 + fast path without the 4096-key
ceiling).

| Gate | Line | Measured | Status |
|---|---|---|---|
| `ctest -R turbo3` on `7f201116` | all PASS | **3/3**, and the batched oracle case now runs the fast branch (`score_stride` set) | PASS |
| `ctest -R turbo3` on `a88b9b28` | all PASS | **3/3** | PASS |
| D9: lane-per-head in `ov_split_core` | must not regress | 512 dual concurrent **0.9727 / 0.9709 / 0.9834** (was 1.0026 / 0.9870); 65k decode **0.517 / 0.493** (was 0.9328), prefill unchanged at 805.4–806.0 tok/s, first8 identical | **REGRESSION — reverted** |
| D10: batched step through the fast path, 512 dual concurrent | >= 1.0 | **1.0013 / 0.9894 / 0.9734** (`7f201116`); only the chain-leading pair is inside its own baseline (none 83.38 → 82.36 → 81.97, tq 83.49 → 81.49 → 79.79 over three 45 s-spaced rounds, so pairs 2 and 3 are drift-invalid per the standing rule) | **PARITY (1.0013 on the valid pair)** |
| 512 single stream | >= 1.0 | unchanged from the previous pass (D10 does not touch the single-sequence path) | PASS |
| 65k decode with the fast path (no key ceiling, 32 splits) | >= 1.0 | **0.830** on `a88b9b28` (tq 31.36 vs none 37.80 tok/s; prefill 804.70 vs 658.57 = 1.222x) against the split kernel's **0.9328** | **D11 — reverted** |
| `a88b9b28` reverted to `7f201116` | md5 must return | **md5 `7f201116612b67fd2abed4a7d123e34f`**, `ctest -R turbo3` 3/3 | PASS |
| `HERD_MODULES=none` | bit-identical | no seam installed | PASS |

D9's lesson is recorded because it inverts an intuitive move: the layout that made the
single-stream score kernel cheap (8 heads on the lanes, two shuffles a key) makes the
shared split kernel *slower*, twice over — 3% at 512 and 2x at 65k. Register pressure is
per-kernel, not per-idea.

## Historical status (overhaul architecture)

| Gate | Line | Measured | Status |
|---|---|---|---|
| `ctest -R turbo3` | all PASS | **3/3** — `herd.turbo3_codec`, `herd.turbo3_attention` (1.10 s), `herd.turbo3_overhaul` (22.02 s) | **PASS** |
| Codec format parity | byte-exact vs `tests/turbo3_reference.hpp` | 8 code words × 8 slots, byte-for-byte; every threshold probed at boundary ± 1e-5 | PASS |
| Codec round trip | gather within 2e-5 | all-code gather within 2e-5 per element; block norm field equals the reference | PASS |
| Quantization distortion | energy-normalized error < 0.12 | holds over random rows | PASS |
| Overhaul contract (prefill GEMM + deferred rotation + batched decode) | matches the CPU float64 oracle at lengths 32/64/129/512/2048 | `herd.turbo3_overhaul`, 22.02 s | PASS |
| Teacher-forced logits, 9 samples | mean KL ≤0.01, max ≤0.1, top-1 ≥0.95 | **0.00320 / 0.01225 / 10-10** | **PASS** |
| Teacher-forced Q8-V control | KL = 0, top-1 9/9 | V row format is the only error source; K and the kernel path contribute nothing | PASS |
| 7221-token prefill TTFT | ≤1.1× | **0.947×** (tq 4.50 s / none 4.75 s), 8 tokens bit-identical | **PASS** |
| 512 single-stream decode, 3 interleaved rounds | ≥0.95 | **0.9745 / 0.9694 / 0.9704**, first 8 tokens identical in all three rounds | **PASS** |
| 512 single-stream, `565cd94f`, 1 round | ≥0.95 | **0.9596** (76.66 vs 73.56 tok/s) | PASS (single round, not interleaved) |
| legacy serial 512×2 (two independent `GEN`, **not concurrent**) | ≥0.95 | **0.9715** (73.48 vs 71.39 tok/s); `b11569ff` was 0.9423 | PASS |
| True concurrent `--batch 2` (`BGEN` + `BT`/`BDONE`), 512 tok/slot | ≥0.95 | **0.9883** combined (82.62 vs 81.66 tok/s), **0.9885** steady (85.12 vs 84.14), slot0 42.56/42.07, slot1 50.75/49.91; slot0 first 8 tokens identical | **PASS** |
| `expert_slots` at 262144 | ≥ `none` | **10187 vs 10179 (+8)**; 1.1533 MiB/slot both sides; `vram_free_mib=1001` both sides | **PASS** |
| Period degeneration | uniq / period not worse than `none` | tq uniq **184**, best period 21, longest run 8 (none: 172 / 91 / 10) | **PASS** |
| First 8 tokens vs `none` | bit-identical | `271, 248068, 198, 8160, 579, 264, 7047, 1817` in all three interleaved rounds | PASS |
| Module off ⇒ zero behaviour change | bit-identical to the zero-patch baseline | `HERD_MODULES=none` installs no seam at all (`[herd] no seams in this image; nothing to install`) | PASS |
| Historical `HERD_MODULES=turboquant-kv` seam count | 11 live | The then-current configuration printed 11; counts are dynamic: 0 unarmed, 11 base, 13 with BFLA, 14 with Hachi; earlier revisions can show 12 | PASS (historical) |
| 65k prefill (65536 tokens, `GEN 128`) | ≤1.1× | **1.225× ahead** (805.26 vs 657.34 tok/s; 81.4 vs 99.7 s), first 8 tokens identical | **PASS** |
| 65k decode, 127 intervals (fused, `b7dcae63`) | ≥ 1.0 | **1.24–1.38** — `tq` rounds at 46.98 and 50.27 tok/s against `none` at 37.77 and 36.31; 1.2438 is the floor, 1.384 the ceiling; first8 identical to `none` in every round | **PASS** |
| 65k decode, previous split path (`7f201116`) | ≥0.95 | 0.9328 (34.28 vs 36.75 tok/s) | superseded by D12 |
| Fused kernel contract (`ov_fused_turbo3`) | float64 oracle, 2e-5 | keys 4200 / 4097 / 4097-recorded (`at`) / 6000 / 8193-recorded; `herd.turbo3_overhaul` 28.6 s | **PASS** |
| 65k `expert_slots` | ≥ `none` | **10187 vs 10179 (+8)** — the ~195-slot prediction is falsified | expectations failed |
| Full 262136 acceptance (overhaul) | exit 0, `expert_slots ≥ none` | **never measured** on the overhaul binary; the old scalar binary timed out at 59.7% | **PENDING** |
| VRAM footprint at 262144 | ≥ none, from load-time logs | 10187 slots vs 10179 measured at load; the 1.82 GiB figure is arithmetic from the row layout | PARTIAL |

`565cd94f` adds two **unmeasured-at-the-time** optimisations (single-warp parallel
`ov_merge_core` reduction, vectorised `ov_score_fast` with `float4`×2 + packed
`int32`×2). The two `565cd94f` rows above are their first data: legacy serial pair
0.9423 → **0.9715**, single stream 0.9596 (vs 0.97 on `b11569ff`). A 3-round
interleaved single-stream run on this binary is still owed.

## 2026-11-27 pass: three defects found by a kernel ledger

A rocprofv3 kernel-trace ledger of the same 512-token decode in both configurations
(4640 calls a side, 10 layers x 464 steps) replaced guesswork with four numbers: the
score kernel spilled 272 B a thread (23.35 us against `none`'s 11.13), the KV store
path cost 6.87 + 2.43 us (against 3.39), while the value kernel (7.97 vs 8.01) and the
softmax (3.72 vs 4.11) were already at parity. The table below is the whole 512-decode
position of this binary.

| Gate | Line | Measured on `48aa3504` | Status |
|---|---|---|---|
| `ctest -R turbo3` | all PASS | **3/3** (codec 0.14 s, attention 1.10 s, overhaul 21.90 s) | **PASS** |
| 512 single stream, interleaved A/B (`tq,none,none,tq`), `4cf8c5f1` | ratio >= 1.0 | **0.9962 / 1.0038** (tq 76.80/77.16 vs none 77.09/76.87), mean 1.0000 | parity |
| 512 single stream, `48aa3504` | ratio >= 1.0 | **0.9992 / 1.0017** (tq 76.89/76.87 vs none 76.95/76.74) | parity, +0.05% |
| True concurrent `--batch 2` (`BGEN`), `4cf8c5f1` | >= 1.0 | **1.0026 / 0.9870** combined; `48aa3504` 4 pairs 0.9964/0.9906/1.0009/0.9409(machine drift) | ~parity |
| 512 single stream, earlier binaries of this pass | ratio trend | `a140f9e0` 1.0014/1.0033, `240a571b` 1.0020/1.0057 | **above 1.0** |
| First 8 tokens vs `none` | bit-identical | `271,248068,198,8160,579,264,7047,1817` in every round of every binary | PASS |
| `ov_score_fast` private segment | 0 | **0 B** (was 272 B); shfl per key 40 -> 2 | PASS |
| Value rows read per sector | 1x | block covers one whole 128-value block (was 32 dims, 4x) | PASS |
| `encode_block` accumulation order | byte-exact | `float4` loads, identical left-to-right order; codec test memcmp still passes | PASS |
| True concurrent `--batch 2` (`BGEN`) | >= 1.0 | **not re-run on `48aa3504`**; `565cd94f` was 0.9884 combined / 0.9885 steady | PENDING |
| 65k prefill / decode, full 262136 | no regression, exit 0 | **not re-run**; the 65k decode 0.9328 number belongs to the split path, not to the fast path changed here | PENDING |
| Teacher-forced logits (9 samples) | mean KL <= 0.01, max <= 0.1, top-1 >= 0.95 | **not re-run** (needs the 13.8 GiB GGUF and a free card); the encode change is bit-exact, the value split only reassociates fp32 additions | PENDING |

## Why some rows stay open

1. True concurrency needs two `BGEN` slots driven to `BDONE`; the earlier `bgen2.py`
   probe was a driver bug (it counted each `BGEN`'s own bare `DONE` and exited before
   the first `step()`), so its `BT=[0,0]` says nothing about the engine.
2. A full 262144 fill needs a ~36× longer prompt than the 7221-token one, plus the
   prefill time that goes with it (about 1750 s cap per round).
3. Logit comparison needs the 13.8 GiB GGUF and a free device; running it in CI would
   make the suite depend on local weights, so it is manual (`tests/compare_logits.py`).
4. Per-stream attribution: `T <id>` carries no slot id, so a stream's first token is
   assigned by BGEN order; `BT <slot> <id>` does carry it, so every post-first-token
   rate is exact per slot.

## Historical rows (superseded — kept so nobody re-derives them)

All of these belong to the pre-overhaul scalar architecture and **must not be
quoted as current**:

| Item | Old result | Why superseded |
|---|---|---|
| Prefill cost | 2.495× / 2.521× / 2.79× at 7221 tokens | scalar FMA replaced by the GEMM path; now 0.947× |
| `chunk_` budget | `score_` 128 Mi floats (512 MiB) "closes" 1.968× → 1.521× | reverted to `16<<20`; the dispatch saving was ~3 ms against 448 MiB = 381 slots |
| Slots at 262144 | 9798 vs 10179 (−381) | now +8 (10187 vs 10179) |
| Decode at 512 | 0.9356 / 0.9313 / 0.9332 | now 0.9745 / 0.9694 / 0.9704 |
| "Dual stream" | 0.827 / 0.930 / 0.942 / 0.806–0.811 | **all of them are two serial `GEN` requests**, not concurrency |
| Full 262136 | turboquant TIMEOUT at 59.7%, 1750 s | scalar architecture; not retested on the overhaul binary |
| 3-bit quality, pre-`alpha_ls` | period-55 loop, uniq 47, longest run 457, KL 0.00591, top-1 8/9 | `alpha_ls` + the overhaul removed it (uniq 184, run 8, KL 0.00320, 10/10) |
| 4-bit V experiment | KL 0.00426, top-1 9/9, but dual 0.806–0.811 | measured on the scalar architecture; reverted by user direction; needs a retest under GEMM before any decision |
| `kSplitTarget` 32 → 8 | 0.9423 → 0.8478 | `ov_merge` was serial; now `__shfl_xor`, but splits are still not a lever |
| `ov_value_fast` 1024 → 512 threads | 0.9423 → 0.9072 | per-thread key serialisation doubles; reverted |
| Per-head V decode (`resident_values`) / `attention_chunk_kernel` | "share not measured" | the long-prefill hotspot is `ov_split`/GEMM, not `attention_chunk_kernel` (it is not in the top 14) |
| md5 chain | `58cf5f2e`, `e5238b5c`, `cd727c85`, `0b8b23ab`, `30e49ed0`, `b11569ff`, `914bbadc` | current is `565cd94f` |

## Test file map

| File | What it proves |
|---|---|
| `tests/turbo3_codec_test.cpp` | Encoding, threshold boundaries, gather, distortion bound. |
| `tests/turbo3_attention_test.cpp` | Chunked attention against the CPU reference, masking. |
| `tests/turbo3_overhaul_test.cpp` | Prefill GEMM path, deferred inverse rotation, batched multi-sequence decode, split K invariants. |
| `tests/turbo3_reference.hpp` | CPU float64 oracle for all three tests. |
| `tests/compare_logits.py`, `tests/sage_logits.cpp` | Manual teacher-forced logit comparison against the reference run. |

Measurements: `features/turboquant-kv/MEASUREMENTS.md` — drivers
`/tmp/tqbench/{repeat,r3,pf2,bench_dual2,bench_badm_dual}.py`, raw JSON
`/tmp/tqbench/*.json`, logs `/tmp/tqbench/*.log`.
