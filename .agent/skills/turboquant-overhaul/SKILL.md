# TurboQuant 3-bit overhaul (PolyStrataHerd)

Owns one decision: how a 3-bit Turbo3 **V** cache becomes a real net win on RX 6800
(short-context decode parity, no prefill regression, ~750 more resident experts at
262144), with `third_party/upstream` unmodified.

## Goal, from the user's side

A person starts `scripts/serve-sage-a1p5.sh` with `HERD_MODULES=turboquant-kv` under
`--max-context 262144 --batch 2 --kv q8_0 --vram-reserve-mib 1024` and gets:

1. **The full 262136-token prompt completes.** `none` PASS (1204.6 s). The overhaul
   binary at 262136 is **unmeasured**; the old 59.7%/1750 s timeout belongs to the
   scalar-architecture binary and must not be quoted for it.
2. **TTFT within 1.1x of `none`** on a 7221-token prompt. **0.947x** (tq 4.50 s /
   none 4.75 s), 8 output tokens bit-identical. **65k prefill is 1.225x faster**
   (805.73 vs 657.85 tok/s) and, since D12's `ov_fused_turbo3`, **65k decode is
   1.2438x** (46.98 vs 37.77 tok/s; the closing `none` run measured 36.31) — the
   long-context gap is closed and inverted. That is the only numbers this file lets
   anyone quote for 65k decode above 4096 keys.
3. **512-token single-stream decode >= 0.95x of `none`.** **0.9745 / 0.9694 / 0.9704**
   over 3 interleaved rounds; `565cd94f` single round **0.9596**. Legacy serial
   512x2 pair **0.9715** on `565cd94f` (0.9423 on `b11569ff`). True concurrent
   `--batch 2` (`BGEN` + `BT`/`BDONE`) **0.9883** combined / **0.9885** steady
   (82.62 vs 81.66 tok/s), slot0 first 8 tokens bit-identical; slot1 diverges at
   token 5 (single-step, not cascading). Drivers: `/tmp/tqbench/bench_badm_dual.py`.
4. **At 262144, `INFO expert_slots=` is >= `none`.** **10187 vs 10179 (+8)**; one slot
   is 1.1533 MiB on both sides, `vram_free_mib=1001` on both sides. **At 65k the
   theory of ~195 extra slots is falsified: measured +8 (10187 vs 10179)** — the
   225 MiB KV saving does not become expert slots at any length. Do not use that
   premise again.
5. **Quality unchanged**: teacher-forced top-1 **10/10**, mean KL **0.00320**, max KL
   **0.01225**, first 8 tokens bit-identical to `none`; 512-token greedy uniq **184**
   (none 172), best period 21, longest run 8 — the period-55 loop is gone.
6. **`HERD_MODULES=none` stays bit-identical to the official zero-patch build.**

Out of scope: K quantization, 4-bit V, the `--kv-resident` ring path, DFlash2,
`--batch > 2`, Metal/SYCL.

## Current state, measured (`b7dcae63`, 2026-11-27)

Implementation, all of it inside `features/turboquant-kv/`:

| Component | File | Shape |
|---|---|---|
| V codec | `src/turbo3.hip` | 50 B / 128 values (`__half` norm + 32 B low 2 bits + 16 B high bit); `s1`/`s2` ±1 tables, WHT128, 8-level Lloyd-Max, `alpha_ls` per-row least-squares scale |
| V prefill GEMM | `src/gemm_turbo3.cuh` | verbatim `hip_prefill_gemm` copy; only the A operand changes (`ra[i] = centroid[q] * norm`, rotated domain, no WHT) |
| Prefill scheduling | `src/attention_overhaul.hip` `attend_prefill_turbo3` | upstream `attend_batch` own path (`qres`/`cells_f`/`weight32`/`qg32`/`first,c`/`k0,m`/ring truncation), then `ov_group_f32` -> `gemm_q8<true>` -> `ov_softmax_block_f32` -> `ov_scale` -> `gemm_turbo3_values` -> `ov_finish` (single deferred inverse rotation) |
| Decode fast path | same file: `ov_score_fast` / `ov_softmax_fast` / `ov_value_fast` + `inverse_wht_rows` | mirrors upstream's three fp16 kernels: score one key per warp with 8 query heads resident; softmax in place, transposed to `[group][token][key][8]`; value 16 blocks x 1024 threads, 32 shares, V decoded once per key per block, 32-way LDS reduction; one `inverse_wht_rows` at the end |
| Long-context decode | `ov_split` + `ov_merge` | `kMaxSplits = 64`, `kSplitTarget = 32`, 258-float records; `ov_merge_core` reduces splits with a single warp (`__shfl_xor`) |
| Batched sequences | `attend_seqs_turbo3` + `ov_split_seqs` / `ov_merge_seqs` | wired (`grid.z = seqs.n`, 2 launches per layer) but **never entered by a production benchmark** — see the protocol trap below |
| Seams | `src/seams.cpp` (11) | fail-closed; K split into `k_codes` (512 B/row) + `k_scales` (32 B/row), `kv_rs_ = 0`; `score_` budget `size_t(16) << 20` floats |

Questions resolved by measurement — do not re-derive:

- **`own` vs `half` on gfx1030**: `own` 4.34 s vs `half` 4.74 s on the 7221-token
  prompt, same 8 output tokens. `own` wins; the gate arithmetic holds at
  `score_floats = 16<<20` and `max_context = 262144`.
- **`attend_seqs` HIP compilation**: `kernels.cu:3700-4420` has only two
  `#if STRATA_USE_HIP` blocks, both inside `attend()`; `store_q8_at`, `store_q8_rows`,
  `head_norm_rope_rows` and `attend_seqs*` are all callable across TUs. No blocker.
- **`score_` at 512 MiB**: reverted to 16 Mi floats (64 MiB). Raising the budget only
  bought the `chunk_` 4->32 dispatch saving (~3 ms) while costing 448 MiB = 381 expert
  slots. Current gain is **+8 slots** (10187 vs 10179), not -381.

Measured now (raw numbers, logs and drivers in `features/turboquant-kv/MEASUREMENTS.md`):

| Gate | Line | Measured |
|---|---|---|
| `ctest -R turbo3` | all PASS | **3/3** |
| teacher-forced 9 samples | mean KL <=0.01 / max <=0.1 / top-1 >=0.95 | **0.00320 / 0.01225 / 10-10** |
| 7221-token prefill TTFT | <=1.1x | **0.947x** (4.50 s vs 4.75 s) |
| 512 single-stream, 3 interleaved rounds | >=0.95 | **0.9745 / 0.9694 / 0.9704** |
| 512 single-stream, `565cd94f`, 1 round | >=0.95 | **0.9596** (76.66 vs 73.56) |
| legacy serial 512x2 (two `GEN`, not concurrent) | >=0.95 | **0.9715** (73.48 vs 71.39; `b11569ff` 0.9423) |
| true concurrent `--batch 2` | >=0.95 | **0.9639 / 1.0006** over two order-reversed pairs; the spread follows `tq`'s expert slots (10189 ⇒ 0.964, 10212 ⇒ 1.001), same band as D10's 0.996 |
| `expert_slots` at 262144 | >= none | **10187 vs 10179 (+8)**, 1.1533 MiB/slot both sides, `vram_free_mib=1001` both sides |
| 65k decode, 127 intervals (`b7dcae63`, D12 fused) | >= 1.0 | **1.2438–1.384** (tq 46.98 and 50.27 tok/s against none 37.77 and 36.31), first8 identical in both rounds |
| Fused contract | float64 oracle, 2e-5 | keys 4200 / 4097 / 4097-recorded / 6000 / 8193-recorded, `herd.turbo3_overhaul` 28.6 s |
| period degeneration | uniq/period not worse | uniq **184**, best period 21, longest run 8 (none: 172 / 91 / 10) |
| 65k / 131k / full 262136 on this binary | no regression, exit 0 | **never measured** |

**2026-11-27 pass (`48aa3504`) — the 512-decode position is now parity, not a loss:**

| Gate | Line | Measured |
|---|---|---|
| 512 single stream, interleaved A/B | >= 1.0 | **0.9962 / 1.0038** on `4cf8c5f1` (mean 1.0000); `48aa3504` 0.9992/1.0017; `a140f9e0` 1.0014/1.0033; `240a571b` 1.0020/1.0057 |
| true concurrent `BGEN` 512x2 | >= 1.0 | **1.0026 / 0.9870** (`4cf8c5f1`); `48aa3504` 0.9964 / 0.9906 / 1.0009 / 0.9409(drift) — parity |
| first 8 tokens | bit-identical | `271,248068,198,8160,579,264,7047,1817`, every round |
| `ctest -R turbo3` | all PASS | **3/3** |

The remaining structural lever is one fused online-softmax decode kernel (score + softmax
+ value in one launch, 2 launches a layer instead of 4, no score/wt round trip); estimate
2-4 us a layer, ~0.2-0.3%. Everything else in the ledger is now within a few percent of
`none`, and decode attention is overhead-bound: 0.5 us of arithmetic against 36 us of
wall a layer on `none`.

**Where the ceiling is, stated once so nobody re-derives it.** At 512 keys the whole decode
attention is 36 us a layer on `none` while its arithmetic is 0.5 us: the budget is launch
count, wave shape, spills and serial chains, not math and not bytes. 3-bit V saves
1.77 MB a token of V traffic, which at 512 GB/s is 3.5 us a token = 0.026% of a 13.7 ms
step. **So a further win cannot come from the V format**; it can only come from doing
strictly less per-launch work than `none` does, which is what D6/D7/D8 bought (0.962 ->
1.000). Further gains are 0.2-0.3% each and each costs a build + a benchmark pair.

**Beware the measurement regime.** A 12-minute chain of 8 benchmark processes drives
`expert_slots` from 10179 down to 10025 and lifts `vram_peak` by 266 MiB; `none` itself
loses 4%. Any pair where one side deviates more than 1% from its own long-run baseline
(76.6-77.1 tok/s for 512 single stream) is **invalid, not a result** — one such pair
produced a fake 1.0597/1.1106 before it was caught. Leave 45 s of idle between processes
and pair `tq,none,none,tq`.

Protocol trap — it cost two rounds of wasted measurement:

- `dual.py` / `bench_dual2.py` send **two independent `GEN 512`**, which the engine
  serves sequentially; `rows_of_` never holds two rows and `attn_rows` is never called.
  Every historical "512x2 dual-stream" number is a serial average, not concurrency.
- `BADM <slot> <goes_on>` is **engine output** (`main.cpp:1693`). The inbound command set
  is QUIT/STOP/BSTOP/BYIELD/BCO/BGEN/BGENI/GEN/GENI/VRAM/SAVE/RESTORE/PIN*/UNPIN/PINS; an
  inbound `BADM` is answered `ERR expected: GEN <max_new> ...`. True concurrency is two
  back-to-back `BGEN <slot> <max_new> <ids>`: both slots go active, the main loop calls
  `step()` whenever `try_pop()` is empty, and `step()` batches every active slot into one
  `engine.step(seqs[])`, printing `BT <slot> <id>` and `BDONE <slot> <produced> <finish> <ms>`.
  `bgen2.py`'s `BT=[0,0]` was a driver bug (it counted each `BGEN`'s own bare `DONE` and
  broke out before the first `step()`). Driver: `/tmp/tqbench/bench_badm_dual.py`.
- `rocprofv3`: send `QUIT` and `p.wait(timeout=60)`. A SIGTERM leaves rocpd unflushed and
  the database empty.

## Root cause history — eight defects, all fixed

This table records the diagnosis that drove the overhaul. Every defect below is **closed**
in the current source; the numbers in the Evidence column are pre-overhaul measurements and
must not be quoted as current.

| # | Defect | Evidence (pre-overhaul) |
|---|---|---|
| D1 | **Prefill replaced rocBLAS GEMM with scalar loops.** On HIP the `fattn.cu` MMA kernels are stubs (`#else` returns false), so upstream prefill is `attend_batch`: either `hip_prefill_gemm::gemm_q8<true/false>` (header-only, FP32 accumulate, reads q8 codes) or half GEMM. TQ replaced all of it with hand-written scalar FMA. | rocprofv3, 7221-token, both configs: `none` attention 827.3 ms vs TQ 5109.9 ms; GPU total delta 4.270 s is 100% attention; 3.1 vs 19.1 ps/MAC. Prefill is compute-bound (gfx1030 balance point 27 FLOP/B), so saving bytes buys nothing there. |
| D2 | **`score_` budget 128 Mi floats evicts 381 expert slots.** `chunk_ = clamp(kScoreFloats/(n_head*max_context), fewest, rows_)`; on HIP `score_` comes from `assign_scratch`'s fbuf, i.e. the same arena as the expert pool. | stderr, same binary: `none` `10179 of 10240 ... expert_cache_mib=11739`; TQ `9798 ... 11301` (-438 MiB). Direct trace: `Engine::moe_add` is `axpy(h_cpu_, ...)`, called only when `n_host > 0` (an expert ran on Xeon). Body `axpy(ge==0)`: 26 vs **168**; of those followed by a gap >= 100 us: 16 vs **133**; those gaps total 11.0 vs **69.2 ms** per 64 tokens = **+0.91 ms/token**. |
| D3 | **K uses a 544 B interleaved row, which disables every upstream fast path.** Upstream allocates `codes_row=512 B` and `scales_row=32 B` as two separate arrays and passes `Kvq8{k_codes,k_scales,0,0}`; `gemm_q8` needs `codes` (stride `width`) and `scales` (stride `width/32`) apart. TQ packs the scale at the row tail, so `strided = kq8.rs||kq8.ss||vq8.rs||vq8.ss` is true. | `seams.cpp` `key_row_size = width + width/32*2 = 544`; `strided` closes both the `own` and the `f32` paths in `attend_batch`, and `kv_rs_ = 0` also makes upstream `attn_rows`' `q8 && ring == 0 && n <= RowCaches::kMax` batch branch unreachable. |
| D4 | **`attn_rows` loops per `m` rows and destroys the batched launch.** Upstream: `head_norm_rope_rows` (1) + `store_q8_rows` x2 + `attend_seqs` (1) = **4 launches per layer**, `grid.z = a.n`. TQ: `for (i=0;i<n;i+=m)` with 2x rope + `store_key` + `store_value` + `attend` (3 kernels) ~ **7*n_rows per layer**. | `dual.json`: total 74.76 -> 61.84 (**0.827**) while single stream is only 0.9356. A loss that scales with `rows` is launch structure, not math. |
| D5 | **Decode wastes work three ways.** V is unpacked once per query head on the three-kernel path (merge only fires at `tokens>=2 && key_launch>=512`); `resident_values` does a 32-way LDS reduction with 14 block barriers and carries the inverse WHT inside the reduction; every `store_key`/`store`/`encode` calls `hipGetLastError()`, and K/V store is two launches per layer. | eager-entry gaps total 100.0 vs **147.4 ms** (2500 transitions on both sides); median unchanged 7.1 vs 7.2 us while the >= 100 us tail goes 83 -> **189**. Intermittent host stalls, not uniform slowness. |
  | D6 | **`ov_score_fast` spilled 272 B a thread.** Each lane held 8 heads x 8 query values (64 floats) in registers; without `__launch_bounds__` the compiler capped it at 48 VGPRs and spilled, and every key paid 40 shuffles (5 a head). | rocprofv3, 512-token decode, 4640 calls a side: score **23.35 us** a layer against `none`'s 11.13, private segment **272 B**, vgpr 48 (none: 120, 0 B). This was the whole 290 us/token gap; `ov_value_fast` (7.97 vs 8.01) and the softmax (3.72 vs 4.11) were already at parity. **Fix:** heads on lanes (`lane = 4h + t`, one lane owns 64 dims of its head), 16 `float4` query registers, two shuffle steps a key, `__launch_bounds__(256, 2)`. Measured ratio after: **1.0014 / 1.0033**. |
  | D7 | **The value stage read each 128-value block four times** (a block covered 32 dims, so four blocks read the same 50 B) and the inverse rotation was its own launch. | Not the bottleneck it looked like (L2 absorbs it), but it is free to fix once the shape changes. **Fix:** `ov_value_split` covers one complete block (512 threads = 4 shares x 128 lanes, a lane a dim), splits keys (`splits = clamp(ld/128, 1, 8)`) into plain-sum 258-float records, and new `ov_value_merge` sums them, inverse-rotates once and writes back — replacing `inverse_wht_rows`. Ratio after: **1.0020 / 1.0057**. |
  | D8 | **`encode_block`'s two lane-0 reduce loops were LDS-latency chains** (128 dependent shared-memory reads each, ~4.7 us of a 6.87 us call). | **Fix:** `float4` loads with the accumulation order unchanged, so the FP16 norm stays byte-identical to `turbo3_reference` (the codec test's memcmp still passes). End-to-end effect is below the 512-decode noise floor because the store overlaps other work; judge it by the ledger, not tok/s. |
  | D9 | **Porting D6's lane-per-head score layout into `ov_split_core` is a loss, not a win.** That device function serves `ov_split` (long context) and `ov_split_seqs` (batched steps), and it already carries `acc[8]`, the `weights[8][8]` shared hop and the V unpack, so the sixteen `float4` query registers on top of them spill. | 512 dual concurrent 1.0026/0.9870 → **0.9727/0.9709/0.9834**; 65k decode 0.9328 → **0.517/0.493** (prefill unaffected at 805.4–806.0 tok/s, first8 identical, uniq 50 > 46). **Reverted**; the layout stays in `ov_score_fast` only, where one thread does one dot product and 128 VGPRs are enough. |
  | D10 | **The batched path never used the fast shape.** `attn_rows` called `attend_seqs_turbo3` → `ov_split_seqs`, which pays two block barriers per eight keys and a shared-memory weights hop, while single-stream decode had been on D6/D7 since the previous pass. | **Fix:** `Turbo3SeqsRow.score_stride` + `row_floats()` in the seam (one function for the pre-scan and the assignment, so both cannot disagree); `attend_seqs_turbo3` calls `ov_launch_split` per row when `keys <= 4096` and falls back as a whole otherwise; the batched oracle case now sizes its scratch for the fast path and passes the stride, so the branch is covered. Ratio: **1.0013** on the valid pair (chain-leading), 0.9894/0.9734 drift-invalid. |
  | D11 | **Lifting the fast path's 4096-key ceiling is a loss.** With the ceiling gone and the value splits raised to 32, 65k decode fell to **0.830** (31.36 vs none 37.80 tok/s) against the split kernel's **0.9328**; prefill stayed at 1.222x. | Three causes, all "blocks too wide": `ov_score_fast` walks 64 grid strides at ld=65536, `ov_softmax_fast` serves 65k keys from sixteen blocks, and `ov_value_split` still eats 2048 keys a block. **Reverted** (md5 back to `7f201116`). The real long-context lever is a key-chunked online-softmax fused kernel, not a wider grid. |

**Retractions kept on the record so nobody re-derives them:** graph capture is *not*
broken (361 vs 361 graph_exec groups, `ge==0` share 18.1% vs 18.4%); the decode delta is
*not* attention math (`body` GPU busy 458.97 vs 402.03 ms — TQ does **less**) and *not*
launch count. And `native_small_mmvq` counting 18,038 vs 18,038 does **not** disprove D2:
that kernel only runs VRAM slots and runs in parallel with `cpu_experts`.

### Theoretical boundary (recorded honestly)

3-bit / 8-level Lloyd-Max tops out at SQNR 14.62 dB. `centroids[8] =
{+-0.021663, +-0.066822, +-0.118786, +-0.190207}` matches the optimal N(0,1/128) levels
(+-0.2451/+-0.7560/+-1.3440/+-2.1519 divided by sqrt(128)) to 4e-6 — the codebook is correct,
not fitted. `R = D_s1 * WHT/sqrt(128) * D_s2` is orthogonal with an exact inverse, and
`alpha_ls = norm * <y,c> / ||c||^2` is the one-dimensional least-squares optimum for a given
index set; it is what removed the period-55 degeneration; the current teacher-forced numbers are
top-1 **10/10**, mean KL **0.00320**, max **0.01225**.
**So 3-bit quality is optimal at its width**; closing the remaining gap needs more bits,
not better math.

## Selected architecture

**3-bit is a storage format for V only. Every computation returns to an upstream shape.**

**A. K goes back to upstream entirely.** `alloc_caches` allocates `k_codes = kv_alloc(width)`
and `k_scales = kv_alloc(width/32*2)` separately, `kv_rs_ = 0`. Delete `encode_key` and every
K-code-reading kernel. Byte count per row is still 544 B, and `store_key`'s Q8 semantics are
already proven equivalent (`HERD_TURBOQUANT_DIAG_Q8=1` vs `none`: KL = 0, top-1 9/9,
bit-identical).

**B. Prefill uses GEMM; only the A-operand load changes.** Copy `hip_prefill_gemm.cuh` to
`features/turboquant-kv/src/gemm_turbo3.cuh`. The 8 consecutive values a thread owns always
sit in one 128-value block, so:

```
q = ((qs[j>>2] >> (2*(j&3))) & 3) | (((qh[j>>3] >> (j&7)) & 1) << 2);
ra[i] = kCentroids[q] * norm;          // rotated domain; NO WHT here
```

K side stays the unmodified `gemm_q8<true>`. The inverse WHT runs **once after** the key-block
loop, on `og` (`[group][n][dim]`). This is exact: `O = sum_k w_k V_k = R^-1 (sum_k w_k V~_k)`
because `w` is a per-key scalar, so `R^-1` commutes with the `W·V` GEMM. `attn_scale_kernel`
is a per-(token,head) scalar too, so it may run in the rotated domain as well.

Budget reuse, verbatim from upstream: `qres = max(kAttendResults/4, 16*n_head*dim)`,
`cells_f = ((score_floats - qres)/2) & ~3`, `weight32 = score + cells`, `qg32 = score + 2*cells`,
`c = min(rows-first, 65535/n_head, cells/n_head, max(16, kAttendResults/(n_head*dim*4)))`.
Gate check at `score_floats = 16<<20`, `max_context = 262144`: `qres = 2,097,152`;
`16,777,216 >= 4*qres = 8,388,608`; `cells_f/n_head = 458,752 >= 64*chunk_max = 32,768`. The
`own` path holds. **Zero hipblas link, zero workspace, zero upstream edits** (the `own` path
never touches `blas`).

Must be copied, not called (`__global__` does not cross TUs without `-fgpu-rdc`):
`attn_softmax_block_f32_kernel` (30 lines), `attn_scale_kernel` (8), `attn_group_kernel` (6),
`dequant_q8_kernel` (8, as the template for the turbo3 variant).
May be called (non-static host wrappers): `store_q8_at`, `store_q8_rows`,
`head_norm_rope_rows`, `attend`, `attend_seqs_plan`, `attend_seqs`.

**C. Decode collapses to upstream shapes.** One store kernel per layer (K codes + V tribits),
no per-launch `hipGetLastError` (once per token, or only under
`HERD_TURBOQUANT_TEST_DIAGNOSTICS`); score staged per kv_head with the query resident in
registers (the `attn_score_reg_kernel<8,2,true>` shape); value stage with zero barriers and the
inverse WHT outside the reduction; `attn_rows` back to `head_norm_rope_rows` + one store +
`attend_seqs`. If dual stream still misses, read `hip_split_attend.cuh`
(`STRATA_HIP_SPLIT_ATTEND=1`, <= 4 tokens, one read per KV) and port it.

**D. `score_` reverts.** `size_t(128)<<20` -> `size_t(16)<<20`, so `chunk_` is 4 at 262144.
That is upstream's own value, and upstream completes 262136 tokens in 1204.6 s at it, so small
`chunk_` only costs launches — measured at ~3 ms.

### Rejected, with the reason that rejected it

| Alternative | Why not |
|---|---|
| 4-bit V (66 B / 128) | Better quality (KL 0.00426 / 0.01234) but dual stream 0.806-0.811 vs 0.930 — **measured on the scalar architecture**; retest after A/B/C, do not adopt now |
| Global fp32 V staging buffer | Measured 2.610-2.617x, worse than the 2.495x it replaced; rolled back. Needs ~5 GiB per 10 layers at 262144 |
| Keep `score_` at 512 MiB for `chunk_ = 32` | The dispatch saving is ~3 ms; the price is 438 MiB = 381 slots = +0.91 ms/token |
| Quantize K to 3-bit too | Scoring needs an unbiased inner product (QJL-class), not a reconstruction-optimal codebook; it also voids `gemm_q8<true>` and `attn_score_reg_kernel` |
| Keep the hand-written `fused_split` for prefill | 97.5 us/launch against a GEMM is exactly the 1.52x-3x |
| Inverse WHT inside the attention inner loop | `hadamard` is 7 `__syncthreads()` plus a serial 128-element sum on lane 0; both legal positions (per key: `n_keys*n_kv`, or per output: `rows*n_head`) are tiny next to the GEMM, so put it outside |
| `--no-graphs` | Both sides already show 361 graph groups |

## Module boundaries and file ownership

| File | Owns | Must not |
|---|---|---|
| `features/turboquant-kv/CMakeLists.txt` | Feature declaration; links `strata_hip_runtime` only | Add `roc::hipblas` (the `own` path does not use it) |
| `src/seams.cpp` | The 11 seams, `alloc_caches` (split K), `score_` budget, `attn_rows` batching | Any math |
| `src/turbo3.hip` | `encode` and `store` for V | `encode_key`; WHT inside a reduction |
| `src/gemm_turbo3.cuh` (new) | A verbatim copy of `hip_prefill_gemm` with the A-operand load above | Any other change to the template |
| `src/attention.hip` | Three-kernel decode fast path: `ov_score_fast` / `ov_softmax_fast` / `ov_value_fast`, `inverse_wht_rows`, the copied `attn_softmax_block_f32` / `attn_scale` / `attn_group` | Reimplementing K score or softmax |
| `src/attention_overhaul.hip` | `attend_prefill_turbo3` (GEMM prefill, single deferred inverse rotation), `ov_split` / `ov_merge` (+ `ov_merge_core` single-warp reduction), `attend_seqs_turbo3` + `ov_split_seqs` / `ov_merge_seqs` | Touching the GEMM template or K decode |
| `tests/` | The CPU oracle and the four Red tests below | Model-dependent expectations |

Upstream stays at 0 lines; `git -C third_party/upstream status --porcelain` must be empty at
every delivery.

## Test contracts (Red lands before code)

| Test | Consumer behaviour it pins | Fails when |
|---|---|---|
| `herd.turbo3_gemm_equivalence` | `attend_batch_turbo3` equals the CPU oracle at lengths 32, 64, 129, 512, 2048; with causal mask, window, and more than one key tile | Relative error > 2e-5, **or** the single-shot output inverse WHT differs from a per-key inverse-WHT reference at all (the commutativity proof) |
| `herd.turbo3_seq_equivalence` | 2-sequence batched decode matches the oracle through the `grid.z` branch | Any sequence mismatches, or a sequence silently drops out |
| `herd.turbo3_k_layout` | `k_codes` / `k_scales` are two allocations, `kv_rs_ == 0`, `strided == false`; one row written by `store_q8_at` reads back byte-identically through `Kvq8{k_codes,k_scales,0,0}` | A single byte differs, or any of the three invariants is false |
| `herd.turbo3_vram_budget` | The budget constant is `16<<20`; `chunk_ == 4` at 262144; KV bytes are 1,951,856,640 (1.822 GiB) vs `none` 2,855,157,760 (2.665 GiB); implied slot gain >= 700 | Any constant drifts from the recorded arithmetic |

## Verification plan (quality first, then performance, in this order)

| Step | Command | Pass line | Today |
|---|---|---|---|
| 1 | `ctest --test-dir build-turbo -R turbo3` | all PASS | **3/3** |
| 2 | `herd-sage-logits` + `compare_logits.py`, 9 samples | mean KL <= 0.01, max <= 0.1, top-1 >= 0.95 | **0.00320 / 0.01225 / 10-10** |
| 3 | `/tmp/r3.py`, 512 single stream, 3 interleaved rounds | tq/none >= 0.95 | **0.9745 / 0.9694 / 0.9704**; `565cd94f` 1 round 0.9596 (3 rounds owed) |
| 4 | `/tmp/pf2.py`, 7221 tokens | TTFT <= 1.1x | **0.947x** (4.50 s vs 4.75 s) |
| 5 | `/tmp/bench_dual2.py` — **two serial `GEN`, not concurrency** | pair ratio >= 0.95 | **0.9715** (73.48 vs 71.39) |
| 6 | `/tmp/tqbench/bench_badm_dual.py` — two back-to-back `BGEN`, `BT`/`BDONE` | combined >= 0.95 | **never run** |
| 7 | `chunk_`/`expert_slots` at 262144 from the load log | >= none | **10187 vs 10179 (+8)** |
| 8 | 65k and 131k long-context A/B, then `run_full_trim` 262136 | no regression; exit 0, `expert_slots >= none` | **never measured on this binary** |

## Fatal assumptions

1. ~~`gemm_turbo3` throughput on gfx1030 is within a few percent of `gemm_q8`.~~
   **RESOLVED by measurement**: 7221-token prefill tq 4.50 s vs none 4.75 s (0.947x), 8
   output tokens bit-identical — the A-operand swap costs nothing.
2. ~~The `own` path works at 262144 and is not slower than the half path.~~ **RESOLVED by
   measurement on gfx1030**: `own` 4.34 s vs `half` 4.74 s on the 7221-token prompt, same 8
   tokens, gate arithmetic holds at `score_floats = 16<<20`. Do not re-derive.
3. Rotated-domain precision loss is far below the quantization noise: `|V~| <= 0.19`, half
relative 5e-4 vs quantization 1.9e-1 (~380x margin), and the GEMM accumulates in FP32 anyway.
4. `axpy(ge==0)` count is a valid immediate proxy for slot gain. Correlation measured, but on
64 tokens and two configurations only.

## Residuals (not measured, must not be reported as results)

- CPU flame graph: `--sys-trace` / `rocprof-sys-run` for `hipGetLastError` and `cpu_experts`.
  The 0.41 ms/call figure is back-computed from 58.2 ms over 142 calls.
- Dual-stream rocprofv3 ledger; the -17.6% currently rests on the `7*n_rows` structural count.
- 262144 `expert_slots` A/B (1200-1750 s per round).
- `hip_split_attend.cuh` has not been read line by line.
- `Engine::moe_rows` (batched prefill MoE) has not been read.
- The real cost of 4-bit V under the GEMM architecture (likely far below the old scalar -19%).

## Final 512-token verdict (2026-11-28, md5 `1de183ff`, two modules in one binary)

| gate | value | verdict |
|---|---|---|
| single-stream 512 decode vs `none` | **1.0273** (78.01 vs 75.94) and **1.0270** on the reversed order | **PASS** — beats the bare baseline, drift <0.05% |
| prefill 32-token prompt | 0.9964 (88.40 vs 88.72), fixed-cost dominated | neutral, not evidence |
| turboquant on top of dflash2 | both/dflash **1.0025**, prefill 1.016 | no cost added; the stack loses only because dflash2 loses |
| first8 across all four configs | `1590 198 285 638 8850 283 6679 198` | identical |
| uniq / period / run | tq 150/20/9 vs none 228/40/7 | no degeneration |

Do not quote the 65k 1.24–1.38x and this 1.027x interchangeably: the long-context gain is KV bandwidth, the 512 gain is the fused decode kernel on a 513-step sequence. Driver and raw data: `tools/bench_modules.py`, `/tmp/final-a/{s1,s3}.json`.
